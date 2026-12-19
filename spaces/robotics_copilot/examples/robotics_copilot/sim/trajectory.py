"""Jerk-limited 3D trajectory generation with ``ruckig`` and MuJoCo rollouts.

Two complementary planners are provided:

* :func:`ruckig_waypoint_trajectory` — generic jerk-limited multi-waypoint
  interpolation over any state dimension (used for 3D Cartesian paths),
* :func:`plan_joint_trajectory` / :func:`plan_cartesian_trajectory` — full
  robot plans where each Cartesian waypoint is solved with ``mink`` IK and
  connected by ruckig rest-to-rest segments whose velocity/acceleration/jerk
  caps are read from live SQLite.

The pick-and-place constructor produces an obstacle-safe sequence:
lift -> transit at safe altitude -> descend -> actuate -> lift.
"""

from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

try:  # pragma: no cover - required by robotics extra
    import ruckig
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "ruckig is required for jerk-limited trajectories; install `ruckig`"
    ) from exc

from .engine import (
    RoboticsEngine,
    quat_to_rotation_matrix,
    rotation_angle_deg,
    rotation_matrix_to_quat,
    rotation_matrix_to_rpy_deg,
)
from .ik_planner import IKResult, solve_ik_pose
from .scene import (
    ARM_JOINT_NAMES,
    BIN_OTHER_CUBES,
    DOWNWARD_ROTATION,
    GRIPPER_HANG_BELOW_PINCH_M,
    HOME_Q,
    OBJECT_SPECS,
    TARGET_BIN,
)

# Top of the tallest static scene obstacle (obstacle pillar: 0.22 m), used
# even if the optional keep-out AABB toggle is disabled.
SCENE_OBSTACLE_TOP_Z = 0.22
from ..db import robotics_db as rdb


@dataclass
class RuckigWaypointTrajectory:
    times: np.ndarray
    positions: np.ndarray
    velocities: np.ndarray
    accelerations: np.ndarray
    waypoint_times: list[float] = field(default_factory=list)
    duration: float = 0.0
    dof: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "times": self.times.tolist(),
            "positions": self.positions.tolist(),
            "velocities": self.velocities.tolist(),
            "accelerations": self.accelerations.tolist(),
            "waypoint_times": list(self.waypoint_times),
            "duration": float(self.duration),
            "dof": int(self.dof),
        }


@dataclass
class JointTrajectory:
    times: np.ndarray
    q: np.ndarray
    dq: np.ndarray
    ddq: np.ndarray
    waypoint_indices: list[int] = field(default_factory=list)
    phase_labels: list[str] = field(default_factory=list)
    cartesian_positions: Optional[np.ndarray] = None
    cartesian_orientations: Optional[np.ndarray] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return float(self.times[-1] - self.times[0]) if len(self.times) else 0.0

    def __len__(self) -> int:
        return int(self.times.shape[0])

    def to_dict(self) -> dict[str, Any]:
        return {
            "times": self.times.tolist(),
            "q": self.q.tolist(),
            "dq": self.dq.tolist(),
            "ddq": self.ddq.tolist(),
            "waypoint_indices": list(self.waypoint_indices),
            "phase_labels": list(self.phase_labels),
            "cartesian_positions": (
                self.cartesian_positions.tolist()
                if self.cartesian_positions is not None else None
            ),
            "metadata": dict(self.metadata),
        }


@dataclass
class RolloutResult:
    final_q: np.ndarray
    final_dq: np.ndarray
    final_ee_position_m: np.ndarray
    final_ee_orientation_matrix: np.ndarray
    final_ee_rpy_deg: np.ndarray
    final_gripper_open_pct: float
    target_position_m: Optional[np.ndarray] = None
    target_orientation_matrix: Optional[np.ndarray] = None
    final_position_error_m: float = 0.0
    final_orientation_error_deg: float = 0.0
    max_tracking_position_error_m: float = 0.0
    collision_events: list[dict[str, Any]] = field(default_factory=list)
    frames_ee_positions: list[list[float]] = field(default_factory=list)
    attached_object: Optional[str] = None
    released_object: Optional[str] = None
    steps: int = 0
    object_pose: Optional[dict[str, Any]] = None
    throw_release_position_m: Optional[list[float]] = None
    throw_release_velocity_m_s: Optional[list[float]] = None
    throw_target_m: Optional[list[float]] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "final_q": self.final_q.tolist(),
            "final_dq": self.final_dq.tolist(),
            "final_ee_position_m": self.final_ee_position_m.tolist(),
            "final_ee_orientation_matrix": self.final_ee_orientation_matrix.tolist(),
            "final_ee_rpy_deg": self.final_ee_rpy_deg.tolist(),
            "final_gripper_open_pct": float(self.final_gripper_open_pct),
            "target_position_m": (
                self.target_position_m.tolist()
                if self.target_position_m is not None else None
            ),
            "final_position_error_m": float(self.final_position_error_m),
            "final_orientation_error_deg": float(self.final_orientation_error_deg),
            "max_tracking_position_error_m": float(
                self.max_tracking_position_error_m
            ),
            "collision_events": list(self.collision_events),
            "frames_ee_positions": list(self.frames_ee_positions),
            "attached_object": self.attached_object,
            "released_object": self.released_object,
            "steps": int(self.steps),
            "object_pose": self.object_pose,
            "throw_release_position_m": self.throw_release_position_m,
            "throw_release_velocity_m_s": self.throw_release_velocity_m_s,
            "throw_target_m": self.throw_target_m,
        }


# ---------------------------------------------------------------------------
# Generic ruckig interpolator
# ---------------------------------------------------------------------------


def _sample_ruckig_segment(
    start: np.ndarray,
    target: np.ndarray,
    *,
    max_velocity: Sequence[float],
    max_acceleration: Sequence[float],
    max_jerk: Sequence[float],
    dt: float,
    start_velocity: Optional[np.ndarray] = None,
    start_acceleration: Optional[np.ndarray] = None,
    target_velocity: Optional[np.ndarray] = None,
    target_acceleration: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    n = int(start.shape[0])
    v0 = np.zeros(n, dtype=float) if start_velocity is None else np.asarray(start_velocity, float)
    # Start every sequential segment from rest acceleration: carrying a stale
    # non-zero acceleration across actions can make ruckig overshoot its
    # velocity bound or reject the input as infeasible.
    a0 = np.zeros(n, dtype=float)
    v1 = np.zeros(n, dtype=float) if target_velocity is None else np.asarray(target_velocity, float)
    a1 = (
        np.zeros(n, dtype=float)
        if target_acceleration is None else np.asarray(target_acceleration, float)
    )
    if float(np.max(np.abs(target - start))) < 1e-9 and np.allclose(v0, 0) and np.allclose(v1, 0):
        return (
            np.array([0.0], dtype=float),
            start.reshape(1, n).copy(),
            np.zeros((1, n), dtype=float),
            np.zeros((1, n), dtype=float),
            0.0,
        )
    vmax_arr = np.asarray([max(1e-6, float(v)) for v in max_velocity], dtype=float)
    amax_arr = np.asarray([max(1e-6, float(v)) for v in max_acceleration], dtype=float)
    jmax_arr = np.asarray([max(1e-6, float(v)) for v in max_jerk], dtype=float)
    # Ruckig rejects inputs whose boundary velocity/acceleration exceed the
    # configured limits (e.g. tiny residual velocities from a previous action).
    v0 = np.clip(v0.reshape(n), -vmax_arr, vmax_arr)
    a0 = np.clip(a0.reshape(n), -amax_arr, amax_arr)
    v1 = np.clip(v1.reshape(n), -vmax_arr, vmax_arr)
    a1 = np.clip(a1.reshape(n), -amax_arr, amax_arr)
    # Fresh Ruckig instance / input / output objects for every segment; no
    # state is reused between waypoints or between sequential actions.
    otg = ruckig.Ruckig(n)
    inp = ruckig.InputParameter(n)
    inp.current_position = start.tolist()
    inp.current_velocity = v0.tolist()
    inp.current_acceleration = a0.tolist()
    inp.target_position = target.tolist()
    inp.target_velocity = v1.tolist()
    inp.target_acceleration = a1.tolist()
    inp.max_velocity = vmax_arr.tolist()
    inp.max_acceleration = amax_arr.tolist()
    inp.max_jerk = jmax_arr.tolist()
    traj = ruckig.Trajectory(n)
    result = otg.calculate(inp, traj)
    if result not in (ruckig.Result.Working, ruckig.Result.Finished):
        raise RuntimeError(
            f"ruckig trajectory generation failed (Result={result}, "
            f"name={getattr(result, 'name', str(result))})"
        )
    duration = float(traj.duration)
    if not math.isfinite(duration) or duration < 0:
        raise RuntimeError("ruckig returned an invalid duration")
    if duration <= 1e-9:
        return (
            np.array([0.0], dtype=float),
            start.reshape(1, n).copy(),
            np.zeros((1, n), dtype=float),
            np.zeros((1, n), dtype=float),
            0.0,
        )
    n_samples = max(1, int(math.ceil(duration / dt)))
    times = np.linspace(0.0, duration, n_samples + 1, dtype=float)
    pos = np.zeros((times.size, n), dtype=float)
    vel = np.zeros((times.size, n), dtype=float)
    acc = np.zeros((times.size, n), dtype=float)
    for i, t in enumerate(times):
        p, v, a = traj.at_time(float(t))
        pos[i] = np.asarray(p, dtype=float)
        vel[i] = np.asarray(v, dtype=float)
        acc[i] = np.asarray(a, dtype=float)
    # Pin exact endpoint values to eliminate numerical tails.
    pos[-1] = target
    vel[-1] = v1
    acc[-1] = a1
    return times, pos, vel, acc, duration


def ruckig_waypoint_trajectory(
    start: Sequence[float],
    waypoints: Sequence[Sequence[float]],
    *,
    max_velocity: Any,
    max_acceleration: Any,
    max_jerk: Any,
    dt: float = 0.01,
    stop_at_waypoints: bool = True,
) -> RuckigWaypointTrajectory:
    """Generate a jerk-limited trajectory through an arbitrary number of points."""
    start_arr = np.asarray(start, dtype=float).reshape(-1)
    n = int(start_arr.shape[0])
    wp = [np.asarray(p, dtype=float).reshape(-1) for p in waypoints]
    if not wp:
        raise ValueError("at least one waypoint is required")
    for p in wp:
        if p.shape != (n,) or not np.all(np.isfinite(p)):
            raise ValueError("waypoint dimensions must match start and be finite")
    if not (np.all(np.isfinite(start_arr))):
        raise ValueError("start must be finite")
    if float(dt) <= 0:
        raise ValueError("dt must be > 0")

    def expand(value: Any, label: str) -> np.ndarray:
        arr = np.asarray(value, dtype=float)
        if arr.ndim == 0:
            arr = np.full(n, float(arr), dtype=float)
        arr = arr.reshape(-1)
        if arr.shape != (n,) or not np.all(np.isfinite(arr)) or np.any(arr <= 0):
            raise ValueError(f"{label} must be positive length-{n} array or scalar")
        return arr

    vmax = expand(max_velocity, "max_velocity")
    amax = expand(max_acceleration, "max_acceleration")
    jmax = expand(max_jerk, "max_jerk")

    all_t: list[np.ndarray] = []
    all_p: list[np.ndarray] = []
    all_v: list[np.ndarray] = []
    all_a: list[np.ndarray] = []
    waypoint_times: list[float] = []
    t_offset = 0.0
    current = start_arr.copy()
    for idx, target in enumerate(wp):
        times, pos, vel, acc, dur = _sample_ruckig_segment(
            current,
            target,
            max_velocity=vmax,
            max_acceleration=amax,
            max_jerk=jmax,
            dt=float(dt),
        )
        if idx > 0 and times.size > 0 and times[0] == 0.0:
            times = times[1:]
            pos = pos[1:]
            vel = vel[1:]
            acc = acc[1:]
        if times.size == 0:
            times = np.array([0.0])
            pos = current.reshape(1, n).copy()
            vel = np.zeros((1, n))
            acc = np.zeros((1, n))
        all_t.append(times + t_offset)
        all_p.append(pos)
        all_v.append(vel)
        all_a.append(acc)
        t_offset += dur
        waypoint_times.append(float(t_offset))
        current = target.copy()
    times_arr = np.concatenate(all_t)
    return RuckigWaypointTrajectory(
        times=times_arr,
        positions=np.concatenate(all_p, axis=0),
        velocities=np.concatenate(all_v, axis=0),
        accelerations=np.concatenate(all_a, axis=0),
        waypoint_times=waypoint_times,
        duration=float(times_arr[-1]),
        dof=n,
    )


# ---------------------------------------------------------------------------
# Live SQLite joint limits and joint-space planning
# ---------------------------------------------------------------------------


def joint_motion_limits(
    conn: sqlite3.Connection,
    *,
    max_trajectory_velocity_scale: float = 1.0,
) -> dict[str, np.ndarray]:
    rules = rdb.load_safety_rules(conn)
    motion = rdb.load_motion_limits(conn)
    rows = rdb.load_joint_limits(conn)
    vel_cap = float(rules["max_joint_vel_rad_s"])
    acc_cap = float(motion.get("joint_max_acceleration_rad_s2", 3.0))
    jerk_cap = float(motion.get("joint_max_jerk_rad_s3", 12.0))
    v, a, j = [], [], []
    for name in ARM_JOINT_NAMES:
        lim = rows.get(name)
        jv = lim.velocity_rad_s if lim is not None else vel_cap
        ja = lim.accel_rad_s2 if lim is not None else acc_cap
        jj = lim.jerk_rad_s3 if lim is not None else jerk_cap
        v.append(min(vel_cap, jv) * max(1e-3, float(max_trajectory_velocity_scale)))
        a.append(min(acc_cap, ja))
        j.append(min(jerk_cap, jj))
    return {
        "max_velocity": np.asarray(v, dtype=float),
        "max_acceleration": np.asarray(a, dtype=float),
        "max_jerk": np.asarray(j, dtype=float),
    }


def plan_joint_trajectory(
    conn: sqlite3.Connection,
    q_start: Sequence[float],
    q_waypoints: Sequence[Sequence[float]],
    *,
    dt: float = 0.01,
    phase_labels: Optional[Sequence[str]] = None,
    validate_safety: bool = True,
    max_velocity: Optional[Any] = None,
    max_acceleration: Optional[Any] = None,
    max_jerk: Optional[Any] = None,
) -> JointTrajectory:
    """Plan a jerk-limited 6-DOF joint trajectory with live SQLite caps."""
    start = np.asarray(q_start, dtype=float).reshape(-1)[:6]
    wp = [
        np.asarray(p, dtype=float).reshape(-1)[:6]
        for p in q_waypoints
    ]
    if start.shape != (6,) or not np.all(np.isfinite(start)):
        raise rdb.RoboticsValidationError(
            rdb.INVALID_ACTION, "q_start must be a finite 6-joint vector"
        )
    if not wp:
        raise rdb.RoboticsValidationError(
            rdb.INVALID_ACTION, "at least one joint waypoint is required"
        )
    for p in wp:
        if p.shape != (6,) or not np.all(np.isfinite(p)):
            raise rdb.RoboticsValidationError(
                rdb.INVALID_ACTION, "all joint waypoints must be finite 6-vectors"
            )
    live = joint_motion_limits(conn)
    vmax = live["max_velocity"] if max_velocity is None else np.minimum(
        np.asarray(max_velocity, dtype=float), live["max_velocity"]
    )
    amax = live["max_acceleration"] if max_acceleration is None else np.minimum(
        np.asarray(max_acceleration, dtype=float), live["max_acceleration"]
    )
    jmax = live["max_jerk"] if max_jerk is None else np.minimum(
        np.asarray(max_jerk, dtype=float), live["max_jerk"]
    )
    if validate_safety:
        # Pre-check all waypoints against live joint limits.
        rdb.validate_joint_trajectory(conn, np.vstack([start, *wp]))
    raw = ruckig_waypoint_trajectory(
        start,
        wp,
        max_velocity=vmax,
        max_acceleration=amax,
        max_jerk=jmax,
        dt=float(dt),
    )
    if validate_safety:
        rdb.validate_joint_trajectory(
            conn, raw.positions, joint_velocities=raw.velocities
        )
    labels = list(phase_labels or [f"segment_{i}" for i in range(len(wp))])
    return JointTrajectory(
        times=raw.times,
        q=raw.positions,
        dq=raw.velocities,
        ddq=raw.accelerations,
        waypoint_indices=[
            int(np.argmin(np.abs(raw.times - t))) for t in raw.waypoint_times
        ],
        phase_labels=labels,
        metadata={
            "dt": float(dt),
            "limits": {
                "max_velocity": vmax.tolist(),
                "max_acceleration": amax.tolist(),
                "max_jerk": jmax.tolist(),
            },
        },
    )


def _fk_cartesian(
    model: Any,
    q: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute EE position and orientation matrix for each arm q sample."""
    import mujoco

    data = mujoco.MjData(model)
    pub_site = int(mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_SITE, "gripper_pinch"
    ))
    arm_jids = [
        int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n))
        for n in ARM_JOINT_NAMES
    ]
    arm_qpos = [int(model.jnt_qposadr[j]) for j in arm_jids]
    # Keep free objects at their initial placements.
    for jid in range(model.njnt):
        if model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE:
            adr = int(model.jnt_qposadr[jid])
            data.qpos[adr:adr + 7] = np.asarray(model.qpos0[adr:adr + 7])
    positions = np.zeros((q.shape[0], 3), dtype=float)
    rotations = np.zeros((q.shape[0], 3, 3), dtype=float)
    for i, row in enumerate(q):
        for adr, val in zip(arm_qpos, row):
            data.qpos[adr] = float(val)
        mujoco.mj_kinematics(model, data)
        positions[i] = data.site_xpos[pub_site]
        rotations[i] = data.site_xmat[pub_site].reshape(3, 3)
    return positions, rotations


def plan_cartesian_trajectory(
    conn: sqlite3.Connection,
    engine: RoboticsEngine,
    waypoints: Sequence[Sequence[float]],
    orientations: Optional[Sequence[Any]] = None,
    *,
    q_start: Optional[Sequence[float]] = None,
    dt: float = 0.01,
    phase_labels: Optional[Sequence[str]] = None,
    validate_safety: bool = True,
    position_cost: float = 1.0,
    orientation_cost: float = 0.5,
    position_tolerance_m: float = 0.003,
    orientation_tolerance_deg: float = 2.0,
    max_iters: int = 500,
) -> JointTrajectory:
    """Solve IK per Cartesian waypoint and connect with ruckig joint profiles."""
    pts = [np.asarray(p, dtype=float).reshape(-1) for p in waypoints]
    if not pts:
        raise rdb.RoboticsValidationError(
            rdb.INVALID_ACTION, "at least one Cartesian waypoint is required"
        )
    if validate_safety:
        # Include current EE position as the path start for sampled keep-out checks.
        # Cartesian paths are validated densely over every segment, so an unsampled
        # jump guard (max_step_delta_m) is not appropriate between planned transit
        # waypoints here; direct waypoint-list validation keeps that guard enabled.
        current = engine.ee_position() if q_start is None else None
        check_pts = list(pts)
        if current is not None:
            check_pts = [current, *check_pts]
        rdb.validate_waypoints_3d(conn, check_pts, check_step_delta=False)
    if q_start is None:
        q_prev = engine.joint_positions
    else:
        q_prev = np.asarray(q_start, dtype=float).reshape(-1)[:6]
    q_waypoints: list[np.ndarray] = []
    for idx, target_pos in enumerate(pts):
        if orientations is None:
            orient = None
        elif idx < len(orientations):
            orient = orientations[idx]
        else:
            orient = orientations[-1]
        result: IKResult = solve_ik_pose(
            engine,
            target_pos,
            orient,
            q_init=q_prev,
            conn=conn,
            position_cost=position_cost,
            orientation_cost=orientation_cost,
            position_tolerance_m=min(position_tolerance_m, 0.005),
            orientation_tolerance_deg=min(orientation_tolerance_deg, 3.0),
            max_iters=max_iters,
        )
        q_waypoints.append(result.q)
        q_prev = result.q
    traj = plan_joint_trajectory(
        conn,
        np.asarray(q_start if q_start is not None else engine.joint_positions, float),
        q_waypoints,
        dt=dt,
        phase_labels=phase_labels,
        validate_safety=validate_safety,
    )
    traj.cartesian_positions, traj.cartesian_orientations = _fk_cartesian(
        engine.model, traj.q
    )
    # Enforce the live Cartesian EE velocity cap by uniformly time-scaling the
    # ruckig profile if needed (scaling down preserves all joint caps).
    limits_cfg = rdb.load_motion_limits(conn)
    ee_cap = float(limits_cfg["ee_max_velocity_m_s"])
    if traj.cartesian_positions is not None and len(traj.times) > 1:
        ee_vel = np.diff(traj.cartesian_positions, axis=0) / np.diff(
            traj.times
        )[:, None]
        max_speed = float(np.linalg.norm(ee_vel, axis=1).max())
        if max_speed > ee_cap + 1e-9:
            factor = max_speed / ee_cap
            old_t = traj.times.copy()
            new_t = old_t * factor
            # Uniform time-scaling stretches the clock while positions remain the
            # same sampled joint path; only velocities/accelerations shrink.
            traj.times = new_t
            traj.dq = traj.dq / factor
            traj.ddq = traj.ddq / (factor ** 2)
            traj.waypoint_indices = [
                int(np.argmin(np.abs(new_t - old_t[i] * factor)))
                for i in traj.waypoint_indices
            ]
            traj.cartesian_positions, traj.cartesian_orientations = _fk_cartesian(
                engine.model, traj.q
            )
            # Re-check joint speed after interpolation.
            if validate_safety:
                rdb.validate_joint_trajectory(conn, traj.q, joint_velocities=traj.dq)
            traj.metadata["time_scale"] = factor
    if validate_safety:
        rdb.validate_waypoints_3d(
            conn,
            traj.cartesian_positions if traj.cartesian_positions is not None else pts,
            check_step_delta=False,
        )
    return traj


# ---------------------------------------------------------------------------
# Obstacle-safe transit and pick/place planning
# ---------------------------------------------------------------------------


def safe_transit_z(
    conn: sqlite3.Connection,
    *,
    clearance_m: Optional[float] = None,
    current_z: Optional[float] = None,
    target_z: Optional[float] = None,
    payload_half_height_m: float = 0.0,
) -> float:
    limits = rdb.load_motion_limits(conn)
    rules = rdb.load_safety_rules(conn)
    if clearance_m is None:
        clearance_m = float(limits.get("transit_clearance_m", 0.06))
    default = float(limits.get("default_transit_height_m", 0.30))
    boxes = rdb.load_keepout_boxes(conn, active_only=True)
    box_top = max((b.z_max for b in boxes), default=0.0)
    obstacle_top = max(float(box_top), float(SCENE_OBSTACLE_TOP_Z))
    # The gripper/fingers and any carried payload hang below the pinch site.
    hanging = float(GRIPPER_HANG_BELOW_PINCH_M) + max(
        0.0, float(payload_half_height_m)
    )
    required = max(
        float(current_z) if current_z is not None else 0.0,
        float(target_z) if target_z is not None else 0.0,
        obstacle_top + hanging,
    ) + float(clearance_m)
    z = max(default, required)
    ceiling = float(rules["z_ceiling_max_m"])
    return float(min(z, ceiling - 0.02))


def approach_and_transit_waypoints(
    start_pos: Sequence[float],
    target_pos: Sequence[float],
    *,
    transit_z: float,
    lift_step_m: float = 0.08,
) -> list[list[float]]:
    start = np.asarray(start_pos, dtype=float).reshape(3)
    target = np.asarray(target_pos, dtype=float).reshape(3)
    tz = max(float(transit_z), float(start[2]) + float(lift_step_m),
             float(target[2]) + float(lift_step_m))
    waypoints: list[list[float]] = []
    # Lift straight up from start.
    if tz > start[2] + 1e-6:
        waypoints.append([float(start[0]), float(start[1]), tz])
    # Transit horizontally at obstacle-safe altitude.
    waypoints.append([float(target[0]), float(target[1]), tz])
    # Descend straight down to target.
    if tz > target[2] + 1e-6:
        waypoints.append([float(target[0]), float(target[1]), float(target[2])])
    return waypoints


@dataclass
class PickPlacePlan:
    object_name: str
    target_name: str
    waypoints: list[list[float]]
    orientations: list[np.ndarray]
    phase_labels: list[str]
    grasp_waypoint_index: int
    release_waypoint_index: int
    transit_z: float
    place_position: list[float]
    approach_offset_m: float = 0.08
    lift_height_m: float = 0.08
    is_throw: bool = False
    release_position_m: Optional[list[float]] = None
    throw_velocity_m_s: Optional[list[float]] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "object_name": self.object_name,
            "target_name": self.target_name,
            "waypoints": [list(map(float, p)) for p in self.waypoints],
            "phase_labels": list(self.phase_labels),
            "grasp_waypoint_index": int(self.grasp_waypoint_index),
            "release_waypoint_index": int(self.release_waypoint_index),
            "transit_z": float(self.transit_z),
            "place_position": list(map(float, self.place_position)),
            "is_throw": bool(self.is_throw),
            "release_position_m": (
                list(map(float, self.release_position_m))
                if self.release_position_m is not None else None
            ),
            "throw_velocity_m_s": (
                list(map(float, self.throw_velocity_m_s))
                if self.throw_velocity_m_s is not None else None
            ),
        }


def _object_world_half_extents_xy(
    object_name: str,
    pose: Mapping[str, Any],
) -> tuple[float, float]:
    """Conservative world-frame XY half extents of a movable object."""
    spec = OBJECT_SPECS[object_name]
    rot = quat_to_rotation_matrix(pose["quaternion_wxyz"])
    if spec["shape"] == "box":
        half = np.asarray(spec["half"], dtype=float)
        hx = float(sum(abs(float(rot[0, i])) * float(half[i]) for i in range(3)))
        hy = float(sum(abs(float(rot[1, i])) * float(half[i]) for i in range(3)))
        return hx, hy
    axis = rot[:, 2]
    radius = float(spec["radius"])
    half_h = float(spec["half_height"])
    hx = radius * math.sqrt(max(0.0, 1.0 - float(axis[0]) ** 2)) + half_h * abs(float(axis[0]))
    hy = radius * math.sqrt(max(0.0, 1.0 - float(axis[1]) ** 2)) + half_h * abs(float(axis[1]))
    return float(hx), float(hy)


def _free_bin_xy(
    engine: RoboticsEngine,
    object_name: str,
    center_x: float,
    center_y: float,
    floor_z: float,
    object_half_height: float,
    *,
    tumble: bool = False,
) -> tuple[float, float]:
    """Pick the nearest collision-free slot inside the target bin.

    Multiple sequential pick/place or throw actions must not drop every object
    onto the same center point (where the previous object rests).  Search a
    small XY grid inside the bin walls, keeping clear of other movable objects,
    the static decorative bin cubes, and the walls.  Thrown objects tumble in
    flight/after landing, so they reserve their full bounding-sphere footprint.
    """
    obj_pose = engine.object_pose(object_name)
    hx, hy = _object_world_half_extents_xy(object_name, obj_pose)
    if tumble:
        spec = OBJECT_SPECS[object_name]
        if spec["shape"] == "box":
            r_dyn = math.sqrt(sum(float(v) ** 2 for v in spec["half"]))
        else:
            r_dyn = math.hypot(
                float(spec["radius"]), float(spec["half_height"])
            )
        hx = hy = float(r_dyn)
    wall_thickness = 0.006
    wall_margin = 0.008 if tumble else 0.006
    obj_clearance = 0.004
    # Low gripper/finger envelope (pads + followers, below the gripper base)
    # around the pinch site at a downward placement pose.  Pads close along
    # world Y, so the gripper is much wider in Y than in X.
    gripper_low_x = 0.016
    gripper_low_y = 0.058
    ex = max(float(hx), gripper_low_x)
    ey = max(float(hy), gripper_low_y)
    inner_hx = float(TARGET_BIN["half"][0]) - wall_thickness - wall_margin
    inner_hy = float(TARGET_BIN["half"][1]) - wall_thickness - wall_margin
    max_dx = max(0.0, inner_hx - ex)
    max_dy = max(0.0, inner_hy - ey)

    obstacles: list[tuple[float, float, float, float, float, float]] = []
    # Static decorative cubes already resting in the bin.
    for _, pos, _ in BIN_OTHER_CUBES:
        sx, sy, sz = (float(v) for v in pos)
        obstacles.append((sx, sy, 0.011, 0.011, sz - 0.011, sz + 0.011))
    # Other movable objects currently near the shelf/bin height.
    cand_bottom = floor_z
    cand_top = floor_z + 2.0 * float(object_half_height)
    for other in sorted(engine.object_free_qpos):
        if other == object_name:
            continue
        pose = engine.object_pose(other)
        px, py, pz = (float(v) for v in pose["centroid_m"])
        hh = float(pose["half_height_m"])
        if pz + hh + obj_clearance < cand_bottom or pz - hh - obj_clearance > cand_top:
            continue
        ohx, ohy = _object_world_half_extents_xy(other, pose)
        obstacles.append((px, py, ohx, ohy, pz - hh, pz + hh))

    def is_free(dx: float, dy: float) -> bool:
        cx = float(center_x) + dx
        cy = float(center_y) + dy
        # Walls (already constrained by max_dx/max_dy) and object footprints,
        # including the gripper's low finger envelope around the held object.
        for ox, oy, ohx, ohy, _oz0, _oz1 in obstacles:
            if (
                abs(cx - ox) < ex + ohx + obj_clearance
                and abs(cy - oy) < ey + ohy + obj_clearance
            ):
                return False
        return True

    # Deterministic grid closest-to-center first (0, 0 is preferred first).
    step = 0.002
    nx = int(math.floor(max_dx / step + 1e-6))
    ny = int(math.floor(max_dy / step + 1e-6))
    candidates: list[tuple[float, float, float]] = []
    for ix in range(-nx, nx + 1):
        dx = ix * step
        for iy in range(-ny, ny + 1):
            dy = iy * step
            candidates.append((dx * dx + dy * dy, abs(dx) + abs(dy), dx, dy))
    candidates.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    for _, _, dx, dy in candidates:
        if is_free(dx, dy):
            return float(center_x) + dx, float(center_y) + dy
    raise rdb.RoboticsValidationError(
        rdb.INVALID_ACTION,
        f"no collision-free placement slot available in target bin for {object_name!r}",
    )


def resolve_place_position(
    conn: sqlite3.Connection,
    engine: RoboticsEngine,
    object_name: str,
    target_name: str,
    *,
    tumble: bool = False,
) -> list[float]:
    obj = engine.object_pose(object_name)
    half_height = float(obj["half_height_m"])
    target = rdb.resolve_named_object(conn, target_name)
    shape = str(target.get("shape", "anchor"))
    if shape == "bin":
        floor_z = float(
            target.get("z", 0.12) + target.get("size_z", 0.01)
        )
        target_x = float(target["x"])
        target_y = float(target["y"])
        if target_name in ("target_bin", "shelf_platform"):
            target_x, target_y = _free_bin_xy(
                engine,
                object_name,
                target_x,
                target_y,
                floor_z,
                half_height,
                tumble=tumble,
            )
        # scene_objects z for target_bin is the platform center; shelf top is
        # z + size_z, so the object rests at top + its half height.
        return [float(target_x), float(target_y), floor_z + half_height]
    # Anchor or direct target coordinate represents a point on the support.
    z = float(target.get("z", target.get("position", [0, 0, 0])[2]))
    return [float(target["position"][0]), float(target["position"][1]),
            float(z) + half_height]


def build_pick_place_waypoints(
    conn: sqlite3.Connection,
    engine: RoboticsEngine,
    object_name: str,
    target_name: str = "target_bin",
    *,
    lift_height_m: float = 0.08,
    approach_offset_m: float = 0.07,
    transit_z: Optional[float] = None,
    grasp_z_offset_m: float = 0.0,
) -> PickPlacePlan:
    """Build lift/transit/descend/actuate/lift waypoints for 3D pick-and-place."""
    obj = engine.object_pose(object_name)
    obj_pos = np.asarray(obj["centroid_m"], dtype=float)
    place_pos = np.asarray(
        resolve_place_position(conn, engine, object_name, target_name),
        dtype=float,
    )
    tz = (
        safe_transit_z(
            conn,
            current_z=float(obj_pos[2]),
            target_z=float(place_pos[2]),
            payload_half_height_m=float(obj.get("half_height_m", 0.0)),
        )
        if transit_z is None
        else float(transit_z)
    )
    grasp_pos = obj_pos + np.array([0.0, 0.0, float(grasp_z_offset_m)])
    pre_grasp = grasp_pos + np.array([0.0, 0.0, float(approach_offset_m)])
    lift_pos = np.array([grasp_pos[0], grasp_pos[1], max(grasp_pos[2] + lift_height_m, tz)])
    above_place = np.array([place_pos[0], place_pos[1], tz])
    pre_place = place_pos + np.array([0.0, 0.0, float(approach_offset_m)])
    lift_after = np.array([place_pos[0], place_pos[1],
                           max(place_pos[2] + lift_height_m, tz)])

    # Explicitly sample the lateral transit at obstacle-safe altitude against
    # the live pillar/keep-out AABB, accounting for the carried payload radius.
    payload_radius = float(max(obj.get("half_extents_m", [0.0])))
    if payload_radius > 0.0:
        rdb.validate_waypoints_3d(
            conn,
            [lift_pos.tolist(), above_place.tolist()],
            check_step_delta=False,
            clearance_radius_m=payload_radius,
        )

    waypoints = [
        pre_grasp.tolist(),       # descend/approach above object
        grasp_pos.tolist(),       # grasp pose (actuate close)
        lift_pos.tolist(),        # lift
        above_place.tolist(),     # obstacle-safe transit
        pre_place.tolist(),       # descend over target
        place_pos.tolist(),       # place pose (actuate open)
        lift_after.tolist(),      # retreat lift
    ]
    labels = [
        "approach", "descend_grasp", "lift", "transit",
        "descend_place", "actuate_release", "retreat_lift",
    ]
    rot = DOWNWARD_ROTATION.copy()
    orientations = [rot.copy() for _ in waypoints]
    return PickPlacePlan(
        object_name=object_name,
        target_name=target_name,
        waypoints=waypoints,
        orientations=orientations,
        phase_labels=labels,
        grasp_waypoint_index=1,
        release_waypoint_index=5,
        transit_z=float(tz),
        place_position=place_pos.tolist(),
        approach_offset_m=float(approach_offset_m),
        lift_height_m=float(lift_height_m),
        metadata={"start_ee_position": engine.ee_position().tolist()},
    )


def ballistic_throw_velocity(
    release_position_m: Sequence[float],
    target_position_m: Sequence[float],
    *,
    release_vz_m_s: float = 0.12,
    gravity_m_s2: float = 9.81,
) -> list[float]:
    """Return the release velocity that ballistically lands at the target.

    The vertical launch speed is fixed (a gentle upward toss) and the flight
    time is solved from ``dz = vz*t - 0.5*g*t^2``; horizontal components are
    then ``(target_xy - release_xy) / t``.
    """
    rel = np.asarray(release_position_m, dtype=float).reshape(3)
    tgt = np.asarray(target_position_m, dtype=float).reshape(3)
    vz = float(release_vz_m_s)
    drop = float(rel[2] - tgt[2])
    if drop < -0.25 or drop > 0.8:
        raise rdb.RoboticsValidationError(
            rdb.INVALID_ACTION,
            f"throw release height difference {drop:.4f} m is out of range",
        )
    g = float(gravity_m_s2)
    disc = vz * vz + 2.0 * g * drop
    if disc < 0.0:
        raise rdb.RoboticsValidationError(
            rdb.INVALID_ACTION,
            "throw release parameters produce no ballistic solution",
        )
    flight_s = (vz + math.sqrt(disc)) / g
    if not math.isfinite(flight_s) or flight_s <= 1e-3:
        raise rdb.RoboticsValidationError(
            rdb.INVALID_ACTION, "throw flight time is invalid"
        )
    vx = float((tgt[0] - rel[0]) / flight_s)
    vy = float((tgt[1] - rel[1]) / flight_s)
    return [vx, vy, vz]


def build_throw_waypoints(
    conn: sqlite3.Connection,
    engine: RoboticsEngine,
    object_name: str,
    target_name: str = "target_bin",
    *,
    lift_height_m: float = 0.08,
    approach_offset_m: float = 0.07,
    transit_z: Optional[float] = None,
    release_height_m: float = 0.16,
    release_backoff_m: float = 0.06,
    release_vz_m_s: float = 0.12,
) -> PickPlacePlan:
    """Build grasp -> lift -> release -> retreat waypoints for a 3D throw.

    The cube is grasped and lifted to obstacle-safe altitude, carried to a
    release point behind/above the bin center along the base-to-bin axis, and
    released with a ballistic velocity aimed at the bin's resting center while
    the gripper recoils upward.  MuJoCo simulates the free-flight arc and
    settling among the cubes already in the bin.
    """
    obj = engine.object_pose(object_name)
    obj_pos = np.asarray(obj["centroid_m"], dtype=float)
    place_pos = np.asarray(
        resolve_place_position(
            conn, engine, object_name, target_name, tumble=True
        ),
        dtype=float,
    )
    tz = (
        safe_transit_z(
            conn,
            current_z=float(obj_pos[2]),
            target_z=float(place_pos[2]),
            payload_half_height_m=float(obj.get("half_height_m", 0.0)),
        )
        if transit_z is None
        else float(transit_z)
    )
    rel_height = float(release_height_m)
    if not (0.02 <= rel_height <= 0.5):
        raise rdb.RoboticsValidationError(
            rdb.INVALID_ACTION, "release_height_m must be in [0.02, 0.5]"
        )
    backoff = float(release_backoff_m)
    if not (0.0 <= backoff <= 0.3):
        raise rdb.RoboticsValidationError(
            rdb.INVALID_ACTION, "release_backoff_m must be in [0, 0.3]"
        )
    vz = float(release_vz_m_s)
    if not (-1.0 <= vz <= 1.5):
        raise rdb.RoboticsValidationError(
            rdb.INVALID_ACTION, "release_vz_m_s must be in [-1.0, 1.5]"
        )

    horizontal = np.array([place_pos[0], place_pos[1]], dtype=float)
    norm = float(np.linalg.norm(horizontal))
    direction = (
        horizontal / norm if norm > 1e-6 else np.array([1.0, 0.0], dtype=float)
    )
    release_xy = horizontal - direction * backoff
    release_pos = np.array(
        [float(release_xy[0]), float(release_xy[1]), float(place_pos[2] + rel_height)],
        dtype=float,
    )
    throw_velocity = ballistic_throw_velocity(
        release_pos, place_pos, release_vz_m_s=vz
    )
    speed = float(np.linalg.norm(throw_velocity))
    if speed > 2.0:
        raise rdb.SafetyError(
            rdb.VELOCITY_CAP_EXCEEDED,
            f"throw release speed {speed:.3f} m/s exceeds 2.0 m/s",
            release_speed_m_s=speed,
        )

    grasp_pos = obj_pos.copy()
    pre_grasp = grasp_pos + np.array([0.0, 0.0, float(approach_offset_m)])
    transit_alt = max(float(tz), float(release_pos[2]), float(grasp_pos[2] + lift_height_m))
    lift_pos = np.array([grasp_pos[0], grasp_pos[1], transit_alt], dtype=float)
    retreat_pos = np.array(
        [
            release_pos[0] - direction[0] * 0.02,
            release_pos[1] - direction[1] * 0.02,
            release_pos[2] + 0.06,
        ],
        dtype=float,
    )
    payload_radius = float(max(obj.get("half_extents_m", [0.0])))
    if payload_radius > 0.0:
        rdb.validate_waypoints_3d(
            conn,
            [lift_pos.tolist(), release_pos.tolist()],
            check_step_delta=False,
            clearance_radius_m=payload_radius,
        )

    waypoints = [
        pre_grasp.tolist(),     # approach above cube
        grasp_pos.tolist(),     # grasp pose (close gripper, attach)
        lift_pos.tolist(),      # lift to transit altitude
        release_pos.tolist(),   # transit/carry to throw release point
        retreat_pos.tolist(),   # recoil while cube flies into the bin
    ]
    labels = ["approach", "descend_grasp", "lift", "carry_to_release", "recoil_after_throw"]
    rot = DOWNWARD_ROTATION.copy()
    orientations = [rot.copy() for _ in waypoints]
    return PickPlacePlan(
        object_name=object_name,
        target_name=target_name,
        waypoints=waypoints,
        orientations=orientations,
        phase_labels=labels,
        grasp_waypoint_index=1,
        release_waypoint_index=3,
        transit_z=float(tz),
        place_position=place_pos.tolist(),
        approach_offset_m=float(approach_offset_m),
        lift_height_m=float(lift_height_m),
        is_throw=True,
        release_position_m=release_pos.tolist(),
        throw_velocity_m_s=[float(v) for v in throw_velocity],
        metadata={
            "start_ee_position": engine.ee_position().tolist(),
            "release_vz_m_s": vz,
            "release_height_m": rel_height,
            "release_backoff_m": backoff,
        },
    )


# ---------------------------------------------------------------------------
# MuJoCo rollouts
# ---------------------------------------------------------------------------


def rollout_joint_trajectory(
    engine: RoboticsEngine,
    trajectory: JointTrajectory,
    *,
    gripper_open_pct: Optional[float] = None,
    target_position: Optional[Sequence[float]] = None,
    target_orientation: Optional[Any] = None,
    physics_dt: float = 0.002,
    settle_steps: int = 160,
    monitor_collisions: bool = True,
    attach_object: Optional[str] = None,
    attach_at_index: Optional[int] = None,
    release_at_index: Optional[int] = None,
    release_velocity_m_s: Optional[Sequence[float]] = None,
    release_target_position_m: Optional[Sequence[float]] = None,
    release_vz_m_s: float = 0.12,
    release_settle_steps: int = 0,
    max_release_speed_m_s: float = 2.0,
    gripper_schedule: Optional[Sequence[tuple[int, float]]] = None,
    gravity_compensation: bool = True,
) -> RolloutResult:
    """Execute a planned joint trajectory in MuJoCo and measure final residuals."""
    import mujoco

    if len(trajectory.times) == 0:
        raise rdb.RoboticsValidationError(rdb.INVALID_ACTION, "empty trajectory")
    if gripper_open_pct is not None:
        engine.set_gripper_open_pct(gripper_open_pct)
    collision_events: list[dict[str, Any]] = []
    frames_ee: list[list[float]] = []
    max_track_err = 0.0
    attached_object: Optional[str] = None
    released_object: Optional[str] = None
    pending_gripper = sorted(
        [(int(idx), float(pct)) for idx, pct in (gripper_schedule or ())]
    )
    gripper_event_pos = 0
    target_pos_arr = (
        np.asarray(target_position, dtype=float).reshape(3)
        if target_position is not None else None
    )
    throw_target_arr = (
        np.asarray(release_target_position_m, dtype=float).reshape(3)
        if release_target_position_m is not None else None
    )
    throw_release_pos: Optional[list[float]] = None
    throw_release_vel: Optional[list[float]] = None
    steps = 0
    substeps_per_control = max(
        1, int(round(float(np.median(np.diff(trajectory.times))) / physics_dt))
    ) if len(trajectory.times) > 1 else 1
    if len(trajectory.times) > 1:
        dt_ctrl = float(np.median(np.diff(trajectory.times)))
        substeps_per_control = max(1, int(round(dt_ctrl / physics_dt)))
    for idx in range(len(trajectory.times)):
        while gripper_event_pos < len(pending_gripper) and idx >= pending_gripper[gripper_event_pos][0]:
            engine.set_gripper_open_pct(pending_gripper[gripper_event_pos][1])
            gripper_event_pos += 1
        if (
            attach_at_index is not None
            and idx >= attach_at_index
            and attached_object is None
            and released_object is None
        ):
            if attach_object is not None:
                engine.attach_object(attach_object)
                attached_object = attach_object
        if (
            throw_target_arr is None
            and release_at_index is not None
            and idx >= release_at_index
            and attached_object is not None
        ):
            released_object = engine.release_object()
            attached_object = None
            if released_object is not None and release_velocity_m_s is not None:
                engine.set_object_velocity(released_object, release_velocity_m_s)
        engine.command_arm(trajectory.q[idx])
        engine.step(substeps_per_control, gravity_compensation=gravity_compensation)
        steps += substeps_per_control
        if (
            throw_target_arr is not None
            and release_at_index is not None
            and idx == int(release_at_index)
            and attached_object is not None
        ):
            # Hold at the throw-release pose so the PD arm reaches the planned
            # release waypoint before the ballistic velocity is assigned.  The
            # gripper was pre-opened by the caller schedule so the cube is not
            # in contact with the closed finger pads at the release instant.
            if int(release_settle_steps) > 0:
                engine.step(
                    int(release_settle_steps),
                    gravity_compensation=gravity_compensation,
                )
                steps += int(release_settle_steps)
            actual_obj_pose = engine.object_pose(attached_object)
            actual_release = np.asarray(
                actual_obj_pose["centroid_m"], dtype=float
            ).reshape(3)
            release_vel_vec = ballistic_throw_velocity(
                actual_release,
                throw_target_arr,
                release_vz_m_s=float(release_vz_m_s),
            )
            release_speed = float(np.linalg.norm(release_vel_vec))
            if release_speed > float(max_release_speed_m_s) + 1e-9:
                raise rdb.SafetyError(
                    rdb.VELOCITY_CAP_EXCEEDED,
                    f"actual throw release speed {release_speed:.3f} m/s "
                    f"exceeds {float(max_release_speed_m_s):.3f} m/s",
                    release_speed_m_s=release_speed,
                )
            throw_release_pos = [float(v) for v in actual_release]
            throw_release_vel = [float(v) for v in release_vel_vec]
            released_object = engine.release_object()
            attached_object = None
            if released_object is not None:
                engine.set_object_velocity(released_object, release_vel_vec)
        ee_now = engine.ee_position()
        frames_ee.append([float(v) for v in ee_now])
        if trajectory.cartesian_positions is not None and idx < len(trajectory.cartesian_positions):
            err = float(np.linalg.norm(ee_now - trajectory.cartesian_positions[idx]))
            max_track_err = max(max_track_err, err)
        if monitor_collisions:
            bad = engine.unwanted_contacts()
            if bad:
                collision_events.extend(bad)
    if (
        throw_target_arr is not None
        and release_at_index is not None
        and released_object is None
    ):
        raise rdb.RoboticsValidationError(
            rdb.INVALID_ACTION,
            "throw release index was never reached with an attached object",
        )
    if attach_object is not None and attach_at_index is not None and attached_object is None and released_object is None:
        if attach_at_index < len(trajectory.times):
            engine.attach_object(attach_object)
            attached_object = attach_object
    if settle_steps > 0:
        engine.step(int(settle_steps), gravity_compensation=gravity_compensation)
        steps += int(settle_steps)
        if monitor_collisions:
            bad = engine.unwanted_contacts()
            if bad:
                collision_events.extend(bad)
    if released_object is not None:
        # Recording after release is handled by caller; keep field stable.
        pass
    final_pos = engine.ee_position()
    final_rot = engine.ee_rotation()
    if target_pos_arr is not None:
        final_pos_err = float(np.linalg.norm(final_pos - target_pos_arr))
    else:
        final_pos_err = 0.0
    if target_orientation is not None:
        from .ik_planner import _resolve_target_rotation
        target_rot = _resolve_target_rotation(target_orientation)
        final_ori_err = rotation_angle_deg(final_rot, target_rot)
    else:
        final_ori_err = 0.0
    # Deduplicate collision events by geom pair.
    seen: set[tuple[str, str]] = set()
    unique_events: list[dict[str, Any]] = []
    for ev in collision_events:
        key = tuple(sorted((str(ev.get("geom1")), str(ev.get("geom2")))))
        if key not in seen:
            seen.add(key)
            unique_events.append(ev)
    object_pose = (
        engine.object_pose(attach_object)
        if attach_object in engine.object_free_qpos else None
    )
    return RolloutResult(
        final_q=engine.joint_positions,
        final_dq=engine.joint_velocities,
        final_ee_position_m=final_pos,
        final_ee_orientation_matrix=final_rot,
        final_ee_rpy_deg=rotation_matrix_to_rpy_deg(final_rot),
        final_gripper_open_pct=engine.gripper_open_pct(),
        target_position_m=target_pos_arr,
        target_orientation_matrix=None,
        final_position_error_m=final_pos_err,
        final_orientation_error_deg=final_ori_err,
        max_tracking_position_error_m=max_track_err,
        collision_events=unique_events,
        frames_ee_positions=frames_ee,
        attached_object=attached_object,
        released_object=released_object,
        steps=steps,
        object_pose=object_pose,
        throw_release_position_m=throw_release_pos,
        throw_release_velocity_m_s=throw_release_vel,
        throw_target_m=(
            [float(v) for v in throw_target_arr]
            if throw_target_arr is not None else None
        ),
    )


rollout_trajectory = rollout_joint_trajectory
