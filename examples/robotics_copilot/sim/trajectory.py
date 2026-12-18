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
from .scene import ARM_JOINT_NAMES, DOWNWARD_ROTATION, HOME_Q, OBJECT_SPECS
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
    a0 = (
        np.zeros(n, dtype=float)
        if start_acceleration is None else np.asarray(start_acceleration, float)
    )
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
    otg = ruckig.Ruckig(n)
    inp = ruckig.InputParameter(n)
    inp.current_position = start.tolist()
    inp.current_velocity = v0.tolist()
    inp.current_acceleration = a0.tolist()
    inp.target_position = target.tolist()
    inp.target_velocity = v1.tolist()
    inp.target_acceleration = a1.tolist()
    inp.max_velocity = [max(1e-6, float(v)) for v in max_velocity]
    inp.max_acceleration = [max(1e-6, float(v)) for v in max_acceleration]
    inp.max_jerk = [max(1e-6, float(v)) for v in max_jerk]
    traj = ruckig.Trajectory(n)
    result = otg.calculate(inp, traj)
    if result not in (ruckig.Result.Working, ruckig.Result.Finished):
        raise RuntimeError(f"ruckig trajectory generation failed: {result}")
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


def safe_transit_z(conn: sqlite3.Connection, *, clearance_m: Optional[float] = None) -> float:
    limits = rdb.load_motion_limits(conn)
    rules = rdb.load_safety_rules(conn)
    if clearance_m is None:
        clearance_m = float(limits.get("transit_clearance_m", 0.06))
    default = float(limits.get("default_transit_height_m", 0.30))
    boxes = rdb.load_keepout_boxes(conn, active_only=True)
    box_top = max((b.z_max for b in boxes), default=0.0)
    z = max(default, box_top + float(clearance_m))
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
        }


def resolve_place_position(
    conn: sqlite3.Connection,
    engine: RoboticsEngine,
    object_name: str,
    target_name: str,
) -> list[float]:
    obj = engine.object_pose(object_name)
    half_height = float(obj["half_height_m"])
    target = rdb.resolve_named_object(conn, target_name)
    shape = str(target.get("shape", "anchor"))
    if shape == "bin":
        floor_z = float(
            target.get("z", 0.12) + target.get("size_z", 0.01)
        )
        # scene_objects z for target_bin is the platform center; shelf top is
        # z + size_z, so the object rests at top + its half height.
        return [float(target["x"]), float(target["y"]), floor_z + half_height]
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
    tz = safe_transit_z(conn) if transit_z is None else float(transit_z)
    grasp_pos = obj_pos + np.array([0.0, 0.0, float(grasp_z_offset_m)])
    pre_grasp = grasp_pos + np.array([0.0, 0.0, float(approach_offset_m)])
    lift_pos = np.array([grasp_pos[0], grasp_pos[1], max(grasp_pos[2] + lift_height_m, tz)])
    above_place = np.array([place_pos[0], place_pos[1], tz])
    pre_place = place_pos + np.array([0.0, 0.0, float(approach_offset_m)])
    lift_after = np.array([place_pos[0], place_pos[1],
                           max(place_pos[2] + lift_height_m, tz)])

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
        if attach_at_index is not None and idx >= attach_at_index and attached_object is None:
            if attach_object is not None:
                engine.attach_object(attach_object)
                attached_object = attach_object
        if release_at_index is not None and idx >= release_at_index and attached_object is not None:
            released_object = engine.release_object()
            attached_object = None
        engine.command_arm(trajectory.q[idx])
        if attach_at_index is not None and attach_object is not None and attached_object is None and idx >= attach_at_index:
            # Release of gripper closure can be timed externally.
            pass
        engine.step(substeps_per_control, gravity_compensation=gravity_compensation)
        steps += substeps_per_control
        ee_now = engine.ee_position()
        frames_ee.append([float(v) for v in ee_now])
        if target_pos_arr is not None and idx == len(trajectory.times) - 1:
            pass
        if trajectory.cartesian_positions is not None and idx < len(trajectory.cartesian_positions):
            err = float(np.linalg.norm(ee_now - trajectory.cartesian_positions[idx]))
            max_track_err = max(max_track_err, err)
        if monitor_collisions:
            bad = engine.unwanted_contacts()
            if bad:
                collision_events.extend(bad)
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
    )


rollout_trajectory = rollout_joint_trajectory
