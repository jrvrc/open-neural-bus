"""Full 3D differential inverse kinematics with ``mink`` and live SQLite limits.

The solver uses:

* ``mink.FrameTask`` on the ``gripper_pinch`` site (position cost 1.0,
  orientation cost 0.5 by default),
* ``mink.PostureTask`` (~1e-2) for nullspace regularization,
* ``mink.ConfigurationLimit``,
* ``mink.VelocityLimit`` populated from live SQLite joint limits/rules,
* ``mink.CollisionAvoidanceLimit`` against the physical scene obstacles.

Convergence requires a position residual below 5 mm and an orientation
residual below 3 degrees.  Failure raises ``SafetyError`` with code
``IK_UNREACHABLE_3D``.
"""

from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import mujoco
import numpy as np

try:  # pragma: no cover - import is required by the optional robotics extra
    import mink
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "mink is required for 3D IK; install `mink >= 1.4.0`"
    ) from exc

from .engine import (
    RoboticsEngine,
    quat_to_rotation_matrix,
    rpy_deg_to_rotation_matrix,
    rotation_angle_deg,
    rotation_matrix_to_rpy_deg,
)
from .scene import ARM_JOINT_NAMES, DOWNWARD_ROTATION, HOME_Q, OBJECT_SPECS, build_scene_model
from ..db import robotics_db as rdb

IK_SITE_NAME = "gripper_pinch"
IK_POSITION_TOL_M = 0.005
IK_ORIENTATION_TOL_DEG = 3.0
IK_POSTURE_COST = 1e-2
IK_POSITION_COST = 1.0
IK_ORIENTATION_COST = 0.5


class IKUnreachableError(rdb.SafetyError):
    """Raised when mink cannot satisfy position/orientation within tolerance."""

    def __init__(self, message: str, **details: Any) -> None:
        super().__init__(rdb.IK_UNREACHABLE_3D, message, **details)


IKError = IKUnreachableError


@dataclass
class IKResult:
    q: np.ndarray
    q_full: np.ndarray
    position_m: np.ndarray
    orientation_matrix: np.ndarray
    orientation_rpy_deg: np.ndarray
    position_error_m: float
    orientation_error_deg: float
    iterations: int
    converged: bool = True
    position_cost: float = IK_POSITION_COST
    orientation_cost: float = IK_ORIENTATION_COST

    def to_dict(self) -> dict[str, Any]:
        return {
            "q": [float(v) for v in self.q],
            "q_full": [float(v) for v in self.q_full],
            "position_m": [float(v) for v in self.position_m],
            "orientation_matrix": [
                [float(v) for v in row] for row in self.orientation_matrix
            ],
            "orientation_rpy_deg": [float(v) for v in self.orientation_rpy_deg],
            "position_error_m": float(self.position_error_m),
            "orientation_error_deg": float(self.orientation_error_deg),
            "iterations": int(self.iterations),
            "converged": bool(self.converged),
            "position_cost": float(self.position_cost),
            "orientation_cost": float(self.orientation_cost),
        }

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]


def _resolve_target_rotation(
    target_rotation: Any = None,
    *,
    target_quat_wxyz: Optional[Sequence[float]] = None,
    target_rpy_deg: Optional[Sequence[float]] = None,
    default: np.ndarray = DOWNWARD_ROTATION,
) -> np.ndarray:
    if target_rotation is not None:
        arr = np.asarray(target_rotation, dtype=float)
        if arr.shape == (3, 3):
            rot = arr
        elif arr.shape == (9,):
            rot = arr.reshape(3, 3)
        elif arr.shape == (4,):
            rot = quat_to_rotation_matrix(arr)
        else:
            raise rdb.RoboticsValidationError(
                rdb.INVALID_ACTION,
                "target_rotation must be a 3x3 matrix, 9-vector, or quaternion",
            )
    elif target_quat_wxyz is not None:
        rot = quat_to_rotation_matrix(target_quat_wxyz)
    elif target_rpy_deg is not None:
        rpy = np.asarray(target_rpy_deg, dtype=float).reshape(-1)
        if rpy.shape != (3,) or not np.all(np.isfinite(rpy)):
            raise rdb.RoboticsValidationError(
                rdb.INVALID_ACTION, "target_rpy_deg must be 3 finite degrees"
            )
        rot = rpy_deg_to_rotation_matrix(*rpy)
    else:
        rot = np.asarray(default, dtype=float).copy()
    if not np.all(np.isfinite(rot)):
        raise rdb.RoboticsValidationError(
            rdb.INVALID_ACTION, "target orientation contains non-finite values"
        )
    # Project tiny numerical drift back to a clean rotation matrix.
    u, _, vh = np.linalg.svd(rot)
    clean = u @ vh
    if np.linalg.det(clean) < 0:
        u[:, -1] *= -1
        clean = u @ vh
    return clean


def _seed_full_q(
    model: mujoco.MjModel,
    q_arm: Sequence[float],
) -> np.ndarray:
    q_full = np.zeros(model.nq, dtype=float)
    # MuJoCo model.qpos0 carries the initial free-joint/body placement.
    try:
        q_full[:] = np.asarray(model.qpos0, dtype=float)
    except Exception:
        pass
    for name, spec in OBJECT_SPECS.items():
        jid = int(mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, f"{name}_free"
        ))
        if jid >= 0:
            adr = int(model.jnt_qposadr[jid])
            q_full[adr:adr + 3] = spec["pos"]
            q_full[adr + 3:adr + 7] = [1.0, 0.0, 0.0, 0.0]
    for name in ARM_JOINT_NAMES:
        jid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name))
        if jid >= 0:
            adr = int(model.jnt_qposadr[jid])
            idx = ARM_JOINT_NAMES.index(name)
            q_full[adr] = float(q_arm[idx])
    return q_full


class _IKRobotFrames:
    """Resolved frame and collision IDs for a model."""

    def __init__(self, model: mujoco.MjModel) -> None:
        self.model = model
        self.pinch_id = int(mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_SITE, IK_SITE_NAME
        ))
        if self.pinch_id < 0:
            raise IKUnreachableError("model has no gripper_pinch site")
        self.arm_joint_ids = [
            int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n))
            for n in ARM_JOINT_NAMES
        ]
        self.arm_qpos_adr = [
            int(model.jnt_qposadr[j]) for j in self.arm_joint_ids if j >= 0
        ]
        self.arm_dof_adr = [
            int(model.jnt_dofadr[j]) for j in self.arm_joint_ids if j >= 0
        ]
        # Robot collision geoms are the non-world bodies before the objects.
        object_body_ids = set()
        for name in OBJECT_SPECS:
            bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name))
            if bid >= 0:
                object_body_ids.add(bid)
        robot_geoms: list[int] = []
        for gid in range(model.ngeom):
            bid = int(model.geom_bodyid[gid])
            if bid <= 0 or bid in object_body_ids:
                continue
            if float(model.geom_contype[gid]) == 0.0 and float(
                model.geom_conaffinity[gid]
            ) == 0.0:
                continue
            robot_geoms.append(gid)
        hazard_names = (
            "obstacle_pillar",
            "table",
            "floor",
            "pedestal",
            "shelf_platform",
            "target_bin_wall_0",
            "target_bin_wall_1",
            "target_bin_wall_2",
            "target_bin_wall_3",
        )
        hazard_geoms: list[int] = []
        for name in hazard_names:
            gid = int(mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_GEOM, name
            ))
            if gid >= 0:
                hazard_geoms.append(gid)
        self.robot_geoms = robot_geoms
        self.hazard_geoms = hazard_geoms


COLLISION_MIN_DISTANCE_M = 0.01
COLLISION_DETECTION_DISTANCE_M = 0.05


def _make_collision_limit(
    model: mujoco.MjModel,
    frames: _IKRobotFrames,
    *,
    minimum_distance: float = COLLISION_MIN_DISTANCE_M,
    detection_distance: float = COLLISION_DETECTION_DISTANCE_M,
) -> Optional[mink.CollisionAvoidanceLimit]:
    if not frames.robot_geoms or not frames.hazard_geoms:
        return None
    min_dist = float(minimum_distance)
    det_dist = max(float(detection_distance), min_dist + 0.01)
    try:
        return mink.CollisionAvoidanceLimit(
            model,
            [(frames.robot_geoms, frames.hazard_geoms)],
            gain=0.85,
            minimum_distance_from_collisions=min_dist,
            collision_detection_distance=det_dist,
            broadphase=True,
        )
    except Exception:
        return None


def _current_pose_from_conf(conf: mink.Configuration, site_name: str = IK_SITE_NAME):
    transform = conf.get_transform_frame_to_world(site_name, "site")
    position = np.asarray(transform.translation(), dtype=float)
    rotation = np.asarray(transform.rotation().as_matrix(), dtype=float)
    return position, rotation


def solve_ik_pose(
    engine_or_model: Any = None,
    target_position: Optional[Sequence[float]] = None,
    target_rotation: Any = None,
    *,
    target_quat_wxyz: Optional[Sequence[float]] = None,
    target_rpy_deg: Optional[Sequence[float]] = None,
    q_init: Optional[Sequence[float]] = None,
    conn: Optional[sqlite3.Connection] = None,
    position_cost: float = IK_POSITION_COST,
    orientation_cost: float = IK_ORIENTATION_COST,
    posture_cost: float = IK_POSTURE_COST,
    position_tolerance_m: Optional[float] = None,
    orientation_tolerance_deg: Optional[float] = None,
    max_iters: int = 420,
    dt: float = 1.0 / 60.0,
    max_joint_step_rad: float = 0.18,
    solver: str = "daqp",
    use_collision_avoidance: bool = True,
) -> IKResult:
    """Solve 3D differential IK for the gripper pinch site.

    ``engine_or_model`` may be a :class:`RoboticsEngine`, an ``MjModel``, or
    ``None`` (a fresh scene model is built).  The returned ``q`` is a 6-DOF
    arm vector; ``q_full`` keeps the full scene/configuration vector for
    compatibility with free object joints.
    """
    if target_position is None:
        raise rdb.RoboticsValidationError(
            rdb.INVALID_ACTION, "target_position is required for 3D IK"
        )
    target_pos = np.asarray(target_position, dtype=float).reshape(-1)
    if target_pos.shape != (3,) or not np.all(np.isfinite(target_pos)):
        raise rdb.RoboticsValidationError(
            rdb.INVALID_ACTION, "target_position must be a finite 3D point"
        )
    target_rot = _resolve_target_rotation(
        target_rotation,
        target_quat_wxyz=target_quat_wxyz,
        target_rpy_deg=target_rpy_deg,
    )

    model: mujoco.MjModel
    if engine_or_model is None:
        model = build_scene_model()
    elif isinstance(engine_or_model, RoboticsEngine):
        model = engine_or_model.model
        if conn is None:
            conn = engine_or_model.conn
    elif hasattr(engine_or_model, "model"):
        model = engine_or_model.model
    else:
        model = engine_or_model
    if not isinstance(model, mujoco.MjModel):
        raise rdb.RoboticsValidationError(
            rdb.INVALID_ACTION, "engine_or_model must expose an MjModel"
        )
    conn_use = conn if conn is not None else rdb.init_db(":memory:")
    limits_cfg = rdb.load_motion_limits(conn_use)
    rules = rdb.load_safety_rules(conn_use)
    joint_rows = rdb.load_joint_limits(conn_use)
    pos_tol = float(
        position_tolerance_m
        if position_tolerance_m is not None
        else limits_cfg.get("ik_position_tolerance_m", IK_POSITION_TOL_M)
    )
    ori_tol = float(
        orientation_tolerance_deg
        if orientation_tolerance_deg is not None
        else limits_cfg.get("ik_orientation_tolerance_deg", IK_ORIENTATION_TOL_DEG)
    )
    if pos_tol > IK_POSITION_TOL_M + 1e-9:
        pos_tol = IK_POSITION_TOL_M
    if ori_tol > IK_ORIENTATION_TOL_DEG + 1e-9:
        ori_tol = IK_ORIENTATION_TOL_DEG

    frames = _IKRobotFrames(model)
    if q_init is None:
        seed_arm = np.asarray(HOME_Q, dtype=float).copy()
    else:
        seed_arr = np.asarray(q_init, dtype=float).reshape(-1)
        if seed_arr.shape[0] < 6 or not np.all(np.isfinite(seed_arr[:6])):
            raise rdb.RoboticsValidationError(
                rdb.INVALID_ACTION, "q_init must contain 6 finite arm joints"
            )
        seed_arm = seed_arr[:6].astype(float).copy()
    # Clamp warm-start values from a previous action cleanly inside both the
    # model joint ranges and the live SQLite joint limits before constructing
    # mink.Configuration / ConfigurationLimit.
    for idx, name in enumerate(ARM_JOINT_NAMES):
        lo, hi = -math.inf, math.inf
        lim = joint_rows.get(name)
        if lim is not None:
            lo, hi = max(lo, float(lim.lower_rad)), min(hi, float(lim.upper_rad))
        jid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name))
        if jid >= 0 and bool(model.jnt_limited[jid]):
            lo = max(lo, float(model.jnt_range[jid, 0]))
            hi = min(hi, float(model.jnt_range[jid, 1]))
        if math.isfinite(lo) and math.isfinite(hi) and lo <= hi:
            seed_arm[idx] = float(np.clip(seed_arm[idx], lo, hi))
    q_full = _seed_full_q(model, seed_arm)
    conf = mink.Configuration(model, q=q_full)

    task = mink.FrameTask(
        IK_SITE_NAME,
        "site",
        position_cost=float(position_cost),
        orientation_cost=float(orientation_cost),
        gain=1.0,
        lm_damping=0.0,
    )
    target_transform = mink.SE3.from_rotation_and_translation(
        mink.SO3.from_matrix(target_rot),
        target_pos,
    )
    task.set_target(target_transform)

    posture = mink.PostureTask(model, cost=float(posture_cost))
    posture.set_target(q_full.copy())

    limits: list[Any] = []
    try:
        limits.append(mink.ConfigurationLimit(model))
    except Exception:
        pass
    velocity_map: dict[str, float] = {}
    for name in ARM_JOINT_NAMES:
        joint = joint_rows.get(name)
        joint_cap = joint.velocity_rad_s if joint is not None else rules["max_joint_vel_rad_s"]
        velocity_map[name] = max(
            1e-4, min(float(rules["max_joint_vel_rad_s"]), float(joint_cap))
        )
    try:
        limits.append(mink.VelocityLimit(model, velocity_map))
    except Exception:
        pass
    if use_collision_avoidance:
        collision_limit = _make_collision_limit(model, frames)
        if collision_limit is not None:
            limits.append(collision_limit)

    max_vel = float(rules["max_joint_vel_rad_s"])
    # Per-iteration integrated delta is bounded by both solver stability and
    # the live SQLite velocity cap.
    max_step = float(max_joint_step_rad)
    arm_qpos_adr = frames.arm_qpos_adr
    arm_dof_adr = frames.arm_dof_adr
    last_position = np.asarray(conf.q[:0], dtype=float)
    last_rotation = np.eye(3)
    last_err = float("inf")
    last_ori_err = float("inf")
    last_exc: Optional[Exception] = None

    for iteration in range(int(max_iters)):
        position, rotation = _current_pose_from_conf(conf)
        last_position, last_rotation = position, rotation
        last_err = float(np.linalg.norm(position - target_pos))
        last_ori_err = rotation_angle_deg(rotation, target_rot)
        if last_err <= pos_tol and last_ori_err <= ori_tol:
            break
        try:
            velocity = mink.solve_ik(
                conf,
                [task, posture],
                dt=float(dt),
                solver=solver,
                damping=1e-2,
                limits=limits,
            )
        except Exception as exc:  # NoSolutionFound or solver-specific failure
            last_exc = exc
            break
        delta = np.asarray(velocity, dtype=float) * float(dt)
        # Bound the arm's tangent step; never integrate free-object or gripper
        # DoFs from a Cartesian IK solve.
        mask_velocity = np.zeros_like(velocity, dtype=float)
        arm_delta = delta[arm_dof_adr]
        arm_delta = np.clip(arm_delta, -max_step, max_step)
        cap_delta = max_vel * float(dt)
        arm_delta = np.clip(arm_delta, -max(cap_delta, 0.02), max(cap_delta, 0.02))
        mask_velocity[arm_dof_adr] = arm_delta / float(dt)
        try:
            conf.integrate_inplace(mask_velocity, float(dt))
        except Exception as exc:
            last_exc = exc
            break
        # Guard against leaving the live SQLite joint range during iteration.
        if arm_qpos_adr:
            clipped = False
            for name, adr in zip(ARM_JOINT_NAMES, arm_qpos_adr):
                lim = joint_rows.get(name)
                if lim is None:
                    continue
                if conf.q[adr] < lim.lower_rad:
                    conf.q[adr] = lim.lower_rad
                    clipped = True
                elif conf.q[adr] > lim.upper_rad:
                    conf.q[adr] = lim.upper_rad
                    clipped = True
            if clipped:
                conf.update()

    position, rotation = _current_pose_from_conf(conf)
    last_position, last_rotation = position, rotation
    last_err = float(np.linalg.norm(position - target_pos))
    last_ori_err = rotation_angle_deg(rotation, target_rot)
    q_arm = np.array([conf.q[adr] for adr in arm_qpos_adr], dtype=float)
    converged = last_err <= pos_tol + 1e-9 and last_ori_err <= ori_tol + 1e-9

    # Validate live joint limits even if IK converged numerically.
    try:
        rdb.validate_joint_trajectory(conn_use, q_arm)
    except rdb.SafetyError:
        raise
    if not converged:
        details: dict[str, Any] = {
            "position_error_m": last_err,
            "orientation_error_deg": last_ori_err,
            "position_tolerance_m": pos_tol,
            "orientation_tolerance_deg": ori_tol,
            "target_position_m": [float(v) for v in target_pos],
            "iterations": int(max_iters),
        }
        if last_exc is not None:
            details["solver_error"] = f"{type(last_exc).__name__}: {last_exc}"
        raise IKUnreachableError(
            f"IK did not converge: pos_err={last_err:.4f} m, "
            f"ori_err={last_ori_err:.3f} deg",
            **details,
        )
    return IKResult(
        q=q_arm,
        q_full=np.asarray(conf.q, dtype=float).copy(),
        position_m=last_position,
        orientation_matrix=last_rotation,
        orientation_rpy_deg=rotation_matrix_to_rpy_deg(last_rotation),
        position_error_m=last_err,
        orientation_error_deg=last_ori_err,
        iterations=iteration + 1,
        converged=True,
        position_cost=float(position_cost),
        orientation_cost=float(orientation_cost),
    )


# Short aliases used by tests and scripts.
solve_ik = solve_ik_pose


class IKPlanner:
    """Reusable mink IK front-end bound to one engine and live database."""

    def __init__(
        self,
        engine: Optional[RoboticsEngine] = None,
        *,
        conn: Optional[sqlite3.Connection] = None,
        position_cost: float = IK_POSITION_COST,
        orientation_cost: float = IK_ORIENTATION_COST,
        posture_cost: float = IK_POSTURE_COST,
    ) -> None:
        self.engine = engine
        self._owns_engine = engine is None
        if engine is None:
            self.engine = RoboticsEngine(conn=conn)
        self.conn = conn if conn is not None else self.engine.conn
        self.position_cost = float(position_cost)
        self.orientation_cost = float(orientation_cost)
        self.posture_cost = float(posture_cost)

    def solve(
        self,
        target_position: Sequence[float],
        target_rotation: Any = None,
        *,
        q_init: Optional[Sequence[float]] = None,
        **kwargs: Any,
    ) -> IKResult:
        if q_init is None and self.engine is not None:
            q_init = self.engine.joint_positions
        return solve_ik_pose(
            self.engine,
            target_position,
            target_rotation,
            q_init=q_init,
            conn=self.conn,
            position_cost=kwargs.pop("position_cost", self.position_cost),
            orientation_cost=kwargs.pop("orientation_cost", self.orientation_cost),
            posture_cost=kwargs.pop("posture_cost", self.posture_cost),
            **kwargs,
        )

    solve_pose = solve
    solve_ik = solve

    def check_feasible(
        self,
        target_position: Sequence[float],
        target_rotation: Any = None,
        **kwargs: Any,
    ) -> bool:
        try:
            self.solve(target_position, target_rotation, **kwargs)
            return True
        except rdb.SafetyError:
            return False


def check_ik_accuracy(result: IKResult, target_position: Sequence[float],
                      target_rotation: Any = None) -> dict[str, float]:
    """Return measured residuals for an IK result against a target."""
    pos = np.asarray(target_position, dtype=float)
    rot = _resolve_target_rotation(target_rotation)
    return {
        "position_error_m": float(np.linalg.norm(result.position_m - pos)),
        "orientation_error_deg": rotation_angle_deg(result.orientation_matrix, rot),
    }
