"""Deterministic execution of canonical 3D robot actions.

Every action goes through the strict validator (schema -> live SQLite/mjData
resolution -> 3D safety -> mink IK), then a jerk-limited ruckig trajectory and
a MuJoCo rollout, and finally a strict numeric postcondition check.  Blocked or
failed actions raise ``RoboticsValidationError``/``SafetyError`` with stable
codes; :func:`execute_action_safe` converts them into structured results for
the controller.
"""

from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from .actions import RobotAction, coerce_action
from .validator import (
    POSTCONDITION_OBJECT_TOL_M,
    POSTCONDITION_ORIENTATION_TOL_DEG,
    POSTCONDITION_POSITION_TOL_M,
    ResolvedAction,
    resolve_action,
    validate_action_safety,
    validate_ik_feasible,
    validate_postcondition,
    verify_postcondition,
)
from ..db import robotics_db as rdb
from ..sim.engine import (
    RoboticsEngine,
    rotation_angle_deg,
    rotation_matrix_to_rpy_deg,
)
from ..sim.ik_planner import solve_ik_pose
from ..sim.scene import ARM_JOINT_NAMES, HOME_Q
from ..sim.trajectory import (
    JointTrajectory,
    RolloutResult,
    plan_joint_trajectory,
    rollout_joint_trajectory,
)


@dataclass
class ActionExecutionResult:
    action: dict[str, Any]
    action_json: str
    kind: str
    status: str = "ok"
    motion_executed: bool = False
    blocked: bool = False
    error_code: str = ""
    message: str = ""
    resolved: Optional[dict[str, Any]] = None
    target_position_m: Optional[list[float]] = None
    target_orientation_rpy_deg: Optional[list[float]] = None
    trajectory_duration_s: float = 0.0
    trajectory_samples: int = 0
    time_scale: float = 1.0
    ik: list[dict[str, Any]] = field(default_factory=list)
    rollout: Optional[dict[str, Any]] = None
    checks: dict[str, Any] = field(default_factory=dict)
    collision_events: list[dict[str, Any]] = field(default_factory=list)
    object_pose_after: Optional[dict[str, Any]] = None
    state_block: str = ""
    state: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": dict(self.action),
            "action_json": self.action_json,
            "kind": self.kind,
            "status": self.status,
            "motion_executed": bool(self.motion_executed),
            "blocked": bool(self.blocked),
            "error_code": self.error_code,
            "message": self.message,
            "resolved": self.resolved,
            "target_position_m": self.target_position_m,
            "target_orientation_rpy_deg": self.target_orientation_rpy_deg,
            "trajectory_duration_s": float(self.trajectory_duration_s),
            "trajectory_samples": int(self.trajectory_samples),
            "time_scale": float(self.time_scale),
            "ik": list(self.ik),
            "rollout": self.rollout,
            "checks": dict(self.checks),
            "collision_events": list(self.collision_events),
            "object_pose_after": self.object_pose_after,
            "state_block": self.state_block,
        }


def _summary_rollout(res: RolloutResult) -> dict[str, Any]:
    return {
        "final_q": [float(v) for v in res.final_q],
        "final_dq": [float(v) for v in res.final_dq],
        "final_ee_position_m": [float(v) for v in res.final_ee_position_m],
        "final_ee_rpy_deg": [float(v) for v in res.final_ee_rpy_deg],
        "final_gripper_open_pct": float(res.final_gripper_open_pct),
        "target_position_m": (
            [float(v) for v in res.target_position_m]
            if res.target_position_m is not None else None
        ),
        "final_position_error_m": float(res.final_position_error_m),
        "final_orientation_error_deg": float(res.final_orientation_error_deg),
        "max_tracking_position_error_m": float(res.max_tracking_position_error_m),
        "collision_events": list(res.collision_events),
        "frames_ee_positions_count": len(res.frames_ee_positions),
        "frames_ee_positions": [
            [float(v) for v in p] for p in res.frames_ee_positions[:12]
        ],
        "attached_object": res.attached_object,
        "released_object": res.released_object,
        "steps": int(res.steps),
        "object_pose": res.object_pose,
        "throw_release_position_m": res.throw_release_position_m,
        "throw_release_velocity_m_s": res.throw_release_velocity_m_s,
        "throw_target_m": res.throw_target_m,
    }


def _trajectory_summary(traj: JointTrajectory) -> dict[str, Any]:
    return {
        "duration_s": float(traj.duration),
        "samples": len(traj),
        "waypoint_indices": [int(i) for i in traj.waypoint_indices],
        "phase_labels": list(traj.phase_labels),
        "time_scale": float(traj.metadata.get("time_scale", 1.0)),
        "max_joint_velocity_rad_s": (
            float(np.max(np.abs(traj.dq))) if traj.dq.size else 0.0
        ),
        "max_joint_acceleration_rad_s2": (
            float(np.max(np.abs(traj.ddq))) if traj.ddq.size else 0.0
        ),
        "metadata": {
            k: v for k, v in traj.metadata.items()
            if k in ("dt", "time_scale", "limits")
        },
    }


def _base_result(
    action: RobotAction,
    engine: RoboticsEngine,
) -> ActionExecutionResult:
    return ActionExecutionResult(
        action=action.to_dict(),
        action_json=action.to_json(),
        kind=action.action,
        state=engine.get_state(),
        state_block=engine.format_state_block(),
    )


def _corrective_settle(
    engine: RoboticsEngine,
    resolved: ResolvedAction,
    *,
    extra_steps: int = 320,
) -> dict[str, Any] | None:
    """One closed-loop correction if the settled EE residual is just above tolerance."""
    if resolved.target_position_m is None or resolved.target_orientation_matrix is None:
        return None
    try:
        result = solve_ik_pose(
            engine,
            resolved.target_position_m,
            resolved.target_orientation_matrix,
            q_init=engine.joint_positions,
            conn=engine.conn,
        )
    except rdb.RoboticsValidationError:
        return None
    engine.command_arm(result.q)
    engine.step(int(extra_steps), gravity_compensation=True)
    return {
        "corrective_ik_position_error_m": float(result.position_error_m),
        "corrective_ik_orientation_error_deg": float(result.orientation_error_deg),
        "corrective_steps": int(extra_steps),
    }


def execute_action(
    action: Any,
    engine: Optional[RoboticsEngine] = None,
    conn: Optional[sqlite3.Connection] = None,
    *,
    dt: float = 0.02,
    settle_steps: int = 220,
    physics_substeps: Optional[int] = None,
    allow_correction: bool = True,
) -> ActionExecutionResult:
    """Validate, plan, roll out, and verify one canonical 3D action."""
    own_engine = engine is None
    if engine is None:
        engine = RoboticsEngine(conn=conn)
    conn_use = conn if conn is not None else engine.conn
    act = coerce_action(action)
    result = _base_result(act, engine)

    if act.action == "stop":
        result.status = "stopped"
        result.message = "Motion stopped; no further command was executed."
        result.motion_executed = False
        result.checks = {"ok": True, "stopped": True}
        return result
    if act.action == "query_state":
        result.status = "ok"
        result.message = "Robot state queried without motion."
        result.motion_executed = False
        result.checks = {"ok": True, "query_only": True}
        return result

    # 1) Resolve -> live 3D safety -> full mink IK.  All checks happen before
    #    any physics stepping, so blocked actions cannot partially move.
    resolved = resolve_action(act, engine, conn_use)
    safety_report = validate_action_safety(resolved, engine, conn_use)
    validate_ik_feasible(resolved, engine, conn_use)
    result.resolved = resolved.to_dict()
    result.ik = [
        {
            "q": [float(v) for v in r.q],
            "position_error_m": float(r.position_error_m),
            "orientation_error_deg": float(r.orientation_error_deg),
            "iterations": int(r.iterations),
            "converged": bool(r.converged),
        }
        for r in resolved.ik_results
    ]
    result.target_position_m = (
        [float(v) for v in resolved.target_position_m]
        if resolved.target_position_m is not None else None
    )
    result.target_orientation_rpy_deg = (
        [float(v) for v in rotation_matrix_to_rpy_deg(resolved.target_orientation_matrix)]
        if resolved.target_orientation_matrix is not None else None
    )

    # 2) Execute per action family.
    if act.action == "set_gripper":
        engine.set_gripper_open_pct(float(resolved.gripper_open_pct))
        engine.step(160, gravity_compensation=True)
        checks = verify_postcondition(resolved, engine)
        validate_postcondition(resolved, engine)
        result.checks = checks
        result.motion_executed = True
        result.message = "Gripper actuated within force and opening postconditions."
        result.state = engine.get_state(conn=conn_use)
        result.state_block = engine.format_state_block(result.state)
        return result

    if act.action in ("move_joints", "home"):
        assert resolved.joint_target is not None
        if resolved.gripper_open_pct is not None:
            engine.set_gripper_open_pct(float(resolved.gripper_open_pct))
        q_start = engine.joint_positions
        # Re-validate the target under live rules (already done in safety gate).
        rdb.validate_joint_trajectory(conn_use, resolved.joint_target)
        traj = plan_joint_trajectory(
            conn_use,
            q_start,
            [resolved.joint_target],
            dt=float(dt),
            phase_labels=["joint_move" if act.action == "move_joints" else "home"],
            validate_safety=True,
        )
        rdb.validate_motion_safety(
            conn_use, joint_positions=traj.q, joint_velocities=traj.dq
        )
        rollout = rollout_joint_trajectory(
            engine,
            traj,
            target_position=None,
            target_orientation=None,
            physics_dt=physics_substeps or 0.002,
            settle_steps=int(settle_steps),
            monitor_collisions=True,
            gravity_compensation=True,
        )
        checks = verify_postcondition(
            resolved,
            engine,
            collision_events=rollout.collision_events,
        )
        if not checks["ok"] and allow_correction and resolved.joint_target is not None:
            engine.command_arm(resolved.joint_target)
            engine.step(320, gravity_compensation=True)
            checks = verify_postcondition(
                resolved, engine, collision_events=rollout.collision_events
            )
        if not checks["ok"]:
            raise rdb.RoboticsValidationError(
                rdb.POSTCONDITION_FAILED,
                "; ".join(checks["errors"]),
                checks=checks,
            )
        result.checks = checks
        result.rollout = _summary_rollout(rollout)
        result.trajectory_duration_s = float(traj.duration)
        result.trajectory_samples = len(traj)
        result.time_scale = float(traj.metadata.get("time_scale", 1.0))
        result.collision_events = list(rollout.collision_events)
        result.motion_executed = True
        result.message = f"{act.action} verified in MuJoCo rollout."
        result.state = engine.get_state(conn=conn_use)
        result.state_block = engine.format_state_block(result.state)
        return result

    if act.action in ("pick_place_3d", "pick_throw_3d"):
        assert resolved.pick_place is not None
        plan = resolved.pick_place
        obj_name = str(resolved.metadata["object_name"])
        q_waypoints = [r.q for r in resolved.ik_results]
        traj = plan_joint_trajectory(
            conn_use,
            engine.joint_positions,
            q_waypoints,
            dt=float(dt),
            phase_labels=plan.phase_labels,
            validate_safety=True,
        )
        rdb.validate_motion_safety(
            conn_use, joint_positions=traj.q, joint_velocities=traj.dq
        )
        is_throw = bool(plan.is_throw)
        grasp_idx = traj.waypoint_indices[plan.grasp_waypoint_index] + 1
        # Close the jaws to the object's width (not 0% full squeeze) at the
        # same control step where the object is attached.  Commanding full
        # closure while the object was still free pushed it off-centre and
        # produced 100-180 N contact spikes once it was frozen in place.
        grasp_hold_pct = engine.grasp_open_pct_for_object(obj_name)
        if is_throw:
            # Release at the exact rest-to-rest release waypoint; the gripper
            # opens shortly beforehand while the cube remains kinematically
            # carried, so the pads are clear when velocity is assigned.
            release_idx = traj.waypoint_indices[plan.release_waypoint_index]
            pre_open_idx = max(grasp_idx + 1, release_idx - 24)
            gripper_schedule = [
                (0, 100.0),
                (grasp_idx, grasp_hold_pct),
                (pre_open_idx, 100.0),
            ]
        else:
            release_idx = traj.waypoint_indices[plan.release_waypoint_index] + 1
            gripper_schedule = [
                (0, 100.0),
                (grasp_idx, grasp_hold_pct),
                (release_idx, 100.0),
            ]
        rollout = rollout_joint_trajectory(
            engine,
            traj,
            gripper_open_pct=100.0,
            target_position=resolved.target_position_m,
            target_orientation=resolved.target_orientation_matrix,
            physics_dt=physics_substeps or 0.002,
            settle_steps=max(int(settle_steps), 520) if is_throw else int(settle_steps),
            monitor_collisions=True,
            attach_object=obj_name,
            attach_at_index=grasp_idx,
            release_at_index=release_idx,
            release_velocity_m_s=None,
            release_target_position_m=(
                plan.place_position if is_throw else None
            ),
            release_vz_m_s=float(
                plan.metadata.get("release_vz_m_s", 0.12)
            ),
            release_settle_steps=80 if is_throw else 0,
            gripper_schedule=gripper_schedule,
            gravity_compensation=True,
        )
        obj_pose_after = engine.object_pose(obj_name)
        checks = verify_postcondition(
            resolved,
            engine,
            collision_events=rollout.collision_events,
            object_target_position=plan.place_position,
            object_pose=obj_pose_after,
        )
        throw_extra: dict[str, Any] = {}
        if is_throw:
            throw_extra = {
                "throw_planned_release_point_m": list(
                    plan.release_position_m or []
                ),
                "throw_planned_release_velocity_m_s": list(
                    plan.throw_velocity_m_s or []
                ),
                "throw_release_point_m": list(
                    rollout.throw_release_position_m or []
                ),
                "throw_release_velocity_m_s": list(
                    rollout.throw_release_velocity_m_s or []
                ),
                "throw_target_m": list(plan.place_position),
            }
            checks.update(throw_extra)
        if not checks["ok"] and allow_correction:
            # One corrective re-solve only affects the final arm pose; never
            # re-grasp or move the released object.
            extra = _corrective_settle(engine, resolved)
            if extra:
                checks = verify_postcondition(
                    resolved,
                    engine,
                    collision_events=rollout.collision_events,
                    object_target_position=plan.place_position,
                    object_pose=engine.object_pose(obj_name),
                )
                checks["correction"] = extra
                if throw_extra:
                    checks.update(throw_extra)
        if not checks["ok"]:
            raise rdb.RoboticsValidationError(
                rdb.POSTCONDITION_FAILED,
                "; ".join(checks["errors"]),
                checks=checks,
                placement=obj_pose_after,
            )
        result.checks = checks
        result.rollout = _summary_rollout(rollout)
        result.trajectory_duration_s = float(traj.duration)
        result.trajectory_samples = len(traj)
        result.time_scale = float(traj.metadata.get("time_scale", 1.0))
        result.collision_events = list(rollout.collision_events)
        result.object_pose_after = obj_pose_after
        result.motion_executed = True
        if is_throw:
            result.message = (
                f"pick_throw_3d verified: {obj_name} thrown into "
                f"{plan.target_name} at "
                f"{[round(float(v), 4) for v in obj_pose_after['centroid_m']]}"
            )
        else:
            result.message = (
                f"pick_place_3d verified: {obj_name} placed at "
                f"{[round(float(v), 4) for v in obj_pose_after['centroid_m']]}"
            )
        result.state = engine.get_state(conn=conn_use)
        result.state_block = engine.format_state_block(result.state)
        return result

    if act.action in ("move_ee_delta_3d", "move_ee_pose_3d", "approach_object_3d"):
        q_waypoints = [r.q for r in resolved.ik_results]
        traj = plan_joint_trajectory(
            conn_use,
            engine.joint_positions,
            q_waypoints,
            dt=float(dt),
            phase_labels=[act.action] * len(q_waypoints),
            validate_safety=True,
        )
        rdb.validate_motion_safety(
            conn_use, joint_positions=traj.q, joint_velocities=traj.dq
        )
        rollout = rollout_joint_trajectory(
            engine,
            traj,
            target_position=resolved.target_position_m,
            target_orientation=resolved.target_orientation_matrix,
            physics_dt=physics_substeps or 0.002,
            settle_steps=int(settle_steps),
            monitor_collisions=True,
            gravity_compensation=True,
        )
        checks = verify_postcondition(
            resolved, engine, collision_events=rollout.collision_events
        )
        correction = None
        if not checks["ok"] and allow_correction:
            correction = _corrective_settle(engine, resolved)
            if correction:
                checks = verify_postcondition(
                    resolved, engine, collision_events=rollout.collision_events
                )
                checks["correction"] = correction
        if not checks["ok"]:
            raise rdb.RoboticsValidationError(
                rdb.POSTCONDITION_FAILED,
                "; ".join(checks["errors"]),
                checks=checks,
            )
        result.checks = checks
        result.rollout = _summary_rollout(rollout)
        result.trajectory_duration_s = float(traj.duration)
        result.trajectory_samples = len(traj)
        result.time_scale = float(traj.metadata.get("time_scale", 1.0))
        result.collision_events = list(rollout.collision_events)
        result.motion_executed = True
        result.message = f"{act.action} verified within 5 mm / 3 deg postconditions."
        result.state = engine.get_state(conn=conn_use)
        result.state_block = engine.format_state_block(result.state)
        return result

    raise rdb.RoboticsValidationError(
        rdb.INVALID_ACTION, f"cannot execute action {act.action!r}"
    )


# Alias used in tests/scripts.
run_action = execute_action


def execute_action_safe(
    action: Any,
    engine: Optional[RoboticsEngine] = None,
    conn: Optional[sqlite3.Connection] = None,
    **kwargs: Any,
) -> ActionExecutionResult:
    """Execute and convert validation/safety errors into a blocked result."""
    own_engine = engine is None
    if engine is None:
        engine = RoboticsEngine(conn=conn)
    act_kind = "unknown"
    action_dict: dict[str, Any] = {}
    action_json = ""
    try:
        act = coerce_action(action)
        act_kind = act.action
        action_dict = act.to_dict()
        action_json = act.to_json()
    except rdb.RoboticsValidationError as exc:
        return ActionExecutionResult(
            action=action_dict,
            action_json=action_json,
            kind=act_kind,
            status="blocked",
            blocked=True,
            error_code=exc.code,
            message=exc.message,
            state_block=engine.format_state_block(),
            state=engine.get_state(),
        )
    try:
        return execute_action(act, engine=engine, conn=conn, **kwargs)
    except rdb.RoboticsValidationError as exc:
        result = ActionExecutionResult(
            action=action_dict,
            action_json=action_json,
            kind=act_kind,
            status="blocked",
            blocked=True,
            error_code=exc.code,
            message=exc.message,
            checks=dict(exc.details.get("checks", {})) if exc.details else {},
            state_block=engine.format_state_block(),
            state=engine.get_state(),
        )
        return result
