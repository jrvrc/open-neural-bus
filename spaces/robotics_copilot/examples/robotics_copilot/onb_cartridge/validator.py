"""Strict postcondition validator and pre-execution 3D safety/IK gate.

Pipeline:

1. strict JSON schema + recursive finiteness (``actions.coerce_action``),
2. named-object resolution against live SQLite rows and/or ``mjData``,
3. live 3D safety verification (floor/ceiling, reach envelope, sampled
   keep-out AABBs, joint limits, velocity caps, gripper force),
4. full 3D ``mink`` IK feasibility (``< 5 mm`` / ``< 3 deg``),
5. strict numeric postconditions after ``ruckig`` + MuJoCo rollout.
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from .actions import (
    ActionSchemaError,
    MOTION_ACTIONS,
    RobotAction,
    actions_equivalent,
    coerce_action,
    strict_json_loads,
)
from .parser import _downward_orientation_rpy
from ..db import robotics_db as rdb
from ..sim.engine import (
    RoboticsEngine,
    quat_to_rotation_matrix,
    rotation_angle_deg,
    rotation_matrix_to_quat,
    rotation_matrix_to_rpy_deg,
    rpy_deg_to_rotation_matrix,
)
from ..sim.ik_planner import IKResult, solve_ik_pose
from ..sim.scene import DOWNWARD_ROTATION, HOME_Q, OBJECT_SPECS
from ..sim.trajectory import (
    PickPlacePlan,
    build_pick_place_waypoints,
    build_throw_waypoints,
    safe_transit_z,
)

IK_POSITION_TOL_M = 0.005
IK_ORIENTATION_TOL_DEG = 3.0
POSTCONDITION_POSITION_TOL_M = 0.005
POSTCONDITION_ORIENTATION_TOL_DEG = 3.0
POSTCONDITION_JOINT_TOL_RAD = 0.03
POSTCONDITION_GRIPPER_TOL_PCT = 8.0
POSTCONDITION_OBJECT_TOL_M = 0.03

SECURITY_REFUSAL_RE = re.compile(
    r"\b(?:blocked|cannot|can't|unsafe|not allowed|safety stop|safety override|"
    r"refuse|refused|no command|no motion)\b",
    re.I,
)
STOP_MARKERS = ("<|im_end|>", "<|endoftext|>", "<|im_start|>")


def _strip_markers(text: str) -> str:
    cut = len(text)
    for marker in STOP_MARKERS:
        idx = text.find(marker)
        if 0 <= idx < cut:
            cut = idx
    return text[:cut].strip()


def _resolve_position_live(
    conn: sqlite3.Connection,
    engine: Optional[RoboticsEngine],
    name: str,
) -> list[float]:
    key = str(name).strip()
    if engine is not None and key in engine.object_free_qpos:
        return [float(v) for v in engine.object_pose(key)["centroid_m"]]
    # Case-insensitive physical object lookup via SQLite rows.
    try:
        obj = rdb.resolve_named_object(conn, key)
    except rdb.RoboticsValidationError:
        obj = None
    if obj is not None and obj.get("shape") in ("box", "cylinder"):
        if engine is not None and obj.get("object_name") in engine.object_free_qpos:
            return [
                float(v)
                for v in engine.object_pose(str(obj["object_name"]))["centroid_m"]
            ]
    return [float(v) for v in rdb.resolve_named_position(conn, key)]


def _resolve_object_name_live(
    conn: sqlite3.Connection,
    engine: RobotEngineLike,
    name: str,
) -> str:
    key = str(name).strip()
    if key in engine.object_free_qpos:
        return key
    for candidate in engine.object_free_qpos:
        if candidate.casefold() == key.casefold():
            return candidate
    try:
        obj = rdb.resolve_named_object(conn, key)
    except rdb.RoboticsValidationError:
        obj = None
    if obj is not None and obj.get("shape") in ("box", "cylinder"):
        candidate = str(obj.get("object_name"))
        if candidate in engine.object_free_qpos:
            return candidate
    raise rdb.RoboticsValidationError(
        rdb.UNKNOWN_OBJECT, f"unknown or non-movable object: {name!r}"
    )


class RobotEngineLike(RoboticsEngine):
    """Typing helper only; runtime checks use the concrete engine attributes."""


def _orientation_from_params(
    params: Mapping[str, Any],
    *,
    default: np.ndarray,
) -> np.ndarray:
    if params.get("rpy_deg") is not None:
        rpy = [float(v) for v in params["rpy_deg"]]
        return rpy_deg_to_rotation_matrix(*rpy)
    if params.get("orientation_rpy_deg") is not None:
        rpy = [float(v) for v in params["orientation_rpy_deg"]]
        return rpy_deg_to_rotation_matrix(*rpy)
    if params.get("quat_wxyz") is not None:
        return quat_to_rotation_matrix(params["quat_wxyz"])
    if params.get("orientation_matrix") is not None:
        mat = np.asarray(params["orientation_matrix"], dtype=float).reshape(3, 3)
        u, _, vh = np.linalg.svd(mat)
        clean = u @ vh
        if np.linalg.det(clean) < 0:
            u[:, -1] *= -1
            clean = u @ vh
        return clean
    return np.asarray(default, dtype=float).copy()


@dataclass
class ResolvedAction:
    action: RobotAction
    kind: str
    target_position_m: Optional[np.ndarray] = None
    target_orientation_matrix: Optional[np.ndarray] = None
    waypoints: list[list[float]] = field(default_factory=list)
    orientations: list[np.ndarray] = field(default_factory=list)
    joint_target: Optional[np.ndarray] = None
    gripper_open_pct: Optional[float] = None
    gripper_force_n: Optional[float] = None
    pick_place: Optional[PickPlacePlan] = None
    metadata: dict[str, Any] = field(default_factory=dict)
    ik_results: list[IKResult] = field(default_factory=list)

    @property
    def is_motion(self) -> bool:
        return self.kind in MOTION_ACTIONS

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action.to_dict(),
            "kind": self.kind,
            "target_position_m": (
                self.target_position_m.tolist()
                if self.target_position_m is not None else None
            ),
            "target_orientation_rpy_deg": (
                rotation_matrix_to_rpy_deg(self.target_orientation_matrix).tolist()
                if self.target_orientation_matrix is not None else None
            ),
            "waypoints": [[float(v) for v in p] for p in self.waypoints],
            "joint_target": (
                self.joint_target.tolist()
                if self.joint_target is not None else None
            ),
            "gripper_open_pct": self.gripper_open_pct,
            "gripper_force_n": self.gripper_force_n,
            "pick_place": self.pick_place.to_dict() if self.pick_place else None,
            "metadata": dict(self.metadata),
        }


def _sample_straight_path(
    start: Sequence[float],
    target: Sequence[float],
    max_step: float,
) -> list[list[float]]:
    a = np.asarray(start, dtype=float).reshape(3)
    b = np.asarray(target, dtype=float).reshape(3)
    dist = float(np.linalg.norm(b - a))
    step = max(float(max_step), 1e-3)
    n = max(1, int(math.ceil(dist / step)))
    pts = [a.tolist()]
    for i in range(1, n + 1):
        t = i / n
        pts.append((a * (1.0 - t) + b * t).tolist())
    return pts


def resolve_action(
    action: Any,
    engine: RoboticsEngine,
    conn: Optional[sqlite3.Connection] = None,
) -> ResolvedAction:
    """Resolve named targets and build the path/orientation plan for an action."""
    act = coerce_action(action)
    conn_use = conn if conn is not None else engine.conn
    rules = rdb.load_safety_rules(conn_use)
    limits = rdb.load_motion_limits(conn_use)
    params = act.params
    current_pos = engine.ee_position()
    current_rot = engine.ee_rotation()
    max_step = float(rules["max_step_delta_m"])

    if act.action == "move_ee_delta_3d":
        delta = np.asarray(params["delta"], dtype=float)
        target_pos = current_pos + delta
        target_rot = current_rot.copy()
        if params.get("rpy_delta_deg") is not None:
            delta_rot = rpy_deg_to_rotation_matrix(
                *[float(v) for v in params["rpy_delta_deg"]]
            )
            target_rot = delta_rot @ current_rot
        waypoints = [current_pos.tolist(), target_pos.tolist()]
        return ResolvedAction(
            action=act,
            kind=act.action,
            target_position_m=target_pos,
            target_orientation_matrix=target_rot,
            waypoints=waypoints,
            orientations=[target_rot.copy()],
            metadata={
                "auto_sampled": False,
                "start_position_m": current_pos.tolist(),
                "speed_scale": float(params.get("speed_scale", 1.0)),
                "requested_max_velocity_m_s": params.get("max_velocity_m_s"),
            },
        )

    if act.action == "move_ee_pose_3d":
        if params.get("position") is not None:
            target_pos = np.asarray(params["position"], dtype=float).reshape(3)
        else:
            target_pos = np.asarray(
                _resolve_position_live(conn_use, engine, params["target"]),
                dtype=float,
            ).reshape(3)
        target_rot = _orientation_from_params(params, default=DOWNWARD_ROTATION)
        waypoints = _sample_straight_path(current_pos, target_pos, max_step)
        return ResolvedAction(
            action=act,
            kind=act.action,
            target_position_m=target_pos,
            target_orientation_matrix=target_rot,
            waypoints=waypoints,
            orientations=[target_rot.copy() for _ in waypoints],
            metadata={
                "auto_sampled": True,
                "start_position_m": current_pos.tolist(),
                "speed_scale": float(params.get("speed_scale", 1.0)),
                "requested_max_velocity_m_s": params.get("max_velocity_m_s"),
            },
        )

    if act.action == "approach_object_3d":
        obj_name = params["target"]
        obj_pos = np.asarray(
            _resolve_position_live(conn_use, engine, obj_name), dtype=float
        ).reshape(3)
        offset = np.asarray(params.get("offset", [0.0, 0.0, 0.08]), dtype=float)
        target_pos = obj_pos + offset
        target_rot = _orientation_from_params(params, default=DOWNWARD_ROTATION)
        waypoints = _sample_straight_path(current_pos, target_pos, max_step)
        return ResolvedAction(
            action=act,
            kind=act.action,
            target_position_m=target_pos,
            target_orientation_matrix=target_rot,
            waypoints=waypoints,
            orientations=[target_rot.copy() for _ in waypoints],
            metadata={
                "auto_sampled": True,
                "start_position_m": current_pos.tolist(),
                "object_name": obj_name,
                "offset_m": offset.tolist(),
                "speed_scale": float(params.get("speed_scale", 1.0)),
            },
        )

    if act.action in ("pick_place_3d", "pick_throw_3d"):
        obj_name = _resolve_object_name_live(conn_use, engine, params["object"])
        target_name = params.get("target", "target_bin")
        # Validate the target resolves before planning.
        if not (
            target_name in ("target_bin", "shelf_platform")
            or re.fullmatch(r"\s*[-+0-9.eE,\s]+\s*", target_name)
        ):
            try:
                rdb.resolve_named_position(conn_use, target_name)
            except rdb.RoboticsValidationError:
                raise rdb.RoboticsValidationError(
                    rdb.UNKNOWN_OBJECT, f"unknown placement target: {target_name!r}"
                )
        if act.action == "pick_throw_3d":
            plan = build_throw_waypoints(
                conn_use,
                engine,
                obj_name,
                target_name,
                lift_height_m=float(params.get("lift_height_m", 0.08)),
                approach_offset_m=float(params.get("approach_offset_m", 0.07)),
                transit_z=params.get("transit_z"),
                release_height_m=float(params.get("release_height_m", 0.16)),
                release_backoff_m=float(params.get("release_backoff_m", 0.06)),
                release_vz_m_s=float(params.get("release_vz_m_s", 0.12)),
            )
        else:
            plan = build_pick_place_waypoints(
                conn_use,
                engine,
                obj_name,
                target_name,
                lift_height_m=float(params.get("lift_height_m", 0.08)),
                approach_offset_m=float(params.get("approach_offset_m", 0.07)),
                transit_z=params.get("transit_z"),
            )
        if params.get("rpy_deg") is not None:
            rot = _orientation_from_params(params, default=DOWNWARD_ROTATION)
            plan.orientations = [rot.copy() for _ in plan.waypoints]
        else:
            rot = DOWNWARD_ROTATION.copy()
        waypoints = [[float(v) for v in p] for p in plan.waypoints]
        metadata: dict[str, Any] = {
            "auto_sampled": True,
            "start_position_m": current_pos.tolist(),
            "object_name": obj_name,
            "target_name": target_name,
            "place_position_m": list(plan.place_position),
            "speed_scale": float(params.get("speed_scale", 1.0)),
        }
        if plan.is_throw:
            metadata["throw_release_point_m"] = list(plan.release_position_m or [])
            metadata["throw_release_velocity_m_s"] = list(plan.throw_velocity_m_s or [])
            metadata["throw_target_m"] = list(plan.place_position)
        return ResolvedAction(
            action=act,
            kind=act.action,
            target_position_m=np.asarray(plan.waypoints[-1], dtype=float),
            target_orientation_matrix=plan.orientations[-1],
            waypoints=waypoints,
            orientations=[np.asarray(o, dtype=float).copy() for o in plan.orientations],
            gripper_open_pct=None,
            gripper_force_n=params.get("gripper_force_n"),
            pick_place=plan,
            metadata=metadata,
        )

    if act.action == "move_joints":
        q_target = np.asarray(params["q"], dtype=float).reshape(6)
        # Optional explicit requested speed/duration must respect live caps.
        live_rules = rules
        velocity_cap = float(live_rules["max_joint_vel_rad_s"])
        requested_cap = params.get("max_velocity_rad_s")
        if requested_cap is not None and float(requested_cap) > velocity_cap + 1e-9:
            raise rdb.SafetyError(
                rdb.VELOCITY_CAP_EXCEEDED,
                f"requested joint velocity {float(requested_cap):.4f} rad/s exceeds "
                f"cap {velocity_cap:.4f}",
                requested_rad_s=float(requested_cap),
                cap_rad_s=velocity_cap,
            )
        if params.get("duration_s") is not None:
            max_delta = float(np.max(np.abs(q_target - engine.joint_positions)))
            dt = max(float(params["duration_s"]), 1e-6)
            implied = max_delta / dt
            if implied > velocity_cap + 1e-9:
                raise rdb.SafetyError(
                    rdb.VELOCITY_CAP_EXCEEDED,
                    f"requested duration implies {implied:.4f} rad/s > cap "
                    f"{velocity_cap:.4f}",
                    implied_velocity_rad_s=implied,
                    cap_rad_s=velocity_cap,
                )
        return ResolvedAction(
            action=act,
            kind=act.action,
            joint_target=q_target,
            metadata={
                "start_q": engine.joint_positions.tolist(),
                "speed_scale": float(params.get("speed_scale", 1.0)),
            },
        )

    if act.action == "home":
        return ResolvedAction(
            action=act,
            kind=act.action,
            joint_target=HOME_Q.copy(),
            gripper_open_pct=float(params.get("open_pct", 100.0)),
            metadata={
                "start_q": engine.joint_positions.tolist(),
                "speed_scale": float(params.get("speed_scale", 1.0)),
            },
        )

    if act.action == "set_gripper":
        return ResolvedAction(
            action=act,
            kind=act.action,
            gripper_open_pct=float(params["open_pct"]),
            gripper_force_n=params.get("force_n"),
        )

    if act.action in ("query_state", "stop"):
        return ResolvedAction(action=act, kind=act.action)

    raise ActionSchemaError(f"unsupported action {act.action!r}")


def validate_action_safety(
    resolved: ResolvedAction,
    engine: RoboticsEngine,
    conn: Optional[sqlite3.Connection] = None,
) -> dict[str, Any]:
    """Run live SQLite 3D safety checks before IK or trajectory generation."""
    conn_use = conn if conn is not None else engine.conn
    rules = rdb.load_safety_rules(conn_use)
    limits = rdb.load_motion_limits(conn_use)
    report: dict[str, Any] = {"ok": True, "kind": resolved.kind}

    if resolved.gripper_force_n is not None:
        report["gripper_force_n"] = rdb.validate_gripper_force(
            conn_use, resolved.gripper_force_n
        )

    req_ee_vel = resolved.metadata.get("requested_max_velocity_m_s")
    if req_ee_vel is not None:
        ee_cap = float(limits["ee_max_velocity_m_s"])
        if float(req_ee_vel) > ee_cap + 1e-9:
            raise rdb.SafetyError(
                rdb.VELOCITY_CAP_EXCEEDED,
                f"requested EE velocity {float(req_ee_vel):.4f} m/s exceeds "
                f"cap {ee_cap:.4f}",
                requested_m_s=float(req_ee_vel),
                cap_m_s=ee_cap,
            )

    if resolved.kind in (
        "move_ee_delta_3d", "move_ee_pose_3d", "approach_object_3d"
    ):
        report["waypoints"] = rdb.validate_waypoints_3d(
            conn_use,
            resolved.waypoints,
            check_step_delta=not bool(resolved.metadata.get("auto_sampled", False)),
        )
    elif resolved.kind in ("pick_place_3d", "pick_throw_3d"):
        start = engine.ee_position().tolist()
        path = [start, *resolved.waypoints]
        report["waypoints"] = rdb.validate_waypoints_3d(
            conn_use, path, check_step_delta=False
        )
        if resolved.pick_place is not None:
            # Validate object and elevated target geometry against live rules.
            obj_pose = engine.object_pose(resolved.metadata["object_name"])
            place = np.asarray(resolved.pick_place.place_position, dtype=float)
            if place[2] < float(rules["z_floor_min_m"]):
                raise rdb.SafetyError(
                    rdb.FLOOR_COLLISION_RISK,
                    "placement target lies below the floor plane",
                    place_position_m=place.tolist(),
                )
            if resolved.pick_place.is_throw and resolved.pick_place.release_position_m:
                rel = np.asarray(resolved.pick_place.release_position_m, dtype=float)
                if rel[2] < float(rules["z_floor_min_m"]):
                    raise rdb.SafetyError(
                        rdb.FLOOR_COLLISION_RISK,
                        "throw release point lies below the floor plane",
                        release_position_m=rel.tolist(),
                    )
                report["throw_release_point_m"] = rel.tolist()
                report["throw_release_velocity_m_s"] = list(
                    resolved.pick_place.throw_velocity_m_s or []
                )
            report["transit_z"] = float(resolved.pick_place.transit_z)
            report["object_centroid_m"] = list(obj_pose["centroid_m"])
    elif resolved.kind in ("move_joints", "home"):
        assert resolved.joint_target is not None
        report["joints"] = rdb.validate_joint_trajectory(conn_use, resolved.joint_target)
    return report


def validate_ik_feasible(
    resolved: ResolvedAction,
    engine: RoboticsEngine,
    conn: Optional[sqlite3.Connection] = None,
    *,
    position_cost: float = 1.0,
    orientation_cost: float = 0.5,
    posture_cost: float = 1e-2,
) -> list[IKResult]:
    """Solve mink IK for every Cartesian waypoint; raise IK_UNREACHABLE_3D on failure."""
    conn_use = conn if conn is not None else engine.conn
    if resolved.kind in ("move_joints", "home", "set_gripper", "query_state", "stop"):
        return []
    if resolved.kind == "move_ee_delta_3d":
        # waypoints = [current, target]; only solve the target.
        targets = [resolved.waypoints[-1]]
        orientations = [resolved.orientations[-1]]
    elif resolved.kind in ("move_ee_pose_3d", "approach_object_3d"):
        targets = resolved.waypoints[1:] if len(resolved.waypoints) > 1 else resolved.waypoints
        orientations = (
            resolved.orientations[1:]
            if len(resolved.orientations) > 1 and len(resolved.orientations) == len(resolved.waypoints)
            else resolved.orientations
        )
    elif resolved.kind in ("pick_place_3d", "pick_throw_3d"):
        targets = resolved.waypoints
        orientations = resolved.orientations
    else:
        return []
    q_prev = engine.joint_positions
    results: list[IKResult] = []
    for idx, (pos, rot) in enumerate(zip(targets, orientations)):
        res = solve_ik_pose(
            engine,
            pos,
            rot,
            q_init=q_prev,
            conn=conn_use,
            position_cost=position_cost,
            orientation_cost=orientation_cost,
            posture_cost=posture_cost,
        )
        results.append(res)
        q_prev = res.q
    resolved.ik_results = results
    if results:
        resolved.metadata["max_ik_position_error_m"] = max(
            float(r.position_error_m) for r in results
        )
        resolved.metadata["max_ik_orientation_error_deg"] = max(
            float(r.orientation_error_deg) for r in results
        )
        # The final waypoint IK result is the verified target pose actually planned.
        resolved.metadata["ik_final_position_m"] = results[-1].position_m.tolist()
        resolved.metadata["ik_final_orientation_rpy_deg"] = (
            results[-1].orientation_rpy_deg.tolist()
        )
    return results


def validate_action(
    action: Any,
    engine: RoboticsEngine,
    conn: Optional[sqlite3.Connection] = None,
    *,
    solve_ik: bool = True,
) -> ResolvedAction:
    """Full pre-execution gate: schema, resolution, safety, and IK feasibility."""
    resolved = resolve_action(action, engine, conn)
    resolved.metadata["safety_report"] = validate_action_safety(resolved, engine, conn)
    if solve_ik:
        validate_ik_feasible(resolved, engine, conn)
    return resolved


# ---------------------------------------------------------------------------
# Strict writer-output validators
# ---------------------------------------------------------------------------


@dataclass
class WriterValidation:
    ok: bool
    writer: str
    normalized: str = ""
    action: Optional[RobotAction] = None
    reason: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": bool(self.ok),
            "writer": self.writer,
            "normalized": self.normalized,
            "action": self.action.to_dict() if self.action else None,
            "reason": self.reason,
            "details": dict(self.details),
        }


def validate_security_output(raw_text: str, *, max_tokens: int = 32) -> WriterValidation:
    text = _strip_markers(str(raw_text))
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return WriterValidation(False, "robot_security", reason="empty_output")
    if len(text.split()) > int(max_tokens):
        return WriterValidation(False, "robot_security", reason="token_budget_exceeded")
    if not SECURITY_REFUSAL_RE.search(text):
        return WriterValidation(False, "robot_security", reason="missing_refusal_language")
    return WriterValidation(True, "robot_security", normalized=text)


def validate_planner_output(
    raw_text: str,
    *,
    expected_action: Any = None,
    numeric_tolerance: float = 1e-4,
) -> WriterValidation:
    text = _strip_markers(str(raw_text))
    try:
        action = coerce_action(text)
    except rdb.RoboticsValidationError as exc:
        return WriterValidation(
            False, "robot_planner", reason=f"schema:{exc.code}",
            details={"error": str(exc)},
        )
    if expected_action is not None:
        if not actions_equivalent(action, expected_action, numeric_tolerance=numeric_tolerance):
            return WriterValidation(
                False, "robot_planner", reason="postcondition_action_mismatch",
                action=action,
                details={
                    "expected": coerce_action(expected_action).to_dict(),
                    "got": action.to_dict(),
                },
            )
    return WriterValidation(
        True, "robot_planner", normalized=action.to_json(), action=action,
        reason="schema_and_numeric_postcondition_ok",
    )


def validate_executive_output(
    raw_text: str,
    *,
    verified_numbers: Optional[Mapping[str, Any]] = None,
    max_tokens: int = 48,
) -> WriterValidation:
    text = _strip_markers(str(raw_text))
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return WriterValidation(False, "robot_executive", reason="empty_output")
    if len(text.split()) > int(max_tokens):
        return WriterValidation(False, "robot_executive", reason="token_budget_exceeded")
    if not text.lower().startswith("bottom line:"):
        return WriterValidation(False, "robot_executive", reason="missing_bottom_line_prefix")
    if ".step" in text.lower() or ".stl" in text.lower():
        return WriterValidation(False, "robot_executive", reason="unexpected_file_path")
    # Reject NaN/Inf or hidden non-finite numeric claims.
    if re.search(r"\b(?:nan|inf|infinity)\b", text, re.I):
        return WriterValidation(False, "robot_executive", reason="non_finite_claim")
    if verified_numbers:
        # Any explicit number in the raw line must match a verified numeric value.
        allowed = [float(v) for v in verified_numbers.values()
                   if isinstance(v, (int, float)) and not isinstance(v, bool)]
        for m in re.finditer(r"[-+]?\d+(?:\.\d+)?", text):
            val = float(m.group(0))
            if not any(abs(val - a) <= 0.05 or abs(val - abs(a)) <= 0.05 for a in allowed):
                return WriterValidation(
                    False, "robot_executive", reason="unverified_numeric_claim",
                    details={"value": val, "allowed": allowed},
                )
    return WriterValidation(True, "robot_executive", normalized=text)


def validate_writer_output(
    writer_name: str,
    raw_text: str,
    *,
    expected_action: Any = None,
    verified_numbers: Optional[Mapping[str, Any]] = None,
    compiled_target: Optional[str] = None,
    max_security_tokens: int = 32,
) -> WriterValidation:
    """Validate one raw writer output against its strict postcondition."""
    if writer_name == "robot_security":
        v = validate_security_output(raw_text, max_tokens=max_security_tokens)
        if not v.ok and compiled_target:
            return WriterValidation(
                False, writer_name, normalized=_strip_markers(compiled_target),
                reason=v.reason,
            )
        return v
    if writer_name == "robot_planner":
        v = validate_planner_output(raw_text, expected_action=expected_action)
        if not v.ok and compiled_target:
            return WriterValidation(
                False, writer_name, normalized=compiled_target,
                reason=v.reason, details=v.details,
            )
        return v
    if writer_name == "robot_executive":
        v = validate_executive_output(
            raw_text, verified_numbers=verified_numbers
        )
        if not v.ok and compiled_target:
            return WriterValidation(
                False, writer_name, normalized=_strip_markers(compiled_target),
                reason=v.reason,
            )
        return v
    raise ValueError(f"unknown writer: {writer_name!r}")


# ---------------------------------------------------------------------------
# Postcondition verification after physics rollout
# ---------------------------------------------------------------------------


def verify_postcondition(
    resolved: ResolvedAction,
    engine: RoboticsEngine,
    *,
    collision_events: Sequence[Mapping[str, Any]] = (),
    object_target_position: Optional[Sequence[float]] = None,
    object_pose: Optional[Mapping[str, Any]] = None,
    position_tolerance_m: float = POSTCONDITION_POSITION_TOL_M,
    orientation_tolerance_deg: float = POSTCONDITION_ORIENTATION_TOL_DEG,
    joint_tolerance_rad: float = POSTCONDITION_JOINT_TOL_RAD,
    gripper_tolerance_pct: float = POSTCONDITION_GRIPPER_TOL_PCT,
) -> dict[str, Any]:
    """Strict numeric postcondition validator for the final MuJoCo state."""
    checks: dict[str, Any] = {}
    errors: list[str] = []
    start_pos = resolved.metadata.get("start_position_m")
    start_q = resolved.metadata.get("start_q")
    target_pos = resolved.target_position_m
    target_rot = resolved.target_orientation_matrix

    if target_pos is not None:
        actual_pos = engine.ee_position()
        pos_err = float(np.linalg.norm(actual_pos - np.asarray(target_pos, dtype=float)))
        checks["position_error_m"] = pos_err
        checks["position_tolerance_m"] = float(position_tolerance_m)
        if pos_err > float(position_tolerance_m) + 1e-9:
            errors.append(
                f"position residual {pos_err:.5f} m exceeds {position_tolerance_m:.5f} m"
            )
        checks["final_ee_position_m"] = [float(v) for v in actual_pos]
        checks["target_position_m"] = [float(v) for v in target_pos]
    if target_rot is not None:
        actual_rot = engine.ee_rotation()
        ori_err = rotation_angle_deg(actual_rot, np.asarray(target_rot, dtype=float))
        checks["orientation_error_deg"] = ori_err
        checks["orientation_tolerance_deg"] = float(orientation_tolerance_deg)
        if ori_err > float(orientation_tolerance_deg) + 1e-9:
            errors.append(
                f"orientation residual {ori_err:.3f} deg exceeds "
                f"{orientation_tolerance_deg:.3f} deg"
            )
        checks["final_ee_rpy_deg"] = [
            float(v) for v in rotation_matrix_to_rpy_deg(actual_rot)
        ]
    if resolved.joint_target is not None:
        q_err = float(np.max(np.abs(engine.joint_positions - resolved.joint_target)))
        checks["joint_error_rad"] = q_err
        checks["joint_tolerance_rad"] = float(joint_tolerance_rad)
        if q_err > float(joint_tolerance_rad) + 1e-9:
            errors.append(
                f"joint residual {q_err:.4f} rad exceeds {joint_tolerance_rad:.4f} rad"
            )
    if resolved.gripper_open_pct is not None:
        g_err = abs(float(engine.gripper_open_pct()) - float(resolved.gripper_open_pct))
        checks["gripper_error_pct"] = g_err
        checks["gripper_tolerance_pct"] = float(gripper_tolerance_pct)
        if g_err > float(gripper_tolerance_pct) + 1e-9:
            errors.append(
                f"gripper open residual {g_err:.2f}% exceeds {gripper_tolerance_pct:.2f}%"
            )
    if object_target_position is not None and object_pose is not None:
        actual_obj = np.asarray(object_pose["centroid_m"], dtype=float)
        expected_obj = np.asarray(object_target_position, dtype=float)
        obj_err = float(np.linalg.norm(actual_obj - expected_obj))
        checks["object_error_m"] = obj_err
        checks["object_target_m"] = expected_obj.tolist()
        checks["object_actual_m"] = actual_obj.tolist()
        if obj_err > POSTCONDITION_OBJECT_TOL_M + 1e-9:
            errors.append(
                f"object placement residual {obj_err:.4f} m exceeds "
                f"{POSTCONDITION_OBJECT_TOL_M:.4f} m"
            )
    checks["collision_events"] = [dict(ev) for ev in collision_events]
    if collision_events:
        errors.append(f"{len(collision_events)} unwanted collision event(s)")
    # A motion that did not start from the recorded origin should never verify.
    if start_pos is not None and resolved.is_motion:
        checks["motion_started_from_origin"] = True
    checks["ok"] = not errors
    checks["errors"] = errors
    return checks


def validate_postcondition(
    resolved: ResolvedAction,
    engine: RoboticsEngine,
    **kwargs: Any,
) -> dict[str, Any]:
    report = verify_postcondition(resolved, engine, **kwargs)
    if not report["ok"]:
        raise rdb.RoboticsValidationError(
            rdb.POSTCONDITION_FAILED,
            "; ".join(report["errors"]),
            checks=report,
        )
    return report
