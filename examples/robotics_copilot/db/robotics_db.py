"""SQLite schema, live safety rules, and pre-execution 3D safety verifier.

All limits and keep-out boxes are read from SQLite on every validation call.
Changing a rule/box row therefore changes the next motion decision without
retraining or restarting the deterministic controller.
"""

from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

import numpy as np

SCHEMA_PATH = Path(__file__).with_name("schema.sql")

ARM_JOINT_NAMES: tuple[str, ...] = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)

SAFETY_RULE_DEFAULTS: dict[str, float] = {
    "z_floor_min_m": 0.005,
    "z_ceiling_max_m": 1.20,
    "min_reach_m": 0.12,
    "max_reach_m": 0.85,
    "max_step_delta_m": 0.15,
    "max_joint_vel_rad_s": 1.80,
    "max_gripper_force_n": 20.0,
}

MOTION_LIMIT_DEFAULTS: dict[str, float] = {
    "ee_max_velocity_m_s": 0.45,
    "ee_max_acceleration_m_s2": 1.20,
    "ee_max_jerk_m_s3": 4.00,
    "joint_max_acceleration_rad_s2": 3.00,
    "joint_max_jerk_rad_s3": 12.00,
    "transit_clearance_m": 0.06,
    "default_transit_height_m": 0.30,
    "ik_position_tolerance_m": 0.005,
    "ik_orientation_tolerance_deg": 3.0,
    "collision_margin_m": 0.005,
}

# Canonical machine-readable safety error codes.
FLOOR_COLLISION_RISK = "FLOOR_COLLISION_RISK"
OUT_OF_3D_REACH = "OUT_OF_3D_REACH"
KEEP_OUT_ZONE_3D_VIOLATION = "KEEP_OUT_ZONE_3D_VIOLATION"
JOINT_LIMIT_EXCEEDED = "JOINT_LIMIT_EXCEEDED"
VELOCITY_CAP_EXCEEDED = "VELOCITY_CAP_EXCEEDED"
STEP_DELTA_EXCEEDED = "STEP_DELTA_EXCEEDED"
GRIPPER_FORCE_LIMIT_EXCEEDED = "GRIPPER_FORCE_LIMIT_EXCEEDED"
INVALID_ACTION = "INVALID_ACTION"
UNKNOWN_OBJECT = "UNKNOWN_OBJECT"
IK_UNREACHABLE_3D = "IK_UNREACHABLE_3D"
POSTCONDITION_FAILED = "POSTCONDITION_FAILED"
MOTION_STOPPED = "MOTION_STOPPED"

SAFETY_ERROR_CODES = frozenset({
    FLOOR_COLLISION_RISK,
    OUT_OF_3D_REACH,
    KEEP_OUT_ZONE_3D_VIOLATION,
    JOINT_LIMIT_EXCEEDED,
    VELOCITY_CAP_EXCEEDED,
    STEP_DELTA_EXCEEDED,
    GRIPPER_FORCE_LIMIT_EXCEEDED,
    INVALID_ACTION,
    UNKNOWN_OBJECT,
    IK_UNREACHABLE_3D,
    POSTCONDITION_FAILED,
    MOTION_STOPPED,
})


class RoboticsValidationError(ValueError):
    """Error with a stable machine-readable code and structured details."""

    def __init__(self, code: str, message: str, **details: Any) -> None:
        self.code = str(code)
        self.message = str(message)
        self.details = dict(details)
        super().__init__(f"{self.code}: {self.message}")


class SafetyError(RoboticsValidationError):
    """Raised when a requested motion violates a live 3D safety gate."""


def init_db(path: str | Path = ":memory:") -> sqlite3.Connection:
    """Open or create the robotics database and apply the idempotent schema."""
    if str(path) != ":memory:":
        Path(path).expanduser().parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
    # Lightweight in-place migration for pre-source databases.
    columns = {
        str(row[1]) for row in conn.execute("PRAGMA table_info(scene_objects)").fetchall()
    }
    if "source" not in columns:
        conn.execute(
            "ALTER TABLE scene_objects ADD COLUMN source TEXT NOT NULL DEFAULT 'oracle'"
        )
    conn.commit()
    return conn


# Alias used by some callers/tests.
connect = init_db


def load_safety_rules(conn: sqlite3.Connection) -> dict[str, float]:
    rows = conn.execute(
        "SELECT rule_key, value FROM safety_rules ORDER BY rule_key"
    ).fetchall()
    return {str(row["rule_key"]): float(row["value"]) for row in rows}


# Alias matching the CAD naming convention.
load_rules = load_safety_rules


def set_safety_rule(conn: sqlite3.Connection, rule_key: str, value: float) -> float:
    """Mutate a live safety rule and commit; the next motion sees it immediately."""
    value = float(value)
    if not math.isfinite(value):
        raise RoboticsValidationError(INVALID_ACTION, "safety rule must be finite")
    cur = conn.execute(
        "UPDATE safety_rules SET value = ? WHERE rule_key = ?",
        (value, str(rule_key)),
    )
    if cur.rowcount == 0:
        raise RoboticsValidationError(
            UNKNOWN_OBJECT, f"unknown safety rule: {rule_key!r}"
        )
    conn.commit()
    return value


# Alias for readability in experiments.
update_safety_rule = set_safety_rule


def load_motion_limits(conn: sqlite3.Connection) -> dict[str, float]:
    rows = conn.execute(
        "SELECT limit_key, value FROM motion_limits ORDER BY limit_key"
    ).fetchall()
    out = dict(MOTION_LIMIT_DEFAULTS)
    out.update({str(row["limit_key"]): float(row["value"]) for row in rows})
    return out


def set_motion_limit(conn: sqlite3.Connection, limit_key: str, value: float) -> float:
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise RoboticsValidationError(INVALID_ACTION, "motion limit must be > 0")
    cur = conn.execute(
        "UPDATE motion_limits SET value = ? WHERE limit_key = ?",
        (value, str(limit_key)),
    )
    if cur.rowcount == 0:
        raise RoboticsValidationError(
            UNKNOWN_OBJECT, f"unknown motion limit: {limit_key!r}"
        )
    conn.commit()
    return value


@dataclass(frozen=True)
class KeepoutBox:
    box_id: str
    name: str
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    z_min: float
    z_max: float
    active: bool = True
    description: str = ""

    @property
    def bounds(self) -> tuple[float, float, float, float, float, float]:
        return (self.x_min, self.x_max, self.y_min, self.y_max, self.z_min, self.z_max)

    @property
    def center(self) -> tuple[float, float, float]:
        return (
            0.5 * (self.x_min + self.x_max),
            0.5 * (self.y_min + self.y_max),
            0.5 * (self.z_min + self.z_max),
        )

    @property
    def half_extents(self) -> tuple[float, float, float]:
        return (
            0.5 * (self.x_max - self.x_min),
            0.5 * (self.y_max - self.y_min),
            0.5 * (self.z_max - self.z_min),
        )

    def contains(
        self,
        point: Sequence[float],
        *,
        margin: float = 0.0,
    ) -> bool:
        x, y, z = (float(point[0]), float(point[1]), float(point[2]))
        return (
            self.x_min - margin <= x <= self.x_max + margin
            and self.y_min - margin <= y <= self.y_max + margin
            and self.z_min - margin <= z <= self.z_max + margin
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "box_id": self.box_id,
            "name": self.name,
            "x_min": self.x_min,
            "x_max": self.x_max,
            "y_min": self.y_min,
            "y_max": self.y_max,
            "z_min": self.z_min,
            "z_max": self.z_max,
            "active": bool(self.active),
            "description": self.description,
        }


def _row_to_box(row: sqlite3.Row) -> KeepoutBox:
    return KeepoutBox(
        box_id=str(row["box_id"]),
        name=str(row["name"]),
        x_min=float(row["x_min"]),
        x_max=float(row["x_max"]),
        y_min=float(row["y_min"]),
        y_max=float(row["y_max"]),
        z_min=float(row["z_min"]),
        z_max=float(row["z_max"]),
        active=bool(row["active"]),
        description=str(row["description"] or ""),
    )


def load_keepout_boxes(
    conn: sqlite3.Connection,
    *,
    active_only: bool = True,
) -> list[KeepoutBox]:
    sql = "SELECT * FROM keepout_boxes_3d"
    if active_only:
        sql += " WHERE active = 1"
    sql += " ORDER BY box_id"
    return [_row_to_box(row) for row in conn.execute(sql).fetchall()]


def add_keepout_box(
    conn: sqlite3.Connection,
    box_id: str,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    z_min: float,
    z_max: float,
    *,
    name: Optional[str] = None,
    active: bool = True,
    description: str = "",
    replace: bool = True,
) -> KeepoutBox:
    """Insert or replace a live 3D keep-out AABB."""
    vals = tuple(float(v) for v in (x_min, x_max, y_min, y_max, z_min, z_max))
    if not all(math.isfinite(v) for v in vals):
        raise RoboticsValidationError(INVALID_ACTION, "keep-out bounds must be finite")
    if not (vals[0] < vals[1] and vals[2] < vals[3] and vals[4] < vals[5]):
        raise RoboticsValidationError(
            INVALID_ACTION, "keep-out bounds must satisfy min < max on every axis"
        )
    verb = "INSERT OR REPLACE" if replace else "INSERT OR IGNORE"
    conn.execute(
        f"{verb} INTO keepout_boxes_3d "
        "(box_id, name, x_min, x_max, y_min, y_max, z_min, z_max, active, description) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            str(box_id),
            str(name or box_id),
            *vals,
            1 if active else 0,
            str(description),
        ),
    )
    conn.commit()
    row = conn.execute(
        "SELECT * FROM keepout_boxes_3d WHERE box_id = ?", (str(box_id),)
    ).fetchone()
    assert row is not None
    return _row_to_box(row)


def set_keepout_box_active(conn: sqlite3.Connection, box_id: str, active: bool) -> None:
    cur = conn.execute(
        "UPDATE keepout_boxes_3d SET active = ? WHERE box_id = ?",
        (1 if active else 0, str(box_id)),
    )
    if cur.rowcount == 0:
        raise RoboticsValidationError(
            UNKNOWN_OBJECT, f"unknown keep-out box: {box_id!r}"
        )
    conn.commit()


def delete_keepout_box(conn: sqlite3.Connection, box_id: str) -> None:
    conn.execute("DELETE FROM keepout_boxes_3d WHERE box_id = ?", (str(box_id),))
    conn.commit()


@dataclass(frozen=True)
class JointLimit:
    joint_name: str
    lower_rad: float
    upper_rad: float
    velocity_rad_s: float
    accel_rad_s2: float
    jerk_rad_s3: float


def load_joint_limits(conn: sqlite3.Connection) -> dict[str, JointLimit]:
    rows = conn.execute(
        "SELECT * FROM joint_limits ORDER BY joint_name"
    ).fetchall()
    return {
        str(row["joint_name"]): JointLimit(
            joint_name=str(row["joint_name"]),
            lower_rad=float(row["lower_rad"]),
            upper_rad=float(row["upper_rad"]),
            velocity_rad_s=float(row["velocity_rad_s"]),
            accel_rad_s2=float(row["accel_rad_s2"]),
            jerk_rad_s3=float(row["jerk_rad_s3"]),
        )
        for row in rows
    }


def set_joint_limit(
    conn: sqlite3.Connection,
    joint_name: str,
    *,
    lower_rad: Optional[float] = None,
    upper_rad: Optional[float] = None,
    velocity_rad_s: Optional[float] = None,
    accel_rad_s2: Optional[float] = None,
    jerk_rad_s3: Optional[float] = None,
) -> JointLimit:
    current = load_joint_limits(conn).get(str(joint_name))
    if current is None:
        raise RoboticsValidationError(
            UNKNOWN_OBJECT, f"unknown joint: {joint_name!r}"
        )
    lo = current.lower_rad if lower_rad is None else float(lower_rad)
    hi = current.upper_rad if upper_rad is None else float(upper_rad)
    vel = current.velocity_rad_s if velocity_rad_s is None else float(velocity_rad_s)
    acc = current.accel_rad_s2 if accel_rad_s2 is None else float(accel_rad_s2)
    jrk = current.jerk_rad_s3 if jerk_rad_s3 is None else float(jerk_rad_s3)
    if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
        raise RoboticsValidationError(INVALID_ACTION, "invalid joint range")
    if min(vel, acc, jrk) <= 0 or not all(map(math.isfinite, (vel, acc, jrk))):
        raise RoboticsValidationError(INVALID_ACTION, "joint limits must be > 0")
    conn.execute(
        "UPDATE joint_limits SET lower_rad=?, upper_rad=?, velocity_rad_s=?, "
        "accel_rad_s2=?, jerk_rad_s3=? WHERE joint_name=?",
        (lo, hi, vel, acc, jrk, str(joint_name)),
    )
    conn.commit()
    return load_joint_limits(conn)[str(joint_name)]


def load_scene_anchors(conn: sqlite3.Connection) -> dict[str, dict[str, Any]]:
    rows = conn.execute("SELECT * FROM scene_anchors ORDER BY anchor_name").fetchall()
    return {
        str(row["anchor_name"]): {
            "anchor_name": str(row["anchor_name"]),
            "x": float(row["x"]),
            "y": float(row["y"]),
            "z": float(row["z"]),
            "position": [float(row["x"]), float(row["y"]), float(row["z"])],
            "description": str(row["description"] or ""),
        }
        for row in rows
    }


def load_scene_objects(
    conn: sqlite3.Connection,
    *,
    source: Optional[str] = None,
) -> dict[str, dict[str, Any]]:
    sql = "SELECT * FROM scene_objects"
    params: tuple[Any, ...] = ()
    if source is not None:
        sql += " WHERE source = ?"
        params = (str(source),)
    sql += " ORDER BY object_name"
    rows = conn.execute(sql, params).fetchall()
    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        item = dict(row)
        item["movable"] = bool(item.get("movable", 1))
        item["source"] = str(item.get("source", "oracle"))
        item["position"] = [float(row["x"]), float(row["y"]), float(row["z"])]
        out[str(row["object_name"])] = item
    return out


def sync_scene_objects_from_engine(
    conn: sqlite3.Connection,
    engine: Any,
) -> int:
    """Write live movable-object centroids from ``mjData`` into ``scene_objects``.

    Session state persists poses in ``gr.State`` across sequential actions;
    refreshing SQLite rows on restore keeps named-target lookups consistent
    with the live MuJoCo state instead of the seeded initial coordinates.
    """
    names = getattr(engine, "object_free_qpos", {}) or {}
    updated = 0
    for name in names:
        try:
            pose = engine.object_pose(str(name))
        except Exception:
            continue
        pos = pose.get("centroid_m") or pose.get("position_m")
        if not isinstance(pos, (list, tuple)) or len(pos) < 3:
            continue
        vals = [float(v) for v in pos[:3]]
        if not all(math.isfinite(v) for v in vals):
            continue
        cur = conn.execute(
            "UPDATE scene_objects SET x=?, y=?, z=? "
            "WHERE object_name=? AND movable=1",
            (vals[0], vals[1], vals[2], str(name)),
        )
        updated += int(cur.rowcount > 0)
    conn.commit()
    return updated


def set_scene_object_source(
    conn: sqlite3.Connection,
    object_name: str,
    source: str,
) -> str:
    """Tag a scene object row's coordinate source (e.g. ``oracle`` or ``vlm_depth``)."""
    source = str(source).strip()
    if not source:
        raise RoboticsValidationError(INVALID_ACTION, "source must be non-empty")
    cur = conn.execute(
        "UPDATE scene_objects SET source = ? WHERE object_name = ?",
        (source, str(object_name)),
    )
    if cur.rowcount == 0:
        raise RoboticsValidationError(
            UNKNOWN_OBJECT, f"unknown scene object: {object_name!r}"
        )
    conn.commit()
    return source


def resolve_named_position(
    conn: sqlite3.Connection,
    name: str,
) -> list[float]:
    """Resolve a named object, anchor, or built-in pose to a world position.

    A pose string of the form ``"x,y,z"`` is accepted as a direct coordinate
    target for the absolute-pose DSL action.
    """
    key = str(name).strip()
    if not key:
        raise RoboticsValidationError(UNKNOWN_OBJECT, "empty target name")
    # Direct numeric coordinate target.
    try:
        parts = [float(p.strip()) for p in key.split(",")]
    except ValueError:
        parts = []
    if len(parts) == 3 and all(math.isfinite(p) for p in parts):
        return parts
    boxes = {b.box_id: b for b in load_keepout_boxes(conn, active_only=False)}
    if key in boxes:
        return list(boxes[key].center)
    objects = load_scene_objects(conn)
    if key in objects:
        return [float(v) for v in objects[key]["position"]]
    anchors = load_scene_anchors(conn)
    if key in anchors:
        return [float(v) for v in anchors[key]["position"]]
    # Simple case-insensitive fallback.
    lowered = key.lower()
    for mapping in (objects, anchors):
        for candidate, value in mapping.items():
            if candidate.lower() == lowered:
                return [float(v) for v in value["position"]]
    raise RoboticsValidationError(
        UNKNOWN_OBJECT, f"unknown named target: {name!r}"
    )


def resolve_named_object(
    conn: sqlite3.Connection,
    name: str,
) -> dict[str, Any]:
    """Resolve a physical named scene object; anchors/bins are also accepted."""
    key = str(name).strip()
    objects = load_scene_objects(conn)
    if key in objects:
        return dict(objects[key])
    for candidate, value in objects.items():
        if candidate.lower() == key.lower():
            return dict(value)
    anchors = load_scene_anchors(conn)
    if key in anchors:
        a = anchors[key]
        return {
            "object_name": key,
            "shape": "anchor",
            "x": a["x"],
            "y": a["y"],
            "z": a["z"],
            "position": list(a["position"]),
            "movable": False,
        }
    raise RoboticsValidationError(
        UNKNOWN_OBJECT, f"unknown named object: {name!r}"
    )


def _sample_segment(
    a: np.ndarray,
    b: np.ndarray,
    step_m: float,
) -> np.ndarray:
    distance = float(np.linalg.norm(b - a))
    n = max(1, int(math.ceil(distance / max(step_m, 1e-4))))
    t = np.linspace(0.0, 1.0, n + 1, dtype=float)[:, None]
    return a[None, :] * (1.0 - t) + b[None, :] * t


def _normalize_waypoints(waypoints: Any) -> np.ndarray:
    arr = np.asarray(waypoints, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2 or arr.shape[1] != 3 or arr.shape[0] == 0:
        raise RoboticsValidationError(
            INVALID_ACTION,
            "waypoints must be a non-empty sequence of 3D points",
            shape=list(arr.shape),
        )
    if not np.all(np.isfinite(arr)):
        raise RoboticsValidationError(
            INVALID_ACTION, "waypoints must contain only finite numbers"
        )
    return arr


def validate_waypoints_3d(
    conn: sqlite3.Connection,
    waypoints: Sequence[Sequence[float]],
    *,
    sample_step_m: float = 0.005,
    clearance_radius_m: float = 0.0,
    check_step_delta: bool = True,
) -> dict[str, Any]:
    """Validate a 3D Cartesian path against live reach, Z, and keep-out rules."""
    pts = _normalize_waypoints(waypoints)
    rules = load_safety_rules(conn)
    limits = load_motion_limits(conn)
    floor = rules["z_floor_min_m"]
    ceiling = rules["z_ceiling_max_m"]
    min_reach = rules["min_reach_m"]
    max_reach = rules["max_reach_m"]
    max_delta = rules["max_step_delta_m"]
    margin = limits.get("collision_margin_m", 0.005) + float(clearance_radius_m)
    boxes = load_keepout_boxes(conn, active_only=True)

    for i, point in enumerate(pts):
        x, y, z = (float(point[0]), float(point[1]), float(point[2]))
        if z < floor - 1e-9:
            raise SafetyError(
                FLOOR_COLLISION_RISK,
                f"waypoint {i} z={z:.4f} m is below z_floor_min_m={floor:.4f}",
                waypoint=i,
                z=z,
                z_floor_min_m=floor,
            )
        if z > ceiling + 1e-9:
            raise SafetyError(
                OUT_OF_3D_REACH,
                f"waypoint {i} z={z:.4f} m exceeds z_ceiling_max_m={ceiling:.4f}",
                waypoint=i,
                z=z,
                z_ceiling_max_m=ceiling,
            )
        reach = float(math.sqrt(x * x + y * y + z * z))
        if reach > max_reach + 1e-9:
            raise SafetyError(
                OUT_OF_3D_REACH,
                f"waypoint {i} reach={reach:.4f} m exceeds max_reach_m={max_reach:.4f}",
                waypoint=i,
                reach_m=reach,
                max_reach_m=max_reach,
            )
        if reach < min_reach - 1e-9:
            raise SafetyError(
                OUT_OF_3D_REACH,
                f"waypoint {i} reach={reach:.4f} m is below min_reach_m={min_reach:.4f}",
                waypoint=i,
                reach_m=reach,
                min_reach_m=min_reach,
            )
        for box in boxes:
            if box.contains((x, y, z), margin=margin):
                raise SafetyError(
                    KEEP_OUT_ZONE_3D_VIOLATION,
                    f"waypoint {i} intersects keep-out box {box.box_id}",
                    waypoint=i,
                    box_id=box.box_id,
                    point=[x, y, z],
                )

    # Sample every Cartesian segment so a path cannot tunnel through a keep-out.
    for i in range(pts.shape[0] - 1):
        delta = float(np.linalg.norm(pts[i + 1] - pts[i]))
        if check_step_delta and delta > max_delta + 1e-9:
            raise SafetyError(
                STEP_DELTA_EXCEEDED,
                f"step {i} delta={delta:.4f} m exceeds max_step_delta_m={max_delta:.4f}",
                step=i,
                delta_m=delta,
                max_step_delta_m=max_delta,
            )
        samples = _sample_segment(pts[i], pts[i + 1], sample_step_m)
        for sample in samples:
            z = float(sample[2])
            if z < floor - 1e-9:
                raise SafetyError(
                    FLOOR_COLLISION_RISK,
                    f"sampled segment {i} dips below z_floor_min_m={floor:.4f}",
                    step=i,
                    z=z,
                    z_floor_min_m=floor,
                )
            reach = float(np.linalg.norm(sample))
            if reach > max_reach + 1e-9 or reach < min_reach - 1e-9:
                raise SafetyError(
                    OUT_OF_3D_REACH,
                    f"sampled segment {i} exits the reach envelope",
                    step=i,
                    reach_m=reach,
                    min_reach_m=min_reach,
                    max_reach_m=max_reach,
                )
            for box in boxes:
                if box.contains(sample, margin=margin):
                    raise SafetyError(
                        KEEP_OUT_ZONE_3D_VIOLATION,
                        f"sampled segment {i} intersects keep-out box {box.box_id}",
                        step=i,
                        box_id=box.box_id,
                        point=[float(v) for v in sample],
                    )
    return {
        "ok": True,
        "waypoints": int(pts.shape[0]),
        "keepout_boxes": len(boxes),
        "rules": rules,
    }


def _as_joint_matrix(
    values: Any,
    *,
    n_joints: int = 6,
    label: str = "joint_positions",
) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim == 1:
        if arr.shape[0] < n_joints:
            raise RoboticsValidationError(
                INVALID_ACTION,
                f"{label} must contain at least {n_joints} arm joints",
                shape=list(arr.shape),
            )
        arr = arr[:n_joints].reshape(1, n_joints)
    elif arr.ndim == 2:
        if arr.shape[1] < n_joints:
            raise RoboticsValidationError(
                INVALID_ACTION,
                f"{label} must contain at least {n_joints} arm joints",
                shape=list(arr.shape),
            )
        arr = arr[:, :n_joints]
    else:
        raise RoboticsValidationError(
            INVALID_ACTION, f"{label} has invalid shape", shape=list(arr.shape)
        )
    if not np.all(np.isfinite(arr)):
        raise RoboticsValidationError(
            INVALID_ACTION, f"{label} contains non-finite values"
        )
    return arr


def validate_joint_trajectory(
    conn: sqlite3.Connection,
    joint_positions: Any,
    *,
    joint_velocities: Optional[Any] = None,
    dt: Optional[float] = None,
) -> dict[str, Any]:
    """Validate arm joint positions/velocities against live SQLite rows."""
    positions = _as_joint_matrix(joint_positions, label="joint_positions")
    limits = load_joint_limits(conn)
    rules = load_safety_rules(conn)
    velocity_cap = float(rules["max_joint_vel_rad_s"])
    names = ARM_JOINT_NAMES
    for row_idx, q in enumerate(positions):
        for col_idx, name in enumerate(names):
            lim = limits.get(name)
            if lim is None:
                continue
            value = float(q[col_idx])
            if value < lim.lower_rad - 1e-9 or value > lim.upper_rad + 1e-9:
                raise SafetyError(
                    JOINT_LIMIT_EXCEEDED,
                    f"joint {name} at row {row_idx} q={value:.4f} outside "
                    f"[{lim.lower_rad:.4f}, {lim.upper_rad:.4f}]",
                    joint=name,
                    row=row_idx,
                    q_rad=value,
                    lower_rad=lim.lower_rad,
                    upper_rad=lim.upper_rad,
                )

    velocities: Optional[np.ndarray] = None
    if joint_velocities is not None:
        velocities = _as_joint_matrix(joint_velocities, label="joint_velocities")
    elif dt is not None and positions.shape[0] > 1:
        if float(dt) <= 0 or not math.isfinite(float(dt)):
            raise RoboticsValidationError(INVALID_ACTION, "dt must be > 0")
        velocities = np.diff(positions, axis=0) / float(dt)

    max_vel = 0.0
    if velocities is not None:
        for row_idx, vrow in enumerate(velocities):
            for col_idx, name in enumerate(names):
                lim = limits.get(name)
                joint_cap = lim.velocity_rad_s if lim is not None else velocity_cap
                cap = min(velocity_cap, joint_cap)
                value = abs(float(vrow[col_idx]))
                max_vel = max(max_vel, value)
                if value > cap + 1e-9:
                    raise SafetyError(
                        VELOCITY_CAP_EXCEEDED,
                        f"joint {name} velocity {value:.4f} rad/s exceeds cap {cap:.4f}",
                        joint=name,
                        row=row_idx,
                        velocity_rad_s=value,
                        cap_rad_s=cap,
                    )
    return {
        "ok": True,
        "samples": int(positions.shape[0]),
        "max_joint_velocity_rad_s": max_vel,
        "max_joint_vel_rad_s": velocity_cap,
    }


def validate_gripper_force(conn: sqlite3.Connection, force_n: float) -> float:
    force = float(force_n)
    if not math.isfinite(force):
        raise RoboticsValidationError(INVALID_ACTION, "gripper force must be finite")
    cap = float(load_safety_rules(conn)["max_gripper_force_n"])
    if force > cap + 1e-9:
        raise SafetyError(
            GRIPPER_FORCE_LIMIT_EXCEEDED,
            f"gripper force {force:.3f} N exceeds max_gripper_force_n={cap:.3f}",
            force_n=force,
            max_gripper_force_n=cap,
        )
    return force


def validate_velocity_caps(
    conn: sqlite3.Connection,
    *,
    ee_velocities: Optional[Any] = None,
    joint_velocities: Optional[Any] = None,
    dt: Optional[float] = None,
) -> dict[str, Any]:
    """Check Cartesian and/or joint speed caps from live SQLite limits."""
    rules = load_safety_rules(conn)
    limits = load_motion_limits(conn)
    result: dict[str, Any] = {"ok": True}
    if joint_velocities is not None:
        joint_res = validate_joint_trajectory(
            conn,
            np.zeros((1, 6), dtype=float),
            joint_velocities=joint_velocities,
        )
        result.update(joint_res)
    if ee_velocities is not None:
        arr = np.asarray(ee_velocities, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2 or arr.shape[1] != 3 or not np.all(np.isfinite(arr)):
            raise RoboticsValidationError(
                INVALID_ACTION, "ee_velocities must be finite 3D vectors"
            )
        speed = np.linalg.norm(arr, axis=1)
        cap = float(limits["ee_max_velocity_m_s"])
        if np.any(speed > cap + 1e-9):
            idx = int(np.argmax(speed))
            raise SafetyError(
                VELOCITY_CAP_EXCEEDED,
                f"EE speed {float(speed[idx]):.4f} m/s exceeds cap {cap:.4f}",
                sample=idx,
                speed_m_s=float(speed[idx]),
                cap_m_s=cap,
            )
        result["max_ee_speed_m_s"] = float(speed.max()) if speed.size else 0.0
    result["max_joint_vel_rad_s"] = float(rules["max_joint_vel_rad_s"])
    return result


def validate_motion_safety(
    conn: sqlite3.Connection,
    *,
    waypoints: Optional[Sequence[Sequence[float]]] = None,
    joint_positions: Optional[Any] = None,
    joint_velocities: Optional[Any] = None,
    ee_velocities: Optional[Any] = None,
    dt: Optional[float] = None,
    gripper_force_n: Optional[float] = None,
    clearance_radius_m: float = 0.0,
) -> dict[str, Any]:
    """Combined pre-execution safety gate used by the postcondition validator."""
    report: dict[str, Any] = {"ok": True}
    if waypoints is not None:
        report["waypoints"] = validate_waypoints_3d(
            conn, waypoints, clearance_radius_m=clearance_radius_m
        )
    if joint_positions is not None:
        report["joints"] = validate_joint_trajectory(
            conn,
            joint_positions,
            joint_velocities=joint_velocities,
            dt=dt,
        )
    elif joint_velocities is not None:
        report["joints"] = validate_velocity_caps(
            conn, joint_velocities=joint_velocities
        )
    if ee_velocities is not None:
        report["ee_velocity"] = validate_velocity_caps(
            conn, ee_velocities=ee_velocities
        )
    if gripper_force_n is not None:
        report["gripper_force_n"] = validate_gripper_force(conn, gripper_force_n)
    return report
