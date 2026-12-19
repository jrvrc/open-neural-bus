"""Canonical 3D action DSL for the robotics copilot.

The DSL is a compact JSON object with an ``action`` key and typed parameters.
It is written by the single-active planner writer (or by the deterministic
teacher parser when a compiled writer is unavailable) and is never executed
directly: every payload passes strict schema/finiteness validation, SQLite/mjData
named-object resolution, the live 3D safety verifier, IK feasibility, and a
ruckig + MuJoCo rollout before verified state is returned.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

from ..db import robotics_db as rdb

ACTION_KINDS: tuple[str, ...] = (
    "move_ee_delta_3d",
    "move_ee_pose_3d",
    "approach_object_3d",
    "pick_place_3d",
    "pick_throw_3d",
    "move_joints",
    "set_gripper",
    "query_state",
    "home",
    "stop",
)

ACTION_TO_INTENT: dict[str, str] = {
    "move_ee_delta_3d": "MOVE_EE_DELTA_3D",
    "move_ee_pose_3d": "MOVE_EE_POSE_3D",
    "approach_object_3d": "APPROACH_OBJECT_3D",
    "pick_place_3d": "PICK_PLACE_3D",
    "pick_throw_3d": "PICK_PLACE_3D",
    "move_joints": "MOVE_JOINTS",
    "set_gripper": "SET_GRIPPER",
    "query_state": "QUERY_STATE",
    "home": "HOME",
    "stop": "STOP",
}

MOTION_ACTIONS = frozenset({
    "move_ee_delta_3d",
    "move_ee_pose_3d",
    "approach_object_3d",
    "pick_place_3d",
    "pick_throw_3d",
    "move_joints",
    "set_gripper",
    "home",
})

_ALLOWED_KEYS: dict[str, frozenset[str]] = {
    "move_ee_delta_3d": frozenset({
        "action", "delta", "dx", "dy", "dz", "rpy_delta_deg",
        "rotate_rpy_deg", "speed_scale", "max_velocity_m_s",
    }),
    "move_ee_pose_3d": frozenset({
        "action", "position", "target", "x", "y", "z", "rpy_deg",
        "quat_wxyz", "orientation_matrix", "orientation_rpy_deg",
        "speed_scale", "max_velocity_m_s",
    }),
    "approach_object_3d": frozenset({
        "action", "object", "target", "offset", "height_m", "rpy_deg",
        "orientation_rpy_deg", "speed_scale",
    }),
    "pick_place_3d": frozenset({
        "action", "object", "source", "target", "place", "destination",
        "lift_height_m", "approach_offset_m", "transit_z", "rpy_deg",
        "gripper_force_n", "speed_scale",
    }),
    "pick_throw_3d": frozenset({
        "action", "object", "source", "target", "place", "destination",
        "lift_height_m", "approach_offset_m", "transit_z", "rpy_deg",
        "release_height_m", "release_backoff_m", "release_vz_m_s",
        "gripper_force_n", "speed_scale",
    }),
    "move_joints": frozenset({
        "action", "q", "joints_rad", "joints", "duration_s",
        "max_velocity_rad_s", "speed_scale",
    }),
    "set_gripper": frozenset({
        "action", "open_pct", "value", "state", "force_n",
    }),
    "query_state": frozenset({"action"}),
    "home": frozenset({"action", "open_pct", "speed_scale"}),
    "stop": frozenset({"action", "reason"}),
}


class ActionSchemaError(rdb.RoboticsValidationError):
    """Raised when an action payload violates the canonical JSON schema."""

    def __init__(self, message: str, **details: Any) -> None:
        super().__init__(rdb.INVALID_ACTION, message, **details)


@dataclass(frozen=True)
class RobotAction:
    """Normalized, finite, schema-valid robotics action."""

    action: str
    params: dict[str, Any] = field(default_factory=dict)

    @property
    def intent(self) -> str:
        return ACTION_TO_INTENT.get(self.action, "NONE")

    @property
    def is_motion(self) -> bool:
        return self.action in MOTION_ACTIONS

    def to_dict(self) -> dict[str, Any]:
        return {"action": self.action, **self.params}

    def to_json(self) -> str:
        return json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False
        )

    def __getitem__(self, key: str) -> Any:
        if key == "action":
            return self.action
        return self.params[key]

    def get(self, key: str, default: Any = None) -> Any:
        if key == "action":
            return self.action
        return self.params.get(key, default)


# ---------------------------------------------------------------------------
# Strict JSON / finiteness utilities
# ---------------------------------------------------------------------------


def _reject_constant(value: str) -> Any:
    raise ValueError(f"non-finite JSON constant: {value}")


def strict_json_loads(text: str) -> Any:
    """Parse strict JSON rejecting NaN/Infinity extensions and surrounding prose."""
    if not isinstance(text, str):
        raise ActionSchemaError("action payload must be a JSON string")
    raw = text.strip()
    if not raw:
        raise ActionSchemaError("empty action payload")
    # Tolerate a single fenced JSON block but reject arbitrary prose around JSON.
    if raw.startswith("```"):
        lines = raw.splitlines()
        if len(lines) >= 3 and lines[-1].strip().startswith("```"):
            body = "\n".join(lines[1:-1]).strip()
            if body.lower().startswith("json"):
                body = body[4:].strip()
            raw = body
    try:
        return json.loads(raw, parse_constant=_reject_constant)
    except Exception as exc:
        raise ActionSchemaError(f"invalid JSON action payload: {exc}") from exc


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _finite_number(value: Any, label: str) -> float:
    if not _is_number(value):
        raise ActionSchemaError(f"{label} must be a number")
    out = float(value)
    if not math.isfinite(out):
        raise ActionSchemaError(f"{label} must be finite")
    return out


def _finite_vec(value: Any, length: int, label: str) -> list[float]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ActionSchemaError(f"{label} must be a {length}-vector")
    if len(value) != length:
        raise ActionSchemaError(
            f"{label} must have length {length}, got {len(value)}"
        )
    return [_finite_number(v, f"{label}[{i}]") for i, v in enumerate(value)]


def _optional_vec(
    payload: Mapping[str, Any], key: str, length: int
) -> Optional[list[float]]:
    if key not in payload or payload[key] is None:
        return None
    return _finite_vec(payload[key], length, key)


def _finite_nested(value: Any, label: str) -> Any:
    if _is_number(value):
        return _finite_number(value, label)
    if isinstance(value, Mapping):
        return {str(k): _finite_nested(v, f"{label}.{k}") for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite_nested(v, f"{label}[{i}]") for i, v in enumerate(value)]
    if isinstance(value, str) or value is None or isinstance(value, bool):
        return value
    raise ActionSchemaError(f"{label} contains unsupported value {value!r}")


def coerce_action(payload: Any) -> RobotAction:
    """Validate and normalize an action from a mapping, JSON string, or object."""
    if isinstance(payload, RobotAction):
        raw: Mapping[str, Any] = payload.to_dict()
    elif isinstance(payload, str):
        loaded = strict_json_loads(payload)
        if not isinstance(loaded, Mapping):
            raise ActionSchemaError("action JSON must be an object")
        raw = loaded
    elif isinstance(payload, Mapping):
        raw = payload
    else:
        raise ActionSchemaError("action must be a mapping or JSON string")
    # Reject non-finite values anywhere before per-action parsing.
    clean = _finite_nested(dict(raw), "action")
    if not isinstance(clean, Mapping):
        raise ActionSchemaError("action JSON must be an object")
    name = clean.get("action", clean.get("kind", clean.get("type")))
    if not isinstance(name, str) or not name.strip():
        raise ActionSchemaError("action field is required")
    name = name.strip().lower()
    if name not in ACTION_KINDS:
        raise ActionSchemaError(
            f"unknown action {name!r}; expected one of {', '.join(ACTION_KINDS)}"
        )
    allowed = _ALLOWED_KEYS[name]
    extra = set(clean) - allowed - {"kind", "type"}
    if extra:
        raise ActionSchemaError(
            f"unexpected fields for {name}: {sorted(extra)}"
        )
    params: dict[str, Any] = {}

    if name == "move_ee_delta_3d":
        has_delta = "delta" in clean and clean["delta"] is not None
        axis_keys = [k for k in ("dx", "dy", "dz") if k in clean]
        if has_delta and axis_keys:
            raise ActionSchemaError("supply delta or dx/dy/dz, not both")
        if has_delta:
            delta = _finite_vec(clean["delta"], 3, "delta")
        else:
            dx = _finite_number(clean.get("dx", 0.0), "dx")
            dy = _finite_number(clean.get("dy", 0.0), "dy")
            dz = _finite_number(clean.get("dz", 0.0), "dz")
            if not axis_keys:
                raise ActionSchemaError("delta or dx/dy/dz is required")
            delta = [dx, dy, dz]
        params["delta"] = delta
        rot_key = None
        if "rpy_delta_deg" in clean and clean["rpy_delta_deg"] is not None:
            rot_key = "rpy_delta_deg"
        elif "rotate_rpy_deg" in clean and clean["rotate_rpy_deg"] is not None:
            rot_key = "rotate_rpy_deg"
        if rot_key is not None:
            vec = _finite_vec(clean[rot_key], 3, rot_key)
            params["rpy_delta_deg"] = vec
        if "speed_scale" in clean and clean["speed_scale"] is not None:
            s = _finite_number(clean["speed_scale"], "speed_scale")
            if not (0.0 < s <= 2.0):
                raise ActionSchemaError("speed_scale must be in (0, 2]")
            params["speed_scale"] = s
        if "max_velocity_m_s" in clean and clean["max_velocity_m_s"] is not None:
            v = _finite_number(clean["max_velocity_m_s"], "max_velocity_m_s")
            if v <= 0:
                raise ActionSchemaError("max_velocity_m_s must be > 0")
            params["max_velocity_m_s"] = v

    elif name == "move_ee_pose_3d":
        if "position" in clean and clean["position"] is not None:
            params["position"] = _finite_vec(clean["position"], 3, "position")
        elif "target" in clean and clean["target"] is not None:
            if isinstance(clean["target"], str):
                if not clean["target"].strip():
                    raise ActionSchemaError("target name must be non-empty")
                params["target"] = clean["target"].strip()
            else:
                params["position"] = _finite_vec(clean["target"], 3, "target")
        elif any(k in clean for k in ("x", "y", "z")):
            params["position"] = [
                _finite_number(clean.get("x", 0.0), "x"),
                _finite_number(clean.get("y", 0.0), "y"),
                _finite_number(clean.get("z", 0.0), "z"),
            ]
        else:
            raise ActionSchemaError("move_ee_pose_3d requires position or target")
        if "rpy_deg" in clean and clean["rpy_deg"] is not None:
            params["rpy_deg"] = _finite_vec(clean["rpy_deg"], 3, "rpy_deg")
        elif "orientation_rpy_deg" in clean and clean["orientation_rpy_deg"] is not None:
            params["rpy_deg"] = _finite_vec(
                clean["orientation_rpy_deg"], 3, "orientation_rpy_deg"
            )
        if "quat_wxyz" in clean and clean["quat_wxyz"] is not None:
            q = _finite_vec(clean["quat_wxyz"], 4, "quat_wxyz")
            norm = math.sqrt(sum(v * v for v in q))
            if norm < 1e-9:
                raise ActionSchemaError("quat_wxyz has zero norm")
            params["quat_wxyz"] = [v / norm for v in q]
        if "orientation_matrix" in clean and clean["orientation_matrix"] is not None:
            mat = clean["orientation_matrix"]
            if not isinstance(mat, Sequence) or isinstance(mat, (str, bytes)):
                raise ActionSchemaError("orientation_matrix must be 3x3")
            if len(mat) != 3:
                raise ActionSchemaError("orientation_matrix must have 3 rows")
            params["orientation_matrix"] = [
                _finite_vec(row, 3, f"orientation_matrix[{i}]")
                for i, row in enumerate(mat)
            ]
        if "speed_scale" in clean and clean["speed_scale"] is not None:
            s = _finite_number(clean["speed_scale"], "speed_scale")
            if not (0.0 < s <= 2.0):
                raise ActionSchemaError("speed_scale must be in (0, 2]")
            params["speed_scale"] = s
        if "max_velocity_m_s" in clean and clean["max_velocity_m_s"] is not None:
            v = _finite_number(clean["max_velocity_m_s"], "max_velocity_m_s")
            if v <= 0:
                raise ActionSchemaError("max_velocity_m_s must be > 0")
            params["max_velocity_m_s"] = v

    elif name == "approach_object_3d":
        target_name = None
        for key in ("object", "target"):
            if key in clean and clean[key] is not None:
                if not isinstance(clean[key], str) or not clean[key].strip():
                    raise ActionSchemaError(f"{key} must be a non-empty name")
                target_name = clean[key].strip()
                break
        if target_name is None:
            raise ActionSchemaError("approach_object_3d requires object or target")
        params["target"] = target_name
        if "offset" in clean and clean["offset"] is not None:
            params["offset"] = _finite_vec(clean["offset"], 3, "offset")
        elif "height_m" in clean and clean["height_m"] is not None:
            h = _finite_number(clean["height_m"], "height_m")
            params["offset"] = [0.0, 0.0, h]
        else:
            params["offset"] = [0.0, 0.0, 0.08]
        if "rpy_deg" in clean and clean["rpy_deg"] is not None:
            params["rpy_deg"] = _finite_vec(clean["rpy_deg"], 3, "rpy_deg")
        elif "orientation_rpy_deg" in clean and clean["orientation_rpy_deg"] is not None:
            params["rpy_deg"] = _finite_vec(
                clean["orientation_rpy_deg"], 3, "orientation_rpy_deg"
            )
        if "speed_scale" in clean and clean["speed_scale"] is not None:
            s = _finite_number(clean["speed_scale"], "speed_scale")
            if not (0.0 < s <= 2.0):
                raise ActionSchemaError("speed_scale must be in (0, 2]")
            params["speed_scale"] = s

    elif name == "pick_place_3d":
        obj = clean.get("object", clean.get("source"))
        if not isinstance(obj, str) or not obj.strip():
            raise ActionSchemaError("pick_place_3d requires object (or source)")
        params["object"] = obj.strip()
        tgt = clean.get(
            "target",
            clean.get("place", clean.get("destination", "target_bin")),
        )
        if not isinstance(tgt, str) or not tgt.strip():
            raise ActionSchemaError("pick_place_3d target must be a name or x,y,z")
        params["target"] = tgt.strip()
        if "lift_height_m" in clean and clean["lift_height_m"] is not None:
            h = _finite_number(clean["lift_height_m"], "lift_height_m")
            if h <= 0 or h > 0.4:
                raise ActionSchemaError("lift_height_m must be in (0, 0.4]")
            params["lift_height_m"] = h
        if "approach_offset_m" in clean and clean["approach_offset_m"] is not None:
            h = _finite_number(clean["approach_offset_m"], "approach_offset_m")
            if h <= 0 or h > 0.4:
                raise ActionSchemaError("approach_offset_m must be in (0, 0.4]")
            params["approach_offset_m"] = h
        if "transit_z" in clean and clean["transit_z"] is not None:
            params["transit_z"] = _finite_number(clean["transit_z"], "transit_z")
        if "rpy_deg" in clean and clean["rpy_deg"] is not None:
            params["rpy_deg"] = _finite_vec(clean["rpy_deg"], 3, "rpy_deg")
        if "gripper_force_n" in clean and clean["gripper_force_n"] is not None:
            force = _finite_number(clean["gripper_force_n"], "gripper_force_n")
            if force < 0:
                raise ActionSchemaError("gripper_force_n must be >= 0")
            params["gripper_force_n"] = force
        if "speed_scale" in clean and clean["speed_scale"] is not None:
            s = _finite_number(clean["speed_scale"], "speed_scale")
            if not (0.0 < s <= 2.0):
                raise ActionSchemaError("speed_scale must be in (0, 2]")
            params["speed_scale"] = s

    elif name == "pick_throw_3d":
        obj = clean.get("object", clean.get("source"))
        if not isinstance(obj, str) or not obj.strip():
            raise ActionSchemaError("pick_throw_3d requires object (or source)")
        params["object"] = obj.strip()
        tgt = clean.get(
            "target",
            clean.get("place", clean.get("destination", "target_bin")),
        )
        if not isinstance(tgt, str) or not tgt.strip():
            raise ActionSchemaError("pick_throw_3d target must be a name or x,y,z")
        params["target"] = tgt.strip()
        if "lift_height_m" in clean and clean["lift_height_m"] is not None:
            h = _finite_number(clean["lift_height_m"], "lift_height_m")
            if h <= 0 or h > 0.4:
                raise ActionSchemaError("lift_height_m must be in (0, 0.4]")
            params["lift_height_m"] = h
        if "approach_offset_m" in clean and clean["approach_offset_m"] is not None:
            h = _finite_number(clean["approach_offset_m"], "approach_offset_m")
            if h <= 0 or h > 0.4:
                raise ActionSchemaError("approach_offset_m must be in (0, 0.4]")
            params["approach_offset_m"] = h
        if "transit_z" in clean and clean["transit_z"] is not None:
            params["transit_z"] = _finite_number(clean["transit_z"], "transit_z")
        if "rpy_deg" in clean and clean["rpy_deg"] is not None:
            params["rpy_deg"] = _finite_vec(clean["rpy_deg"], 3, "rpy_deg")
        if "release_height_m" in clean and clean["release_height_m"] is not None:
            rh = _finite_number(clean["release_height_m"], "release_height_m")
            if not (0.02 <= rh <= 0.5):
                raise ActionSchemaError("release_height_m must be in [0.02, 0.5]")
            params["release_height_m"] = rh
        if "release_backoff_m" in clean and clean["release_backoff_m"] is not None:
            rb = _finite_number(clean["release_backoff_m"], "release_backoff_m")
            if not (0.0 <= rb <= 0.3):
                raise ActionSchemaError("release_backoff_m must be in [0, 0.3]")
            params["release_backoff_m"] = rb
        if "release_vz_m_s" in clean and clean["release_vz_m_s"] is not None:
            vz = _finite_number(clean["release_vz_m_s"], "release_vz_m_s")
            if not (-1.0 <= vz <= 1.5):
                raise ActionSchemaError("release_vz_m_s must be in [-1.0, 1.5]")
            params["release_vz_m_s"] = vz
        if "gripper_force_n" in clean and clean["gripper_force_n"] is not None:
            force = _finite_number(clean["gripper_force_n"], "gripper_force_n")
            if force < 0:
                raise ActionSchemaError("gripper_force_n must be >= 0")
            params["gripper_force_n"] = force
        if "speed_scale" in clean and clean["speed_scale"] is not None:
            sc = _finite_number(clean["speed_scale"], "speed_scale")
            if not (0.0 < sc <= 2.0):
                raise ActionSchemaError("speed_scale must be in (0, 2]")
            params["speed_scale"] = sc

    elif name == "move_joints":
        vec = clean.get("q", clean.get("joints_rad", clean.get("joints")))
        if vec is None:
            raise ActionSchemaError("move_joints requires q or joints_rad")
        q_list = _finite_vec(vec, 6, "q")
        params["q"] = q_list
        if "duration_s" in clean and clean["duration_s"] is not None:
            d = _finite_number(clean["duration_s"], "duration_s")
            if d <= 0:
                raise ActionSchemaError("duration_s must be > 0")
            params["duration_s"] = d
        if "max_velocity_rad_s" in clean and clean["max_velocity_rad_s"] is not None:
            v = _finite_number(clean["max_velocity_rad_s"], "max_velocity_rad_s")
            if v <= 0:
                raise ActionSchemaError("max_velocity_rad_s must be > 0")
            params["max_velocity_rad_s"] = v
        if "speed_scale" in clean and clean["speed_scale"] is not None:
            s = _finite_number(clean["speed_scale"], "speed_scale")
            if not (0.0 < s <= 2.0):
                raise ActionSchemaError("speed_scale must be in (0, 2]")
            params["speed_scale"] = s

    elif name == "set_gripper":
        if "force_n" in clean and clean["force_n"] is not None:
            force = _finite_number(clean["force_n"], "force_n")
            if force < 0:
                raise ActionSchemaError("force_n must be >= 0")
            params["force_n"] = force
        open_pct = None
        if "open_pct" in clean and clean["open_pct"] is not None:
            open_pct = _finite_number(clean["open_pct"], "open_pct")
        elif "value" in clean and clean["value"] is not None:
            open_pct = _finite_number(clean["value"], "value")
        elif "state" in clean and clean["state"] is not None:
            if not isinstance(clean["state"], str):
                raise ActionSchemaError("state must be a string")
            state = clean["state"].strip().lower()
            mapping = {"open": 100.0, "close": 0.0, "closed": 0.0,
                       "half": 50.0, "half-open": 50.0, "half_open": 50.0}
            if state not in mapping:
                raise ActionSchemaError(
                    f"unknown gripper state {clean['state']!r}"
                )
            open_pct = mapping[state]
        else:
            raise ActionSchemaError("set_gripper requires open_pct, value, or state")
        if not (0.0 <= open_pct <= 100.0):
            raise ActionSchemaError("open_pct must be in [0, 100]")
        params["open_pct"] = float(open_pct)

    elif name == "home":
        if "open_pct" in clean and clean["open_pct"] is not None:
            pct = _finite_number(clean["open_pct"], "open_pct")
            if not (0.0 <= pct <= 100.0):
                raise ActionSchemaError("open_pct must be in [0, 100]")
            params["open_pct"] = pct
        if "speed_scale" in clean and clean["speed_scale"] is not None:
            s = _finite_number(clean["speed_scale"], "speed_scale")
            if not (0.0 < s <= 2.0):
                raise ActionSchemaError("speed_scale must be in (0, 2]")
            params["speed_scale"] = s

    elif name == "stop":
        if "reason" in clean and clean["reason"] is not None:
            if not isinstance(clean["reason"], str):
                raise ActionSchemaError("reason must be a string")
            params["reason"] = clean["reason"].strip()

    elif name == "query_state":
        pass

    return RobotAction(action=name, params=params)


def action_from_json(text: str) -> RobotAction:
    return coerce_action(text)


def actions_equivalent(
    a: Any,
    b: Any,
    *,
    numeric_tolerance: float = 1e-6,
) -> bool:
    """Return True when two actions have the same canonical form/numbers."""
    try:
        aa = coerce_action(a)
        bb = coerce_action(b)
    except Exception:
        return False
    if aa.action != bb.action:
        return False

    def _compare(x: Any, y: Any) -> bool:
        if _is_number(x) and _is_number(y):
            return abs(float(x) - float(y)) <= numeric_tolerance
        if isinstance(x, Mapping) and isinstance(y, Mapping):
            if set(x) != set(y):
                return False
            return all(_compare(x[k], y[k]) for k in x)
        if isinstance(x, (list, tuple)) and isinstance(y, (list, tuple)):
            return len(x) == len(y) and all(_compare(i, j) for i, j in zip(x, y))
        return x == y

    return _compare(aa.to_dict(), bb.to_dict())
