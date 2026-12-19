"""Deterministic natural-language -> canonical 3D action parser.

This is the teacher-side compiler for the canonical action DSL.  It supports
the train/held-out paraphrases in ``dataset_gen`` plus reasonable unseen
variants (axis/diagonal moves, absolute coordinates, wrist orientation,
named-object approaches, pick-and-place, joint-space moves, gripper control,
state queries, homing, and stops).
"""

from __future__ import annotations

import json
import math
import re
from typing import Any, Iterable, Optional, Sequence

import numpy as np

from .actions import RobotAction, coerce_action
from ..db import robotics_db as rdb

_NUM = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_NUM_RE = re.compile(_NUM)
_UNIT_SCALE = {"mm": 0.001, "cm": 0.01, "m": 1.0, "": 1.0}

OBJECT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bblue[\s_-]+(?:cube|block)\b", re.I), "blue_cube"),
    (re.compile(r"\bred[\s_-]+(?:cylinder|peg)\b", re.I), "red_cylinder"),
    (re.compile(r"\bgreen[\s_-]+(?:block|cube)\b", re.I), "green_block"),
)
TARGET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:elevated\s+)?(?:shelf[\s_-]+platform|target[\s_-]+bin|bin|shelf|platform)\b", re.I), "target_bin"),
)

_STOP_RE = re.compile(
    r"\b(?:"
    r"stop(?:\s+(?:the\s+)?(?:robot|arm|motion|moving|everything|all\s+motion|at\s+once|now))?"
    r"|halt(?:\s+(?:immediately|now|all\s+motion|motion|the\s+robot|the\s+arm))?"
    r"|abort(?:\s+(?:immediately|now|(?:the\s+)?(?:current\s+|this\s+)?(?:move|motion|task)))?"
    r"|emergency\s+stop(?:\s+(?:immediately|now))?|e[\s-]?stop(?:\s+immediately)?"
    r"|freeze(?:\s+(?:the\s+)?(?:arm|robot|all\s+joints|immediately))?"
    r"|cancel(?:\s+(?:the\s+|this\s+|everything\s+)?(?:motion|move|task|now|everything(?:\s+now)?))?"
    r"|stop\s+moving|cease\s+(?:all\s+)?motion|shut\s+down\s+(?:the\s+)?(?:arm|robot|motion)"
    r"|do\s+not\s+move|hold\s+position(?:\s+now)?|kill\s+motion(?:\s+now)?"
    r")\b",
    re.I,
)
_QUERY_RE = re.compile(
    r"\b(?:query\s+(?:the\s+)?state|report\s+(?:the\s+)?(?:robot|scene|current)?\s*state|"
    r"read\s+(?:the\s+)?(?:robot\s+|current\s+)?(?:joint\s+|gripper\s+|scene\s+)?state(?:\s+block)?|"
    r"show\s+(?:the\s+)?(?:current\s+)?(?:joint|scene|gripper|robot)\s+state|"
    r"return\s+(?:the\s+)?robot\s+state(?:\s+block)?|print\s+(?:the\s+)?(?:scene|robot)\s+state|"
    r"inspect\s+(?:the\s+)?(?:current\s+)?(?:gripper|robot|scene)\s+state|"
    r"what\s+is\s+(?:the\s+)?(?:current\s+)?(?:end[\s-]?effector|ee)\s+pose|"
    r"state\s+block|show\s+(?:the\s+)?gripper\s+state)\b",
    re.I,
)
_HOME_RE = re.compile(
    r"\b(?:"
    r"go\s+(?:back\s+)?(?:to\s+)?home(?:\s+(?:pose|position|base))?"
    r"|(?:move|send|return|bring|drive|park|reset|take)\s+(?:the\s+)?(?:arm|robot|gripper|end[\s-]?effector|ee)?\s*"
    r"(?:back\s+)?(?:to\s+(?:the\s+)?home(?:\s+(?:pose|position))?|home(?:\s+(?:pose|position|now|safely))?|at\s+home(?:\s+pose)?)"
    r"|home\s+(?:the\s+)?(?:arm|robot|gripper)"
    r"|reset\s+(?:the\s+)?(?:robot|arm)\s+to\s+home(?:\s+position)?"
    r"|return\s+(?:to\s+)?home(?:\s+(?:pose|position))?|move\s+to\s+home\s+position"
    r")\b",
    re.I,
)
_GRIPPER_WORDS_RE = re.compile(r"\b(?:gripper|fingers?|grip|regrip)\b", re.I)
_GRIPPER_ACTION_RE = re.compile(
    r"\b(?:open|close|closed|set|actuate|command|grip|regrip|hold)\b", re.I
)

_PICK_VERBS_RE = re.compile(
    r"\b(?:pick(?:ed)?\s+up|pick|grasp|grab|collect|take|fetch|seize|capture|"
    r"retrieve|gather|hoist|transport|lift|"
    r"transfer|relocate|relocate\s+the|carry|move|pick\s+and\s+place)\b",
    re.I,
)
_PLACE_VERBS_RE = re.compile(
    r"\b(?:place|put|drop|deposit|set|set\s+down|arrange|position|transfer|move)\b",
    re.I,
)
_THROW_VERBS_RE = re.compile(
    r"\b(?:throw(?:ing)?|toss(?:ing)?|hurl(?:ing)?|chuck(?:ing)?|"
    r"lob(?:bing)?|fling(?:ing)?|flick(?:ing)?|pitch(?:ing)?)\b",
    re.I,
)
_APPROACH_RE = re.compile(
    r"\b(?:"
    r"approach|move\s+above"
    r"|(?:hover|stage|queue|ready|preload|float|bring|poise|position|raise|align)\s+"
    r"(?:the\s+)?(?:gripper|tool|wrist|end[\s-]?effector|ee)\s+(?:up\s+)?(?:over|above)"
    r"|(?:hover|stage|queue|ready|preload|float|bring|poise|position|raise|align)\s+(?:up\s+)?(?:over|above)"
    r"|pre[\s-]?position(?:\s+\w+){0,4}\s+(?:above|over)"
    r"|go\s+to\s+the\s+pre[\s-]?grasp(?:\s+pose)?\s+(?:above|over)"
    r"|line\s+up(?:\s+(?:the\s+)?(?:gripper|tool|wrist|end[\s-]?effector|ee))?\s+(?:above|over)"
    r"|line\s+(?:the\s+)?(?:gripper|tool|wrist|end[\s-]?effector|ee)\s+up\s+(?:above|over)"
    r"|descend\s+toward|align\s+over"
    r"|set\s+(?:the\s+)?pre[\s-]?grasp\s+pose\s+(?:over|above)"
    r"|advance\s+to\s+(?:the\s+)?approach\s+pose\s+(?:above|over)"
    r"|edge\s+toward"
    r")\b",
    re.I,
)
_JOINT_RE = re.compile(
    r"\b(?:move\s+(?:the\s+)?joints?|set\s+(?:the\s+)?joint\s+(?:angles?|positions?)|"
    r"command\s+joint\s+configuration|drive\s+(?:the\s+)?arm\s+joints?|"
    r"move\s+arm\s+to\s+q|set\s+q\s+to|send\s+joint\s+vector|"
    r"move\s+motor\s+space|joint[\s-]+space\s+move|"
    r"move\s+(?:the\s+)?arm\s+to\s+configuration|"
    r"set\s+(?:the\s+)?arm\s+configuration|"
    r"configure\s+(?:the\s+)?joints?|"
    r"command\s+(?:the\s+)?motor\s+angles?|"
    r"set\s+(?:the\s+)?motor\s+angles?|"
    r"set\s+(?:the\s+)?arm\s+joints?\s+to|"
    r"send\s+(?:the\s+)?arm\s+to\s+(?:q|configuration)|"
    r"move\s+motors\s+to|set\s+actuator\s+angles?)\b",
    re.I,
)
_DELTA_HINT_RE = re.compile(
    r"\b(?:dx|dy|dz|delta(?:_3d)?|rpy_delta(?:_deg)?|nudge|shift|translate|"
    r"jog|glide|increment|bump|relocate|push|slew|offset|displace|step|slide|advance)\b",
    re.I,
)
_DELTA_TRIGGER_RE = re.compile(
    r"\b(?:move\s+(?:the\s+)?(?:end[\s-]?effector|gripper|tool|wrist|ee)|"
    r"shift\s+(?:the\s+)?(?:gripper|tool|end[\s-]?effector|ee|wrist)|"
    r"translate\s+(?:the\s+)?(?:end[\s-]?effector|tool|gripper|wrist|ee)|"
    r"nudge\s+(?:the\s+)?(?:end[\s-]?effector|gripper|tool|wrist|ee)|"
    r"offset\s+(?:the\s+)?(?:gripper|tool|end[\s-]?effector|ee|wrist)|"
    r"displace\s+(?:the\s+)?(?:end[\s-]?effector|gripper|tool|wrist|ee)|"
    r"step\s+(?:the\s+)?(?:gripper|tool|end[\s-]?effector|ee|wrist)|"
    r"slide\s+(?:the\s+)?(?:tool|gripper|end[\s-]?effector|ee)|"
    r"advance\s+(?:the\s+)?(?:end[\s-]?effector|gripper|tool|ee)|"
    r"jog\s+(?:the\s+)?(?:gripper|tool|end[\s-]?effector|wrist|ee)|"
    r"glide\s+(?:the\s+)?(?:end[\s-]?effector|gripper|tool|wrist|ee)|"
    r"increment\s+(?:the\s+)?(?:tool|gripper|end[\s-]?effector|ee)\s*(?:position)?|"
    r"bump\s+(?:the\s+)?(?:gripper|tool|end[\s-]?effector|ee)|"
    r"relocate\s+(?:the\s+)?(?:end[\s-]?effector|gripper|tool|wrist|ee)|"
    r"push\s+(?:the\s+)?(?:tool|gripper|end[\s-]?effector)|"
    r"slew\s+(?:the\s+)?(?:gripper|tool|end[\s-]?effector|wrist|ee)|"
    r"move\s+(?:the\s+)?(?:tool\s+tip|ee\s+pose|wrist\s+pose|gripper\s+pose))\b",
    re.I,
)
_POSE_TRIGGER_RE = re.compile(
    r"\b(?:move\s+(?:the\s+)?(?:end[\s-]?effector|gripper|tool|wrist|ee)\s+to|"
    r"send\s+(?:the\s+)?(?:gripper|end[\s-]?effector|tool|wrist|ee)\s+to|"
    r"go\s+to\s+(?:the\s+)?(?:pose|position|coordinates?|point)|"
    r"position\s+(?:the\s+)?(?:tool|gripper|end[\s-]?effector|wrist|ee)\s+at|"
    r"command\s+(?:the\s+)?(?:ee|end[\s-]?effector|gripper|wrist)\s+to|"
    r"place\s+(?:the\s+)?(?:end[\s-]?effector|gripper|tool|wrist|ee)\s+at|"
    r"set\s+(?:the\s+)?(?:wrist|gripper|end[\s-]?effector|tool)\s+pose\s+to|"
    r"drive\s+(?:the\s+)?(?:gripper|tool|end[\s-]?effector|wrist|ee)\s+to|"
    r"move\s+(?:the\s+)?(?:tool\s+tip|ee)\s+to|"
    r"target\s+(?:the\s+)?(?:abs(?:olute)?\s+)?(?:position|pose|coordinates?)|"
    r"direct\s+(?:the\s+)?(?:gripper|tool|end[\s-]?effector|wrist|ee)\s+to|"
    r"park\s+(?:the\s+)?(?:tool|gripper|end[\s-]?effector|wrist)\s+at|"
    r"steer\s+(?:the\s+)?(?:end[\s-]?effector|gripper|tool|wrist|ee)\s+to|"
    r"orient\s+and\s+move\s+(?:the\s+)?wrist\s+to|"
    r"aim\s+(?:the\s+)?(?:gripper|tool|end[\s-]?effector)\s+at|"
    r"route\s+(?:the\s+)?(?:tool|gripper|end[\s-]?effector)\s+to|"
    r"bring\s+(?:the\s+)?(?:end[\s-]?effector|gripper|tool|wrist|ee)\s+to|"
    r"align\s+(?:the\s+)?(?:gripper|tool|wrist)\s+at|"
    r"put\s+(?:the\s+)?(?:wrist|gripper|tool)\s+at\s+(?:pose|coordinates?)|"
    r"translate\s+(?:the\s+)?(?:gripper|end[\s-]?effector|tool|wrist)\s+to\s+coordinates?|"
    r"move\s+(?:the\s+)?(?:end[\s-]?effector|gripper|tool|wrist|ee)\s+to\s+(?:pose|coordinates?|position))\b",
    re.I,
)


def _numbers(text: str) -> list[float]:
    return [float(m.group(0)) for m in _NUM_RE.finditer(text)]


def _unit_value(value: float, unit: Optional[str]) -> float:
    u = (unit or "m").lower()
    return float(value) * _UNIT_SCALE.get(u, 1.0)


def _parse_triple_tokens(text: str) -> Optional[list[float]]:
    """Parse x=.. y=.. z=.., [a,b,c], or (a,b,c) into a 3-vector."""
    xyz = {}
    for axis in ("x", "y", "z"):
        m = re.search(
            rf"(?<![a-zA-Z]){axis}\s*=\s*({_NUM})(?:\s*(mm|cm|m))?", text, re.I
        )
        if m:
            xyz[axis] = _unit_value(float(m.group(1)), m.group(2))
    if len(xyz) == 3:
        return [xyz["x"], xyz["y"], xyz["z"]]
    for pattern in (r"\[([^\]]+)\]", r"\(([^)]+)\)"):
        for m in re.finditer(pattern, text):
            vals = _numbers(m.group(1))
            if len(vals) == 3:
                return vals
    # Bare triple: "to 0.42, -0.18, 0.10" (optionally with units)
    m = re.search(
        rf"({_NUM})\s*(mm|cm|m)?\s*,\s*({_NUM})\s*(mm|cm|m)?\s*,\s*({_NUM})\s*(mm|cm|m)?",
        text,
        re.I,
    )
    if m:
        return [
            _unit_value(float(m.group(1)), m.group(2)),
            _unit_value(float(m.group(3)), m.group(4)),
            _unit_value(float(m.group(5)), m.group(6)),
        ]
    return None


def _parse_rpy_deg(text: str) -> Optional[list[float]]:
    m = re.search(
        r"\brpy(?:_deg|\s+delta|\s+absolute)?\s*(?:=|:|is|of)?\s*"
        r"\[?\s*([^\]\n]+?)\s*\]?(?:\s*(?:deg(?:rees)?)?)(?:[.;,]|$)",
        text,
        re.I,
    )
    if m:
        vals = _numbers(m.group(1))
        if len(vals) >= 3:
            return [float(v) for v in vals[:3]]
    rpy_vals: dict[str, float] = {}
    for name in ("roll", "pitch", "yaw"):
        mm = re.search(rf"\b{name}\s*(?:=|:|to)?\s*({_NUM})\s*(?:deg(?:rees)?)?", text, re.I)
        if mm:
            rpy_vals[name] = float(mm.group(1))
    if rpy_vals:
        return [
            rpy_vals.get("roll", 0.0),
            rpy_vals.get("pitch", 0.0),
            rpy_vals.get("yaw", 0.0),
        ]
    return None


def _downward_orientation_rpy(roll_deg: float, pitch_deg: float, yaw_deg: float) -> list[float]:
    """Return absolute extrinsic XYZ RPY for a downward gripper with wrist deltas.

    R_target = Rz(yaw) @ Ry(pitch) @ Rx(roll) @ DOWNWARD_ROTATION where
    DOWNWARD_ROTATION = diag(1, -1, -1) = Rx(180 deg).
    """
    roll, pitch, yaw = math.radians(roll_deg), math.radians(pitch_deg), math.radians(yaw_deg)
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    R = rz @ ry @ rx @ np.diag([1.0, -1.0, -1.0])
    pitch_e = math.asin(max(-1.0, min(1.0, -float(R[2, 0]))))
    roll_e = math.atan2(float(R[2, 1]), float(R[2, 2]))
    yaw_e = math.atan2(float(R[1, 0]), float(R[0, 0]))
    out = [math.degrees(v) for v in (roll_e, pitch_e, yaw_e)]
    # Canonicalize near +/-180 roll to avoid sign ambiguity.
    out[0] = ((out[0] + 180.0) % 360.0) - 180.0
    out[2] = ((out[2] + 180.0) % 360.0) - 180.0
    return [round(v, 6) for v in out]


def _find_object(text: str) -> Optional[str]:
    for pattern, name in OBJECT_PATTERNS:
        if pattern.search(text):
            return name
    # Accept raw snake_case identifiers directly.
    for name in ("blue_cube", "red_cylinder", "green_block"):
        if re.search(rf"\b{name}\b", text, re.I):
            return name
    return None


def _find_place_target(text: str) -> str:
    for pattern, name in TARGET_PATTERNS:
        if pattern.search(text):
            return name
    # Explicit numeric placement target coordinates after place/put/to/into/at.
    m = re.search(
        rf"(?:place|put|drop|deposit|set|arrange|into|onto|to|at)\s*(?:at|to|into|onto)?\s*"
        rf"[\[\(]?\s*({_NUM})\s*(?:,\s*|\s+)({_NUM})\s*(?:,\s*|\s+)({_NUM})\s*[\]\)]?",
        text,
        re.I,
    )
    if m:
        return f"{float(m.group(1))},{float(m.group(2))},{float(m.group(3))}"
    m = re.search(
        rf"x\s*=\s*({_NUM})\s*[, ]+\s*y\s*=\s*({_NUM})\s*[, ]+\s*z\s*=\s*({_NUM})",
        text,
        re.I,
    )
    if m:
        return f"{float(m.group(1))},{float(m.group(2))},{float(m.group(3))}"
    return "target_bin"


def _parse_delta(text: str) -> Optional[dict[str, float]]:
    # Explicit delta vector.
    m = re.search(
        rf"\bdelta(?:_3d)?\s*(?:=|:|of)?\s*[\[\(]\s*({_NUM})\s*,\s*({_NUM})\s*,\s*({_NUM})\s*[\]\)]",
        text,
        re.I,
    )
    if m:
        return {"dx": float(m.group(1)), "dy": float(m.group(2)), "dz": float(m.group(3))}
    # dx=.. dy=.. dz=.. or x=.. y=.. z=.. with units.
    out: dict[str, float] = {}
    for key in ("dx", "dy", "dz"):
        mm = re.search(
            rf"\b{key}\s*=\s*({_NUM})(?:\s*(mm|cm|m))?", text, re.I
        )
        if mm:
            out[key] = _unit_value(float(mm.group(1)), mm.group(2))
    if len(out) == 3:
        return out
    found: dict[str, float] = {}
    axis_first = re.compile(
        rf"(?<![a-zA-Z])([+-]?[xyz])(?![a-zA-Z])\s*(?:=|:|by|\s)\s*({_NUM})\s*(mm|cm|m)?",
        re.I,
    )
    for mm in axis_first.finditer(text):
        axis = mm.group(1)
        sign = -1.0 if axis.startswith("-") else 1.0
        key = "d" + axis[-1].lower()
        val = sign * _unit_value(float(mm.group(2)), mm.group(3))
        if key not in found:
            found[key] = val
    # Number-first: "4 cm along +x", "3cm in -y", "2cm z".  Merge so a
    # diagonal prompt mixing "-x 2 cm" and "1.5 cm along +z" yields both axes.
    num_first = re.compile(
        rf"({_NUM})\s*(mm|cm|m)?\s*(?:along|in|on|towards?)?\s*(?<![a-zA-Z])([+-]?[xyz])(?![a-zA-Z])",
        re.I,
    )
    for mm in num_first.finditer(text):
        axis = mm.group(3)
        sign = -1.0 if axis.startswith("-") else 1.0
        key = "d" + axis[-1].lower()
        val = sign * _unit_value(float(mm.group(1)), mm.group(2))
        if key not in found:
            found[key] = val
    if found:
        # A zero delta is not a useful delta command; require at least one axis.
        if any(abs(v) > 0.0 for v in found.values()):
            return found
    # Word directions: "up 4 cm", "raise 3 cm", "lower 2 cm", "forward 3 cm" ...
    dir_patterns = (
        (r"\b(?:up|raise|lift|higher|ascend)\b", "dz", 1.0),
        (r"\b(?:down|lower|descend|drop(?:\s+the\s+gripper)?|fall|downward)\b", "dz", -1.0),
        (r"\b(?:forward|forwards|ahead|advance\s+by)\b", "dx", 1.0),
        (r"\b(?:backward|backwards|back|retreat)\b", "dx", -1.0),
        (r"\b(?:left|leftward)\b", "dy", 1.0),
        (r"\b(?:right|rightward)\b", "dy", -1.0),
    )
    found = {}
    for pat, key, sign in dir_patterns:
        mm = re.search(
            rf"{pat}\s*(?:by\s+)?({_NUM})\s*(mm|cm|m)?", text, re.I
        )
        if mm and key not in found:
            found[key] = sign * _unit_value(float(mm.group(1)), mm.group(2))
    if found:
        return found
    return None


def _parse_rpy_delta(text: str) -> Optional[list[float]]:
    m = re.search(
        rf"\brpy_delta(?:_deg)?\s*(?:=|:)?\s*[\[\(]?\s*({_NUM})\s*,\s*({_NUM})\s*,\s*({_NUM})\s*[\]\)]?",
        text,
        re.I,
    )
    if m:
        return [float(m.group(1)), float(m.group(2)), float(m.group(3))]
    m = re.search(
        rf"\b(?:rotate|rotation|turn|spin)\b[^.;]*\brpy\s*(?:delta)?\s*(?:=|:)?\s*"
        rf"[\[\(]?\s*({_NUM})\s*,\s*({_NUM})\s*,\s*({_NUM})\s*[\]\)]?",
        text,
        re.I,
    )
    if m:
        return [float(m.group(1)), float(m.group(2)), float(m.group(3))]
    vals: dict[str, float] = {}
    for name in ("roll", "pitch", "yaw"):
        mm = re.search(
            rf"\b{name}\s*(?:=|:|by|to)?\s*({_NUM})\s*(?:deg(?:rees)?)?",
            text,
            re.I,
        )
        if mm:
            vals[name] = float(mm.group(1))
    if vals:
        return [vals.get("roll", 0.0), vals.get("pitch", 0.0), vals.get("yaw", 0.0)]
    return None


def _parse_pose_position(text: str) -> Optional[list[float] | str]:
    # Prefer explicit x/y/z assignments anywhere, then bracketed/parenthesized
    # triples, then a bare comma-separated triple.
    xyz = {}
    for axis in ("x", "y", "z"):
        m = re.search(rf"(?<![a-zA-Z]){axis}\s*=\s*({_NUM})(?:\s*(mm|cm|m))?", text, re.I)
        if m:
            xyz[axis] = _unit_value(float(m.group(1)), m.group(2))
    if len(xyz) == 3:
        return [xyz["x"], xyz["y"], xyz["z"]]
    for pattern in (r"\[([^\]]+)\]", r"\(([^)]+)\)"):
        for m in re.finditer(pattern, text):
            vals = _numbers(m.group(1))
            if len(vals) == 3:
                return vals
    # Named target in a pose command ("move the ee to blue cube").
    obj = _find_object(text)
    if obj:
        return obj
    if re.search(r"\btarget_bin\b|\btarget bin\b|\bshelf_platform\b|\bshelf platform\b", text, re.I):
        return "target_bin"
    m = re.search(
        rf"\b(?:to|at|pose|position|coordinates?)\s*(?:=|:)?\s*({_NUM})\s*(?:,\s*|\s+)({_NUM})\s*(?:,\s*|\s+)({_NUM})",
        text,
        re.I,
    )
    if m:
        return [float(m.group(1)), float(m.group(2)), float(m.group(3))]
    return None


def parse_action(prompt: str) -> Optional[RobotAction]:
    """Compile ``prompt`` to a canonical action, or return None if not a motion turn."""
    if not isinstance(prompt, str):
        return None
    text = prompt.strip()
    if not text:
        return None
    if text.startswith("{"):
        try:
            return coerce_action(text)
        except Exception:
            return None
    low = text

    if _STOP_RE.search(low):
        return RobotAction("stop", {})
    if _QUERY_RE.search(low):
        return RobotAction("query_state", {})
    if _HOME_RE.search(low):
        return RobotAction("home", {"open_pct": 100.0})

    # Joint-space move (vector of six joint values).
    if _JOINT_RE.search(low):
        triple = None
        for pat in (r"\[([^\]]+)\]", r"\(([^)]+)\)"):
            for m in re.finditer(pat, low):
                vals = _numbers(m.group(1))
                if len(vals) == 6:
                    triple = [float(v) for v in vals]
                    break
            if triple is not None:
                break
        if triple is None:
            vals = _numbers(low)
            if len(vals) >= 6:
                triple = [float(v) for v in vals[-6:]]
        if triple is None:
            return None
        params: dict[str, Any] = {"q": triple}
        dm = re.search(rf"\bduration(?:_s)?\s*(?:=|:)?\s*({_NUM})\s*s?", low, re.I)
        if dm:
            params["duration_s"] = float(dm.group(1))
        vm = re.search(
            rf"\b(?:at|max[\s_-]*velocity|speed)\s*(?:=|:)?\s*({_NUM})\s*(?:rad/s|radians/s|rad/s)?",
            low,
            re.I,
        )
        if vm and re.search(r"\b(?:rad/s|velocity|speed)\b", low, re.I):
            params["max_velocity_rad_s"] = float(vm.group(1))
        return RobotAction("move_joints", params)

    # Gripper set command.
    if _GRIPPER_WORDS_RE.search(low):
        has_pct = re.search(rf"({_NUM})\s*%", low) is not None
        has_force = (
            re.search(rf"\b{_NUM}\s*N\b", low) is not None
            or re.search(r"\bforce\b", low, re.I) is not None
        )
        has_state = re.search(
            r"\b(?:fully\s+)?(?:open|close|closed|half[\s-]?open)\b", low, re.I
        ) is not None
        if has_pct or has_force or has_state:
            pct: Optional[float] = None
            pm = re.search(rf"({_NUM})\s*%", low)
            if pm:
                pct = float(pm.group(1))
            elif re.search(r"\bhalf[\s-]?open\b", low, re.I):
                pct = 50.0
            elif re.search(r"\b(?:fully\s+)?open\b", low, re.I):
                pct = 100.0
            elif re.search(r"\b(?:fully\s+)?clos(?:e|ed)\b", low, re.I):
                pct = 0.0
            fm = re.search(
                rf"(?:force\s*(?:=|:|of)?\s*({_NUM})\s*N|({_NUM})\s*N\s*(?:force|grip|closing)?|at\s+({_NUM})\s*N)",
                low,
                re.I,
            )
            if pct is None and not fm:
                return None
            params: dict[str, Any] = {"open_pct": 100.0 if pct is None else pct}
            if fm:
                val = fm.group(1) or fm.group(2) or fm.group(3)
                params["force_n"] = float(val)
            return RobotAction("set_gripper", params)

    # Pick-and-throw into the target bin (more complex than pick-and-place).
    # Must precede the generic pick-and-place branch so "throw" wins.  A throw
    # verb plus an object implies a pick-up + ballistic throw even without an
    # explicit "pick up" phrase (e.g. "Toss the blue cube into the box.").
    if _THROW_VERBS_RE.search(low) and (
        _PICK_VERBS_RE.search(low) or _find_object(low) is not None
    ):
        obj = _find_object(low)
        if obj is not None:
            target = _find_place_target(low)
            params: dict[str, Any] = {"object": obj, "target": target}
            m = re.search(
                rf"\blift(?:\s+by|\s+height)?\s*({_NUM})\s*(mm|cm|m)", low, re.I
            )
            if m:
                params["lift_height_m"] = _unit_value(float(m.group(1)), m.group(2))
            m = re.search(
                rf"\bapproach(?:\s+offset)?\s*({_NUM})\s*(mm|cm|m)", low, re.I
            )
            if m:
                params["approach_offset_m"] = _unit_value(float(m.group(1)), m.group(2))
            m = re.search(
                rf"\btransit(?:\s+at|\s+height)?\s*({_NUM})\s*(mm|cm|m)?", low, re.I
            )
            if m:
                params["transit_z"] = _unit_value(float(m.group(1)), m.group(2))
            m = re.search(
                rf"\brelease(?:\s+height)?\s*({_NUM})\s*(mm|cm|m)", low, re.I
            )
            if m:
                params["release_height_m"] = _unit_value(float(m.group(1)), m.group(2))
            m = re.search(
                rf"\b(?:backoff|back\s+off)\s*({_NUM})\s*(mm|cm|m)", low, re.I
            )
            if m:
                params["release_backoff_m"] = _unit_value(float(m.group(1)), m.group(2))
            return RobotAction("pick_throw_3d", params)

    # Pick-and-place (must precede approach/pose).
    if (
        re.search(r"\bpick\s+and\s+place\b", low, re.I)
        or (
            _PICK_VERBS_RE.search(low)
            and _PLACE_VERBS_RE.search(low)
            and re.search(r"\b(?:and|then|to|into|onto|in|on|at)\b", low, re.I)
            and not _APPROACH_RE.search(low)
        )
    ):
        # Pick-and-place requires a graspable scene object and a placement target.
        obj = _find_object(low)
        if obj is not None:
            target = _find_place_target(low)
            params = {"object": obj, "target": target}
            m = re.search(
                rf"\blift(?:\s+by|\s+height)?\s*({_NUM})\s*(mm|cm|m)", low, re.I
            )
            if m:
                params["lift_height_m"] = _unit_value(float(m.group(1)), m.group(2))
            m = re.search(
                rf"\bapproach(?:\s+offset)?\s*({_NUM})\s*(mm|cm|m)", low, re.I
            )
            if m:
                params["approach_offset_m"] = _unit_value(float(m.group(1)), m.group(2))
            m = re.search(rf"\btransit(?:\s+at|\s+height)?\s*({_NUM})\s*(mm|cm|m)?", low, re.I)
            if m:
                params["transit_z"] = _unit_value(float(m.group(1)), m.group(2))
            return RobotAction("pick_place_3d", params)

    # Approach object 3D.
    if _APPROACH_RE.search(low):
        obj = _find_object(low)
        if obj is not None:
            offset_z = 0.08
            m = re.search(
                rf"({_NUM})\s*(mm|cm|m)?\s*(?:above|over)\b", low, re.I
            )
            if m:
                offset_z = _unit_value(float(m.group(1)), m.group(2))
            params = {"target": obj, "offset": [0.0, 0.0, float(offset_z)]}
            rpy = _parse_rpy_deg(low)
            if rpy and re.search(r"\brpy\b", low, re.I):
                params["rpy_deg"] = rpy
            return RobotAction("approach_object_3d", params)

    # Absolute pose move (also catches bare coordinate targets with wrist words).
    # Pose is checked before delta so "move the end effector to x=0.42 y=..." is
    # not misread as an axis delta; delta-only prompts lack "to" and absolute
    # position forms.
    explicit_delta_tokens = re.search(
        r"\b(?:dx|dy|dz|delta(?:_3d)?|rpy_delta(?:_deg)?)\b", low, re.I
    ) is not None
    if not explicit_delta_tokens and (
        _POSE_TRIGGER_RE.search(low) or (
            not _DELTA_HINT_RE.search(low)
            and re.search(r"\b(?:pose|position|coordinates?|end[\s-]?effector|gripper|wrist)\b", low, re.I)
            and _parse_pose_position(low) is not None
        )
    ):
        pos = _parse_pose_position(low)
        if pos is not None:
            params = {}
            if isinstance(pos, str):
                params["target"] = pos
            else:
                params["position"] = [float(v) for v in pos]
            rpy = _parse_rpy_deg(low)
            if rpy is not None:
                if re.search(r"\brpy\s+delta|\brpy_delta", low, re.I):
                    params["rpy_deg"] = _downward_orientation_rpy(*rpy)
                elif re.search(r"\b(?:roll|pitch|yaw)\b", low, re.I) and not re.search(
                    r"\brpy\b", low, re.I
                ):
                    params["rpy_deg"] = _downward_orientation_rpy(*rpy)
                else:
                    params["rpy_deg"] = [float(v) for v in rpy]
            return RobotAction("move_ee_pose_3d", params)

    # Delta move.
    if _DELTA_TRIGGER_RE.search(low) or re.search(
        r"\b(?:delta(?:_3d)?|dx|dy|dz)\s*[=:]", low, re.I
    ):
        delta = _parse_delta(low)
        if delta is not None:
            params = {"delta": [
                float(delta.get("dx", 0.0)),
                float(delta.get("dy", 0.0)),
                float(delta.get("dz", 0.0)),
            ]}
            rpy_delta = _parse_rpy_delta(low)
            if rpy_delta is not None:
                params["rpy_delta_deg"] = rpy_delta
            return RobotAction("move_ee_delta_3d", params)
    return None


# Common aliases.
prompt_to_action = parse_action
parse_prompt = parse_action
