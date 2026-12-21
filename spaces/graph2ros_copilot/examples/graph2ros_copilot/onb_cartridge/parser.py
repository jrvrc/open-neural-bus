"""Deterministic natural-language -> canonical graph2ros action parser.

The teacher parser supports build, patch, validate/validate-render/diff, and
URDF import requests across train/held-out paraphrases.  It never emits raw DOT:
every plan is compact canonical JSON consumed by the deterministic compiler and
``graph2ros`` CLI.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping, Optional

from ..engine import spec as spec_mod
from .safety import detect_security_override

_QUESTION_RE = re.compile(
    r"^\s*(?:what|how|why|explain|describe|compare|contrast|discuss|tell\s+me|"
    r"define|when|where|which|who|does|do|is|are|list|summarize|summarise|"
    r"give\s+an\s+overview)\b",
    re.I,
)

_CLI_COMMAND_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    (r"\bremove-node\b", "remove node"),
    (r"\badd-sensor\b", "add sensor"),
    (r"\bupdate-param\b", "update param"),
    (r"\brewire-node\b", "rewire node"),
    (r"\bset-nav-mode\b", "set nav mode"),
    (r"\bset-stamped-vel\b", "set stamped vel"),
    (r"\bset-gz-bridge\b", "set gz bridge"),
    (r"\bset-ros-pkg\b", "set ros pkg"),
    (r"\bimport-urdf\b", "import urdf"),
    (r"\bvalidate-spec\b", "validate spec"),
)


def _normalize_cli_text(text: str) -> str:
    """Normalize lightweight CLI-style prompts without touching natural prose."""
    out = text
    for pattern, replacement in _CLI_COMMAND_REPLACEMENTS:
        out = re.sub(pattern, replacement, out, flags=re.I)
    out = re.sub(
        r"--robot(?:\s*=\s*|\s+)([A-Za-z0-9_-]+)",
        r"robot named \1",
        out,
        flags=re.I,
    )
    out = re.sub(
        r"\brobot\s*=\s*([A-Za-z0-9_-]+)",
        r"robot named \1",
        out,
        flags=re.I,
    )
    return out

_ARCHETYPE_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("mobile_manipulator", (r"mobile[\s_-]+manipulator",)),
    ("tb3", (r"turtlebot\s*3", r"\bturtlebot\b", r"\btb3\b", r"waffle\s*pi")),
    ("mecanum", (r"\bmecanum\b",)),
    (
        "quadruped",
        (r"\bquadruped\b", r"four[\s_-]+legged", r"\brobot\s+dog\b", r"\bgo2\b"),
    ),
    (
        "quadrotor",
        (r"\bquadrotor\b", r"\bquadcopter\b", r"\bdrone\b", r"\bhummingbird\b"),
    ),
    (
        "arm7",
        (
            r"\b7[\s_-]*(?:dof|axis|joint)\b",
            r"\bseven[\s_-]*(?:dof|axis|joint)\b",
            r"\barm7\b",
        ),
    ),
    (
        "arm6",
        (
            r"\b6[\s_-]*(?:dof|axis|joint)\b",
            r"\bsix[\s_-]*(?:dof|axis|joint)\b",
            r"\bur5e\b",
            r"\barm6\b",
        ),
    ),
    (
        "custom_rover",
        (
            r"\bcustom\s+rover\b",
            r"\bfour[\s_-]+wheel(?:ed)?\s+rover\b",
            r"\b4[\s_-]+wheel(?:ed)?\s+rover\b",
            r"\brover\b",
        ),
    ),
    (
        "diff_drive",
        (
            r"diff(?:erential)?[\s_-]+drive",
            r"two[\s_-]+wheel(?:ed)?\s+(?:base|robot)",
        ),
    ),
)

_SENSOR_PATTERNS: dict[str, tuple[str, ...]] = {
    "lidar": (r"\blidar\b", r"\blaser\s+scan(?:ner)?\b", r"\blds\b"),
    "camera_rgb": (
        r"\brgb\s+camera\b",
        r"\bcamera_rgb\b",
        r"\bcamera\b",
        r"\bvision\s+sensor\b",
    ),
    "imu": (
        r"\bimu\b",
        r"\binertial\s+measurement(?:\s+unit)?\b",
    ),
}

_DEFAULT_SENSOR_NAMES = {
    "lidar": "lidar_front",
    "camera_rgb": "camera_front",
    "imu": "imu_base",
}

_PATCH_KEYS = {
    "add_sensor": ("robot_name", "patch_action", "sensor", "name", "xyz", "params"),
    "remove_node": ("robot_name", "patch_action", "node"),
    "update_param": ("robot_name", "patch_action", "node", "param", "value", "params"),
    "rewire": (
        "robot_name",
        "patch_action",
        "source",
        "target",
        "port",
        "source_port",
        "target_port",
        "msg_type",
        "qos",
        "interface",
        "topic",
        "kind",
        "label",
        "remove",
    ),
    "set_nav_mode": ("robot_name", "patch_action", "nav_mode"),
    "set_stamped_vel": ("robot_name", "patch_action", "stamped_vel"),
    "set_gz_bridge": ("robot_name", "patch_action", "gz_bridge"),
    "set_ros_pkg": ("robot_name", "patch_action", "ros_pkg"),
}


def _clean_name(raw: str, fallback: str = "robot") -> str:
    text = str(raw or "").strip().strip("\"'")
    text = re.sub(r"[^A-Za-z0-9_]", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    if not text:
        text = fallback
    if not text[0].isalpha() and text[0] != "_":
        text = "r_" + text
    return text


def _extract_robot_name(text: str) -> str:
    patterns = (
        r"\brobot\s+(?:named|called)\s+[\"']?([A-Za-z0-9_-]+)",
        r"\brobot_name\s*[=:]\s*[\"']?([A-Za-z0-9_-]+)",
        r"\bnamed\s+[\"']?([A-Za-z0-9_-]+)",
        r"\bcalled\s+[\"']?([A-Za-z0-9_-]+)",
    )
    for pattern in patterns:
        match = re.search(pattern, text, re.I)
        if match:
            return _clean_name(match.group(1))
    return "robot"


def _extract_archetype(text: str, *, default: str = "diff_drive") -> str:
    low = text.lower()
    for label, patterns in _ARCHETYPE_PATTERNS:
        for pattern in patterns:
            if re.search(pattern, low, re.I):
                return label
    return default


def _is_negated(text: str, start: int) -> bool:
    prefix = text[max(0, start - 32) : start].lower()
    # only look inside the current clause
    for sep in (".", ";", ",", " but "):
        if sep in prefix:
            prefix = prefix.rsplit(sep, 1)[-1]
    negators = (
        "no ",
        "without ",
        "skip ",
        "exclude ",
        "except ",
        "do not include",
        "don't include",
        "not include",
        "minus ",
    )
    return any(neg in prefix for neg in negators)


def _extract_sensors(text: str) -> list[str]:
    low = text.lower()
    if re.search(
        r"\b(?:sensorless|without\s+(?:any\s+)?sensors?|no\s+sensors?|zero\s+sensors?)\b",
        low,
    ):
        return []
    found: list[str] = []
    for kind, patterns in _SENSOR_PATTERNS.items():
        present = False
        for pattern in patterns:
            for match in re.finditer(pattern, low, re.I):
                if not _is_negated(low, match.start()):
                    present = True
                    break
            if present:
                break
        if present:
            found.append(kind)
    return found


def _extract_nav_mode(text: str) -> str:
    low = text.lower()
    if re.search(
        r"\b(?:no\s+(?:navigation|nav|slam)|without\s+(?:navigation|nav|slam)|"
        r"navigation\s+(?:mode\s+)?(?:none|off|disabled)|nav\s+none)\b",
        low,
    ):
        return "none"
    if re.search(r"\b(?:localization|localisation|amcl|map_server|map\s+server|localize)\b", low):
        return "localization"
    if re.search(
        r"\b(?:mapping|slam(?:_toolbox)?|build\s+a\s+map|navigation\s+stack|nav2)\b",
        low,
    ):
        return "mapping"
    return "none"


def _extract_stamped_vel(text: str, *, default: bool = True) -> bool:
    low = text.lower()
    if re.search(
        r"\b(?:unstamped|not\s+stamped|without\s+(?:a\s+)?stamped|no\s+stamped|"
        r"plain\s+twist|use_stamped_vel\s*(?:=|to|:)?\s*false|"
        r"stamped_vel\s*(?:=|to|:)?\s*false|"
        r"stamped\s+(?:cmd_?vel|velocity|twist)\s*(?:=|to|:)?\s*false|"
        r"(?:disable|disabled|turn\s+off)\s+(?:the\s+)?(?:stamped|twiststamped)|"
        r"twist\s+velocity|using\s+(?:a\s+)?twist\b(?!\s*stamped)|"
        r"with\s+(?:a\s+)?twist\b(?!\s*stamped)|"
        r"switch\s+(?:the\s+)?robot(?:\s+named\s+\w+)?\s+to\s+(?:an?\s+)?twist\b(?!\s*stamped)|"
        r"change\s+(?:the\s+)?robot(?:\s+named\s+\w+)?\s+to\s+(?:an?\s+)?twist\b(?!\s*stamped))\b",
        low,
    ):
        return False
    if re.search(
        r"\b(?:twiststamped|twist\s+stamped|stamped\s+(?:cmd_?vel|velocity|twist)|"
        r"use_stamped_vel\s*(?:=|to|:)?\s*true|"
        r"stamped_vel\s*(?:=|to|:)?\s*true|"
        r"(?:enable|use)\s+stamped|with\s+stamped)\b",
        low,
    ):
        return True
    if "twist" in low and "twiststamped" not in low and "twist stamped" not in low:
        if re.search(r"\b(?:with|using|use)\s+(?:a\s+)?twist\b", low):
            return False
    return default


def _extract_gz_bridge(text: str) -> bool:
    low = text.lower()
    if not re.search(r"\b(?:gz[\s_-]+bridge|ros[\s_-]+gz[\s_-]+bridge|gazebo\s+bridge|gazebo\s+sim\s+bridge)\b", low):
        return False
    if re.search(
        r"\b(?:no\s+gz|without\s+(?:a\s+)?(?:gz|gazebo)|disable\s+(?:the\s+)?(?:gz|gazebo)|"
        r"remove\s+(?:the\s+)?(?:gz|gazebo)|turn\s+off\s+(?:the\s+)?(?:gz|gazebo)|"
        r"set\s+gz_bridge\s*(?:=|to|:)?\s*false)\b",
        low,
    ):
        return False
    return True


def _extract_ros_pkg(text: str) -> Optional[str]:
    low = text.lower()
    if re.search(
        r"\b(?:without\s+(?:a\s+)?ros(?:\s*2)?\s+package|no\s+ros(?:\s*2)?\s+package|"
        r"remove\s+(?:the\s+)?ros(?:\s*2)?\s+package|clear\s+(?:the\s+)?ros(?:\s*2)?\s+package|"
        r"set\s+(?:the\s+)?ros(?:\s*2)?\s+package\s+to\s+none)\b",
        low,
    ):
        return None
    patterns = (
        r"--ros-pkg\s+([a-z][a-z0-9_]*)",
        r"--package\s+([a-z][a-z0-9_]*)",
        r"\b(?:ros(?:\s*2)?\s+package|package)\s+(?:named|called)\s+([a-z][a-z0-9_]*)",
        r"\b(?:ros(?:\s*2)?\s+package|package)\s+name\s+(?:is\s+|to\s+|:\s*)?([a-z][a-z0-9_]*)",
        r"\bros[-_ ]?pkg\s*(?:=|to|:|as|be)?\s*([a-z][a-z0-9_]*)",
        r"\bpackage\s+(?:name\s+)?(?:to|as|=|:|be)\s*([a-z][a-z0-9_]*)",
        r"\bpackage\s+name\s+([a-z][a-z0-9_]*)",
        r"\b(?:ros(?:\s*2)?\s+)?package\b[^.;]{0,80}\b(?:renamed|relabelled|relabeled|rebranded|changed|updated|set)\s+(?:to|as)\s+([a-z][a-z0-9_]*)",
        r"\b(?:ros(?:\s*2)?\s+)?package\b[^.;]{0,80}\b(?:to|as)\s+([a-z][a-z0-9_]*)",
    )
    package_stopwords = {
        "for", "of", "to", "as", "is", "the", "a", "an", "and", "with",
        "should", "be", "named", "called", "name", "robot",
    }
    for pattern in patterns:
        for match in re.finditer(pattern, low, re.I):
            candidate = match.group(1)
            if candidate in package_stopwords:
                continue
            if spec_mod._ROS_PKG_RE.match(candidate) and "__" not in candidate:
                return candidate
    return None


def _extract_wheel_params(text: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    match = re.search(
        r"\bwheel[\s_-]+separation\s*(?:=|to|of|:)?\s*([0-9]*\.?[0-9]+)", text, re.I
    )
    if match:
        out["wheel_separation"] = float(match.group(1))
    match = re.search(
        r"\bwheel[\s_-]+radius\s*(?:=|to|of|:)?\s*([0-9]*\.?[0-9]+)", text, re.I
    )
    if match:
        out["wheel_radius"] = float(match.group(1))
    match = re.search(
        r"\b(?:with\s+)?(two|four|2|4)[\s_-]+wheels?\b", text, re.I
    )
    if match:
        out["wheel_count"] = 2 if match.group(1).lower() in {"two", "2"} else 4
    return out


def _parse_scalar(raw: str) -> Any:
    text = str(raw).strip().strip("`")
    text = text.rstrip(",;?!")
    if text.endswith(".") and not text.endswith(".."):
        text = text[:-1]
    if len(text) >= 2 and text[0] == text[-1] and text[0] in {"'", '"'}:
        return text[1:-1]
    try:
        return json.loads(text)
    except Exception:
        pass
    lowered = text.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if lowered in {"none", "null"}:
        return None
    try:
        if re.match(r"^[+-]?\d+$", text):
            return int(text)
        if re.match(r"^[+-]?(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?$", text):
            return float(text)
    except ValueError:
        pass
    return text


def _build_spec_payload(
    text: str,
    *,
    action: str = "build_robot",
    operation: str = "validate",
) -> dict[str, Any]:
    raw: dict[str, Any] = {
        "action": action,
        "robot_name": _extract_robot_name(text),
        "archetype": _extract_archetype(text),
        "sensors": _extract_sensors(text),
        "nav_mode": _extract_nav_mode(text),
        "stamped_vel": _extract_stamped_vel(text),
        "gz_bridge": _extract_gz_bridge(text),
        "ros_pkg": _extract_ros_pkg(text),
        "operation": operation,
    }
    raw.update(_extract_wheel_params(text))
    try:
        return spec_mod.normalize_spec(raw, action=action)
    except spec_mod.SpecError:
        raise


_UPDATE_PARAM_VERBS = (
    r"(?:set\s+value\s+of|change\s+value\s+of|adjust\s+value\s+of|"
    r"update|set|change|modify|adjust|configure|tune|tweak|bump|raise|"
    r"lower|override|revise|reconfigure|alter|calibrate|recalibrate|correct|"
    r"increase|decrease|scale|redefine|reset|amend|assign)"
)
_UPDATE_PARAM_PAST = (
    r"(?:updated|set|changed|modified|adjusted|configured|tuned|tweaked|"
    r"bumped|raised|lowered|overridden|revised|reconfigured|altered|"
    r"calibrated|recalibrated|corrected|increased|decreased|scaled|"
    r"redefined|reset|amended|assigned)"
)
_UPDATE_STOPWORDS = {
    "set", "update", "change", "modify", "adjust", "configure", "tune",
    "tweak", "bump", "raise", "lower", "override", "revise",
    "reconfigure", "alter", "calibrate", "recalibrate", "correct",
    "increase", "decrease", "scale", "redefine", "reset", "amend",
    "assign", "the", "to", "as", "for", "of", "on", "in", "named",
    "called", "a", "an", "value", "with", "should", "be", "must",
    "node", "parameter", "param", "and", "robot", "navigation", "nav",
    "nav_mode", "mode", "gz", "gazebo", "bridge", "ros", "ros2",
    "package", "stamped", "velocity", "twist", "twiststamped", "vel",
}


def _parse_update_param_payload(
    text: str,
    low: str,
    robot_name: str,
) -> Optional[dict[str, Any]]:
    """Parse explicit param updates such as ``change <node> <param> to <v>``."""
    if not (
        re.search(rf"\b{_UPDATE_PARAM_VERBS}\b", low)
        or re.search(
            rf"\b(?:should\s+be|must\s+be|needs?\s+to\s+be|is\s+to\s+be)\s+{_UPDATE_PARAM_PAST}\b",
            low,
        )
    ):
        return None
    match = re.search(
        rf"\b{_UPDATE_PARAM_VERBS}\b\s+(?:the\s+)?(?:node\s+)?"
        r"([A-Za-z_][A-Za-z0-9_]*)\s+(?:parameter\s+|param\s+)?"
        r"([A-Za-z_][A-Za-z0-9_.]*)\s*(?:parameter\s+|param\s+)?"
        r"(?:to|as|=)\s*([^\s,;?!]+)",
        text,
        re.I,
    )
    if match is not None:
        node, param_name, value_raw = match.group(1), match.group(2), match.group(3)
        if (
            node.lower() not in _UPDATE_STOPWORDS
            and param_name.lower() not in _UPDATE_STOPWORDS
        ):
            return {
                "action": "patch_robot",
                "robot_name": robot_name,
                "patch_action": "update_param",
                "node": node,
                "param": param_name,
                "value": _parse_scalar(value_raw),
            }
    return None


def _parse_patch(text: str, low: str) -> Optional[dict[str, Any]]:
    robot_name = _extract_robot_name(text)
    payload: Optional[dict[str, Any]] = None
    update_payload = _parse_update_param_payload(text, low, robot_name)

    # --- add_sensor -----------------------------------------------------
    sensor_aliases = (
        (r"lidar|laser\s+scan(?:ner)?|\blds\b", "lidar"),
        (r"rgb\s+camera|camera_rgb|camera|vision\s+sensor", "camera_rgb"),
        (r"\bimu\b|inertial\s+measurement(?:\s+unit)?", "imu"),
    )
    add_match = None
    add_verbs = (
        r"(?:add|attach|install|include|mount|append|equip|fit|place|put|"
        r"deploy|integrate|affix|bolt(?:\s+on)?|incorporate|supply|provide|"
        r"outfit|retrofit|embed|fasten|seat)"
    )
    add_past = (
        r"(?:added|attached|installed|mounted|appended|equipped|fitted|"
        r"included|placed|put|deployed|integrated|affixed|supplied|provided|"
        r"outfitted|retrofitted|embedded|fastened|seated)"
    )
    for pattern, kind in sensor_aliases:
        match = re.search(
            rf"\b{add_verbs}\b.{{0,55}}\b(?:a\s+|an\s+|the\s+|with\s+|onto\s+|on\s+)?(?:{pattern})",
            low,
            re.I,
        )
        if match is None:
            match = re.search(
                rf"\b(?:a\s+|an\s+|the\s+)?(?:{pattern})(?:\s+sensor)?\b.{{0,45}}"
                rf"\b(?:should\s+be|must\s+be|needs?\s+to\s+be|is\s+to\s+be)\s+{add_past}\b",
                low,
                re.I,
            )
        if match:
            add_match = (match, kind, pattern)
            break
    if add_match is not None:
        match, kind, pattern = add_match
        p: dict[str, Any] = {
            "action": "patch_robot",
            "robot_name": robot_name,
            "patch_action": "add_sensor",
            "sensor": kind,
        }
        sensor_start = match.start()
        tail = text[sensor_start:]
        name_match = re.search(
            rf"(?:^|[^A-Za-z0-9_])(?:{pattern})\s+(?:sensor\s+)?(?:named|called)\s+([A-Za-z_][A-Za-z0-9_]*)",
            tail,
            re.I,
        )
        if name_match:
            candidate = name_match.group(1)
            if candidate != robot_name:
                p["name"] = candidate
        if "name" not in p:
            direction_match = re.search(
                r"\b(front|rear|back|left|right|top)\s+(?:"
                + pattern
                + r")\b",
                match.group(0),
                re.I,
            )
            if direction_match:
                direction = direction_match.group(1).lower()
                if direction == "back":
                    direction = "rear"
                prefix = {
                    "lidar": "lidar",
                    "camera_rgb": "camera",
                    "imu": "imu",
                }[kind]
                p["name"] = f"{prefix}_{direction}"
        xyz_match = re.search(
            r"\b(?:at|xyz|position)\s*\(?\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)?",
            tail,
            re.I,
        )
        if xyz_match:
            p["xyz"] = [float(xyz_match.group(i)) for i in (1, 2, 3)]
        else:
            axis_vals: dict[str, float] = {}
            for axis in ("x", "y", "z"):
                axis_match = re.search(
                    rf"\b{axis}\s*=\s*(-?\d+(?:\.\d+)?)", tail, re.I
                )
                if axis_match:
                    axis_vals[axis] = float(axis_match.group(1))
            if axis_vals:
                defaults = {
                    "lidar": [0.16, 0.0, 0.12],
                    "camera_rgb": [0.20, 0.0, 0.04],
                    "imu": [0.0, 0.0, 0.06],
                }[kind]
                vec = list(defaults)
                for idx, axis in enumerate(("x", "y", "z")):
                    if axis in axis_vals:
                        vec[idx] = axis_vals[axis]
                p["xyz"] = vec
        params: dict[str, Any] = {}
        rate_match = re.search(r"\b(?:rate|fps)\s*(?:=|to|:)?\s*(\d+(?:\.\d+)?)", tail, re.I)
        if rate_match:
            key = "fps" if kind == "camera_rgb" and re.search(r"\bfps\b", rate_match.group(0), re.I) else "rate"
            params[key] = int(float(rate_match.group(1)))
        if params:
            p["params"] = params
        if update_payload is not None:
            p["extra_patches"] = [update_payload]
        payload = p

    # --- remove_node ----------------------------------------------------
    if payload is None:
        remove_verbs = (
            r"(?:remove|delete|drop|detach|strip|unlink|uninstall|exclude|"
            r"retire|omit|cut|take\s+off|take\s+out|discard|purge|eliminate|"
            r"get\s+rid\s+of|cull|excise|ditch|scrap|unload|deregister)"
        )
        remove_past = (
            r"(?:removed|deleted|dropped|detached|stripped|unlinked|uninstalled|"
            r"excluded|retired|omitted|cut|discarded|purged|eliminated|culled|"
            r"excised|ditched|scrapped|unloaded|deregistered)"
        )
        match = re.search(
            rf"\b{remove_verbs}\b\s+(?:the\s+)?(?:(?:node|sensor)\s+)?"
            rf"[\"']?([A-Za-z_][A-Za-z0-9_]*)[\"']?",
            text,
            re.I,
        )
        if match is None:
            match = re.search(
                rf"\b(?:the\s+)?(?:(?:node|sensor)\s+)?[\"']?([A-Za-z_][A-Za-z0-9_]*)[\"']?"
                rf"(?:\s+node)?\s+(?:should\s+be|must\s+be|needs?\s+to\s+be|is\s+to\s+be)\s+{remove_past}\b",
                text,
                re.I,
            )
        if match:
            token = match.group(1)
            skip = {
                "robot", "sensor", "node", "gz", "bridge", "navigation",
                "nav", "package", "ros", "stamped", "velocity", "twiststamped",
                "vel", "mode", "the", "a", "an", "validation", "logging",
                "database", "backup", "backups", "table", "tables", "schema",
            }
            if token.lower() not in skip:
                lower_tok = token.lower()
                alias = {
                    "lidar": "lidar_front",
                    "camera": "camera_front",
                    "imu": "imu_base",
                }.get(lower_tok, token)
                payload = {
                    "action": "patch_robot",
                    "robot_name": robot_name,
                    "patch_action": "remove_node",
                    "node": alias,
                }

    # --- update_param ---------------------------------------------------
    param_verbs = _UPDATE_PARAM_VERBS
    param_past = _UPDATE_PARAM_PAST
    if payload is None and update_payload is not None:
        payload = update_payload
    elif payload is None and (
        re.search(rf"\b{param_verbs}\b", low)
        or re.search(
            rf"\b(?:should\s+be|must\s+be|needs?\s+to\s+be|is\s+to\s+be)\s+{param_past}\b",
            low,
        )
    ):
        node_match = re.search(r"\bnode\s+([A-Za-z_][A-Za-z0-9_]*)", text, re.I)
        if node_match is None:
            node_match = re.search(
                r"\b(?:on|for|of)\s+([A-Za-z_][A-Za-z0-9_]*(?:_ctrl|_controller|_node|_driver))\b",
                text,
                re.I,
            )
        if node_match is None:
            node_match = re.search(
                r"\b([A-Za-z_][A-Za-z0-9_]*(?:_ctrl|_controller|_node|_driver))\b",
                text,
                re.I,
            )
        node = node_match.group(1) if node_match else None
        param_name: Optional[str] = None
        value_raw: Optional[str] = None
        stopwords = {
            "set", "update", "change", "modify", "adjust", "configure", "tune",
            "tweak", "bump", "raise", "lower", "override", "revise",
            "reconfigure", "alter", "calibrate", "recalibrate", "correct",
            "increase", "decrease", "scale", "redefine", "reset", "amend",
            "assign", "the", "to", "as", "for", "of", "on", "in", "named",
            "called", "a", "an", "value", "with", "should", "be", "must",
            "node", "parameter", "param", "and",
        }
        match = re.search(
            r"\b([A-Za-z_][A-Za-z0-9_.]*)\s+(?:parameter|param)\b", text, re.I
        )
        if match and match.group(1).lower() not in stopwords:
            param_name = match.group(1)
        if param_name is None:
            match = re.search(
                r"\b(?:parameter|param)\s+([A-Za-z_][A-Za-z0-9_.]*)\b", text, re.I
            )
            if match and match.group(1).lower() not in stopwords:
                param_name = match.group(1)
        if param_name is None:
            match = re.search(
                rf"\b{param_verbs}\b\s+(?:the\s+)?(?:param(?:eter)?\s+)?"
                r"([A-Za-z_][A-Za-z0-9_.]*)\b",
                text,
                re.I,
            )
            if match and match.group(1).lower() not in stopwords:
                param_name = match.group(1)
        if param_name and value_raw is None:
            if node_match:
                after_node = text[node_match.end() :]
                vm = re.search(
                    r"(?:\b(?:to|as)\b|=)\s*([^\s,;?!]+)", after_node, re.I
                )
                if vm:
                    value_raw = vm.group(1)
            if value_raw is None:
                vm = re.search(
                    rf"\b{re.escape(param_name)}\b[^.;]*?(?:\b(?:to|as)\b|=)\s*([^\s,;?!]+)",
                    text,
                    re.I,
                )
                if vm:
                    value_raw = vm.group(1)
        if node and param_name and value_raw is not None:
            payload = {
                "action": "patch_robot",
                "robot_name": robot_name,
                "patch_action": "update_param",
                "node": node,
                "param": param_name,
                "value": _parse_scalar(value_raw),
            }

    # --- rewire ---------------------------------------------------------
    if payload is None and re.search(
        r"\b(?:rewire|rewired|reconnect|reconnected|connect|connected|"
        r"disconnect|disconnected|unlink|unlinked|replace|replaced|link|"
        r"linked|reroute|rerouted|redirect|redirected|wire|wired|route|"
        r"routed|feed|fed|plug|plugged|hook(?:\s+up)?|hooked|point|pointed|"
        r"splice|spliced|swap|swapped)\b",
        low,
    ):
        verb = None
        source = target = None
        remove = False
        match = re.search(
            r"\b(?:rewire|reconnect|connect|replace|link|reroute|redirect|wire|"
            r"route|feed|plug|point|splice|swap)\b\s+(?:the\s+)?(?:node\s+)?"
            r"(?:topic\s+)?([A-Za-z_][A-Za-z0-9_]*)(?:\s+topic)?\s*"
            r"(?:->|=>|\bto\b|\binto\b|\bwith\b|\bonto\b|\bas\b)\s*"
            r"([A-Za-z_][A-Za-z0-9_]*)",
            text,
            re.I,
        )
        if match is None:
            match = re.search(
                r"\bhook(?:\s+up)?\s+(?:the\s+)?(?:node\s+)?"
                r"([A-Za-z_][A-Za-z0-9_]*)\s+up\s+(?:to|into)\s+"
                r"([A-Za-z_][A-Za-z0-9_]*)",
                text,
                re.I,
            )
        if match is None:
            match = re.search(
                r"\bhook\s+up\s+(?:the\s+)?(?:node\s+)?"
                r"([A-Za-z_][A-Za-z0-9_]*)\s+(?:to|into)\s+"
                r"([A-Za-z_][A-Za-z0-9_]*)",
                text,
                re.I,
            )
        if match is None:
            match = re.search(
                r"\b(?:disconnect|unlink|detach|separate)\b\s+(?:the\s+)?(?:node\s+)?"
                r"([A-Za-z_][A-Za-z0-9_]*)\s+from\s+([A-Za-z_][A-Za-z0-9_]*)",
                text,
                re.I,
            )
            if match:
                verb = "disconnect"
                source, target = match.group(1), match.group(2)
                remove = True
        if source is None and match is not None:
            verb = match.group(0).split()[0].lower()
            source, target = match.group(1), match.group(2)
        if source is None:
            match = re.search(
                r"\b(?:the\s+)?(?:(?:node|sensor)\s+)?([A-Za-z_][A-Za-z0-9_]*)"
                r"(?:\s+node)?\s+(?:should\s+be|must\s+be|needs?\s+to\s+be|is\s+to\s+be)\s+"
                r"(?:rewired|reconnected|connected|wired|linked|redirected|"
                r"rerouted|routed|fed|plugged|hooked(?:\s+up)?|pointed|"
                r"spliced|swapped)\s+(?:to|into)\s+([A-Za-z_][A-Za-z0-9_]*)",
                text,
                re.I,
            )
            if match:
                source, target = match.group(1), match.group(2)
            else:
                match = re.search(
                    r"\b(?:the\s+)?(?:(?:node|sensor)\s+)?([A-Za-z_][A-Za-z0-9_]*)"
                    r"(?:\s+node)?\s+(?:should\s+be|must\s+be|needs?\s+to\s+be|is\s+to\s+be)\s+"
                    r"(?:disconnected|unlinked)\s+from\s+([A-Za-z_][A-Za-z0-9_]*)",
                    text,
                    re.I,
                )
                if match:
                    source, target = match.group(1), match.group(2)
                    remove = True
        if source and target:
            p = {
                "action": "patch_robot",
                "robot_name": robot_name,
                "patch_action": "rewire",
                "source": source,
                "target": target,
            }
            if remove or re.search(r"\b(?:remove|delete|drop)\b", low):
                p["remove"] = True
            else:
                sp = re.search(r"\bsource\s+port\s+([A-Za-z_][A-Za-z0-9_]*)", text, re.I)
                tp = re.search(r"\btarget\s+port\s+([A-Za-z_][A-Za-z0-9_]*)", text, re.I)
                pp = re.search(
                    r"(?<!source )(?<!target )\bport\s+([A-Za-z_][A-Za-z0-9_]*)",
                    text,
                    re.I,
                )
                if sp:
                    p["source_port"] = sp.group(1)
                if tp:
                    p["target_port"] = tp.group(1)
                if pp:
                    p["port"] = pp.group(1)
                mt = re.search(
                    r"\b(?:as|msg_type|message\s+type|type)\s+([A-Za-z0-9_]+/[A-Za-z0-9_/]+)",
                    text,
                    re.I,
                )
                if mt:
                    p["msg_type"] = mt.group(1)
                else:
                    short = re.search(
                        r"\b(?:as|msg_type|message\s+type|type)\s+(TwistStamped|Twist|LaserScan|Odometry|Image|Imu|OccupancyGrid)\b",
                        text,
                        re.I,
                    )
                    if short:
                        mapping = {
                            "twiststamped": "geometry_msgs/msg/TwistStamped",
                            "twist": "geometry_msgs/msg/Twist",
                            "laserscan": "sensor_msgs/msg/LaserScan",
                            "odometry": "nav_msgs/msg/Odometry",
                            "image": "sensor_msgs/msg/Image",
                            "imu": "sensor_msgs/msg/Imu",
                            "occupancygrid": "nav_msgs/msg/OccupancyGrid",
                        }
                        p["msg_type"] = mapping[short.group(1).lower()]
                qm = re.search(r"\bqos\s+([A-Za-z_][A-Za-z0-9_]*)", text, re.I)
                if qm:
                    p["qos"] = qm.group(1)
                km = re.search(r"\bkind\s+(control|topic)\b", text, re.I)
                if km:
                    p["kind"] = km.group(1).lower()
                elif re.search(r"\bcontrol\s+edge\b", low):
                    p["kind"] = "control"
                if re.search(r"\binterface\s+([A-Za-z_][A-Za-z0-9_]*)", text, re.I):
                    p["interface"] = re.search(
                        r"\binterface\s+([A-Za-z_][A-Za-z0-9_]*)", text, re.I
                    ).group(1)
            payload = p

    # --- set_nav_mode ---------------------------------------------------
    if payload is None:
        mode: Optional[str] = None
        nav_vals = r"(mapping|localization|localisation|none|off|disabled|slam|amcl)"
        nav_verbs = (
            r"(?:set|switch|change|configure|modify|put|move|flip|select|"
            r"adopt|toggle|update|adjust|override|choose|use|enable|activate|"
            r"transition|assign|force|route)"
        )
        if re.search(
            r"\b(?:disable|turn\s+off|deactivate|remove|clear|drop)\s+(?:the\s+)?(?:navigation|nav2|slam|amcl|nav\s+mode)\b",
            low,
        ):
            mode = "none"
        if mode is None:
            match = re.search(
                rf"\b{nav_verbs}\b.{{0,55}}\b(?:nav(?:igation)?(?:\s+mode)?|nav_mode)\b"
                rf"\s*(?:to|as|=|:|should\s+be|must\s+be|into)?\s*{nav_vals}\b",
                low,
            )
            if not match:
                match = re.search(
                    rf"\b(?:nav(?:igation)?(?:\s+mode)?|nav_mode)\b.{{0,80}}"
                    rf"\b(?:to|as|=|:|should\s+be|must\s+be|into)\s*{nav_vals}\b",
                    low,
                )
            if not match:
                match = re.search(
                    rf"\b(?:switch|change|configure|set|put|move|flip|transition|"
                    rf"convert|turn|place|route)\b.{{0,45}}\b(?:to|into|in)\s+"
                    rf"{nav_vals}\s+(?:navigation|nav|mode|slam|localization|localisation)\b",
                    low,
                )
            if not match:
                match = re.search(
                    rf"\b(?:use|enable|activate|select|adopt|choose|prefer|"
                    rf"switch\s+to)\s+{nav_vals}\s+"
                    rf"(?:mode|navigation|nav|slam|localization|localisation)\b",
                    low,
                )
            if match:
                mode = match.group(1)
        if mode:
            mode = {
                "localisation": "localization",
                "amcl": "localization",
                "off": "none",
                "disabled": "none",
                "slam": "mapping",
            }.get(mode, mode)
            payload = {
                "action": "patch_robot",
                "robot_name": robot_name,
                "patch_action": "set_nav_mode",
                "nav_mode": mode,
            }

    # --- set_stamped_vel ------------------------------------------------
    if payload is None and re.search(
        r"\b(?:stamped|twiststamped|cmd_?vel|velocit(?:y|ies))\b", low
    ) and re.search(
        r"\b(?:set|enable|disable|disabled|switch|change|use|turn|modify|adjust|"
        r"configure|tune|flip|toggle|update|select|choose|prefer|force|request|"
        r"publish|emit|mandate|should\s+be|must\s+be)\b",
        low,
    ):
        desired = _extract_stamped_vel(text, default=True)
        if re.search(
            r"\b(?:false|disable|disabled|unstamped|plain\s+twist|turn\s+off|"
            r"to\s+twist\b(?!\s*stamped))\b|\boff\b",
            low,
        ):
            desired = False
        payload = {
            "action": "patch_robot",
            "robot_name": robot_name,
            "patch_action": "set_stamped_vel",
            "stamped_vel": bool(desired),
        }

    # --- set_gz_bridge --------------------------------------------------
    if payload is None and re.search(
        r"\b(?:gz[\s_-]+bridge|ros[\s_-]+gz[\s_-]+bridge|gazebo\s+bridge)\b", low
    ) and re.search(
        r"\b(?:enable|disable|add|remove|set|turn|use|change|configure|modify|"
        r"toggle|activate|deactivate|include|omit|engage|retain|keep|drop|"
        r"exclude|should\s+be|must\s+be)\b",
        low,
    ):
        desired = True
        if re.search(
            r"\b(?:disable|disabled|remove|without|false|turn\s+off|no\s+gz|"
            r"deactivate|omit|drop|exclude|set\s+gz_bridge\s*(?:=|to|:)?\s*false)\b"
            r"|\boff\b",
            low,
        ):
            desired = False
        payload = {
            "action": "patch_robot",
            "robot_name": robot_name,
            "patch_action": "set_gz_bridge",
            "gz_bridge": desired,
        }

    # --- set_ros_pkg ----------------------------------------------------
    if payload is None and (
        re.search(
            r"\b(?:ros(?:\s*2)?\s+package|package(?:\s+name)?|ros[-_ ]?pkg|"
            r"ament_cmake\s+package)\b",
            low,
        )
        and re.search(
            r"\b(?:set|change|update|remove|clear|configure|modify|wrap|"
            r"scaffold|rename|renamed|emit|assign|relabel|relabelled|"
            r"relabeled|rebrand|rebranded|repackage|repackaged|adopt|label|"
            r"bless|name|named|called|should\s+be)\b",
            low,
        )
    ):
        pkg = _extract_ros_pkg(text)
        payload = {
            "action": "patch_robot",
            "robot_name": robot_name,
            "patch_action": "set_ros_pkg",
            "ros_pkg": pkg,
        }

    if payload is None:
        return None
    if payload.get("patch_action") == "patch":
        return None
    allowed = _PATCH_KEYS.get(payload["patch_action"], ())
    cleaned = {
        k: v for k, v in payload.items() if k in allowed and v is not None
    }
    if payload.get("extra_patches"):
        cleaned["extra_patches"] = payload["extra_patches"]
    cleaned["action"] = "patch_robot"
    cleaned["patch_action"] = payload["patch_action"]
    cleaned["robot_name"] = payload["robot_name"]
    if cleaned["patch_action"] == "set_ros_pkg" and payload.get("ros_pkg") is None:
        cleaned["ros_pkg"] = None
    return cleaned


def _parse_import(text: str) -> Optional[dict[str, Any]]:
    match = re.search(r"([A-Za-z0-9_./~-]+\.(?:urdf|xacro))", text, re.I)
    if not match:
        return None
    path = match.group(1).rstrip(".,;")
    name = _extract_robot_name(text)
    if name == "robot":
        stem = Path(path).stem
        stem = re.sub(r"\.urdf$|\.xacro$", "", stem, flags=re.I)
        name = _clean_name(stem, fallback="urdf_robot")
    return {
        "action": "import_urdf",
        "robot_name": name,
        "urdf_path": path,
    }


def parse_action(prompt: str) -> Optional[dict[str, Any]]:
    """Parse a prompt into a canonical action dict, or ``None`` for prose."""
    text = re.sub(r"\s+", " ", str(prompt or "")).strip()
    text = _normalize_cli_text(text)
    if not text:
        return None
    low = text.lower()
    if detect_security_override(text) is not None:
        return None
    if _QUESTION_RE.match(text):
        return None

    # URDF import
    if re.search(
        r"\b(?:import|imports|imported|load|loaded|ingest|convert|converted|"
        r"parse|parsed|pull(?:\s+in)?|pulled(?:\s+in)?|bring(?:\s+in)?|"
        r"brought(?:\s+in)?|migrate|migrated|adopt|adopted|consume|consumed|"
        r"read|open|translate|translated|take\s+in|took\s+in|transform|"
        r"transformed|fetch|fetched|acquire|acquired|grab|grabbed)\b",
        low,
    ) and re.search(r"\.(?:urdf|xacro)\b", low, re.I):
        return _parse_import(text)

    # Build / design a robot
    build_verbs = (
        r"(?:build|design|create|scaffold|generate|construct|produce|make|"
        r"compile|assemble|craft|fabricate|author|forge|provision|compose|"
        r"formulate|instantiate|engineer|synthesize|develop|model|define|specify)"
    )
    build_past = (
        r"(?:built|designed|created|scaffolded|generated|constructed|produced|"
        r"made|compiled|assembled|crafted|fabricated|authored|forged|"
        r"provisioned|composed|formulated|instantiated|engineered|synthesized|"
        r"developed|modelled|modeled|defined|specified)"
    )
    if re.search(
        rf"\b{build_verbs}\b\s+(?:me\s+)?(?:a\s+|an\s+|the\s+)?"
        rf"(?:[A-Za-z0-9_.+-]+\s+){{0,6}}?"
        r"(?:robot|robotic\s+arm|arm|rover|quadruped|quadrotor|drone|manipulator)\b",
        low,
    ) or re.search(
        rf"\brobot\b.{{0,60}}\b(?:should\s+be|must\s+be|is\s+to\s+be|needs?\s+to\s+be)\s+{build_past}\b",
        low,
    ):
        try:
            return _build_spec_payload(text, action="build_robot")
        except spec_mod.SpecError:
            return None

    # Validate / render / diff a robot graph/spec
    if re.search(
        r"\b(?:render|rendered|visuali[sz]e|visuali[sz]ed|draw|drawn|plot|"
        r"plotted|sketch|sketched|illustrate|illustrated|chart|charted|"
        r"diagram|diagrammed)\b",
        low,
    ) or re.search(r"\bsvg\b", low):
        try:
            return _build_spec_payload(text, action="validate_spec", operation="render")
        except spec_mod.SpecError:
            return None
    if re.search(
        r"\b(?:diff|diffed|reconcile|reconciled|compare|compared|contrast|"
        r"contrasted|delta)\b",
        low,
    ):
        try:
            return _build_spec_payload(text, action="validate_spec", operation="diff")
        except spec_mod.SpecError:
            return None
    if re.search(
        r"\b(?:validate|validated|validation|check|checked|lint|linted|"
        r"inspect|inspected|verify|verified|audit|audited|sanity[\s-]+check|"
        r"sanity[\s-]+checked|review|reviewed|vet|vetted|examine|examined|"
        r"confirm|confirmed|test|tested|probe|probed|scrutinize|scrutinized|"
        r"certify|certified|ensure)\b",
        low,
    ):
        try:
            return _build_spec_payload(text, action="validate_spec", operation="validate")
        except spec_mod.SpecError:
            return None

    # Iterative patch actions
    patch = _parse_patch(text, low)
    if patch is not None:
        return patch

    # Bare action mention without spec? fall back to patch only.
    return None


def compact_planner_action(action: Mapping[str, Any]) -> dict[str, Any]:
    """Return the compact canonical planner payload for build/validate actions."""
    action_name = str(action.get("action") or "")
    if action_name not in ("build_robot", "validate_spec"):
        return dict(action)
    payload: dict[str, Any] = {
        "action": action_name,
        "robot_name": str(action.get("robot_name") or "robot"),
        "archetype": str(action.get("archetype") or ""),
        "sensors": [
            str(sensor.get("kind") if isinstance(sensor, Mapping) else sensor)
            for sensor in (action.get("sensors") or [])
        ],
        "nav_mode": str(action.get("nav_mode") or "none"),
    }
    if action_name == "validate_spec":
        payload["operation"] = str(action.get("operation") or "validate")
    if action.get("gz_bridge"):
        payload["gz_bridge"] = True
    if action.get("ros_pkg"):
        payload["ros_pkg"] = str(action["ros_pkg"])
    if action.get("stamped_vel") is False:
        payload["stamped_vel"] = False
    return payload


def action_to_json(action: dict[str, Any]) -> str:
    return json.dumps(action, sort_keys=True, separators=(",", ":"))


def parse_action_json(prompt: str) -> Optional[str]:
    action = parse_action(prompt)
    return None if action is None else action_to_json(action)


def patch_actions_supported() -> tuple[str, ...]:
    return tuple(_PATCH_KEYS.keys())
