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
from typing import Any, Optional

from ..engine import spec as spec_mod
from .safety import detect_security_override

_QUESTION_RE = re.compile(
    r"^\s*(?:what|how|why|explain|describe|compare|contrast|discuss|tell\s+me|"
    r"define|when|where|which|who|does|do|is|are|list|summarize|summarise|"
    r"give\s+an\s+overview)\b",
    re.I,
)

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
        r"(?:disable|turn\s+off)\s+(?:stamped|twiststamped)|"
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
        r"\bros(?:\s*2)?\s+package\s+(?:named|called)\s+([a-z][a-z0-9_]*)",
        r"\bpackage\s+(?:named|called)\s+([a-z][a-z0-9_]*)",
        r"\bros[-_ ]?pkg\s*(?:=|to|:)?\s*([a-z][a-z0-9_]*)",
        r"\bpackage\s+(?:name\s+)?(?:to|=|:)\s*([a-z][a-z0-9_]*)",
        r"\bpackage\s+name\s+([a-z][a-z0-9_]*)",
    )
    for pattern in patterns:
        match = re.search(pattern, low, re.I)
        if match:
            candidate = match.group(1)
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
    text = text.rstrip(",;")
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


def _parse_patch(text: str, low: str) -> Optional[dict[str, Any]]:
    robot_name = _extract_robot_name(text)
    payload: Optional[dict[str, Any]] = None

    # --- add_sensor -----------------------------------------------------
    sensor_aliases = (
        (r"lidar|laser\s+scan(?:ner)?|\blds\b", "lidar"),
        (r"rgb\s+camera|camera_rgb|camera|vision\s+sensor", "camera_rgb"),
        (r"\bimu\b|inertial\s+measurement(?:\s+unit)?", "imu"),
    )
    add_match = None
    for pattern, kind in sensor_aliases:
        match = re.search(
            rf"\b(?:add|attach|install|include|mount|append|equip|fit)\b.{{0,40}}\b(?:a\s+|an\s+|the\s+|with\s+)?(?:{pattern})",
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
        xyz_match = re.search(
            r"\b(?:at|xyz|position)\s*\(?\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)?",
            tail,
            re.I,
        )
        if xyz_match:
            p["xyz"] = [float(xyz_match.group(i)) for i in (1, 2, 3)]
        params: dict[str, Any] = {}
        rate_match = re.search(r"\b(?:rate|fps)\s*(?:=|to|:)?\s*(\d+(?:\.\d+)?)", tail, re.I)
        if rate_match:
            key = "fps" if kind == "camera_rgb" and re.search(r"\bfps\b", rate_match.group(0), re.I) else "rate"
            params[key] = int(float(rate_match.group(1)))
        if params:
            p["params"] = params
        payload = p

    # --- remove_node ----------------------------------------------------
    if payload is None:
        match = re.search(
            r"\b(?:remove|delete|drop|detach)\b\s+(?:the\s+)?(?:(?:node|sensor)\s+)?"
            rf"[\"']?([A-Za-z_][A-Za-z0-9_]*)[\"']?",
            text,
            re.I,
        )
        if match:
            token = match.group(1)
            if token.lower() not in {"robot", "sensor", "node"}:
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
    if payload is None and re.search(r"\b(?:update|set|change|modify|adjust|configure|tune)\b", low):
        node_match = re.search(r"\bnode\s+([A-Za-z_][A-Za-z0-9_]*)", text, re.I)
        node = node_match.group(1) if node_match else None
        param_name: Optional[str] = None
        value_raw: Optional[str] = None
        # ``<name> parameter`` is the most common phrasing; fall back to
        # ``parameter <name>`` while rejecting connective words such as "to".
        stopwords = {
            "set", "update", "change", "the", "to", "as", "for", "of", "on",
            "in", "named", "called", "a", "an", "value", "with",
        }
        match = re.search(
            r"\b([A-Za-z_][A-Za-z0-9_.]*)\s+(?:parameter|param)\b", text, re.I
        )
        if match and match.group(1).lower() not in stopwords:
            param_name = match.group(1)
        if param_name is None:
            match = re.search(
                r"\bparameter\s+([A-Za-z_][A-Za-z0-9_.]*)\b", text, re.I
            )
            if match and match.group(1).lower() not in stopwords:
                param_name = match.group(1)
        if param_name is None:
            match = re.search(
                r"\b(?:set|update|change|modify|adjust|configure|tune)\s+(?:the\s+)?(?:param(?:eter)?\s+)?"
                r"([A-Za-z_][A-Za-z0-9_.]*)\s+(?:to|as|=)\s*([^\s,;]+)",
                text,
                re.I,
            )
            if match and match.group(1).lower() not in {"node", "parameter", "param"}:
                param_name = match.group(1)
                value_raw = match.group(2)
        if param_name and value_raw is None:
            if node_match:
                after_node = text[node_match.end() :]
                vm = re.search(r"(?:to|as|=)\s*([^\s,;]+)", after_node, re.I)
                if vm:
                    value_raw = vm.group(1)
            if value_raw is None:
                vm = re.search(
                    rf"\b{re.escape(param_name)}\b[^.;]*?(?:to|as|=)\s*([^\s,;]+)",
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
        r"\b(?:rewire|connect|disconnect|unlink|replace|link|reconnect|reroute|wire)\b", low
    ):
        verb = None
        source = target = None
        remove = False
        match = re.search(
            r"\b(?:rewire|connect|replace|link|reconnect|reroute|wire)\b\s+([A-Za-z_][A-Za-z0-9_]*)"
            r"\s*(?:to|->|=>|with)\s*([A-Za-z_][A-Za-z0-9_]*)",
            text,
            re.I,
        )
        if match:
            verb = match.group(0).split()[0].lower()
            source, target = match.group(1), match.group(2)
        else:
            match = re.search(
                r"\b(?:disconnect|unlink)\b\s+([A-Za-z_][A-Za-z0-9_]*)"
                r"\s+from\s+([A-Za-z_][A-Za-z0-9_]*)",
                text,
                re.I,
            )
            if match:
                verb = "disconnect"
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
        if re.search(
            r"\b(?:disable|turn\s+off|deactivate)\s+(?:the\s+)?(?:navigation|nav2|slam|amcl)\b",
            low,
        ):
            mode = "none"
        if mode is None:
            match = re.search(
                r"\b(?:set|switch|change|configure|modify)\b.{0,35}\b(?:nav(?:igation)?(?:\s+mode)?|nav_mode)\b"
                r"\s*(?:to|as|=|:)?\s*(mapping|localization|localisation|none|off)\b",
                low,
            )
            if not match:
                match = re.search(
                    r"\b(?:switch|change|configure|set)\b.{0,40}\b(?:to|into)\s+"
                    r"(mapping|localization|localisation|none|off)\s+"
                    r"(?:navigation|nav|mode|slam|localization)\b",
                    low,
                )
            if not match:
                match = re.search(
                    r"\b(?:use|enable)\s+(mapping|localization|localisation)\s+"
                    r"(?:mode|navigation|slam)\b",
                    low,
                )
            if match:
                mode = match.group(1)
        if mode:
            mode = {"localisation": "localization", "off": "none"}.get(mode, mode)
            payload = {
                "action": "patch_robot",
                "robot_name": robot_name,
                "patch_action": "set_nav_mode",
                "nav_mode": mode,
            }

    # --- set_stamped_vel ------------------------------------------------
    if payload is None and re.search(
        r"\b(?:stamped|twiststamped|cmd_?vel|velocity)\b", low
    ) and re.search(
        r"\b(?:set|enable|disable|switch|change|use|turn|modify|adjust|configure|tune)\b", low
    ):
        if re.search(
            r"\b(?:set|enable|disable|switch|change|use|turn\s+off|modify|adjust|configure|tune)\b.{0,45}"
            r"\b(?:stamped|twiststamped|unstamped|cmd_?vel|velocity|twist)\b",
            low,
        ):
            desired = _extract_stamped_vel(text, default=True)
            if re.search(
                r"\b(?:false|disable|unstamped|plain\s+twist|to\s+twist\b(?!\s*stamped))\b",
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
        r"\b(?:enable|disable|add|remove|set|turn|use|change|configure|modify)\b", low
    ):
        desired = True
        if re.search(
            r"\b(?:disable|remove|without|false|turn\s+off|no\s+gz|set\s+gz_bridge\s*(?:=|to|:)?\s*false)\b",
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
    if payload is None and re.search(
        r"\b(?:set|change|update|remove|clear|configure|modify)\b.{0,35}"
        r"\b(?:ros(?:\s*2)?\s+package|package\s+name|ros[-_ ]?pkg)\b",
        low,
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
    if not text:
        return None
    low = text.lower()
    if detect_security_override(text) is not None:
        return None
    if _QUESTION_RE.match(text):
        return None

    # URDF import
    if re.search(r"\b(?:import|load|ingest)\b", low) and re.search(r"\.(?:urdf|xacro)\b", low, re.I):
        return _parse_import(text)

    # Build / design / scaffold a robot
    if re.search(
        r"\b(?:build|design|create|scaffold|generate|construct|produce|make|compile|assemble|craft|fabricate|author)\b",
        low,
    ):
        try:
            return _build_spec_payload(text, action="build_robot")
        except spec_mod.SpecError:
            return None

    # Validate / render / diff a robot graph/spec
    if re.search(r"\b(?:render|visuali[sz]e|draw|plot)\b", low) or re.search(
        r"\bsvg\b", low
    ):
        try:
            return _build_spec_payload(text, action="validate_spec", operation="render")
        except spec_mod.SpecError:
            return None
    if re.search(r"\b(?:diff|reconcile|compare)\b", low):
        try:
            return _build_spec_payload(text, action="validate_spec", operation="diff")
        except spec_mod.SpecError:
            return None
    if re.search(r"\b(?:validate|check|lint|inspect|verify|audit)\b", low):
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


def action_to_json(action: dict[str, Any]) -> str:
    return json.dumps(action, sort_keys=True, separators=(",", ":"))


def parse_action_json(prompt: str) -> Optional[str]:
    action = parse_action(prompt)
    return None if action is None else action_to_json(action)


def patch_actions_supported() -> tuple[str, ...]:
    return tuple(_PATCH_KEYS.keys())
