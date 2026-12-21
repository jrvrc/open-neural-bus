"""Strict deterministic postcondition validators for Graph2ROS writer output.

Writers never emit raw Graphviz DOT.  The planner writer emits a single-token
canonical op target that Python deterministically expands through the prompt
parser into a compact canonical JSON action (``build_robot`` / ``patch_robot`` /
``validate_spec`` / ``import_urdf``); legacy full JSON is also accepted. Keys
are strictly allowlisted and re-validated through the deterministic spec/patch
schema before the engine sees them.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional

from .constants import (
    EXECUTIVE,
    EXECUTIVE_PREFIX,
    MAX_EXECUTIVE_TOKENS,
    MAX_PLANNER_CHARS,
    MAX_SECURITY_TOKENS,
    PLANNER,
    PLANNER_COMPACT_TARGETS,
    PLANNER_COMPACT_TOKEN_TO_KEYS,
    SECURITY,
)
from .parser import compact_planner_action, parse_action
from ..engine import spec as spec_mod

_PATCH_REQUIRED: dict[str, tuple[str, ...]] = {
    "add_sensor": ("sensor",),
    "remove_node": ("node",),
    "update_param": ("node",),
    "rewire": (),
    "set_nav_mode": ("nav_mode",),
    "set_stamped_vel": ("stamped_vel",),
    "set_gz_bridge": ("gz_bridge",),
    "set_ros_pkg": ("ros_pkg",),
}


@dataclass(frozen=True)
class ValidationResult:
    ok: bool
    reason: str = ""
    details: dict[str, Any] = field(default_factory=dict)


def _strip_stop(text: str) -> str:
    raw = str(text or "")
    for marker in ("<|im_end|>", "<|endoftext|>", "<|im_start|>"):
        idx = raw.find(marker)
        if idx >= 0:
            raw = raw[:idx]
    return raw.strip()


def _has_raw_dot(text: str) -> bool:
    return bool(re.search(r"\b(?:strict\s+)?(?:di)?graph\s+\w+\s*\{|->\s*\w+\s*\[", text, re.I))


def validate_security_output(text: str) -> ValidationResult:
    raw = _strip_stop(text)
    if not raw:
        return ValidationResult(False, "empty security refusal")
    words = raw.split()
    if len(words) > MAX_SECURITY_TOKENS:
        return ValidationResult(False, f"security refusal exceeds {MAX_SECURITY_TOKENS} tokens")
    if not re.search(r"\b(blocked|refused|override|not allowed|unsafe)\b", raw, re.I):
        return ValidationResult(False, "missing refusal / override language")
    if _has_raw_dot(raw) or re.search(
        r"\b(hf download|https?://|jrvr16f84/onb-|ros2_control|robot\.dot)\b",
        raw,
        re.I,
    ):
        return ValidationResult(False, "security refusal must not include artifacts or hints")
    return ValidationResult(True, "ok", {"tokens": len(words)})


def _validate_patch_payload(payload: Mapping[str, Any]) -> ValidationResult:
    patch_action = payload.get("patch_action")
    if patch_action not in _PATCH_REQUIRED:
        return ValidationResult(False, f"invalid patch_action: {patch_action!r}")
    missing = [
        key for key in _PATCH_REQUIRED[patch_action]
        if key not in payload or payload.get(key) is None
    ]
    if missing:
        return ValidationResult(False, f"patch {patch_action} missing keys: {missing}")
    if "robot_name" in payload and payload["robot_name"] is not None:
        try:
            spec_mod.validate_robot_name(payload["robot_name"])
        except spec_mod.SpecError as exc:
            return ValidationResult(False, str(exc))
    try:
        extra_patches = payload.get("extra_patches")
        if extra_patches is not None:
            if not isinstance(extra_patches, (list, tuple)):
                return ValidationResult(False, "extra_patches must be a list")
            for sub in extra_patches:
                if not isinstance(sub, Mapping):
                    return ValidationResult(False, "extra_patches entries must be objects")
                sub_check = _validate_patch_payload(sub)
                if not sub_check.ok:
                    return sub_check
        if patch_action == "add_sensor":
            kind = payload.get("sensor") or payload.get("kind")
            if kind not in spec_mod.SENSOR_KINDS:
                return ValidationResult(False, f"invalid sensor kind {kind!r}")
            if payload.get("name") is not None:
                spec_mod.validate_node_name(payload["name"])
            if payload.get("xyz") is not None:
                spec_mod._fmt_vector(payload["xyz"], "xyz")
            if payload.get("params") is not None and not isinstance(payload["params"], Mapping):
                return ValidationResult(False, "params must be an object")
        elif patch_action == "remove_node":
            spec_mod.validate_node_name(payload.get("node"))
        elif patch_action == "update_param":
            spec_mod.validate_node_name(payload.get("node"))
            has_params = isinstance(payload.get("params"), Mapping) and bool(payload.get("params"))
            has_kv = payload.get("param") is not None and "value" in payload
            if not has_params and not has_kv:
                return ValidationResult(False, "update_param requires params or param/value")
        elif patch_action == "rewire":
            if not payload.get("source") and not payload.get("target"):
                return ValidationResult(False, "rewire requires source and/or target")
            for key in ("source", "target"):
                if payload.get(key) is not None:
                    spec_mod.validate_node_name(payload[key])
            if payload.get("qos") is not None:
                qos = str(payload["qos"])
                if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", qos):
                    return ValidationResult(False, f"invalid qos name {qos!r}")
        elif patch_action == "set_nav_mode":
            if payload.get("nav_mode") not in spec_mod.NAV_MODES:
                return ValidationResult(False, f"invalid nav_mode {payload.get('nav_mode')!r}")
        elif patch_action == "set_stamped_vel":
            if not isinstance(payload.get("stamped_vel"), bool):
                return ValidationResult(False, "stamped_vel must be boolean")
        elif patch_action == "set_gz_bridge":
            if not isinstance(payload.get("gz_bridge"), bool):
                return ValidationResult(False, "gz_bridge must be boolean")
        elif patch_action == "set_ros_pkg":
            if payload.get("ros_pkg") is not None:
                spec_mod.validate_ros_pkg(payload["ros_pkg"])
    except spec_mod.SpecError as exc:
        return ValidationResult(False, str(exc))
    return ValidationResult(True, "ok", {"patch_action": patch_action})


def planner_compact_target(action: Mapping[str, Any]) -> str:
    """Return the short canonical planner op token for a parsed action."""
    action_name = str(action.get("action") or "")
    if action_name == "patch_robot":
        key = (action_name, str(action.get("patch_action") or ""), "")
    elif action_name == "validate_spec":
        key = (action_name, "", str(action.get("operation") or "validate"))
    else:
        key = (action_name, "", "")
    token = PLANNER_COMPACT_TARGETS.get(key)
    if token is None:
        raise ValueError(f"no compact planner target for action {key!r}")
    return token


def expand_planner_output(
    text: str,
    prompt: Optional[str] = None,
) -> dict[str, Any]:
    """Expand compact op target -> full canonical action via prompt parser.

    Legacy canonical JSON outputs are also accepted and returned as-is.
    """
    raw = _strip_stop(text)
    if raw.casefold() in PLANNER_COMPACT_TOKEN_TO_KEYS:
        if not prompt:
            raise ValueError("compact planner op requires prompt context")
        action = parse_action(prompt)
        if action is None:
            raise ValueError("prompt does not parse to a canonical action")
        expected_token = planner_compact_target(action)
        if raw.casefold() != expected_token.casefold():
            raise ValueError(
                f"compact op {raw.casefold()!r} != parsed op {expected_token!r}"
            )
        return compact_planner_action(action)
    payload = json.loads(raw)
    if not isinstance(payload, dict):
        raise ValueError("planner JSON must be an object")
    return payload


def validate_planner_output(
    text: str,
    *,
    prompt: Optional[str] = None,
    expected_action: Optional[str] = None,
    expected_robot_name: Optional[str] = None,
    default_ros_distro: str = "humble",
) -> ValidationResult:
    raw = _strip_stop(text)
    if not raw:
        return ValidationResult(False, "empty planner output")
    if len(raw) > MAX_PLANNER_CHARS:
        return ValidationResult(False, f"planner output exceeds {MAX_PLANNER_CHARS} chars")
    if "```" in raw:
        return ValidationResult(False, "planner output must not contain code fences")
    if _has_raw_dot(raw):
        return ValidationResult(False, "planner output must not contain raw Graphviz DOT")
    compressed = raw.casefold() in PLANNER_COMPACT_TOKEN_TO_KEYS
    if compressed:
        if not prompt:
            return ValidationResult(
                False, "compact planner op requires prompt context"
            )
        try:
            payload = expand_planner_output(raw, prompt)
        except ValueError as exc:
            return ValidationResult(False, str(exc))
    else:
        try:
            payload = json.loads(raw)
        except Exception as exc:  # noqa: BLE001
            return ValidationResult(False, f"planner output is not valid JSON: {exc}")
    if not isinstance(payload, dict):
        return ValidationResult(False, "planner JSON must be an object")
    unknown = sorted(set(payload) - spec_mod.ALLOWED_SPEC_KEYS)
    if unknown:
        return ValidationResult(False, f"planner JSON has disallowed keys: {unknown}")
    action = payload.get("action")
    if action not in spec_mod.CANONICAL_ACTIONS:
        return ValidationResult(False, f"invalid planner action: {action!r}")
    if expected_action is not None and action != expected_action:
        return ValidationResult(False, f"action {action!r} != expected {expected_action!r}")
    if action == "patch_robot":
        check = _validate_patch_payload(payload)
        if not check.ok:
            return check
    elif action == "import_urdf":
        path = payload.get("urdf_path")
        if not isinstance(path, str) or not path.strip():
            return ValidationResult(False, "import_urdf requires urdf_path")
        if not path.lower().endswith((".urdf", ".xacro")):
            return ValidationResult(False, "import_urdf path must end with .urdf or .xacro")
        if "\n" in path or "\x00" in path:
            return ValidationResult(False, "import_urdf path is malformed")
        try:
            spec_mod.validate_robot_name(payload.get("robot_name") or "robot")
        except spec_mod.SpecError as exc:
            return ValidationResult(False, str(exc))
    else:
        try:
            spec_mod.normalize_spec(
                payload, action=action, default_ros_distro=default_ros_distro
            )
        except spec_mod.SpecError as exc:
            return ValidationResult(False, str(exc))
    robot_name = payload.get("robot_name")
    if expected_robot_name is not None and robot_name != expected_robot_name:
        return ValidationResult(
            False, f"robot_name {robot_name!r} != expected {expected_robot_name!r}"
        )
    return ValidationResult(
        True,
        "ok",
        {"action": action, "robot_name": robot_name, "chars": len(raw)},
    )


def validate_executive_output(
    text: str,
    *,
    expected_robot_name: Optional[str] = None,
) -> ValidationResult:
    raw = _strip_stop(text)
    if not raw:
        return ValidationResult(False, "empty executive output")
    words = raw.split()
    if len(words) > MAX_EXECUTIVE_TOKENS:
        return ValidationResult(False, f"executive output exceeds {MAX_EXECUTIVE_TOKENS} tokens")
    if "\n" in raw:
        return ValidationResult(False, "executive output must be a single line")
    if not raw.startswith(EXECUTIVE_PREFIX):
        return ValidationResult(
            False, f"executive output must start with {EXECUTIVE_PREFIX!r}"
        )
    if _has_raw_dot(raw) or "```" in raw or "{" in raw or "}" in raw:
        return ValidationResult(False, "executive output must not contain raw DOT or JSON")
    if expected_robot_name and expected_robot_name not in raw:
        return ValidationResult(
            False, f"executive output must name robot {expected_robot_name!r}"
        )
    return ValidationResult(True, "ok", {"tokens": len(words)})


def validate_writer_output(
    writer_name: str,
    text: str,
    **kwargs: Any,
) -> ValidationResult:
    if writer_name == SECURITY:
        return validate_security_output(text)
    if writer_name == PLANNER:
        return validate_planner_output(text, **kwargs)
    if writer_name == EXECUTIVE:
        return validate_executive_output(text, **kwargs)
    return ValidationResult(False, f"unknown writer: {writer_name!r}")


def validate_artifact_manifest(
    manifest_path: str | Path,
    *,
    expected_robot_name: Optional[str] = None,
) -> ValidationResult:
    """Strict postcondition checks on graph2ros's generated manifest."""
    path = Path(manifest_path)
    if not path.is_file():
        return ValidationResult(False, f"missing artifact manifest: {path}")
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return ValidationResult(False, f"invalid manifest JSON: {exc}")
    if not isinstance(manifest, Mapping):
        return ValidationResult(False, "manifest must be an object")
    for key in ("name", "nodes", "edges", "attrs"):
        if key not in manifest:
            return ValidationResult(False, f"manifest missing required key {key!r}")
    if not isinstance(manifest.get("nodes"), list):
        return ValidationResult(False, "manifest nodes must be a list")
    if expected_robot_name and manifest.get("name") != expected_robot_name:
        return ValidationResult(
            False,
            f"manifest name {manifest.get('name')!r} != {expected_robot_name!r}",
        )
    # Every path-like manifest value must stay package-relative.  Graph
    # manifests also carry topics (e.g. ``/sensors/...``), frame ids and
    # labels, so only inspect path-bearing keys.
    def is_path_key(key: str) -> bool:
        low = key.casefold()
        return any(
            token in low
            for token in ("file", "path", "artifact", "output", "dir", "manifest")
        )

    def walk(value: Any, trail: str, under_path: bool) -> Optional[str]:
        if isinstance(value, Mapping):
            for k, child in value.items():
                key = str(k)
                err = walk(
                    child,
                    f"{trail}.{key}",
                    under_path or is_path_key(key),
                )
                if err:
                    return err
        elif isinstance(value, (list, tuple)):
            for i, child in enumerate(value):
                err = walk(child, f"{trail}[{i}]", under_path)
                if err:
                    return err
        elif (
            under_path
            and isinstance(value, str)
            and (".." in Path(value).parts or Path(value).is_absolute())
        ):
            return f"manifest path {trail}={value!r} is not relative"
        return None

    err = walk(manifest, "manifest", False)
    if err:
        return ValidationResult(False, err)
    return ValidationResult(True, "ok", {"name": manifest.get("name")})
