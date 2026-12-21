"""Canonical robot-spec normalization and deterministic patch application."""

from __future__ import annotations

import copy
import re
from typing import Any, Mapping, Optional

ARCHETYPES: tuple[str, ...] = (
    "diff_drive",
    "tb3",
    "mecanum",
    "arm6",
    "arm7",
    "mobile_manipulator",
    "quadruped",
    "quadrotor",
    "custom_rover",
)
SENSOR_KINDS: tuple[str, ...] = ("lidar", "camera_rgb", "imu")
NAV_MODES: tuple[str, ...] = ("mapping", "localization", "none")
PATCH_ACTIONS: tuple[str, ...] = (
    "add_sensor",
    "remove_node",
    "update_param",
    "rewire",
    "set_nav_mode",
    "set_stamped_vel",
    "set_gz_bridge",
    "set_ros_pkg",
)
CANONICAL_ACTIONS: tuple[str, ...] = (
    "build_robot",
    "patch_robot",
    "validate_spec",
    "import_urdf",
)

_ROS_PKG_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_ROBOT_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_NODE_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

ALLOWED_SPEC_KEYS: frozenset[str] = frozenset(
    {
        "action",
        "robot_name",
        "archetype",
        "sensors",
        "nav_mode",
        "stamped_vel",
        "gz_bridge",
        "ros_pkg",
        "ros_distro",
        "params",
        "extra_nodes",
        "extra_edges",
        "edge_patches",
        "removed_nodes",
        "removed_edges",
        "wheel_separation",
        "wheel_radius",
        "wheel_count",
        "operation",
        "render_svg",
        "urdf_path",
        "patch_action",
        "sensor",
        "kind",
        "name",
        "xyz",
        "node",
        "param",
        "value",
        "source",
        "target",
        "port",
        "source_port",
        "target_port",
        "msg_type",
        "qos",
        "interface",
        "topic",
        "remove",
        "extra_patches",
    }
)


class SpecError(ValueError):
    """Raised for malformed or unsafe canonical robot specs."""


def _as_bool(value: Any, *, default: bool, field: str) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes", "on"}:
            return True
        if lowered in {"false", "0", "no", "off"}:
            return False
    raise SpecError(f"{field} must be a boolean, got {value!r}")


def _fmt_vector(value: Any, field: str) -> Any:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)) and len(value) == 3:
        try:
            return [float(value[0]), float(value[1]), float(value[2])]
        except (TypeError, ValueError) as exc:
            raise SpecError(f"{field} must contain 3 numbers") from exc
    raise SpecError(f"{field} must be a 3-vector, got {value!r}")


def validate_robot_name(name: Any) -> str:
    text = str(name or "").strip()
    if not text or not _ROBOT_NAME_RE.match(text):
        raise SpecError(
            f"robot_name must match {_ROBOT_NAME_RE.pattern!r}, got {name!r}"
        )
    return text


def validate_node_name(name: Any) -> str:
    text = str(name or "").strip()
    if not text or not _NODE_NAME_RE.match(text):
        raise SpecError(f"node name must match {_NODE_NAME_RE.pattern!r}, got {name!r}")
    return text


def validate_ros_pkg(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if not _ROS_PKG_RE.match(text) or "__" in text:
        raise SpecError(
            f"invalid ROS 2 package name {value!r}: must match ^[a-z][a-z0-9_]*$ "
            "and contain no consecutive underscores"
        )
    return text


def _default_sensor_name(kind: str, existing: set[str]) -> str:
    base = {
        "lidar": "lidar_front",
        "camera_rgb": "camera_front",
        "imu": "imu_base",
    }[kind]
    if base not in existing:
        return base
    stem = base.split("_")[0]
    for idx in range(2, 100):
        candidate = f"{stem}_{idx}"
        if candidate not in existing:
            return candidate
    raise SpecError(f"unable to allocate unique sensor name for kind {kind!r}")


def normalize_sensors(raw: Any) -> list[dict[str, Any]]:
    if raw is None:
        return []
    if not isinstance(raw, (list, tuple)):
        raise SpecError("sensors must be a list")
    out: list[dict[str, Any]] = []
    names: set[str] = set()
    for item in raw:
        if isinstance(item, str):
            entry: dict[str, Any] = {"kind": item}
        elif isinstance(item, Mapping):
            entry = dict(item)
            entry["kind"] = entry.get("kind") or entry.get("sensor") or entry.get("type")
        else:
            raise SpecError(f"invalid sensor entry: {item!r}")
        kind = str(entry.get("kind") or "")
        if kind not in SENSOR_KINDS:
            raise SpecError(
                f"sensor kind must be one of {SENSOR_KINDS}, got {kind!r}"
            )
        name = entry.get("name")
        if name is None:
            name = _default_sensor_name(kind, names)
        name = validate_node_name(name)
        if name in names:
            raise SpecError(f"duplicate sensor name {name!r}")
        names.add(name)
        xyz = _fmt_vector(entry.get("xyz"), "sensor xyz")
        params = entry.get("params") or {}
        if not isinstance(params, Mapping):
            raise SpecError("sensor params must be a mapping")
        out.append(
            {
                "kind": kind,
                "name": name,
                "xyz": xyz,
                "params": dict(params),
            }
        )
    return out


def normalize_spec(
    raw: Mapping[str, Any],
    *,
    action: Optional[str] = None,
    default_ros_distro: str = "humble",
) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise SpecError("robot spec must be a JSON object")
    unknown = sorted(set(raw.keys()) - ALLOWED_SPEC_KEYS)
    if unknown:
        raise SpecError(f"unknown spec keys: {unknown}")
    spec_action = action or str(raw.get("action") or "build_robot")
    if spec_action not in CANONICAL_ACTIONS:
        raise SpecError(f"invalid action {spec_action!r}")
    robot_name = validate_robot_name(raw.get("robot_name") or raw.get("name") or "robot")
    archetype = str(raw.get("archetype") or "")
    if archetype not in ARCHETYPES:
        raise SpecError(
            f"archetype must be one of {ARCHETYPES}, got {archetype!r}"
        )
    nav_mode = str(raw.get("nav_mode") or "none")
    if nav_mode not in NAV_MODES:
        raise SpecError(f"nav_mode must be one of {NAV_MODES}, got {nav_mode!r}")
    params_raw = raw.get("params") or {}
    if not isinstance(params_raw, Mapping):
        raise SpecError("params must be a mapping from node name to parameter mapping")
    params: dict[str, dict[str, Any]] = {}
    for node_name, mapping in params_raw.items():
        if not isinstance(mapping, Mapping):
            raise SpecError(f"params for node {node_name!r} must be a mapping")
        params[validate_node_name(node_name)] = copy.deepcopy(dict(mapping))

    extra_nodes: list[dict[str, Any]] = []
    for item in raw.get("extra_nodes") or []:
        if not isinstance(item, Mapping):
            raise SpecError("extra_nodes entries must be objects")
        name = validate_node_name(item.get("name"))
        kind = str(item.get("kind") or "")
        if not kind:
            raise SpecError(f"extra node {name!r} is missing kind")
        attrs = item.get("attrs") or {}
        if not isinstance(attrs, Mapping):
            raise SpecError(f"extra node {name!r} attrs must be an object")
        merged_attrs = dict(attrs)
        for key, value in item.items():
            if key in {"name", "kind", "attrs"}:
                continue
            merged_attrs[key] = value
        extra_nodes.append({"name": name, "kind": kind, "attrs": dict(merged_attrs)})

    def _edge(raw_edge: Any, *, patch: bool = False) -> dict[str, Any]:
        if not isinstance(raw_edge, Mapping):
            raise SpecError("edge entries must be objects")
        edge = {k: copy.deepcopy(v) for k, v in raw_edge.items()}
        for key in ("source", "target"):
            if key in edge and edge[key] is not None:
                edge[key] = validate_node_name(edge[key])
        if not patch and not (edge.get("source") and edge.get("target")):
            raise SpecError("extra_edges entries require source and target")
        return edge

    extra_edges = [_edge(item) for item in raw.get("extra_edges") or []]
    edge_patches = [_edge(item, patch=True) for item in raw.get("edge_patches") or []]
    removed_nodes = [validate_node_name(n) for n in raw.get("removed_nodes") or []]
    removed_edges: list[dict[str, Any]] = []
    for item in raw.get("removed_edges") or []:
        if isinstance(item, str) and "->" in item:
            src, dst = item.split("->", 1)
            removed_edges.append(
                {"source": validate_node_name(src), "target": validate_node_name(dst)}
            )
        elif isinstance(item, Mapping):
            removed_edges.append(_edge(item, patch=True))
        else:
            raise SpecError(f"invalid removed_edges entry: {item!r}")

    wheel_separation = raw.get("wheel_separation")
    wheel_radius = raw.get("wheel_radius")
    wheel_count = raw.get("wheel_count")
    for label, value in (
        ("wheel_separation", wheel_separation),
        ("wheel_radius", wheel_radius),
    ):
        if value is not None:
            try:
                number = float(value)
            except (TypeError, ValueError) as exc:
                raise SpecError(f"{label} must be numeric") from exc
            if number <= 0:
                raise SpecError(f"{label} must be positive")
    if wheel_count is not None and int(wheel_count) not in (2, 4):
        raise SpecError("wheel_count must be 2 or 4")

    return {
        "action": spec_action,
        "robot_name": robot_name,
        "archetype": archetype,
        "sensors": normalize_sensors(raw.get("sensors")),
        "nav_mode": nav_mode,
        "stamped_vel": _as_bool(raw.get("stamped_vel"), default=True, field="stamped_vel"),
        "gz_bridge": _as_bool(raw.get("gz_bridge"), default=False, field="gz_bridge"),
        "ros_pkg": validate_ros_pkg(raw.get("ros_pkg")),
        "ros_distro": str(raw.get("ros_distro") or default_ros_distro),
        "params": params,
        "extra_nodes": extra_nodes,
        "extra_edges": extra_edges,
        "edge_patches": edge_patches,
        "removed_nodes": removed_nodes,
        "removed_edges": removed_edges,
        "wheel_separation": float(wheel_separation) if wheel_separation is not None else None,
        "wheel_radius": float(wheel_radius) if wheel_radius is not None else None,
        "wheel_count": int(wheel_count) if wheel_count is not None else None,
        "operation": str(raw.get("operation") or "validate"),
        "urdf_path": str(raw["urdf_path"]) if raw.get("urdf_path") is not None else None,
    }


def apply_patch(
    current_spec: Mapping[str, Any],
    patch: Mapping[str, Any],
    *,
    default_ros_distro: str = "humble",
) -> dict[str, Any]:
    """Return the mutated canonical spec for a ``patch_robot`` payload."""
    if not isinstance(patch, Mapping):
        raise SpecError("patch payload must be a JSON object")
    current = normalize_spec(dict(current_spec), default_ros_distro=default_ros_distro)
    patch_action = str(patch.get("patch_action") or "")
    if patch_action not in PATCH_ACTIONS:
        raise SpecError(
            f"patch_action must be one of {PATCH_ACTIONS}, got {patch_action!r}"
        )
    spec = copy.deepcopy(current)
    requested_name = patch.get("robot_name")
    if (
        requested_name not in (None, "robot")
        and str(requested_name) != spec["robot_name"]
    ):
        raise SpecError(
            f"patch robot_name {requested_name!r} does not match current "
            f"robot {spec['robot_name']!r}"
        )

    if patch_action == "add_sensor":
        kind = str(patch.get("sensor") or patch.get("kind") or "")
        if kind not in SENSOR_KINDS:
            raise SpecError(f"sensor must be one of {SENSOR_KINDS}, got {kind!r}")
        entry: dict[str, Any] = {"kind": kind}
        if patch.get("name"):
            entry["name"] = validate_node_name(patch["name"])
        elif kind in {"lidar", "camera_rgb", "imu"} and not any(
            s["name"] == {
                "lidar": "lidar_front",
                "camera_rgb": "camera_front",
                "imu": "imu_base",
            }[kind]
            for s in spec["sensors"]
        ):
            entry["name"] = {
                "lidar": "lidar_front",
                "camera_rgb": "camera_front",
                "imu": "imu_base",
            }[kind]
        if patch.get("xyz") is not None:
            entry["xyz"] = patch["xyz"]
        if patch.get("params") is not None:
            if not isinstance(patch["params"], Mapping):
                raise SpecError("add_sensor params must be an object")
            entry["params"] = dict(patch["params"])
        spec["sensors"] = normalize_sensors(list(spec["sensors"]) + [entry])

    elif patch_action == "remove_node":
        node = validate_node_name(patch.get("node"))
        removed = False
        if any(s["name"] == node for s in spec["sensors"]):
            spec["sensors"] = [s for s in spec["sensors"] if s["name"] != node]
            removed = True
        if any(n["name"] == node for n in spec["extra_nodes"]):
            spec["extra_nodes"] = [
                n for n in spec["extra_nodes"] if n["name"] != node
            ]
            removed = True
        if not removed:
            if node not in spec["removed_nodes"]:
                spec["removed_nodes"].append(node)
        # Removing a nav authority node turns navigation off deterministically.
        if node in {"slam_toolbox"} and spec["nav_mode"] == "mapping":
            spec["nav_mode"] = "none"
        elif node in {"amcl", "map_server"} and spec["nav_mode"] == "localization":
            spec["nav_mode"] = "none"
        elif node == "nav2_controller":
            spec["nav_mode"] = "none"

    elif patch_action == "update_param":
        node = validate_node_name(patch.get("node"))
        updates: dict[str, Any] = {}
        if patch.get("params") is not None:
            if not isinstance(patch["params"], Mapping):
                raise SpecError("update_param params must be an object")
            updates.update(patch["params"])
        if patch.get("param") is not None:
            if "value" not in patch:
                raise SpecError("update_param with 'param' requires 'value'")
            updates[str(patch["param"])] = patch["value"]
        if not updates:
            raise SpecError("update_param requires params or param/value")
        target = dict(spec["params"].get(node, {}))
        target.update(updates)
        spec["params"][node] = target

    elif patch_action == "rewire":
        source = patch.get("source")
        target = patch.get("target")
        if not source and not target:
            raise SpecError("rewire requires source and/or target")
        entry = {k: copy.deepcopy(v) for k, v in patch.items() if k not in {
            "action", "patch_action", "robot_name",
        }}
        if source:
            entry["source"] = validate_node_name(source)
        if target:
            entry["target"] = validate_node_name(target)
        spec["edge_patches"].append(entry)

    elif patch_action == "set_nav_mode":
        nav_mode = str(patch.get("nav_mode") or "")
        if nav_mode not in NAV_MODES:
            raise SpecError(f"nav_mode must be one of {NAV_MODES}, got {nav_mode!r}")
        spec["nav_mode"] = nav_mode

    elif patch_action == "set_stamped_vel":
        spec["stamped_vel"] = _as_bool(
            patch.get("stamped_vel"), default=spec["stamped_vel"], field="stamped_vel"
        )

    elif patch_action == "set_gz_bridge":
        spec["gz_bridge"] = _as_bool(
            patch.get("gz_bridge"), default=spec["gz_bridge"], field="gz_bridge"
        )

    elif patch_action == "set_ros_pkg":
        spec["ros_pkg"] = validate_ros_pkg(patch.get("ros_pkg"))

    extra_patches = patch.get("extra_patches") or []
    if extra_patches:
        if not isinstance(extra_patches, (list, tuple)):
            raise SpecError("extra_patches must be a list")
        for extra in extra_patches:
            if not isinstance(extra, Mapping):
                raise SpecError("extra_patches entries must be patch objects")
            sub = dict(extra)
            if sub.get("robot_name") in (None, "robot"):
                sub["robot_name"] = spec["robot_name"]
            spec = apply_patch(spec, sub, default_ros_distro=default_ros_distro)

    spec["action"] = "patch_robot"
    return normalize_spec(spec, action="patch_robot", default_ros_distro=default_ros_distro)
