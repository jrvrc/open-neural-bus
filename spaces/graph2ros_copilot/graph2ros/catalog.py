"""Device Catalog loading, deep merging, and DOT-to-Graph-IR resolution."""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .dot_loader import (
    LAYOUT_ONLY_KEYS,
    PRESENTATION_KEYS,
    RawDotGraph,
    RawEdge,
    RawNode,
    load_dot,
)
from .errors import CatalogError
from .ir import (
    ClusterIR,
    EdgeIR,
    NodeIR,
    PortIR,
    QoSProfileIR,
    RobotGraphIR,
    Ros2ControlSpec,
    SpatialField,
    URDFSpec,
)

# Node attributes consumed into typed IR fields (rather than params/props).
_STRUCTURAL_NODE_KEYS: frozenset[str] = frozenset(
    {
        "kind",
        "label",
        "parent",
        "frame",
        "frame_id",
        "xyz",
        "rpy",
        "axis",
        "box",
        "mass",
        "pkg",
        "exec",
        "executable",
        "managed",
        "interactive",
        "joint_type",
        "joint_name",
        "joint",
        "geometry",
        "radius",
        "width",
        "length",
        "size",
        "effort",
        "velocity",
        "lower",
        "upper",
        "damping",
        "friction",
        "hardware_plugin",
        "command_interfaces",
        "state_interfaces",
    }
)

# Edge attributes consumed into typed IR fields.
_STRUCTURAL_EDGE_KEYS: frozenset[str] = frozenset(
    {
        "kind",
        "port",
        "source_port",
        "target_port",
        "remap",
        "label",
        "topic",
        "msg_type",
        "qos",
        "interface",
    }
)

# Node attributes that control validation/generation behavior but are not ROS
# parameters (they are still preserved in NodeIR.props).
_NON_PARAM_NODE_KEYS: frozenset[str] = frozenset(
    {"allow_rep103_mismatch", "mesh", "gz_topic", "gz_direction"}
)

# Keys not copied into NodeIR.props because they are already represented by
# dedicated IR fields (or are Graphviz layout noise).
_NON_PROP_NODE_KEYS: frozenset[str] = frozenset(
    LAYOUT_ONLY_KEYS
    | {
        "kind",
        "label",
        "parent",
        "frame",
        "frame_id",
        "xyz",
        "rpy",
        "axis",
        "box",
        "mass",
        "pkg",
        "exec",
        "executable",
        "managed",
        "interactive",
        "joint_type",
        "joint_name",
        "joint",
        "geometry",
        "radius",
        "width",
        "length",
        "size",
        "effort",
        "velocity",
        "lower",
        "upper",
        "damping",
        "friction",
        "hardware_plugin",
        "command_interfaces",
        "state_interfaces",
    }
)

_NON_PROP_EDGE_KEYS: frozenset[str] = frozenset(LAYOUT_ONLY_KEYS | _STRUCTURAL_EDGE_KEYS)

_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?$")


def builtin_catalog_path() -> Path:
    """Return the path to the packaged built-in Device Catalog."""
    return Path(__file__).with_name("builtin_catalog.yaml")


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` onto a copy of ``base``.

    Nested mappings are merged key-by-key; scalars and lists from ``override``
    replace the base value.
    """
    merged = copy.deepcopy(base)
    for key, value in override.items():
        existing = merged.get(key)
        if isinstance(existing, dict) and isinstance(value, dict):
            merged[key] = deep_merge(existing, value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _load_yaml_mapping(path: Path, *, label: str) -> dict[str, Any]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise CatalogError(f"Unable to read {label} {path}: {exc}") from exc
    try:
        payload = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise CatalogError(f"Invalid YAML in {label} {path}: {exc}") from exc
    if payload is None:
        return {}
    if not isinstance(payload, dict):
        raise CatalogError(f"{label} {path} must contain a YAML mapping at the top level")
    return payload


@dataclass
class DeviceCatalog:
    """Merged Device Catalog with permissive overrides."""

    kinds: dict[str, dict[str, Any]] = field(default_factory=dict)
    qos_profiles: dict[str, dict[str, Any]] = field(default_factory=dict)
    version: int = 1
    extra: dict[str, Any] = field(default_factory=dict)
    sources: list[str] = field(default_factory=list)

    def kind_spec(self, kind: str) -> dict[str, Any] | None:
        """Return the catalog specification for ``kind`` or ``None``."""
        return self.kinds.get(kind)

    def qos_profile(self, name: str) -> dict[str, Any] | None:
        """Return a named QoS profile dictionary or ``None``."""
        return self.qos_profiles.get(name)

    def qos_profile_ir(self, name: str | None) -> QoSProfileIR | None:
        """Return a named QoS profile as a typed IR model, if known."""
        if name is None:
            return None
        profile = self.qos_profiles.get(name)
        if profile is None:
            return None
        return qos_profile_to_ir(profile)

    def raw_mapping(self) -> dict[str, Any]:
        """Return a JSON/YAML-serializable copy of the merged catalog."""
        payload: dict[str, Any] = {
            "version": self.version,
            "kinds": copy.deepcopy(self.kinds),
            "qos_profiles": copy.deepcopy(self.qos_profiles),
        }
        payload.update(copy.deepcopy(self.extra))
        return payload

    @classmethod
    def from_mapping(cls, payload: dict[str, Any], *, source: str = "<memory>") -> DeviceCatalog:
        """Build and validate a catalog from a parsed mapping."""
        kinds = payload.get("kinds", {})
        qos_profiles = payload.get("qos_profiles", {})
        if not isinstance(kinds, dict):
            raise CatalogError(f"Catalog {source}: 'kinds' must be a mapping")
        if not isinstance(qos_profiles, dict):
            raise CatalogError(f"Catalog {source}: 'qos_profiles' must be a mapping")
        for kind, spec in kinds.items():
            if not isinstance(kind, str) or not isinstance(spec, dict):
                raise CatalogError(f"Catalog {source}: each kind must map to a mapping")
        for name, profile in qos_profiles.items():
            if not isinstance(name, str) or not isinstance(profile, dict):
                raise CatalogError(f"Catalog {source}: each qos profile must map to a mapping")
        known_keys = {"version", "kinds", "qos_profiles"}
        extra = {key: value for key, value in payload.items() if key not in known_keys}
        version = payload.get("version", 1)
        if not isinstance(version, int):
            raise CatalogError(f"Catalog {source}: 'version' must be an integer")
        return cls(
            kinds=copy.deepcopy(kinds),
            qos_profiles=copy.deepcopy(qos_profiles),
            version=version,
            extra=extra,
            sources=[source],
        )


def qos_profile_to_ir(profile: dict[str, Any]) -> QoSProfileIR:
    """Validate a raw QoS profile mapping into :class:`QoSProfileIR`."""
    return QoSProfileIR.model_validate(profile)


def load_catalog(
    user_catalog: str | Path | None = None,
    *,
    builtin_path: str | Path | None = None,
) -> DeviceCatalog:
    """Load the built-in catalog and deep-merge an optional user catalog on top."""
    base_path = Path(builtin_path) if builtin_path is not None else builtin_catalog_path()
    base_payload = _load_yaml_mapping(base_path, label="built-in catalog")
    catalog = DeviceCatalog.from_mapping(base_payload, source=str(base_path))
    if user_catalog is not None:
        override_path = Path(user_catalog)
        override_payload = _load_yaml_mapping(override_path, label="user catalog")
        merged = deep_merge(catalog.raw_mapping(), override_payload)
        catalog = DeviceCatalog.from_mapping(
            merged,
            source=f"{base_path}+{override_path}",
        )
    return catalog


def render_template(template: str, *, name: str, frame: str, kind: str = "") -> str:
    """Expand catalog placeholders ``{name}``, ``{frame}``, ``{kind}``."""
    return (
        template.replace("{name}", name)
        .replace("{frame}", frame)
        .replace("{kind}", kind)
    )


def _render_value(value: Any, *, name: str, frame: str, kind: str) -> Any:
    if isinstance(value, str):
        return render_template(value, name=name, frame=frame, kind=kind)
    if isinstance(value, list):
        return [_render_value(item, name=name, frame=frame, kind=kind) for item in value]
    if isinstance(value, dict):
        return {
            str(key): _render_value(item, name=name, frame=frame, kind=kind)
            for key, item in value.items()
        }
    return copy.deepcopy(value)


def _parse_bool(value: Any, *, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes", "on"}:
            return True
        if lowered in {"false", "0", "no", "off"}:
            return False
    return bool(value)


def _parse_float_or_str(value: Any) -> float | str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return value
    return str(value)


def _coerce_param_scalar(value: Any) -> Any:
    """Convert DOT string scalars into natural JSON/YAML scalar types."""
    if not isinstance(value, str):
        return value
    stripped = value.strip()
    lowered = stripped.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if _INT_RE.match(stripped):
        try:
            return int(stripped)
        except ValueError:  # pragma: no cover - regex guards this
            return value
    if _FLOAT_RE.match(stripped):
        try:
            return float(stripped)
        except ValueError:  # pragma: no cover
            return value
    return value


def _split_vector_string(value: str) -> list[str] | None:
    stripped = value.strip()
    if not stripped:
        return None
    parts = [part.strip() for part in stripped.split(",")] if "," in stripped else stripped.split()
    if len(parts) != 3:
        return None
    return parts


def parse_spatial_value(value: Any, *, default: tuple[float, float, float]) -> SpatialField:
    """Parse a spatial value into a 3-tuple, preserving malformed input as text.

    Malformed values are kept as strings so :mod:`graph2ros.validator` can
    report them as validation issues rather than losing them here.
    """
    if value is None:
        return default
    if isinstance(value, (tuple, list)):
        if len(value) == 3:
            try:
                return (float(value[0]), float(value[1]), float(value[2]))
            except (TypeError, ValueError):
                return str(value)
        return str(value)
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        parts = _split_vector_string(value)
        if parts is None:
            return value
        try:
            return (float(parts[0]), float(parts[1]), float(parts[2]))
        except ValueError:
            return value
    return str(value)


def _try_parse_spatial(value: Any, *, default: tuple[float, float, float]) -> SpatialField:
    return parse_spatial_value(value, default=default)


def _parse_list_of_strings(value: Any, *, default: list[str]) -> list[str]:
    if value is None:
        return list(default)
    if isinstance(value, str):
        items = [item.strip() for item in value.split(",") if item.strip()]
        return items or list(default)
    if isinstance(value, list):
        return [str(item) for item in value]
    return list(default)


def _resolve_ports(
    node: NodeIR,
    kind_spec: dict[str, Any],
    catalog: DeviceCatalog,
) -> list[PortIR]:
    ports: list[PortIR] = []
    is_actuator = kind_spec.get("category") == "actuator"

    outputs = kind_spec.get("outputs", {})
    if isinstance(outputs, dict):
        for port_name, raw_spec in outputs.items():
            spec = raw_spec if isinstance(raw_spec, dict) else {}
            qos_name = spec.get("qos")
            topic_template = spec.get("topic")
            topic = (
                render_template(
                    str(topic_template),
                    name=node.name,
                    frame=node.frame_id or node.name,
                    kind=node.kind,
                )
                if topic_template is not None
                else None
            )
            extra = {
                key: value
                for key, value in spec.items()
                if key not in {"msg_type", "qos", "topic", "interface", "unit"}
            }
            ports.append(
                PortIR(
                    name=str(port_name),
                    direction="output",
                    kind="topic",
                    msg_type=spec.get("msg_type"),
                    qos=str(qos_name) if qos_name is not None else None,
                    qos_profile=catalog.qos_profile_ir(
                        str(qos_name) if qos_name is not None else None
                    ),
                    topic=topic,
                    interface=spec.get("interface"),
                    unit=spec.get("unit"),
                    props=extra,
                )
            )

    inputs = kind_spec.get("inputs", {})
    if isinstance(inputs, dict):
        for port_name, raw_spec in inputs.items():
            spec = raw_spec if isinstance(raw_spec, dict) else {}
            has_interface = "interface" in spec
            is_control = bool(is_actuator and (has_interface or not spec.get("msg_type")))
            qos_name = spec.get("qos")
            extra = {
                key: value
                for key, value in spec.items()
                if key not in {"msg_type", "qos", "topic", "interface", "unit"}
            }
            if is_control:
                ports.append(
                    PortIR(
                        name=str(port_name),
                        direction="input",
                        kind="control",
                        msg_type=None,
                        qos=None,
                        qos_profile=None,
                        topic=None,
                        interface=str(spec.get("interface", port_name)),
                        unit=str(spec["unit"]) if spec.get("unit") is not None else None,
                        props=extra,
                    )
                )
            else:
                topic_template = spec.get("topic")
                topic = (
                    render_template(
                        str(topic_template),
                        name=node.name,
                        frame=node.frame_id or node.name,
                        kind=node.kind,
                    )
                    if topic_template is not None
                    else None
                )
                ports.append(
                    PortIR(
                        name=str(port_name),
                        direction="input",
                        kind="topic",
                        msg_type=spec.get("msg_type"),
                        qos=str(qos_name) if qos_name is not None else None,
                        qos_profile=catalog.qos_profile_ir(
                            str(qos_name) if qos_name is not None else None
                        ),
                        topic=topic,
                        interface=spec.get("interface"),
                        unit=spec.get("unit"),
                        props=extra,
                    )
                )
    return ports


def _resolve_node(node: RawNode, catalog: DeviceCatalog) -> NodeIR:
    attrs = dict(node.attrs)
    kind = str(attrs.get("kind", ""))
    kind_spec = catalog.kind_spec(kind) or {}

    frame_attr = attrs.get("frame", attrs.get("frame_id"))
    frame_template = kind_spec.get("frame")
    if frame_attr is not None:
        frame_id: str | None = str(frame_attr)
    elif frame_template is not None:
        frame_id = render_template(str(frame_template), name=node.name, frame=node.name, kind=kind)
    elif kind == "ros_node" or kind_spec.get("category") == "node":
        frame_id = None
    elif attrs.get("parent") is not None or kind == "link":
        frame_id = node.name
    else:
        frame_id = None

    urdf_raw = kind_spec.get("urdf", {})
    urdf_src: dict[str, Any] = copy.deepcopy(urdf_raw) if isinstance(urdf_raw, dict) else {}

    box = None
    if "box" in attrs:
        box = parse_spatial_value(attrs["box"], default=(0.1, 0.1, 0.1))
    elif "default_box" in urdf_src:
        box = parse_spatial_value(urdf_src["default_box"], default=(0.1, 0.1, 0.1))
    elif "size" in urdf_src:
        # Catalog ``size`` is a geometry dimension vector, not necessarily a
        # node-level box; keep it in URDFSpec.size below.
        box = None

    def attrs_or_urdf(attr_key: str, urdf_key: str, default: Any = None) -> Any:
        if attr_key in attrs:
            return attrs[attr_key]
        if urdf_key in urdf_src:
            return urdf_src[urdf_key]
        return default

    joint_type = str(attrs_or_urdf("joint_type", "joint_type", "fixed"))
    geometry = attrs_or_urdf("geometry", "geometry", None)
    if geometry is None and ("box" in attrs or (kind == "link" and "default_box" in urdf_src)):
        geometry = "box"

    size_value: Any = None
    if "box" in attrs:
        size_value = box
    elif "size" in attrs:
        size_value = parse_spatial_value(attrs["size"], default=(0.1, 0.1, 0.1))
    elif "size" in urdf_src:
        size_value = parse_spatial_value(urdf_src["size"], default=(0.1, 0.1, 0.1))
    elif "default_box" in urdf_src:
        size_value = parse_spatial_value(urdf_src["default_box"], default=(0.1, 0.1, 0.1))

    radius_value = attrs_or_urdf("radius", "radius", None)
    explicit_width = node.explicit_width
    if explicit_width is None and "width" in attrs:
        explicit_width = str(attrs["width"])
    length_value = None
    if "length" in attrs:
        length_value = attrs["length"]
    elif explicit_width is not None and (
        str(geometry).lower() == "cylinder"
        or str(urdf_src.get("geometry", "")).lower() == "cylinder"
    ):
        # Backwards-compatible geometry alias, flagged by the validator because
        # Graphviz reserves ``width`` as a node-layout attribute.
        length_value = explicit_width
    elif "length" in urdf_src:
        length_value = urdf_src["length"]

    mass_value = attrs_or_urdf("mass", "mass", urdf_src.get("default_mass"))
    if isinstance(geometry, str) and geometry.lower() == "none" and "mass" not in attrs:
        # Empty frame links (for example URDF world/flange/tool frames) have no
        # inertial block unless a mass is explicitly requested.
        mass_value = None

    axis_attr = attrs.get("axis", urdf_src.get("axis", (0.0, 0.0, 1.0)))
    axis = parse_spatial_value(axis_attr, default=(0.0, 0.0, 1.0))

    urdf_extra = {
        key: value
        for key, value in urdf_src.items()
        if key
        not in {
            "joint_type",
            "geometry",
            "mass",
            "default_mass",
            "radius",
            "length",
            "size",
            "default_box",
            "axis",
            "effort",
            "velocity",
            "lower",
            "upper",
            "damping",
            "friction",
        }
    }
    if explicit_width is not None:
        urdf_extra["width_attr"] = explicit_width
    if "length" in attrs:
        urdf_extra["length_attr"] = str(attrs["length"])
    urdf_spec: URDFSpec | None = None
    if urdf_src or any(
        key in attrs for key in ("joint_type", "box", "mass", "geometry", "radius", "size")
    ):
        urdf_spec = URDFSpec(
            joint_type=joint_type,
            geometry=str(geometry) if geometry is not None else None,
            size=size_value,
            radius=_parse_float_or_str(radius_value),
            length=_parse_float_or_str(length_value),
            mass=_parse_float_or_str(mass_value),
            axis=axis,
            effort=_parse_float_or_str(attrs_or_urdf("effort", "effort")),
            velocity=_parse_float_or_str(attrs_or_urdf("velocity", "velocity")),
            lower=_parse_float_or_str(attrs_or_urdf("lower", "lower")),
            upper=_parse_float_or_str(attrs_or_urdf("upper", "upper")),
            damping=_parse_float_or_str(attrs_or_urdf("damping", "damping")),
            friction=_parse_float_or_str(attrs_or_urdf("friction", "friction")),
            props=urdf_extra,
        )

    ros2_control_raw = kind_spec.get("ros2_control")
    ros2_control: Ros2ControlSpec | None = None
    if isinstance(ros2_control_raw, dict):
        command_default = _parse_list_of_strings(
            ros2_control_raw.get("command_interfaces"), default=["velocity"]
        )
        state_default = _parse_list_of_strings(
            ros2_control_raw.get("state_interfaces"), default=["position", "velocity"]
        )
        ros2_control = Ros2ControlSpec(
            hardware_plugin=str(
                attrs.get(
                    "hardware_plugin",
                    ros2_control_raw.get("hardware_plugin", "mock_components/GenericSystem"),
                )
            ),
            command_interfaces=_parse_list_of_strings(
                attrs.get("command_interfaces"), default=command_default
            ),
            state_interfaces=_parse_list_of_strings(
                attrs.get("state_interfaces"), default=state_default
            ),
        )

    pkg_value = attrs.get("pkg", kind_spec.get("driver_pkg"))
    exec_value = attrs.get("exec", attrs.get("executable", kind_spec.get("driver_exec")))
    managed = _parse_bool(attrs.get("managed"), default=False)
    interactive = _parse_bool(attrs.get("interactive"), default=False)

    params: dict[str, Any] = {}
    default_params = kind_spec.get("default_params", {})
    if isinstance(default_params, dict):
        for key, value in default_params.items():
            params[str(key)] = _render_value(
                value, name=node.name, frame=frame_id or node.name, kind=kind
            )
    for key, value in attrs.items():
        if (
            key in _STRUCTURAL_NODE_KEYS
            or key in PRESENTATION_KEYS
            or key in _NON_PARAM_NODE_KEYS
        ):
            continue
        params[key] = _coerce_param_scalar(value)

    props = {
        key: value for key, value in attrs.items() if key not in _NON_PROP_NODE_KEYS
    }
    if explicit_width is not None and "width" not in props:
        props["width"] = explicit_width
    if ros2_control is None:
        # Control-interface attributes on non-actuator nodes (such as
        # joint_trajectory_controller parameter overrides) remain parameters
        # rather than being silently dropped.
        for key in ("command_interfaces", "state_interfaces"):
            if key in attrs:
                params[key] = attrs[key]
                props[key] = attrs[key]

    joint_name_raw = attrs.get("joint_name", attrs.get("joint"))
    node_ir = NodeIR(
        name=node.name,
        kind=kind,
        category=kind_spec.get("category"),
        label=str(attrs["label"]) if "label" in attrs else None,
        group=node.group,
        parent=str(attrs["parent"]) if "parent" in attrs else None,
        frame_id=frame_id,
        joint_name=str(joint_name_raw) if joint_name_raw is not None else None,
        xyz=parse_spatial_value(attrs.get("xyz"), default=(0.0, 0.0, 0.0)),
        rpy=parse_spatial_value(attrs.get("rpy"), default=(0.0, 0.0, 0.0)),
        axis=axis,
        box=box,
        mass=_parse_float_or_str(mass_value),
        pkg=str(pkg_value) if pkg_value is not None else None,
        executable=str(exec_value) if exec_value is not None else None,
        managed=managed,
        interactive=interactive,
        params=params,
        ports=[],
        urdf=urdf_spec,
        ros2_control=ros2_control,
        props=props,
    )
    node_ir.ports = _resolve_ports(node_ir, kind_spec, catalog)
    return node_ir


def _default_topic(source: str, target: str, port: str | None, label: str | None) -> str:
    if port:
        return f"/{port.lstrip('/')}"
    if label:
        sanitized = re.sub(r"[^A-Za-z0-9_/]+", "_", label).strip("/")
        if sanitized:
            return f"/{sanitized}"
    return f"/{source}/{target}"


def _resolve_edge(
    edge: RawEdge,
    nodes: dict[str, NodeIR],
    catalog: DeviceCatalog,
) -> EdgeIR:
    attrs = dict(edge.attrs)
    source_node = nodes.get(edge.tail)
    target_node = nodes.get(edge.head)
    source_name = edge.tail
    target_name = edge.head
    port_raw = attrs.get("port")
    port = str(port_raw) if port_raw is not None else None
    label = str(attrs["label"]) if "label" in attrs else None
    props = {key: value for key, value in attrs.items() if key not in _NON_PROP_EDGE_KEYS}

    raw_kind = str(attrs.get("kind", "topic")).strip().lower()
    if raw_kind == "kinematic":
        # Visual-only structural edge: preserves Graphviz layout of the real
        # kinematic chain without participating in DDS/control routing.
        return EdgeIR(
            source=source_name,
            target=target_name,
            port=None,
            source_port=None,
            target_port=None,
            label=label,
            kind="kinematic",
            msg_type=None,
            qos=None,
            qos_profile=None,
            topic=None,
            interface=None,
            props=props,
        )

    source_port_override = (
        str(attrs["source_port"]) if attrs.get("source_port") is not None else None
    )
    target_port_raw = attrs.get("target_port", attrs.get("remap"))
    target_port_override = str(target_port_raw) if target_port_raw is not None else None
    target_lookup_name = target_port_override if target_port_override is not None else port

    target_port_decl: PortIR | None = None
    if target_node is not None and target_lookup_name is not None:
        target_port_decl = target_node.get_port(target_lookup_name, "input")
    is_control = target_port_decl is not None and target_port_decl.kind == "control"

    if is_control:
        interface = attrs.get("interface")
        if interface is None and target_port_decl is not None:
            interface = target_port_decl.interface
        return EdgeIR(
            source=source_name,
            target=target_name,
            port=port,
            source_port=source_port_override,
            target_port=target_port_override or port,
            label=label,
            kind="control",
            msg_type=None,
            qos=None,
            qos_profile=None,
            topic=None,
            interface=str(interface) if interface is not None else (target_port_override or port),
            props=props,
        )

    source_lookup_name = source_port_override if source_port_override is not None else port
    source_port_decl: PortIR | None = None
    if source_node is not None and source_lookup_name is not None:
        source_port_decl = source_node.get_port(source_lookup_name, "output")
    if source_port_decl is None and source_node is not None and source_lookup_name is None:
        outputs = source_node.output_ports
        if len(outputs) == 1:
            source_port_decl = outputs[0]

    target_input_decl: PortIR | None = None
    if target_node is not None and target_lookup_name is not None:
        target_input_decl = target_node.get_port(target_lookup_name, "input")
    if target_input_decl is None and target_node is not None and target_lookup_name is None:
        inputs = target_node.input_ports
        if len(inputs) == 1:
            target_input_decl = inputs[0]

    source_port_name = (
        source_port_override
        if source_port_override is not None
        else (source_port_decl.name if source_port_decl is not None else port)
    )
    target_port_name = (
        target_port_override
        if target_port_override is not None
        else (target_input_decl.name if target_input_decl is not None else port)
    )

    msg_type = attrs.get("msg_type")
    if msg_type is None:
        if source_port_decl is not None and source_port_decl.msg_type is not None:
            msg_type = source_port_decl.msg_type
        elif target_input_decl is not None and target_input_decl.msg_type is not None:
            msg_type = target_input_decl.msg_type

    qos_name = attrs.get("qos")
    if qos_name is None:
        if source_port_decl is not None and source_port_decl.qos is not None:
            qos_name = source_port_decl.qos
        elif target_input_decl is not None and target_input_decl.qos is not None:
            qos_name = target_input_decl.qos

    topic_override = attrs.get("topic")
    if topic_override is not None:
        topic = str(topic_override)
    elif source_port_decl is not None and source_port_decl.topic is not None:
        topic = source_port_decl.topic
    elif target_input_decl is not None and target_input_decl.topic is not None:
        topic = target_input_decl.topic
    else:
        topic = _default_topic(source_name, target_name, port, label)

    qos_text = str(qos_name) if qos_name is not None else None
    return EdgeIR(
        source=source_name,
        target=target_name,
        port=port,
        source_port=source_port_name,
        target_port=target_port_name,
        label=label,
        kind="topic",
        msg_type=str(msg_type) if msg_type is not None else None,
        qos=qos_text,
        qos_profile=catalog.qos_profile_ir(qos_text),
        topic=topic,
        interface=None,
        props=props,
    )


def resolve_graph(raw: RawDotGraph, catalog: DeviceCatalog) -> RobotGraphIR:
    """Resolve a raw DOT graph against a Device Catalog into a Graph IR."""
    nodes = [_resolve_node(raw_node, catalog) for raw_node in raw.nodes]
    node_map = {node.name: node for node in nodes}
    edges = [_resolve_edge(edge, node_map, catalog) for edge in raw.edges]
    edges.sort(
        key=lambda edge: (
            edge.source,
            edge.target,
            edge.port or "",
            edge.kind,
            edge.label or "",
            edge.msg_type or "",
            edge.qos or "",
            edge.topic or "",
        )
    )

    qos_profiles: dict[str, QoSProfileIR] = {}
    for name, profile in catalog.qos_profiles.items():
        qos_profiles[name] = qos_profile_to_ir(profile)

    clusters = [
        ClusterIR(
            name=cluster.name,
            label=cluster.label,
            attrs=dict(cluster.attrs),
            nodes=list(cluster.nodes),
        )
        for cluster in raw.clusters.values()
    ]

    return RobotGraphIR(
        name=raw.name,
        nodes=nodes,
        edges=edges,
        qos_profiles=qos_profiles,
        clusters=clusters,
        attrs=dict(raw.attrs),
    )


def resolve_dot(
    path: str | Path,
    catalog: DeviceCatalog | None = None,
    *,
    catalog_path: str | Path | None = None,
    dot_command: str = "dot",
) -> RobotGraphIR:
    """Load a DOT file and resolve it into a :class:`RobotGraphIR`."""
    if catalog is None:
        catalog = load_catalog(catalog_path)
    raw = load_dot(path, dot_command=dot_command)
    return resolve_graph(raw, catalog)


# Convenience alias for callers that think in terms of "compiling" DOT to IR.
compile_dot = resolve_dot
