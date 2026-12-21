"""Import URDF or Xacro descriptions into readable Graphviz DOT.

The importer parses expanded URDF XML with the standard library only. For
``*.xacro`` inputs, expansion is delegated to the external ``xacro`` CLI as a
subprocess, matching the external ``dot`` CLI pattern; the core stays free of
ROS 2 Python runtime imports.
"""

from __future__ import annotations

import math
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

from .errors import Graph2RosError

_DOT_SAFE_ID_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_DOT_KEYWORDS = frozenset(
    {"strict", "graph", "digraph", "node", "edge", "subgraph"}
)
_CLUSTER_ORDER = ("body", "actuators", "sensors", "frames")
_CLUSTER_LABELS = {
    "body": "Body / kinematic base",
    "actuators": "Actuators (ros2_control)",
    "sensors": "Sensors",
    "frames": "Frames / tools",
}
_CLUSTER_COLORS = {
    "body": ("#94a3b8", "#334155"),
    "actuators": ("#fdba74", "#9a3412"),
    "sensors": ("#86efac", "#166534"),
    "frames": ("#c4b5fd", "#5b21b6"),
}
_SENSOR_TOKENS = ("lidar", "scan", "camera", "imu")
_BODY_TOKENS = ("base", "chassis", "caster")


@dataclass(frozen=True)
class ImportResult:
    """Summary of a URDF-to-DOT import."""

    output_path: Path
    robot_name: str
    link_count: int
    joint_count: int
    rankdir: str
    used_xacro: bool


@dataclass(frozen=True)
class _Joint:
    name: str
    joint_type: str
    parent: str
    child: str
    xyz: tuple[float, float, float]
    rpy: tuple[float, float, float]
    axis: tuple[float, float, float]
    lower: float | None
    upper: float | None
    effort: float | None
    velocity: float | None
    damping: float | None
    friction: float | None


@dataclass
class _ControlSpec:
    plugin: str | None = None
    command_interfaces: list[str] | None = None
    state_interfaces: list[str] | None = None

    def __post_init__(self) -> None:
        if self.command_interfaces is None:
            self.command_interfaces = []
        if self.state_interfaces is None:
            self.state_interfaces = []


@dataclass(frozen=True)
class _Link:
    name: str
    mass: float | None
    geometry: str
    geometry_attrs: dict[str, str]
    mesh: str | None


@dataclass(frozen=True)
class _Document:
    text: str
    robot_name: str
    rankdir: str
    link_count: int
    joint_count: int


def _local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _children(element: ET.Element, tag: str) -> list[ET.Element]:
    return [child for child in element if _local_tag(child.tag) == tag]


def _child(element: ET.Element, tag: str) -> ET.Element | None:
    for child in element:
        if _local_tag(child.tag) == tag:
            return child
    return None


def _parse_vector(
    text: str | None,
    *,
    default: tuple[float, float, float],
    field: str,
    context: str,
) -> tuple[float, float, float]:
    if text is None or not text.strip():
        return default
    parts = text.replace(",", " ").split()
    if len(parts) != 3:
        raise Graph2RosError(
            f"Invalid URDF {context}: {field} must have 3 numbers, got {text!r}"
        )
    try:
        values = tuple(float(part) for part in parts)
    except ValueError as exc:
        raise Graph2RosError(
            f"Invalid URDF {context}: {field} must be numeric, got {text!r}"
        ) from exc
    if not all(math.isfinite(value) for value in values):
        raise Graph2RosError(
            f"Invalid URDF {context}: {field} must contain finite numbers, got {text!r}"
        )
    return (values[0], values[1], values[2])


def _parse_float(raw: str, *, field: str, context: str) -> float:
    try:
        value = float(raw)
    except ValueError as exc:
        raise Graph2RosError(
            f"Invalid URDF {context}: {field} must be numeric, got {raw!r}"
        ) from exc
    if not math.isfinite(value):
        raise Graph2RosError(
            f"Invalid URDF {context}: {field} must be finite, got {raw!r}"
        )
    return value


def _required_float_attr(
    element: ET.Element, attr: str, *, context: str, field: str | None = None
) -> float:
    raw = element.attrib.get(attr)
    if raw is None:
        raise Graph2RosError(
            f"Invalid URDF {context}: missing required {field or attr!r} attribute"
        )
    return _parse_float(raw, field=field or attr, context=context)


def _optional_float_attr(element: ET.Element, attr: str, *, context: str) -> float | None:
    raw = element.attrib.get(attr)
    if raw is None or not raw.strip():
        return None
    return _parse_float(raw, field=attr, context=context)


def _format_float(value: float) -> str:
    if value == 0.0:
        return "0.0"
    return repr(value)


def _format_vector(values: tuple[float, float, float]) -> str:
    return ",".join(_format_float(value) for value in values)


def _dot_quote(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")
    return f'"{escaped}"'


def _dot_identifier(value: str) -> str:
    if _DOT_SAFE_ID_RE.match(value) and value.lower() not in _DOT_KEYWORDS:
        return value
    return _dot_quote(value)


def sanitize_graph_name(name: str) -> str:
    """Sanitize a robot name into a valid unquoted DOT graph identifier."""
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", name.strip()) or "robot"
    if not re.match(r"[A-Za-z_]", cleaned[0]):
        cleaned = f"_{cleaned}"
    if cleaned.lower() in _DOT_KEYWORDS:
        cleaned = f"_{cleaned}"
    return cleaned


def _find_xacro_command(xacro_command: str) -> str:
    if Path(xacro_command).is_file():
        return xacro_command
    found = shutil.which(xacro_command)
    if found is None:
        raise Graph2RosError(
            f"xacro executable '{xacro_command}' not found on PATH; install ROS 2 "
            "xacro or pass an expanded .urdf file instead"
        )
    return found


def expand_xacro(path: str | Path, *, xacro_command: str = "xacro") -> str:
    """Expand a ``.xacro`` file using the external ``xacro`` CLI."""
    source = Path(path)
    executable = _find_xacro_command(xacro_command)
    try:
        completed = subprocess.run(
            [executable, str(source)],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        raise Graph2RosError(f"Unable to execute xacro '{executable}': {exc}") from exc
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout).strip()
        if not detail:
            detail = "xacro produced no diagnostic output"
        raise Graph2RosError(
            f"xacro failed for {source} (exit {completed.returncode}):\n{detail}"
        )
    return completed.stdout


def load_urdf_root(
    path: str | Path, *, xacro_command: str = "xacro"
) -> tuple[ET.Element, bool]:
    """Load a URDF XML root element, expanding ``*.xacro`` via subprocess."""
    source = Path(path)
    if not source.is_file():
        raise Graph2RosError(f"URDF input not found: {source}")
    used_xacro = source.name.lower().endswith(".xacro")
    try:
        if used_xacro:
            xml_text = expand_xacro(source, xacro_command=xacro_command)
            root = ET.fromstring(xml_text)
        else:
            root = ET.parse(source).getroot()
    except Graph2RosError:
        raise
    except ET.ParseError as exc:
        raise Graph2RosError(f"Invalid URDF XML in {source}: {exc}") from exc
    except OSError as exc:
        raise Graph2RosError(f"Unable to read URDF input {source}: {exc}") from exc
    if _local_tag(root.tag) != "robot":
        raise Graph2RosError(
            f"Invalid URDF {source}: expected root <robot>, got <{_local_tag(root.tag)}>"
        )
    return root, used_xacro


def _parse_geometry_element(
    geometry: ET.Element, *, context: str
) -> tuple[str, dict[str, str], str | None] | None:
    for shape in geometry:
        tag = _local_tag(shape.tag)
        if tag == "box":
            raw = shape.attrib.get("size")
            if raw is None:
                raise Graph2RosError(f"Invalid URDF {context}: <box> missing size")
            size = _parse_vector(raw, default=(0.0, 0.0, 0.0), field="size", context=context)
            return "box", {"box": _format_vector(size)}, None
        if tag == "cylinder":
            radius = _required_float_attr(shape, "radius", context=context)
            length = _required_float_attr(shape, "length", context=context)
            return (
                "cylinder",
                {"radius": _format_float(radius), "length": _format_float(length)},
                None,
            )
        if tag == "sphere":
            radius = _required_float_attr(shape, "radius", context=context)
            return "sphere", {"radius": _format_float(radius)}, None
        if tag == "mesh":
            filename = shape.attrib.get("filename", "").strip()
            if filename:
                return "none", {}, filename
            return None
    return None


def _parse_link_geometry(
    link_element: ET.Element, *, context: str
) -> tuple[str, dict[str, str], str | None]:
    for tag in ("visual", "collision"):
        for container in _children(link_element, tag):
            geometry = _child(container, "geometry")
            if geometry is None:
                continue
            parsed = _parse_geometry_element(geometry, context=context)
            if parsed is not None:
                return parsed
    return "none", {}, None


def _parse_links(root: ET.Element) -> list[_Link]:
    links: list[_Link] = []
    seen: set[str] = set()
    for link_element in _children(root, "link"):
        name = link_element.attrib.get("name", "").strip()
        if not name:
            raise Graph2RosError("Invalid URDF: <link> element is missing a name")
        if name in seen:
            raise Graph2RosError(f"Invalid URDF: duplicate link '{name}'")
        seen.add(name)
        context = f"link '{name}'"
        mass: float | None = None
        inertial = _child(link_element, "inertial")
        if inertial is not None:
            mass_element = _child(inertial, "mass")
            if mass_element is not None:
                mass = _required_float_attr(mass_element, "value", context=context)
        geometry, geometry_attrs, mesh = _parse_link_geometry(
            link_element, context=context
        )
        links.append(
            _Link(
                name=name,
                mass=mass,
                geometry=geometry,
                geometry_attrs=geometry_attrs,
                mesh=mesh,
            )
        )
    if not links:
        raise Graph2RosError("Invalid URDF: no <link> elements found")
    return links


def _parse_joints(root: ET.Element, link_names: set[str]) -> list[_Joint]:
    joints: list[_Joint] = []
    seen: set[str] = set()
    for joint_element in _children(root, "joint"):
        name = joint_element.attrib.get("name", "").strip()
        if not name:
            raise Graph2RosError("Invalid URDF: <joint> element is missing a name")
        if name in seen:
            raise Graph2RosError(f"Invalid URDF: duplicate joint '{name}'")
        seen.add(name)
        joint_type = joint_element.attrib.get("type", "").strip()
        if not joint_type:
            raise Graph2RosError(f"Invalid URDF joint '{name}': missing type")
        parent_element = _child(joint_element, "parent")
        child_element = _child(joint_element, "child")
        parent = (
            parent_element.attrib.get("link", "").strip()
            if parent_element is not None
            else ""
        )
        child = (
            child_element.attrib.get("link", "").strip()
            if child_element is not None
            else ""
        )
        if not parent or not child:
            raise Graph2RosError(
                f"Invalid URDF joint '{name}': parent and child links are required"
            )
        if parent not in link_names:
            raise Graph2RosError(
                f"Invalid URDF joint '{name}': parent link '{parent}' is not defined"
            )
        if child not in link_names:
            raise Graph2RosError(
                f"Invalid URDF joint '{name}': child link '{child}' is not defined"
            )
        context = f"joint '{name}'"
        xyz = (0.0, 0.0, 0.0)
        rpy = (0.0, 0.0, 0.0)
        origin_element = _child(joint_element, "origin")
        if origin_element is not None:
            xyz = _parse_vector(
                origin_element.attrib.get("xyz"),
                default=xyz,
                field="origin xyz",
                context=context,
            )
            rpy = _parse_vector(
                origin_element.attrib.get("rpy"),
                default=rpy,
                field="origin rpy",
                context=context,
            )
        axis = (1.0, 0.0, 0.0)
        axis_element = _child(joint_element, "axis")
        if axis_element is not None:
            axis = _parse_vector(
                axis_element.attrib.get("xyz"),
                default=axis,
                field="axis xyz",
                context=context,
            )
        lower = upper = effort = velocity = None
        limit_element = _child(joint_element, "limit")
        if limit_element is not None:
            lower = _optional_float_attr(limit_element, "lower", context=context)
            upper = _optional_float_attr(limit_element, "upper", context=context)
            effort = _optional_float_attr(limit_element, "effort", context=context)
            velocity = _optional_float_attr(limit_element, "velocity", context=context)
        damping = friction = None
        dynamics_element = _child(joint_element, "dynamics")
        if dynamics_element is not None:
            damping = _optional_float_attr(dynamics_element, "damping", context=context)
            friction = _optional_float_attr(dynamics_element, "friction", context=context)
        joints.append(
            _Joint(
                name=name,
                joint_type=joint_type,
                parent=parent,
                child=child,
                xyz=xyz,
                rpy=rpy,
                axis=axis,
                lower=lower,
                upper=upper,
                effort=effort,
                velocity=velocity,
                damping=damping,
                friction=friction,
            )
        )
    return joints


def _interface_names(element: ET.Element, tag: str) -> list[str]:
    names: list[str] = []
    for interface in _children(element, tag):
        name = interface.attrib.get("name", "").strip()
        if name and name not in names:
            names.append(name)
    return names


def _merge_unique(target: list[str], extra: list[str]) -> None:
    for item in extra:
        if item not in target:
            target.append(item)


def _parse_ros2_control(root: ET.Element) -> dict[str, _ControlSpec]:
    controls: dict[str, _ControlSpec] = {}
    for block in _children(root, "ros2_control"):
        plugin: str | None = None
        hardware = _child(block, "hardware")
        if hardware is not None:
            plugin_element = _child(hardware, "plugin")
            if plugin_element is not None and plugin_element.text:
                text = plugin_element.text.strip()
                if text:
                    plugin = text
        for joint_element in _children(block, "joint"):
            joint_name = joint_element.attrib.get("name", "").strip()
            if not joint_name:
                continue
            command = _interface_names(joint_element, "command_interface")
            state = _interface_names(joint_element, "state_interface")
            spec = controls.get(joint_name)
            if spec is None:
                spec = _ControlSpec()
                controls[joint_name] = spec
            if spec.plugin is None and plugin is not None:
                spec.plugin = plugin
            assert spec.command_interfaces is not None
            assert spec.state_interfaces is not None
            _merge_unique(spec.command_interfaces, command)
            _merge_unique(spec.state_interfaces, state)
    return controls


def _is_arm_like(joints: list[_Joint], controls: dict[str, _ControlSpec]) -> bool:
    count = 0
    for joint in joints:
        if joint.joint_type != "revolute":
            continue
        spec = controls.get(joint.name)
        if spec is None or spec.command_interfaces is None:
            continue
        if any(name.lower() == "position" for name in spec.command_interfaces):
            count += 1
    return count >= 3


def _cluster_for(
    name: str,
    *,
    is_root: bool,
    controlled: bool,
) -> str:
    lowered = name.lower()
    if any(token in lowered for token in _SENSOR_TOKENS):
        return "sensors"
    if controlled:
        return "actuators"
    if is_root or any(token in lowered for token in _BODY_TOKENS):
        return "body"
    return "frames"


def _wheel_rep103_mismatch(name: str, xyz: tuple[float, float, float]) -> bool:
    lowered = name.lower()
    if "wheel" not in lowered:
        return False
    if "left" in lowered:
        return xyz[1] < -1e-9
    if "right" in lowered:
        return xyz[1] > 1e-9
    return False


def _node_block(
    link: _Link,
    *,
    joint: _Joint | None,
    is_root: bool,
    control: _ControlSpec | None,
) -> list[str]:
    attrs: list[tuple[str, str]] = [
        ("label", _dot_quote(link.name)),
    ]
    if control is not None:
        attrs.append(("kind", _dot_quote("motor")))
    else:
        attrs.append(("kind", _dot_quote("link")))
    if joint is not None:
        attrs.extend(
            [
                ("parent", _dot_quote(joint.parent)),
                ("frame", _dot_quote(link.name)),
                ("joint_name", _dot_quote(joint.name)),
                ("xyz", _dot_quote(_format_vector(joint.xyz))),
                ("rpy", _dot_quote(_format_vector(joint.rpy))),
                ("axis", _dot_quote(_format_vector(joint.axis))),
                ("joint_type", _dot_quote(joint.joint_type)),
            ]
        )
    else:
        attrs.append(("frame", _dot_quote(link.name)))
    attrs.append(("geometry", _dot_quote(link.geometry)))
    for key in ("box", "radius", "length"):
        if key in link.geometry_attrs:
            attrs.append((key, _dot_quote(link.geometry_attrs[key])))
    if link.mesh is not None:
        attrs.append(("mesh", _dot_quote(link.mesh)))
    if link.mass is not None:
        attrs.append(("mass", _dot_quote(_format_float(link.mass))))
    if joint is not None:
        for limit_key, limit_value in (
            ("lower", joint.lower),
            ("upper", joint.upper),
            ("effort", joint.effort),
            ("velocity", joint.velocity),
            ("damping", joint.damping),
            ("friction", joint.friction),
        ):
            if limit_value is not None:
                attrs.append((limit_key, _dot_quote(_format_float(limit_value))))
        if _wheel_rep103_mismatch(link.name, joint.xyz):
            attrs.append(("allow_rep103_mismatch", _dot_quote("true")))
    if control is not None:
        if control.plugin:
            attrs.append(("hardware_plugin", _dot_quote(control.plugin)))
        if control.command_interfaces:
            attrs.append(
                ("command_interfaces", _dot_quote(",".join(control.command_interfaces)))
            )
        if control.state_interfaces:
            attrs.append(
                ("state_interfaces", _dot_quote(",".join(control.state_interfaces)))
            )
    node_id = _dot_identifier(link.name)
    lines = [f"    {node_id} ["]
    for index, (attr_key, attr_value) in enumerate(attrs):
        comma = "," if index < len(attrs) - 1 else ""
        lines.append(f"      {attr_key}={attr_value}{comma}")
    lines.append("    ];")
    return lines


def _build_document(
    root: ET.Element,
    *,
    name: str | None = None,
    rankdir: str | None = None,
    source_name: str | None = None,
) -> _Document:
    links = _parse_links(root)
    link_map = {link.name: link for link in links}
    joints = _parse_joints(root, set(link_map))
    controls = _parse_ros2_control(root)
    joint_by_child: dict[str, _Joint] = {}
    for joint in joints:
        if joint.child in joint_by_child:
            raise Graph2RosError(
                f"Invalid URDF: link '{joint.child}' is the child of multiple joints"
            )
        joint_by_child[joint.child] = joint
    parents = {joint.parent for joint in joints}
    arm_like = _is_arm_like(joints, controls)

    raw_name = name if name is not None else root.attrib.get("name", "")
    robot_name = sanitize_graph_name(raw_name or "robot")
    if rankdir is None:
        chosen_rankdir = "TB" if arm_like else "LR"
    else:
        chosen_rankdir = rankdir.strip().upper()
        if chosen_rankdir not in {"LR", "TB"}:
            raise Graph2RosError(
                f"Invalid rankdir '{rankdir}': expected 'LR' or 'TB'"
            )

    grouped: dict[str, list[_Link]] = {key: [] for key in _CLUSTER_ORDER}
    for link_item in links:
        link_joint = joint_by_child.get(link_item.name)
        link_control = controls.get(link_joint.name) if link_joint is not None else None
        link_is_root = link_item.name not in parents
        group = _cluster_for(
            link_item.name,
            is_root=link_is_root,
            controlled=link_control is not None,
        )
        grouped[group].append(link_item)

    lines: list[str] = [
        "// Generated by graph2ros import-urdf. Do not edit by hand.",
    ]
    if source_name:
        lines.append(f"// Source: {source_name}")
    if any(link.mesh is not None for link in links):
        lines.append(
            '// Mesh geometries are preserved as mesh="..." attributes '
            'with geometry="none".'
        )
    if arm_like:
        lines.append(
            "// Arm-like chain (>=3 revolute position-controlled joints): "
            "rankdir=TB with position command and position+velocity state interfaces."
        )
    lines.extend(
        [
            f"digraph {robot_name} {{",
            '  graph [bgcolor="white", rankdir='
            + chosen_rankdir
            + ', pad="0.2", nodesep="0.35", ranksep="0.45", '
            'fontname="Helvetica"];',
            '  node  [shape=box, style="rounded,filled", fontname="Helvetica", '
            'fontsize=12, fontcolor="#111827", color="#4b5563", '
            'fillcolor="#f8fafc", penwidth=1.2];',
            '  edge  [fontname="Helvetica", fontsize=10, fontcolor="#1f2937", '
            'color="#374151", penwidth=1.2, arrowsize=0.7];',
        ]
    )

    for group in _CLUSTER_ORDER:
        members = grouped[group]
        if not members:
            continue
        border, fontcolor = _CLUSTER_COLORS[group]
        lines.extend(
            [
                "",
                f"  subgraph cluster_{group} {{",
                f'    label="{_CLUSTER_LABELS[group]}";',
                '    style="rounded,dashed";',
                f'    color="{border}";',
                f'    fontcolor="{fontcolor}";',
                '    fontname="Helvetica";',
            ]
        )
        for member in members:
            member_joint = joint_by_child.get(member.name)
            member_control = (
                controls.get(member_joint.name) if member_joint is not None else None
            )
            member_is_root = member.name not in parents
            lines.append("")
            lines.extend(
                _node_block(
                    member,
                    joint=member_joint,
                    is_root=member_is_root,
                    control=member_control,
                )
            )
        lines.append("  }")

    if joints:
        lines.extend(["", "  // Kinematic / TF tree (visual only; not DDS routing)"])
        for joint in joints:
            lines.append(
                f"  {_dot_identifier(joint.parent)} -> {_dot_identifier(joint.child)} "
                '[kind="kinematic", style="dashed", color="#94a3b8", arrowhead=none];'
            )
    lines.append("}")
    lines.append("")
    return _Document(
        text="\n".join(lines),
        robot_name=robot_name,
        rankdir=chosen_rankdir,
        link_count=len(links),
        joint_count=len(joints),
    )


def urdf_to_dot(
    root: ET.Element,
    *,
    name: str | None = None,
    rankdir: str | None = None,
    source_name: str | None = None,
) -> str:
    """Return DOT text for an already parsed URDF ``<robot>`` root."""
    return _build_document(
        root,
        name=name,
        rankdir=rankdir,
        source_name=source_name,
    ).text


def import_urdf(
    input_path: str | Path,
    output_path: str | Path,
    *,
    name: str | None = None,
    rankdir: str | None = None,
    xacro_command: str = "xacro",
) -> ImportResult:
    """Import a ``.urdf`` or ``.urdf.xacro`` file and write a DOT graph."""
    source = Path(input_path)
    root, used_xacro = load_urdf_root(source, xacro_command=xacro_command)
    document = _build_document(
        root,
        name=name,
        rankdir=rankdir,
        source_name=source.name,
    )
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(document.text, encoding="utf-8")
    return ImportResult(
        output_path=destination,
        robot_name=document.robot_name,
        link_count=document.link_count,
        joint_count=document.joint_count,
        rankdir=document.rankdir,
        used_xacro=used_xacro,
    )

