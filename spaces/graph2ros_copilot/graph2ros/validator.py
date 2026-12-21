"""Semantic validation for graph2ros RobotGraphIR documents."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

from .catalog import DeviceCatalog, load_catalog
from .errors import ValidationError
from .ir import EdgeIR, NodeIR, RobotGraphIR

Severity = Literal["error", "warning"]


@dataclass(frozen=True)
class ValidationIssue:
    """A single validation finding."""

    code: str
    message: str
    severity: Severity = "error"
    node: str | None = None
    edge: str | None = None

    def __str__(self) -> str:
        location = ""
        if self.edge:
            location = f" [edge {self.edge}]"
        elif self.node:
            location = f" [node {self.node}]"
        return f"{self.severity}: {self.code}: {self.message}{location}"


@dataclass
class ValidationReport:
    """Collection of validation issues with convenience accessors."""

    issues: list[ValidationIssue] = field(default_factory=list)

    @property
    def errors(self) -> list[ValidationIssue]:
        return [issue for issue in self.issues if issue.severity == "error"]

    @property
    def warnings(self) -> list[ValidationIssue]:
        return [issue for issue in self.issues if issue.severity == "warning"]

    @property
    def valid(self) -> bool:
        return not self.errors

    @property
    def ok(self) -> bool:
        return self.valid

    @property
    def is_valid(self) -> bool:
        return self.valid

    def add(
        self,
        code: str,
        message: str,
        *,
        severity: Severity = "error",
        node: str | None = None,
        edge: str | None = None,
    ) -> None:
        self.issues.append(
            ValidationIssue(
                code=code,
                message=message,
                severity=severity,
                node=node,
                edge=edge,
            )
        )

    def raise_if_invalid(self, *, context: str = "validation") -> None:
        """Raise :class:`ValidationError` when any error issue is present."""
        if self.valid:
            return
        details = "\n".join(str(issue) for issue in self.errors)
        raise ValidationError(f"{context} failed with {len(self.errors)} error(s):\n{details}")

    def format(self) -> str:
        if not self.issues:
            return "valid"
        return "\n".join(str(issue) for issue in self.issues)


def parse_spatial(value: Any, *, field_name: str = "vector") -> tuple[float, float, float]:
    """Parse a spatial vector from a 3-tuple/list or comma/space-separated string.

    Raises:
        ValueError: if the value does not contain exactly three finite numbers.
    """
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise ValueError(f"{field_name} must contain 3 floats, got empty string")
        parts = (
            [part.strip() for part in stripped.split(",")]
            if "," in stripped
            else stripped.split()
        )
        if len(parts) != 3:
            raise ValueError(
                f"{field_name} must contain exactly 3 floats, got {value!r}"
            )
        raw_items: list[Any] = parts
    elif isinstance(value, (tuple, list)):
        if len(value) != 3:
            raise ValueError(
                f"{field_name} must contain exactly 3 floats, got {value!r}"
            )
        raw_items = list(value)
    else:
        raise ValueError(f"{field_name} must contain exactly 3 floats, got {value!r}")

    numbers: list[float] = []
    for item in raw_items:
        if isinstance(item, bool):
            raise ValueError(f"{field_name} must contain numeric values, got {value!r}")
        try:
            number = float(item)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{field_name} must contain exactly 3 floats, got {value!r}"
            ) from exc
        if not math.isfinite(number):
            raise ValueError(f"{field_name} must contain finite floats, got {value!r}")
        numbers.append(number)
    return (numbers[0], numbers[1], numbers[2])


def _check_spatial(
    report: ValidationReport,
    node: NodeIR,
    field_name: str,
    value: Any,
    *,
    optional: bool = False,
) -> None:
    if value is None:
        if optional:
            return
        report.add(
            "invalid_spatial",
            f"Node '{node.name}' field '{field_name}' is missing a 3-float vector",
            node=node.name,
        )
        return
    try:
        parse_spatial(value, field_name=field_name)
    except ValueError as exc:
        report.add(
            "invalid_spatial",
            f"Node '{node.name}' has invalid {field_name}: {exc}",
            node=node.name,
        )


def _qos_profiles_compatible(publisher: dict[str, Any], subscriber: dict[str, Any]) -> bool:
    """Check ROS 2 publisher/subscriber QoS compatibility.

    Best-effort publishers cannot satisfy reliable subscribers, and volatile
    publishers cannot satisfy transient-local subscribers.
    """
    pub_reliability = str(publisher.get("reliability", "reliable")).lower()
    sub_reliability = str(subscriber.get("reliability", "reliable")).lower()
    if pub_reliability == "best_effort" and sub_reliability == "reliable":
        return False

    pub_durability = str(publisher.get("durability", "volatile")).lower()
    sub_durability = str(subscriber.get("durability", "volatile")).lower()
    return not (pub_durability == "volatile" and sub_durability.startswith("transient"))


def _check_parent_graph(report: ValidationReport, graph: RobotGraphIR) -> None:
    node_map = graph.node_map
    for node in graph.nodes:
        if node.parent is None:
            continue
        if node.parent == node.name:
            report.add(
                "self_parent",
                f"Node '{node.name}' cannot be its own kinematic parent",
                node=node.name,
            )
        elif node.parent not in node_map:
            report.add(
                "missing_parent",
                f"Node '{node.name}' references missing parent '{node.parent}'",
                node=node.name,
            )

    # Detect cycles in kinematic parent chains.
    reported_cycles: set[frozenset[str]] = set()
    for node in graph.nodes:
        path: list[str] = []
        seen: set[str] = set()
        current: str | None = node.name
        while current is not None and current in node_map:
            if current in seen:
                cycle = frozenset(path[path.index(current) :])
                if cycle not in reported_cycles:
                    reported_cycles.add(cycle)
                    cycle_text = " -> ".join(path[path.index(current) :] + [current])
                    report.add(
                        "parent_cycle",
                        f"Kinematic parent cycle detected: {cycle_text}",
                        node=node.name,
                    )
                break
            seen.add(current)
            path.append(current)
            current = node_map[current].parent


def _check_spatial_values(report: ValidationReport, graph: RobotGraphIR) -> None:
    for node in graph.nodes:
        _check_spatial(report, node, "xyz", node.xyz)
        _check_spatial(report, node, "rpy", node.rpy)
        _check_spatial(report, node, "axis", node.axis)
        if node.box is not None:
            _check_spatial(report, node, "box", node.box, optional=True)
        if node.urdf is not None:
            if node.urdf.size is not None:
                _check_spatial(report, node, "urdf.size", node.urdf.size, optional=True)
            if node.urdf.axis is not None:
                _check_spatial(report, node, "urdf.axis", node.urdf.axis, optional=True)
            for field_name in (
                "effort",
                "velocity",
                "lower",
                "upper",
                "damping",
                "friction",
                "radius",
                "length",
                "mass",
            ):
                raw = getattr(node.urdf, field_name)
                if raw is None:
                    continue
                try:
                    number = float(raw)
                except (TypeError, ValueError):
                    report.add(
                        "invalid_number",
                        f"Node '{node.name}' has invalid urdf.{field_name}: {raw!r}",
                        node=node.name,
                    )
                    continue
                if not math.isfinite(number):
                    report.add(
                        "invalid_number",
                        f"Node '{node.name}' has non-finite urdf.{field_name}: {raw!r}",
                        node=node.name,
                    )


def _check_unknown_kinds(
    report: ValidationReport,
    graph: RobotGraphIR,
    catalog: DeviceCatalog,
    *,
    allow_unknown_kinds: bool,
) -> None:
    known_kinds = set(catalog.kinds)
    for node in graph.nodes:
        if not node.kind:
            report.add(
                "missing_kind",
                f"Node '{node.name}' has no 'kind' attribute",
                node=node.name,
            )
        elif node.kind not in known_kinds and not allow_unknown_kinds:
            report.add(
                "unknown_kind",
                f"Node '{node.name}' uses unknown kind '{node.kind}' "
                f"(known kinds: {', '.join(sorted(known_kinds))})",
                node=node.name,
            )


def _check_frames(report: ValidationReport, graph: RobotGraphIR) -> None:
    frames: dict[str, list[str]] = {}
    for node in graph.nodes:
        # Compute-node ``frame`` parameters may legitimately reference a TF
        # frame owned by a physical link; only physical nodes publish TF.
        if node.frame_id and node.is_physical:
            frames.setdefault(node.frame_id, []).append(node.name)
    for frame_id, names in frames.items():
        if len(names) > 1:
            report.add(
                "duplicate_frame",
                f"TF frame_id '{frame_id}' is used by multiple nodes: {', '.join(names)}",
                node=names[0],
            )


def _check_qos_names(report: ValidationReport, graph: RobotGraphIR) -> None:
    profiles = set(graph.qos_profiles)
    for node in graph.nodes:
        for port in node.ports:
            if port.qos is not None and port.qos not in profiles:
                report.add(
                    "unknown_qos",
                    f"Port '{node.name}.{port.name}' references unknown QoS profile "
                    f"'{port.qos}'",
                    node=node.name,
                )
    for edge in graph.edges:
        if edge.kind == "topic" and edge.qos is not None and edge.qos not in profiles:
            report.add(
                "unknown_qos",
                f"Edge '{edge.source} -> {edge.target}' references unknown QoS profile "
                f"'{edge.qos}'",
                edge=f"{edge.source}->{edge.target}",
            )


def _find_declared_port(
    node: NodeIR | None, name: str | None, direction: str
) -> Any:
    if node is None or name is None:
        return None
    port = node.get_port(name, direction)
    if port is not None:
        return port
    # Some ports are bidirectional/declared without exact direction match.
    return node.get_port(name)


def _check_topic_edge(
    report: ValidationReport,
    graph: RobotGraphIR,
    edge: EdgeIR,
) -> None:
    edge_label = f"{edge.source}->{edge.target}"
    node_map = graph.node_map
    source_node = node_map.get(edge.source)
    target_node = node_map.get(edge.target)
    if source_node is None:
        report.add(
            "unknown_endpoint",
            f"Edge source node '{edge.source}' does not exist",
            edge=edge_label,
        )
    if target_node is None:
        report.add(
            "unknown_endpoint",
            f"Edge target node '{edge.target}' does not exist",
            edge=edge_label,
        )

    source_lookup_name = edge.source_port or edge.port
    target_lookup_name = edge.target_port or edge.port
    source_port = _find_declared_port(source_node, source_lookup_name, "output")
    target_port = _find_declared_port(target_node, target_lookup_name, "input")

    # msg_type mismatches between declared ports and the edge override.
    if (
        source_port is not None
        and source_port.msg_type
        and edge.msg_type
        and source_port.msg_type != edge.msg_type
    ):
        report.add(
            "msg_type_mismatch",
            f"Edge msg_type '{edge.msg_type}' does not match source port "
            f"{edge.source}.{source_port.name} msg_type '{source_port.msg_type}'",
            edge=edge_label,
        )
    if (
        target_port is not None
        and target_port.msg_type
        and edge.msg_type
        and target_port.msg_type != edge.msg_type
    ):
        report.add(
            "msg_type_mismatch",
            f"Edge msg_type '{edge.msg_type}' does not match target port "
            f"{edge.target}.{target_port.name} msg_type '{target_port.msg_type}'",
            edge=edge_label,
        )
    if (
        source_port is not None
        and target_port is not None
        and source_port.msg_type
        and target_port.msg_type
        and source_port.msg_type != target_port.msg_type
    ):
        report.add(
            "msg_type_mismatch",
            f"Source port msg_type '{source_port.msg_type}' does not match target port "
            f"msg_type '{target_port.msg_type}'",
            edge=edge_label,
        )

    # QoS compatibility checks (publisher -> subscriber).
    if source_port is not None and source_port.qos and edge.qos and source_port.qos != edge.qos:
        pub_profile = graph.qos_profiles.get(source_port.qos)
        sub_profile = graph.qos_profiles.get(edge.qos)
        if (
            pub_profile is not None
            and sub_profile is not None
            and not _qos_profiles_compatible(pub_profile.model_dump(), sub_profile.model_dump())
        ):
            report.add(
                "qos_incompatible",
                f"Edge QoS '{edge.qos}' is incompatible with publisher QoS "
                f"'{source_port.qos}' on {edge.source}.{source_port.name}",
                edge=edge_label,
            )
    if (
        source_port is not None
        and target_port is not None
        and source_port.qos
        and target_port.qos
        and source_port.qos != target_port.qos
    ):
        pub_profile = graph.qos_profiles.get(source_port.qos)
        sub_profile = graph.qos_profiles.get(target_port.qos)
        if (
            pub_profile is not None
            and sub_profile is not None
            and not _qos_profiles_compatible(pub_profile.model_dump(), sub_profile.model_dump())
        ):
            report.add(
                "qos_incompatible",
                f"Target port QoS '{target_port.qos}' is incompatible with publisher "
                f"QoS '{source_port.qos}'",
                edge=edge_label,
            )


def _check_control_edge(
    report: ValidationReport,
    graph: RobotGraphIR,
    edge: EdgeIR,
) -> None:
    edge_label = f"{edge.source}->{edge.target}"
    target_node = graph.node_map.get(edge.target)
    if target_node is None:
        report.add(
            "unknown_endpoint",
            f"Edge target node '{edge.target}' does not exist",
            edge=edge_label,
        )
        return
    port_name = edge.target_port or edge.port
    match = None
    if port_name is not None:
        match = target_node.get_port(port_name, "input")
    elif edge.interface is not None:
        for port in target_node.input_ports:
            if port.interface == edge.interface or port.name == edge.interface:
                match = port
                break
    if match is None or match.kind != "control":
        report.add(
            "invalid_control_interface",
            f"Control edge targets unknown ros2_control input interface "
            f"'{port_name or edge.interface}' on node '{edge.target}'",
            edge=edge_label,
        )


def _check_kinematic_edge(
    report: ValidationReport,
    graph: RobotGraphIR,
    edge: EdgeIR,
) -> None:
    """Validate only endpoint existence for visual-only kinematic edges."""
    edge_label = f"{edge.source}->{edge.target}"
    node_map = graph.node_map
    if edge.source not in node_map:
        report.add(
            "unknown_endpoint",
            f"Edge source node '{edge.source}' does not exist",
            edge=edge_label,
        )
    if edge.target not in node_map:
        report.add(
            "unknown_endpoint",
            f"Edge target node '{edge.target}' does not exist",
            edge=edge_label,
        )


def _as_bool(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes", "on"}:
            return True
        if lowered in {"false", "0", "no", "off"}:
            return False
    return None


def _node_param(node: NodeIR, key: str) -> Any:
    if key in node.params:
        return node.params[key]
    if key in node.props:
        return node.props[key]
    return None


def _controller_type(node: NodeIR) -> str:
    raw = node.params.get("controller_type", node.props.get("controller_type"))
    return str(raw) if raw is not None else ""


def _is_diff_drive_controller(node: NodeIR) -> bool:
    return "diff_drive_controller" in _controller_type(node).lower()


def _is_turtlebot3_node(node: NodeIR) -> bool:
    return (
        node.name.lower() == "turtlebot3_node"
        or (node.pkg or "").lower() == "turtlebot3_node"
        or (node.executable or "").lower() == "turtlebot3_ros"
    )


def _is_nav2_controller(node: NodeIR) -> bool:
    name = node.name.lower()
    package = (node.pkg or "").lower()
    executable = (node.executable or "").lower()
    return (
        name in {"nav2_controller", "controller_server"}
        or package == "nav2_controller"
        or (executable == "controller_server" and "nav2" in (name + package))
    )


def _is_slam_toolbox(node: NodeIR) -> bool:
    return (
        "slam_toolbox" in node.name.lower()
        or (node.pkg or "").lower() == "slam_toolbox"
        or "slam_toolbox" in (node.executable or "").lower()
    )


def _is_amcl(node: NodeIR) -> bool:
    return (
        "amcl" in node.name.lower()
        or (node.pkg or "").lower() == "nav2_amcl"
        or (node.executable or "").lower() == "amcl"
    )


def _is_ekf_node(node: NodeIR) -> bool:
    return (
        "ekf" in node.name.lower()
        or "ekf" in (node.executable or "").lower()
        or (node.pkg or "").lower() == "robot_localization"
    )


def _check_tf_authorities(report: ValidationReport, graph: RobotGraphIR) -> None:
    slam_nodes = [node for node in graph.nodes if _is_slam_toolbox(node)]
    amcl_nodes = [node for node in graph.nodes if _is_amcl(node)]
    if slam_nodes and amcl_nodes:
        report.add(
            "tf_conflict",
            "slam_toolbox and amcl both broadcast the map -> odom transform; "
            "run mapping (slam_toolbox) or localization (amcl) mode, not both",
            node=slam_nodes[0].name,
        )

    ekf_nodes = [node for node in graph.nodes if _is_ekf_node(node)]
    if not ekf_nodes:
        return
    ekf_names = ", ".join(node.name for node in ekf_nodes)
    for node in graph.nodes:
        if not _is_diff_drive_controller(node):
            continue
        raw_flag = _node_param(node, "enable_odom_tf")
        enabled = True if raw_flag is None else _as_bool(raw_flag)
        if enabled is not False:
            report.add(
                "tf_conflict",
                f"diff_drive_controller node '{node.name}' publishes odom -> base_link "
                f"(enable_odom_tf is not false) while EKF node(s) {ekf_names} also "
                "publish odom -> base_link; set enable_odom_tf=\"false\"",
                node=node.name,
            )


def _stamped_cmd_vel_flag(node: NodeIR) -> str | None:
    if _is_diff_drive_controller(node):
        return "use_stamped_vel"
    if _is_turtlebot3_node(node) or _is_nav2_controller(node):
        return "enable_stamped_cmd_vel"
    return None


def _check_cmd_vel_stamping(report: ValidationReport, graph: RobotGraphIR) -> None:
    for edge in graph.edges:
        if edge.kind != "topic" or not edge.msg_type:
            continue
        msg_name = edge.msg_type.rsplit("/", 1)[-1].strip()
        if msg_name not in {"Twist", "TwistStamped"}:
            continue
        target = graph.node_map.get(edge.target)
        if target is None:
            continue
        flag_name = _stamped_cmd_vel_flag(target)
        if flag_name is None:
            continue
        raw_flag = _node_param(target, flag_name)
        flag = _as_bool(raw_flag)
        expects_stamped = msg_name == "TwistStamped"
        edge_label = f"{edge.source}->{edge.target}"
        if flag is None:
            report.add(
                "cmd_vel_stamp_mismatch",
                f"Edge publishes {edge.msg_type} to '{target.name}' but "
                f"{flag_name} is not set; set {flag_name}=\""
                f"{str(expects_stamped).lower()}\" to match the message type",
                severity="warning",
                edge=edge_label,
            )
        elif flag != expects_stamped:
            report.add(
                "cmd_vel_stamp_mismatch",
                f"Edge publishes {edge.msg_type} to '{target.name}' but "
                f"{flag_name}=\"{str(flag).lower()}\"; set "
                f"{flag_name}=\"{str(expects_stamped).lower()}\"",
                edge=edge_label,
            )


def _check_edge_port_names(report: ValidationReport, graph: RobotGraphIR) -> None:
    for edge in graph.edges:
        if edge.kind == "kinematic":
            continue
        if edge.port is not None and edge.port.startswith("/"):
            report.add(
                "invalid_port",
                f"Edge port '{edge.port}' starts with '/'; use a logical source port "
                "name and put subscriber remaps in 'target_port' or 'remap'",
                edge=f"{edge.source}->{edge.target}",
            )


def _check_geometry_attributes(report: ValidationReport, graph: RobotGraphIR) -> None:
    for node in graph.nodes:
        urdf = node.urdf
        if urdf is None or (urdf.geometry or "").lower() != "cylinder":
            continue
        width = urdf.props.get("width_attr")
        if width is None:
            width = node.props.get("width")
        length_explicit = urdf.props.get("length_attr") is not None
        if width is not None and not length_explicit:
            report.add(
                "geometry_attr_typo",
                f"Cylinder node '{node.name}' specifies 'width' without 'length'; "
                "use length=... (Graphviz reserves width/height for node layout)",
                severity="warning",
                node=node.name,
            )


def _check_rep103_wheels(report: ValidationReport, graph: RobotGraphIR) -> None:
    for node in graph.nodes:
        lowered = node.name.lower()
        if "wheel" not in lowered:
            continue
        if "left" in lowered:
            side = "left"
            expect_positive = True
        elif "right" in lowered:
            side = "right"
            expect_positive = False
        else:
            continue
        if _as_bool(_node_param(node, "allow_rep103_mismatch")) is True:
            continue
        try:
            _, y, _ = parse_spatial(node.xyz, field_name="xyz")
        except ValueError:
            continue
        if (expect_positive and y < -1e-9) or (not expect_positive and y > 1e-9):
            report.add(
                "rep103_wheel_side_mismatch",
                f"{side.capitalize()} wheel node '{node.name}' has y={y:g}; "
                "REP-103 defines +Y as left. Set allow_rep103_mismatch=\"true\" "
                "only when intentionally mirroring an upstream description.",
                severity="warning",
                node=node.name,
            )


def validate_graph(
    graph: RobotGraphIR,
    *,
    catalog: DeviceCatalog | None = None,
    allow_unknown_kinds: bool = False,
) -> ValidationReport:
    """Validate a Graph IR document and return a :class:`ValidationReport`."""
    resolved_catalog = catalog if catalog is not None else load_catalog()
    report = ValidationReport()

    _check_unknown_kinds(
        report,
        graph,
        resolved_catalog,
        allow_unknown_kinds=allow_unknown_kinds,
    )

    seen_names: set[str] = set()
    for node in graph.nodes:
        if node.name in seen_names:
            report.add(
                "duplicate_node",
                f"Node '{node.name}' is defined more than once",
                node=node.name,
            )
        seen_names.add(node.name)

    _check_frames(report, graph)
    _check_parent_graph(report, graph)
    _check_spatial_values(report, graph)
    _check_qos_names(report, graph)
    _check_tf_authorities(report, graph)
    _check_cmd_vel_stamping(report, graph)
    _check_edge_port_names(report, graph)
    _check_geometry_attributes(report, graph)
    _check_rep103_wheels(report, graph)

    for edge in graph.edges:
        if edge.kind == "control":
            _check_control_edge(report, graph, edge)
        elif edge.kind == "kinematic":
            _check_kinematic_edge(report, graph, edge)
        else:
            _check_topic_edge(report, graph, edge)

    return report


# Short alias used by some callers and tests.
validate = validate_graph


def validate_or_raise(
    graph: RobotGraphIR,
    *,
    catalog: DeviceCatalog | None = None,
    allow_unknown_kinds: bool = False,
    context: str = "Robot graph validation",
) -> RobotGraphIR:
    """Validate ``graph`` and raise :class:`ValidationError` on failure."""
    report = validate_graph(
        graph,
        catalog=catalog,
        allow_unknown_kinds=allow_unknown_kinds,
    )
    report.raise_if_invalid(context=context)
    return graph
