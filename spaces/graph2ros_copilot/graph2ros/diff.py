"""Pure-Python deterministic diffing of two RobotGraphIR snapshots.

The output is a typed :class:`ReconcilePlan` containing ordered actions that a
runtime reconciler can execute. Ordering is deterministic and phases are:

1. ``RewireTopic`` disconnects
2. ``UnloadNode``
3. ``LoadNode``
4. ``UpdateParams``
5. ``RestartNode``
6. ``SwitchController``
7. ``RewireTopic`` connects/replacements
8. ``UpdateTF``
9. ``UpdateRobotDescription``

Within each phase actions are sorted by a stable key.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .ir import EdgeIR, NodeIR, RobotGraphIR, SpatialField

# ---------------------------------------------------------------------------
# Action models
# ---------------------------------------------------------------------------


class _ActionBase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: str

    @property
    def action(self) -> str:
        """Alias for the action's ``type`` discriminator."""
        return self.type

    @property
    def action_type(self) -> str:
        return self.type


class LoadNode(_ActionBase):
    """Load a new node/component into the runtime."""

    type: Literal["LoadNode"] = "LoadNode"
    node: str
    kind: str = ""
    package: str | None = None
    executable: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    managed: bool = False
    node_definition: NodeIR | None = None

    @property
    def name(self) -> str:
        return self.node


class UnloadNode(_ActionBase):
    """Unload an existing node/component from the runtime."""

    type: Literal["UnloadNode"] = "UnloadNode"
    node: str
    kind: str = ""
    managed: bool = False
    node_definition: NodeIR | None = None

    @property
    def name(self) -> str:
        return self.node


class UpdateParams(_ActionBase):
    """Update parameters on a managed node in place."""

    type: Literal["UpdateParams"] = "UpdateParams"
    node: str
    params: dict[str, Any] = Field(default_factory=dict)
    previous: dict[str, Any] = Field(default_factory=dict)
    removed_params: list[str] = Field(default_factory=list)

    @property
    def name(self) -> str:
        return self.node


class RestartNode(_ActionBase):
    """Restart an unmanaged node when live parameter updates are unavailable."""

    type: Literal["RestartNode"] = "RestartNode"
    node: str
    reason: str = ""
    params: dict[str, Any] = Field(default_factory=dict)
    previous: dict[str, Any] = Field(default_factory=dict)

    @property
    def name(self) -> str:
        return self.node


class RewireTopic(_ActionBase):
    """Connect, disconnect, or replace a logical topic/control wiring edge."""

    type: Literal["RewireTopic"] = "RewireTopic"
    source: str
    target: str
    operation: Literal["connect", "disconnect", "replace"] = "connect"
    kind: Literal["topic", "control"] = "topic"
    topic: str | None = None
    port: str | None = None
    source_port: str | None = None
    target_port: str | None = None
    msg_type: str | None = None
    qos: str | None = None
    interface: str | None = None
    old_topic: str | None = None
    old_msg_type: str | None = None
    old_qos: str | None = None
    old_source_port: str | None = None
    old_target_port: str | None = None
    old_interface: str | None = None

    @property
    def edge(self) -> str:
        return f"{self.source}->{self.target}"


class SwitchController(_ActionBase):
    """Load, unload, or reconfigure a ros2_control controller."""

    type: Literal["SwitchController"] = "SwitchController"
    controller: str
    operation: Literal["load", "unload", "update"] = "load"
    controller_type: str | None = None
    node: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    previous: dict[str, Any] = Field(default_factory=dict)


class UpdateTF(_ActionBase):
    """Add, update, or remove a static TF transform."""

    type: Literal["UpdateTF"] = "UpdateTF"
    node: str
    operation: Literal["add", "update", "remove"] = "update"
    frame_id: str | None = None
    parent: str | None = None
    xyz: SpatialField | None = None
    rpy: SpatialField | None = None
    axis: SpatialField | None = None
    old_frame_id: str | None = None
    old_parent: str | None = None
    old_xyz: SpatialField | None = None
    old_rpy: SpatialField | None = None
    old_axis: SpatialField | None = None

    @property
    def name(self) -> str:
        return self.node


class UpdateRobotDescription(_ActionBase):
    """Publish a regenerated ``robot_description`` parameter."""

    type: Literal["UpdateRobotDescription"] = "UpdateRobotDescription"
    reason: str = ""
    robot_name: str | None = None
    changed_nodes: list[str] = Field(default_factory=list)

    @property
    def nodes(self) -> list[str]:
        return self.changed_nodes


Action = Annotated[
    LoadNode
    | UnloadNode
    | UpdateParams
    | RewireTopic
    | SwitchController
    | UpdateTF
    | UpdateRobotDescription
    | RestartNode,
    Field(discriminator="type"),
]


class ReconcilePlan(BaseModel):
    """Ordered, deterministic plan of live reconciliation actions."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1"
    actions: list[Action] = Field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return not self.actions

    @property
    def action_types(self) -> list[str]:
        return [action.type for action in self.actions]

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


_MISSING = object()


def _is_runtime_node(node: NodeIR) -> bool:
    """Whether a node represents a runnable/managed ROS 2 process."""
    return (
        node.pkg is not None
        or node.executable is not None
        or node.kind == "ros_node"
        or node.category == "node"
        or node.managed
    )


def _controller_type(node: NodeIR) -> str | None:
    raw = node.params.get("controller_type", node.props.get("controller_type"))
    if raw is None:
        return None
    return str(raw)


def _controller_name(node: NodeIR, controller_type: str) -> str:
    override = node.params.get("controller_name", node.props.get("controller_name"))
    if override is not None:
        return str(override)
    if "diff_drive_controller" in controller_type or "diff_drive" in node.name:
        return "diff_drive_controller"
    return node.name


def _controller_params(node: NodeIR) -> dict[str, Any]:
    return {
        key: value
        for key, value in node.params.items()
        if key not in {"controller_type", "controller_name"}
    }


def _edge_key(edge: EdgeIR) -> tuple[Any, ...]:
    return (
        edge.source,
        edge.target,
        edge.port,
        edge.kind,
        edge.source_port,
        edge.target_port,
    )


def _edge_sort_key(edge: EdgeIR) -> tuple[str, ...]:
    return (
        edge.source,
        edge.target,
        edge.port or "",
        edge.kind,
        edge.source_port or "",
        edge.target_port or "",
        edge.topic or "",
    )


def _edge_action_fields(edge: EdgeIR) -> dict[str, Any]:
    return {
        "source": edge.source,
        "target": edge.target,
        "kind": edge.kind,
        "topic": edge.topic,
        "port": edge.port,
        "source_port": edge.source_port,
        "target_port": edge.target_port,
        "msg_type": edge.msg_type,
        "qos": edge.qos,
        "interface": edge.interface,
    }


def _edge_old_fields(edge: EdgeIR) -> dict[str, Any]:
    return {
        "old_topic": edge.topic,
        "old_msg_type": edge.msg_type,
        "old_qos": edge.qos,
        "old_source_port": edge.source_port,
        "old_target_port": edge.target_port,
        "old_interface": edge.interface,
    }


def _edge_semantics(edge: EdgeIR) -> tuple[Any, ...]:
    return (
        edge.topic,
        edge.msg_type,
        edge.qos,
        edge.source_port,
        edge.target_port,
        edge.interface,
    )


def _node_urdf_fingerprint(node: NodeIR) -> tuple[Any, ...]:
    return (
        node.kind,
        node.category,
        node.parent,
        node.frame_id,
        node.joint_name,
        node.xyz,
        node.rpy,
        node.axis,
        node.box,
        node.mass,
        node.urdf.model_dump(mode="json") if node.urdf is not None else None,
        node.ros2_control.model_dump(mode="json") if node.ros2_control is not None else None,
    )


def _tf_signature(node: NodeIR) -> tuple[Any, ...] | None:
    if not node.is_physical:
        return None
    return (node.frame_id, node.parent, node.xyz, node.rpy)


def _param_diff(
    current: dict[str, Any], desired: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    changed_new: dict[str, Any] = {}
    changed_old: dict[str, Any] = {}
    removed: list[str] = []
    for key in sorted(set(current) | set(desired)):
        old_value = current.get(key, _MISSING)
        new_value = desired.get(key, _MISSING)
        if old_value == new_value:
            continue
        if new_value is _MISSING:
            removed.append(key)
            changed_old[key] = old_value
        else:
            changed_new[key] = new_value
            if old_value is not _MISSING:
                changed_old[key] = old_value
    return changed_new, changed_old, removed


def _action_phase(action: Action) -> int:
    if isinstance(action, RewireTopic):
        return 0 if action.operation == "disconnect" else 6
    if isinstance(action, UnloadNode):
        return 1
    if isinstance(action, LoadNode):
        return 2
    if isinstance(action, UpdateParams):
        return 3
    if isinstance(action, RestartNode):
        return 4
    if isinstance(action, SwitchController):
        return 5
    if isinstance(action, UpdateTF):
        return 7
    return 8


def _action_sort_key(action: Action) -> tuple[str, ...]:
    if isinstance(action, (LoadNode, UnloadNode, UpdateParams, RestartNode, UpdateTF)):
        return (action.node, action.type)
    if isinstance(action, RewireTopic):
        return (action.source, action.target, action.port or "", action.operation)
    if isinstance(action, SwitchController):
        return (action.controller, action.operation)
    if isinstance(action, UpdateRobotDescription):
        return (action.robot_name or "", action.type)
    return ("", action.type)


# ---------------------------------------------------------------------------
# Diff engine
# ---------------------------------------------------------------------------


def diff_graphs(current: RobotGraphIR, desired: RobotGraphIR) -> ReconcilePlan:
    """Compute a deterministic typed :class:`ReconcilePlan` from current to desired."""
    actions: list[Action] = []

    current_nodes = current.node_map
    desired_nodes = desired.node_map
    current_controller_nodes: set[str] = set()
    desired_controller_nodes: set[str] = set()

    # --- Controller nodes -------------------------------------------------
    current_controllers: dict[str, tuple[NodeIR, str, str]] = {}
    for name, node in current_nodes.items():
        ctype = _controller_type(node)
        if ctype is not None:
            current_controller_nodes.add(name)
            current_controllers[name] = (node, ctype, _controller_name(node, ctype))
    desired_controllers: dict[str, tuple[NodeIR, str, str]] = {}
    for name, node in desired_nodes.items():
        ctype = _controller_type(node)
        if ctype is not None:
            desired_controller_nodes.add(name)
            desired_controllers[name] = (node, ctype, _controller_name(node, ctype))

    for name in sorted(set(current_controllers) | set(desired_controllers)):
        old = current_controllers.get(name)
        new = desired_controllers.get(name)
        if old is None and new is not None:
            node, ctype, cname = new
            actions.append(
                SwitchController(
                    controller=cname,
                    operation="load",
                    controller_type=ctype,
                    node=name,
                    params=_controller_params(node),
                )
            )
        elif old is not None and new is None:
            node, ctype, cname = old
            actions.append(
                SwitchController(
                    controller=cname,
                    operation="unload",
                    controller_type=ctype,
                    node=name,
                    previous=_controller_params(node),
                )
            )
        elif old is not None and new is not None:
            old_node, old_type, old_cname = old
            new_node, new_type, new_cname = new
            old_params = _controller_params(old_node)
            new_params = _controller_params(new_node)
            if (
                old_type != new_type
                or old_cname != new_cname
                or old_params != new_params
            ):
                actions.append(
                    SwitchController(
                        controller=new_cname,
                        operation="update",
                        controller_type=new_type,
                        node=name,
                        params=new_params,
                        previous=old_params,
                    )
                )

    # --- Node lifecycle ---------------------------------------------------
    # Only runtime ROS 2 nodes participate in node load/unload/restart/param
    # actions. Pure structural links and actuators without a driver package
    # are represented in the URDF/TF tree and handled by UpdateTF /
    # UpdateRobotDescription instead.
    normal_current = {
        name: node
        for name, node in current_nodes.items()
        if name not in current_controller_nodes and _is_runtime_node(node)
    }
    normal_desired = {
        name: node
        for name, node in desired_nodes.items()
        if name not in desired_controller_nodes and _is_runtime_node(node)
    }

    for name in sorted(set(normal_current) - set(normal_desired)):
        node = normal_current[name]
        actions.append(
            UnloadNode(
                node=name,
                kind=node.kind,
                managed=node.managed,
                node_definition=node,
            )
        )

    for name in sorted(set(normal_desired) - set(normal_current)):
        node = normal_desired[name]
        actions.append(
            LoadNode(
                node=name,
                kind=node.kind,
                package=node.pkg,
                executable=node.executable,
                params=dict(node.params),
                managed=node.managed,
                node_definition=node,
            )
        )

    for name in sorted(set(normal_current) & set(normal_desired)):
        old_node = normal_current[name]
        new_node = normal_desired[name]
        definition_changed = (
            old_node.kind != new_node.kind
            or old_node.pkg != new_node.pkg
            or old_node.executable != new_node.executable
        )
        if definition_changed:
            if new_node.managed:
                actions.append(
                    UnloadNode(
                        node=name,
                        kind=old_node.kind,
                        managed=old_node.managed,
                        node_definition=old_node,
                    )
                )
                actions.append(
                    LoadNode(
                        node=name,
                        kind=new_node.kind,
                        package=new_node.pkg,
                        executable=new_node.executable,
                        params=dict(new_node.params),
                        managed=new_node.managed,
                        node_definition=new_node,
                    )
                )
            else:
                actions.append(
                    RestartNode(
                        node=name,
                        reason="node definition (kind/pkg/executable) changed",
                        params=dict(new_node.params),
                        previous=dict(old_node.params),
                    )
                )
            continue

        changed_new, changed_old, removed = _param_diff(old_node.params, new_node.params)
        if changed_new or removed:
            if new_node.managed:
                actions.append(
                    UpdateParams(
                        node=name,
                        params=changed_new,
                        previous=changed_old,
                        removed_params=removed,
                    )
                )
            else:
                actions.append(
                    RestartNode(
                        node=name,
                        reason="parameters changed on unmanaged node",
                        params=changed_new,
                        previous=changed_old,
                    )
                )

    # --- Topic/control edge rewiring -------------------------------------
    # Kinematic edges are visual-only structural links. They are preserved in
    # the IR and Graphviz layout but never produce RewireTopic actions.
    current_edges: dict[tuple[Any, ...], EdgeIR] = {
        _edge_key(edge): edge for edge in current.edges if edge.kind != "kinematic"
    }
    desired_edges: dict[tuple[Any, ...], EdgeIR] = {
        _edge_key(edge): edge for edge in desired.edges if edge.kind != "kinematic"
    }

    for key in sorted(set(current_edges) - set(desired_edges), key=lambda k: str(k)):
        edge = current_edges[key]
        actions.append(
            RewireTopic(
                **_edge_action_fields(edge),
                operation="disconnect",
                **_edge_old_fields(edge),
            )
        )

    for key in sorted(set(desired_edges) - set(current_edges), key=lambda k: str(k)):
        edge = desired_edges[key]
        actions.append(
            RewireTopic(**_edge_action_fields(edge), operation="connect")
        )

    for key in sorted(set(current_edges) & set(desired_edges), key=lambda k: str(k)):
        old_edge = current_edges[key]
        new_edge = desired_edges[key]
        if _edge_semantics(old_edge) != _edge_semantics(new_edge):
            actions.append(
                RewireTopic(
                    **_edge_action_fields(new_edge),
                    operation="replace",
                    **_edge_old_fields(old_edge),
                )
            )

    # --- TF and robot_description ----------------------------------------
    for name in sorted(set(current_nodes) | set(desired_nodes)):
        # Controller nodes are never physical TF frames.
        if name in current_controller_nodes or name in desired_controller_nodes:
            continue
        old_tf_node = current_nodes.get(name)
        new_tf_node = desired_nodes.get(name)
        old_sig = _tf_signature(old_tf_node) if old_tf_node is not None else None
        new_sig = _tf_signature(new_tf_node) if new_tf_node is not None else None
        if old_sig is None and new_sig is None:
            continue
        if old_sig is None and new_tf_node is not None:
            actions.append(
                UpdateTF(
                    node=name,
                    operation="add",
                    frame_id=new_tf_node.frame_id,
                    parent=new_tf_node.parent,
                    xyz=new_tf_node.xyz,
                    rpy=new_tf_node.rpy,
                    axis=new_tf_node.axis,
                )
            )
        elif new_sig is None and old_tf_node is not None:
            actions.append(
                UpdateTF(
                    node=name,
                    operation="remove",
                    old_frame_id=old_tf_node.frame_id,
                    old_parent=old_tf_node.parent,
                    old_xyz=old_tf_node.xyz,
                    old_rpy=old_tf_node.rpy,
                    old_axis=old_tf_node.axis,
                )
            )
        elif old_tf_node is not None and new_tf_node is not None and old_sig != new_sig:
            actions.append(
                UpdateTF(
                    node=name,
                    operation="update",
                    frame_id=new_tf_node.frame_id,
                    parent=new_tf_node.parent,
                    xyz=new_tf_node.xyz,
                    rpy=new_tf_node.rpy,
                    axis=new_tf_node.axis,
                    old_frame_id=old_tf_node.frame_id,
                    old_parent=old_tf_node.parent,
                    old_xyz=old_tf_node.xyz,
                    old_rpy=old_tf_node.rpy,
                    old_axis=old_tf_node.axis,
                )
            )

    description_nodes: list[str] = []
    for name in sorted(set(current_nodes) | set(desired_nodes)):
        if name in current_controller_nodes or name in desired_controller_nodes:
            continue
        old_desc_node = current_nodes.get(name)
        new_desc_node = desired_nodes.get(name)
        old_physical = old_desc_node is not None and old_desc_node.is_physical
        new_physical = new_desc_node is not None and new_desc_node.is_physical
        if not old_physical and not new_physical:
            continue
        if (
            old_desc_node is None
            or new_desc_node is None
            or _node_urdf_fingerprint(old_desc_node) != _node_urdf_fingerprint(new_desc_node)
        ):
            description_nodes.append(name)

    name_changed = current.name != desired.name
    if description_nodes or name_changed:
        changed_text = ", ".join(description_nodes) if description_nodes else "robot name"
        actions.append(
            UpdateRobotDescription(
                reason=f"robot_description changed: {changed_text}",
                robot_name=desired.name,
                changed_nodes=description_nodes,
            )
        )

    # Stable phase ordering with deterministic secondary ordering.
    indexed = list(enumerate(actions))
    indexed.sort(key=lambda item: (_action_phase(item[1]), _action_sort_key(item[1]), item[0]))
    ordered = [action for _, action in indexed]
    return ReconcilePlan(actions=ordered)


# Common aliases for callers/tests.
compute_diff = diff_graphs
reconcile_plan = diff_graphs
build_reconcile_plan = diff_graphs
