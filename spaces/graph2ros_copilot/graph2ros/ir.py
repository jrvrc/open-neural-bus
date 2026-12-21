"""Strongly typed Graph IR models for graph2ros.

The Graph IR is the single validated representation exchanged between the DOT
loader/catalog resolver, validator, static generator, diff engine, and runtime
reconciler. ``RobotGraphIR.model_json_schema()`` is exposed by
``graph2ros schema``.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

# A spatial vector is normally a 3-tuple of floats. Strings are accepted in the
# model so the validator can report malformed DOT values cleanly (for example
# ``xyz="1,2"``) instead of failing with an opaque constructor exception.
SpatialField = tuple[float, float, float] | str


class QoSProfileIR(BaseModel):
    """Resolved ROS 2 QoS profile."""

    model_config = ConfigDict(extra="allow")

    reliability: str = "reliable"
    durability: str = "volatile"
    history: str = "keep_last"
    depth: int = 10


class PortIR(BaseModel):
    """A resolved logical port on a node.

    Topic ports represent DDS publishers/subscribers. Control ports represent
    ``ros2_control`` hardware interfaces (for example a motor ``velocity``
    command interface).
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    direction: Literal["input", "output", "bidirectional"] = "output"
    kind: Literal["topic", "control"] = "topic"
    msg_type: str | None = None
    qos: str | None = None
    qos_profile: QoSProfileIR | None = None
    topic: str | None = None
    interface: str | None = None
    unit: str | None = None
    props: dict[str, Any] = Field(default_factory=dict)


class URDFSpec(BaseModel):
    """Resolved URDF description parameters for a physical node."""

    model_config = ConfigDict(extra="forbid")

    joint_type: str = "fixed"
    geometry: str | None = None
    size: SpatialField | None = None
    radius: float | str | None = None
    length: float | str | None = None
    mass: float | str | None = None
    axis: SpatialField | None = None
    effort: float | str | None = None
    velocity: float | str | None = None
    lower: float | str | None = None
    upper: float | str | None = None
    damping: float | str | None = None
    friction: float | str | None = None
    props: dict[str, Any] = Field(default_factory=dict)


class Ros2ControlSpec(BaseModel):
    """Resolved ``ros2_control`` hardware description for an actuator."""

    model_config = ConfigDict(extra="forbid")

    hardware_plugin: str = "mock_components/GenericSystem"
    command_interfaces: list[str] = Field(default_factory=lambda: ["velocity"])
    state_interfaces: list[str] = Field(default_factory=lambda: ["position", "velocity"])


class NodeIR(BaseModel):
    """A robot part, sensor, actuator, or compute node in the Graph IR."""

    model_config = ConfigDict(extra="forbid")

    name: str
    kind: str
    category: str | None = None
    label: str | None = None
    group: str | None = None
    parent: str | None = None
    frame_id: str | None = None
    joint_name: str | None = None
    xyz: SpatialField = (0.0, 0.0, 0.0)
    rpy: SpatialField = (0.0, 0.0, 0.0)
    axis: SpatialField = (0.0, 0.0, 1.0)
    box: SpatialField | None = None
    mass: float | str | None = None
    pkg: str | None = None
    executable: str | None = None
    managed: bool = False
    interactive: bool = False
    params: dict[str, Any] = Field(default_factory=dict)
    ports: list[PortIR] = Field(default_factory=list)
    urdf: URDFSpec | None = None
    ros2_control: Ros2ControlSpec | None = None
    props: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _accept_dot_aliases(cls, data: Any) -> Any:
        """Accept DOT-style ``frame`` and ``exec`` keys on input."""
        if isinstance(data, dict):
            normalized = dict(data)
            if "frame_id" not in normalized and "frame" in normalized:
                normalized["frame_id"] = normalized.pop("frame")
            if "executable" not in normalized and "exec" in normalized:
                normalized["executable"] = normalized.pop("exec")
            if "joint_name" not in normalized and "joint" in normalized:
                normalized["joint_name"] = normalized.pop("joint")
            return normalized
        return data

    @property
    def frame(self) -> str | None:
        """Alias for :attr:`frame_id` matching the DOT attribute name."""
        return self.frame_id

    @property
    def is_physical(self) -> bool:
        """Whether this node participates in the URDF/TF kinematic tree."""
        return self.frame_id is not None and self.category != "node"

    def get_port(self, name: str, direction: str | None = None) -> PortIR | None:
        """Look up a port by name, optionally filtering by direction."""
        for port in self.ports:
            if port.name == name and (direction is None or port.direction == direction):
                return port
        return None

    @property
    def input_ports(self) -> list[PortIR]:
        return [port for port in self.ports if port.direction in ("input", "bidirectional")]

    @property
    def output_ports(self) -> list[PortIR]:
        return [port for port in self.ports if port.direction in ("output", "bidirectional")]


class EdgeIR(BaseModel):
    """A resolved directed logical connection between two nodes."""

    model_config = ConfigDict(extra="forbid")

    source: str
    target: str
    port: str | None = None
    source_port: str | None = None
    target_port: str | None = None
    label: str | None = None
    kind: Literal["topic", "control", "kinematic"] = "topic"
    msg_type: str | None = None
    qos: str | None = None
    qos_profile: QoSProfileIR | None = None
    topic: str | None = None
    interface: str | None = None
    props: dict[str, Any] = Field(default_factory=dict)

    def identity(self) -> tuple[str, str, str | None, str | None]:
        """Stable identity used by deterministic diffing."""
        return (self.source, self.target, self.port, self.kind)


class ClusterIR(BaseModel):
    """Organizational DOT cluster metadata."""

    model_config = ConfigDict(extra="forbid")

    name: str
    label: str | None = None
    attrs: dict[str, Any] = Field(default_factory=dict)
    nodes: list[str] = Field(default_factory=list)


class RobotGraphIR(BaseModel):
    """Validated, resolved robot graph manifest."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1"
    name: str
    nodes: list[NodeIR] = Field(default_factory=list)
    edges: list[EdgeIR] = Field(default_factory=list)
    qos_profiles: dict[str, QoSProfileIR] = Field(default_factory=dict)
    clusters: list[ClusterIR] = Field(default_factory=list)
    attrs: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _accept_robot_name_alias(cls, data: Any) -> Any:
        """Accept ``robot_name`` as an input alias for ``name``."""
        if isinstance(data, dict) and "name" not in data and "robot_name" in data:
            normalized = dict(data)
            normalized["name"] = normalized.pop("robot_name")
            return normalized
        return data

    @property
    def robot_name(self) -> str:
        """Alias for :attr:`name`."""
        return self.name

    @property
    def node_map(self) -> dict[str, NodeIR]:
        """Mapping from node name to node."""
        return {node.name: node for node in self.nodes}

    def get_node(self, name: str) -> NodeIR | None:
        """Return a node by name or ``None``."""
        for node in self.nodes:
            if node.name == name:
                return node
        return None
