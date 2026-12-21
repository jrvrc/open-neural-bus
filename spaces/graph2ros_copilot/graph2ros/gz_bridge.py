"""Gazebo Sim ``ros_gz_bridge`` configuration inference.

Generates the standard ``ros_gz_bridge`` parameter bridge YAML (array of
mappings) for Gazebo Harmonic+ using modern ``gz.msgs.*`` type names.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .ir import EdgeIR, NodeIR, RobotGraphIR

GZ_TO_ROS = "GZ_TO_ROS"
ROS_TO_GZ = "ROS_TO_GZ"
_VALID_DIRECTIONS = frozenset({GZ_TO_ROS, ROS_TO_GZ})

# Canonical ROS 2 message type -> (Gazebo Transport type, default direction).
ROS_TO_GZ_TYPE_MAP: dict[str, tuple[str, str]] = {
    "sensor_msgs/msg/LaserScan": ("gz.msgs.LaserScan", GZ_TO_ROS),
    "sensor_msgs/msg/Image": ("gz.msgs.Image", GZ_TO_ROS),
    "sensor_msgs/msg/CameraInfo": ("gz.msgs.CameraInfo", GZ_TO_ROS),
    "sensor_msgs/msg/Imu": ("gz.msgs.IMU", GZ_TO_ROS),
    "nav_msgs/msg/Odometry": ("gz.msgs.Odometry", GZ_TO_ROS),
    "geometry_msgs/msg/Twist": ("gz.msgs.Twist", ROS_TO_GZ),
    "sensor_msgs/msg/FluidPressure": ("gz.msgs.FluidPressure", GZ_TO_ROS),
    "tf2_msgs/msg/TFMessage": ("gz.msgs.Pose_V", GZ_TO_ROS),
    "rosgraph_msgs/msg/Clock": ("gz.msgs.Clock", GZ_TO_ROS),
}


@dataclass
class GzBridgeResult:
    """Generated bridge entries plus user-facing warnings."""

    entries: list[dict[str, str]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def canonical_ros_type(msg_type: str) -> str:
    """Normalize ``pkg/Type`` to canonical ``pkg/msg/Type`` when applicable."""
    cleaned = msg_type.strip()
    parts = cleaned.split("/")
    if len(parts) == 2 and parts[0] and parts[1]:
        return f"{parts[0]}/msg/{parts[1]}"
    return cleaned


def _node_override(graph: RobotGraphIR, node_name: str, attr: str) -> str | None:
    node: NodeIR | None = graph.node_map.get(node_name)
    if node is None:
        return None
    for mapping in (node.props, node.params):
        value = mapping.get(attr)
        if value is not None and str(value).strip():
            return str(value).strip()
    return None


def _edge_override(graph: RobotGraphIR, edge: EdgeIR, attr: str) -> str | None:
    value = edge.props.get(attr)
    if value is not None and str(value).strip():
        return str(value).strip()
    # Source node overrides are typical for sensors/publishers; target node
    # overrides are also supported for directed command topics.
    source_value = _node_override(graph, edge.source, attr)
    if source_value is not None:
        return source_value
    return _node_override(graph, edge.target, attr)


def build_gz_bridge(graph: RobotGraphIR) -> GzBridgeResult:
    """Build deduplicated ``ros_gz_bridge`` entries from a robot graph."""
    entries: list[dict[str, str]] = [
        {
            "ros_topic_name": "/clock",
            "gz_topic_name": "/clock",
            "ros_type_name": "rosgraph_msgs/msg/Clock",
            "gz_type_name": "gz.msgs.Clock",
            "direction": GZ_TO_ROS,
        }
    ]
    seen: set[tuple[str, str, str]] = {
        ("/clock", "/clock", "rosgraph_msgs/msg/Clock")
    }
    warned: set[tuple[str, str]] = set()
    result = GzBridgeResult(entries=entries)

    def warn_once(key: tuple[str, str], message: str) -> None:
        if key in warned:
            return
        warned.add(key)
        result.warnings.append(message)

    for edge in graph.edges:
        if edge.kind == "kinematic":
            continue
        if edge.kind == "control":
            # Actuator hardware interfaces are handled by gz_ros2_control,
            # not ros_gz_bridge.
            continue
        if not edge.topic:
            warn_once(
                ("<missing>", edge.msg_type or ""),
                f"Skipping gz bridge edge {edge.source} -> {edge.target}: "
                "edge has no resolved topic",
            )
            continue
        if not edge.msg_type:
            warn_once(
                (edge.topic, "<missing>"),
                f"Skipping gz bridge topic '{edge.topic}': edge has no msg_type",
            )
            continue
        ros_type = canonical_ros_type(edge.msg_type)
        mapping = ROS_TO_GZ_TYPE_MAP.get(ros_type)
        if mapping is None:
            warn_once(
                (edge.topic, ros_type),
                f"Skipping gz bridge topic '{edge.topic}': unmapped ROS message "
                f"type '{edge.msg_type}' (no gz.msgs mapping; add a custom bridge "
                "entry if needed)",
            )
            continue
        gz_type, default_direction = mapping
        gz_topic = _edge_override(graph, edge, "gz_topic") or edge.topic
        raw_direction = _edge_override(graph, edge, "gz_direction")
        direction = raw_direction.upper() if raw_direction else default_direction
        if direction not in _VALID_DIRECTIONS:
            warn_once(
                (edge.topic, f"direction:{direction}"),
                f"Skipping gz bridge topic '{edge.topic}': invalid gz_direction "
                f"'{raw_direction}' (expected GZ_TO_ROS or ROS_TO_GZ)",
            )
            continue
        key = (edge.topic, gz_topic, ros_type)
        if key in seen:
            continue
        seen.add(key)
        entries.append(
            {
                "ros_topic_name": edge.topic,
                "gz_topic_name": gz_topic,
                "ros_type_name": ros_type,
                "gz_type_name": gz_type,
                "direction": direction,
            }
        )
    return result
