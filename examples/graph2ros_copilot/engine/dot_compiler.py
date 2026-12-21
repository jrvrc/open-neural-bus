"""Deterministic canonical-JSON -> Graphviz DOT compiler.

The 1.5B writer only emits compact canonical JSON specs; this module renders
them into validated graph2ros DOT graphs.  Every archetype and patch path is
purely deterministic (no randomness, stable node/edge/param ordering).
"""

from __future__ import annotations

import json
import math
from typing import Any, Mapping, Optional, Sequence

from .spec import SpecError, normalize_spec


def _fmt_num(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise SpecError(f"non-finite numeric attribute: {value!r}")
        text = f"{value:.6f}".rstrip("0").rstrip(".")
        return "0" if text in {"", "-0"} else text
    return str(value)


def _fmt_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return _fmt_num(value)
    if isinstance(value, (list, tuple)):
        if len(value) == 3 and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) for v in value
        ):
            return ",".join(_fmt_num(float(v)) for v in value)
        return ",".join(_fmt_value(v) for v in value)
    return str(value)


def _flatten_params(params: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, value in params.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, Mapping):
            flat.update(_flatten_params(value, name))
        else:
            flat[name] = value
    return flat


def _bool_str(value: bool) -> str:
    return "true" if value else "false"


class _Builder:
    def __init__(self, spec: dict[str, Any]) -> None:
        self.spec = spec
        self.nodes: list[dict[str, Any]] = []
        self.edges: list[dict[str, Any]] = []
        self._node_names: set[str] = set()

    def add_node(self, name: str, kind: str, *, cluster: str = "body", **attrs: Any) -> None:
        if name in self._node_names:
            raise SpecError(f"duplicate node name {name!r}")
        clean = {k: v for k, v in attrs.items() if v is not None}
        clean["kind"] = kind
        self.nodes.append({"name": name, "cluster": cluster, "attrs": clean})
        self._node_names.add(name)

    def add_edge(self, source: str, target: str, **attrs: Any) -> None:
        edge = {"source": source, "target": target}
        for key, value in attrs.items():
            if value is not None:
                edge[key] = value
        self.edges.append(edge)

    def has_node(self, name: str) -> bool:
        return name in self._node_names


def _cmd_vel_msg(spec: Mapping[str, Any]) -> str:
    return (
        "geometry_msgs/msg/TwistStamped"
        if spec.get("stamped_vel", True)
        else "geometry_msgs/msg/Twist"
    )


def _add_teleop(b: _Builder, drive_node: str) -> None:
    b.add_node(
        "teleop",
        "ros_node",
        cluster="compute",
        label="Teleop",
        pkg="teleop_twist_keyboard",
        exec="teleop_twist_keyboard",
        interactive="true",
    )
    b.add_edge(
        "teleop",
        drive_node,
        kind="topic",
        port="cmd_vel",
        label="cmd_vel",
        msg_type=_cmd_vel_msg(b.spec),
        qos="reliable",
    )


def _add_ekf(b: _Builder, drive_node: str) -> None:
    b.add_node(
        "ekf_odom",
        "ros_node",
        cluster="compute",
        label="EKF Odometry",
        pkg="robot_localization",
        exec="ekf_node",
    )
    b.add_edge(
        drive_node,
        "ekf_odom",
        kind="topic",
        port="odom",
        label="odom",
        msg_type="nav_msgs/msg/Odometry",
        qos="reliable",
    )


def _add_nav(b: _Builder, drive_node: str, base_link: str) -> None:
    nav_mode = b.spec.get("nav_mode", "none")
    if nav_mode == "none":
        return
    stamped = _bool_str(bool(b.spec.get("stamped_vel", True)))
    b.add_node(
        "nav2_controller",
        "ros_node",
        cluster="nav",
        label="Nav2 Controller",
        pkg="nav2_controller",
        exec="controller_server",
        managed="true",
        enable_stamped_cmd_vel=stamped,
    )
    b.add_edge(
        "ekf_odom",
        "nav2_controller",
        kind="topic",
        port="odom",
        label="odom",
        msg_type="nav_msgs/msg/Odometry",
        qos="reliable",
    )
    if nav_mode == "mapping":
        b.add_node(
            "slam_toolbox",
            "ros_node",
            cluster="nav",
            label="SLAM Toolbox",
            pkg="slam_toolbox",
            exec="async_slam_toolbox_node",
            managed="true",
        )
        b.add_edge(
            "ekf_odom",
            "slam_toolbox",
            kind="topic",
            port="odom",
            label="odom",
            msg_type="nav_msgs/msg/Odometry",
            qos="reliable",
        )
        b.add_edge(
            "slam_toolbox",
            "nav2_controller",
            kind="topic",
            port="map",
            label="map",
            msg_type="nav_msgs/msg/OccupancyGrid",
            qos="transient_local",
        )
    elif nav_mode == "localization":
        b.add_node(
            "map_server",
            "ros_node",
            cluster="nav",
            label="Map Server",
            pkg="nav2_map_server",
            exec="map_server",
            managed="true",
        )
        b.add_node(
            "amcl",
            "ros_node",
            cluster="nav",
            label="AMCL",
            pkg="nav2_amcl",
            exec="amcl",
            managed="true",
        )
        b.add_edge(
            "ekf_odom",
            "amcl",
            kind="topic",
            port="odom",
            label="odom",
            msg_type="nav_msgs/msg/Odometry",
            qos="reliable",
        )
        b.add_edge(
            "map_server",
            "amcl",
            kind="topic",
            port="map",
            label="map",
            msg_type="nav_msgs/msg/OccupancyGrid",
            qos="transient_local",
        )
    else:  # pragma: no cover - normalized earlier
        raise SpecError(f"unsupported nav_mode {nav_mode!r}")
    b.add_edge(
        "nav2_controller",
        drive_node,
        kind="topic",
        port="cmd_vel",
        label="cmd_vel",
        msg_type=_cmd_vel_msg(b.spec),
        qos="reliable",
    )


_SENSOR_DEFAULTS = {
    "lidar": {"xyz": [0.16, 0.0, 0.12], "params": {"rate": 10}},
    "camera_rgb": {"xyz": [0.20, 0.0, 0.04], "params": {"fps": 30}},
    "imu": {"xyz": [0.0, 0.0, 0.06], "params": {"rate": 100}},
}


def _add_sensors(b: _Builder, base_link: str) -> None:
    sensors = b.spec.get("sensors") or []
    nav_mode = b.spec.get("nav_mode", "none")
    has_ekf = b.has_node("ekf_odom")
    has_camera = False
    for sensor in sensors:
        kind = sensor["kind"]
        name = sensor["name"]
        defaults = _SENSOR_DEFAULTS[kind]
        xyz = sensor.get("xyz")
        if xyz is None:
            xyz = defaults["xyz"]
        params = dict(defaults["params"])
        params.update(sensor.get("params") or {})
        attrs: dict[str, Any] = {
            "label": name.replace("_", " ").title(),
            "parent": base_link,
            "frame": name,
            "xyz": _fmt_value(xyz),
            "rpy": "0,0,0",
        }
        for key, value in _flatten_params(params).items():
            if key not in attrs:
                attrs[key] = _fmt_value(value)
        b.add_node(name, kind, cluster="sensors", **attrs)
        if kind == "lidar":
            if nav_mode == "mapping":
                b.add_edge(
                    name,
                    "slam_toolbox",
                    kind="topic",
                    port="scan",
                    label="scan",
                    msg_type="sensor_msgs/msg/LaserScan",
                    qos="sensor_data",
                )
            elif nav_mode == "localization":
                b.add_edge(
                    name,
                    "amcl",
                    kind="topic",
                    port="scan",
                    label="scan",
                    msg_type="sensor_msgs/msg/LaserScan",
                    qos="sensor_data",
                )
        elif kind == "imu":
            if has_ekf:
                b.add_edge(
                    name,
                    "ekf_odom",
                    kind="topic",
                    port="imu",
                    label="imu",
                    msg_type="sensor_msgs/msg/Imu",
                    qos="sensor_data",
                )
        elif kind == "camera_rgb":
            has_camera = True
    if has_camera:
        b.add_node(
            "vision_node",
            "ros_node",
            cluster="compute",
            label="Vision Node",
            pkg="image_proc",
            exec="rectify_node",
            managed="true",
        )
        for sensor in sensors:
            if sensor["kind"] != "camera_rgb":
                continue
            b.add_edge(
                sensor["name"],
                "vision_node",
                kind="topic",
                port="image_raw",
                label="image_raw",
                msg_type="sensor_msgs/msg/Image",
                qos="sensor_data",
            )


def _wheel_params(spec: Mapping[str, Any]) -> tuple[float, float]:
    sep = float(spec.get("wheel_separation") or 0.33)
    radius = float(spec.get("wheel_radius") or 0.05)
    return sep, radius


def _add_wheel(
    b: _Builder,
    name: str,
    kind: str,
    parent: str,
    xyz: Sequence[float],
    *,
    radius: float,
    length: float = 0.03,
    mass: float = 0.25,
) -> None:
    b.add_node(
        name,
        kind,
        cluster="actuators",
        label=name.replace("_", " ").title(),
        parent=parent,
        frame=name,
        xyz=",".join(_fmt_num(float(v)) for v in xyz),
        rpy="-1.5708,0,0",
        axis="0,0,1",
        joint_type="continuous",
        radius=_fmt_num(radius),
        length=_fmt_num(length),
        mass=_fmt_num(mass),
    )


def _add_diff_drive(b: _Builder, *, base_link: str = "base_link") -> str:
    spec = b.spec
    sep, radius = _wheel_params(spec)
    half = sep / 2.0
    _add_wheel(b, "wheel_left", "motor", base_link, (0.0, half, -0.02), radius=radius)
    _add_wheel(b, "wheel_right", "motor", base_link, (0.0, -half, -0.02), radius=radius)
    b.add_node(
        "diff_drive_ctrl",
        "ros_node",
        cluster="compute",
        label="Diff Drive Controller",
        pkg="controller_manager",
        exec="spawner",
        controller_type="diff_drive_controller/DiffDriveController",
        wheel_separation=_fmt_num(sep),
        wheel_radius=_fmt_num(radius),
        use_stamped_vel=_bool_str(bool(spec.get("stamped_vel", True))),
        enable_odom_tf="false",
    )
    b.add_edge("diff_drive_ctrl", "wheel_left", kind="control", port="velocity")
    b.add_edge("diff_drive_ctrl", "wheel_right", kind="control", port="velocity")
    _add_teleop(b, "diff_drive_ctrl")
    _add_ekf(b, "diff_drive_ctrl")
    _add_nav(b, "diff_drive_ctrl", base_link)
    return "diff_drive_ctrl"


def _add_mecanum(b: _Builder, *, base_link: str = "base_link") -> str:
    spec = b.spec
    sep, radius = _wheel_params(spec)
    half = sep / 2.0
    _add_wheel(b, "wheel_front_left", "motor", base_link, (0.16, half, -0.02), radius=radius)
    _add_wheel(b, "wheel_rear_left", "motor", base_link, (-0.16, half, -0.02), radius=radius)
    _add_wheel(b, "wheel_front_right", "motor", base_link, (0.16, -half, -0.02), radius=radius)
    _add_wheel(b, "wheel_rear_right", "motor", base_link, (-0.16, -half, -0.02), radius=radius)
    b.add_node(
        "mecanum_ctrl",
        "ros_node",
        cluster="compute",
        label="Mecanum Controller",
        pkg="controller_manager",
        exec="spawner",
        controller_type="mecanum_drive_controller/MecanumDriveController",
        controller_name="mecanum_controller",
        wheel_separation=_fmt_num(sep),
        wheel_radius=_fmt_num(radius),
        use_stamped_vel=_bool_str(bool(spec.get("stamped_vel", True))),
        enable_odom_tf="false",
    )
    for wheel in (
        "wheel_front_left",
        "wheel_front_right",
        "wheel_rear_left",
        "wheel_rear_right",
    ):
        b.add_edge("mecanum_ctrl", wheel, kind="control", port="velocity")
    _add_teleop(b, "mecanum_ctrl")
    _add_ekf(b, "mecanum_ctrl")
    _add_nav(b, "mecanum_ctrl", base_link)
    return "mecanum_ctrl"


def _add_tb3(b: _Builder) -> str:
    spec = b.spec
    b.add_node(
        "base_footprint",
        "link",
        cluster="body",
        label="Base Footprint",
        frame="base_footprint",
        geometry="none",
    )
    b.add_node(
        "base_link",
        "link",
        cluster="body",
        label="Base Link",
        parent="base_footprint",
        frame="base_link",
        joint_name="base_joint",
        xyz="0,0,0.010",
        rpy="0,0,0",
        box="0.266,0.266,0.094",
        mass="1.3729096",
    )
    _add_wheel(
        b,
        "wheel_left_link",
        "tb3_wheel",
        "base_link",
        (0.0, 0.144, 0.023),
        radius=0.033,
        length=0.018,
        mass=0.02849894,
    )
    _add_wheel(
        b,
        "wheel_right_link",
        "tb3_wheel",
        "base_link",
        (0.0, -0.144, 0.023),
        radius=0.033,
        length=0.018,
        mass=0.02849894,
    )
    b.add_node(
        "turtlebot3_node",
        "ros_node",
        cluster="compute",
        label="TurtleBot3 Node",
        pkg="turtlebot3_node",
        exec="turtlebot3_ros",
        enable_stamped_cmd_vel=_bool_str(bool(spec.get("stamped_vel", True))),
    )
    b.add_edge("turtlebot3_node", "wheel_left_link", kind="control", port="velocity")
    b.add_edge("turtlebot3_node", "wheel_right_link", kind="control", port="velocity")
    _add_teleop(b, "turtlebot3_node")
    _add_ekf(b, "turtlebot3_node")
    _add_nav(b, "turtlebot3_node", "base_link")
    return "turtlebot3_node"


def _add_arm(b: _Builder, *, base_link: str = "base_link", dof: int = 6) -> str:
    prev = base_link
    names: list[str] = []
    for idx in range(1, dof + 1):
        name = f"arm_link_{idx}"
        names.append(name)
        b.add_node(
            name,
            "arm_joint",
            cluster="actuators",
            label=f"Arm Link {idx}",
            parent=prev,
            frame=name,
            joint_name=f"joint_{idx}",
            xyz="0,0,0.15",
            rpy="0,0,0",
            axis="0,0,1",
            joint_type="revolute",
            lower="-3.14159",
            upper="3.14159",
            effort="50.0",
            velocity="2.0",
        )
        prev = name
    b.add_node(
        "tool0",
        "link",
        cluster="body",
        label="Tool Frame",
        parent=prev,
        frame="tool0",
        joint_name="tool_joint",
        xyz="0,0,0.1",
        rpy="0,0,0",
        geometry="none",
    )
    b.add_node(
        "arm_controller",
        "ros_node",
        cluster="compute",
        label="Arm Controller",
        pkg="controller_manager",
        exec="spawner",
        controller_type="joint_trajectory_controller/JointTrajectoryController",
        controller_name="arm_controller",
    )
    for name in names:
        b.add_edge("arm_controller", name, kind="control", port="position")
    return "arm_controller"


def _add_quadruped(b: _Builder) -> str:
    prev_names: list[str] = []
    for leg in ("fl", "fr", "rl", "rr"):
        sign_x = 0.18 if leg[0] == "f" else -0.18
        sign_y = 0.10 if leg[1] == "l" else -0.10
        hip = f"hip_{leg}"
        knee = f"knee_{leg}"
        b.add_node(
            hip,
            "quad_joint",
            cluster="actuators",
            label=f"Hip {leg.upper()}",
            parent="base_link",
            frame=hip,
            joint_name=f"hip_{leg}_joint",
            xyz=f"{_fmt_num(sign_x)},{_fmt_num(sign_y)},0",
            rpy="0,0,0",
            axis="0,1,0",
            joint_type="revolute",
            lower="-1.57",
            upper="1.57",
            effort="40.0",
            velocity="6.0",
        )
        b.add_node(
            knee,
            "quad_joint",
            cluster="actuators",
            label=f"Knee {leg.upper()}",
            parent=hip,
            frame=knee,
            joint_name=f"knee_{leg}_joint",
            xyz="0,0,-0.12",
            rpy="0,0,0",
            axis="0,1,0",
            joint_type="revolute",
            lower="-2.0",
            upper="2.0",
            effort="40.0",
            velocity="6.0",
        )
        prev_names.extend([hip, knee])
    b.add_node(
        "quadruped_controller",
        "ros_node",
        cluster="compute",
        label="Quadruped Controller",
        pkg="controller_manager",
        exec="spawner",
        controller_type="joint_trajectory_controller/JointTrajectoryController",
        controller_name="quadruped_controller",
    )
    for name in prev_names:
        b.add_edge("quadruped_controller", name, kind="control", port="position")
    return "quadruped_controller"


def _add_quadrotor(b: _Builder) -> str:
    rotors: list[str] = []
    for idx, (x, y) in enumerate(
        ((0.12, 0.12), (0.12, -0.12), (-0.12, 0.12), (-0.12, -0.12)), start=1
    ):
        name = f"rotor_{idx}"
        rotors.append(name)
        b.add_node(
            name,
            "rotor",
            cluster="actuators",
            label=f"Rotor {idx}",
            parent="base_link",
            frame=name,
            joint_name=f"rotor_{idx}_joint",
            xyz=f"{_fmt_num(x)},{_fmt_num(y)},0.02",
            rpy="0,0,0",
            axis="0,0,1",
            joint_type="continuous",
            radius="0.08",
            length="0.015",
            mass="0.05",
        )
    b.add_node(
        "rotor_controller",
        "ros_node",
        cluster="compute",
        label="Rotor Controller",
        pkg="controller_manager",
        exec="spawner",
        controller_type="velocity_controllers/JointGroupVelocityController",
        controller_name="rotor_controller",
    )
    for name in rotors:
        b.add_edge("rotor_controller", name, kind="control", port="velocity")
    return "rotor_controller"


def _add_custom_rover(b: _Builder) -> str:
    spec = b.spec
    sep, radius = _wheel_params(spec)
    half = sep / 2.0
    front_x = 0.18
    rear_x = -0.18
    if int(spec.get("wheel_count") or 4) == 2:
        _add_wheel(b, "wheel_left", "motor", "base_link", (0.0, half, -0.03), radius=radius)
        _add_wheel(b, "wheel_right", "motor", "base_link", (0.0, -half, -0.03), radius=radius)
        wheels = ("wheel_left", "wheel_right")
    else:
        _add_wheel(
            b, "wheel_front_left", "motor", "base_link", (front_x, half, -0.03), radius=radius
        )
        _add_wheel(
            b, "wheel_rear_left", "motor", "base_link", (rear_x, half, -0.03), radius=radius
        )
        _add_wheel(
            b, "wheel_front_right", "motor", "base_link", (front_x, -half, -0.03), radius=radius
        )
        _add_wheel(
            b, "wheel_rear_right", "motor", "base_link", (rear_x, -half, -0.03), radius=radius
        )
        wheels = (
            "wheel_front_left",
            "wheel_front_right",
            "wheel_rear_left",
            "wheel_rear_right",
        )
    b.add_node(
        "rover_ctrl",
        "ros_node",
        cluster="compute",
        label="Rover Controller",
        pkg="controller_manager",
        exec="spawner",
        controller_type="diff_drive_controller/DiffDriveController",
        wheel_separation=_fmt_num(sep),
        wheel_radius=_fmt_num(radius),
        use_stamped_vel=_bool_str(bool(spec.get("stamped_vel", True))),
        enable_odom_tf="false",
    )
    for wheel in wheels:
        b.add_edge("rover_ctrl", wheel, kind="control", port="velocity")
    _add_teleop(b, "rover_ctrl")
    _add_ekf(b, "rover_ctrl")
    _add_nav(b, "rover_ctrl", "base_link")
    return "rover_ctrl"


def _apply_edge_patches(edges: list[dict[str, Any]], patches: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    current = [dict(edge) for edge in edges]
    for patch in patches:
        source = patch.get("source")
        target = patch.get("target")
        port = patch.get("port")
        port_match = patch.get("match_port", port) if isinstance(patch, Mapping) else port
        kept: list[dict[str, Any]] = []
        for edge in current:
            match = True
            if source and edge.get("source") != source:
                match = False
            if target and edge.get("target") != target:
                match = False
            if match and patch.get("match_port") is not None and edge.get("port") != patch.get("match_port"):
                match = False
            if match:
                continue
            kept.append(edge)
        current = kept
        remove = bool(patch.get("remove")) or bool(patch.get("remove_edge"))
        if not remove:
            edge: dict[str, Any] = {
                "source": source,
                "target": target,
            }
            for key in (
                "kind",
                "port",
                "source_port",
                "target_port",
                "label",
                "topic",
                "msg_type",
                "qos",
                "interface",
            ):
                if patch.get(key) is not None:
                    edge[key] = patch[key]
            edge.setdefault("kind", "control" if "kind" not in patch and port in {"velocity", "position", "effort"} else "topic")
            if edge.get("source") and edge.get("target"):
                current.append(edge)
    return current


def _dedupe_edges(edges: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[Any, ...]] = set()
    out: list[dict[str, Any]] = []
    for edge in edges:
        key = (
            edge.get("source"),
            edge.get("target"),
            edge.get("port"),
            edge.get("source_port"),
            edge.get("target_port"),
            edge.get("kind", "topic"),
        )
        if key in seen:
            continue
        seen.add(key)
        out.append(dict(edge))
    return out


def compile_spec(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Return normalized spec + deterministic node/edge IR."""
    normalized = normalize_spec(dict(spec))
    b = _Builder(normalized)
    archetype = normalized["archetype"]
    robot_base = "base_link"
    if archetype == "diff_drive":
        b.add_node(
            "base_link",
            "link",
            label="Base Link",
            frame="base_link",
            box="0.40,0.30,0.12",
            mass="5.0",
        )
        _add_diff_drive(b)
    elif archetype == "tb3":
        _add_tb3(b)
    elif archetype == "mecanum":
        b.add_node(
            "base_link",
            "link",
            label="Base Link",
            frame="base_link",
            box="0.45,0.35,0.12",
            mass="7.0",
        )
        _add_mecanum(b)
    elif archetype in {"arm6", "arm7"}:
        b.add_node(
            "base_link",
            "link",
            label="Base Link",
            frame="base_link",
            box="0.12,0.12,0.06",
            mass="2.0",
        )
        _add_arm(b, dof=6 if archetype == "arm6" else 7)
    elif archetype == "mobile_manipulator":
        b.add_node(
            "base_link",
            "link",
            label="Base Link",
            frame="base_link",
            box="0.48,0.34,0.14",
            mass="9.0",
        )
        _add_diff_drive(b)
        _add_arm(b, dof=6)
    elif archetype == "quadruped":
        b.add_node(
            "base_link",
            "link",
            label="Base Link",
            frame="base_link",
            box="0.55,0.28,0.10",
            mass="12.0",
        )
        _add_quadruped(b)
    elif archetype == "quadrotor":
        b.add_node(
            "base_link",
            "link",
            label="Base Link",
            frame="base_link",
            box="0.25,0.25,0.06",
            mass="1.2",
        )
        _add_quadrotor(b)
    elif archetype == "custom_rover":
        b.add_node(
            "base_link",
            "link",
            label="Base Link",
            frame="base_link",
            box="0.55,0.38,0.15",
            mass="8.0",
        )
        _add_custom_rover(b)
    else:  # pragma: no cover - normalized earlier
        raise SpecError(f"unsupported archetype {archetype!r}")

    if archetype in {"arm6", "arm7", "quadruped", "quadrotor"} and normalized["nav_mode"] != "none":
        raise SpecError(
            f"nav_mode {normalized['nav_mode']!r} is only supported on mobile archetypes"
        )

    # extra nodes
    for item in normalized["extra_nodes"]:
        name = item["name"]
        kind = item["kind"]
        attrs = dict(item["attrs"])
        if name in b._node_names:
            raise SpecError(f"extra node {name!r} duplicates an existing node")
        clean = {"kind": kind}
        for key, value in attrs.items():
            if key == "params" and isinstance(value, Mapping):
                for pkey, pvalue in _flatten_params(value).items():
                    clean[pkey] = _fmt_value(pvalue)
            elif value is not None:
                clean[key] = _fmt_value(value)
        b.nodes.append({"name": name, "cluster": "extra", "attrs": clean})
        b._node_names.add(name)

    _add_sensors(b, robot_base)

    # params overrides -> must reference an existing node
    for node_name, params in normalized["params"].items():
        target = next((n for n in b.nodes if n["name"] == node_name), None)
        if target is None:
            raise SpecError(f"params references unknown node {node_name!r}")
        for key, value in _flatten_params(params).items():
            target["attrs"][key] = _fmt_value(value)

    # edges: base -> patches -> extras -> removals
    edges = _apply_edge_patches(b.edges, normalized["edge_patches"])
    edges.extend(dict(e) for e in normalized["extra_edges"])
    for edge in edges:
        for key in ("source", "target", "port", "source_port", "target_port", "msg_type", "qos", "topic", "interface", "label", "kind"):
            if edge.get(key) is not None:
                edge[key] = _fmt_value(edge[key])
    edges = _dedupe_edges(edges)

    removed_nodes = set(normalized["removed_nodes"])
    unknown_removed = removed_nodes - b._node_names
    if unknown_removed:
        raise SpecError(f"remove_node references unknown node(s): {sorted(unknown_removed)}")
    nodes = [n for n in b.nodes if n["name"] not in removed_nodes]
    edges = [
        e
        for e in edges
        if e.get("source") not in removed_nodes and e.get("target") not in removed_nodes
    ]
    for removal in normalized["removed_edges"]:
        src = removal.get("source")
        dst = removal.get("target")
        edges = [
            e for e in edges
            if not (
                (not src or e.get("source") == src)
                and (not dst or e.get("target") == dst)
                and (
                    removal.get("port") is None
                    or e.get("port") == removal.get("port")
                )
            )
        ]

    # Edge patches / explicit edges may not dangle: every endpoint must be a
    # declared node after removals.  Reject deterministically instead of
    # emitting a DOT graph that graph2ros will refuse with a cryptic error.
    known_nodes = {n["name"] for n in nodes}
    for edge in edges:
        for endpoint_key in ("source", "target"):
            endpoint = edge.get(endpoint_key)
            if endpoint and endpoint not in known_nodes:
                raise SpecError(
                    f"edge references unknown node {endpoint!r} ({endpoint_key})"
                )

    return {
        "spec": normalized,
        "robot_name": normalized["robot_name"],
        "nodes": nodes,
        "edges": edges,
    }


def _dot_attr(value: Any) -> str:
    if isinstance(value, bool):
        return f'"{_bool_str(value)}"'
    if isinstance(value, (int, float)):
        return f'"{_fmt_num(value)}"'
    text = str(value)
    return json.dumps(text, ensure_ascii=False)


def render_dot(compiled: Mapping[str, Any]) -> str:
    robot_name = str(compiled["robot_name"])
    lines = [
        f"digraph {robot_name} {{",
        '  graph [bgcolor="white", rankdir=TB, pad="0.2", nodesep="0.35", ranksep="0.45", fontname="Helvetica"];',
        '  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=12, fontcolor="#111827", color="#4b5563", fillcolor="#f8fafc", penwidth=1.2];',
        '  edge [fontname="Helvetica", fontsize=10, fontcolor="#1f2937", color="#374151", penwidth=1.2, arrowsize=0.7];',
    ]
    clusters: dict[str, list[dict[str, Any]]] = {}
    for node in compiled["nodes"]:
        clusters.setdefault(str(node.get("cluster") or "body"), []).append(node)
    titles = {
        "body": "Chassis / robot body",
        "sensors": "Sensors",
        "actuators": "Actuators (ros2_control)",
        "compute": "Compute nodes",
        "nav": "Navigation / SLAM",
        "extra": "Extra nodes",
    }
    for cluster_name in ("body", "sensors", "actuators", "compute", "nav", "extra"):
        nodes = clusters.get(cluster_name)
        if not nodes:
            continue
        lines.append(f"  subgraph cluster_{cluster_name} {{")
        lines.append(f"    label={json.dumps(titles.get(cluster_name, cluster_name))};")
        lines.append('    style="rounded,dashed";')
        lines.append('    color="#94a3b8";')
        for node in nodes:
            attrs = node["attrs"]
            lines.append(f"    {node['name']} [")
            attr_items = []
            for key, value in attrs.items():
                if key == "kind":
                    attr_items.append(("kind", value))
                else:
                    attr_items.append((key, value))
            for idx, (key, value) in enumerate(attr_items):
                comma = "," if idx < len(attr_items) - 1 else ""
                lines.append(f"      {key}={_dot_attr(value)}{comma}")
            lines.append("    ];")
        lines.append("  }")
    lines.append("")
    for edge in compiled["edges"]:
        attrs = [
            (k, v)
            for k, v in edge.items()
            if k not in {"source", "target"} and v is not None
        ]
        attr_text = ""
        if attrs:
            attr_text = " [" + ", ".join(
                f"{k}={_dot_attr(v)}" for k, v in attrs
            ) + "]"
        lines.append(f"  {edge['source']} -> {edge['target']}{attr_text};")
    lines.append("}")
    return "\n".join(lines) + "\n"


def compile_spec_to_dot(spec: Mapping[str, Any]) -> str:
    return render_dot(compile_spec(spec))


def node_names(spec: Mapping[str, Any]) -> list[str]:
    return [n["name"] for n in compile_spec(spec)["nodes"]]
