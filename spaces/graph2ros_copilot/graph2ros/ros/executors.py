"""Executor adapters for applying ReconcilePlan actions to a ROS 2 system.

All ROS 2 imports are lazy and isolated to this module. The module itself can
be imported and tested without ``rclpy`` installed, and the executors accept
injected/faked service calls for unit testing.
"""

from __future__ import annotations

import importlib
import json
import logging
import math
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, cast, runtime_checkable

from ..diff import (
    Action,
    LoadNode,
    ReconcilePlan,
    RestartNode,
    RewireTopic,
    SwitchController,
    UnloadNode,
    UpdateParams,
    UpdateRobotDescription,
    UpdateTF,
)
from ..errors import ReconcileError
from ..generator import render_urdf
from ..ir import RobotGraphIR
from ..validator import parse_spatial


def import_ros(module_name: str, attribute: str | None = None, *, context: str = "") -> Any:
    """Lazily import a ROS 2 Python module or attribute with a clear error."""
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        suffix = f" for {context}" if context else ""
        raise ReconcileError(
            f"ROS 2 Python module '{module_name}' is required{suffix}. "
            "Install/source a ROS 2 distribution (e.g. source /opt/ros/<distro>/setup.bash) "
            "and install the graph2ros runtime dependencies."
        ) from exc
    if attribute is None:
        return module
    try:
        return getattr(module, attribute)
    except AttributeError as exc:
        raise ReconcileError(
            f"ROS 2 interface '{module_name}.{attribute}' is not available"
            + (f" for {context}" if context else "")
        ) from exc


def _import_srv(module_name: str, service_name: str) -> Any:
    return import_ros(module_name, service_name, context=f"service {module_name}.{service_name}")


@dataclass(frozen=True)
class ExecutionResult:
    """Outcome of applying a single reconcile action."""

    action_type: str
    success: bool
    target: str | None = None
    detail: str = ""


@runtime_checkable
class Executor(Protocol):
    """Protocol implemented by all runtime executors."""

    def supports(self, action: Action) -> bool:
        """Whether this executor can apply ``action``."""

    def apply(self, action: Action) -> ExecutionResult:
        """Apply ``action`` and return a result (raise on hard failure)."""


def _action_target(action: Action) -> str | None:
    if isinstance(action, (LoadNode, UnloadNode, UpdateParams, RestartNode, UpdateTF)):
        return action.node
    if isinstance(action, SwitchController):
        return action.controller
    if isinstance(action, RewireTopic):
        return f"{action.source}->{action.target}"
    if isinstance(action, UpdateRobotDescription):
        return action.robot_name
    return None


_MISSING = object()


def _set_request_field(request: Any, names: Sequence[str], value: Any) -> bool:
    for name in names:
        if hasattr(request, name):
            setattr(request, name, value)
            return True
    return False


def _response_error_detail(response: Any) -> str:
    for attr in ("error_message", "error_msg", "status_message", "reason"):
        detail = getattr(response, attr, None)
        if detail:
            return str(detail)
    return ""


def _ensure_response_ok(response: Any, label: str) -> None:
    for field_name in ("success", "ok"):
        if hasattr(response, field_name):
            if not bool(getattr(response, field_name)):
                detail = _response_error_detail(response)
                raise ReconcileError(
                    f"{label} failed" + (f": {detail}" if detail else "")
                )
            return


def _encode_sugarcoat_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, default=str)
    return str(value)


def _make_ros_parameters(params: dict[str, Any]) -> list[Any]:
    """Convert a plain mapping into ``rcl_interfaces/Parameter`` messages."""
    parameter_cls = _import_srv("rcl_interfaces.msg", "Parameter")
    value_cls = _import_srv("rcl_interfaces.msg", "ParameterValue")
    messages: list[Any] = []
    for name, value in params.items():
        message = parameter_cls()
        message.name = str(name)
        parameter_value = value_cls()
        if isinstance(value, bool):
            parameter_value.type = 1
            parameter_value.bool_value = value
        elif isinstance(value, int):
            parameter_value.type = 2
            parameter_value.integer_value = value
        elif isinstance(value, float):
            parameter_value.type = 3
            parameter_value.double_value = value
        elif isinstance(value, str):
            parameter_value.type = 4
            parameter_value.string_value = value
        elif isinstance(value, list) and value and all(isinstance(v, bool) for v in value):
            parameter_value.type = 6
            parameter_value.bool_array_value = value
        elif isinstance(value, list) and value and all(isinstance(v, int) for v in value):
            parameter_value.type = 7
            parameter_value.integer_array_value = value
        elif isinstance(value, list) and value and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) for v in value
        ):
            parameter_value.type = 8
            parameter_value.double_array_value = [float(v) for v in value]
        elif isinstance(value, list) and all(isinstance(v, str) for v in value):
            parameter_value.type = 9
            parameter_value.string_array_value = value
        else:
            parameter_value.type = 4
            parameter_value.string_value = json.dumps(value, default=str)
        message.value = parameter_value
        messages.append(message)
    return messages


def _rpy_to_quaternion(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    """Convert roll/pitch/yaw (radians) to an ``(x, y, z, w)`` quaternion."""
    half_roll = roll * 0.5
    half_pitch = pitch * 0.5
    half_yaw = yaw * 0.5
    sr, cr = math.sin(half_roll), math.cos(half_roll)
    sp, cp = math.sin(half_pitch), math.cos(half_pitch)
    sy, cy = math.sin(half_yaw), math.cos(half_yaw)
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    w = cr * cp * cy + sr * sp * sy
    return (x, y, z, w)


class LoggingExecutor:
    """Dry-run executor that logs actions without touching ROS 2."""

    def __init__(self, logger: Any | None = None) -> None:
        self.logger = logger or logging.getLogger("graph2ros.executor.dry_run")
        self.results: list[ExecutionResult] = []

    def supports(self, action: Action) -> bool:
        return True

    def apply(self, action: Action) -> ExecutionResult:
        payload = action.model_dump(mode="json", exclude_none=True)
        self.logger.info(
            f"dry-run action: {json.dumps(payload, sort_keys=True, default=str)}"
        )
        result = ExecutionResult(
            action_type=action.type,
            success=True,
            target=_action_target(action),
            detail="dry-run",
        )
        self.results.append(result)
        return result


class _RosExecutorBase:
    """Shared lazy ROS 2 service-call plumbing."""

    def __init__(
        self,
        node: Any,
        *,
        timeout: float = 5.0,
        external_spin: bool = False,
    ) -> None:
        self.node = node
        self.timeout = timeout
        self.external_spin = external_spin
        self._clients: dict[str, Any] = {}

    def _uses_external_spin(self) -> bool:
        """Whether a separate thread is spinning ``self.node``'s executor."""
        return self.external_spin or bool(
            getattr(self.node, "_graph2ros_worker_thread", False)
        )

    def _call_service(
        self,
        service_name: str,
        srv_type: Any,
        request: Any,
        *,
        timeout: float | None = None,
    ) -> Any:
        call_timeout = self.timeout if timeout is None else timeout
        client = self._clients.get(service_name)
        if client is None:
            client = self.node.create_client(srv_type, service_name)
            self._clients[service_name] = client
        if not client.wait_for_service(timeout_sec=call_timeout):
            raise ReconcileError(
                f"Service '{service_name}' not available after {call_timeout}s"
            )
        future = client.call_async(request)
        if self._uses_external_spin():
            # Service calls made from a worker thread must not call
            # rclpy.spin_until_future_complete: the node's executor is already
            # spinning on the main thread, which raises
            # "Executor is already spinning". Wait for the future to be
            # completed by that executor instead.
            done = threading.Event()
            future.add_done_callback(lambda _future: done.set())
            if not done.wait(call_timeout):
                raise ReconcileError(
                    f"Service call '{service_name}' timed out after {call_timeout}s"
                )
        else:
            rclpy = import_ros("rclpy", context=f"service call {service_name}")
            rclpy.spin_until_future_complete(
                self.node, future, timeout_sec=call_timeout
            )
        if not future.done():
            raise ReconcileError(f"Service call '{service_name}' timed out after {call_timeout}s")
        exception = future.exception()
        if exception is not None:
            raise ReconcileError(
                f"Service call '{service_name}' raised {type(exception).__name__}: {exception}"
            ) from exception
        response = future.result()
        if response is None:
            raise ReconcileError(f"Service call '{service_name}' returned no response")
        return response


class ComponentContainerExecutor(_RosExecutorBase):
    """Load/unload composable nodes via ``composition_interfaces`` services."""

    def __init__(
        self,
        node: Any,
        *,
        container_name: str = "/ComponentManager",
        timeout: float = 5.0,
        external_spin: bool = False,
    ) -> None:
        super().__init__(node, timeout=timeout, external_spin=external_spin)
        # ``ros2 run rclcpp_components component_container`` names its node
        # ``/ComponentManager`` by default. Override for containers launched
        # with a custom node name.
        self.container_name = container_name.rstrip("/") or "/ComponentManager"
        self._unique_ids: dict[str, int] = {}

    def _container_service(self, service: str) -> str:
        return f"{self.container_name}/_container/{service}"

    def supports(self, action: Action) -> bool:
        return isinstance(action, (LoadNode, UnloadNode))

    def apply(self, action: Action) -> ExecutionResult:
        if isinstance(action, LoadNode):
            return self._load_node(action)
        if isinstance(action, UnloadNode):
            return self._unload_node(action)
        raise ReconcileError(f"ComponentContainerExecutor does not support {action.type}")

    def _load_node(self, action: LoadNode) -> ExecutionResult:
        srv_type = _import_srv("composition_interfaces.srv", "LoadNode")
        request = srv_type.Request()
        request.package_name = action.package or ""
        request.plugin_name = action.executable or ""
        request.node_name = action.node
        _set_request_field(request, ("node_namespace",), "")
        _set_request_field(request, ("log_level",), 0)
        if action.params and _set_request_field(
            request, ("parameters",), _make_ros_parameters(action.params)
        ):
            pass
        service_name = self._container_service("load_node")
        response = self._call_service(service_name, srv_type, request)
        _ensure_response_ok(response, f"LoadNode '{action.node}'")
        unique_id = int(getattr(response, "unique_id", 0) or 0)
        self._unique_ids[action.node] = unique_id
        return ExecutionResult(
            action_type=action.type,
            success=True,
            target=action.node,
            detail=f"loaded via {service_name} (unique_id={unique_id})",
        )

    def _unload_node(self, action: UnloadNode) -> ExecutionResult:
        unique_id = self._unique_ids.get(action.node)
        if unique_id is None:
            raise ReconcileError(
                f"No known component unique_id for node '{action.node}'; cannot unload"
            )
        srv_type = _import_srv("composition_interfaces.srv", "UnloadNode")
        request = srv_type.Request()
        request.unique_id = unique_id
        service_name = self._container_service("unload_node")
        response = self._call_service(service_name, srv_type, request)
        _ensure_response_ok(response, f"UnloadNode '{action.node}'")
        del self._unique_ids[action.node]
        return ExecutionResult(
            action_type=action.type,
            success=True,
            target=action.node,
            detail=f"unloaded via {service_name} (unique_id={unique_id})",
        )


class ControllerManagerExecutor(_RosExecutorBase):
    """Manage controllers via ``controller_manager_msgs`` services."""

    def __init__(
        self,
        node: Any,
        *,
        controller_manager: str = "/controller_manager",
        timeout: float = 5.0,
        activate_after_load: bool = True,
        deactivate_before_unload: bool = True,
        reactivate_on_update: bool = True,
        external_spin: bool = False,
    ) -> None:
        super().__init__(node, timeout=timeout, external_spin=external_spin)
        self.reactivate_on_update = reactivate_on_update
        self.controller_manager = controller_manager.rstrip("/") or "/controller_manager"
        self.activate_after_load = activate_after_load
        self.deactivate_before_unload = deactivate_before_unload

    def _manager_service(self, service: str) -> str:
        return f"{self.controller_manager}/{service}"

    def supports(self, action: Action) -> bool:
        return isinstance(action, SwitchController)

    def apply(self, action: Action) -> ExecutionResult:
        if not isinstance(action, SwitchController):
            raise ReconcileError(
                f"ControllerManagerExecutor does not support {action.type}"
            )
        if action.operation == "load":
            detail = self._load_controller(action)
        elif action.operation == "unload":
            detail = self._unload_controller(action)
        else:
            detail = self._update_controller(action)
        return ExecutionResult(
            action_type=action.type,
            success=True,
            target=action.controller,
            detail=detail,
        )

    def _load_controller(self, action: SwitchController) -> str:
        srv_type = _import_srv("controller_manager_msgs.srv", "LoadController")
        request = srv_type.Request()
        request.name = action.controller
        if action.controller_type:
            _set_request_field(
                request,
                ("type", "controller_type"),
                action.controller_type,
            )
        service_name = self._manager_service("load_controller")
        response = self._call_service(service_name, srv_type, request)
        _ensure_response_ok(response, f"LoadController '{action.controller}'")
        if self.activate_after_load:
            self._configure_controller(action.controller)
            self._switch_controller(activate=[action.controller], deactivate=[])
        return f"loaded controller '{action.controller}'"

    def _configure_controller(self, controller: str) -> None:
        srv_type = _import_srv(
            "controller_manager_msgs.srv", "ConfigureController"
        )
        request = srv_type.Request()
        request.name = controller
        service_name = self._manager_service("configure_controller")
        response = self._call_service(service_name, srv_type, request)
        _ensure_response_ok(response, f"ConfigureController '{controller}'")

    def _unload_controller(self, action: SwitchController) -> str:
        if self.deactivate_before_unload:
            self._switch_controller(activate=[], deactivate=[action.controller])
        srv_type = _import_srv("controller_manager_msgs.srv", "UnloadController")
        request = srv_type.Request()
        request.name = action.controller
        service_name = self._manager_service("unload_controller")
        response = self._call_service(service_name, srv_type, request)
        _ensure_response_ok(response, f"UnloadController '{action.controller}'")
        return f"unloaded controller '{action.controller}'"

    def _update_controller(self, action: SwitchController) -> str:
        changed = {
            key: value
            for key, value in action.params.items()
            if action.previous.get(key, _MISSING) != value
        }
        detail_parts: list[str] = []
        if changed:
            self._set_controller_parameters(action.controller, changed)
            detail_parts.append(
                "updated parameters: " + ", ".join(sorted(changed))
            )
        removed = sorted(set(action.previous) - set(action.params))
        if removed:
            detail_parts.append(
                "removed parameters not live-deletable: " + ", ".join(removed)
            )
        if self.reactivate_on_update:
            self._switch_controller(activate=[], deactivate=[action.controller])
            self._switch_controller(activate=[action.controller], deactivate=[])
            detail_parts.append("reactivated controller")
        if not detail_parts:
            return f"no changes for controller '{action.controller}'"
        return f"reconfigured controller '{action.controller}': " + "; ".join(
            detail_parts
        )

    def _set_controller_parameters(
        self, controller: str, params: dict[str, Any]
    ) -> None:
        srv_type = _import_srv("rcl_interfaces.srv", "SetParameters")
        request = srv_type.Request()
        ordered = {key: params[key] for key in sorted(params)}
        request.parameters = _make_ros_parameters(ordered)
        service_name = f"/{controller.strip('/')}/set_parameters"
        response = self._call_service(service_name, srv_type, request)
        results = getattr(response, "results", None)
        if isinstance(results, list):
            for (key, _value), result in zip(ordered.items(), results, strict=False):
                if hasattr(result, "successful") and not bool(result.successful):
                    reason = getattr(result, "reason", "")
                    raise ReconcileError(
                        f"Setting parameter '{key}' on controller '{controller}' failed"
                        + (f": {reason}" if reason else "")
                    )
        elif hasattr(response, "success"):
            _ensure_response_ok(
                response, f"Setting parameters on controller '{controller}'"
            )
        else:
            raise ReconcileError(
                f"Setting parameters on controller '{controller}' returned no results"
            )

    def _switch_controller(
        self, *, activate: list[str], deactivate: list[str]
    ) -> Any:
        srv_type = _import_srv("controller_manager_msgs.srv", "SwitchController")
        request = srv_type.Request()
        request.activate_controllers = activate
        request.deactivate_controllers = deactivate
        strictness_cls = getattr(srv_type, "Request", object)
        _set_request_field(
            request,
            ("strictness",),
            int(getattr(strictness_cls, "STRICT", 2)),
        )
        _set_request_field(request, ("activate_asap",), True)
        service_name = self._manager_service("switch_controller")
        response = self._call_service(service_name, srv_type, request)
        _ensure_response_ok(response, f"SwitchController {activate}/{deactivate}")
        return response


class ManagedNodeExecutor(_RosExecutorBase):
    """Managed-node executor compatible with ``automatika_ros_sugar``.

    Uses sugarcoat's ``ReplaceTopic`` (``<node>/change_topic``) and
    ``ChangeParameter`` (``<node>/update_config_parameter``) services plus
    standard ``lifecycle_msgs`` transitions.

    Set ``node_name`` to target a single managed node. Alternatively pass
    ``managed_nodes`` to restrict topic rewiring to a subset of endpoints, or
    leave both unset to attempt rewiring of both edge endpoints.
    """

    def __init__(
        self,
        node: Any,
        *,
        node_name: str | None = None,
        managed_nodes: Sequence[str] | None = None,
        timeout: float = 5.0,
        sugarcoat_srv_module: str = "automatika_ros_sugar.srv",
        keep_alive: bool = True,
        external_spin: bool = False,
    ) -> None:
        super().__init__(node, timeout=timeout, external_spin=external_spin)
        self.node_name = node_name
        self.managed_nodes = set(managed_nodes) if managed_nodes is not None else None
        self.sugarcoat_srv_module = sugarcoat_srv_module
        self.keep_alive = keep_alive

    def supports(self, action: Action) -> bool:
        if isinstance(action, (UpdateParams, RestartNode)):
            return True
        return isinstance(action, RewireTopic) and action.kind == "topic"

    def apply(self, action: Action) -> ExecutionResult:
        if isinstance(action, UpdateParams):
            detail = self._update_params(action)
        elif isinstance(action, RewireTopic):
            detail = self._rewire_topic(action)
        elif isinstance(action, RestartNode):
            detail = self._restart_node(action)
        else:
            raise ReconcileError(f"ManagedNodeExecutor does not support {action.type}")
        return ExecutionResult(
            action_type=action.type,
            success=True,
            target=_action_target(action),
            detail=detail,
        )

    def _node_service(self, node_name: str, service: str) -> str:
        return f"/{node_name.strip('/')}/{service}"

    def _update_params(self, action: UpdateParams) -> str:
        srv_type = _import_srv(self.sugarcoat_srv_module, "ChangeParameter")
        applied: list[str] = []
        for key in sorted(action.params):
            value = action.params[key]
            request = srv_type.Request()
            request.name = key
            request.value = _encode_sugarcoat_value(value)
            _set_request_field(request, ("keep_alive",), self.keep_alive)
            service_name = self._node_service(action.node, "update_config_parameter")
            response = self._call_service(service_name, srv_type, request)
            _ensure_response_ok(response, f"ChangeParameter '{action.node}.{key}'")
            applied.append(key)
        detail = f"updated parameters on '{action.node}': {', '.join(applied)}"
        if action.removed_params:
            detail += f"; removed parameters not live-deletable: {action.removed_params}"
        return detail

    def _topic_endpoints(self, action: RewireTopic) -> list[tuple[str, bool]]:
        if self.node_name is not None:
            endpoints: list[tuple[str, bool]] = []
            if self.node_name == action.source:
                endpoints.append((action.source, True))
            if self.node_name == action.target and self.node_name != action.source:
                endpoints.append((action.target, False))
            if not endpoints:
                endpoints.append((self.node_name, self.node_name == action.source))
            return endpoints
        if self.managed_nodes is not None:
            result: list[tuple[str, bool]] = []
            if action.source in self.managed_nodes:
                result.append((action.source, True))
            if action.target in self.managed_nodes and action.target != action.source:
                result.append((action.target, False))
            return result
        endpoints = [(action.source, True)]
        if action.target != action.source:
            endpoints.append((action.target, False))
        return endpoints

    def _rewire_topic(self, action: RewireTopic) -> str:
        srv_type = _import_srv(self.sugarcoat_srv_module, "ReplaceTopic")
        new_topic = action.topic or action.old_topic
        if not new_topic:
            raise ReconcileError(
                f"RewireTopic for {action.source}->{action.target} has no topic"
            )

        def direction_value(output: bool) -> int:
            req_cls = srv_type.Request
            if output:
                return int(getattr(req_cls, "OUTPUT_TOPIC", 1))
            return int(getattr(req_cls, "INPUT_TOPIC", 0))

        calls: list[str] = []
        for endpoint, is_output in self._topic_endpoints(action):
            port_name = action.source_port if is_output else action.target_port
            if action.operation == "replace" and action.old_topic:
                old_name = action.old_topic
            else:
                old_name = port_name or action.port or new_topic
            request = srv_type.Request()
            request.direction = direction_value(is_output)
            request.old_name = old_name
            request.new_name = new_topic
            request.new_msg_type = action.msg_type or ""
            service_name = self._node_service(endpoint, "change_topic")
            response = self._call_service(service_name, srv_type, request)
            kind = "output" if is_output else "input"
            _ensure_response_ok(response, f"ReplaceTopic {kind} on '{endpoint}'")
            calls.append(f"{endpoint}:{kind}:{old_name}->{new_topic}")
        return "; ".join(calls) if calls else "no managed endpoints affected"

    def _restart_node(self, action: RestartNode) -> str:
        lifecycle_transition = _import_srv("lifecycle_msgs.msg", "Transition")
        srv_type = _import_srv("lifecycle_msgs.srv", "ChangeState")
        transitions = [
            ("TRANSITION_DEACTIVATE", 4),
            ("TRANSITION_CLEANUP", 2),
            ("TRANSITION_CONFIGURE", 1),
            ("TRANSITION_ACTIVATE", 3),
        ]
        service_name = self._node_service(action.node, "change_state")
        completed: list[str] = []
        for transition_name, default_id in transitions:
            request = srv_type.Request()
            request.transition.id = int(
                getattr(lifecycle_transition, transition_name, default_id)
            )
            if hasattr(request.transition, "label"):
                request.transition.label = transition_name.lower().replace(
                    "transition_", ""
                )
            response = self._call_service(service_name, srv_type, request)
            _ensure_response_ok(
                response, f"lifecycle {transition_name} on '{action.node}'"
            )
            completed.append(transition_name)
        return f"lifecycle restart '{action.node}': {', '.join(completed)}"


class TFAndDescriptionExecutor(_RosExecutorBase):
    """Publish static TF updates and update ``robot_description``."""

    def __init__(
        self,
        node: Any,
        *,
        robot_state_publisher_node: str = "/robot_state_publisher",
        timeout: float = 5.0,
        robot_description: str | None = None,
        graph: RobotGraphIR | None = None,
        external_spin: bool = False,
    ) -> None:
        super().__init__(node, timeout=timeout, external_spin=external_spin)
        self.robot_state_publisher_node = (
            robot_state_publisher_node.rstrip("/") or "/robot_state_publisher"
        )
        self._broadcaster: Any | None = None
        self._static_transforms: dict[str, dict[str, Any]] = {}
        self._robot_description = robot_description
        self._graph = graph
        if graph is not None:
            self.prepare(graph)

    def prepare(self, graph: RobotGraphIR) -> None:
        """Store the desired graph and render the URDF used by description updates."""
        self._graph = graph
        self._robot_description = render_urdf(graph)

    def supports(self, action: Action) -> bool:
        return isinstance(action, (UpdateTF, UpdateRobotDescription))

    def apply(self, action: Action) -> ExecutionResult:
        if isinstance(action, UpdateTF):
            detail = self._apply_tf(action)
        elif isinstance(action, UpdateRobotDescription):
            detail = self._apply_robot_description(action)
        else:
            raise ReconcileError(
                f"TFAndDescriptionExecutor does not support {action.type}"
            )
        return ExecutionResult(
            action_type=action.type,
            success=True,
            target=_action_target(action),
            detail=detail,
        )

    def _parse_vec(
        self, value: Any, *, node_name: str, field_name: str, default: tuple[float, float, float]
    ) -> tuple[float, float, float]:
        if value is None:
            return default
        try:
            return parse_spatial(value, field_name=field_name)
        except ValueError as exc:
            raise ReconcileError(f"UpdateTF for '{node_name}': {exc}") from exc

    def _apply_tf(self, action: UpdateTF) -> str:
        if action.operation == "remove":
            frame_id = action.old_frame_id or action.frame_id
            if not frame_id:
                raise ReconcileError(f"UpdateTF remove for '{action.node}' has no frame_id")
            self._static_transforms.pop(frame_id, None)
            if self._static_transforms:
                self._broadcast_static_transforms(list(self._static_transforms.values()))
            return f"removed static transform frame '{frame_id}'"
        frame_id = action.frame_id
        parent = action.parent
        if not frame_id or not parent:
            raise ReconcileError(
                f"UpdateTF {action.operation} for '{action.node}' requires frame_id and parent"
            )
        xyz = self._parse_vec(
            action.xyz,
            node_name=action.node,
            field_name="xyz",
            default=(0.0, 0.0, 0.0),
        )
        rpy = self._parse_vec(
            action.rpy,
            node_name=action.node,
            field_name="rpy",
            default=(0.0, 0.0, 0.0),
        )
        spec = {
            "node": action.node,
            "frame_id": frame_id,
            "parent": parent,
            "xyz": list(xyz),
            "rpy": list(rpy),
        }
        self._static_transforms[frame_id] = spec
        self._broadcast_static_transforms(list(self._static_transforms.values()))
        return f"{action.operation} static transform {parent} -> {frame_id}"

    def _broadcast_static_transforms(self, specs: list[dict[str, Any]]) -> None:
        """Publish static transforms via tf2_ros.StaticTransformBroadcaster."""
        if not specs:
            return
        tf2_ros = import_ros("tf2_ros", context="StaticTransformBroadcaster")
        transform_cls = _import_srv("geometry_msgs.msg", "TransformStamped")
        if self._broadcaster is None:
            self._broadcaster = tf2_ros.StaticTransformBroadcaster(self.node)
        messages: list[Any] = []
        for spec in specs:
            message = transform_cls()
            message.header.frame_id = str(spec["parent"])
            message.child_frame_id = str(spec["frame_id"])
            xyz = spec["xyz"]
            rpy = spec["rpy"]
            message.transform.translation.x = float(xyz[0])
            message.transform.translation.y = float(xyz[1])
            message.transform.translation.z = float(xyz[2])
            qx, qy, qz, qw = _rpy_to_quaternion(
                float(rpy[0]), float(rpy[1]), float(rpy[2])
            )
            message.transform.rotation.x = qx
            message.transform.rotation.y = qy
            message.transform.rotation.z = qz
            message.transform.rotation.w = qw
            messages.append(message)
        self._broadcaster.sendTransform(messages)

    def _apply_robot_description(self, action: UpdateRobotDescription) -> str:
        description = self._robot_description
        if description is None and self._graph is not None:
            description = render_urdf(self._graph)
            self._robot_description = description
        if description is None:
            raise ReconcileError(
                "UpdateRobotDescription requires a prepared desired graph or "
                "robot_description text"
            )
        self._set_robot_description(description)
        return f"updated robot_description for '{action.robot_name or 'robot'}'"

    def _set_robot_description(self, description: str) -> None:
        srv_type = _import_srv("rcl_interfaces.srv", "SetParameters")
        request = srv_type.Request()
        request.parameters = _make_ros_parameters({"robot_description": description})
        service_name = f"{self.robot_state_publisher_node}/set_parameters"
        response = self._call_service(service_name, srv_type, request)
        results = getattr(response, "results", None)
        if isinstance(results, list):
            for result in results:
                if hasattr(result, "successful") and not bool(result.successful):
                    reason = getattr(result, "reason", "")
                    raise ReconcileError(
                        "Setting robot_description failed"
                        + (f": {reason}" if reason else "")
                    )
        elif hasattr(response, "success"):
            _ensure_response_ok(response, "Setting robot_description")


def _coerce_executor_list(executors: Sequence[Executor] | Executor) -> list[Executor]:
    if isinstance(executors, (list, tuple)):
        return [cast(Executor, item) for item in executors]
    return [cast(Executor, executors)]


def apply_plan(
    plan: ReconcilePlan,
    executors: Sequence[Executor] | Executor,
    *,
    stop_on_error: bool = True,
) -> list[ExecutionResult]:
    """Apply each action in ``plan`` to the first supporting executor.

    Errors are surfaced as ``ExecutionResult(success=False, detail=...)`` and
    never swallowed. With ``stop_on_error`` processing stops at the first
    failure.
    """
    executor_list = _coerce_executor_list(executors)
    results: list[ExecutionResult] = []
    for action in plan.actions:
        executor = next((ex for ex in executor_list if ex.supports(action)), None)
        if executor is None:
            result = ExecutionResult(
                action_type=action.type,
                success=False,
                target=_action_target(action),
                detail="No executor supports this action",
            )
        else:
            try:
                result = executor.apply(action)
            except Exception as exc:
                result = ExecutionResult(
                    action_type=action.type,
                    success=False,
                    target=_action_target(action),
                    detail=f"{type(exc).__name__}: {exc}",
                )
        results.append(result)
        if not result.success and stop_on_error:
            break
    return results


def dispatch(
    plan: ReconcilePlan,
    executors: Sequence[Executor] | Executor,
    *,
    stop_on_error: bool = True,
) -> list[ExecutionResult]:
    """Alias for :func:`apply_plan`."""
    return apply_plan(plan, executors, stop_on_error=stop_on_error)


# Kept for callers/tests that want to inject a custom service-call helper.
ServiceCaller = Callable[[str, Any, Any], Any]
