"""Runtime reconciler for graph2ros.

The pure-Python ``Reconciler``/``ReconcileSession`` pieces work without ROS 2
and are unit-testable with mock executors. ``create_reconciler_node`` and
``main`` lazily import ``rclpy`` only when the ROS 2 node is actually built.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import ValidationError as PydanticValidationError

from ..catalog import DeviceCatalog, load_catalog, resolve_graph
from ..diff import ReconcilePlan, diff_graphs
from ..dot_loader import load_dot
from ..errors import ReconcileError
from ..ir import RobotGraphIR
from ..validator import validate_graph
from .executors import (
    ComponentContainerExecutor,
    ControllerManagerExecutor,
    ExecutionResult,
    Executor,
    LoggingExecutor,
    ManagedNodeExecutor,
    TFAndDescriptionExecutor,
    apply_plan,
)


def load_snapshot(
    path: str | Path,
    *,
    catalog: DeviceCatalog | None = None,
    catalog_path: str | Path | None = None,
    allow_unknown_kinds: bool = False,
) -> RobotGraphIR:
    """Load and validate a DOT or manifest JSON snapshot."""
    snapshot_path = Path(path)
    resolved_catalog = catalog if catalog is not None else load_catalog(catalog_path)
    suffix = snapshot_path.suffix.lower()
    if suffix in {".dot", ".gv"}:
        raw = load_dot(snapshot_path)
        graph = resolve_graph(raw, resolved_catalog)
    elif suffix == ".json":
        try:
            text = snapshot_path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ReconcileError(
                f"Unable to read snapshot {snapshot_path}: {exc}"
            ) from exc
        try:
            graph = RobotGraphIR.model_validate_json(text)
        except PydanticValidationError as exc:
            raise ReconcileError(f"Invalid manifest {snapshot_path}: {exc}") from exc
    else:
        raise ReconcileError(
            f"Unsupported snapshot {snapshot_path}: expected .dot/.gv or .json manifest"
        )
    report = validate_graph(
        graph,
        catalog=resolved_catalog,
        allow_unknown_kinds=allow_unknown_kinds,
    )
    if not report.valid:
        details = "\n".join(str(issue) for issue in report.errors)
        raise ReconcileError(f"Invalid snapshot {snapshot_path}:\n{details}")
    return graph


@dataclass
class ReconcileRecord:
    """History entry for one applied plan."""

    plan: ReconcilePlan
    results: list[ExecutionResult]
    applied: bool


@dataclass
class ReconcileSession:
    """Pure-Python stateful reconciler session holding the current snapshot."""

    current: RobotGraphIR
    executors: list[Executor] = field(default_factory=list)
    history: list[ReconcileRecord] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.current = self.current.model_copy(deep=True)
        self.executors = list(self.executors)

    def apply_desired(
        self,
        desired: RobotGraphIR,
        *,
        stop_on_error: bool = True,
    ) -> tuple[ReconcilePlan, list[ExecutionResult]]:
        """Diff current vs desired, prepare stateful executors, and apply the plan."""
        for executor in self.executors:
            prepare = getattr(executor, "prepare", None)
            if callable(prepare):
                prepare(desired)
        plan = diff_graphs(self.current, desired)
        results = apply_plan(plan, self.executors, stop_on_error=stop_on_error)
        applied = all(result.success for result in results)
        if applied:
            self.current = desired.model_copy(deep=True)
        self.history.append(ReconcileRecord(plan=plan, results=results, applied=applied))
        return plan, results


class Reconciler:
    """Watches a DOT/manifest path and reconciles file changes live."""

    def __init__(
        self,
        manifest_path: str | Path,
        *,
        catalog_path: str | Path | None = None,
        allow_unknown_kinds: bool = False,
        executors: Sequence[Executor] | None = None,
        logger: Any | None = None,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.catalog_path = Path(catalog_path) if catalog_path is not None else None
        self.allow_unknown_kinds = allow_unknown_kinds
        self.logger = logger or logging.getLogger("graph2ros.reconciler")
        self._catalog = load_catalog(self.catalog_path)
        self.executors: list[Executor] = (
            list(executors) if executors is not None else [LoggingExecutor(self.logger)]
        )
        self.session: ReconcileSession | None = None
        self._last_digest: str | None = None

    def _digest(self) -> str:
        try:
            data = self.manifest_path.read_bytes()
        except OSError as exc:
            raise ReconcileError(
                f"Unable to read watched manifest {self.manifest_path}: {exc}"
            ) from exc
        return hashlib.sha256(data).hexdigest()

    @property
    def current(self) -> RobotGraphIR:
        if self.session is None:
            raise ReconcileError("Reconciler has not been initialized")
        return self.session.current

    def initialize(self) -> RobotGraphIR:
        """Load the initial manifest and create the reconcile session."""
        digest = self._digest()
        graph = load_snapshot(
            self.manifest_path,
            catalog=self._catalog,
            allow_unknown_kinds=self.allow_unknown_kinds,
        )
        self.session = ReconcileSession(graph, self.executors)
        self._last_digest = digest
        self.logger.info(
            f"graph2ros reconciler initialized from {self.manifest_path} "
            f"({len(graph.nodes)} nodes, {len(graph.edges)} edges)"
        )
        return graph

    def _log_results(
        self, plan: ReconcilePlan, results: list[ExecutionResult]
    ) -> None:
        if plan.is_empty:
            self.logger.info("Reconcile check complete: no changes")
            return
        for result in results:
            if result.success:
                self.logger.info(
                    f"applied {result.action_type} target={result.target}: {result.detail}"
                )
            else:
                self.logger.error(
                    f"failed {result.action_type} target={result.target}: {result.detail}"
                )

    def apply_snapshot(
        self, desired: RobotGraphIR, *, stop_on_error: bool = True
    ) -> tuple[ReconcilePlan, list[ExecutionResult]]:
        """Apply an already-loaded desired snapshot."""
        if self.session is None:
            self.initialize()
        assert self.session is not None
        plan, results = self.session.apply_desired(
            desired, stop_on_error=stop_on_error
        )
        self._log_results(plan, results)
        return plan, results

    def poll(self) -> tuple[ReconcilePlan, list[ExecutionResult]] | None:
        """Check the watched file and reconcile if its content changed."""
        if self.session is None:
            self.initialize()
            return None
        digest = self._digest()
        if digest == self._last_digest:
            return None
        # Record the attempted digest before parsing so an invalid file is not
        # re-logged on every timer tick until the file changes again.
        self._last_digest = digest
        desired = load_snapshot(
            self.manifest_path,
            catalog=self._catalog,
            allow_unknown_kinds=self.allow_unknown_kinds,
        )
        return self.apply_snapshot(desired)


def default_executor_factory(node: Any) -> list[Executor]:
    """Build the standard concrete ROS 2 executors for a node."""
    return [
        ComponentContainerExecutor(node),
        ControllerManagerExecutor(node),
        ManagedNodeExecutor(node),
        TFAndDescriptionExecutor(node),
    ]


def create_reconciler_node(
    manifest_path: str | Path,
    *,
    node_name: str = "graph2ros_reconciler",
    catalog_path: str | Path | None = None,
    allow_unknown_kinds: bool = False,
    poll_interval: float = 1.0,
    executors: Sequence[Executor] | None = None,
    dry_run: bool = False,
    executor_factory: Callable[[Any], Sequence[Executor]] | None = None,
) -> Any:
    """Create and initialize the ROS 2 reconciler node (lazy ``rclpy`` import)."""
    from rclpy.node import Node  # noqa: PLC0415 - intentional lazy ROS import

    selected_executors = list(executors) if executors is not None else None

    class ReconcilerNode(Node):  # type: ignore[misc]
        def __init__(self) -> None:
            super().__init__(node_name)
            # Service calls run on a worker thread while rclpy spins this node
            # on the main thread. Executors use event-based future waits in
            # that mode instead of nested rclpy.spin_until_future_complete().
            self._graph2ros_worker_thread = True
            if selected_executors is not None:
                runtime_executors: list[Executor] = list(selected_executors)
            elif dry_run:
                runtime_executors = [LoggingExecutor(self.get_logger())]
            elif executor_factory is not None:
                runtime_executors = list(executor_factory(self))
            else:
                runtime_executors = default_executor_factory(self)

            self.reconciler = Reconciler(
                manifest_path,
                catalog_path=catalog_path,
                allow_unknown_kinds=allow_unknown_kinds,
                executors=runtime_executors,
                logger=self.get_logger(),
            )
            self.reconciler.initialize()
            self._poll_lock = threading.Lock()
            self._poll_thread: threading.Thread | None = None
            self.timer = self.create_timer(poll_interval, self._poll)

        def _poll(self) -> None:
            # Never block the ROS executor callback on synchronous service
            # calls; run each poll in a daemon worker thread and ignore timer
            # ticks while a poll is still in flight.
            with self._poll_lock:
                if self._poll_thread is not None and self._poll_thread.is_alive():
                    return
                worker = threading.Thread(
                    target=self._poll_worker,
                    name="graph2ros-reconciler-poll",
                    daemon=True,
                )
                self._poll_thread = worker
                worker.start()

        def _poll_worker(self) -> None:
            try:
                self.reconciler.poll()
            except Exception as exc:
                self.get_logger().error(
                    f"graph2ros reconcile poll failed: {type(exc).__name__}: {exc}"
                )

    return ReconcilerNode()


def _build_reconciler_node_class() -> type[Any]:
    """Create a concrete ``ReconcilerNode`` class lazily (requires ``rclpy``)."""
    from rclpy.node import Node  # noqa: PLC0415

    class LazyReconcilerNode(Node):  # type: ignore[misc]
        """Base ROS 2 node class loading watcher settings from node parameters."""

        def __init__(self) -> None:
            super().__init__("graph2ros_reconciler")
            self.get_logger().info(
                "Use create_reconciler_node(...) to configure the watched manifest path."
            )

    return LazyReconcilerNode


def __getattr__(name: str) -> Any:
    """Expose ``ReconcilerNode`` without importing rclpy at module import time."""
    if name == "ReconcilerNode":
        return _build_reconciler_node_class()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for running the ROS 2 reconciler node."""
    parser = argparse.ArgumentParser(
        description="Watch a graph2ros manifest/DOT snapshot and reconcile ROS 2 live."
    )
    parser.add_argument("manifest", help="Path to robot_manifest.json or robot.dot")
    parser.add_argument("--catalog", default=None, help="Optional user catalog YAML")
    parser.add_argument(
        "--allow-unknown-kinds",
        action="store_true",
        help="Permit node kinds not present in the Device Catalog",
    )
    parser.add_argument(
        "--poll-interval", type=float, default=1.0, help="File poll interval in seconds"
    )
    parser.add_argument("--node-name", default="graph2ros_reconciler")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Log actions via LoggingExecutor without calling ROS 2 services",
    )
    args = parser.parse_args(argv)

    rclpy = import_ros_runtime()
    rclpy.init(args=None)
    node = create_reconciler_node(
        args.manifest,
        node_name=args.node_name,
        catalog_path=args.catalog,
        allow_unknown_kinds=args.allow_unknown_kinds,
        poll_interval=args.poll_interval,
        dry_run=args.dry_run,
    )
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:  # pragma: no cover - interactive shutdown
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


def import_ros_runtime() -> Any:
    """Lazily import rclpy for the reconciler CLI."""
    try:
        import rclpy
    except ImportError as exc:
        raise ReconcileError(
            "rclpy is required to run the graph2ros ROS 2 reconciler. "
            "Source a ROS 2 environment first."
        ) from exc
    return rclpy


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
