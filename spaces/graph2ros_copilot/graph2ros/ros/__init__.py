"""Optional ROS 2 runtime layer for graph2ros.

This package must be importable without ROS 2 installed. Every ``rclpy`` and
ROS 2 interface import happens lazily inside methods/factories.
"""

from __future__ import annotations

from .executors import (
    ComponentContainerExecutor,
    ControllerManagerExecutor,
    ExecutionResult,
    Executor,
    LoggingExecutor,
    ManagedNodeExecutor,
    TFAndDescriptionExecutor,
    apply_plan,
    import_ros,
)

__all__ = [
    "ComponentContainerExecutor",
    "ControllerManagerExecutor",
    "ExecutionResult",
    "Executor",
    "LoggingExecutor",
    "ManagedNodeExecutor",
    "TFAndDescriptionExecutor",
    "apply_plan",
    "import_ros",
]
