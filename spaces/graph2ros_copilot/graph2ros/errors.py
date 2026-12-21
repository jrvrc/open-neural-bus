"""Shared exception types for graph2ros."""

from __future__ import annotations


class Graph2RosError(Exception):
    """Base class for user-facing graph2ros errors."""


class DotLoaderError(Graph2RosError):
    """Raised when Graphviz cannot be invoked or its JSON cannot be interpreted."""


class DotSyntaxError(DotLoaderError):
    """Raised when the Graphviz ``dot`` CLI rejects a DOT file."""

    def __init__(self, message: str, *, stderr: str = "", returncode: int = 1) -> None:
        super().__init__(message)
        self.stderr = stderr
        self.returncode = returncode


class CatalogError(Graph2RosError):
    """Raised when a Device Catalog cannot be loaded or merged."""


class ValidationError(Graph2RosError):
    """Raised when a RobotGraphIR fails semantic validation."""


class GenerationError(Graph2RosError):
    """Raised when static artifact generation fails."""


class ReconcileError(Graph2RosError):
    """Raised when a reconcile plan cannot be computed or executed."""
