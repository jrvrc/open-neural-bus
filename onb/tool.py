"""Standardized symbolic tool boundary (``onb.tool.v1``).

A cartridge tool (Z3 solver, CAD kernel, ROS 2 validator, ...) implements
:class:`SymbolicTool` and returns a single immutable :class:`ToolOutcome` with
the standard shape ``{status, blame_ids, facts_json, diagnostics}``.  The
controller/blackboard consumes ``status``/``blame_ids``/``facts_json`` without
depending on solver-specific result fields.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Tuple

TOOL_SCHEMA = "onb.tool.v1"


@dataclass(frozen=True)
class ToolOutcome:
    """Uniform outcome of a symbolic tool invocation."""

    status: str
    blame_ids: Tuple[str, ...] = ()
    facts_json: Mapping[str, Any] = field(default_factory=dict)
    diagnostics: Mapping[str, Any] = field(default_factory=dict)
    schema: str = TOOL_SCHEMA

    def __post_init__(self) -> None:
        object.__setattr__(self, "status", str(self.status))
        object.__setattr__(
            self, "blame_ids", tuple(str(v) for v in (self.blame_ids or ()))
        )
        object.__setattr__(self, "facts_json", dict(self.facts_json or {}))
        object.__setattr__(self, "diagnostics", dict(self.diagnostics or {}))

    @property
    def ok(self) -> bool:
        return self.status in (
            "unique_sat",
            "ok",
            "pass",
            "verified",
            "sat",
            "success",
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "status": self.status,
            "blame_ids": list(self.blame_ids),
            "facts_json": dict(self.facts_json),
            "diagnostics": dict(self.diagnostics),
        }


class SymbolicTool(ABC):
    """Abstract deterministic tool boundary returning :class:`ToolOutcome`."""

    name: str = "symbolic_tool"
    schema: str = TOOL_SCHEMA

    @abstractmethod
    def invoke(
        self,
        payload: Any,
        *,
        context: Optional[Mapping[str, Any]] = None,
    ) -> ToolOutcome:
        """Run the tool deterministically and return a standardized outcome."""
        raise NotImplementedError

    def __call__(
        self,
        payload: Any,
        *,
        context: Optional[Mapping[str, Any]] = None,
    ) -> ToolOutcome:
        return self.invoke(payload, context=context)


__all__ = ["TOOL_SCHEMA", "ToolOutcome", "SymbolicTool"]
