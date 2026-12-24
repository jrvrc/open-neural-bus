"""Standardized pre-decode grounding and post-decode sanity firewall (``onb.grounding.v1``).

Plane 2 (pre-decode) and Plane 4 (post-decode) share one small contract:

``scatter_and_extract(raw_input) -> GroundedBatch``
    Opt-in micro-task decomposition (parallel ``[M]`` scatter or sequential
    Stage-2 zoom), candidate symbols/frames, and metadata.

``sanity_gate(decoded_outputs, raw_input, grounded_batch) -> GroundingResult``
    Typed post-decode errors classified as ``grounding_fail``, ``bounds_fail``
    or ``coverage_fail`` with deterministic ``blame_ids`` for pre-solver blame
    filtering.

:class:`PassThroughGrounding` is the zero-cost default for pure chat / ``.nmod``
cartridges: Planes 2 and 4 are bypassed with no token or latency overhead.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Protocol, Sequence, Tuple, runtime_checkable

GROUNDING_SCHEMA = "onb.grounding.v1"
ERROR_GROUNDING = "grounding_fail"
ERROR_BOUNDS = "bounds_fail"
ERROR_COVERAGE = "coverage_fail"
GROUNDING_ERROR_TYPES = (ERROR_GROUNDING, ERROR_BOUNDS, ERROR_COVERAGE)


@dataclass(frozen=True)
class GroundingIssue:
    """One typed grounding/sanity failure."""

    kind: str
    message: str
    blame_ids: Tuple[str, ...] = ()
    details: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.kind not in GROUNDING_ERROR_TYPES:
            raise ValueError(
                f"unknown grounding error kind {self.kind!r}; "
                f"expected one of {GROUNDING_ERROR_TYPES}"
            )
        object.__setattr__(
            self, "blame_ids", tuple(str(v) for v in (self.blame_ids or ()))
        )
        object.__setattr__(self, "details", dict(self.details or {}))

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "message": self.message,
            "blame_ids": list(self.blame_ids),
            "details": dict(self.details),
        }


@dataclass
class GroundedBatch:
    """Result of pre-decode grounding/scatter extraction."""

    raw_input: Any
    micro_tasks: Tuple[Any, ...] = ()
    symbols: Tuple[Any, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)
    schema: str = GROUNDING_SCHEMA

    def __post_init__(self) -> None:
        if not isinstance(self.micro_tasks, tuple):
            self.micro_tasks = tuple(self.micro_tasks or ())
        if not isinstance(self.symbols, tuple):
            self.symbols = tuple(self.symbols or ())
        self.metadata = dict(self.metadata or {})

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "micro_tasks": list(self.micro_tasks),
            "symbols": list(self.symbols),
            "metadata": dict(self.metadata),
        }


@dataclass
class GroundingResult:
    """Typed post-decode sanity gate result."""

    ok: bool
    errors: Tuple[GroundingIssue, ...] = ()
    blame_ids: Tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)
    schema: str = GROUNDING_SCHEMA

    def __post_init__(self) -> None:
        if not isinstance(self.errors, tuple):
            self.errors = tuple(self.errors or ())
        if not self.blame_ids:
            ids: list[str] = []
            for issue in self.errors:
                for blame in issue.blame_ids:
                    if blame not in ids:
                        ids.append(blame)
            self.blame_ids = tuple(ids)
        else:
            self.blame_ids = tuple(str(v) for v in self.blame_ids)
        self.metadata = dict(self.metadata or {})

    @property
    def error_types(self) -> Tuple[str, ...]:
        return tuple(dict.fromkeys(str(e.kind) for e in self.errors))

    def by_type(self, kind: str) -> Tuple[GroundingIssue, ...]:
        return tuple(e for e in self.errors if e.kind == kind)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "ok": bool(self.ok),
            "errors": [e.to_dict() for e in self.errors],
            "error_types": list(self.error_types),
            "blame_ids": list(self.blame_ids),
            "metadata": dict(self.metadata),
        }


@runtime_checkable
class GroundingContract(Protocol):
    """Plane 2 + Plane 4 grounding contract protocol."""

    schema: str

    def scatter_and_extract(self, raw_input: Any) -> GroundedBatch: ...

    def sanity_gate(
        self,
        decoded_outputs: Any,
        raw_input: Any,
        grounded_batch: GroundedBatch,
    ) -> GroundingResult: ...


class PassThroughGrounding:
    """Zero-cost no-op grounding for pure chat / ``.nmod`` cartridges."""

    schema = GROUNDING_SCHEMA
    pass_through = True
    is_noop = True

    def scatter_and_extract(self, raw_input: Any) -> GroundedBatch:
        return GroundedBatch(
            raw_input=raw_input,
            micro_tasks=(),
            symbols=(),
            metadata={"pass_through": True},
        )

    def sanity_gate(
        self,
        decoded_outputs: Any,
        raw_input: Any,
        grounded_batch: GroundedBatch,
    ) -> GroundingResult:
        return GroundingResult(
            ok=True,
            errors=(),
            blame_ids=(),
            metadata={"pass_through": True},
        )


__all__ = [
    "GROUNDING_SCHEMA",
    "ERROR_GROUNDING",
    "ERROR_BOUNDS",
    "ERROR_COVERAGE",
    "GROUNDING_ERROR_TYPES",
    "GroundingIssue",
    "GroundedBatch",
    "GroundingResult",
    "GroundingContract",
    "PassThroughGrounding",
]
