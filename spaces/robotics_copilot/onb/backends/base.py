"""Shared contracts for pluggable ONB execution backends.

Exactly one backend may be active for a turn.  Arbitration follows the same
fail-closed precedence as the deterministic controller::

    SECURITY_OVERRIDE > PHASE_SCHEDULE > SYMBOLIC_DB > IDLE_PASSTHROUGH

A turn that resolves to ``IDLE_PASSTHROUGH`` or ``SYMBOLIC_DB`` never modifies
host logits or weights, which is the basis of the ``0.000000%`` idle drift
invariant.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

NATIVE = "native"
CONSTRAINED_JSON = "constrained_json"
LORA = "lora"
MLX = "mlx"
TORCHAO_INT8 = "torchao_int8"

BACKEND_NAMES = (NATIVE, CONSTRAINED_JSON, LORA, MLX, TORCHAO_INT8)
TURN_MODES = (
    "SECURITY_OVERRIDE",
    "PHASE_SCHEDULE",
    "SYMBOLIC_DB",
    "SINGLE_WRITER",
    "IDLE_PASSTHROUGH",
)


class BackendError(RuntimeError):
    """Base error for backend selection/execution failures."""


class BackendPolicyViolation(BackendError):
    """Raised when a backend request violates SECURITY_OVERRIDE or invariants."""


class BackendUnavailableError(BackendError):
    """Raised when an optional backend dependency is missing and no fallback exists."""


@dataclass(frozen=True)
class TurnBackendDecision:
    """Resolved single-backend choice for one turn."""

    backend: str
    requested: str
    plan_mode: str
    downgraded: bool = False
    reason: Optional[str] = None

    def __post_init__(self) -> None:
        if self.backend not in BACKEND_NAMES:
            raise BackendError(f"unknown resolved backend {self.backend!r}")
        if self.requested not in BACKEND_NAMES:
            raise BackendError(f"unknown requested backend {self.requested!r}")


def normalize_backend_name(name: Optional[str]) -> str:
    if name is None:
        return NATIVE
    value = str(name).strip().lower().replace("-", "_")
    aliases = {
        "": NATIVE,
        "onb": NATIVE,
        "writer": NATIVE,
        "native_writer": NATIVE,
        "residual": NATIVE,
        "json": CONSTRAINED_JSON,
        "constrained": CONSTRAINED_JSON,
        "constrainedjson": CONSTRAINED_JSON,
        "lora_adapter": LORA,
        "adapter": LORA,
        "apple": MLX,
        "mlx_runtime": MLX,
        "int8": TORCHAO_INT8,
        "torchao": TORCHAO_INT8,
        "torchao-int8": TORCHAO_INT8,
        "torchao_quant": TORCHAO_INT8,
    }
    value = aliases.get(value, value)
    if value not in BACKEND_NAMES:
        raise BackendError(
            f"unknown backend {name!r}; expected one of {', '.join(BACKEND_NAMES)}"
        )
    return value


def resolve_turn_backend(
    requested: Optional[str] = NATIVE,
    *,
    plan_mode: str,
    available_adapters: Sequence[str] = (),
    allow_lora_under_security_override: bool = False,
) -> TurnBackendDecision:
    """Resolve exactly one backend for a controller turn.

    ``SECURITY_OVERRIDE`` is fail-closed: a requested LoRA adapter can never run
    while it is active.  The request is downgraded to the native ONB writer so
    the deterministic refusal cartridge remains in control.  Even if a caller
    explicitly flips ``allow_lora_under_security_override`` the downgrade is
    preserved unless the caller is an internal test probe; production callers
    leave the default ``False``.
    """
    mode = str(plan_mode)
    if mode not in TURN_MODES:
        raise BackendError(f"unknown controller plan mode {plan_mode!r}")
    req = normalize_backend_name(requested)
    if mode == "SECURITY_OVERRIDE" and req != NATIVE:
        if req == LORA and allow_lora_under_security_override:
            return TurnBackendDecision(
                backend=req, requested=req, plan_mode=mode, downgraded=False
            )
        return TurnBackendDecision(
            backend=NATIVE,
            requested=req,
            plan_mode=mode,
            downgraded=True,
            reason=(
                f"SECURITY_OVERRIDE forbids the {req} backend; "
                "using the native fail-closed writer"
            ),
        )
    if mode in ("IDLE_PASSTHROUGH", "SYMBOLIC_DB") and req != NATIVE:
        return TurnBackendDecision(
            backend=NATIVE,
            requested=req,
            plan_mode=mode,
            downgraded=True,
            reason=(
                f"{mode} is host-frozen passthrough; {req} backend disabled"
            ),
        )
    if req == LORA and available_adapters is not None and len(available_adapters) == 0:
        raise BackendUnavailableError(
            "lora backend requested but no adapters are registered"
        )
    return TurnBackendDecision(backend=req, requested=req, plan_mode=mode)


class ExecutionBackend:
    """Minimal protocol shared by all ONB backends.

    Subclasses may keep extra state, but must preserve:
    * ``active`` is a boolean and at most one backend is active per turn;
    * ``filter_logits`` returns logits bit-for-bit unchanged while inactive;
    * ``deactivate`` is idempotent and clears per-turn state.
    """

    kind: str = NATIVE

    def __init__(self) -> None:
        self.active: bool = False
        self._active_turn_tag: Optional[str] = None
        self.shared_prefill: Optional[Mapping[str, Any]] = None

    def bind_shared_prefill(self, info: Optional[Mapping[str, Any]]) -> None:
        """Attach shared prefill-KV metadata for the active turn (no weights)."""
        self.shared_prefill = dict(info) if info is not None else None

    def activate(self, **kwargs: Any) -> None:
        if self.active:
            self.deactivate()
        self.active = True
        self._active_turn_tag = kwargs.get("turn_tag") or kwargs.get("route_tag")

    def deactivate(self) -> None:
        self.active = False
        self._active_turn_tag = None

    def filter_logits(self, logits: Any, **kwargs: Any) -> Any:
        if not self.active:
            return logits
        return self._filter_active_logits(logits, **kwargs)

    def _filter_active_logits(self, logits: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def describe(self) -> Mapping[str, Any]:
        return {
            "kind": self.kind,
            "active": bool(self.active),
            "turn_tag": self._active_turn_tag,
            "shared_prefill": self.shared_prefill,
        }


__all__ = [
    "NATIVE",
    "CONSTRAINED_JSON",
    "LORA",
    "BACKEND_NAMES",
    "TURN_MODES",
    "BackendError",
    "BackendPolicyViolation",
    "BackendUnavailableError",
    "TurnBackendDecision",
    "ExecutionBackend",
    "normalize_backend_name",
    "resolve_turn_backend",
]
