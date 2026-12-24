"""Additive v2-ready composition primitives for ONB execution backends.

This module keeps the two orthogonal jobs of an active decode turn separate:

* **Modulator** — hidden-state / weight modulation during decode, e.g. the
  unmerged :class:`~onb.backends.lora.LoRABackend` scoped strictly to layers
  ``L+1..N`` (``upper_layers_only`` KV-cache policy; adapters are disabled
  during prefill and idle bypass).
* **Constraint** — logits constraints during decode, e.g. the dynamic
  :class:`~onb.backends.constrained_json.ConstrainedJSONBackend` XGrammar mask.

:class:`ComposedBackend` implements the existing :class:`ExecutionBackend`
protocol so existing ABI v1 backend selection (``constrained_json`` or
``lora``) and cartridges remain untouched.  During prefill the modulator is
forced OFF (host-frozen ``0..L`` prefill KV is reusable); :meth:`begin_decode`
activates the modulator only for generated tokens, while the constraint mask
is applied through :meth:`filter_logits`.  Idle turns never activate the
composed backend, preserving bit-for-bit logits identity
(``max_loss_diff == 0.0``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Protocol, Sequence, Tuple, runtime_checkable

import torch

from .base import (
    CONSTRAINED_JSON,
    BackendError,
    BackendPolicyViolation,
    ExecutionBackend,
)

MODULATOR_KIND_NONE = "none"
MODULATOR_KIND_NATIVE_WRITER = "native_writer"
MODULATOR_KIND_UNMERGED_LORA = "unmerged_lora"
MODULATOR_MODES = ("prefill_and_decode", "decode_only", "activated_lora")
CONSTRAINT_KIND_NONE = "none"
CONSTRAINT_KIND_STATIC_XGRAMMAR = "static_xgrammar"
CONSTRAINT_KIND_DYNAMIC_XGRAMMAR = "dynamic_xgrammar"


@runtime_checkable
class ModulatorHandle(Protocol):
    """Standardized activation modulator handle (``None`` or real backend)."""

    kind: str
    modulator_kind: str
    modulator_mode: str
    scope: str

    def activate(self, *args: Any, **kwargs: Any) -> Any: ...
    def deactivate(self) -> None: ...
    def filter_logits(self, logits: Any, **kwargs: Any) -> Any: ...


@runtime_checkable
class DecodeConstraint(Protocol):
    """Standardized logits constraint handle (``None`` or XGrammar)."""

    constraint_kind: str
    schema_contract: str

    def activate(self, *args: Any, **kwargs: Any) -> Any: ...
    def deactivate(self) -> None: ...
    def filter_logits(self, logits: Any, **kwargs: Any) -> Any: ...


def modulator_handle_kind(modulator: Any) -> str:
    if modulator is None:
        return MODULATOR_KIND_NONE
    explicit = getattr(modulator, "modulator_kind", None)
    if explicit:
        return str(explicit)
    kind = str(getattr(modulator, "kind", "") or "")
    if kind == "lora":
        return MODULATOR_KIND_UNMERGED_LORA
    if kind in ("native", "constrained_json"):
        return MODULATOR_KIND_NATIVE_WRITER
    return kind or "custom"


def decode_constraint_kind(constraint: Any) -> str:
    if constraint is None:
        return CONSTRAINT_KIND_NONE
    explicit = getattr(constraint, "constraint_kind", None)
    if explicit:
        return str(explicit)
    if str(getattr(constraint, "kind", "")) == CONSTRAINED_JSON:
        return CONSTRAINT_KIND_DYNAMIC_XGRAMMAR
    return "custom"


class _XGrammarConstraintProxy:
    """Shared implementation for static/dynamic XGrammar constraint handles."""

    constraint_kind = CONSTRAINT_KIND_DYNAMIC_XGRAMMAR
    schema_contract = "onb.schema.v2"

    def __init__(self, backend: Any = None, *, schema: Optional[Mapping[str, Any]] = None) -> None:
        if backend is None:
            from .constrained_json import ConstrainedJSONBackend

            backend = ConstrainedJSONBackend(provider="builtin")
        self.backend = backend
        self.static_schema = (
            None if schema is None else dict(schema)
        )
        self.active = False

    def activate(
        self,
        *,
        route_tag: Optional[str] = None,
        schema: Optional[Mapping[str, Any]] = None,
        base_schema: Optional[Mapping[str, Any]] = None,
        turn_tag: Optional[str] = None,
        **kwargs: Any,
    ) -> Any:
        chosen = schema
        if self.constraint_kind == CONSTRAINT_KIND_STATIC_XGRAMMAR:
            chosen = self.static_schema if self.static_schema is not None else schema
        result = self.backend.activate(
            route_tag=route_tag,
            schema=chosen,
            base_schema=base_schema,
            turn_tag=turn_tag,
        )
        self.active = bool(getattr(self.backend, "active", True))
        return result

    def deactivate(self) -> None:
        if hasattr(self.backend, "deactivate"):
            self.backend.deactivate()
        self.active = False

    def filter_logits(self, logits: Any, **kwargs: Any) -> Any:
        if not self.active:
            return logits
        return self.backend.filter_logits(logits, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.backend, name)

    def describe(self) -> Mapping[str, Any]:
        backend_desc = (
            dict(self.backend.describe())
            if hasattr(self.backend, "describe")
            else None
        )
        return {
            "kind": "constrained_json",
            "constraint_kind": self.constraint_kind,
            "schema_contract": self.schema_contract,
            "active": bool(self.active),
            "static_schema": self.static_schema is not None,
            "backend": backend_desc,
        }


class StaticXGrammar(_XGrammarConstraintProxy):
    """Fixed-schema XGrammar decode constraint."""

    constraint_kind = CONSTRAINT_KIND_STATIC_XGRAMMAR


class DynamicXGrammar(_XGrammarConstraintProxy):
    """Per-request dynamic XGrammar decode constraint."""

    constraint_kind = CONSTRAINT_KIND_DYNAMIC_XGRAMMAR


StaticXGrammarConstraint = StaticXGrammar
DynamicXGrammarConstraint = DynamicXGrammar


@dataclass(frozen=True)
class LayerLScope:
    """Explicit ``0 -> L`` frozen prefill + ``L+1..N`` adapter scope."""

    total_layers: int
    prefill_freeze_through: int
    layer_indices: Tuple[int, ...]
    upper_layer_start: int
    kv_cache_policy: str = "upper_layers_only"

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_layers": int(self.total_layers),
            "prefill_freeze_through": int(self.prefill_freeze_through),
            "layer_indices": [int(i) for i in self.layer_indices],
            "upper_layer_start": int(self.upper_layer_start),
            "kv_cache_policy": self.kv_cache_policy,
        }


def layer_l_scope(
    *,
    total_layers: int = 28,
    freeze_through: int = 16,
) -> LayerLScope:
    """Return the layer scope for a frozen ``0..L`` prefill trunk.

    For Qwen2.5-1.5B-Instruct (28 layers, ``L=16``) this yields adapter layers
    ``17..27`` and ``upper_layers_start=17``.  Layers ``0..16`` stay 100%
    frozen so the shared host-frozen prefill KV cache is preserved.
    """
    total = int(total_layers)
    freeze = int(freeze_through)
    if total <= 1:
        raise BackendError("total_layers must be >= 2")
    if freeze < 0 or freeze >= total - 1:
        raise BackendError(
            f"freeze_through={freeze} must satisfy 0 <= L < total_layers-1 ({total})"
        )
    start = freeze + 1
    return LayerLScope(
        total_layers=total,
        prefill_freeze_through=freeze,
        layer_indices=tuple(range(start, total)),
        upper_layer_start=start,
        kv_cache_policy="upper_layers_only",
    )


class ComposedBackend(ExecutionBackend):
    """Compose an optional weight modulator with an optional logits constraint.

    Both children are existing :class:`ExecutionBackend` instances.  The
    composite exposes a single ``active`` state, refuses activation under
    ``SECURITY_OVERRIDE``, never merges modulators, and forces modulation OFF
    during :meth:`prefill` (frozen host prefill).  ``begin_decode`` activates
    modulation for generated tokens; the constraint backend masks logits.
    """

    kind = CONSTRAINED_JSON

    def __init__(
        self,
        modulator: Optional[ExecutionBackend] = None,
        constraint: Optional[ExecutionBackend] = None,
        *,
        adapter_name: Optional[str] = None,
        kv_cache_policy: str = "upper_layers_only",
        name: str = "modulator_x_constraint",
        fork: Optional[Any] = None,
        tool: Any = None,
        grounding: Any = None,
    ) -> None:
        super().__init__()
        if modulator is None and constraint is None:
            raise BackendError("ComposedBackend requires a modulator and/or constraint backend")
        self.modulator = modulator
        self.constraint = constraint
        self.adapter_name = adapter_name
        self.kv_cache_policy = str(kv_cache_policy)
        self.composition_name = str(name)
        self._plan_mode: Optional[str] = None
        self._route_tag: Optional[str] = None
        self._last_modulation_decision: Any = None
        self._decode_modulation_active: bool = False
        self._fork: Optional[Any] = None
        self._completed_sensor_taps: Tuple[int, ...] = ()
        self._prefill_complete: bool = False
        self._active_tool: Any = tool
        self._active_grounding: Any = grounding
        self._direct_decode_fast_path: bool = self.should_direct_decode(
            tool=tool, grounding=grounding
        )
        if fork is not None:
            self.bind_fork(fork)
        if constraint is not None:
            self.kind = str(getattr(constraint, "kind", CONSTRAINED_JSON))
        elif modulator is not None:
            self.kind = str(getattr(modulator, "kind", CONSTRAINED_JSON))

    @property
    def modulator_handle(self) -> Any:
        return self.modulator

    @property
    def decode_constraint(self) -> Any:
        return self.constraint

    @property
    def fork_descriptor(self) -> Any:
        return self._fork

    def bind_fork(self, fork: Any) -> None:
        self._fork = fork
        self._completed_sensor_taps = ()
        self._prefill_complete = False

    @staticmethod
    def _is_noop_grounding(grounding: Any) -> bool:
        if grounding is None:
            return True
        return bool(
            getattr(grounding, "pass_through", False)
            or getattr(grounding, "is_noop", False)
        )

    @classmethod
    def should_direct_decode(
        cls,
        *,
        tool: Any = None,
        grounding: Any = None,
    ) -> bool:
        """Direct-decode fast-path: no tool boundary and no active grounding."""
        return tool is None and cls._is_noop_grounding(grounding)

    @property
    def direct_decode_fast_path(self) -> bool:
        return bool(self._direct_decode_fast_path)

    # -- lifecycle -----------------------------------------------------------
    @property
    def modulation_active(self) -> bool:
        if self.modulator is None:
            return False
        if not bool(getattr(self.modulator, "active", False)):
            return False
        wrappers = list(getattr(self.modulator, "wrappers", []) or [])
        if wrappers and not all(bool(getattr(w, "enabled", False)) for w in wrappers):
            return False
        return True

    @property
    def constrained_active(self) -> bool:
        return bool(self.constraint is not None and getattr(self.constraint, "active", False))

    def activate(
        self,
        *,
        route_tag: Optional[str] = None,
        schema: Optional[Mapping[str, Any]] = None,
        base_schema: Optional[Mapping[str, Any]] = None,
        turn_tag: Optional[str] = None,
        security_override: bool = False,
        plan_mode: Optional[str] = None,
        adapter_name: Optional[str] = None,
        kv_cache_policy: Optional[str] = None,
        has_prefill_cache: bool = True,
        tool: Any = None,
        grounding: Any = None,
        fork: Optional[Any] = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if security_override or plan_mode == "SECURITY_OVERRIDE":
            self.deactivate()
            raise BackendPolicyViolation(
                "SECURITY_OVERRIDE forbids activating a composed modulator/constraint backend"
            )
        self.deactivate()
        if fork is not None:
            self.bind_fork(fork)
        self._active_tool = tool
        self._active_grounding = grounding
        self._direct_decode_fast_path = self.should_direct_decode(
            tool=tool, grounding=grounding
        )
        if adapter_name is not None:
            self.adapter_name = str(adapter_name)
        if kv_cache_policy is not None:
            self.kv_cache_policy = str(kv_cache_policy)
        self._route_tag = route_tag
        self._plan_mode = plan_mode or route_tag
        if self.constraint is not None:
            self.constraint.activate(
                route_tag=route_tag,
                schema=schema,
                base_schema=base_schema,
                turn_tag=turn_tag,
            )
        # Modulation stays OFF until begin_decode() so prefill is host-frozen.
        if self.modulator is not None and hasattr(self.modulator, "disable_all"):
            try:
                self.modulator.disable_all()
            except Exception:
                pass
        self._decode_modulation_active = False
        self._prefill_complete = False
        self._completed_sensor_taps = ()
        self._active_turn_tag = turn_tag if turn_tag is not None else route_tag
        self.active = True
        return {
            "active": True,
            "composition": self.composition_name,
            "constrained_active": self.constrained_active,
            "modulation_active": self.modulation_active,
            "adapter_name": self.adapter_name,
            "direct_decode_fast_path": bool(self._direct_decode_fast_path),
            "tool": self._active_tool,
            "grounding": self._active_grounding,
        }

    def _mark_prefill_complete(self) -> None:
        self._prefill_complete = True
        if self._fork is not None:
            self._completed_sensor_taps = tuple(
                int(v) for v in getattr(self._fork, "sensor_taps", ())
            )

    def prefill(self, model_call: Any = None, *args: Any, **kwargs: Any) -> Any:
        """Run frozen-host prefill with modulation forced OFF."""
        self._decode_modulation_active = False
        self._prefill_complete = False
        self._completed_sensor_taps = ()
        if self.modulator is not None and hasattr(self.modulator, "prefill"):
            out = self.modulator.prefill(model_call, *args, **kwargs)
            self._decode_modulation_active = self.modulation_active
            self._mark_prefill_complete()
            return out
        if self.modulator is not None:
            for fn_name in ("disable_all", "disable"):
                fn = getattr(self.modulator, fn_name, None)
                if callable(fn):
                    fn()
                    break
        if model_call is None:
            raise BackendError("ComposedBackend.prefill requires a model or callable")
        out = model_call(*args, **kwargs)
        self._mark_prefill_complete()
        return out

    def begin_decode(
        self,
        *,
        adapter_name: Optional[str] = None,
        kv_cache_policy: Optional[str] = None,
        has_prefill_cache: bool = True,
        plan_mode: Optional[str] = None,
    ) -> Any:
        """Activate modulation for generated tokens (after frozen prefill)."""
        if not self.active:
            raise BackendError("ComposedBackend.begin_decode requires an active turn")
        if self.modulator is None:
            self._decode_modulation_active = False
            return None
        if plan_mode == "SECURITY_OVERRIDE":
            raise BackendPolicyViolation(
                "SECURITY_OVERRIDE forbids activating modulation during decode"
            )
        if self._fork is not None and hasattr(self._fork, "validate_modulator_layers"):
            layers_fn = getattr(self.modulator, "layer_indices", None)
            if callable(layers_fn):
                layers = list(layers_fn())
            else:
                layers = list(getattr(self.modulator, "layer_indices", []) or [])
            if not layers and self._fork is not None:
                # No explicit per-layer index (e.g. native writer): start at
                # the descriptor's modulator boundary.
                layers = [int(getattr(self._fork, "modulator_start_layer", 0))]
            self._fork.validate_modulator_layers(
                layers,
                prefill_lora_off_complete=bool(self._prefill_complete),
                completed_sensor_taps=self._completed_sensor_taps,
            )
        name = adapter_name if adapter_name is not None else self.adapter_name
        if name is None:
            registered = list(getattr(self.modulator, "registered", []) or [])
            if len(registered) == 1:
                name = registered[0]
        if name is None:
            raise BackendError("composed modulation requires an adapter name")
        decision = self.modulator.activate(
            name,
            security_override=False,
            plan_mode=plan_mode or self._plan_mode,
            kv_cache_policy=kv_cache_policy or self.kv_cache_policy,
            has_prefill_cache=has_prefill_cache,
        )
        self._last_modulation_decision = decision
        self._decode_modulation_active = self.modulation_active
        return decision

    def deactivate(self) -> None:
        for child in (self.constraint, self.modulator):
            if child is not None and hasattr(child, "deactivate"):
                try:
                    child.deactivate()
                except Exception:
                    pass
        self._decode_modulation_active = False
        self._plan_mode = None
        self._route_tag = None
        self._prefill_complete = False
        self._completed_sensor_taps = ()
        self._active_tool = None
        self._active_grounding = None
        super().deactivate()

    # -- logits masking (constraint only) -----------------------------------
    def filter_logits(self, logits: Any, **kwargs: Any) -> Any:
        if not self.active:
            return logits
        if self.constraint is not None and hasattr(self.constraint, "filter_logits"):
            return self.constraint.filter_logits(logits, **kwargs)
        return self._filter_active_logits(logits, **kwargs)

    def _filter_active_logits(self, logits: Any, **kwargs: Any) -> Any:
        if self.constraint is not None and hasattr(self.constraint, "mask_logits"):
            return self.constraint.mask_logits(logits, **kwargs)
        return logits

    def merge(self) -> None:
        raise BackendPolicyViolation(
            "composed backend forbids merge(); unmerged modulators stay zero-drift deltas"
        )

    # -- constraint delegation ---------------------------------------------
    def _constraint(self) -> Any:
        if self.constraint is None:
            raise BackendError("composed backend has no constraint backend")
        return self.constraint

    def mask_logits(self, logits: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        return self._constraint().mask_logits(logits, **kwargs)

    def mask_logits_batch(self, logits: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        fn = getattr(self._constraint(), "mask_logits_batch", None)
        if callable(fn):
            return fn(logits, **kwargs)
        return logits

    def accept_token(self, token_id: int) -> bool:
        fn = getattr(self._constraint(), "accept_token", None)
        return bool(fn(int(token_id))) if callable(fn) else True

    def accept_token_row(self, row: int, token_id: int) -> bool:
        fn = getattr(self._constraint(), "accept_token_row", None)
        return bool(fn(int(row), int(token_id))) if callable(fn) else True

    def set_prefix_text(self, text: str) -> None:
        fn = getattr(self._constraint(), "set_prefix_text", None)
        if callable(fn):
            fn(text)

    def is_valid_output(self, text: str, **kwargs: Any) -> bool:
        return bool(self._constraint().is_valid_output(text, **kwargs))

    def precompile(self, **kwargs: Any) -> dict[str, Any]:
        return dict(self._constraint().precompile(**kwargs))

    def allowed_token_ids(self, *args: Any, **kwargs: Any) -> Any:
        return self._constraint().allowed_token_ids(*args, **kwargs)

    def token_mask(self, *args: Any, **kwargs: Any) -> Any:
        return self._constraint().token_mask(*args, **kwargs)

    def load_peft_adapter(self, *args: Any, **kwargs: Any) -> Any:
        if self.modulator is None or not hasattr(self.modulator, "load_peft_adapter"):
            raise BackendError("composed backend has no PEFT-capable modulator")
        return self.modulator.load_peft_adapter(*args, **kwargs)

    def describe(self) -> Mapping[str, Any]:
        info = dict(super().describe())
        modulator_desc = (
            dict(self.modulator.describe())
            if self.modulator is not None and hasattr(self.modulator, "describe")
            else None
        )
        constraint_desc = (
            dict(self.constraint.describe())
            if self.constraint is not None and hasattr(self.constraint, "describe")
            else None
        )
        info.update({
            "composition": self.composition_name,
            "adapter_name": self.adapter_name,
            "kv_cache_policy": self.kv_cache_policy,
            "modulation_active": self.modulation_active,
            "decode_modulation_active": bool(self._decode_modulation_active),
            "constrained_active": self.constrained_active,
            "modulator": modulator_desc,
            "constraint": constraint_desc,
            "modulator_handle": {
                "kind": modulator_handle_kind(self.modulator),
                "mode": str(getattr(self.modulator, "modulator_mode", "decode_only"))
                if self.modulator is not None
                else "none",
                "scope": str(getattr(self.modulator, "scope", "upper_layers_only"))
                if self.modulator is not None
                else "none",
            },
            "decode_constraint": {
                "kind": decode_constraint_kind(self.constraint),
                "schema_contract": str(
                    getattr(self.constraint, "schema_contract", "onb.schema.v2")
                ),
            },
            "direct_decode_fast_path": bool(self._direct_decode_fast_path),
            "prefill_complete": bool(self._prefill_complete),
            "completed_sensor_taps": [int(v) for v in self._completed_sensor_taps],
            "fork": (
                self._fork.to_dict()
                if self._fork is not None and hasattr(self._fork, "to_dict")
                else None
            ),
            "last_modulation_decision": (
                self._last_modulation_decision.to_dict()
                if hasattr(self._last_modulation_decision, "to_dict")
                else self._last_modulation_decision
            ),
        })
        merged_seen = bool(modulator_desc and modulator_desc.get("merged_seen"))
        info["merged_seen"] = merged_seen
        info["prefill_disabled_verified"] = bool(
            modulator_desc.get("prefill_disabled_verified", True)
            if modulator_desc is not None
            else True
        )
        return info


__all__ = [
    "LayerLScope",
    "layer_l_scope",
    "ModulatorHandle",
    "DecodeConstraint",
    "StaticXGrammar",
    "DynamicXGrammar",
    "StaticXGrammarConstraint",
    "DynamicXGrammarConstraint",
    "MODULATOR_KIND_NONE",
    "MODULATOR_KIND_NATIVE_WRITER",
    "MODULATOR_KIND_UNMERGED_LORA",
    "MODULATOR_MODES",
    "CONSTRAINT_KIND_NONE",
    "CONSTRAINT_KIND_STATIC_XGRAMMAR",
    "CONSTRAINT_KIND_DYNAMIC_XGRAMMAR",
    "modulator_handle_kind",
    "decode_constraint_kind",
    "ComposedBackend",
]
