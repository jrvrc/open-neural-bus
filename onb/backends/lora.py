"""Unmerged multi-LoRA adapter backend with fail-closed routing.

Design invariants:

* Adapters are **never merged** into base weights (``merge()`` raises).
* Adapters are **disabled during prefill** so sensors and the shared prefill KV
  cache are computed on the frozen host, preserving ``0.000000%`` idle drift
  and making host prefill reusable.
* At most one adapter is enabled during decode, and activation is forbidden
  under ``SECURITY_OVERRIDE`` (``BackendPolicyViolation``).
* KV-cache policy is explicit:
  - ``upper_layers_only``: adapters may only be attached at/above
    ``upper_layer_start``; the disabled-adapter host prefill cache is reusable
    (``reuse_prefill=True``).
  - ``full_depth``: adapters may target any layer; a disabled-adapter prefix
    cache is not semantically adapted at lower layers, so the backend reports
    ``requires_prefill_refresh=True`` and refuses reuse unless explicitly
    refreshed.
* ``peft`` is an optional dependency, imported lazily only when loading a PEFT
  adapter directory.  A dependency-free ``MultiLoRALinear`` path is always
  available for tests and local use.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from ..arch import get_hidden_layers
from .base import LORA, BackendError, BackendPolicyViolation, BackendUnavailableError, ExecutionBackend

KV_CACHE_POLICIES = ("upper_layers_only", "full_depth")


class MultiLoRALinear(nn.Module):
    """A frozen ``nn.Linear`` with named, switchable, never-merged LoRA deltas."""

    def __init__(self, base: nn.Linear) -> None:
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError("MultiLoRALinear requires an nn.Linear base")
        self.base = base
        for p in base.parameters():
            p.requires_grad_(False)
        self.adapters: Dict[str, Tuple[nn.Parameter, nn.Parameter, float]] = {}
        self.active_adapter: Optional[str] = None
        self.enabled: bool = False
        self.merged: bool = False  # invariant: always False
        self.layer_idx: Optional[int] = None
        self.module_name: str = ""

    def register_adapter(
        self,
        name: str,
        *,
        rank: int = 16,
        alpha: float = 16.0,
        init_a: bool = True,
        init_zero_b: bool = True,
    ) -> None:
        key = str(name)
        if key in self.adapters:
            raise BackendError(f"adapter {key!r} already registered on this module")
        if rank <= 0:
            raise BackendError("rank must be positive")
        a = nn.Parameter(torch.zeros(rank, self.base.in_features, device=self.base.weight.device))
        b = nn.Parameter(torch.zeros(self.base.out_features, rank, device=self.base.weight.device))
        if init_a:
            nn.init.kaiming_uniform_(a, a=math.sqrt(5))
        if not init_zero_b:
            nn.init.kaiming_uniform_(b, a=math.sqrt(5))
        self.adapters[key] = (a, b, float(alpha) / float(rank))
        return None

    def set_adapter_weights(self, name: str, a: torch.Tensor, b: torch.Tensor, *, alpha: float = 16.0) -> None:
        key = str(name)
        if key not in self.adapters:
            raise BackendError(f"adapter {key!r} is not registered")
        _, _, scaling = self.adapters[key]
        a_param = nn.Parameter(a.detach().to(self.base.weight.device, dtype=self.base.weight.dtype).clone())
        b_param = nn.Parameter(b.detach().to(self.base.weight.device, dtype=self.base.weight.dtype).clone())
        self.adapters[key] = (a_param, b_param, float(alpha) / float(a_param.shape[0]))

    def selection(self, name: Optional[str]) -> None:
        if name is not None and name not in self.adapters:
            raise BackendError(f"adapter {name!r} is not registered")
        self.active_adapter = name
        self.enabled = name is not None

    def disable(self) -> None:
        self.enabled = False
        self.active_adapter = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.merged or not self.enabled or self.active_adapter is None:
            return out
        a, b, scaling = self.adapters[self.active_adapter]
        delta = (x @ a.t()) @ b.t()
        return out + scaling * delta

    def merge(self) -> None:
        raise BackendPolicyViolation(
            "unmerged LoRA backend forbids merge(); keep adapters as zero-drift deltas"
        )

    def adapter_parameters(self, name: str) -> List[nn.Parameter]:
        if name not in self.adapters:
            raise BackendError(f"adapter {name!r} is not registered")
        a, b, _ = self.adapters[name]
        return [a, b]


def attach_multi_lora(
    model: Any,
    *,
    suffixes: Sequence[str] = ("q_proj", "v_proj"),
    layer_indices: Optional[Sequence[int]] = None,
) -> List[MultiLoRALinear]:
    """Wrap matching attention projections with ``MultiLoRALinear``."""
    wrappers: List[MultiLoRALinear] = []
    layers = list(get_hidden_layers(model))
    allowed_layers = (
        {int(i) for i in layer_indices} if layer_indices is not None else None
    )
    for layer_idx, layer in enumerate(layers):
        if allowed_layers is not None and layer_idx not in allowed_layers:
            continue
        holder = getattr(layer, "self_attn", None) or getattr(layer, "attn", None)
        if holder is None:
            continue
        for suffix in suffixes:
            base = getattr(holder, suffix, None)
            if isinstance(base, MultiLoRALinear):
                base.layer_idx = layer_idx
                base.module_name = f"layers.{layer_idx}.{suffix}"
                wrappers.append(base)
            elif isinstance(base, nn.Linear):
                wrapped = MultiLoRALinear(base)
                wrapped.layer_idx = layer_idx
                wrapped.module_name = f"layers.{layer_idx}.{suffix}"
                setattr(holder, suffix, wrapped)
                wrappers.append(wrapped)
    return wrappers


@dataclass(frozen=True)
class KVCachePolicyDecision:
    policy: str
    reuse_prefill: bool
    requires_prefill_refresh: bool
    upper_layer_start: Optional[int]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "policy": self.policy,
            "reuse_prefill": self.reuse_prefill,
            "requires_prefill_refresh": self.requires_prefill_refresh,
            "upper_layer_start": self.upper_layer_start,
        }


class LoRABackend(ExecutionBackend):
    """Single-active-adapter LoRA backend behind the ONB controller contract."""

    kind = LORA
    modulator_kind = "unmerged_lora"
    # Unmerged upper-layer LoRA is active only for decode/continuation
    # (prefill is always host-frozen).  ``activation_mode`` is deliberately
    # extensible to future ``activated_lora``/``decode_only`` aLoRA-style
    # adapters without changing the ABI.
    modulator_mode = "decode_only"
    activation_mode = "unmerged_decode_only"
    available_modulator_modes = ("decode_only", "activated_lora")

    def __init__(
        self,
        model: Any = None,
        *,
        suffixes: Sequence[str] = ("q_proj", "v_proj"),
        layer_indices: Optional[Sequence[int]] = None,
        upper_layer_start: Optional[int] = None,
        kv_cache_policy: str = "upper_layers_only",
        modulation_mode: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.model = model
        self.wrappers: List[MultiLoRALinear] = []
        self.upper_layer_start = upper_layer_start
        if kv_cache_policy not in KV_CACHE_POLICIES:
            raise BackendError(
                f"unknown kv_cache_policy {kv_cache_policy!r}; "
                f"expected one of {KV_CACHE_POLICIES}"
            )
        self.kv_cache_policy_default = kv_cache_policy
        self.modulator_mode = str(modulation_mode or self.modulator_mode)
        if self.modulator_mode not in self.available_modulator_modes:
            raise BackendError(
                f"unknown LoRA modulation_mode {self.modulator_mode!r}; "
                f"expected one of {self.available_modulator_modes}"
            )
        self.registered: List[str] = []
        self.active_adapter: Optional[str] = None
        self.prefill_calls: int = 0
        self.prefill_disabled_verified: bool = True
        self._max_concurrent_active: int = 0
        self._merged_seen: bool = False
        self.layer_indices_filter = (
            tuple(int(i) for i in layer_indices) if layer_indices is not None else None
        )
        if model is not None:
            self.attach(
                model, suffixes=suffixes,
                layer_indices=self.layer_indices_filter,
            )

    def attach(
        self,
        model: Any,
        *,
        suffixes: Sequence[str] = ("q_proj", "v_proj"),
        layer_indices: Optional[Sequence[int]] = None,
    ) -> List[MultiLoRALinear]:
        if self.wrappers:
            raise BackendError("LoRABackend already attached to a model")
        self.model = model
        if layer_indices is None:
            layer_indices = self.layer_indices_filter
        self.wrappers = attach_multi_lora(
            model, suffixes=suffixes, layer_indices=layer_indices
        )
        return self.wrappers

    @property
    def available_adapters(self) -> List[str]:
        return list(self.registered)

    @property
    def scope(self) -> str:
        return self.kv_cache_policy_default

    def layer_indices(self) -> List[int]:
        return sorted({int(w.layer_idx) for w in self.wrappers if w.layer_idx is not None})

    def _assert_unmerged(self) -> None:
        for w in self.wrappers:
            if w.merged:
                self._merged_seen = True
                raise BackendPolicyViolation(
                    "unmerged LoRA backend detected a merged adapter"
                )

    def _assert_disabled(self) -> None:
        self._assert_unmerged()
        for w in self.wrappers:
            if w.enabled or w.active_adapter is not None:
                raise BackendPolicyViolation(
                    "LoRA adapters must be disabled during prefill"
                )

    def register_adapter(
        self,
        name: str,
        *,
        rank: int = 16,
        alpha: float = 16.0,
        weights: Optional[Sequence[Tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> None:
        key = str(name)
        if not self.wrappers:
            raise BackendError("attach a model before registering adapters")
        if key in self.registered:
            raise BackendError(f"adapter {key!r} already registered")
        if weights is not None and len(weights) != len(self.wrappers):
            raise BackendError(
                f"expected {len(self.wrappers)} weight pairs, got {len(weights)}"
            )
        for idx, wrapper in enumerate(self.wrappers):
            wrapper.register_adapter(key, rank=rank, alpha=alpha)
            if weights is not None:
                a, b = weights[idx]
                wrapper.set_adapter_weights(key, a, b, alpha=alpha)
        self.registered.append(key)

    def load_peft_adapter(
        self,
        name: str,
        adapter_dir: str | Path,
        *,
        rank: Optional[int] = None,
        alpha: Optional[float] = None,
    ) -> None:
        """Load a local PEFT LoRA adapter directory without merging.

        Reads ``adapter_model.safetensors`` (or ``.bin``) and
        ``adapter_config.json``; no ``peft`` import is required at load time,
        which keeps inference dependency-light while remaining byte-compatible
        with adapters trained by PEFT.  Scaling is ``lora_alpha / r`` exactly
        like :class:`MultiLoRALinear` / PEFT.
        """
        directory = Path(adapter_dir)
        if not directory.exists():
            raise BackendError(f"adapter directory not found: {directory}")
        if not self.wrappers:
            raise BackendError("attach a model before loading PEFT adapters")
        config: Dict[str, Any] = {}
        config_path = directory / "adapter_config.json"
        if config_path.is_file():
            try:
                config = json.loads(config_path.read_text(encoding="utf-8"))
            except Exception as exc:
                raise BackendError(f"invalid adapter_config.json: {exc}") from exc
        config_rank = config.get("r")
        config_alpha = config.get("lora_alpha")
        rank_eff = int(rank if rank is not None else (config_rank or 16))
        alpha_eff = float(alpha if alpha is not None else (config_alpha or rank_eff))
        state: Dict[str, torch.Tensor] = {}
        safetensors_path = directory / "adapter_model.safetensors"
        bin_path = directory / "adapter_model.bin"
        if safetensors_path.exists():
            from safetensors.torch import load_file

            state = dict(load_file(str(safetensors_path)))
        elif bin_path.exists():
            state = dict(torch.load(str(bin_path), map_location="cpu", weights_only=True))
        else:
            raise BackendError(f"no adapter weights found in {directory}")
        key = str(name)
        if key in self.registered:
            raise BackendError(f"adapter {key!r} already registered")
        loaded: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        for state_key, tensor in state.items():
            if ".lora_A." in state_key:
                module = state_key.split(".lora_A.")[0]
                loaded.setdefault(module, (tensor, torch.zeros(0)))  # type: ignore[arg-type]
            elif ".lora_B." in state_key:
                module = state_key.split(".lora_B.")[0]
                a, _ = loaded.get(module, (torch.zeros(0), torch.zeros(0)))
                loaded[module] = (a, tensor)
        matched_wrappers = 0
        for wrapper in self.wrappers:
            wrapper.register_adapter(key, rank=rank_eff, alpha=alpha_eff)
            matched = None
            layer_idx = wrapper.layer_idx
            suffix = wrapper.module_name.rsplit(".", 1)[-1] if wrapper.module_name else ""
            for module_key, (a, b) in loaded.items():
                if not (a.numel() and b.numel()):
                    continue
                if module_key.endswith(wrapper.module_name) or wrapper.module_name in module_key:
                    matched = (a, b)
                    break
                if (
                    layer_idx is not None
                    and f"layers.{int(layer_idx)}." in module_key
                    and suffix
                    and module_key.endswith(f".{suffix}")
                ):
                    matched = (a, b)
                    break
            if matched is not None:
                wrapper.set_adapter_weights(key, matched[0], matched[1], alpha=alpha_eff)
                matched_wrappers += 1
        if matched_wrappers == 0:
            # Undo partial registration so a missing/unknown adapter fails closed.
            for wrapper in self.wrappers:
                wrapper.adapters.pop(key, None)
            raise BackendError(
                f"no PEFT LoRA weights matched the {len(self.wrappers)} attached wrappers"
            )
        self.registered.append(key)

    def disable_all(self) -> None:
        for w in self.wrappers:
            w.disable()

    def _record_activity(self) -> None:
        active_names = {
            w.active_adapter for w in self.wrappers
            if w.enabled and w.active_adapter is not None
        }
        active_count = len(active_names)
        self._max_concurrent_active = max(self._max_concurrent_active, int(active_count))

    @torch.no_grad()
    def prefill(self, model_call: Any = None, *args: Any, **kwargs: Any) -> Any:
        """Run prefill with every adapter disabled; optionally call model_call."""
        if self.active:
            self.deactivate()
        self.disable_all()
        self._assert_disabled()
        self.prefill_calls += 1
        self.prefill_disabled_verified = True
        if model_call is None:
            if self.model is None:
                raise BackendError("LoRABackend.prefill requires a model or callable")
            model_call = self.model
        out = model_call(*args, **kwargs)
        self._assert_disabled()
        return out

    def kv_cache_decision(
        self,
        *,
        policy: Optional[str] = None,
        has_prefill_cache: bool = True,
    ) -> KVCachePolicyDecision:
        chosen = policy or self.kv_cache_policy_default
        if chosen not in KV_CACHE_POLICIES:
            raise BackendError(
                f"unknown kv_cache_policy {chosen!r}; expected one of {KV_CACHE_POLICIES}"
            )
        if chosen == "upper_layers_only":
            start = self.upper_layer_start
            if start is None:
                raise BackendPolicyViolation(
                    "upper_layers_only KV policy requires upper_layer_start"
                )
            bad = [w.module_name for w in self.wrappers if w.layer_idx is not None and w.layer_idx < int(start)]
            if bad:
                raise BackendPolicyViolation(
                    f"upper_layers_only policy forbids adapters below layer {start}: {bad[:4]}"
                )
            return KVCachePolicyDecision(
                policy=chosen,
                reuse_prefill=bool(has_prefill_cache),
                requires_prefill_refresh=False,
                upper_layer_start=int(start),
            )
        # full_depth: disabled-adapter prefix cache is not adapted; refresh needed.
        return KVCachePolicyDecision(
            policy=chosen,
            reuse_prefill=False,
            requires_prefill_refresh=bool(has_prefill_cache),
            upper_layer_start=self.upper_layer_start,
        )

    def activate(
        self,
        adapter_name: Optional[str] = None,
        *,
        security_override: bool = False,
        plan_mode: Optional[str] = None,
        kv_cache_policy: Optional[str] = None,
        has_prefill_cache: bool = True,
        turn_tag: Optional[str] = None,
    ) -> KVCachePolicyDecision:
        if security_override or plan_mode == "SECURITY_OVERRIDE":
            raise BackendPolicyViolation(
                "LoRA adapter routing cannot run while SECURITY_OVERRIDE is active"
            )
        self._assert_unmerged()
        if adapter_name is None:
            raise BackendError("LoRA backend activation requires an adapter name")
        if adapter_name not in self.registered:
            raise BackendError(f"unknown LoRA adapter {adapter_name!r}")
        if self.active_adapter is not None and self.active_adapter != adapter_name:
            self.disable_all()
        decision = self.kv_cache_decision(
            policy=kv_cache_policy, has_prefill_cache=has_prefill_cache
        )
        if decision.requires_prefill_refresh and has_prefill_cache:
            # Full-depth adapters need a fresh adapted prefill; caller must
            # explicitly opt in via policy or prefill refresh.  We still expose
            # the decision so callers can act, but refuse silent stale reuse.
            raise BackendPolicyViolation(
                "full_depth LoRA policy cannot reuse a disabled-adapter prefill KV cache; "
                "refresh prefill with the adapter active first"
            )
        for w in self.wrappers:
            w.selection(adapter_name)
        self.active_adapter = adapter_name
        self.active = True
        self._active_turn_tag = turn_tag
        self._record_activity()
        return decision

    def deactivate(self) -> None:
        self.disable_all()
        self.active_adapter = None
        super().deactivate()

    def _filter_active_logits(self, logits: Any, **kwargs: Any) -> Any:
        # LoRA adapters act on hidden states, not logits.
        return logits

    def merge(self) -> None:
        raise BackendPolicyViolation(
            "unmerged LoRA backend forbids merge(); keep adapters as zero-drift deltas"
        )

    def describe(self) -> Mapping[str, Any]:
        info = dict(super().describe())
        info.update({
            "active_adapter": self.active_adapter,
            "adapters": list(self.registered),
            "prefill_calls": self.prefill_calls,
            "prefill_disabled_verified": self.prefill_disabled_verified,
            "kv_cache_policy": self.kv_cache_policy_default,
            "upper_layer_start": self.upper_layer_start,
            "max_concurrent_active": self._max_concurrent_active,
            "merged_seen": self._merged_seen,
            "layer_indices": self.layer_indices(),
            "modulator_kind": self.modulator_kind,
            "modulator_mode": self.modulator_mode,
            "activation_mode": self.activation_mode,
            "scope": self.scope,
        })
        return info


__all__ = [
    "MultiLoRALinear",
    "attach_multi_lora",
    "LoRABackend",
    "KVCachePolicyDecision",
    "KV_CACHE_POLICIES",
]
