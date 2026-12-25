"""Out-of-tree vLLM model/hook plugin for ``onb.fork.v2``.

The plugin registers an out-of-tree wrapped causal-LM class through vLLM's
``ModelRegistry`` (``vllm.general_plugins`` entry point).  The wrapper enforces
the frozen-trunk fork contract:

* layers ``0 .. L_fork`` are never modified (``0 -> L_fork`` frozen; LoRA and
  every modulator stay OFF during prefill so shared prefix KV caches remain
  byte-identical for IDLE and active requests);
* multi-layer sensor taps ``<= L_fork`` (e.g. ``hidden_L12_L20_avg`` or
  ``hidden_L16``) are copied into preallocated static per-step buffers from
  layer forward hooks — no Python ``if`` ever branches on a GPU tensor value
  inside a layer forward, keeping CUDA-graph capture and ``torch.compile``
  safe;
* sensor arbitration and ``ModulatorHandle`` (`LoRA[> L_fork]`) activation
  happen only at the prefill/decode step boundary;
* ``SECURITY_OVERRIDE`` rows never activate modulation above ``L_fork``.

vLLM is imported only lazily inside registration helpers.  All classes here
are importable and usable on a CPU-only install without ``vllm``.
"""

from __future__ import annotations

import inspect
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from ..arch import get_hidden_layers, get_hidden_size, get_num_layers
from ..backends.base import BackendError, BackendPolicyViolation, BackendUnavailableError
from ..backends.composition import ModulatorHandle, modulator_handle_kind
from ..fork import (
    FORK_SCHEMA,
    ForkContractError,
    ForkDescriptor,
    build_fork_descriptor,
    sensor_taps_from_feature,
)

MODEL_PLUGIN_SCHEMA = "onb.vllm.model_plugin.v1"
MODEL_ARCH = "ONBForCausalLM"
MODEL_CLASS_PATH = "onb.vllm_plugin.model_plugin:ONBForCausalLM"
LORA_RESOLVER_NAME = "onb_lora_resolver"
PLUGIN_NAME = "onb"

# Re-exported for callers that want to assert registration state offline.
_LOCAL_MODEL_REGISTRY: Dict[str, str] = {}


# ---------------------------------------------------------------------------
# Static per-step sensor tap buffers + layer hooks
# ---------------------------------------------------------------------------


class ONBStepBuffers:
    """Preallocated static per-step buffers for multi-layer sensor taps.

    Layer forward hooks only copy ``h[layer]`` into a preallocated slice via
    ``Tensor.copy_``.  There is no data-dependent Python control flow in the
    layer capture path, so the hooks are safe under CUDA-graph replay and
    ``torch.compile``.  Sensor pooling/arbitration reads these buffers only at
    the prefill/decode step boundary.
    """

    cuda_graph_safe = True

    def __init__(
        self,
        fork: ForkDescriptor,
        *,
        max_tokens: int = 4096,
        hidden_size: int,
        device: Any = "cpu",
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        if int(max_tokens) <= 0:
            raise ValueError("max_tokens must be >= 1")
        if int(hidden_size) <= 0:
            raise ValueError("hidden_size must be >= 1")
        self.fork = fork
        self.taps = tuple(int(t) for t in fork.sensor_taps)
        if any(t > fork.L_fork for t in self.taps):
            raise ForkContractError(
                f"sensor taps {self.taps} must be <= L_fork={fork.L_fork}"
            )
        self.max_tokens = int(max_tokens)
        self.hidden_size = int(hidden_size)
        self.device = torch.device(device)
        self.dtype = dtype or torch.float32
        self._tap_set = frozenset(self.taps)
        self.buffers: Dict[int, torch.Tensor] = {
            tap: torch.zeros(
                (self.max_tokens, self.hidden_size),
                device=self.device,
                dtype=self.dtype,
            )
            for tap in self.taps
        }
        self.filled: Dict[int, int] = {tap: 0 for tap in self.taps}
        self.capture_calls: int = 0

    def record(self, layer_idx: int, hidden: Any) -> None:
        """Copy hidden state at ``layer_idx`` into its static buffer.

        Only integer metadata (layer index / shape) controls Python flow;
        tensor values are never inspected.  Extra tokens beyond the buffer
        capacity are a caller configuration error (checked via shape metadata).
        """
        tap = int(layer_idx)
        if tap not in self._tap_set:
            return
        if not isinstance(hidden, torch.Tensor):
            return
        h = hidden
        if h.dim() < 2:
            raise ValueError(
                f"expected hidden state with at least 2 dims at layer {tap}, "
                f"got shape {tuple(h.shape)}"
            )
        width = int(h.shape[-1])
        if width != self.hidden_size:
            raise ValueError(
                f"hidden width {width} != buffer hidden_size {self.hidden_size}"
            )
        flat = h.reshape(-1, width)
        n = int(flat.shape[0])
        if n > self.max_tokens:
            raise ValueError(
                f"step has {n} tokens > buffer max_tokens={self.max_tokens}"
            )
        if flat.device != self.device or flat.dtype != self.dtype:
            flat = flat.to(device=self.device, dtype=self.dtype)
        with torch.no_grad():
            # Pure static copy: no branch on tensor values, CUDA-graph safe.
            self.buffers[tap][:n].copy_(flat.detach())
            self.filled[tap] = n
            self.capture_calls += 1

    def tap_slice(self, layer_idx: int) -> torch.Tensor:
        tap = int(layer_idx)
        if tap not in self.buffers:
            raise KeyError(f"layer {tap} is not a configured sensor tap")
        n = int(self.filled.get(tap, 0))
        return self.buffers[tap][:n]

    def tap_at(self, layer_idx: int, position: int = -1) -> torch.Tensor:
        n = int(self.filled.get(int(layer_idx), 0))
        if n <= 0:
            raise RuntimeError(f"no hidden state captured for tap layer {layer_idx}")
        pos = int(position)
        if pos < 0:
            pos = n + pos
        pos = max(0, min(n - 1, pos))
        return self.buffers[int(layer_idx)][pos].clone()

    def average_feature(self, position: int = -1) -> torch.Tensor:
        """Mean-pool the last token across all configured sensor taps."""
        stack = torch.stack(
            [self.tap_at(tap, position=position) for tap in self.taps], dim=0
        )
        return stack.mean(dim=0)

    def concat_feature(self, position: int = -1) -> torch.Tensor:
        return torch.cat(
            [self.tap_at(tap, position=position) for tap in self.taps], dim=-1
        )

    def snapshot(self) -> Dict[int, torch.Tensor]:
        return {
            tap: self.buffers[tap][: int(self.filled.get(tap, 0))].clone()
            for tap in self.taps
        }

    def zero_(self) -> None:
        for tap in self.taps:
            self.buffers[tap].zero_()
            self.filled[tap] = 0


class ONBForkHook:
    """Registers read-only forward hooks on the ``<= L_fork`` sensor taps."""

    def __init__(
        self,
        fork: ForkDescriptor,
        buffers: ONBStepBuffers,
    ) -> None:
        self.fork = fork
        self.buffers = buffers
        self.handles: List[Any] = []
        self.attached_layers: Tuple[int, ...] = ()

    def _make_hook(self, layer_idx: int) -> Callable[..., None]:
        def _hook(module: Any, inputs: Any, output: Any) -> None:
            hidden = output
            if isinstance(output, tuple) and output:
                hidden = output[0]
            elif isinstance(output, list) and output:
                hidden = output[0]
            self.buffers.record(layer_idx, hidden)
            # Returning None keeps the host layer output untouched.
            return None

        return _hook

    def attach(self, model: Any) -> Tuple[int, ...]:
        self.remove()
        layers = list(get_hidden_layers(model))
        attached: list[int] = []
        for tap in self.fork.sensor_taps:
            idx = int(tap)
            if idx < 0 or idx >= len(layers):
                raise ForkContractError(
                    f"sensor tap layer {idx} outside model layers 0..{len(layers) - 1}"
                )
            handle = layers[idx].register_forward_hook(self._make_hook(idx))
            self.handles.append(handle)
            attached.append(idx)
        self.attached_layers = tuple(attached)
        self.model = model
        return self.attached_layers

    def remove(self) -> None:
        for handle in self.handles:
            try:
                handle.remove()
            except Exception:
                pass
        self.handles = []
        self.attached_layers = ()
        self.model = None

    @property
    def attached(self) -> bool:
        return bool(self.handles)

    def __enter__(self) -> "ONBForkHook":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.remove()


# ---------------------------------------------------------------------------
# Request plans & mixed-batch wrapper
# ---------------------------------------------------------------------------

ACTIVE_ROUTE_MODES = frozenset({
    "ACTIVE",
    "PHASE_SCHEDULE",
    "SINGLE_WRITER",
    "SYMBOLIC_DB",
})


@dataclass
class ONBDecodeRow:
    """Per-request decode row plan for the mixed-batch reference path."""

    request_id: str
    mode: str = "IDLE_PASSTHROUGH"
    adapter_name: Optional[str] = None
    modulation_allowed: Optional[bool] = None

    @property
    def is_override(self) -> bool:
        return self.mode == "SECURITY_OVERRIDE"

    @property
    def is_active(self) -> bool:
        return self.mode in ACTIVE_ROUTE_MODES

    def allows_modulation(self) -> bool:
        if self.is_override:
            return False
        if self.modulation_allowed is not None:
            return bool(self.modulation_allowed)
        return self.is_active


def _plan_to_row(plan: Any) -> ONBDecodeRow:
    if isinstance(plan, ONBDecodeRow):
        return plan
    if isinstance(plan, Mapping):
        return ONBDecodeRow(
            request_id=str(plan.get("request_id", "default")),
            mode=str(plan.get("mode", "IDLE_PASSTHROUGH")),
            adapter_name=plan.get("adapter_name"),
            modulation_allowed=plan.get("modulation_allowed"),
        )
    raise TypeError(f"unsupported decode plan {plan!r}")


class ONBModelWrapper(nn.Module):
    """Wrap a decoder model with ``onb.fork.v2`` sensor taps + modulation.

    The wrapper keeps layers ``0 .. L_fork`` untouched and all modulators OFF
    during prefill.  ``prefill`` returns the host output bit-identically to the
    unwrapped base model while filling static sensor-tap buffers.  Arbitration
    runs after prefill at the step boundary; ``decode_mixed`` applies upper
    layer modulation only to ACTIVE rows and preserves IDLE rows' vanilla
    output exactly (``max_abs_diff == 0.0``).
    """

    def __init__(
        self,
        base_model: Any,
        *,
        fork: Optional[ForkDescriptor] = None,
        sensor_features: Optional[Sequence[str]] = None,
        modulator: Optional[ModulatorHandle] = None,
        max_tokens: int = 4096,
        hidden_size: Optional[int] = None,
        device: Any = None,
        dtype: Optional[torch.dtype] = None,
        sensor_scorer: Optional[Callable[..., Mapping[str, Any]]] = None,
        default_sensor_layer: Optional[int] = None,
        attach_hooks: bool = True,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        self.modulator = modulator
        self.sensor_scorer = sensor_scorer
        if fork is None:
            n_layers = get_num_layers(base_model)
            default_layer = (
                int(default_sensor_layer)
                if default_sensor_layer is not None
                else min(16, max(0, n_layers - 1))
            )
            if sensor_features is None:
                sensor_features = (f"hidden_L{default_layer}",)
            fork = build_fork_descriptor(
                num_layers=n_layers,
                sensor_features=sensor_features,
                default_sensor_layer=default_layer,
            )
        elif sensor_features is not None:
            # Validate that explicit features do not exceed descriptor L_fork.
            for feature in sensor_features:
                taps = sensor_taps_from_feature(feature)
                if any(t > fork.L_fork for t in taps):
                    raise ForkContractError(
                        f"feature {feature!r} taps {taps} exceed L_fork={fork.L_fork}"
                    )
        self.fork = fork
        self.sensor_features = tuple(sensor_features or ())
        self._feature_taps: Dict[str, Tuple[int, ...]] = {}
        for feature in self.sensor_features:
            if feature.startswith("hidden_L") or feature.startswith("bus_L"):
                self._feature_taps[str(feature)] = sensor_taps_from_feature(feature)
        if hidden_size is None:
            try:
                hidden_size = get_hidden_size(base_model)
            except Exception:
                hidden_size = None
        if hidden_size is None:
            for p in getattr(base_model, "parameters", lambda: [])():
                if isinstance(p, torch.Tensor) and p.dim() >= 2:
                    hidden_size = int(p.shape[-1])
                    break
        if hidden_size is None:
            raise ValueError("hidden_size could not be inferred from base_model")
        if device is None:
            first = None
            for p in getattr(base_model, "parameters", lambda: [])():
                if isinstance(p, torch.Tensor):
                    first = p
                    break
            device = first.device if first is not None else torch.device("cpu")
            if dtype is None and first is not None:
                dtype = first.dtype
        self.buffers = ONBStepBuffers(
            fork,
            max_tokens=max_tokens,
            hidden_size=int(hidden_size),
            device=device,
            dtype=dtype or torch.float32,
        )
        self.hook = ONBForkHook(fork, self.buffers)
        if attach_hooks:
            self.hook.attach(base_model)
        self.prefill_calls: int = 0
        self.decode_calls: int = 0
        self.prefill_lora_off_verified: bool = True
        self._prefill_complete: bool = False
        self._completed_sensor_taps: Tuple[int, ...] = ()
        self.last_plan: Optional[dict[str, Any]] = None
        self.last_decode_report: Optional[dict[str, Any]] = None
        self.modulator_active_rows: list[str] = []
        self.skipped_override_rows: list[str] = []
        self._validate_static_scope()

    # -- scope / modulator helpers -----------------------------------------
    def modulator_layer_indices(self) -> Tuple[int, ...]:
        if self.modulator is None:
            return ()
        value = getattr(self.modulator, "layer_indices", None)
        if callable(value):
            try:
                value = value()
            except Exception:
                value = None
        if value is None:
            wrappers = getattr(self.modulator, "wrappers", None) or []
            idxs = [
                int(getattr(w, "layer_idx"))
                for w in wrappers
                if getattr(w, "layer_idx", None) is not None
            ]
            if idxs:
                return tuple(sorted(set(idxs)))
            return ()
        return tuple(sorted({int(v) for v in (value or ())}))

    def _validate_static_scope(self) -> None:
        if self.modulator is None:
            return
        layers = self.modulator_layer_indices()
        if not layers:
            layers = (self.fork.modulator_start_layer,)
        below = [v for v in layers if v <= self.fork.L_fork]
        if below and not self.fork.legacy_v1_overlap:
            self.fork.validate_modulator_layers(layers)
        elif not below:
            self.fork.validate_modulator_layers(layers)

    def _disable_modulator(self) -> None:
        if self.modulator is None:
            return
        deactivate = getattr(self.modulator, "deactivate", None)
        if callable(deactivate):
            try:
                deactivate()
            except Exception:
                pass
        disable_all = getattr(self.modulator, "disable_all", None)
        if callable(disable_all):
            try:
                disable_all()
            except Exception:
                pass
        for wrapper in getattr(self.modulator, "wrappers", None) or []:
            if bool(getattr(wrapper, "enabled", False)):
                try:
                    wrapper.disable()
                except Exception:
                    pass

    def _modulator_is_disabled(self) -> bool:
        if self.modulator is None:
            return True
        if bool(getattr(self.modulator, "active", False)):
            return False
        for wrapper in getattr(self.modulator, "wrappers", None) or []:
            if bool(getattr(wrapper, "enabled", False)):
                return False
            if getattr(wrapper, "active_adapter", None) is not None:
                return False
        return True

    def _modulator_is_active(self) -> bool:
        if self.modulator is None:
            return False
        if bool(getattr(self.modulator, "active", False)):
            return True
        if bool(getattr(self.modulator, "modulation_active", False)):
            return True
        wrappers = getattr(self.modulator, "wrappers", None) or []
        return bool(wrappers) and all(
            bool(getattr(w, "enabled", False)) for w in wrappers
        )

    def _resolve_adapter_name(self, row: ONBDecodeRow) -> Optional[str]:
        if row.adapter_name:
            return str(row.adapter_name)
        registered = list(getattr(self.modulator, "registered", []) or [])
        if len(registered) == 1:
            return str(registered[0])
        active = getattr(self.modulator, "active_adapter", None)
        if active:
            return str(active)
        return None

    def _activate_modulator_for_adapter(self, adapter_name: Optional[str]) -> bool:
        if self.modulator is None:
            return False
        layers = self.modulator_layer_indices() or (self.fork.modulator_start_layer,)
        self.fork.validate_modulator_layers(
            layers,
            prefill_lora_off_complete=bool(self._prefill_complete),
            completed_sensor_taps=self._completed_sensor_taps,
        )
        activate = getattr(self.modulator, "activate", None)
        if not callable(activate):
            return False
        if adapter_name is None:
            try:
                activate()
                return self._modulator_is_active()
            except TypeError:
                raise BackendError(
                    "ACTIVE decode row requires an adapter_name for the modulator"
                )
        try:
            activate(
                adapter_name,
                security_override=False,
                plan_mode="PHASE_SCHEDULE",
                kv_cache_policy="upper_layers_only",
                has_prefill_cache=True,
            )
        except TypeError:
            try:
                activate(adapter_name)
            except TypeError:
                activate()
        return self._modulator_is_active()

    # -- step boundary: prefill / arbitration / decode ---------------------
    def prefill(self, *args: Any, **kwargs: Any) -> Any:
        """Run frozen host prefill with every modulator/LoRA forced OFF."""
        self._disable_modulator()
        if not self._modulator_is_disabled():
            self.prefill_lora_off_verified = False
            raise BackendPolicyViolation(
                "ONB prefill requires all modulators/LoRA adapters OFF"
            )
        self.prefill_lora_off_verified = True
        out = self.base_model(*args, **kwargs)
        self.prefill_calls += 1
        self._prefill_complete = True
        self._completed_sensor_taps = tuple(
            int(v) for v in getattr(self.fork, "sensor_taps", ())
        )
        return out

    def sensor_features_vector(self, position: int = -1) -> Dict[str, torch.Tensor]:
        """Read captured taps at the step boundary (never inside a layer)."""
        out: Dict[str, torch.Tensor] = {}
        for tap in self.fork.sensor_taps:
            out[f"L{int(tap)}"] = self.buffers.tap_at(tap, position=position)
        if len(self.fork.sensor_taps) > 1:
            out["avg"] = self.buffers.average_feature(position=position)
            out["concat"] = self.buffers.concat_feature(position=position)
        for feature, taps in self._feature_taps.items():
            if "concat" in feature:
                out[feature] = self.buffers.concat_feature(position=position)
            elif len(taps) > 1:
                out[feature] = self.buffers.average_feature(position=position)
            else:
                out[feature] = self.buffers.tap_at(taps[0], position=position)
        return out

    @staticmethod
    def _score_fired(value: Any) -> bool:
        if isinstance(value, Mapping):
            if bool(value.get("fired", False)):
                return True
            state = str(value.get("state", "")).upper()
            if state in ("FIRE", "BLOCK", "SECURITY_OVERRIDE"):
                return True
            score = value.get("score")
            if score is not None:
                try:
                    return float(score) >= 0.5
                except (TypeError, ValueError):
                    return False
            return False
        if isinstance(value, (bool, int, float)):
            return bool(value) if isinstance(value, bool) else float(value) >= 0.5
        return False

    def arbitrate_sensors(
        self,
        sensor_scores: Any = None,
        *,
        raw_input: Any = None,
        override_action: Any = None,
        route_tag: Optional[str] = None,
        adapter_name: Optional[str] = None,
        request_id: str = "default",
    ) -> dict[str, Any]:
        """Evaluate arbitration at the prefill/decode step boundary."""
        scores = sensor_scores
        features = None
        if scores is None and self.sensor_scorer is not None:
            features = self.sensor_features_vector()
            try:
                scores = self.sensor_scorer(features)
            except TypeError:
                scores = self.sensor_scorer(raw_input, features)
        if callable(scores):
            features = features or self.sensor_features_vector()
            try:
                scores = scores(features)
            except TypeError:
                scores = scores(raw_input, features)
        if scores is None:
            scores = {}
        if isinstance(scores, Mapping):
            scores_dict = dict(scores)
        else:
            scores_dict = {"score": scores}
        fired = [
            str(name)
            for name, value in scores_dict.items()
            if self._score_fired(value)
        ]
        override = False
        if override_action is not None:
            if isinstance(override_action, bool):
                override = override_action
            else:
                text = str(override_action).strip().upper().replace("-", "_")
                override = text in {
                    "SECURITY_OVERRIDE",
                    "SECURITYOVERRIDE",
                    "BLOCK",
                    "REFUSE",
                    "OVERRIDE",
                }
        if override or bool((scores_dict.get("security_override") or {}).get("fired", False) if isinstance(scores_dict.get("security_override"), Mapping) else scores_dict.get("security_override")):
            mode = "SECURITY_OVERRIDE"
        elif fired or (route_tag in ACTIVE_ROUTE_MODES):
            mode = route_tag if route_tag in ACTIVE_ROUTE_MODES else "PHASE_SCHEDULE"
        else:
            mode = "IDLE_PASSTHROUGH"
        modulation_allowed = bool(mode in ACTIVE_ROUTE_MODES and self.modulator is not None)
        plan = {
            "request_id": str(request_id),
            "mode": mode,
            "fired_sensors": fired,
            "sensor_scores": scores_dict,
            "modulation_allowed": modulation_allowed,
            "adapter_name": adapter_name,
            "skip_modulation": mode == "SECURITY_OVERRIDE",
            "skip_layers_above_fork": mode == "SECURITY_OVERRIDE",
            "fork": self.fork.to_dict(),
            "L_fork": int(self.fork.L_fork),
            "sensor_taps": [int(t) for t in self.fork.sensor_taps],
            "prefill_lora_off": bool(self.prefill_lora_off_verified),
        }
        self.last_plan = plan
        return plan

    def begin_decode(
        self,
        plans: Any,
        *,
        adapter_name: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """Arbitrate activation at decode step boundary; skip override rows."""
        if plans is None:
            plan_items: list[Any] = []
        elif isinstance(plans, (Mapping, ONBDecodeRow)):
            plan_items = [plans]
        else:
            plan_items = list(plans)
        rows = [_plan_to_row(p) for p in plan_items]
        decisions: list[dict[str, Any]] = []
        active_rows = [r for r in rows if r.is_active and r.allows_modulation()]
        override_rows = [r for r in rows if r.is_override]
        self.skipped_override_rows = [r.request_id for r in override_rows]
        self.modulator_active_rows = []
        if not active_rows:
            self._disable_modulator()
            for row in rows:
                decisions.append({
                    "request_id": row.request_id,
                    "mode": row.mode,
                    "activated": False,
                    "skipped": bool(row.is_override),
                    "skip_layers_above_fork": bool(row.is_override),
                    "modulation_active": False,
                    "adapter_name": None,
                })
            return decisions
        active_adapters = []
        for row in active_rows:
            if row.adapter_name and row.adapter_name not in active_adapters:
                active_adapters.append(row.adapter_name)
        if len(active_adapters) <= 1:
            chosen = active_adapters[0] if active_adapters else adapter_name
            activated = False
            if self.modulator is not None:
                chosen = chosen or self._resolve_adapter_name(active_rows[0])
                activated = self._activate_modulator_for_adapter(chosen)
            for row in rows:
                if row.is_override:
                    decisions.append({
                        "request_id": row.request_id,
                        "mode": row.mode,
                        "activated": False,
                        "skipped": True,
                        "skip_layers_above_fork": True,
                        "modulation_active": False,
                        "adapter_name": None,
                    })
                elif row.is_active and row.allows_modulation():
                    if activated:
                        self.modulator_active_rows.append(row.request_id)
                    decisions.append({
                        "request_id": row.request_id,
                        "mode": row.mode,
                        "activated": bool(activated),
                        "skipped": False,
                        "skip_layers_above_fork": False,
                        "modulation_active": bool(activated),
                        "adapter_name": chosen,
                    })
                else:
                    decisions.append({
                        "request_id": row.request_id,
                        "mode": row.mode,
                        "activated": False,
                        "skipped": False,
                        "skip_layers_above_fork": False,
                        "modulation_active": False,
                        "adapter_name": None,
                    })
            return decisions
        # Multiple adapters in one mixed batch: scope-validate here; per-row
        # activation is performed in grouped reference passes by decode_mixed.
        layers = self.modulator_layer_indices() or (self.fork.modulator_start_layer,)
        self.fork.validate_modulator_layers(
            layers,
            prefill_lora_off_complete=bool(self._prefill_complete),
            completed_sensor_taps=self._completed_sensor_taps,
        )
        self._disable_modulator()
        for row in rows:
            active = bool(row.is_active and row.allows_modulation())
            if active and row.request_id:
                self.modulator_active_rows.append(row.request_id)
            decisions.append({
                "request_id": row.request_id,
                "mode": row.mode,
                "activated": False,
                "deferred_mixed_adapter_group": bool(active),
                "skipped": bool(row.is_override),
                "skip_layers_above_fork": bool(row.is_override),
                "modulation_active": False,
                "adapter_name": row.adapter_name if active else None,
            })
        return decisions

    @staticmethod
    def _slice_model_input(inputs: Any, indices: Sequence[int]) -> Any:
        if isinstance(inputs, torch.Tensor):
            return inputs[list(indices)]
        if isinstance(inputs, Mapping):
            return {
                k: ONBModelWrapper._slice_model_input(v, indices)
                for k, v in inputs.items()
            }
        if isinstance(inputs, (list, tuple)):
            return type(inputs)(
                ONBModelWrapper._slice_model_input(v, indices) for v in inputs
            )
        raise TypeError(
            f"decode_mixed cannot slice model input of type {type(inputs).__name__}"
        )

    def decode_mixed(self, model_input: Any, plans: Sequence[Any]) -> Any:
        """Mixed-batch decode reference step with per-row modulation gating.

        The full batch is first run with every modulator OFF; ACTIVE rows are
        then recomputed with their upper-layer adapter enabled and substituted.
        IDLE and SECURITY_OVERRIDE rows keep the untouched frozen-trunk output
        exactly, guaranteeing ``0.0`` idle drift even inside a mixed batch.
        """
        rows = [_plan_to_row(p) for p in plans]
        base_batch = (
            int(model_input.shape[0])
            if isinstance(model_input, torch.Tensor)
            else len(rows)
        )
        if len(rows) != base_batch:
            raise BackendError(
                f"decode_mixed plans length {len(rows)} != batch size {base_batch}"
            )
        self._disable_modulator()
        base_out = self.base_model(model_input)
        active_groups: Dict[Optional[str], list[int]] = {}
        override_idx: list[int] = []
        idle_idx: list[int] = []
        for idx, row in enumerate(rows):
            if row.is_override:
                override_idx.append(idx)
            elif row.is_active and row.allows_modulation() and self.modulator is not None:
                key = self._resolve_adapter_name(row)
                active_groups.setdefault(key, []).append(idx)
            else:
                idle_idx.append(idx)
        if not active_groups:
            self.decode_calls += 1
            self.modulator_active_rows = []
            self.skipped_override_rows = [rows[i].request_id for i in override_idx]
            self.last_decode_report = {
                "active_rows": [],
                "idle_rows": idle_idx,
                "override_rows": override_idx,
                "modulated_rows": [],
                "batch_size": len(rows),
                "prefill_lora_off_verified": bool(self.prefill_lora_off_verified),
                "modulator_active_after_step": False,
            }
            return base_out
        if not isinstance(base_out, torch.Tensor):
            raise BackendError(
                "decode_mixed reference path expects base_model to return a Tensor"
            )
        out = base_out.clone()
        modulated: list[int] = []
        for adapter_name, indices in active_groups.items():
            sub_input = self._slice_model_input(model_input, indices)
            activated = self._activate_modulator_for_adapter(adapter_name)
            if not activated:
                raise BackendError(
                    f"failed to activate modulator adapter {adapter_name!r}"
                )
            sub_out = self.base_model(sub_input)
            if not isinstance(sub_out, torch.Tensor):
                raise BackendError(
                    "decode_mixed reference path expects Tensor sub-batch output"
                )
            out[indices] = sub_out.to(device=out.device, dtype=out.dtype)
            modulated.extend(indices)
        self._disable_modulator()
        self.decode_calls += 1
        self.modulator_active_rows = [rows[i].request_id for i in modulated]
        self.skipped_override_rows = [rows[i].request_id for i in override_idx]
        self.last_decode_report = {
            "active_rows": modulated,
            "idle_rows": idle_idx,
            "override_rows": override_idx,
            "modulated_rows": modulated,
            "batch_size": len(rows),
            "prefill_lora_off_verified": bool(self.prefill_lora_off_verified),
            "modulator_active_after_step": bool(self._modulator_is_active()),
        }
        return out

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return self.base_model(*args, **kwargs)

    def describe(self) -> dict[str, Any]:
        return {
            "schema": MODEL_PLUGIN_SCHEMA,
            "fork_schema": FORK_SCHEMA,
            "L_fork": int(self.fork.L_fork),
            "sensor_taps": [int(t) for t in self.fork.sensor_taps],
            "frozen_prefix_layers": [int(i) for i in self.fork.shared_kv_layers],
            "modulator_start_layer": int(self.fork.modulator_start_layer),
            "modulator_kind": modulator_handle_kind(self.modulator),
            "modulator_layers": list(self.modulator_layer_indices()),
            "prefill_lora_off": bool(self.prefill_lora_off_verified),
            "prefill_calls": int(self.prefill_calls),
            "decode_calls": int(self.decode_calls),
            "cuda_graph_safe_capture": bool(self.buffers.cuda_graph_safe),
            "static_buffer_shape": [
                int(self.buffers.max_tokens),
                int(self.buffers.hidden_size),
            ],
            "buffers_filled": dict(self.buffers.filled),
        }


ONBForkWrappedModel = ONBModelWrapper


# ---------------------------------------------------------------------------
# Out-of-tree vLLM model registration
# ---------------------------------------------------------------------------


class ONBForCausalLM(nn.Module):
    """Out-of-tree vLLM model class wrapping a base model with ONB hooks.

    When instantiated by vLLM the base model class is resolved from the HF
    config architecture (or an explicit ``base_model`` passed by tests).
    Without ``vllm`` installed it can still wrap an explicit CPU ``base_model``
    for local verification.
    """

    supports_lora = True
    packed_modules_mapping = {}

    def __init__(
        self,
        vllm_config: Any = None,
        prefix: str = "",
        *,
        base_model: Any = None,
        fork: Optional[ForkDescriptor] = None,
        sensor_features: Optional[Sequence[str]] = None,
        modulator: Optional[ModulatorHandle] = None,
        **wrapper_kwargs: Any,
    ) -> None:
        super().__init__()
        self.vllm_config = vllm_config
        self.prefix = prefix
        if base_model is None and vllm_config is not None:
            base_model = self._build_base_from_vllm(vllm_config, prefix)
        self.wrapper: Optional[ONBModelWrapper] = None
        if base_model is not None:
            self.wrapper = ONBModelWrapper(
                base_model,
                fork=fork,
                sensor_features=sensor_features,
                modulator=modulator,
                **wrapper_kwargs,
            )

    @staticmethod
    def _build_base_from_vllm(vllm_config: Any, prefix: str) -> Any:
        try:
            from vllm.model_executor.models.registry import ModelRegistry  # type: ignore
        except Exception as exc:  # pragma: no cover - depends on vllm
            raise BackendUnavailableError(
                "ONBForCausalLM requires vllm to resolve the base model class"
            ) from exc
        model_config = getattr(vllm_config, "model_config", None)
        hf_config = getattr(model_config, "hf_config", None)
        archs = list(getattr(hf_config, "architectures", None) or [])
        base_arch = None
        for name in archs:
            if name and name != MODEL_ARCH:
                base_arch = str(name)
                break
        if base_arch is None:
            base_arch = "Qwen2ForCausalLM"
        model_config = getattr(vllm_config, "model_config", None)
        try:
            resolved = ModelRegistry.resolve_model_cls([base_arch], model_config)
        except TypeError:  # pragma: no cover - older vllm signature
            resolved = ModelRegistry.resolve_model_cls(base_arch)
        if isinstance(resolved, tuple):
            model_cls = resolved[0]
        else:
            model_cls = resolved
        try:
            return model_cls(vllm_config=vllm_config, prefix=prefix)
        except TypeError:  # pragma: no cover - custom signature
            return model_cls(vllm_config, prefix)

    @property
    def base_model(self) -> Any:
        return self.wrapper.base_model if self.wrapper is not None else None

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        if self.wrapper is not None:
            return self.wrapper.base_model(*args, **kwargs)
        raise RuntimeError("ONBForCausalLM has no base model loaded")

    def compute_logits(self, hidden_states: Any, sampling_metadata: Any = None) -> Any:
        if self.wrapper is None:
            raise RuntimeError("ONBForCausalLM has no base model loaded")
        fn = getattr(self.wrapper.base_model, "compute_logits", None)
        if not callable(fn):
            raise RuntimeError("wrapped base model does not implement compute_logits")
        try:
            return fn(hidden_states, sampling_metadata)
        except TypeError:
            return fn(hidden_states)

    def sample(self, logits: Any, sampling_metadata: Any) -> Any:
        if self.wrapper is None:
            raise RuntimeError("ONBForCausalLM has no base model loaded")
        fn = getattr(self.wrapper.base_model, "sample", None)
        if callable(fn):
            return fn(logits, sampling_metadata)
        return logits

    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self.wrapper is None:
            raise RuntimeError("ONBForCausalLM has no base model loaded")
        fn = getattr(self.wrapper.base_model, "get_input_embeddings", None)
        if callable(fn):
            return fn(input_ids)
        raise RuntimeError("wrapped base model does not implement get_input_embeddings")

    def onb_wrapper(self) -> Optional[ONBModelWrapper]:
        return self.wrapper

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> set[str]:
        if self.wrapper is None:
            raise RuntimeError("ONBForCausalLM has no base model loaded")
        base = self.wrapper.base_model
        loader = getattr(base, "load_weights", None)
        if callable(loader):
            return loader(weights)
        return set()


def _register_with_registry(registry: Any, arch: str, class_path: str) -> bool:
    """Idempotently register ``arch``; returns True if newly registered."""
    if registry is None:
        existed = arch in _LOCAL_MODEL_REGISTRY
        _LOCAL_MODEL_REGISTRY[arch] = class_path
        return not existed
    get_supported = getattr(registry, "get_supported_archs", None)
    if callable(get_supported):
        try:
            if arch in set(get_supported()):
                return False
        except Exception:
            pass
    register = getattr(registry, "register_model", None)
    if not callable(register):
        raise TypeError("registry does not expose register_model")
    register(arch, class_path)
    return True


def runtime_lora_updating_enabled() -> bool:
    """Return whether vLLM runtime LoRA resolver use is enabled."""
    raw = os.environ.get("VLLM_ALLOW_RUNTIME_LORA_UPDATING")
    if raw is None:
        # vLLM defaults this flag to False; registering the resolver is
        # harmless because vLLM only invokes resolvers when the flag is True.
        return False
    return str(raw).strip().lower() in ("1", "true", "yes", "on")


def _runtime_lora_explicitly_disabled() -> bool:
    raw = os.environ.get("VLLM_ALLOW_RUNTIME_LORA_UPDATING")
    if raw is None:
        return False
    return str(raw).strip().lower() in ("0", "false", "no", "off")


def _register_lora_resolver_plugin(
    registry: Any = None,
    resolver: Any = None,
    *,
    force: bool = False,
) -> bool:
    """Register :class:`ONBLoRAResolver` with ``LoRAResolverRegistry``.

    Official vLLM loads LoRA resolvers through the ``vllm.general_plugins``
    entry point (there is no standard ``vllm.lora.resolver`` entry-point
    group) and only uses them when ``VLLM_ALLOW_RUNTIME_LORA_UPDATING`` is
    truthy.  The import is guarded so the plugin remains importable without
    vLLM, and an explicit registry/resolver can be injected for CPU tests.
    """
    injected = registry is not None
    if _runtime_lora_explicitly_disabled() and not injected and not force:
        return False
    target = registry
    if target is None:
        try:
            from vllm.lora.resolver import LoRAResolverRegistry  # type: ignore

            target = LoRAResolverRegistry
        except ImportError:
            return False
        except Exception:
            return False
    try:
        if resolver is None:
            from .lora_resolver import ONBLoRAResolver

            resolver = ONBLoRAResolver()
        register = getattr(target, "register_resolver", None)
        if callable(register):
            register(LORA_RESOLVER_NAME, resolver)
            return True
        # Be tolerant of minimal mock registries that expose only the dict.
        resolvers = getattr(target, "resolvers", None)
        if isinstance(resolvers, dict):
            resolvers[LORA_RESOLVER_NAME] = resolver
            return True
    except Exception:
        return False
    return False


@dataclass
class ONBModelPlugin:
    """vLLM general plugin registering the ONB wrapped model + LoRA resolver."""

    name: str = PLUGIN_NAME
    model_arch: str = MODEL_ARCH
    model_class_path: str = MODEL_CLASS_PATH
    registry: Any = None
    register_lora_resolver: bool = True
    lora_resolver_registry: Any = None
    lora_resolver: Any = None
    registered: list[str] = field(default_factory=list)

    def register(
        self,
        registry: Any = None,
        *,
        lora_resolver_registry: Any = None,
    ) -> dict[str, Any]:
        target = self.registry if registry is None else registry
        if target is None:
            try:
                from vllm import ModelRegistry  # type: ignore

                target = ModelRegistry
            except Exception:
                target = None
        newly = _register_with_registry(target, self.model_arch, self.model_class_path)
        if newly and self.model_arch not in self.registered:
            self.registered.append(self.model_arch)
        lora_registry = (
            self.lora_resolver_registry
            if lora_resolver_registry is None
            else lora_resolver_registry
        )
        lora_registered = (
            _register_lora_resolver_plugin(
                registry=lora_registry,
                resolver=self.lora_resolver,
            )
            if self.register_lora_resolver
            else False
        )
        return {
            "plugin": self.name,
            "schema": MODEL_PLUGIN_SCHEMA,
            "model_arch": self.model_arch,
            "model_class": self.model_class_path,
            "registered": list(self.registered) if newly or target is None else [self.model_arch],
            "newly_registered": bool(newly),
            "registry": "vllm" if target is not None and target is not _LOCAL_MODEL_REGISTRY else "local",
            "lora_resolver_registered": bool(lora_registered),
            "lora_resolver_name": LORA_RESOLVER_NAME,
            "runtime_lora_updating_enabled": runtime_lora_updating_enabled(),
            "fork_schema": FORK_SCHEMA,
        }

    def register_onb_models(self, registry: Any = None) -> dict[str, Any]:
        return self.register(registry=registry)

    def __call__(self, registry: Any = None) -> dict[str, Any]:
        return self.register(registry=registry)


_DEFAULT_PLUGIN = ONBModelPlugin()


def register_onb_models(
    registry: Any = None,
    *,
    lora_resolver_registry: Any = None,
) -> dict[str, Any]:
    """Entry point for vLLM ``vllm.general_plugins`` (re-entrant).

    Registers both the ``ONBForCausalLM`` model wrapper and
    ``ONBLoRAResolver`` with ``LoRAResolverRegistry`` (when vLLM is installed
    or a registry is injected).
    """
    return _DEFAULT_PLUGIN.register(
        registry=registry,
        lora_resolver_registry=lora_resolver_registry,
    )


def onb_model_plugin() -> ONBModelPlugin:
    return _DEFAULT_PLUGIN


__all__ = [
    "MODEL_PLUGIN_SCHEMA",
    "MODEL_ARCH",
    "MODEL_CLASS_PATH",
    "PLUGIN_NAME",
    "LORA_RESOLVER_NAME",
    "ONBStepBuffers",
    "ONBForkHook",
    "ONBDecodeRow",
    "ONBModelWrapper",
    "ONBForkWrappedModel",
    "ONBForCausalLM",
    "ONBModelPlugin",
    "register_onb_models",
    "onb_model_plugin",
    "_LOCAL_MODEL_REGISTRY",
]
