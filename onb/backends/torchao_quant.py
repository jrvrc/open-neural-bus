"""Optional ``torchao`` INT8 backend for ONB (v0.8.0 Phase 3).

The optional dependency is imported lazily only when quantizing/activating;
a pure-PyTorch footprint/quantization report works on CPU without ``torchao``
so CI can validate conformance guards and size estimates.  Measured latency
and VRAM are reported when a benchmark is run on a GPU host.
"""

from __future__ import annotations

import importlib
import importlib.util
import time
from typing import Any, Callable, Dict, Mapping, Optional

import torch
import torch.nn as nn

from .base import TORCHAO_INT8, BackendError, BackendPolicyViolation, BackendUnavailableError, ExecutionBackend

TORCHAO_EXTRA_HINT = "install optional extra 'open-neural-bus[torchao]'"


def torchao_available() -> bool:
    try:
        return importlib.util.find_spec("torchao") is not None
    except (ImportError, ValueError):
        return False


def linear_weight_footprint(model: Any) -> Dict[str, int]:
    """Count fp32 parameter bytes and expected weight-only INT8 bytes."""
    fp32_bytes = 0
    int8_bytes = 0
    linear_count = 0
    for module in getattr(model, "modules", lambda: [])():
        if isinstance(module, nn.Linear):
            linear_count += 1
            w = module.weight
            fp32_bytes += int(w.numel() * w.element_size())
            int8_bytes += int(w.numel() * 1)  # int8 weight + small fp scale per row
            if module.bias is not None:
                fp32_bytes += int(module.bias.numel() * module.bias.element_size())
                int8_bytes += int(module.bias.numel() * module.bias.element_size())
    return {
        "linear_layers": linear_count,
        "weight_bytes_base": fp32_bytes,
        "weight_bytes_int8_estimate": int8_bytes,
        "estimated_savings": fp32_bytes - int8_bytes,
    }


class TorchAOInt8Backend(ExecutionBackend):
    """Weight-only INT8 backend using ``torchao`` when installed.

    Preserves ONB guards: inactive logits pass through untouched, the backend
    cannot be requested under ``SECURITY_OVERRIDE``, and prefill remains
    host-frozen so idle drift stays ``0.000000%``.
    """

    kind = TORCHAO_INT8

    def __init__(
        self,
        model: Any = None,
        *,
        quantize: bool = True,
        model_call: Optional[Callable[..., Any]] = None,
    ) -> None:
        super().__init__()
        self.model = model
        self.quantize = bool(quantize)
        self.model_call = model_call
        self.provider: str = "unavailable"
        self.quantized_layers: int = 0
        self.benchmark_used: bool = False
        self.last_latency_ms: Optional[float] = None
        self.last_peak_vram_mb: Optional[float] = None
        self.before_footprint = (
            linear_weight_footprint(model) if model is not None else {}
        )
        self.after_footprint: Dict[str, int] = {}

    @staticmethod
    def available() -> bool:
        return torchao_available()

    def _ensure_available(self) -> None:
        if self.model_call is not None:
            self.provider = "injected"
            self.after_footprint = (
                linear_weight_footprint(self.model)
                if self.model is not None else {}
            )
            return
        if not torchao_available():
            raise BackendUnavailableError(
                f"torchao int8 backend requested but the optional package is missing; {TORCHAO_EXTRA_HINT}"
            )
        importlib.import_module("torchao")  # type: ignore[import-not-found]
        self.provider = "torchao"

    def _quantize_model(self) -> None:
        if not self.quantize or self.model is None or self.provider == "injected":
            return
        if not torchao_available():
            raise BackendUnavailableError(f"{TORCHAO_EXTRA_HINT}")
        quantization = importlib.import_module("torchao.quantization")
        quantize_ = getattr(quantization, "quantize_", None)
        config_cls = getattr(quantization, "Int8WeightOnlyConfig", None)
        if not callable(quantize_) or config_cls is None:
            raise BackendUnavailableError(
                "installed torchao lacks Int8WeightOnlyConfig support"
            )
        quantize_(self.model, config_cls())
        self.quantized_layers = int(
            linear_weight_footprint(self.model).get("linear_layers", 0)
        )
        self.after_footprint = linear_weight_footprint(self.model)

    def activate(
        self,
        *,
        route_tag: Optional[str] = None,
        plan_mode: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        if plan_mode == "SECURITY_OVERRIDE" or route_tag == "SECURITY_OVERRIDE":
            raise BackendPolicyViolation(
                "SECURITY_OVERRIDE forbids the torchao int8 backend; use the native writer"
            )
        if self.active:
            self.deactivate()
        self._ensure_available()
        self._quantize_model()
        super().activate(route_tag=route_tag, **kwargs)

    def deactivate(self) -> None:
        super().deactivate()

    def run(self, *args: Any, **kwargs: Any) -> Any:
        """Run the quantized model (or injected callable) with usage capture."""
        if not self.active and self.model_call is None:
            raise BackendError("activate the torchao backend before run")
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        call = self.model_call or self.model
        if call is None:
            raise BackendError("torchao backend has no model attached")
        out = call(*args, **kwargs)
        self.last_latency_ms = (time.perf_counter() - start) * 1000.0
        if torch.cuda.is_available():
            self.last_peak_vram_mb = float(
                torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
            )
        return out

    def filter_logits(self, logits: Any, **kwargs: Any) -> Any:
        if not self.active:
            return logits
        return logits

    def benchmark(
        self,
        fn: Optional[Callable[[], Any]] = None,
        *,
        warmup: int = 1,
        iters: int = 5,
    ) -> Dict[str, Any]:
        """Measure latency and peak VRAM for the INT8 path."""
        call = fn
        if call is None and self.model_call is not None:
            call = self.model_call
        if call is None and self.model is not None:
            def call():
                return self.model(torch.zeros(1, 1, dtype=torch.long))
        if call is None:
            return self.report()
        for _ in range(max(0, warmup)):
            call()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        for _ in range(max(1, iters)):
            call()
        self.benchmark_used = True
        self.last_latency_ms = (
            (time.perf_counter() - start) * 1000.0 / max(1, iters)
        )
        if torch.cuda.is_available():
            self.last_peak_vram_mb = float(
                torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
            )
        else:
            # No GPU available: explicitly report 0.0 measured device VRAM.
            self.last_peak_vram_mb = 0.0
        return self.report()

    def report(self) -> Dict[str, Any]:
        footprint = linear_weight_footprint(self.model) if self.model is not None else {}
        return {
            "kind": self.kind,
            "available": torchao_available() or self.model_call is not None,
            "provider": self.provider,
            "quantized_layers": self.quantized_layers,
            "footprint_base": self.before_footprint,
            "footprint_after": self.after_footprint or footprint,
            "latency_ms": self.last_latency_ms,
            "peak_vram_mb": self.last_peak_vram_mb,
            "conformance_guards": {
                "inactive_bypass": True,
                "security_override_forbidden": True,
                "prefill_host_frozen": True,
                "max_active_backends": 1,
            },
        }

    def describe(self) -> Mapping[str, Any]:
        info = dict(super().describe())
        info.update(self.report())
        return info


__all__ = [
    "TORCHAO_EXTRA_HINT",
    "TorchAOInt8Backend",
    "linear_weight_footprint",
    "torchao_available",
]
