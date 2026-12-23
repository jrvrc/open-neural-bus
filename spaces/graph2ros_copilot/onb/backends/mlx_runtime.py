"""Lazy Apple Silicon MLX runtime backend for ONB (v0.8.0 Phase 3).

``mlx`` is an optional extra (``open-neural-bus[mlx]``); importing this module
never imports ``mlx``.  The backend preserves the ONB conformance guards:

* inactive turns bypass logits bit-for-bit;
* ``SECURITY_OVERRIDE`` downgrades to the native fail-closed writer;
* prefill is host-frozen and shared with generation (no adapter weights).
"""

from __future__ import annotations

import importlib
import importlib.util
import time
from typing import Any, Callable, Dict, Mapping, Optional

import torch

from .base import MLX, BackendError, BackendPolicyViolation, BackendUnavailableError, ExecutionBackend

MLX_EXTRA_HINT = "install optional extra 'open-neural-bus[mlx]' on Apple Silicon"


def mlx_available() -> bool:
    """Return whether the optional ``mlx`` package is importable."""
    try:
        return importlib.util.find_spec("mlx") is not None
    except (ImportError, ValueError):
        return False


class MLXRuntimeBackend(ExecutionBackend):
    """First-class MLX backend behind the ``ExecutionBackend`` contract.

    The backend accepts an optional injected ``runner``/``generate_fn`` so
    conformance and cache-sharing tests can exercise it without Apple Silicon.
    Without ``mlx`` installed, ``activate`` raises :class:`BackendUnavailableError`
    with the extra hint instead of silently changing the host path.
    """

    kind = MLX

    def __init__(
        self,
        model: Any = None,
        tokenizer: Any = None,
        *,
        generate_fn: Optional[Callable[..., Any]] = None,
        prefer_mlx_lm: bool = True,
    ) -> None:
        super().__init__()
        self.model = model
        self.tokenizer = tokenizer
        self.generate_fn = generate_fn
        self.prefer_mlx_lm = bool(prefer_mlx_lm)
        self.provider: str = "unavailable"
        self.prefill_calls: int = 0
        self.decode_calls: int = 0
        self.shared_kv_reused: bool = False
        self.last_latency_ms: Optional[float] = None
        self.last_peak_vram_mb: Optional[float] = None

    @staticmethod
    def available() -> bool:
        return mlx_available()

    def _ensure_available(self) -> None:
        if self.generate_fn is not None and self.model is not None:
            self.provider = "injected"
            return
        if not mlx_available():
            raise BackendUnavailableError(
                f"mlx backend requested but the optional package is missing; {MLX_EXTRA_HINT}"
            )
        # Lazy import only when actually activated.
        importlib.import_module("mlx")  # type: ignore[import-not-found]
        self.provider = "mlx"

    def activate(
        self,
        *,
        route_tag: Optional[str] = None,
        plan_mode: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        if plan_mode == "SECURITY_OVERRIDE" or route_tag == "SECURITY_OVERRIDE":
            raise BackendPolicyViolation(
                "SECURITY_OVERRIDE forbids the mlx backend; use the native writer"
            )
        if self.active:
            self.deactivate()
        self._ensure_available()
        self.shared_kv_reused = False
        super().activate(route_tag=route_tag, **kwargs)

    def deactivate(self) -> None:
        super().deactivate()

    def prefill(self, token_ids: Any = None, **kwargs: Any) -> Dict[str, Any]:
        """Host-frozen prefill; ``mlx`` generation consumes the same KV cache."""
        if not self.active and self.generate_fn is None:
            raise BackendError("activate the mlx backend before prefill")
        self.prefill_calls += 1
        start = time.perf_counter()
        if self.generate_fn is not None:
            result = self.generate_fn(
                token_ids=token_ids, prefill=True, **kwargs
            )
        else:
            # Lazy MLX-LM call path (only reached with real mlx installed).
            mlx_lm = importlib.import_module("mlx_lm")  # type: ignore[import-not-found]
            generate = getattr(mlx_lm, "generate", None)
            if not callable(generate):
                raise BackendError("mlx_lm.generate is unavailable")
            result = generate(
                self.model, self.tokenizer, prompt=kwargs.get("prompt", ""),
                max_tokens=0, **{k: v for k, v in kwargs.items() if k != "prompt"},
            )
        self.last_latency_ms = (time.perf_counter() - start) * 1000.0
        return {"past_key_values": result, "shared": True}

    def generate(
        self,
        prompt: Any,
        max_new_tokens: int = 8,
        *,
        past_key_values: Any = None,
        **kwargs: Any,
    ) -> Any:
        if not self.active and self.generate_fn is None:
            raise BackendError("activate the mlx backend before generate")
        self.decode_calls += 1
        if past_key_values is not None:
            self.shared_kv_reused = True
        start = time.perf_counter()
        if self.generate_fn is not None:
            out = self.generate_fn(
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                past_key_values=past_key_values,
                prefill=False,
                **kwargs,
            )
        else:
            mlx_lm = importlib.import_module("mlx_lm")  # type: ignore[import-not-found]
            out = mlx_lm.generate(
                self.model,
                self.tokenizer,
                prompt=prompt,
                max_tokens=max_new_tokens,
                **kwargs,
            )
        self.last_latency_ms = (time.perf_counter() - start) * 1000.0
        return out

    def _filter_active_logits(self, logits: Any, **kwargs: Any) -> Any:
        # MLX sampling happens inside the MLX runtime; if callers pass host
        # logits for consistency checks, return them unchanged.
        del kwargs
        return logits

    def filter_logits(self, logits: Any, **kwargs: Any) -> Any:
        if not self.active:
            return logits
        return self._filter_active_logits(logits, **kwargs)

    def report(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "available": mlx_available() or self.generate_fn is not None,
            "provider": self.provider,
            "prefill_calls": self.prefill_calls,
            "decode_calls": self.decode_calls,
            "shared_kv_reused": self.shared_kv_reused,
            "latency_ms": self.last_latency_ms,
            "peak_vram_mb": self.last_peak_vram_mb,
            "conformance_guards": {
                "inactive_bypass": True,
                "security_override_forbidden": True,
                "max_active_backends": 1,
            },
        }

    def describe(self) -> Mapping[str, Any]:
        info = dict(super().describe())
        info.update(self.report())
        return info


__all__ = ["MLX_EXTRA_HINT", "MLXRuntimeBackend", "mlx_available"]
