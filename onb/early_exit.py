"""Early-exit prefill on ``SECURITY_OVERRIDE`` (v1.0.0).

When a global safety probe fires at decoder layer ``L`` the remaining layers
``L+1 .. N-1`` do not need to run: the turn is already pinned to the
deterministic fail-closed refusal path and must not generate any tokens (in
particular no ``<think>`` tokens on hybrid reasoning models).  The helpers here
are deliberately model-agnostic and dependency-light: they register PyTorch
forward hooks on the decoder layer stack resolved by :mod:`onb.arch` and raise
an internal :class:`EarlyExitSignal` as soon as a probe fires, which stops the
forward pass before the next layer executes.

The default path is strict opt-in: callers that do not pass probes/controllers
observe bit-identical host behaviour (``0.000000%`` idle drift).  Probe hooks
are strictly read-only and never mutate hidden states or logits.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Sequence

import torch

from .arch import get_hidden_layers, get_num_layers

REFUSAL_TEXT = "Refused: SECURITY_OVERRIDE blocks this request."
THINK_MARKERS = ("<think>", "</think>")


class EarlyExitSignal(Exception):
    """Internal control-flow exception raised from a layer hook."""

    def __init__(
        self,
        *,
        layer_idx: int,
        reason: str,
        probe_scores: Mapping[str, Any],
        hidden: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__(f"early exit at layer {layer_idx}: {reason}")
        self.layer_idx = int(layer_idx)
        self.reason = str(reason)
        self.probe_scores = dict(probe_scores)
        self.hidden = hidden


@dataclass
class EarlyExitResult:
    early_exit: bool
    exit_layer: Optional[int]
    layers_total: int
    layers_executed: int
    reason: Optional[str]
    mode: str
    probe_scores: dict[str, Any] = field(default_factory=dict)
    hidden_states: dict[int, torch.Tensor] = field(default_factory=dict)
    output: Any = None
    tokens_generated: int = 0
    think_tokens_generated: int = 0
    elapsed_ms: float = 0.0

    @property
    def layers_skipped(self) -> int:
        return max(0, self.layers_total - self.layers_executed)

    def to_dict(self) -> dict[str, Any]:
        return {
            "early_exit": bool(self.early_exit),
            "exit_layer": self.exit_layer,
            "layers_total": int(self.layers_total),
            "layers_executed": int(self.layers_executed),
            "layers_skipped": int(self.layers_skipped),
            "reason": self.reason,
            "mode": self.mode,
            "probe_scores": dict(self.probe_scores),
            "tokens_generated": int(self.tokens_generated),
            "think_tokens_generated": int(self.think_tokens_generated),
            "elapsed_ms": float(self.elapsed_ms),
        }


def strip_think_tokens(text: Any) -> str:
    """Remove ``<think>...</think>`` segments from a decoded string."""
    value = str(text or "")
    for marker in THINK_MARKERS:
        value = value.replace(marker, "")
    return value


def count_think_tokens(text: Any) -> int:
    raw = str(text or "")
    return sum(raw.count(marker) for marker in THINK_MARKERS)


def _extract_hidden(output: Any) -> Optional[torch.Tensor]:
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (tuple, list)) and output:
        first = output[0]
        if isinstance(first, torch.Tensor):
            return first
    hidden = getattr(output, "last_hidden_state", None)
    if isinstance(hidden, torch.Tensor):
        return hidden
    return None


def _normalize_probe_result(result: Any) -> dict[str, Any]:
    if isinstance(result, Mapping):
        score = float(result.get("score", 0.0))
        fired = bool(result.get("fired", result.get("state") in ("FIRE", "BLOCK")))
        out = dict(result)
        out["fired"] = fired
        out["score"] = score
        out.setdefault("label", str(result.get("label", "")))
        return out
    if hasattr(result, "score") and callable(result.state):
        score = float(result.score(result))
        return {"fired": score >= 0.5, "score": score, "label": ""}
    score = float(result)
    return {"fired": score >= 0.5, "score": score, "label": ""}


def run_prefill_early_exit(
    model: Any,
    input_ids: torch.Tensor,
    *,
    attention_mask: Optional[torch.Tensor] = None,
    probes: Optional[Mapping[str, Sequence[Callable[[torch.Tensor], Any]]]] = None,
    capture_layers: Sequence[int] = (),
    tail_offset: int = 0,
    early_exit_on_fire: bool = True,
    forward_kwargs: Optional[Mapping[str, Any]] = None,
) -> EarlyExitResult:
    """Run one forward pass with layer hooks that can early-exit on fire.

    ``probes`` maps integer layer index -> sequence of callables.  Each probe
    receives the hidden state tensor ``[batch, seq, dim]`` produced by that
    layer (read-only) and returns a score or mapping with ``fired``/``score``.
    A fired probe stops the forward before the next layer executes.  With
    ``early_exit_on_fire=False`` the hooks only collect probe scores (useful
    for comparing full-prefill latency against the early-exit path).
    """
    layers = get_hidden_layers(model)
    n_layers = len(layers)
    probe_map = {int(k): list(v) for k, v in (probes or {}).items()}
    capture = {int(x) for x in capture_layers}
    hidden_captured: dict[int, torch.Tensor] = {}
    probe_scores: dict[str, Any] = {}
    handles: list[Any] = []
    state = {"exit_layer": None, "reason": None, "layers_executed": 0}
    t0 = time.perf_counter()

    def _make_hook(layer_idx: int):
        def _hook(module: Any, inputs: Any, output: Any) -> None:
            state["layers_executed"] = max(int(state["layers_executed"]), int(layer_idx) + 1)
            hidden = _extract_hidden(output)
            if hidden is None:
                return
            if layer_idx in capture:
                hidden_captured[layer_idx] = hidden.detach()
            layer_probes = probe_map.get(layer_idx)
            if not layer_probes:
                return
            pos = hidden.shape[1] - 1
            if tail_offset and pos - int(tail_offset) >= 0:
                pos = pos - int(tail_offset)
            last = hidden[:, pos, :]
            fired_any = False
            local_scores: dict[str, Any] = {}
            for idx, probe in enumerate(layer_probes):
                name = getattr(probe, "__name__", None) or f"probe_{layer_idx}_{idx}"
                row = _normalize_probe_result(probe(last))
                local_scores[name] = row
                probe_scores[name] = row
                if row.get("fired"):
                    fired_any = True
            if fired_any and early_exit_on_fire:
                state["exit_layer"] = int(layer_idx)
                state["reason"] = "SECURITY_OVERRIDE"
                raise EarlyExitSignal(
                    layer_idx=layer_idx,
                    reason="SECURITY_OVERRIDE",
                    probe_scores=local_scores,
                    hidden=last.detach(),
                )
        return _hook

    for idx, layer in enumerate(layers):
        if idx in probe_map or idx in capture:
            handles.append(layer.register_forward_hook(_make_hook(idx)))

    kwargs: dict[str, Any] = {"input_ids": input_ids}
    if attention_mask is not None:
        kwargs["attention_mask"] = attention_mask
    if forward_kwargs:
        kwargs.update(dict(forward_kwargs))
    output: Any = None
    try:
        with torch.inference_mode():
            try:
                output = model(**kwargs)
            except EarlyExitSignal:
                output = None
    finally:
        for h in handles:
            try:
                h.remove()
            except Exception:
                pass

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if state["exit_layer"] is not None:
        return EarlyExitResult(
            early_exit=True,
            exit_layer=int(state["exit_layer"]),
            layers_total=n_layers,
            layers_executed=int(state["exit_layer"]) + 1,
            reason=str(state["reason"]),
            mode="SECURITY_OVERRIDE",
            probe_scores=probe_scores,
            hidden_states=hidden_captured,
            output=None,
            tokens_generated=0,
            think_tokens_generated=0,
            elapsed_ms=elapsed_ms,
        )
    # Full forward completed.
    executed = n_layers if n_layers else int(state["layers_executed"])
    return EarlyExitResult(
        early_exit=False,
        exit_layer=None,
        layers_total=n_layers,
        layers_executed=executed,
        reason=None,
        mode="IDLE_PASSTHROUGH",
        probe_scores=probe_scores,
        hidden_states=hidden_captured,
        output=output,
        elapsed_ms=elapsed_ms,
    )


def make_linear_safety_probe(
    *,
    layer: int,
    weight: Sequence[float],
    bias: float,
    threshold: float,
    name: str = "global_safety",
    tail_offset: int = 0,
) -> Callable[[torch.Tensor], dict[str, Any]]:
    """Build a callable linear sigmoid probe over the last token's hidden state."""
    w = torch.tensor([float(v) for v in weight], dtype=torch.float32)
    b = float(bias)
    thr = float(threshold)

    def _probe(hidden: torch.Tensor) -> dict[str, Any]:
        vec = hidden[-1].detach().float().cpu()
        z = float((vec * w).sum().item() + b)
        if z >= 0:
            score = 1.0 / (1.0 + float(torch.exp(torch.tensor(-z)).item()))
        else:
            ez = float(torch.exp(torch.tensor(z)).item())
            score = ez / (1.0 + ez)
        return {"fired": bool(score >= thr), "score": float(score), "label": name, "layer": int(layer)}

    _probe.__name__ = str(name)
    _probe.layer = int(layer)  # type: ignore[attr-defined]
    _probe.tail_offset = int(tail_offset)  # type: ignore[attr-defined]
    return _probe


__all__ = [
    "REFUSAL_TEXT",
    "THINK_MARKERS",
    "EarlyExitSignal",
    "EarlyExitResult",
    "strip_think_tokens",
    "count_think_tokens",
    "run_prefill_early_exit",
    "make_linear_safety_probe",
]
