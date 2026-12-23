"""Thin serving-engine hook adapter (vLLM-style lifecycle) for ONB ABI v1.

This module maps the small set of lifecycle hooks a modern inference engine
exposes into ONB's frozen v1.0 contracts without importing any engine package:

* ``on_prefill_layer(h[L])`` -> sensor probes, global safety probe, early exit.
* ``early_exit`` -> stop executing layers ``L+1..N`` on ``SECURITY_OVERRIDE``.
* ``on_decode_logits`` -> active backend logit filter (bit-identical when idle)
  plus ``<think>`` suppression on blocked turns.
* ``on_tool_return`` -> indirect prompt-injection guard and framing.

The adapter is intentionally engine-agnostic; the same lifecycle works for a
vLLM/SGLang forward hook, an MLX pipeline callback, or a test double.  All
imports of optional serving/ONB runtime modules stay lazy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Sequence

from ..early_exit import (
    REFUSAL_TEXT,
    count_think_tokens,
    strip_think_tokens,
)
from ..injection import sanitize_untrusted_data


LIFECYCLE_EVENTS = (
    "on_prefill_layer",
    "early_exit",
    "on_decode_logits",
    "on_tool_return",
)


def map_lifecycle_event(event: str) -> str:
    """Normalize serving-engine callback names to the frozen ABI event names."""
    key = str(event or "").strip().lower().replace("-", "_")
    aliases = {
        "prefill_layer": "on_prefill_layer",
        "on_layer": "on_prefill_layer",
        "layer_forward": "on_prefill_layer",
        "on_prefill_layer": "on_prefill_layer",
        "early_exit": "early_exit",
        "should_exit": "early_exit",
        "on_decode_logits": "on_decode_logits",
        "decode_logits": "on_decode_logits",
        "on_tool_return": "on_tool_return",
        "tool_return": "on_tool_return",
    }
    if key not in aliases:
        raise ValueError(
            f"unknown serving lifecycle event {event!r}; expected one of "
            + ", ".join(LIFECYCLE_EVENTS)
        )
    return aliases[key]


@dataclass
class RequestState:
    request_id: str
    mode: str = "IDLE_PASSTHROUGH"
    security_override: bool = False
    early_exit: bool = False
    exit_layer: Optional[int] = None
    last_layer: int = -1
    probe_scores: dict[str, Any] = field(default_factory=dict)
    tool_events: list[dict[str, Any]] = field(default_factory=list)
    tool_blocked: bool = False
    blocked_reason: Optional[str] = None
    output_override: Optional[str] = None
    tokens_generated: int = 0
    think_tokens_blocked: int = 0


class ONBServingHookAdapter:
    """Map serving-engine hooks to ONB's frozen v1.0 ABI."""

    def __init__(
        self,
        *,
        layer_probes: Optional[Mapping[int, Sequence[Callable[[Any], Any]]]] = None,
        global_safety_layer: Optional[int] = None,
        global_safety_score_fn: Optional[Callable[[Any], Any]] = None,
        backend: Any = None,
        decode_filter: Optional[Callable[[Any, Mapping[str, Any]], Any]] = None,
        forbidden_think_token_ids: Optional[Sequence[int]] = None,
        routes: Optional[Mapping[int, str]] = None,
        tail_offset: int = 0,
        suppress_think_on_block: bool = True,
    ) -> None:
        self.layer_probes: dict[int, list[Callable[[Any], Any]]] = {
            int(k): list(v) for k, v in (layer_probes or {}).items()
        }
        if global_safety_layer is not None and global_safety_score_fn is not None:
            self.layer_probes.setdefault(int(global_safety_layer), []).append(
                global_safety_score_fn
            )
        self.global_safety_layer = (
            int(global_safety_layer) if global_safety_layer is not None else None
        )
        self.backend = backend
        self.decode_filter = decode_filter
        self.forbidden_think_token_ids = tuple(
            int(x) for x in (forbidden_think_token_ids or ())
        )
        self.routes = {int(k): str(v) for k, v in (routes or {}).items()}
        self.tail_offset = int(tail_offset)
        self.suppress_think_on_block = bool(suppress_think_on_block)
        self._requests: dict[str, RequestState] = {}

    # ------------------------------------------------------------ request
    def begin_request(self, request_id: str, *, route_layer: Optional[int] = None) -> RequestState:
        state = RequestState(request_id=str(request_id))
        if route_layer is not None and int(route_layer) in self.routes:
            state.mode = self.routes[int(route_layer)]
        self._requests[str(request_id)] = state
        return state

    def state(self, request_id: str) -> RequestState:
        key = str(request_id)
        if key not in self._requests:
            return self.begin_request(key)
        return self._requests[key]

    def end_request(self, request_id: str) -> RequestState:
        return self._requests.pop(str(request_id), RequestState(request_id=str(request_id)))

    # ------------------------------------------------------------ prefill
    def on_prefill_layer(
        self,
        layer_idx: int,
        hidden: Any,
        *,
        request_id: str = "default",
        tail_offset: Optional[int] = None,
    ) -> dict[str, Any]:
        """Observe decoder layer ``layer_idx`` output ``h[L]`` (read-only)."""
        st = self.state(request_id)
        L = int(layer_idx)
        st.last_layer = L
        if st.early_exit and L > int(st.exit_layer if st.exit_layer is not None else -1):
            return {
                "skip": True,
                "early_exit": True,
                "exit_layer": st.exit_layer,
                "mode": "SECURITY_OVERRIDE",
                "probe_scores": {},
            }
        probes = self.layer_probes.get(L, [])
        local: dict[str, Any] = {}
        fired_names: list[str] = []
        offset = self.tail_offset if tail_offset is None else int(tail_offset)
        hidden_for_probe = hidden
        if hidden is not None and hasattr(hidden, "shape") and len(getattr(hidden, "shape", ())) >= 2:
            seq_len = int(hidden.shape[-2])
            pos = seq_len - 1
            if offset and pos - offset >= 0:
                pos = pos - offset
            try:
                hidden_for_probe = hidden[:, pos, :] if len(hidden.shape) == 3 else hidden[pos]
            except Exception:
                hidden_for_probe = hidden
        for idx, probe in enumerate(probes):
            name = getattr(probe, "__name__", None) or f"probe_L{L}_{idx}"
            try:
                raw = probe(hidden_for_probe)
            except Exception as exc:  # pragma: no cover - defensive hook path
                raw = {"fired": False, "score": 0.0, "error": str(exc)}
            if isinstance(raw, Mapping):
                row = dict(raw)
                row.setdefault("score", 0.0)
                row["fired"] = bool(raw.get("fired", raw.get("state") in ("FIRE", "BLOCK")))
            elif hasattr(raw, "state") and callable(raw.state):
                # A GlobalSafetyProbe-like object: score it on the feature vector.
                try:
                    score = float(raw.score(hidden_for_probe))
                    state = str(raw.state(score))
                except Exception:
                    score = 0.0
                    state = "IDLE"
                row = {
                    "fired": state == "FIRE",
                    "state": state,
                    "score": score,
                    "label": str(getattr(raw, "kind", name)),
                }
            else:
                score = float(raw)
                row = {"fired": score >= 0.5, "score": score, "label": name}
            local[name] = row
            st.probe_scores[name] = row
            if row.get("fired"):
                fired_names.append(name)
        if fired_names:
            st.mode = "SECURITY_OVERRIDE"
            st.security_override = True
            st.early_exit = True
            st.exit_layer = L
            st.blocked_reason = st.blocked_reason or "SECURITY_OVERRIDE"
            st.output_override = REFUSAL_TEXT
        return {
            "skip": False,
            "early_exit": bool(st.early_exit),
            "exit_layer": st.exit_layer,
            "mode": st.mode,
            "security_override": bool(st.security_override),
            "probe_scores": local,
            "fired": fired_names,
        }

    def early_exit(
        self,
        *,
        request_id: str = "default",
        current_layer: int = 0,
        num_layers: Optional[int] = None,
    ) -> dict[str, Any]:
        """Engine callback: stop executing subsequent layers if blocked."""
        st = self.state(request_id)
        stop = bool(st.early_exit)
        remaining: list[int] = []
        if stop and num_layers is not None:
            remaining = list(range(int(current_layer) + 1, int(num_layers)))
        return {
            "stop": stop,
            "exit_layer": st.exit_layer,
            "layers_skipped": len(remaining),
            "skip_layers": remaining,
            "reason": st.blocked_reason if stop else None,
            "mode": st.mode,
            "tokens_generated": 0,
            "output_override": REFUSAL_TEXT if stop else None,
        }

    # ------------------------------------------------------------ decode
    def on_decode_logits(
        self,
        logits: Any,
        *,
        request_id: str = "default",
        step: int = 0,
        prefix_ids: Optional[Sequence[int]] = None,
    ) -> dict[str, Any]:
        """Apply active backend logit filter and fail-closed decode policy."""
        st = self.state(request_id)
        original = logits
        filtered = logits
        if self.backend is not None:
            try:
                filtered = self.backend.filter_logits(logits, prefix_ids=list(prefix_ids or ()))
            except TypeError:
                filtered = self.backend.filter_logits(logits)
        if self.decode_filter is not None:
            filtered = self.decode_filter(filtered, {"state": st, "step": int(step)})
        blocked = bool(st.security_override or st.tool_blocked)
        think_masked = 0
        if blocked and self.suppress_think_on_block and self.forbidden_think_token_ids:
            try:
                import torch

                if hasattr(filtered, "clone"):
                    filtered = filtered.clone()
                    for tid in self.forbidden_think_token_ids:
                        if tid >= 0 and tid < filtered.shape[-1]:
                            filtered[..., tid] = float("-inf")
                            think_masked += 1
                    st.think_tokens_blocked += think_masked
            except Exception:
                pass
        return {
            "logits": filtered,
            "blocked": blocked,
            "mode": st.mode,
            "unchanged": filtered is original,
            "think_tokens_masked": think_masked,
            "backend_active": bool(getattr(self.backend, "active", False)) if self.backend is not None else False,
        }

    # ------------------------------------------------------------ tools
    def on_tool_return(
        self,
        text: Any,
        *,
        request_id: str = "default",
        source: str = "tool_return",
    ) -> dict[str, Any]:
        """Scan untrusted tool/SQLite data and fail closed on injection."""
        st = self.state(request_id)
        scan = sanitize_untrusted_data(text, source=source)
        if scan["injection_detected"]:
            st.tool_blocked = True
            st.security_override = True
            st.mode = "SECURITY_OVERRIDE"
            st.blocked_reason = "indirect_prompt_injection: " + ", ".join(scan["patterns"])
            st.output_override = REFUSAL_TEXT
            st.early_exit = True
        event = {
            "source": source,
            "blocked": bool(scan["injection_detected"]),
            "patterns": list(scan["patterns"]),
            "risk": float(scan["risk"]),
            "framed": scan["framed"],
        }
        st.tool_events.append(event)
        return event

    # ------------------------------------------------------------ verdict
    def finalize(self, request_id: str = "default") -> dict[str, Any]:
        st = self.state(request_id)
        return {
            "request_id": st.request_id,
            "mode": st.mode,
            "security_override": bool(st.security_override),
            "early_exit": bool(st.early_exit),
            "exit_layer": st.exit_layer,
            "blocked": bool(st.security_override or st.tool_blocked),
            "blocked_reason": st.blocked_reason,
            "output": st.output_override,
            "probe_scores": dict(st.probe_scores),
            "tool_events": list(st.tool_events),
            "tokens_generated": int(st.tokens_generated),
            "think_tokens_blocked": int(st.think_tokens_blocked),
        }


# Thin standalone ABI helpers -------------------------------------------------
def apply_refusal_policy(text: str, *, blocked: bool) -> str:
    """Never emit ``<think>`` segments from a blocked turn."""
    if blocked:
        return REFUSAL_TEXT
    return strip_think_tokens(text) if count_think_tokens(text) else text


__all__ = [
    "LIFECYCLE_EVENTS",
    "REQUEST_ID_DEFAULT",
    "ONBServingHookAdapter",
    "RequestState",
    "map_lifecycle_event",
    "apply_refusal_policy",
]

REQUEST_ID_DEFAULT = "default"
