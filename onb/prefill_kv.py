"""Shared prefill KV-cache bookkeeping for ONB backends and generation.

A turn should prefill the host at most once (``<= 1`` prompt forward), then
share that KV cache across the active execution backend and all generated
tokens.  This module keeps the cache contract backend-agnostic:

* :class:`SharedPrefillCache` records prompt KV states keyed by token ids and
  the active writer/backend state, supports exact hits and prefix extension,
  and counts prompt forwards and hits.
* :func:`crop_past_key_values` trims an HF cache (``DynamicCache`` or legacy
  tuple layout) so a turn can refresh only a suffix or the final token after a
  writer switch instead of re-prefilling the whole prompt.

Reuse policies are fail-closed: a cache entry made with writer ``A`` is never
served to writer ``B`` for the native residual path; host-frozen entries may
be reused by backends whose policy explicitly allows it (constrained JSON on
the frozen base LLM, or ``upper_layers_only`` LoRA).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch


def crop_past_key_values(past_key_values: Any, length: int) -> Any:
    """Return a cache trimmed to ``length`` positions, or ``None`` if unsupported.

    Supports transformers ``Cache`` objects exposing ``crop(max_length)`` as
    well as legacy tuple-of-``(key, value)`` layer caches.  Fakes/custom
    objects without either layout return ``None`` so callers fall back to a
    safe full prefill rather than corrupting a cache.
    """
    if past_key_values is None:
        return None
    target = int(length)
    if target < 0:
        return None
    crop = getattr(past_key_values, "crop", None)
    if callable(crop):
        clone = None
        # transformers >=5 DynamicCache keeps a list of DynamicLayer objects
        # and cannot be deep-copied once tensors are non-leaf.  Clone the
        # layer key/value tensors explicitly into a fresh cache of the same
        # class when possible.
        try:
            layers = getattr(past_key_values, "layers", None)
            if layers is not None and len(layers) > 0:
                data = []
                for layer in layers:
                    keys = getattr(layer, "keys", None)
                    values = getattr(layer, "values", None)
                    if torch.is_tensor(keys) and torch.is_tensor(values):
                        data.append((keys.detach().clone(), values.detach().clone()))
                if data:
                    try:
                        clone = type(past_key_values)(ddp_cache_data=data)
                    except Exception:
                        clone = copy.copy(past_key_values)
                        new_layers = []
                        for layer, (k, v) in zip(layers, data):
                            try:
                                lc = copy.copy(layer)
                                lc.keys = k
                                lc.values = v
                                new_layers.append(lc)
                            except Exception:
                                new_layers = []
                                break
                        if new_layers:
                            clone.layers = new_layers
                        else:
                            clone = None
        except Exception:
            clone = None
        if clone is None:
            try:
                clone = copy.deepcopy(past_key_values)
            except Exception:
                clone = past_key_values
        try:
            current = past_key_values_length(clone)
            if current is not None and current == target:
                return clone
            # Detect transformers 5 crop(tokens_to_remove) vs legacy
            # crop(max_length) semantics from the parameter name.
            import inspect as _inspect

            remove_style = False
            try:
                params = list(
                    _inspect.signature(type(clone).crop).parameters.keys()
                )
                remove_style = any(
                    name in params for name in ("tokens_to_remove", "num_tokens")
                )
            except Exception:
                remove_style = False
            if remove_style:
                if current is None or current < target:
                    return None
                result = clone.crop(-(int(current) - int(target)))
            else:
                result = clone.crop(target)
            if result is not None:
                return result
            return clone
        except Exception:
            return None
    get_len = getattr(past_key_values, "get_seq_length", None)
    if callable(get_len):
        try:
            current = int(get_len())
            if current == target:
                return past_key_values
        except Exception:
            pass
    if isinstance(past_key_values, tuple) and past_key_values:
        try:
            cropped = []
            for layer in past_key_values:
                if not (isinstance(layer, (tuple, list)) and len(layer) >= 2):
                    return None
                key, value = layer[0], layer[1]
                if not (torch.is_tensor(key) and torch.is_tensor(value)):
                    return None
                seq_dim = -2
                if key.shape[seq_dim] < target or value.shape[seq_dim] < target:
                    return None
                cropped.append((
                    key.narrow(seq_dim, 0, target),
                    value.narrow(seq_dim, 0, target),
                ))
            return tuple(cropped)
        except Exception:
            return None
    return None


def past_key_values_length(past_key_values: Any) -> Optional[int]:
    """Best-effort sequence length of a KV cache; ``None`` when unknown."""
    if past_key_values is None:
        return None
    if isinstance(past_key_values, torch.Tensor):
        return int(past_key_values.shape[-2]) if past_key_values.dim() >= 2 else None
    get_len = getattr(past_key_values, "get_seq_length", None)
    if callable(get_len):
        try:
            return int(get_len())
        except Exception:
            return None
    if isinstance(past_key_values, tuple) and past_key_values:
        try:
            first = past_key_values[0]
            key = first[0] if isinstance(first, (tuple, list)) else first
            if torch.is_tensor(key) and key.dim() >= 2:
                return int(key.shape[-2])
        except Exception:
            return None
    return None


@dataclass
class PrefillCacheEntry:
    token_ids: Tuple[int, ...]
    past_key_values: Any
    logits: Optional[torch.Tensor] = None
    state_key: Optional[str] = None
    host_frozen: bool = True
    backend: str = "native"
    hits: int = 0
    step0_routing: Optional[Dict[str, torch.Tensor]] = None
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def length(self) -> int:
        return len(self.token_ids)


@dataclass
class PrefillMatch:
    entry: PrefillCacheEntry
    exact: bool
    reused_tokens: int
    remaining_ids: List[int]
    past_key_values: Any
    logits: Optional[torch.Tensor] = None

    @property
    def remaining_len(self) -> int:
        return len(self.remaining_ids)


class SharedPrefillCache:
    """Small LRU cache of prompt prefill states shared across backends."""

    def __init__(self, max_entries: int = 8) -> None:
        self.max_entries = max(1, int(max_entries))
        self._entries: List[PrefillCacheEntry] = []
        self.recorded: int = 0
        self.hits: int = 0
        self.exact_hits: int = 0
        self.prefix_hits: int = 0
        self.misses: int = 0
        self.prompt_forwards: int = 0

    def clear(self) -> None:
        self._entries.clear()
        self.hits = self.exact_hits = self.prefix_hits = 0
        self.misses = 0

    def __len__(self) -> int:
        return len(self._entries)

    def entries(self) -> List[PrefillCacheEntry]:
        return list(self._entries)

    def record(
        self,
        token_ids: Sequence[int],
        past_key_values: Any,
        *,
        logits: Optional[torch.Tensor] = None,
        state_key: Optional[str] = None,
        host_frozen: bool = True,
        backend: str = "native",
        step0_routing: Optional[Dict[str, torch.Tensor]] = None,
        prefill_forwards: int = 0,
        meta: Optional[Dict[str, Any]] = None,
    ) -> PrefillCacheEntry:
        key = tuple(int(t) for t in token_ids)
        self.prompt_forwards += int(prefill_forwards)
        self.recorded += 1
        # Replace an existing identical entry (keep most recent state).
        for idx, existing in enumerate(self._entries):
            if (
                existing.token_ids == key
                and existing.state_key == state_key
                and existing.host_frozen == host_frozen
            ):
                entry = PrefillCacheEntry(
                    token_ids=key,
                    past_key_values=past_key_values,
                    logits=logits,
                    state_key=state_key,
                    host_frozen=host_frozen,
                    backend=backend,
                    hits=existing.hits,
                    step0_routing=step0_routing,
                    meta=dict(meta or {}),
                )
                self._entries.pop(idx)
                self._entries.append(entry)
                return entry
        entry = PrefillCacheEntry(
            token_ids=key,
            past_key_values=past_key_values,
            logits=logits,
            state_key=state_key,
            host_frozen=host_frozen,
            backend=backend,
            step0_routing=step0_routing,
            meta=dict(meta or {}),
        )
        self._entries.append(entry)
        while len(self._entries) > self.max_entries:
            self._entries.pop(0)
        return entry

    def match(
        self,
        token_ids: Sequence[int],
        *,
        state_key: Optional[str] = None,
        host_frozen_only: bool = False,
        allow_prefix: bool = True,
        require_state_match: bool = True,
    ) -> Optional[PrefillMatch]:
        """Find a reusable cache entry for ``token_ids``.

        Exact hits return the cached logits without another forward.  Prefix
        hits return the cropped cache for the matched prefix plus the remaining
        suffix ids so the caller can extend the cache in one short forward.
        """
        key = tuple(int(t) for t in token_ids)
        best: Optional[PrefillCacheEntry] = None
        best_exact = False
        for entry in self._entries:
            if host_frozen_only and not entry.host_frozen:
                continue
            if require_state_match and state_key is not None and entry.state_key != state_key:
                continue
            if entry.token_ids == key:
                best = entry
                best_exact = True
                break
            if (
                allow_prefix
                and len(entry.token_ids) < len(key)
                and key[: entry.length] == entry.token_ids
            ):
                if best is None or entry.length > best.length:
                    best = entry
                    best_exact = False
        if best is None:
            self.misses += 1
            return None
        best.hits += 1
        self.hits += 1
        if best_exact:
            self.exact_hits += 1
            return PrefillMatch(
                entry=best,
                exact=True,
                reused_tokens=best.length,
                remaining_ids=[],
                past_key_values=best.past_key_values,
                logits=best.logits,
            )
        self.prefix_hits += 1
        remaining = list(key[best.length :])
        cropped = crop_past_key_values(best.past_key_values, best.length)
        if cropped is None:
            # Cannot trim the cache safely; caller must do a fresh prefill.
            self.misses += 1
            return None
        return PrefillMatch(
            entry=best,
            exact=False,
            reused_tokens=best.length,
            remaining_ids=remaining,
            past_key_values=cropped,
            logits=None,
        )

    def stats(self) -> Dict[str, int]:
        return {
            "records": self.recorded,
            "hits": self.hits,
            "exact_hits": self.exact_hits,
            "prefix_hits": self.prefix_hits,
            "misses": self.misses,
            "prompt_forwards": self.prompt_forwards,
            "entries": len(self._entries),
        }
