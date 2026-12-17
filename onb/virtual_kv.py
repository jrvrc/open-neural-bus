"""Gated Virtual-KV slots: append independent writer slots to host attention.

The additive ``h + Δ`` cartridge path combines every active writer into one residual vector,
which is sufficient for a single policy but causes behavioural interference when two or three
policies are active at once.  This module keeps the writers separate: each writer owns 1-2
canonical ``[r, 256]`` bus vectors plus small per-layer K/V projections, and active writers append
their slots to the host's key/value sequence.  Host attention then blends the slots softly.

Inactive writers append nothing, so the mounted host is bit-identical to the bare host until a
gate opens.  The cache is deliberately kept separate from the text KV cache: ``get_seq_length``
reports text length for RoPE/positions, while ``update`` returns text K/V followed by the virtual
slots for the current active set.  The matching attention-mask hook appends zero (visible) mask
entries for those slots.  This is the N-reader / per-writer-slot mechanism; no writer ever adds
its delta to another writer's vector.
"""

from __future__ import annotations

from typing import Dict, Iterable, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache

from .arch import get_hidden_layers


def extend_attention_mask(mask: torch.Tensor, n_slots: int) -> torch.Tensor:
    """Appends ``n_slots`` visible (zero/False) entries to a 4-D additive causal mask."""
    if n_slots < 0:
        raise ValueError("n_slots must be non-negative")
    if n_slots == 0:
        return mask
    if mask.dim() != 4:
        raise ValueError("expected a 4-D attention mask")
    pad = torch.zeros(*mask.shape[:-1], n_slots, device=mask.device, dtype=mask.dtype)
    return torch.cat([mask, pad], dim=-1)


class VirtualKVWriter(nn.Module):
    """A portable canonical bus-slot bank plus host-specific per-layer K/V projections.

    ``slot_bus`` is the standardized ``[n_slots, k_bus]`` interface.  ``k_up``/``v_up`` map it to
    each host layer's K/V width.  The writer is independent of every other writer and has no
    residual-stream output.
    """

    def __init__(
        self,
        module_id: str,
        n_layers: int,
        kv_heads: int,
        head_dim: int,
        k_bus: int = 256,
        n_slots: int = 2,
    ) -> None:
        super().__init__()
        if n_layers < 1 or kv_heads < 1 or head_dim < 1 or k_bus < 1 or n_slots < 1:
            raise ValueError("virtual KV dimensions must all be positive")
        self.module_id = module_id
        self.n_layers = int(n_layers)
        self.kv_heads = int(kv_heads)
        self.head_dim = int(head_dim)
        self.k_bus = int(k_bus)
        self.n_slots = int(n_slots)
        self.slot_bus = nn.Parameter(torch.empty(self.n_slots, self.k_bus))
        kv_width = self.kv_heads * self.head_dim
        self.k_up = nn.Parameter(torch.empty(self.n_layers, self.k_bus, kv_width))
        self.v_up = nn.Parameter(torch.empty(self.n_layers, self.k_bus, kv_width))
        nn.init.normal_(self.slot_bus, std=0.02)
        nn.init.normal_(self.k_up, std=0.02)
        nn.init.normal_(self.v_up, std=0.02)

    def slots(self, layer_idx: int, batch: int, dtype: torch.dtype,
              device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns ``[B, kv_heads, n_slots, head_dim]`` keys and values for one layer."""
        if not 0 <= layer_idx < self.n_layers:
            raise IndexError(f"virtual-KV layer {layer_idx} outside [0, {self.n_layers})")
        bus = F.normalize(self.slot_bus.float(), dim=-1)
        k = (bus @ self.k_up[layer_idx].float()).view(self.n_slots, self.kv_heads,
                                                       self.head_dim)
        v = (bus @ self.v_up[layer_idx].float()).view(self.n_slots, self.kv_heads,
                                                       self.head_dim)
        k = k.unsqueeze(0).expand(batch, -1, -1, -1).to(device=device, dtype=dtype)
        v = v.unsqueeze(0).expand(batch, -1, -1, -1).to(device=device, dtype=dtype)
        return k, v


class GatedVirtualKV:
    """Owns writers, their active set, the mask hook, and the virtual KV cache."""

    def __init__(
        self,
        model,
        k_bus: int = 256,
        n_slots: int = 2,
        layer_indices: Optional[Sequence[int]] = None,
    ) -> None:
        self.model = model
        self.k_bus = int(k_bus)
        self.n_slots = int(n_slots)
        layers = get_hidden_layers(model)
        self.layer_indices = list(range(len(layers))) if layer_indices is None else list(layer_indices)
        self._layer_to_local = {h: i for i, h in enumerate(self.layer_indices)}
        self._attention = []
        for layer_idx in self.layer_indices:
            layer = layers[layer_idx]
            attn = getattr(layer, "self_attn", None) or getattr(layer, "attention", None)
            if attn is None:
                raise AttributeError(f"layer {layer_idx} has no self_attn/attention module")
            kv_heads = int(getattr(attn, "num_key_value_heads",
                                   getattr(attn, "num_heads", 1)))
            head_dim = int(getattr(attn, "head_dim", 0) or
                           (attn.k_proj.out_features // kv_heads))
            self._attention.append((layer_idx, attn, kv_heads, head_dim))
        self.writers: Dict[str, VirtualKVWriter] = {}
        self.active: set[str] = set()
        self.active_layers: set[int] = set(self.layer_indices)
        self._hooks = []

    @property
    def n_layers(self) -> int:
        return len(self.layer_indices)

    @property
    def kv_heads(self) -> int:
        return self._attention[0][2]

    @property
    def head_dim(self) -> int:
        return self._attention[0][3]

    def add_writer(self, module_id: str, writer: Optional[VirtualKVWriter] = None,
                   device: Optional[torch.device] = None) -> VirtualKVWriter:
        if module_id in self.writers:
            raise ValueError(f"writer {module_id!r} already registered")
        if writer is None:
            writer = VirtualKVWriter(module_id, self.n_layers, self.kv_heads, self.head_dim,
                                     self.k_bus, self.n_slots)
        if writer.n_layers != self.n_layers or writer.kv_heads != self.kv_heads:
            raise ValueError("writer layer/head geometry does not match this host")
        if device is not None:
            writer.to(device)
        self.writers[module_id] = writer
        return writer

    def set_active(self, module_ids: Iterable[str]) -> None:
        ids = set(module_ids)
        missing = ids - set(self.writers)
        if missing:
            raise KeyError(f"unknown virtual-KV writers: {sorted(missing)}")
        self.active = ids

    def set_active_layers(self, layer_indices: Iterable[int]) -> None:
        """Restrict virtual slots to a subset of host layers (late layers are safest)."""
        layers = set(int(i) for i in layer_indices)
        missing = layers - set(self.layer_indices)
        if missing:
            raise KeyError(f"layers not managed by this controller: {sorted(missing)}")
        self.active_layers = layers

    def n_active_slots(self, layer_idx: int) -> int:
        if layer_idx not in self.active_layers:
            return 0
        return len(self.active) * self.n_slots if layer_idx in self.layer_indices else 0

    def slots(self, layer_idx: int, batch: int, dtype: torch.dtype,
              device: torch.device) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        if not self.active or layer_idx not in self.active_layers:
            return None
        local = self._layer_to_local.get(layer_idx)
        if local is None:
            return None
        keys, values = [], []
        for mid in sorted(self.active):
            k, v = self.writers[mid].slots(local, batch, dtype, device)
            keys.append(k)
            values.append(v)
        return torch.cat(keys, dim=2), torch.cat(values, dim=2)

    def install(self) -> None:
        if self._hooks:
            return
        by_id = {id(attn): layer_idx for layer_idx, attn, _, _ in self._attention}

        def _mask_hook(module, args, kwargs):
            layer_idx = by_id[id(module)]
            n = self.n_active_slots(layer_idx)
            if n == 0:
                return
            mask = kwargs.get("attention_mask")
            if mask is None and len(args) > 1:
                mask = args[1]
            if mask is None or not torch.is_tensor(mask) or mask.dim() != 4:
                return
            kwargs["attention_mask"] = extend_attention_mask(mask, n)

        for _, attn, _, _ in self._attention:
            self._hooks.append(attn.register_forward_pre_hook(_mask_hook, with_kwargs=True))

    def detach(self) -> None:
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()

    def state_dict(self) -> dict:
        return {mid: {k: v.detach().cpu() for k, v in w.state_dict().items()}
                for mid, w in self.writers.items()}

    def load_state_dict(self, state: dict) -> None:
        for mid, tensors in state.items():
            if mid not in self.writers:
                raise KeyError(f"no writer {mid!r} to load into")
            self.writers[mid].load_state_dict(tensors)


class VirtualKVCache(DynamicCache):
    """Text K/V plus virtual slots, while exposing text length as the logical cache length."""

    def __init__(self, controller: GatedVirtualKV):
        super().__init__()
        self.controller = controller

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor,
               layer_idx: int, *args, **kwargs):
        keys, values = super().update(key_states, value_states, layer_idx, *args, **kwargs)
        slots = self.controller.slots(layer_idx, keys.shape[0], keys.dtype, keys.device)
        if slots is None:
            return keys, values
        vk, vv = slots
        return torch.cat([keys, vk], dim=-2), torch.cat([values, vv], dim=-2)
