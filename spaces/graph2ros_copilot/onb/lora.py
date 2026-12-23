"""Minimal LoRA adapter for the #5b LoRA head-to-head baseline.

A dependency-free implementation (no ``peft``) so the comparison runs identically to the
cartridge path. LoRA wraps an existing ``nn.Linear`` and adds a low-rank residual
``scaling * (x A^T B^T)``; the base weight stays frozen. ``merge()`` bakes the delta into the
base weight and disables the residual so the merged model can be evaluated in place.
"""

import math
from typing import Iterable, List

import torch
import torch.nn as nn

from .arch import get_hidden_layers


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 16.0):
        super().__init__()
        if rank <= 0:
            raise ValueError("rank must be positive")
        self.base = base
        for p in base.parameters():
            p.requires_grad_(False)
        self.A = nn.Parameter(torch.zeros(rank, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        with torch.no_grad():
            self.B.zero_()
        self.scaling = float(alpha) / float(rank)
        self.merged = False
        # Runtime enable/disable switch for unmerged backend routing/prefill.
        self.enabled = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.merged or not self.enabled:
            return out
        delta = (x @ self.A.t()) @ self.B.t()
        return out + self.scaling * delta

    def disable(self) -> None:
        self.enabled = False

    def enable(self) -> None:
        self.enabled = True

    @torch.no_grad()
    def merge(self) -> None:
        if self.merged:
            return
        self.base.weight.add_(self.scaling * (self.B @ self.A))
        self.merged = True

    def lora_parameters(self) -> List[nn.Parameter]:
        return [self.A, self.B]


def attach_lora(
    model,
    rank: int = 16,
    alpha: float = 16.0,
    suffixes: Iterable[str] = ("q_proj", "v_proj"),
) -> List[LoRALinear]:
    """Wraps matching projection layers across all transformer blocks; returns the adapters."""
    loras: List[LoRALinear] = []
    for layer in get_hidden_layers(model):
        holder = getattr(layer, "self_attn", None) or getattr(layer, "attn", None)
        if holder is None:
            continue
        for suffix in suffixes:
            base = getattr(holder, suffix, None)
            if isinstance(base, nn.Linear):
                wrapped = LoRALinear(base, rank=rank, alpha=alpha).to(base.weight.device)
                setattr(holder, suffix, wrapped)
                loras.append(wrapped)
    return loras


def merge_lora(loras: Iterable[LoRALinear]) -> None:
    for w in loras:
        w.merge()


def lora_parameters(loras: Iterable[LoRALinear]) -> List[nn.Parameter]:
    params: List[nn.Parameter] = []
    for w in loras:
        params.extend(w.lora_parameters())
    return params