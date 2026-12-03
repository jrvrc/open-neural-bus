"""Layers 2-4: Canonical Bus MLP, Spherical Norm Cap, Key Routing, and N-Way Decorrelation."""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class CartridgeSlotMLP(nn.Module):
    """Host-agnostic low-rank MLP operating strictly inside canonical R^K_bus."""

    def __init__(self, k_bus: int = 256, rank: int = 64):
        super().__init__()
        self.down = nn.Linear(k_bus, rank, bias=False)
        self.up = nn.Linear(rank, k_bus, bias=False)
        # Unit-norm h_bus requires O(0.45) weight std so SiLU starts in its active region
        nn.init.normal_(self.down.weight, std=0.45)
        nn.init.zeros_(self.up.weight)

    def forward(self, h_bus: torch.Tensor) -> torch.Tensor:
        return self.up(F.silu(self.down(h_bus)))


def spherical_cap(
    delta_host: torch.Tensor,
    h: torch.Tensor,
    Q_kernel: torch.Tensor,
    eps: float = 0.25,
) -> torch.Tensor:
    """Simultaneous exact orthogonality to BOTH S_kernel and h, with angular cap <= eps."""
    delta = delta_host - (delta_host @ Q_kernel) @ Q_kernel.T
    h_perp = h - (h @ Q_kernel) @ Q_kernel.T
    hp_sq = (h_perp * h_perp).sum(dim=-1, keepdim=True).clamp_min(1e-8)
    radial = ((delta * h_perp).sum(dim=-1, keepdim=True) / hp_sq) * h_perp
    d_tan = delta - radial

    h_norm = (h * h).sum(dim=-1, keepdim=True).clamp_min(1e-8).sqrt()
    d_norm = d_tan.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    scale = torch.clamp((eps * h_norm) / d_norm, max=1.0)
    return d_tan * scale


def competitive_route(
    h_bus: torch.Tensor,
    key_banks: Dict[str, torch.Tensor],
    sim_threshold: float = 0.62,
    temperature: float = 0.025,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    h_norm = F.normalize(h_bus, dim=-1)
    names = list(key_banks.keys())
    if not names:
        return {}, {}

    sims = [torch.matmul(h_norm, key_banks[n].T).max(dim=-1).values for n in names]
    sim_stack = torch.stack(sims, dim=-1)
    probs = torch.ones_like(sim_stack) if len(names) == 1 else F.softmax(sim_stack / temperature, dim=-1)

    gates: Dict[str, torch.Tensor] = {}
    raw_sims: Dict[str, torch.Tensor] = {}
    for idx, n in enumerate(names):
        s_i = sim_stack[..., idx]
        raw_sims[n] = s_i
        gates[n] = probs[..., idx] * (s_i > sim_threshold).float()
    return gates, raw_sims


def decorrelate_deltas(
    deltas: List[torch.Tensor],
    gates: List[torch.Tensor],
    lam: float = 0.85,
) -> torch.Tensor:
    if not deltas:
        raise ValueError("decorrelate_deltas requires at least one delta tensor.")
    if len(deltas) == 1:
        return gates[0] * deltas[0]

    n = len(deltas)
    gate_stack = torch.stack([g.squeeze(-1) for g in gates], dim=-1)
    order = torch.argsort(gate_stack, dim=-1, descending=True)

    weighted = torch.stack([g * d for g, d in zip(gates, deltas)], dim=-2)
    idx_exp = order.unsqueeze(-1).expand_as(weighted)
    sorted_d = torch.gather(weighted, dim=-2, index=idx_exp)

    accepted: List[torch.Tensor] = []
    total = torch.zeros_like(deltas[0])
    for i in range(n):
        cur = sorted_d[..., i, :]
        for prev in accepted:
            p_sq = (prev * prev).sum(dim=-1, keepdim=True).clamp_min(1e-8)
            dot = (cur * prev).sum(dim=-1, keepdim=True)
            cur = cur - lam * (dot / p_sq) * prev
        accepted.append(cur)
        total = total + cur
    return total
