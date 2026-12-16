"""Layers 2-4: Canonical Bus MLP, Spherical Norm Cap, Key Routing, and N-Way Decorrelation."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .codebook import RegisterCodebook


class CartridgeSlotMLP(nn.Module):
    """Host-agnostic low-rank MLP operating strictly inside canonical R^K_bus."""

    def __init__(self, k_bus: int = 256, rank: int = 64):
        super().__init__()
        self.down = nn.Linear(k_bus, rank, bias=False)
        self.up = nn.Linear(rank, k_bus, bias=False)
        # Optional canonical-register read port (B2 ABI). Lazily enabled so default carts are
        # unchanged (and carry no extra parameters).
        self.reg_down = None
        self.codebook = None
        self.register_only = False
        # Unit-norm h_bus requires O(0.45) weight std so SiLU starts in its active region
        nn.init.normal_(self.down.weight, std=0.45)
        nn.init.zeros_(self.up.weight)

    def enable_register_port(
        self,
        register_only: bool = False,
        codebook_size: int = 0,
        codebook_temperature: float = 16.0,
    ) -> "CartridgeSlotMLP":
        if codebook_size and int(codebook_size) > 0:
            # Indexed table read: capacity decoupled from k_bus (see onb/codebook.py).
            self.codebook = RegisterCodebook(
                self.down.in_features,
                self.down.out_features,
                size=int(codebook_size),
                temperature=codebook_temperature,
            ).to(self.down.weight.device)
            self.reg_down = None
        else:
            self.codebook = None  # switching back to the linear port clears any indexed table
            if self.reg_down is None:
                self.reg_down = nn.Linear(self.down.in_features, self.down.out_features, bias=False)
                nn.init.zeros_(self.reg_down.weight)
                self.reg_down.to(self.down.weight.device)
        self.register_only = bool(register_only)
        return self

    def forward(self, h_bus: torch.Tensor, register: Optional[torch.Tensor] = None) -> torch.Tensor:
        r = None
        if register is not None:
            if self.codebook is not None:
                r = self.codebook(register)
            elif self.reg_down is not None:
                r = self.reg_down(register)
        if r is not None:
            if self.register_only:
                # Depend only on the canonical register (partner-independent).
                if r.dim() == 2 and h_bus.dim() == 3:
                    r = r.unsqueeze(1)
                r = r.expand(*h_bus.shape[:-1], r.shape[-1])
                return self.up(F.silu(r))
            d = self.down(h_bus)
            if r.dim() == d.dim() - 1:
                r = r.unsqueeze(-2)
            return self.up(F.silu(d + r))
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
    sim_thresholds: Optional[Dict[str, float]] = None,
    key_centers: Optional[Dict[str, torch.Tensor]] = None,
    winner_take_all: bool = False,
    neutral_banks: Optional[Dict[str, torch.Tensor]] = None,
    contrastive_margin: float = 0.0,
    contrastive_margins: Optional[Dict[str, float]] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """Per-token open-set routing with optional per-cartridge thresholds and key centering.

    With ``winner_take_all=True`` only the single highest-similarity cartridge may fire at each
    token position (mutual exclusion). This prevents semantically-close cartridges from all
    firing on the same query while leaving a lone cartridge's behaviour unchanged.

    With a positive ``contrastive_margin`` (per-cartridge via ``contrastive_margins``) and a
    ``neutral_banks`` entry for the cartridge, the gate score becomes
    ``max_j cos(q, key_j) - lambda * max_n cos(q, neutral_n)``: generic neutral directions are
    penalized, which separates overlapping paraphrase/neutral similarity tails.
    """
    names = list(key_banks.keys())
    if not names:
        return {}, {}

    query_base = F.normalize(h_bus, dim=-1)
    sims = []
    for n in names:
        bank = F.normalize(key_banks[n], dim=-1)
        query = query_base
        center = None
        if key_centers is not None and n in key_centers:
            center = key_centers[n]
            bank = bank - center
            query = query - center
        query = F.normalize(query, dim=-1)
        bank = F.normalize(bank, dim=-1)
        s_pp = torch.matmul(query, bank.T).max(dim=-1).values
        lam = contrastive_margin if contrastive_margins is None else contrastive_margins.get(n, contrastive_margin)
        if lam and neutral_banks is not None and n in neutral_banks:
            nb = F.normalize(neutral_banks[n], dim=-1)
            if center is not None:
                nb = nb - center
            nb = F.normalize(nb, dim=-1)
            s_neu = torch.matmul(query, nb.T).max(dim=-1).values
            s_pp = s_pp - float(lam) * s_neu
        sims.append(s_pp)
    sim_stack = torch.stack(sims, dim=-1)
    probs = torch.ones_like(sim_stack) if len(names) == 1 else F.softmax(sim_stack / temperature, dim=-1)

    top_idx = sim_stack.argmax(dim=-1) if winner_take_all and len(names) > 1 else None

    gates: Dict[str, torch.Tensor] = {}
    raw_sims: Dict[str, torch.Tensor] = {}
    for idx, n in enumerate(names):
        s_i = sim_stack[..., idx]
        thr = sim_threshold if sim_thresholds is None else sim_thresholds.get(n, sim_threshold)
        raw_sims[n] = s_i
        open_ = s_i > thr
        if top_idx is not None:
            # Mutual exclusion: the top cartridge fires at full strength (hard 1), not a
            # softmax share that shrinks as more close cartridges are mounted.
            gates[n] = (open_ & (top_idx == idx)).float()
        else:
            gates[n] = probs[..., idx] * open_.float()
    return gates, raw_sims


def prompt_max_scores(
    h_bus: torch.Tensor,
    key_banks: Dict[str, torch.Tensor],
    key_centers: Optional[Dict[str, torch.Tensor]] = None,
    center_input: bool = False,
    input_mu: Optional[torch.Tensor] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """Slot-0 prompt gate: ``max_t max_k cos(h_t - in_mu, key_k)``.

    ``h_bus`` is ``[B, L, D]`` (or ``[L, D]``).  ``center_input`` subtracts the per-prompt
    token mean (the shared template direction) before scoring, so a local PII/intent token keeps
    its own direction even when other triggers appear elsewhere in the prompt.  A fixed
    ``input_mu`` may be supplied instead.

    Returns ``(scores, token_scores)``: one prompt-level score per key bank and the per-token
    maxima used to compute it.  The prompt-level score is what a Slot-0 module gate should use;
    the per-token map is diagnostic (and can select the local token for a sensor readout).
    """
    if not key_banks:
        return {}, {}
    q = h_bus.float()
    if q.dim() == 2:
        q = q.unsqueeze(0)
    if input_mu is not None:
        mu = input_mu.to(q.device, q.dtype)
        if mu.dim() == 1:
            q = q - mu.view(1, 1, -1)
        elif mu.dim() == 2:
            q = q - mu.view(q.shape[0], 1, -1)
        else:
            raise ValueError("input_mu must have shape [D] or [B, D].")
    elif center_input:
        q = q - q.mean(dim=1, keepdim=True)

    scores: Dict[str, torch.Tensor] = {}
    token_scores: Dict[str, torch.Tensor] = {}
    for name, bank in key_banks.items():
        bank = F.normalize(bank.float().to(q.device), dim=-1)
        query = q
        center = None
        if key_centers is not None and name in key_centers:
            center = key_centers[name].to(q.device, q.dtype)
            bank = F.normalize(bank - center, dim=-1)
            query = query - center
        query = F.normalize(query, dim=-1)
        per_token = torch.matmul(query, bank.T).max(dim=-1).values  # [B, L]
        token_scores[name] = per_token
        scores[name] = per_token.max(dim=-1).values                  # [B]
    return scores, token_scores


def center_key_bank(keys: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Removes a bank's shared mean direction (prompt template) and returns (centered, center)."""
    keys = F.normalize(keys, dim=-1)
    center = keys.mean(dim=0, keepdim=True)
    return keys - center, center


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


def cluster_key_bank(
    keys: torch.Tensor,
    n_prototypes: int,
    iters: int = 25,
    seed: int = 0,
) -> torch.Tensor:
    """Spherical k-means prototypes for a normalized key bank.

    Returning a small set of unit-norm prototypes keeps ``keys.safetensors`` compact while
    preserving the dominant query directions across paraphrase templates.
    """
    if keys.ndim != 2:
        raise ValueError(f"keys must be [N, K], got {tuple(keys.shape)}.")
    if n_prototypes <= 0:
        raise ValueError("n_prototypes must be positive.")
    if n_prototypes >= keys.shape[0]:
        return F.normalize(keys.float(), dim=-1).to(keys.dtype)

    work = F.normalize(keys.detach().float().cpu(), dim=-1)
    g = torch.Generator().manual_seed(seed)
    order = torch.randperm(work.shape[0], generator=g)[:n_prototypes]
    centroids = work[order].clone()

    for _ in range(iters):
        assign = (work @ centroids.T).argmax(dim=1)
        updated = centroids.clone()
        for c in range(n_prototypes):
            members = work[assign == c]
            if members.numel() > 0:
                updated[c] = F.normalize(members.mean(dim=0), dim=-1)
            else:
                updated[c] = work[torch.randint(0, work.shape[0], (1,), generator=g)]
        if torch.allclose(updated, centroids, atol=1e-7):
            centroids = updated
            break
        centroids = updated
    return centroids.to(device=keys.device, dtype=keys.dtype)
