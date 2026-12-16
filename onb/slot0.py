"""Private low-rank Slot-0 gates for concurrent ONB modules.

Each module gets its own ``P_m`` (``k_bus -> rank``) plus a private key and neutral input mean.
The gate scores ``max_t cos(P_m (h_t - in_mu_m), k_m)`` so a PII/intent token in one part of a
mixed prompt is not diluted by unrelated bracket/ops tokens elsewhere.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence, Tuple

import torch
import torch.nn.functional as F


@dataclass
class LowRankProjection:
    down: torch.Tensor       # [rank, k_bus]
    key: torch.Tensor        # [rank]
    in_mu: torch.Tensor      # [k_bus]
    threshold: float = 0.0
    rank: int = 24

    @torch.no_grad()
    def token_scores(self, h_bus: torch.Tensor) -> torch.Tensor:
        """Per-token cosine scores ``[B, L]`` (or ``[L]`` in, ``[1, L]`` out)."""
        h = h_bus.float()
        if h.dim() == 2:
            h = h.unsqueeze(0)
        q = F.normalize((h - self.in_mu.to(h.device, h.dtype)) @ self.down.T, dim=-1)
        k = F.normalize(self.key.float().to(h.device), dim=-1)
        return torch.matmul(q, k)

    @torch.no_grad()
    def scores(self, h_bus: torch.Tensor) -> torch.Tensor:
        """Prompt-level ``max_t`` score ``[B]``."""
        return self.token_scores(h_bus).max(dim=-1).values

    @torch.no_grad()
    def gates(self, h_bus: torch.Tensor, soft: bool = False,
              temperature: float = 0.05) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return ``(gate[B,L], score[B])``; soft gates are a sigmoid margin, not a cutoff."""
        s = self.scores(h_bus)
        if soft:
            g = torch.sigmoid((s - self.threshold) / max(float(temperature), 1e-6))
        else:
            g = (s > self.threshold).to(s.dtype)
        L = h_bus.shape[-2] if h_bus.dim() == 3 else h_bus.shape[0]
        return g.unsqueeze(-1).expand(-1, L), s

    @torch.no_grad()
    def calibrate(self, neutral: Sequence[torch.Tensor], margin: float = 1e-3) -> Dict:
        vals = [float(self.scores(h).max()) for h in neutral]
        self.threshold = float(max(vals) + margin) if vals else 0.0
        return {"neutral_max": max(vals) if vals else 0.0, "threshold": self.threshold,
                "margin": margin, "n": len(vals)}

    @classmethod
    def fit(cls, pos: torch.Tensor, neg: torch.Tensor, rank: int = 24,
            seed: int = 0) -> "LowRankProjection":
        """Private projection from ``pos`` tokens after centering on the neutral mean.

        ``P_m`` is the top-``rank`` PCA basis of positive tokens in the neutral-centered frame;
        the key is the projected positive mean. This keeps the projection small and private.
        """
        torch.manual_seed(seed)
        pos, neg = pos.float(), neg.float()
        mu = neg.mean(0)
        delta = pos.mean(0) - mu
        d = F.normalize(delta, dim=-1)
        x = pos - mu
        # Reserve the first private axis for the positive-vs-neutral direction; fill the rest
        # with the leading residual PCA axes.
        x = x - (x @ d).unsqueeze(-1) * d
        _, _, vh = torch.linalg.svd(x, full_matrices=False)
        r = int(min(rank, vh.shape[0] + 1, vh.shape[1]))
        down = torch.cat([d.unsqueeze(0), vh[:max(0, r - 1)]], dim=0)
        key = F.normalize(delta @ down.T, dim=-1)
        return cls(down=down, key=key, in_mu=mu, rank=r)

    def to(self, device) -> "LowRankProjection":
        self.down = self.down.to(device)
        self.key = self.key.to(device)
        self.in_mu = self.in_mu.to(device)
        return self


@torch.no_grad()
def contrast_scores(h_bus: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
    """Per-token cosine scores against a contrast key.

    Accepts ``[L, k_bus]`` or ``[B, L, k_bus]``; returns ``[L]`` / ``[B, L]``.
    """
    h = F.normalize(h_bus.float(), dim=-1)
    k = F.normalize(key.float(), dim=-1).reshape(-1)
    return h @ k


@torch.no_grad()
def contrast_span_pool(h_bus: torch.Tensor, key: torch.Tensor, mode: str = "top3",
                       tau: float = 20.0) -> torch.Tensor:
    """Pool the contrast-anchored token span, not the full prompt.

    ``mode``: ``top1`` (t*), ``top3`` (mean of top-3), ``window3`` (t*-1..t*+1),
    ``top3soft`` (softmax over top-3), ``softmax`` (softmax over all tokens).
    """
    single = h_bus.dim() == 2
    h = h_bus.float()
    if single:
        h = h.unsqueeze(0)
    s = contrast_scores(h, key)
    L = h.shape[1]
    if mode == "top1":
        idx = s.argmax(-1, keepdim=True)
        pooled = torch.gather(h, 1, idx.unsqueeze(-1).expand(-1, -1, h.shape[-1])).squeeze(1)
    elif mode.startswith("top"):
        soft = mode.endswith("soft")
        k = int(mode[3:-4] if soft else mode[3:])
        k = min(max(1, k), L)
        vals, idx = s.topk(k, dim=-1)
        span = torch.gather(h, 1, idx.unsqueeze(-1).expand(-1, -1, h.shape[-1]))
        if soft:
            w = torch.softmax(vals * tau, dim=-1)
            pooled = (w.unsqueeze(-1) * span).sum(1)
        else:
            pooled = span.mean(1)
    elif mode == "window3":
        c = s.argmax(-1, keepdim=True)
        idx = torch.cat([(c + d).clamp(0, L - 1) for d in (-1, 0, 1)], dim=1)
        span = torch.gather(h, 1, idx.unsqueeze(-1).expand(-1, -1, h.shape[-1]))
        pooled = span.mean(1)
    elif mode == "softmax":
        w = torch.softmax(s * tau, dim=-1)
        pooled = (w.unsqueeze(-1) * h).sum(1)
    else:
        raise ValueError(mode)
    return pooled.squeeze(0) if single else pooled
