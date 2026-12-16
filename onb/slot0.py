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
