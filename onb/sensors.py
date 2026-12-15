"""Reusable prefill sensors: a linear atom head + a cosine gate in canonical ``S_bus``.

A sensor is the closed-set cousin of :func:`onb.symbols.read_symbol_logits`: instead of scoring
``W_U`` atom rows it learns a small head ``bus -> atom logits`` and only fires when the query is
close to the training keys (``gate > threshold``).  The threshold is set from *null* (off-topic)
examples, so idle turns do not trigger.

Fits on cached per-dialogue features, so training is CPU-only and costs nothing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class PrefillSensor:
    weight: torch.Tensor
    bias: torch.Tensor
    mu: torch.Tensor
    sd: torch.Tensor
    keys: torch.Tensor
    gate_threshold: float
    labels: List[str]
    slot: Union[int, str]

    @classmethod
    def fit(
        cls,
        X: torch.Tensor,
        y: torch.Tensor,
        X_null: torch.Tensor,
        labels: Sequence[str],
        slot: Union[int, str] = 0,
        gate_X: torch.Tensor = None,
        gate_null: torch.Tensor = None,
        steps: int = 700,
        lr: float = 1e-2,
        weight_decay: float = 1e-4,
        seed: int = 0,
    ) -> "PrefillSensor":
        torch.manual_seed(seed)
        X = X.float()
        mu, sd = X.mean(0), X.std(0) + 1e-6
        A = (X - mu) / sd
        head = nn.Linear(X.shape[1], int(y.max()) + 1)
        opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
        with torch.enable_grad():
            for _ in range(steps):
                opt.zero_grad()
                F.cross_entropy(head(A), y).backward()
                opt.step()
        gx = X if gate_X is None else gate_X.float()
        gn = X_null if gate_null is None else gate_null
        keys = F.normalize(gx, dim=-1)
        thr = float((F.normalize(gn.float(), dim=-1) @ keys.T).max(-1).values.max())
        return cls(weight=head.weight.detach().clone(), bias=head.bias.detach().clone(),
                   mu=mu, sd=sd, keys=keys, gate_threshold=thr,
                   labels=list(labels), slot=slot)

    @torch.no_grad()
    def logits(self, X: torch.Tensor) -> torch.Tensor:
        return ((X.float() - self.mu) / self.sd) @ self.weight.T + self.bias

    @torch.no_grad()
    def read(self, X: torch.Tensor, gate_X: torch.Tensor = None) -> dict:
        lg = self.logits(X)
        vals, idx = lg.topk(2, dim=-1)
        gx = X if gate_X is None else gate_X
        gate = (F.normalize(gx.float(), dim=-1) @ self.keys.T).max(-1).values
        return {"index": idx[:, 0], "label": [self.labels[i] for i in idx[:, 0].tolist()],
                "margin": vals[:, 0] - vals[:, 1], "gate": gate,
                "fired": gate > self.gate_threshold}

    @torch.no_grad()
    def accuracy(self, X: torch.Tensor, y: torch.Tensor) -> Tuple[float, torch.Tensor]:
        pred = self.logits(X).argmax(-1)
        return float((pred == y).float().mean()), pred

    def save(self, path: str) -> None:
        torch.save({"kind": "onb.prefill_sensor", "weight": self.weight, "bias": self.bias,
                    "mu": self.mu, "sd": self.sd, "keys": self.keys,
                    "gate_threshold": self.gate_threshold, "labels": self.labels,
                    "slot": self.slot}, path)

    @classmethod
    def load(cls, path: str) -> "PrefillSensor":
        d = torch.load(path, map_location="cpu", weights_only=False)
        return cls(weight=d["weight"], bias=d["bias"], mu=d["mu"], sd=d["sd"], keys=d["keys"],
                   gate_threshold=d["gate_threshold"], labels=d["labels"], slot=d["slot"])
