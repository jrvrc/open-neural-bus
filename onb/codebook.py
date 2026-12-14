"""Register-indexed codebook: a differentiable address->value table read by the bus register.

The linear register port (``reg_down: R^k_bus -> R^rank``) has rank ``min(k_bus, rank)``, so it can
represent at most ~``min(k_bus, rank)`` independent residual directions. That caps single-pass
composition around the register width (e.g. 128-256 facts) regardless of training budget.

A codebook replaces the linear map with an explicit table of ``size`` keys/values that the register
addresses by cosine similarity, then softmax-selects (temperature sharpens toward a lookup). The
*address space* is ``size`` (thousands), decoupling it from ``k_bus``: many more facts become
expressible while the interface stays a single canonical register vector. The read stays fully
differentiable, so the table can be trained end-to-end (or teacher-fit).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RegisterCodebook(nn.Module):
    """Cosine-addressed key/value table read by a canonical register.

    ``keys`` is ``[size, k_bus]`` (stored un-normalized; normalized on read).
    ``values`` is ``[size, out_dim]``. ``forward(register)`` returns
    ``softmax(temperature * cos(register, keys)) @ values`` with shape ``(..., out_dim)``.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        size: int = 256,
        temperature: float = 16.0,
    ):
        super().__init__()
        if size <= 0:
            raise ValueError("codebook size must be positive")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.size = int(size)
        self.temperature = float(temperature)
        init = F.normalize(torch.randn(size, in_features), dim=-1)
        self.keys = nn.Parameter(init)
        self.values = nn.Parameter(torch.zeros(size, out_features))

    def address_logits(self, register: torch.Tensor) -> torch.Tensor:
        q = F.normalize(register.float(), dim=-1)
        k = F.normalize(self.keys.float(), dim=-1)
        return self.temperature * (q @ k.t())

    def forward(self, register: torch.Tensor) -> torch.Tensor:
        weights = F.softmax(self.address_logits(register), dim=-1)
        return weights @ self.values.float()

    def read(self, register: torch.Tensor) -> torch.Tensor:
        """Hard (argmax) address, for diagnostics / capacity probes."""
        return self.address_logits(register).argmax(dim=-1)
