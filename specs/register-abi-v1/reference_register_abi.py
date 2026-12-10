"""Reference implementation of ONB-Register-ABI-v1 (normative math, torch only).

This file is the single source of truth for the register transforms. Any ONB runtime that claims
v1 conformance MUST reproduce the vectors in ``golden_vectors.safetensors`` with these exact ops.

Shapes (single rank-bottleneck cartridge):
  h_bus      : (..., k_bus)
  w_write    : (k_bus, k_bus)      # writer head weight (bias-free linear)
  R          : (..., k_bus)        # register, unit L2 norm
  w_down     : (rank, k_bus)       # reader down projection
  w_reg_down : (rank, k_bus)       # reader register projection (zero-init before training)
  w_up       : (k_bus, rank)       # reader up projection
  delta_bus  : (..., k_bus)
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def write_register(h_bus: torch.Tensor, w_write: torch.Tensor) -> torch.Tensor:
    """R = normalize(h_bus @ W_write^T); unit norm over the last axis."""
    return F.normalize(h_bus.float() @ w_write.float().T, dim=-1)


def read_delta_additive(
    h_bus: torch.Tensor,
    w_down: torch.Tensor,
    w_reg_down: torch.Tensor,
    w_up: torch.Tensor,
    register: torch.Tensor,
) -> torch.Tensor:
    """delta_bus = W_up @ SiLU(W_down @ h_bus + W_reg_down @ R)."""
    d = h_bus.float() @ w_down.float().T
    r = register.float() @ w_reg_down.float().T
    if r.dim() == d.dim() - 1:
        r = r.unsqueeze(-2)
    return F.silu(d + r) @ w_up.float().T


def read_delta_register_only(
    h_bus: torch.Tensor,
    w_reg_down: torch.Tensor,
    w_up: torch.Tensor,
    register: torch.Tensor,
) -> torch.Tensor:
    """delta_bus = W_up @ SiLU(W_reg_down @ R); independent of h_bus (shape only)."""
    r = register.float() @ w_reg_down.float().T
    if r.dim() == 2 and h_bus.dim() == 3:
        r = r.unsqueeze(1)
    r = r.expand(*h_bus.shape[:-1], r.shape[-1])
    return F.silu(r) @ w_up.float().T


def conformance_check(vectors: dict) -> dict:
    """Recompute the golden vectors and report max abs errors per transform."""
    v = {k: t.float() for k, t in vectors.items()}
    r = write_register(v["h_bus"], v["w_write"])
    d_add = read_delta_additive(v["h_bus"], v["w_down"], v["w_reg_down"], v["w_up"], r)
    d_only = read_delta_register_only(v["h_bus"], v["w_reg_down"], v["w_up"], r)
    return {
        "register_norm_max_err": float((r.norm(dim=-1) - 1.0).abs().max()),
        "register_max_abs_err": float((r - v["R"]).abs().max()),
        "delta_additive_max_abs_err": float((d_add - v["delta_add"]).abs().max()),
        "delta_register_only_max_abs_err": float((d_only - v["delta_only"]).abs().max()),
    }