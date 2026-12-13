"""Learned per-host interface for portable expert banks (research prototype).

This is the "one adapter per host, reusable across experts" alternative to the frozen
zero-shot bus in :mod:`onb.host`.  Instead of demanding that a host's residual stream already
speaks a shared coordinate language, each host (and each layer) owns a small learned adapter
that *maps into* a fixed canonical expert space ``z`` and back out:

.. code-block:: text

    h_att --A_host(norm + linear + unit-norm)--> z        canonical expert space
    p      = softmax(R(z) / tau)                          router, operates in z
    y      = sum_i p_i E_i(z)                             experts, operate in z
    h'     = h_att + B_host(y)                            host-specific decoder, residual

Only ``A_host``, ``B_host`` and ``R`` are host/layer specific.  ``E_i`` are functions
``z -> z`` and are therefore portable: swapping the attention module only requires refitting
the interface (and optionally the router); adding an expert only requires training that expert
plus extending the router.

The module also ships a deliberately tiny, attention-only reference host (the MoE blocks are its
only feed-forward nonlinearity) so the portability claim can be probed with a synthetic task on
CPU before touching a real backbone.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _set_requires_grad(module: nn.Module, flag: bool) -> None:
    for param in module.parameters():
        param.requires_grad_(flag)


def canonicalize(z: torch.Tensor) -> torch.Tensor:
    """Project onto the unit sphere so experts see a fixed scale across hosts."""
    return F.normalize(z.float(), dim=-1, eps=1e-6).to(z.dtype)


class HostInterface(nn.Module):
    """Per-host, per-layer map between residual ``d_host`` and canonical ``k_z``."""

    def __init__(self, d_host: int, k_z: int, residual_scale: float = 1.0):
        super().__init__()
        if d_host <= 0 or k_z <= 0:
            raise ValueError("d_host and k_z must be positive")
        self.d_host = int(d_host)
        self.k_z = int(k_z)
        self.residual_scale = float(residual_scale)
        self.norm = nn.LayerNorm(d_host)
        self.to_z = nn.Linear(d_host, k_z)
        self.from_z = nn.Linear(k_z, d_host)

    def encode(self, h: torch.Tensor) -> torch.Tensor:
        return canonicalize(self.to_z(self.norm(h)))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.from_z(z) * self.residual_scale

    def forward(self, h: torch.Tensor, delta_z: torch.Tensor) -> torch.Tensor:
        return h + self.decode(delta_z)


class ExpertMLP(nn.Module):
    """A single expert living entirely in canonical space ``z``."""

    def __init__(self, k_z: int, hidden: Optional[int] = None):
        super().__init__()
        hidden = int(hidden) if hidden is not None else 2 * k_z
        self.net = nn.Sequential(
            nn.Linear(k_z, hidden),
            nn.GELU(),
            nn.Linear(hidden, k_z),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class NullExpert(nn.Module):
    """A no-op expert: returns the zero vector in canonical space (zero host delta)."""

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(z)


class ExpertBank(nn.Module):
    """An ordered bank of experts, all operating in the same canonical space."""

    def __init__(
        self,
        k_z: int,
        n_experts: int,
        hidden: Optional[int] = None,
        kinds: Optional[Sequence[str]] = None,
    ):
        super().__init__()
        if n_experts <= 0:
            raise ValueError("n_experts must be positive")
        self.k_z = int(k_z)
        self.hidden = hidden
        if kinds is None:
            kinds = ["mlp"] * int(n_experts)
        if len(kinds) != int(n_experts):
            raise ValueError("kinds must have one entry per expert")
        self.kinds = list(kinds)
        self.experts = nn.ModuleList(
            [self._make_expert(kind, hidden) for kind in self.kinds]
        )

    def _make_expert(self, kind: str, hidden: Optional[int] = None) -> nn.Module:
        if kind == "mlp":
            return ExpertMLP(self.k_z, hidden=hidden)
        if kind == "null":
            return NullExpert()
        raise ValueError(f"unknown expert kind {kind!r}")

    def __len__(self) -> int:
        return len(self.experts)

    def add_expert(self, hidden: Optional[int] = None, kind: str = "mlp") -> "ExpertBank":
        expert = self._make_expert(kind, hidden or self.hidden)
        reference = next(
            (param for module in self.experts for param in module.parameters()),
            None,
        )
        if reference is not None:
            expert = expert.to(device=reference.device, dtype=reference.dtype)
        self.experts.append(expert)
        self.kinds.append(kind)
        return self

    def remove_expert(self, index: int) -> "ExpertBank":
        """Drop one expert; the remaining experts keep their order and weights."""
        if not 0 <= index < len(self.experts):
            raise IndexError(f"expert index {index} out of range for {len(self.experts)}")
        if len(self.experts) <= 1:
            raise ValueError("cannot remove the last expert")
        self.experts = nn.ModuleList(
            expert for i, expert in enumerate(self.experts) if i != index
        )
        self.kinds = [kind for i, kind in enumerate(self.kinds) if i != index]
        return self

    def forward(self, z: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """``z``: ``(..., k_z)``; ``weights``: ``(..., n_experts)``."""
        outputs = torch.stack([expert(z) for expert in self.experts], dim=-2)
        return (weights.unsqueeze(-1) * outputs).sum(dim=-2)


class Router(nn.Module):
    """Linear router over canonical ``z``; supports growing the expert set."""

    def __init__(self, k_z: int, n_experts: int, temperature: float = 1.0):
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.k_z = int(k_z)
        self.temperature = float(temperature)
        self.proj = nn.Linear(k_z, int(n_experts))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.proj(z)

    def probs(self, z: torch.Tensor) -> torch.Tensor:
        return F.softmax(self(z) / self.temperature, dim=-1)

    @torch.no_grad()
    def add_expert(self, init_bias: float = -4.0, init_std: float = 1e-2) -> "Router":
        """Grow the output layer by one row; the new expert starts almost switched off."""
        old = self.proj
        new = nn.Linear(
            self.k_z,
            old.out_features + 1,
            device=old.weight.device,
            dtype=old.weight.dtype,
        )
        new.weight[: old.out_features].copy_(old.weight)
        new.bias[: old.out_features].copy_(old.bias)
        new.weight[old.out_features].normal_(mean=0.0, std=init_std)
        new.bias[old.out_features].fill_(init_bias)
        self.proj = new
        return self

    @torch.no_grad()
    def remove_expert(self, index: int) -> "Router":
        """Drop one output row; routing over the remaining experts is unchanged."""
        old = self.proj
        n_experts = old.out_features
        if not 0 <= index < n_experts:
            raise IndexError(f"expert index {index} out of range for {n_experts}")
        if n_experts <= 1:
            raise ValueError("cannot remove the last expert")
        keep = [i for i in range(n_experts) if i != index]
        new = nn.Linear(
            self.k_z,
            len(keep),
            bias=old.bias is not None,
            device=old.weight.device,
            dtype=old.weight.dtype,
        )
        new.weight.copy_(old.weight[keep])
        if old.bias is not None:
            new.bias.copy_(old.bias[keep])
        self.proj = new
        return self


@torch.no_grad()
def routing_summary(probs: torch.Tensor, active_threshold: float = 0.05) -> dict:
    """Per-layer load statistics from ``(N, n_experts)`` routing probabilities."""
    p = probs.float().reshape(-1, probs.shape[-1])
    n_experts = p.shape[-1]
    mean_prob = p.mean(dim=0)
    hard = p.argmax(dim=-1)
    hard_frac = torch.bincount(hard, minlength=n_experts).float() / max(1, p.shape[0])
    entropy = -(p.clamp_min(1e-9).log() * p).sum(dim=-1).mean()
    entropy_norm = entropy / math.log(n_experts) if n_experts > 1 else torch.tensor(1.0)
    return {
        "mean_prob": mean_prob.tolist(),
        "hard_frac": hard_frac.tolist(),
        "entropy": float(entropy),
        "entropy_norm": float(entropy_norm.clamp(0.0, 1.0)),
        "active": int((mean_prob > active_threshold).sum().item()),
        "n_experts": n_experts,
    }


def load_balance_loss(probs: torch.Tensor, eps: float = 1e-9) -> torch.Tensor:
    """Switch-Transformer auxiliary loss: ``n * sum_i f_i * P_i`` (min ``1.0`` at uniform)."""
    p = probs.float().reshape(-1, probs.shape[-1])
    n_experts = p.shape[-1]
    importance = p.mean(dim=0)
    hard = p.argmax(dim=-1)
    fraction = F.one_hot(hard, num_classes=n_experts).float().mean(dim=0)
    return n_experts * (fraction * importance).sum().clamp_min(eps)


class PortableMoEBlock(nn.Module):
    """One host layer's canonical-space MoE: ``h -> h + B_host(sum p_i E_i(A_host(h)))``."""

    def __init__(
        self,
        d_host: int,
        k_z: int,
        n_experts: int,
        expert_hidden: Optional[int] = None,
        temperature: float = 1.0,
        residual_scale: float = 1.0,
        hard_routing: bool = False,
        expert_kinds: Optional[Sequence[str]] = None,
    ):
        super().__init__()
        self.k_z = int(k_z)
        self.n_experts = int(n_experts)
        self.hard_routing = bool(hard_routing)
        self.interface = HostInterface(d_host, k_z, residual_scale=residual_scale)
        self.router = Router(k_z, n_experts, temperature=temperature)
        self.bank = ExpertBank(k_z, n_experts, hidden=expert_hidden, kinds=expert_kinds)

    def route(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.interface.encode(h)
        return z, self.router.probs(z)

    def combine_weights(self, probs: torch.Tensor) -> torch.Tensor:
        """Soft mixture by default; straight-through hard top-1 when ``hard_routing``."""
        if not self.hard_routing:
            return probs
        index = probs.argmax(dim=-1, keepdim=True)
        one_hot = torch.zeros_like(probs).scatter_(-1, index, 1.0)
        return one_hot + (probs - probs.detach())

    def has_null_expert(self) -> bool:
        return "null" in self.bank.kinds

    def _null_mask(self, like: torch.Tensor) -> torch.Tensor:
        return torch.tensor(
            [kind == "null" for kind in self.bank.kinds],
            device=like.device,
            dtype=like.dtype,
        )

    def mixed_delta(self, z: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """Decode a mixture; null-expert mass contributes a zero host delta."""
        y = self.bank(z, weights)
        delta = self.interface.decode(y)
        if self.has_null_expert():
            null_weight = (weights * self._null_mask(weights)).sum(dim=-1, keepdim=True)
            delta = delta - null_weight * self.interface.decode(torch.zeros_like(y))
        return delta

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z, probs = self.route(h)
        return h + self.mixed_delta(z, self.combine_weights(probs)), probs

    def add_expert(self, init_bias: float = -4.0, kind: str = "mlp") -> "PortableMoEBlock":
        self.bank.add_expert(kind=kind)
        self.router.add_expert(init_bias=init_bias)
        self.n_experts = len(self.bank)
        return self

    def remove_expert(self, index: int) -> "PortableMoEBlock":
        """Keep ``bank`` and ``router`` in sync while dropping one expert."""
        if not 0 <= index < len(self.bank):
            raise IndexError(f"expert index {index} out of range for {len(self.bank)}")
        if len(self.bank) <= 1:
            raise ValueError("cannot remove the last expert")
        self.router.remove_expert(index)
        self.bank.remove_expert(index)
        self.n_experts = len(self.bank)
        return self

    def set_interface_trainable(self, flag: bool) -> None:
        _set_requires_grad(self.interface, flag)

    def set_router_trainable(self, flag: bool) -> None:
        _set_requires_grad(self.router, flag)

    def set_experts_trainable(self, flag: bool) -> None:
        _set_requires_grad(self.bank, flag)


class CausalSelfAttention(nn.Module):
    """Minimal MHA/GQA attention used only by the synthetic reference host."""

    def __init__(self, d_model: int, n_heads: int, n_kv_heads: Optional[int] = None):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_kv_heads = int(n_kv_heads if n_kv_heads is not None else n_heads)
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        self.head_dim = self.d_model // self.n_heads
        self.q_proj = nn.Linear(d_model, self.n_heads * self.head_dim)
        self.k_proj = nn.Linear(d_model, self.n_kv_heads * self.head_dim)
        self.v_proj = nn.Linear(d_model, self.n_kv_heads * self.head_dim)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq_len, _ = x.shape
        q = self.q_proj(x).view(batch, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if self.n_kv_heads != self.n_heads:
            repeat = self.n_heads // self.n_kv_heads
            k = k.repeat_interleave(repeat, dim=1)
            v = v.repeat_interleave(repeat, dim=1)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device))
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        attn = scores.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(batch, seq_len, self.d_model)
        return self.o_proj(out)


@dataclass
class HostConfig:
    vocab_size: int
    d_model: int = 128
    n_layers: int = 2
    n_heads: int = 4
    n_kv_heads: Optional[int] = None
    k_z: int = 64
    n_experts: int = 4
    max_len: int = 8
    pos: str = "learned"
    attention: str = "mha"
    temperature: float = 1.0
    expert_hidden: Optional[int] = None
    lb_coeff: float = 0.01
    final_readout: str = "residual"
    hard_routing: bool = False


class PortableMoELM(nn.Module):
    """Tiny attention-only host with one portable MoE block per layer.

    The host has no feed-forward block of its own: the MoE is the FFN. That makes the expert
    bank the only nonlinear component, so an experiment cannot recover the task while ignoring
    the experts.
    """

    def __init__(self, config: HostConfig):
        super().__init__()
        self.config = config
        self.embed = nn.Embedding(config.vocab_size, config.d_model)
        if config.pos == "learned":
            self.pos_emb: nn.Parameter | torch.Tensor = nn.Parameter(
                torch.zeros(1, config.max_len, config.d_model)
            )
        elif config.pos == "sinusoidal":
            self.register_buffer("pos_emb", self._sinusoidal(config.max_len, config.d_model))
        else:
            raise ValueError(f"unknown positional scheme {config.pos!r}")
        self.norm_attn = nn.ModuleList(
            [nn.LayerNorm(config.d_model) for _ in range(config.n_layers)]
        )
        self.attn = nn.ModuleList(
            [
                CausalSelfAttention(
                    config.d_model,
                    config.n_heads,
                    config.n_kv_heads if config.attention == "gqa" else config.n_heads,
                )
                for _ in range(config.n_layers)
            ]
        )
        self.blocks = nn.ModuleList(
            [
                PortableMoEBlock(
                    d_host=config.d_model,
                    k_z=config.k_z,
                    n_experts=config.n_experts,
                    expert_hidden=config.expert_hidden,
                    temperature=config.temperature,
                    hard_routing=config.hard_routing,
                )
                for _ in range(config.n_layers)
            ]
        )
        self.norm_f = nn.LayerNorm(config.d_model)
        self.head = nn.Linear(config.d_model, config.vocab_size)

    @staticmethod
    def _sinusoidal(max_len: int, d_model: int) -> torch.Tensor:
        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe = torch.zeros(1, max_len, d_model)
        pe[0, :, 0::2] = torch.sin(position * div)
        pe[0, :, 1::2] = torch.cos(position * div)
        return pe

    def forward(self, tokens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        seq_len = tokens.shape[1]
        if seq_len > self.config.max_len:
            raise ValueError("sequence longer than max_len")
        x = self.embed(tokens) + self.pos_emb[:, :seq_len]
        aux_loss = x.new_zeros(())
        probs_per_layer: List[torch.Tensor] = []
        last = len(self.blocks) - 1
        for layer, (norm_attn, attn, block) in enumerate(
            zip(self.norm_attn, self.attn, self.blocks)
        ):
            x = x + attn(norm_attn(x))
            z, probs = block.route(x)
            delta = block.mixed_delta(z, block.combine_weights(probs))
            aux_loss = aux_loss + load_balance_loss(probs)
            probs_per_layer.append(probs)
            if self.config.final_readout == "delta" and layer == last:
                x = delta
            else:
                x = x + delta
        logits = self.head(self.norm_f(x))
        return logits, aux_loss, probs_per_layer

    @torch.no_grad()
    def routing_summaries(self, tokens: torch.Tensor) -> List[dict]:
        _, _, probs_per_layer = self.forward(tokens)
        return [routing_summary(p) for p in probs_per_layer]

    def add_expert(self, init_bias: float = -4.0) -> "PortableMoELM":
        for block in self.blocks:
            block.add_expert(init_bias=init_bias)
        self.config.n_experts = len(self.blocks[0].bank)
        return self

    def remove_expert(self, index: int = 0) -> "PortableMoELM":
        """Resize every layer's router/bank; the canonical ``z`` (and adapters) stay fixed."""
        for block in self.blocks:
            block.remove_expert(index)
        self.config.n_experts = len(self.blocks[0].bank)
        return self

    def _set_host_core_trainable(self, flag: bool) -> None:
        _set_requires_grad(self.embed, flag)
        _set_requires_grad(self.norm_f, flag)
        _set_requires_grad(self.head, flag)
        for module in list(self.norm_attn) + list(self.attn):
            _set_requires_grad(module, flag)
        if isinstance(self.pos_emb, nn.Parameter):
            self.pos_emb.requires_grad_(flag)

    def set_trainable(self, host_core: bool, interface: bool, router: bool, experts: bool) -> None:
        self._set_host_core_trainable(host_core)
        for block in self.blocks:
            block.set_interface_trainable(interface)
            block.set_router_trainable(router)
            block.set_experts_trainable(experts)

    def trainable_parameters(self) -> List[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.trainable_parameters())

    @torch.no_grad()
    def copy_attention_from(self, other: "PortableMoELM") -> "PortableMoELM":
        if len(self.attn) != len(other.attn):
            raise ValueError("layer count mismatch")
        for dst, src in zip(self.attn, other.attn):
            dst.load_state_dict(src.state_dict())
        for dst, src in zip(self.norm_attn, other.norm_attn):
            dst.load_state_dict(src.state_dict())
        return self

    @torch.no_grad()
    def copy_host_core_from(self, other: "PortableMoELM") -> "PortableMoELM":
        """Copy everything except the learned interface/router/expert modules."""
        self.embed.load_state_dict(other.embed.state_dict())
        if isinstance(self.pos_emb, nn.Parameter) and isinstance(other.pos_emb, nn.Parameter):
            self.pos_emb.copy_(other.pos_emb)
        self.norm_f.load_state_dict(other.norm_f.state_dict())
        self.head.load_state_dict(other.head.state_dict())
        self.copy_attention_from(other)
        return self

    @torch.no_grad()
    def copy_routers_from(self, other: "PortableMoELM") -> "PortableMoELM":
        for dst, src in zip(self.blocks, other.blocks):
            dst.router.load_state_dict(src.router.state_dict())
        return self

    @torch.no_grad()
    def copy_experts_from(self, other: "PortableMoELM") -> "PortableMoELM":
        if len(self.blocks) != len(other.blocks):
            raise ValueError("layer count mismatch")
        for dst, src in zip(self.blocks, other.blocks):
            if len(dst.bank) != len(src.bank):
                raise ValueError("expert count mismatch")
            dst.bank.load_state_dict(src.bank.state_dict())
        return self

    @torch.no_grad()
    def copy_interfaces_from(self, other: "PortableMoELM") -> "PortableMoELM":
        for dst, src in zip(self.blocks, other.blocks):
            dst.interface.load_state_dict(src.interface.state_dict())
        return self
