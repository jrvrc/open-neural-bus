"""ONB-PortableMoE-v0 bundle format and loader.

A bundle is a directory::

    bundle/
      bus.json                  # PortableMoEConfig
      experts.safetensors       # ExpertBank state (null experts have no tensors)
      router.safetensors        # Router state
      adapters/
        <host_fp>.safetensors   # per-host HostInterface state copy

The expert bank, router, and canonical space are shared; only the per-host adapter
(``HostInterface``) is host specific.  A *null* expert returns the zero canonical vector, so a
router that selects it produces a zero host delta (base/no-op path).  ``calibrate_router`` shifts
one expert's bias so neutral tokens route to the base expert while task tokens keep routing to the
new expert, when the two sets are separable in canonical space.
"""

from __future__ import annotations

import json
import os
import string
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file

from .portable_interface import (
    HostInterface,
    PortableMoEBlock,
    Router,
)

BUNDLE_FORMAT = "ONB-PortableMoE-v0"
BUNDLE_VERSION = 0
_EMPTY_KEY = "__onb_empty__"
_ALLOWED_HOST_CHARS = set(string.ascii_letters + string.digits + "._-")


def _safe_host(host_fp: str) -> str:
    if not host_fp or any(char not in _ALLOWED_HOST_CHARS for char in host_fp):
        raise ValueError(f"invalid host fingerprint {host_fp!r}")
    return host_fp


def _save_tensors(tensors: Dict[str, torch.Tensor], path: str) -> None:
    payload = {key: value.detach().cpu().contiguous() for key, value in tensors.items()}
    if not payload:
        payload = {_EMPTY_KEY: torch.zeros(0)}
    save_file(payload, path)


def _load_tensors(path: str, device: str | torch.device = "cpu") -> Dict[str, torch.Tensor]:
    tensors = load_file(path, device=str(device))
    tensors.pop(_EMPTY_KEY, None)
    return tensors


@dataclass
class PortableMoEConfig:
    d_host: int
    k_z: int
    n_experts: int
    expert_hidden: Optional[int] = None
    temperature: float = 1.0
    residual_scale: float = 1.0
    hard_routing: bool = True
    expert_kinds: List[str] = field(default_factory=list)
    adapters: List[str] = field(default_factory=list)
    layer_index: int = -1
    format: str = BUNDLE_FORMAT
    version: int = BUNDLE_VERSION

    def validate(self) -> None:
        if self.format != BUNDLE_FORMAT:
            raise ValueError(f"unsupported bundle format {self.format!r}")
        if int(self.version) != BUNDLE_VERSION:
            raise ValueError(f"unsupported bundle version {self.version!r}")
        if self.d_host <= 0 or self.k_z <= 0 or self.n_experts <= 0:
            raise ValueError("d_host, k_z, and n_experts must be positive")
        if self.temperature <= 0:
            raise ValueError("temperature must be positive")
        if not self.expert_kinds:
            self.expert_kinds = ["mlp"] * int(self.n_experts)
        if len(self.expert_kinds) != int(self.n_experts):
            raise ValueError("expert_kinds must have one entry per expert")
        for kind in self.expert_kinds:
            if kind not in ("mlp", "null"):
                raise ValueError(f"unknown expert kind {kind!r}")
        for host_fp in self.adapters:
            _safe_host(host_fp)

    def to_dict(self) -> Dict:
        return {
            "format": self.format,
            "version": int(self.version),
            "d_host": int(self.d_host),
            "k_z": int(self.k_z),
            "n_experts": int(self.n_experts),
            "expert_hidden": None if self.expert_hidden is None else int(self.expert_hidden),
            "temperature": float(self.temperature),
            "residual_scale": float(self.residual_scale),
            "hard_routing": bool(self.hard_routing),
            "expert_kinds": list(self.expert_kinds),
            "adapters": sorted(self.adapters),
            "layer_index": int(self.layer_index),
        }

    @classmethod
    def from_dict(cls, raw: Dict) -> "PortableMoEConfig":
        if not isinstance(raw, dict):
            raise ValueError("bus.json must contain an object")
        n_experts = int(raw["n_experts"])
        kinds = raw.get("expert_kinds")
        kinds = list(kinds) if kinds is not None else ["mlp"] * n_experts
        config = cls(
            d_host=int(raw["d_host"]),
            k_z=int(raw["k_z"]),
            n_experts=n_experts,
            expert_hidden=(
                None if raw.get("expert_hidden") is None else int(raw["expert_hidden"])
            ),
            temperature=float(raw.get("temperature", 1.0)),
            residual_scale=float(raw.get("residual_scale", 1.0)),
            hard_routing=bool(raw.get("hard_routing", True)),
            expert_kinds=kinds,
            adapters=list(raw.get("adapters", [])),
            layer_index=int(raw.get("layer_index", -1)),
            format=str(raw.get("format", BUNDLE_FORMAT)),
            version=int(raw.get("version", BUNDLE_VERSION)),
        )
        config.validate()
        return config


def host_fingerprint(config) -> str:
    """Stable, filename-safe fingerprint from a HF model config (or a dict)."""

    def lookup(names: Sequence[str], default=None):
        if isinstance(config, dict):
            for name in names:
                if config.get(name) is not None:
                    return config[name]
            return default
        for name in names:
            value = getattr(config, name, None)
            if value is not None:
                return value
        return default

    d_host = lookup(("hidden_size", "d_model"))
    layers = lookup(("num_hidden_layers", "n_layers"))
    heads = lookup(("num_attention_heads", "n_heads"))
    kv_heads = lookup(("num_key_value_heads", "n_kv_heads"), default=heads)
    vocab = lookup(("vocab_size",))
    if d_host is None:
        raise ValueError("host config has no hidden_size/d_model")
    return f"d{int(d_host)}-L{layers}-H{heads}-KV{kv_heads}-V{vocab}"


class PortableMoEBundle:
    """Serializable ONB-PortableMoE-v0 artifact: shared bank/router + per-host adapters."""

    def __init__(
        self,
        config: PortableMoEConfig,
        experts: Dict[str, torch.Tensor],
        router: Dict[str, torch.Tensor],
        adapters: Optional[Dict[str, Dict[str, torch.Tensor]]] = None,
    ):
        config.validate()
        self.config = config
        self.experts = _cpu_state(experts)
        self.router = _cpu_state(router)
        self.adapters = {
            _safe_host(host_fp): _cpu_state(state)
            for host_fp, state in (adapters or {}).items()
        }
        self.config.adapters = sorted(self.adapters)

    @property
    def adapter_fingerprints(self) -> List[str]:
        return sorted(self.adapters)

    @classmethod
    def from_block(
        cls,
        block: PortableMoEBlock,
        host_fp: Optional[str] = None,
        layer_index: int = -1,
    ) -> "PortableMoEBundle":
        config = PortableMoEConfig(
            d_host=block.interface.d_host,
            k_z=block.k_z,
            n_experts=len(block.bank),
            expert_hidden=block.bank.hidden,
            temperature=block.router.temperature,
            residual_scale=block.interface.residual_scale,
            hard_routing=block.hard_routing,
            expert_kinds=list(block.bank.kinds),
            layer_index=int(layer_index),
        )
        bundle = cls(config, block.bank.state_dict(), block.router.state_dict())
        if host_fp is not None:
            bundle.add_adapter(host_fp, block.interface)
        return bundle

    def add_adapter(self, host_fp: str, interface: HostInterface) -> "PortableMoEBundle":
        host_fp = _safe_host(host_fp)
        if interface.d_host != self.config.d_host:
            raise ValueError(
                f"adapter d_host={interface.d_host} does not match bundle "
                f"d_host={self.config.d_host}"
            )
        if interface.k_z != self.config.k_z:
            raise ValueError(
                f"adapter k_z={interface.k_z} does not match bundle k_z={self.config.k_z}"
            )
        self.adapters[host_fp] = _cpu_state(interface.state_dict())
        self.config.adapters = sorted(self.adapters)
        return self

    def save(self, directory: str) -> None:
        os.makedirs(directory, exist_ok=True)
        adapter_dir = os.path.join(directory, "adapters")
        os.makedirs(adapter_dir, exist_ok=True)
        self.config.adapters = sorted(self.adapters)
        with open(os.path.join(directory, "bus.json"), "w") as handle:
            json.dump(self.config.to_dict(), handle, indent=2)
        _save_tensors(self.experts, os.path.join(directory, "experts.safetensors"))
        _save_tensors(self.router, os.path.join(directory, "router.safetensors"))
        for host_fp, state in self.adapters.items():
            _save_tensors(
                state,
                os.path.join(adapter_dir, f"{_safe_host(host_fp)}.safetensors"),
            )

    @classmethod
    def load(
        cls,
        directory: str,
        device: str | torch.device = "cpu",
    ) -> "PortableMoEBundle":
        bus_path = os.path.join(directory, "bus.json")
        with open(bus_path, "r") as handle:
            config = PortableMoEConfig.from_dict(json.load(handle))
        experts = _load_tensors(os.path.join(directory, "experts.safetensors"), device)
        router = _load_tensors(os.path.join(directory, "router.safetensors"), device)
        adapters: Dict[str, Dict[str, torch.Tensor]] = {}
        adapter_dir = os.path.join(directory, "adapters")
        for host_fp in config.adapters:
            path = os.path.join(adapter_dir, f"{_safe_host(host_fp)}.safetensors")
            if os.path.exists(path):
                adapters[host_fp] = _load_tensors(path, device)
        if os.path.isdir(adapter_dir):
            for name in sorted(os.listdir(adapter_dir)):
                if not name.endswith(".safetensors"):
                    continue
                host_fp = name[: -len(".safetensors")]
                if host_fp not in adapters:
                    adapters[host_fp] = _load_tensors(
                        os.path.join(adapter_dir, name), device
                    )
        return cls(config, experts, router, adapters)

    def to_block(
        self,
        host_fp: Optional[str] = None,
        device: str | torch.device = "cpu",
    ) -> PortableMoEBlock:
        if host_fp is None:
            if len(self.adapters) != 1:
                raise ValueError(
                    "host_fp is required when the bundle has multiple adapters; "
                    f"available: {sorted(self.adapters)}"
                )
            host_fp = next(iter(self.adapters))
        if host_fp not in self.adapters:
            raise FileNotFoundError(
                f"no adapter for host {host_fp!r}; available: {sorted(self.adapters)}"
            )
        config = self.config
        block = PortableMoEBlock(
            d_host=config.d_host,
            k_z=config.k_z,
            n_experts=config.n_experts,
            expert_hidden=config.expert_hidden,
            temperature=config.temperature,
            residual_scale=config.residual_scale,
            hard_routing=config.hard_routing,
            expert_kinds=config.expert_kinds,
        )
        block.bank.load_state_dict(self.experts, strict=True)
        block.router.load_state_dict(self.router, strict=True)
        block.interface.load_state_dict(self.adapters[host_fp], strict=True)
        block.to(device)
        block.eval()
        return block


class PortableFFN(nn.Module):
    """Drop-in FFN wrapper that returns only the block's host delta."""

    def __init__(self, block: PortableMoEBlock):
        super().__init__()
        self.block = block

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z, probs = self.block.route(x)
        return self.block.mixed_delta(z, self.block.combine_weights(probs))


def mount_ffn(
    layer: nn.Module,
    block: PortableMoEBlock,
    freeze: bool = True,
) -> PortableFFN:
    """Replace ``layer.mlp`` with a delta-only portable FFN; return the wrapper."""
    for param in block.parameters():
        param.requires_grad_(not freeze)
    block.train(not freeze)
    ffn = PortableFFN(block)
    layer.mlp = ffn
    return ffn


@torch.no_grad()
def calibrate_router(
    block: PortableMoEBlock,
    neutral_z: torch.Tensor,
    task_z: torch.Tensor,
    task_expert: int = 1,
) -> Dict:
    """Bias-shift ``task_expert`` so neutral tokens use expert 0 and task tokens use it."""
    router: Router = block.router
    n_experts = router.proj.out_features
    if n_experts < 2:
        raise ValueError("router calibration needs at least two experts")
    if not 0 <= task_expert < n_experts:
        raise IndexError(f"task_expert {task_expert} out of range for {n_experts}")
    dtype = router.proj.weight.dtype
    device = router.proj.weight.device
    zn = neutral_z.reshape(-1, router.k_z).to(device=device, dtype=dtype)
    zt = task_z.reshape(-1, router.k_z).to(device=device, dtype=dtype)
    logits_n = router(zn)
    logits_t = router(zt)
    margin_n = (logits_n[:, task_expert] - logits_n[:, 0]).max()
    margin_t = (logits_t[:, task_expert] - logits_t[:, 0]).min()
    info = {
        "neutral_margin_max": float(margin_n),
        "task_margin_min": float(margin_t),
        "separable": bool(margin_n < margin_t),
    }
    if margin_n < margin_t:
        delta = (margin_n + margin_t) / 2
        router.proj.bias[task_expert] -= delta
        info["bias_shift"] = float(delta)
    return info


def save_portable_moe(bundle: PortableMoEBundle, directory: str) -> None:
    bundle.save(directory)


def load_portable_moe(
    directory: str,
    host_fp: Optional[str] = None,
    device: str | torch.device = "cpu",
) -> PortableMoEBlock:
    return PortableMoEBundle.load(directory, device=device).to_block(
        host_fp=host_fp, device=device
    )


def _cpu_state(state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {
        key: value.detach().cpu().contiguous()
        for key, value in state.items()
    }
