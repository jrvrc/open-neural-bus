"""Shared canonical output readout for portable expert banks.

The host interface already aligns *inputs* into canonical ``z``.  A host-specific ``from_z`` still
interprets expert outputs independently, so a transplanted expert's output means something different
to each host.  ``SharedReadout`` maps canonical expert outputs into one shared delta basis; each host
keeps only a small projection from that basis into its residual width.

    y = expert(z)                       canonical expert output
    r = shared_readout(y)               shared across hosts
    h' = h + host_projection(r)         per-host residual map
"""

from __future__ import annotations

from typing import Iterable, List, Optional

import torch
import torch.nn as nn

from .portable_interface import HostInterface, PortableMoELM


class SharedReadout(nn.Module):
    """Map canonical expert outputs into a host-independent delta basis."""

    def __init__(self, k_z: int, d_shared: Optional[int] = None):
        super().__init__()
        if k_z <= 0:
            raise ValueError("k_z must be positive")
        self.k_z = int(k_z)
        self.d_shared = int(d_shared if d_shared is not None else k_z)
        if self.d_shared <= 0:
            raise ValueError("d_shared must be positive")
        self.proj = nn.Linear(self.k_z, self.d_shared)

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        return self.proj(y)


class SharedHostInterface(HostInterface):
    """Host encoder plus a projection from the shared output basis into this host."""

    def __init__(
        self,
        d_host: int,
        k_z: int,
        shared_readout: SharedReadout,
        residual_scale: float = 1.0,
    ):
        super().__init__(d_host, k_z, residual_scale=residual_scale)
        if shared_readout.k_z != self.k_z:
            raise ValueError(
                f"shared k_z={shared_readout.k_z} does not match interface k_z={self.k_z}"
            )
        self.shared = shared_readout
        self.to_host = nn.Linear(shared_readout.d_shared, self.d_host)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.to_host(self.shared(z)) * self.residual_scale


def attach_shared_readout(
    models: Iterable[PortableMoELM],
    readouts: SharedReadout | List[SharedReadout],
) -> None:
    """Replace every block interface with a shared-output interface.

    ``readouts`` may be one readout (shared across all layers/hosts) or one per layer.
    """
    models = list(models)
    if not models:
        raise ValueError("at least one model is required")
    n_layers = len(models[0].blocks)
    if isinstance(readouts, SharedReadout):
        layers = [readouts] * n_layers
    else:
        layers = list(readouts)
        if len(layers) != n_layers:
            raise ValueError(
                f"expected {n_layers} shared readouts, got {len(layers)}"
            )
    for model in models:
        if len(model.blocks) != n_layers:
            raise ValueError("all models must have the same number of layers")
        for block, readout in zip(model.blocks, layers):
            block.interface = SharedHostInterface(
                d_host=model.config.d_model,
                k_z=model.config.k_z,
                shared_readout=readout,
            )


def unique_parameters(models: Iterable[nn.Module]) -> List[nn.Parameter]:
    """Deduplicate parameters shared across models (e.g. one shared readout)."""
    seen = {}
    for model in models:
        for param in model.parameters():
            seen[id(param)] = param
    return list(seen.values())