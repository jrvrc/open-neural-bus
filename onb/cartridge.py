"""Portable .nmod cartridge format (manifest.json + weights.safetensors + keys.safetensors)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Dict

import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file

from .protocol import CartridgeSlotMLP


@dataclass
class Cartridge:
    module_id: str
    k_bus: int
    rank: int
    n_slots: int
    slot_mlps: nn.ModuleDict                       # str(slot_idx) -> CartridgeSlotMLP
    keys: Dict[int, torch.Tensor]                  # slot_idx -> (M, k_bus) normalized keys
    manifest: Dict = field(default_factory=dict)

    @classmethod
    def create(cls, module_id: str, k_bus: int = 128, rank: int = 32, n_slots: int = 4) -> "Cartridge":
        mlps = nn.ModuleDict({str(i): CartridgeSlotMLP(k_bus, rank) for i in range(n_slots)})
        manifest = {
            "onb_spec": "0.1.0",
            "module_id": module_id,
            "k_bus": k_bus,
            "rank": rank,
            "n_slots": n_slots,
        }
        return cls(module_id=module_id, k_bus=k_bus, rank=rank, n_slots=n_slots, slot_mlps=mlps, keys={}, manifest=manifest)

    def to(self, device: str | torch.device) -> "Cartridge":
        self.slot_mlps.to(device)
        self.keys = {k: v.to(device) for k, v in self.keys.items()}
        return self


def save_nmod(cartridge: Cartridge, directory: str) -> None:
    os.makedirs(directory, exist_ok=True)
    manifest = dict(cartridge.manifest)
    manifest.update({
        "onb_spec": "0.1.0",
        "module_id": cartridge.module_id,
        "k_bus": cartridge.k_bus,
        "rank": cartridge.rank,
        "n_slots": cartridge.n_slots,
        "has_keys": bool(cartridge.keys),
    })
    with open(os.path.join(directory, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    w_tensors = {k: v.detach().cpu() for k, v in cartridge.slot_mlps.state_dict().items()}
    save_file(w_tensors, os.path.join(directory, "weights.safetensors"))

    k_tensors = {f"slot_{s}": v.detach().cpu() for s, v in cartridge.keys.items()}
    save_file(k_tensors, os.path.join(directory, "keys.safetensors"))


def load_nmod(directory: str, device: str | torch.device = "cpu") -> Cartridge:
    with open(os.path.join(directory, "manifest.json"), "r") as f:
        manifest = json.load(f)

    cart = Cartridge.create(
        module_id=manifest["module_id"],
        k_bus=int(manifest["k_bus"]),
        rank=int(manifest["rank"]),
        n_slots=int(manifest["n_slots"]),
    )
    cart.manifest = manifest
    w_tensors = load_file(os.path.join(directory, "weights.safetensors"), device=str(device))
    cart.slot_mlps.load_state_dict(w_tensors)
    cart.slot_mlps.to(device)

    k_path = os.path.join(directory, "keys.safetensors")
    if os.path.exists(k_path):
        k_tensors = load_file(k_path, device=str(device))
        cart.keys = {int(k.split("_")[1]): v for k, v in k_tensors.items()}
    return cart
