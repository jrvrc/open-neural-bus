"""Portable .nmod cartridge format (manifest.json + weights.safetensors + keys.safetensors)."""

from __future__ import annotations

import json
import os
import warnings
from dataclasses import dataclass, field
from typing import Dict, Optional

import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file

from .protocol import CartridgeSlotMLP
from .register_abi import REGISTER_ABI_VERSION, is_supported_register_abi


@dataclass
class Cartridge:
    module_id: str
    k_bus: int
    rank: int
    n_slots: int
    slot_mlps: nn.ModuleDict
    keys: Dict[int, torch.Tensor]
    manifest: Dict = field(default_factory=dict)
    neutral: Optional[torch.Tensor] = None
    register_head: Optional[nn.Module] = None
    expects_register: bool = False

    @classmethod
    def create(cls, module_id: str, k_bus: int = 256, rank: int = 64, n_slots: int = 6) -> "Cartridge":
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
        if self.neutral is not None:
            self.neutral = self.neutral.to(device)
        if self.register_head is not None:
            self.register_head = self.register_head.to(device)
        return self

    def enable_register_reader(
        self,
        register_only: bool = False,
        codebook_size: int = 0,
        codebook_temperature: float = 16.0,
    ) -> "Cartridge":
        """Create register read ports on every slot (B2 ABI reader side).

        ``register_only=True`` makes the port depend only on the register (partner-independent).
        ``codebook_size > 0`` swaps the linear ``reg_down`` map for an indexed key/value table
        (``onb/codebook.py``), decoupling address capacity from ``k_bus``.
        """
        for module in self.slot_mlps.values():
            module.enable_register_port(
                register_only=register_only,
                codebook_size=codebook_size,
                codebook_temperature=codebook_temperature,
            )
        self.expects_register = True
        self.manifest["register_abi"] = REGISTER_ABI_VERSION
        self.manifest["register_reader"] = True
        self.manifest["register_only"] = bool(register_only)
        self.manifest["expects_register"] = True
        if codebook_size and int(codebook_size) > 0:
            self.manifest["register_codebook"] = int(codebook_size)
            self.manifest["register_codebook_temperature"] = float(codebook_temperature)
        return self

    def enable_register_writer(self) -> "Cartridge":
        """Create a register write head (B2 ABI writer side)."""
        if self.register_head is None:
            device = next(self.slot_mlps.parameters()).device
            self.register_head = nn.Linear(self.k_bus, self.k_bus, bias=False).to(device)
        self.manifest["register_abi"] = REGISTER_ABI_VERSION
        self.manifest["register_writer"] = True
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
        "has_neutral": cartridge.neutral is not None,
    })
    with open(os.path.join(directory, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    w_tensors = {k: v.detach().cpu() for k, v in cartridge.slot_mlps.state_dict().items()}
    if cartridge.register_head is not None:
        w_tensors["register_head.weight"] = cartridge.register_head.weight.detach().cpu()
    save_file(w_tensors, os.path.join(directory, "weights.safetensors"))

    k_tensors = {f"slot_{s}": v.detach().cpu() for s, v in cartridge.keys.items()}
    if cartridge.neutral is not None:
        k_tensors["neutral"] = cartridge.neutral.detach().cpu()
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
    if "register_abi" in manifest and not is_supported_register_abi(manifest["register_abi"]):
        warnings.warn(
            f"Cartridge '{manifest.get('module_id')}' declares unsupported register_abi="
            f"{manifest['register_abi']!r}; register support will be ignored."
        )
    w_tensors = load_file(os.path.join(directory, "weights.safetensors"), device=str(device))
    codebook_keys = [k for k in w_tensors if k.endswith("codebook.keys")]
    if codebook_keys:
        size = int(manifest.get("register_codebook") or w_tensors[codebook_keys[0]].shape[0])
        cart.enable_register_reader(
            register_only=bool(manifest.get("register_only", False)),
            codebook_size=size,
            codebook_temperature=float(manifest.get("register_codebook_temperature", 16.0)),
        )
    elif any(k.endswith("reg_down.weight") for k in w_tensors):
        cart.enable_register_reader(register_only=bool(manifest.get("register_only", False)))
    mlp_keys = {k: v for k, v in w_tensors.items() if not k.startswith("register_head.")}
    cart.slot_mlps.load_state_dict(mlp_keys, strict=False)
    cart.slot_mlps.to(device)
    if "register_head.weight" in w_tensors:
        head = nn.Linear(cart.k_bus, cart.k_bus, bias=False)
        with torch.no_grad():
            head.weight.copy_(w_tensors["register_head.weight"])
        cart.register_head = head.to(device)

    k_path = os.path.join(directory, "keys.safetensors")
    if os.path.exists(k_path):
        k_tensors = load_file(k_path, device=str(device))
        cart.keys = {int(k.split("_")[1]): v for k, v in k_tensors.items() if k.startswith("slot_")}
        if "neutral" in k_tensors:
            cart.neutral = k_tensors["neutral"]
    return cart
