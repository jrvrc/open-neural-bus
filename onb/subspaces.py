"""Layer 1: Host SVD subspace decomposition and Orthogonal Procrustes bus alignment."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from safetensors.torch import load_file, save_file

from .anchors import ANCHOR_PROBES, CALIBRATION_TEXTS
from .arch import get_hidden_layers, get_hidden_size, get_num_layers


def resolve_slot_layers(
    num_layers: int,
    depth_band: Tuple[float, float] = (0.58, 0.86),
    n_slots: int = 6,
) -> List[int]:
    """Maps N_SLOTS logical bus slots evenly onto a host model's physical layers."""
    lo = max(1, int(round(num_layers * depth_band[0])))
    hi = min(num_layers - 2, int(round(num_layers * depth_band[1])))
    if hi - lo + 1 < n_slots:
        raise ValueError(f"Host has too few layers ({num_layers}) for {n_slots} slots in {depth_band}.")
    step = (hi - lo) / max(1, n_slots - 1)
    layers = [int(round(lo + i * step)) for i in range(n_slots)]
    assert len(set(layers)) == n_slots, f"Duplicate slot layers mapped: {layers}"
    return layers


@dataclass
class SlotBasis:
    layer_idx: int
    Q_kernel: torch.Tensor
    Q_bus: torch.Tensor
    mu_bus: torch.Tensor
    R_align: torch.Tensor
    sigma: float


@dataclass
class HostProfile:
    model_name: str
    d_model: int
    num_layers: int
    k_kernel: int
    k_bus: int
    slot_layers: List[int]
    slots: Dict[int, SlotBasis]
    reference_anchors: Dict[int, torch.Tensor]
    alignment_cos: Dict[int, float]
    canon_id: Optional[str] = None

    def to(self, device: str | torch.device) -> "HostProfile":
        for sb in self.slots.values():
            sb.Q_kernel = sb.Q_kernel.to(device)
            sb.Q_bus = sb.Q_bus.to(device)
            sb.mu_bus = sb.mu_bus.to(device)
            sb.R_align = sb.R_align.to(device)
        for k in list(self.reference_anchors.keys()):
            self.reference_anchors[k] = self.reference_anchors[k].to(device)
        return self


def procrustes_align(source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Closed-form Orthogonal Procrustes: argmin_{R in O(k)} ||source @ R - target||_F."""
    cross = source.T @ target
    u, _, vh = torch.linalg.svd(cross, full_matrices=True)
    return (u @ vh).contiguous()


@torch.no_grad()
def calibrate_host(
    model,
    tokenizer,
    device: str | torch.device,
    model_name: str = "unknown",
    k_kernel: int = 48,
    k_bus: int = 256,
    n_slots: int = 6,
    depth_band: Tuple[float, float] = (0.58, 0.86),
    reference_anchors: Optional[Dict[int, torch.Tensor]] = None,
    anchor_train_split: float = 0.8,
    batch_size: int = 64,
    probes: Optional[Sequence[str]] = None,
    canon_id: Optional[str] = None,
) -> HostProfile:
    """Calibrates SVD subspaces and aligns the host to canonical anchor coordinates."""
    model.eval()
    d_model = get_hidden_size(model)
    num_layers = get_num_layers(model)
    layers = get_hidden_layers(model)
    slot_layers = resolve_slot_layers(num_layers, depth_band=depth_band, n_slots=n_slots)
    probe_list = list(probes) if probes is not None else list(ANCHOR_PROBES)

    # 1. Collect neutral calibration activations for S_kernel SVD
    cal_buf = {l: [] for l in slot_layers}
    hooks = []

    def make_cal_hook(l_idx: int):
        def fn(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            cal_buf[l_idx].append(h.detach().reshape(-1, d_model).float().cpu())
        return fn

    for l in slot_layers:
        hooks.append(layers[l].register_forward_hook(make_cal_hook(l)))

    for txt in CALIBRATION_TEXTS:
        enc = tokenizer(txt, return_tensors="pt").to(device)
        model(**enc)

    for h in hooks:
        h.remove()

    # 2. Batched collection of last-token activations across anchor probes
    anc_buf = {l: [] for l in slot_layers}
    hooks = []

    def make_anc_hook(l_idx: int):
        def fn(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            anc_buf[l_idx].append(h[:, -1, :].detach().float().cpu())
        return fn

    for l in slot_layers:
        hooks.append(layers[l].register_forward_hook(make_anc_hook(l)))

    saved_pad_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    for start in range(0, len(probe_list), batch_size):
        batch = probe_list[start : start + batch_size]
        enc = tokenizer(batch, padding=True, return_tensors="pt").to(device)
        model(**enc)

    tokenizer.padding_side = saved_pad_side
    for h in hooks:
        h.remove()

    slots: Dict[int, SlotBasis] = {}
    out_anchors: Dict[int, torch.Tensor] = {}
    alignment_cos: Dict[int, float] = {}

    n_train = int(len(probe_list) * anchor_train_split)

    for slot_idx, l_idx in enumerate(slot_layers):
        H_cal = torch.cat(cal_buf[l_idx], dim=0)
        A_raw = torch.cat(anc_buf[l_idx], dim=0)

        # Extract Q_kernel from uncentered neutral text (traps structural/sink directions)
        _, _, vh_k = torch.linalg.svd(H_cal, full_matrices=H_cal.shape[0] < k_kernel)
        Q_k = vh_k.T[:, :k_kernel].contiguous()

        # Extract Q_bus from centered rich concept+anchor vectors orthogonal to Q_kernel
        H_rich = torch.cat([H_cal, A_raw], dim=0)
        H_rich_perp = H_rich - (H_rich @ Q_k) @ Q_k.T
        H_rich_centered = H_rich_perp - H_rich_perp.mean(dim=0, keepdim=True)
        _, _, vh_b = torch.linalg.svd(H_rich_centered, full_matrices=H_rich_centered.shape[0] < k_bus)
        Q_b = vh_b.T[:, :k_bus]
        Q_b = Q_b - Q_k @ (Q_k.T @ Q_b)
        Q_b, _ = torch.linalg.qr(Q_b)
        Q_b = Q_b.contiguous()

        mu_b = (A_raw.mean(dim=0) @ Q_b).contiguous()
        A_bus = (A_raw @ Q_b) - mu_b
        sigma = float(A_bus.norm(dim=-1).mean().clamp_min(1e-6).item())
        A_normed = (A_bus / sigma).contiguous()

        if reference_anchors is None:
            R = torch.eye(k_bus, dtype=torch.float32)
            out_anchors[slot_idx] = A_normed.clone()
            alignment_cos[slot_idx] = 1.0
        else:
            Z_ref = reference_anchors[slot_idx].detach().float().cpu()
            R = procrustes_align(A_normed[:n_train], Z_ref[:n_train])
            out_anchors[slot_idx] = Z_ref.clone().contiguous()
            pred_val = torch.nn.functional.normalize(A_normed[n_train:] @ R, dim=-1)
            true_val = torch.nn.functional.normalize(Z_ref[n_train:], dim=-1)
            alignment_cos[slot_idx] = float((pred_val * true_val).sum(dim=-1).mean().item())

        slots[slot_idx] = SlotBasis(
            layer_idx=l_idx,
            Q_kernel=Q_k.to(device),
            Q_bus=Q_b.to(device),
            mu_bus=mu_b.to(device),
            R_align=R.to(device),
            sigma=sigma,
        )

    return HostProfile(
        model_name=model_name,
        d_model=d_model,
        num_layers=num_layers,
        k_kernel=k_kernel,
        k_bus=k_bus,
        slot_layers=slot_layers,
        slots=slots,
        reference_anchors={k: v.to(device) for k, v in out_anchors.items()},
        alignment_cos=alignment_cos,
        canon_id=canon_id,
    )


def save_host_profile(profile: HostProfile, directory: str) -> None:
    os.makedirs(directory, exist_ok=True)
    meta = {
        "model_name": profile.model_name,
        "canon_id": profile.canon_id,
        "d_model": profile.d_model,
        "num_layers": profile.num_layers,
        "k_kernel": profile.k_kernel,
        "k_bus": profile.k_bus,
        "slot_layers": profile.slot_layers,
        "sigmas": {str(k): v.sigma for k, v in profile.slots.items()},
        "alignment_cos": {str(k): v for k, v in profile.alignment_cos.items()},
    }
    with open(os.path.join(directory, "host_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    tensors = {}
    for s_idx, sb in profile.slots.items():
        tensors[f"slot_{s_idx}.Q_kernel"] = sb.Q_kernel.detach().cpu().contiguous()
        tensors[f"slot_{s_idx}.Q_bus"] = sb.Q_bus.detach().cpu().contiguous()
        tensors[f"slot_{s_idx}.mu_bus"] = sb.mu_bus.detach().cpu().contiguous()
        tensors[f"slot_{s_idx}.R_align"] = sb.R_align.detach().cpu().contiguous()
    for s_idx, anc in profile.reference_anchors.items():
        tensors[f"anchor_{s_idx}"] = anc.detach().cpu().contiguous()

    save_file(tensors, os.path.join(directory, "host_tensors.safetensors"))


def load_host_profile(directory: str, device: str | torch.device = "cpu") -> HostProfile:
    with open(os.path.join(directory, "host_meta.json"), "r") as f:
        meta = json.load(f)
    tensors = load_file(os.path.join(directory, "host_tensors.safetensors"), device=str(device))

    slots = {}
    ref_anchors = {}
    for s_idx, l_idx in enumerate(meta["slot_layers"]):
        slots[s_idx] = SlotBasis(
            layer_idx=l_idx,
            Q_kernel=tensors[f"slot_{s_idx}.Q_kernel"],
            Q_bus=tensors[f"slot_{s_idx}.Q_bus"],
            mu_bus=tensors[f"slot_{s_idx}.mu_bus"],
            R_align=tensors[f"slot_{s_idx}.R_align"],
            sigma=float(meta["sigmas"][str(s_idx)]),
        )
        ref_anchors[s_idx] = tensors[f"anchor_{s_idx}"]

    return HostProfile(
        model_name=meta["model_name"],
        d_model=meta["d_model"],
        num_layers=meta["num_layers"],
        k_kernel=meta["k_kernel"],
        k_bus=meta["k_bus"],
        slot_layers=meta["slot_layers"],
        slots=slots,
        reference_anchors=ref_anchors,
        alignment_cos={int(k): float(v) for k, v in meta["alignment_cos"].items()},
        canon_id=meta.get("canon_id"),
    )
