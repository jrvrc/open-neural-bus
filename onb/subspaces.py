"""Layer 1: Host SVD subspace decomposition and Orthogonal Procrustes bus alignment."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
from safetensors.torch import load_file, save_file

from .anchors import ANCHOR_PROBES, CALIBRATION_TEXTS


def resolve_slot_layers(
    num_layers: int,
    depth_band: Tuple[float, float] = (0.58, 0.86),
    n_slots: int = 4,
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
    Q_kernel: torch.Tensor   # (d_host, k_kernel)
    Q_bus: torch.Tensor      # (d_host, k_bus)
    mu_bus: torch.Tensor     # (k_bus,)
    R_align: torch.Tensor    # (k_bus, k_bus) orthogonal Procrustes map into canonical frame
    sigma: float             # RMS bus scale for normalization


@dataclass
class HostProfile:
    model_name: str
    d_model: int
    num_layers: int
    k_kernel: int
    k_bus: int
    slot_layers: List[int]
    slots: Dict[int, SlotBasis]                  # slot_idx -> SlotBasis
    reference_anchors: Dict[int, torch.Tensor]   # slot_idx -> (M, k_bus) canonical anchor coords
    alignment_cos: Dict[int, float]              # held-out anchor alignment score per slot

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
    return u @ vh


@torch.no_grad()
def calibrate_host(
    model,
    tokenizer,
    device: str | torch.device,
    model_name: str = "unknown",
    k_kernel: int = 48,
    k_bus: int = 128,
    n_slots: int = 4,
    reference_anchors: Optional[Dict[int, torch.Tensor]] = None,
    anchor_train_split: float = 0.8,
) -> HostProfile:
    """Calibrates SVD subspaces and aligns the host to canonical anchor coordinates."""
    model.eval()
    d_model = model.config.hidden_size
    num_layers = model.config.num_hidden_layers
    slot_layers = resolve_slot_layers(num_layers, n_slots=n_slots)

    # 1. Collect neutral calibration activations for SVD subspace partitioning
    cal_buf = {l: [] for l in slot_layers}
    hooks = []

    def make_cal_hook(l_idx: int):
        def fn(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            cal_buf[l_idx].append(h.detach().reshape(-1, d_model).float().cpu())
        return fn

    for l in slot_layers:
        hooks.append(model.model.layers[l].register_forward_hook(make_cal_hook(l)))

    for txt in CALIBRATION_TEXTS:
        enc = tokenizer(txt, return_tensors="pt").to(device)
        model(**enc)

    for h in hooks:
        h.remove()

    # 2. Collect last-token anchor activations across ANCHOR_PROBES
    anc_buf = {l: [] for l in slot_layers}
    hooks = []

    def make_anc_hook(l_idx: int):
        def fn(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            anc_buf[l_idx].append(h[:, -1, :].detach().float().cpu())
        return fn

    for l in slot_layers:
        hooks.append(model.model.layers[l].register_forward_hook(make_anc_hook(l)))

    for probe in ANCHOR_PROBES:
        enc = tokenizer(probe, return_tensors="pt").to(device)
        model(**enc)

    for h in hooks:
        h.remove()

    slots: Dict[int, SlotBasis] = {}
    out_anchors: Dict[int, torch.Tensor] = {}
    alignment_cos: Dict[int, float] = {}

    n_train = int(len(ANCHOR_PROBES) * anchor_train_split)

    for slot_idx, l_idx in enumerate(slot_layers):
        H_cal = torch.cat(cal_buf[l_idx], dim=0)  # (N_tokens, d_model)
        if H_cal.shape[0] < k_kernel + k_bus:
            raise RuntimeError(
                f"Need >= {k_kernel + k_bus} calibration tokens, got {H_cal.shape[0]}."
            )

        _, _, vh = torch.linalg.svd(H_cal, full_matrices=True)
        V = vh.T
        Q_k = V[:, :k_kernel]
        Q_b = V[:, k_kernel : k_kernel + k_bus]
        mu_b = H_cal.mean(dim=0) @ Q_b

        A_raw = torch.cat(anc_buf[l_idx], dim=0)  # (M, d_model)
        A_bus = (A_raw @ Q_b) - mu_b
        sigma = float(A_bus.norm(dim=-1).mean().clamp_min(1e-6).item())
        A_normed = A_bus / sigma

        if reference_anchors is None:
            R = torch.eye(k_bus, dtype=torch.float32)
            out_anchors[slot_idx] = A_normed.clone()
            alignment_cos[slot_idx] = 1.0
        else:
            Z_ref = reference_anchors[slot_idx].detach().float().cpu()
            R = procrustes_align(A_normed[:n_train], Z_ref[:n_train])
            out_anchors[slot_idx] = Z_ref.clone()
            # Measure held-out semantic alignment on unseen anchors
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
    )


def save_host_profile(profile: HostProfile, directory: str) -> None:
    os.makedirs(directory, exist_ok=True)
    meta = {
        "model_name": profile.model_name,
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
        tensors[f"slot_{s_idx}.Q_kernel"] = sb.Q_kernel.detach().cpu()
        tensors[f"slot_{s_idx}.Q_bus"] = sb.Q_bus.detach().cpu()
        tensors[f"slot_{s_idx}.mu_bus"] = sb.mu_bus.detach().cpu()
        tensors[f"slot_{s_idx}.R_align"] = sb.R_align.detach().cpu()
    for s_idx, anc in profile.reference_anchors.items():
        tensors[f"anchor_{s_idx}"] = anc.detach().cpu()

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
    )
