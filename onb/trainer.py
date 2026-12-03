"""Context-invariant, query-aligned trainer and key registrar for .nmod cartridges."""

from __future__ import annotations

import random
from typing import List, Tuple

import torch
import torch.nn.functional as F

from .anchors import CALIBRATION_TEXTS, PREFIX_POOL
from .cartridge import Cartridge
from .host import ONBRuntime


def train_cartridge(
    runtime: ONBRuntime,
    module_id: str,
    dataset: List[Tuple[str, str]],
    rank: int = 32,
    steps: int = 200,
    lr: float = 2e-3,
    verbose: bool = True,
) -> Cartridge:
    """Trains a host-agnostic .nmod cartridge inside the canonical K_bus space."""
    cart = Cartridge.create(
        module_id=module_id,
        k_bus=runtime.profile.k_bus,
        rank=rank,
        n_slots=len(runtime.profile.slots),
    ).to(runtime.device)

    runtime.mount(cart)
    runtime.train_module_id = module_id
    runtime.mode = "train"

    params = list(cart.slot_mlps.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=3e-4)

    variants = []
    for prompt, target in dataset:
        t_ids = runtime.tokenizer.encode(target, add_special_tokens=False)
        if len(t_ids) != 1:
            raise ValueError(f"Target '{target}' must be a single token, got {len(t_ids)} tokens.")
        t_tensor = torch.tensor([t_ids[0]], device=runtime.device)
        p_variants = [
            runtime.tokenizer(pref + prompt, return_tensors="pt").input_ids.to(runtime.device)
            for pref in PREFIX_POOL
        ]
        variants.append((p_variants, t_tensor))

    for step in range(1, steps + 1):
        opt.zero_grad()
        total_loss = 0.0
        for p_variants, t_tensor in variants:
            p_ids = random.choice(p_variants)
            logits = runtime.model(input_ids=p_ids).logits[:, -1, :]
            total_loss = total_loss + F.cross_entropy(logits, t_tensor)
        total_loss = total_loss / len(variants)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if verbose and (step % 50 == 0 or step == steps):
            print(f"[{module_id}] step {step:3d}/{steps} | loss={total_loss.item():.4f}")

    register_cartridge_keys(runtime, cart, dataset)
    runtime.mode = "off"
    runtime.train_module_id = None
    return cart


@torch.no_grad()
def register_cartridge_keys(
    runtime: ONBRuntime,
    cartridge: Cartridge,
    dataset: List[Tuple[str, str]],
) -> None:
    """Records normalized entry-slot canonical S_bus keys for open-set routing."""
    saved_mode = runtime.mode
    runtime.mode = "off"
    entry_layer = runtime.profile.slots[0].layer_idx
    captured = []

    def cap_hook(mod, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        h_last = h[:, -1, :].detach()
        h_bus = runtime.encode_bus(h_last, slot_idx=0)
        captured.append(F.normalize(h_bus, dim=-1))

    h_handle = runtime.model.model.layers[entry_layer].register_forward_hook(cap_hook)
    for prompt, _ in dataset:
        enc = runtime.tokenizer(prompt, return_tensors="pt").to(runtime.device)
        runtime.model(**enc)
    h_handle.remove()

    cartridge.keys[0] = torch.cat(captured, dim=0)
    runtime.mode = saved_mode


@torch.no_grad()
def auto_calibrate_threshold(runtime: ONBRuntime) -> float:
    """Computes neutral S_bus similarity 95th percentile and sets a clean gate floor."""
    saved_mode = runtime.mode
    runtime.mode = "off"
    entry_layer = runtime.profile.slots[0].layer_idx
    sims_all = []
    key_banks = {mid: c.keys[0] for mid, c in runtime.cartridges.items() if 0 in c.keys}
    if not key_banks:
        return runtime.sim_threshold

    def sim_hook(mod, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        h_bus = F.normalize(runtime.encode_bus(h, slot_idx=0), dim=-1)
        for k_mat in key_banks.values():
            sims_all.append(torch.matmul(h_bus, k_mat.T).max(dim=-1).values.reshape(-1))

    h_handle = runtime.model.model.layers[entry_layer].register_forward_hook(sim_hook)
    for txt in CALIBRATION_TEXTS[:12]:
        enc = runtime.tokenizer(txt, return_tensors="pt").to(runtime.device)
        runtime.model(**enc)
    h_handle.remove()

    p95 = float(torch.quantile(torch.cat(sims_all), 0.95).item())
    runtime.sim_threshold = min(0.75, max(0.60, p95 + 0.25))
    runtime.mode = saved_mode
    return runtime.sim_threshold
