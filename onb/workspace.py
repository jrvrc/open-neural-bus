"""Persistent workspace + outer reasoning loop (opt-in).

The per-forward ``ONBRuntime.register`` is reset on every forward. This module adds a *persistent*
unit-norm ``k_bus`` workspace that survives across forwards and is updated by workspace writers,
so an outer loop can iterate a pipeline without touching the frozen register ABI-v1 path.

Usage::

    rt.workspace_mode = True
    rt.workspace_writers = [(S2W, H2)]
    rt.workspace_read_slots = {3, 4, 5}
    logits, ws = reason(rt, ids, T=4, init=w0)
"""

from typing import Callable, Optional

import torch
import torch.nn.functional as F


def update_workspace(w_in: Optional[torch.Tensor], w_out: Optional[torch.Tensor],
                     rule: str = "addnorm", alpha: float = 0.5) -> Optional[torch.Tensor]:
    if w_in is None:
        return None if w_out is None else F.normalize(w_out.float(), dim=-1)
    if w_out is None:
        return w_in
    if rule == "replace":
        return F.normalize(w_out.float(), dim=-1)
    if rule == "addnorm":
        return F.normalize(w_in.float() + alpha * w_out.float(), dim=-1)
    raise ValueError(f"Unknown workspace update rule {rule!r}")


def init_workspace(rt, ids: torch.Tensor) -> Optional[torch.Tensor]:
    """Initialise the workspace from the slot-0 bus of the prompt (mean over tokens is *not* used;
    each batch row keeps its own last-token bus)."""
    if ids.dim() == 1:
        ids = ids.unsqueeze(0)
    prev = (rt._capture_slots, rt.captured_slot_buses, rt.mode, rt.workspace_mode)
    rt._capture_slots, rt.captured_slot_buses, rt.mode, rt.workspace_mode = {0}, {}, "eval", False
    try:
        with torch.no_grad():
            rt.model(input_ids=ids)
        buses = rt.captured_slot_buses.get(0)
    finally:
        rt._capture_slots, rt.captured_slot_buses, rt.mode, rt.workspace_mode = prev
    if not buses:
        return None
    return F.normalize(buses[-1].float(), dim=-1)


@torch.no_grad()
def reason(rt, ids: torch.Tensor, T: int = 4, rule: str = "addnorm", alpha: float = 0.5,
           init: Optional[torch.Tensor] = None,
           halt: Optional[Callable[[torch.Tensor], bool]] = None):
    """Run ``T`` outer iterations; returns the last logits and the final workspace."""
    if ids.dim() == 1:
        ids = ids.unsqueeze(0)
    rt.workspace_mode = True
    rt.workspace = init if init is not None else init_workspace(rt, ids)
    logits = None
    for _ in range(int(T)):
        out = rt.model(input_ids=ids)
        logits = out.logits
        rt.workspace = update_workspace(rt.workspace, rt._workspace_out, rule, alpha)
        if halt is not None and bool(halt(rt.workspace)):
            break
    return logits, rt.workspace


def train_workspace_port(rt, ids: torch.Tensor, targets, T: int, steps: int = 200,
                         lr: float = 3e-3, rule: str = "addnorm", alpha: float = 0.5,
                         init: Optional[torch.Tensor] = None, rank: int = 64, verbose: bool = True):
    """Fit a register->vocab logit port on the final workspace (writers/readers are frozen)."""
    rt.enable_logit_port(rank=rank)
    with torch.no_grad():
        for p in rt.logit_port.parameters():
            p.zero_()
        rt.logit_port[0].weight.normal_(0.0, 0.02)
    params = list(rt.logit_port.parameters())
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=lr)
    tgt = torch.as_tensor(targets, device=rt.device)
    was_enabled = rt.logit_port_enabled
    rt.logit_port_enabled = False
    for step in range(1, steps + 1):
        opt.zero_grad()
        _, ws = reason(rt, ids, T, rule, alpha, init=init)
        loss = F.cross_entropy(rt.logit_port(ws.float()), tgt)
        loss.backward()
        opt.step()
        if verbose and (step % 50 == 0 or step == steps):
            print(f"    [ws-port T={T}] step {step:3d} loss={loss.item():.4f}", flush=True)
    for p in params:
        p.requires_grad_(False)
    rt.logit_port_enabled = was_enabled
    return rt.logit_port


@torch.no_grad()
def workspace_predict(rt, ids: torch.Tensor, T: int, rule: str = "addnorm", alpha: float = 0.5,
                      init: Optional[torch.Tensor] = None):
    _, ws = reason(rt, ids, T, rule, alpha, init=init)
    return rt.logit_port(ws.float()).argmax(dim=-1)
