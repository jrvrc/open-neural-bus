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

import os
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
            if p.dim() >= 2:
                torch.nn.init.xavier_uniform_(p)
            else:
                p.zero_()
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


class HaltHead(torch.nn.Module):
    """ACT-style halting probability from the workspace."""

    def __init__(self, k: int):
        super().__init__()
        self.w = torch.nn.Linear(k, 1)

    def forward(self, w: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.w(w.float())).squeeze(-1)


def reason_program(rt, ids: torch.Tensor, program, init: Optional[torch.Tensor] = None,
                   rule: str = "replace", alpha: float = 1.0,
                   halt: Optional[Callable[[torch.Tensor], bool]] = None,
                   halt_head: Optional[HaltHead] = None, ids_blind=None):
    """Run a list of one-hop steps; each step reads the workspace, writes one candidate, replaces it.

    ``program`` entries: ``{"module": mid, "schedule": [(from_slot, [mids]), ...],
    "write_slot": int, "read_slots": set|None}``.
    """
    if ids.dim() == 1:
        ids = ids.unsqueeze(0)
    rt.workspace_mode = True
    rt.workspace_write_mode = "last"
    w = init if init is not None else init_workspace(rt, ids)
    logits, wpath = None, []
    for step in program:
        cand, logits = _run_step(rt, ids, w, step, ids_blind=ids_blind)
        w = update_workspace(w, cand, rule, alpha)
        wpath.append(w)
        stop = halt(w) if halt is not None else (bool(halt_head(w).mean() > 0.5) if halt_head is not None else False)
        if bool(stop):
            break
    return logits, w, wpath


def train_program_port(rt, ids: torch.Tensor, targets, program, steps: int = 200,
                       lr: float = 3e-3, rule: str = "replace", alpha: float = 1.0,
                       init: Optional[torch.Tensor] = None, rank: int = 64, verbose: bool = True,
                       ids_blind=None):
    rt.enable_logit_port(rank=rank)
    with torch.no_grad():
        for p in rt.logit_port.parameters():
            if p.dim() >= 2:
                torch.nn.init.xavier_uniform_(p)
            else:
                p.zero_()
    params = list(rt.logit_port.parameters())
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=lr)
    tgt = torch.as_tensor(targets, device=rt.device)
    was_enabled = rt.logit_port_enabled
    rt.logit_port_enabled = False
    for step in range(1, steps + 1):
        opt.zero_grad()
        with torch.no_grad():
            _, w, _ = reason_program(rt, ids, program, init=init, rule=rule, alpha=alpha,
                                     ids_blind=ids_blind)
        loss = F.cross_entropy(rt.logit_port(w.float()), tgt)
        loss.backward()
        opt.step()
        if os.environ.get("ONB_WS_DEBUG") and step in (1, 50, 150, 250, 300):
            with torch.no_grad():
                pr = rt.logit_port(w.float()).argmax(dim=-1)
                print(f"    [dbg port] step={step} w_std={w.std(0).mean():.4f} "
                      f"w_norm={w.norm(dim=-1).mean():.3f} "
                      f"acc={(pr == tgt).float().mean().item()*100:.1f}%", flush=True)
        if verbose and (step % 50 == 0 or step == steps):
            print(f"    [prog-port T={len(program)}] step {step:3d} loss={loss.item():.4f}", flush=True)
    for p in params:
        p.requires_grad_(False)
    rt.logit_port_enabled = was_enabled
    return rt.logit_port


@torch.no_grad()
def program_predict(rt, ids: torch.Tensor, program, rule: str = "replace", alpha: float = 1.0,
                    init: Optional[torch.Tensor] = None, ids_blind=None):
    _, w, _ = reason_program(rt, ids, program, init=init, rule=rule, alpha=alpha,
                             ids_blind=ids_blind)
    return rt.logit_port(w.float()).argmax(dim=-1)


def train_halt(rt, ids: torch.Tensor, program, steps: int = 200, lr: float = 3e-3,
               rank: Optional[int] = None, verbose: bool = False):
    """Fit a halt head: 0 at intermediate steps, 1 at the final step (teacher-forced path)."""
    k = int(rt.profile.k_bus)
    if getattr(rt, "halt_head", None) is None:
        rt.halt_head = HaltHead(k).to(rt.device)
    params = list(rt.halt_head.parameters())
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=lr)
    n = len(program)
    for step in range(1, steps + 1):
        opt.zero_grad()
        _, _, path = reason_program(rt, ids, program)
        loss = 0.0
        for i, w in enumerate(path):
            tgt = torch.ones(w.shape[0], device=rt.device) if i == n - 1 else torch.zeros(w.shape[0], device=rt.device)
            loss = loss + F.binary_cross_entropy(rt.halt_head(w).clamp(1e-4, 1 - 1e-4), tgt)
        loss = loss / max(1, len(path))
        loss.backward()
        opt.step()
        if verbose and (step % 50 == 0 or step == steps):
            print(f"    [halt] step {step:3d} loss={loss.item():.4f}", flush=True)
    for p in params:
        p.requires_grad_(False)
    return rt.halt_head


def _run_step(rt, ids, w, step, ids_blind=None):
    rt.mode = "eval"                      # ensure the eval/composition branch (not ce-train)
    rt.workspace_mode = True
    rt.workspace = w
    rt.workspace_writers = [(step["write_slot"], step["module"])]
    rt.workspace_read_slots = step.get("read_slots")
    rt.stage_schedule = step["schedule"]
    rt.register_writers = None
    step_ids = ids_blind if (ids_blind is not None and step.get("blind")) else ids
    out = rt.model(input_ids=step_ids)
    return rt._workspace_out, out.logits


def train_step_spec(rt, ids: torch.Tensor, program, i: int, spec: torch.Tensor,
                    params, steps: int = 200, lr: float = 3e-3, verbose: bool = True,
                    tag: str = "", ids_blind=None):
    """Train step ``i``'s reader/writer so the workspace ``w_i`` matches a canonical spec.

    Earlier steps run under ``no_grad`` and their workspace is detached (rollout distribution,
    no BPTT), so the only gradient path is the step-``i`` candidate.
    """
    if ids.dim() == 1:
        ids = ids.unsqueeze(0)
    rt.workspace_mode = True
    rt.workspace_write_mode = "last"
    spec_n = F.normalize(spec.float(), dim=-1, eps=1e-6)
    with torch.no_grad():
        w = init_workspace(rt, ids)
        for j in range(i):
            cand, _ = _run_step(rt, ids, w, program[j], ids_blind=ids_blind)
            w = update_workspace(w, cand, "replace")
        _run_step(rt, ids, w, program[i], ids_blind=ids_blind)
        if getattr(rt, "_workspace_write_in", None) is not None:
            if getattr(rt, "workspace_in_mu", None) is None:
                rt.workspace_in_mu = {}
            rt.workspace_in_mu[int(program[i]["write_slot"])] = \
                rt._workspace_write_in.mean(0, keepdim=True)
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=lr)
    for step in range(1, steps + 1):
        opt.zero_grad()
        cand, _ = _run_step(rt, ids, w, program[i], ids_blind=ids_blind)
        assert cand is not None, f"step {i} writer did not fire"
        w_i = F.normalize(cand.float(), dim=-1, eps=1e-6)
        loss = 1.0 - F.cosine_similarity(w_i, spec_n, dim=-1).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        if os.environ.get("ONB_WS_DEBUG") and step in (1, 2, 20, 50):
            g = params[0].grad
            gn = g.norm().item() if g is not None else -1.0
            print(f"    [dbg spec] i={i} step={step} cand_rg={cand.requires_grad} "
                  f"loss_rg={loss.requires_grad} grad_norm={gn:.2e} "
                  f"cos={F.cosine_similarity(w_i.detach(), spec_n, dim=-1).mean():.4f}", flush=True)
        opt.step()
        if verbose and (step % 50 == 0 or step == steps):
            cos = F.cosine_similarity(w_i.detach(), spec_n, dim=-1).mean().item()
            print(f"    [spec {tag} step{i}] {step:3d} cos={cos:.3f}", flush=True)
    for p in params:
        p.requires_grad_(False)
    return float(F.cosine_similarity(w_i.detach(), spec_n, dim=-1).mean().item())


@torch.no_grad()
def program_diagnostics(rt, ids: torch.Tensor, program, specs=None, ids_blind=None):
    if ids.dim() == 1:
        ids = ids.unsqueeze(0)
    rt.workspace_mode = True
    rt.workspace_write_mode = "last"
    w = init_workspace(rt, ids)
    rows = []
    for i, step in enumerate(program):
        cand, _ = _run_step(rt, ids, w, step, ids_blind=ids_blind)
        gates = getattr(rt, "last_gates", None) or {}
        gate = float(gates.get(step["module"], 0.0))
        cos = float("nan")
        if cand is not None and specs is not None and specs[i] is not None:
            cos = float(F.cosine_similarity(
                F.normalize(cand.float(), dim=-1), F.normalize(specs[i].float(), dim=-1), dim=-1).mean())
        w = update_workspace(w, cand, "replace")
        rows.append({"step": i, "gate": gate, "cos": cos})
    return rows


@torch.no_grad()
def program_with_swap(rt, ids: torch.Tensor, program, swap_after: int = -1, alt_w=None,
                      ids_blind=None):
    """Run the program; after step ``swap_after`` replace the workspace with ``alt_w`` (or zeros)."""
    if ids.dim() == 1:
        ids = ids.unsqueeze(0)
    rt.workspace_mode = True
    rt.workspace_write_mode = "last"
    w = init_workspace(rt, ids)
    for i, step in enumerate(program):
        cand, _ = _run_step(rt, ids, w, step, ids_blind=ids_blind)
        w = update_workspace(w, cand, "replace")
        if i == swap_after:
            w = torch.zeros_like(w) if alt_w is None else F.normalize(alt_w.float(), dim=-1)
    return rt.logit_port(w.float()).argmax(dim=-1)


@torch.no_grad()
def calibrate_workspace_in_mu(rt, ids: torch.Tensor, program) -> dict:
    """Fixed per-write-slot mean of the pre-head h_bus, so register_head sees centred input.

    h_bus carries the same huge mu anisotropy as the specs; centring turns the ~1e-4 class
    variation into O(1) input directions and avoids F.normalize blow-ups.
    """
    if ids.dim() == 1:
        ids = ids.unsqueeze(0)
    rt.workspace_mode = True
    rt.workspace_write_mode = "last"
    rt.workspace_in_mu = {}
    w = init_workspace(rt, ids)
    for step in program:
        _run_step(rt, ids, w, step)
        mu = rt._workspace_write_in.mean(0, keepdim=True)
        rt.workspace_in_mu[int(step["write_slot"])] = mu
        if rt._workspace_out is not None:
            w = F.normalize(rt._workspace_out, dim=-1, eps=1e-6)
    return rt.workspace_in_mu
