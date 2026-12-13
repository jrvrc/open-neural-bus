"""Cross-width expert donation: Qwen2.5-1.5B donor -> Qwen2.5-0.5B recipient.

Protocol:
  1. Donor: replace the last FFN with a portable base expert, distill it, then train one
     task expert on the synthetic homeland/vaultcode facts.
  2. Capture donor/recipient neutral probes and fit a donor-z -> recipient-z map.
  3. Transport the donor expert into the recipient canonical space by absorbing the map into
     the expert's first/last linear layers.
  4. Add the transported expert to the recipient, freeze the bank, train only the router, and
     compare against random/zero/no-router/identity controls.

Usage:
    python scripts/kaggle_cross_width_donation.py
    python scripts/kaggle_cross_width_donation.py --distill-steps 50 --donor-task-steps 10 \
        --router-steps 5   # local smoke if the models are available
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from onb.anchors import PPL_EVAL_TEXTS
from onb.cross_width import alignment_metrics, fit_alignment, transport_expert
from onb.portable_bundle import (
    PortableFFN,
    PortableMoEBundle,
    calibrate_router,
    host_fingerprint,
)
from onb.portable_interface import ExpertMLP, PortableMoEBlock
from kaggle_portable_ffn_smoke import (
    build_tasks,
    capture_teacher,
    distill,
    encode_facts,
    find_qwen,
    measure_ppl,
    recall,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--donor", default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--recipient", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--layer", type=int, default=-1)
    parser.add_argument("--k-z", type=int, default=512)
    parser.add_argument("--expert-hidden", type=int, default=1024)
    parser.add_argument("--distill-steps", type=int, default=2500)
    parser.add_argument("--donor-task-steps", type=int, default=600)
    parser.add_argument("--router-steps", type=int, default=300)
    parser.add_argument("--donor-router-steps", type=int, default=1000)
    parser.add_argument("--lr-distill", type=float, default=1e-3)
    parser.add_argument("--lr-task", type=float, default=1e-3)
    parser.add_argument("--lr-router", type=float, default=3e-3)
    parser.add_argument("--route-weight", type=float, default=5.0)
    parser.add_argument("--neutral-route-weight", type=float, default=1.0)
    parser.add_argument(
        "--align-modes", default="orthogonal,linear",
        help="comma-separated transport maps to evaluate",
    )
    parser.add_argument(
        "--align-probes", choices=("neutral", "task", "neutral+task"), default="neutral+task"
    )
    parser.add_argument("--align-ridge", type=float, default=1e-4)
    parser.add_argument("--align-train-frac", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", default="/kaggle/working/onb-cross-width-donation")
    parser.add_argument("--skip-controls", action="store_true")
    parser.add_argument("--no-calibrate-router", action="store_true")
    return parser.parse_args()


def load_host(path: str, device: torch.device):
    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32).to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return tok, model


def make_portable_ffn(
    model,
    layer_index: int,
    k_z: int,
    expert_hidden: int,
    device: torch.device,
) -> Tuple[PortableMoEBlock, PortableFFN]:
    layer = model.model.layers[layer_index]
    block = PortableMoEBlock(
        d_host=model.config.hidden_size,
        k_z=k_z,
        n_experts=1,
        expert_hidden=expert_hidden,
        hard_routing=True,
    )
    with torch.no_grad():
        block.interface.from_z.weight.zero_()
        block.interface.from_z.bias.zero_()
    ffn = PortableFFN(block).to(device)
    layer.mlp = ffn
    for param in model.parameters():
        param.requires_grad_(False)
    for param in ffn.parameters():
        param.requires_grad_(True)
    model.eval()
    return block, ffn


@torch.no_grad()
def task_last_z(ffn: PortableFFN, model, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    captured: List[torch.Tensor] = []
    handle = ffn.register_forward_hook(
        lambda module, args, output: captured.append(args[0].detach())
    )
    try:
        model(input_ids=ids, attention_mask=mask)
    finally:
        handle.remove()
    return ffn.block.interface.encode(captured[0][:, -1])


def split_probes(
    donor_z: torch.Tensor,
    recipient_z: torch.Tensor,
    train_frac: float,
    generator: torch.Generator,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n = donor_z.shape[0]
    if n < 2:
        return donor_z, recipient_z, donor_z[:0], recipient_z[:0]
    order = torch.randperm(n, generator=generator)
    n_fit = max(1, min(n - 1, int(round(train_frac * n))))
    fit, hold = order[:n_fit], order[n_fit:]
    return donor_z[fit], recipient_z[fit], donor_z[hold], recipient_z[hold]


def train_donor_expert(
    ffn: PortableFFN,
    model,
    ids: torch.Tensor,
    mask: torch.Tensor,
    targets: torch.Tensor,
    steps: int,
    lr: float,
) -> float:
    expert = ffn.block.bank.experts[1]
    for param in ffn.block.parameters():
        param.requires_grad_(False)
    for param in expert.parameters():
        param.requires_grad_(True)
    optimizer = torch.optim.AdamW(expert.parameters(), lr=lr)
    loss = torch.tensor(float("nan"))
    for _ in range(steps):
        optimizer.zero_grad()
        logits = model(input_ids=ids, attention_mask=mask).logits[:, -1]
        loss = F.cross_entropy(logits, targets)
        loss.backward()
        optimizer.step()
    return float(loss.item())


def train_router(
    ffn: PortableFFN,
    model,
    ids: torch.Tensor,
    mask: torch.Tensor,
    targets: torch.Tensor,
    z_neutral: torch.Tensor,
    z_task: torch.Tensor,
    steps: int,
    lr: float,
    route_weight: float,
    neutral_route_weight: float,
) -> Dict[str, float]:
    for param in ffn.block.parameters():
        param.requires_grad_(False)
    for param in ffn.block.router.parameters():
        param.requires_grad_(True)
    optimizer = torch.optim.AdamW(ffn.block.router.parameters(), lr=lr)
    neutral_target = torch.zeros(z_neutral.shape[0], dtype=torch.long, device=z_neutral.device)
    task_target = torch.ones(z_task.shape[0], dtype=torch.long, device=z_task.device)
    last: Dict[str, float] = {}
    for _ in range(steps):
        optimizer.zero_grad()
        logits = model(input_ids=ids, attention_mask=mask).logits[:, -1]
        task_ce = F.cross_entropy(logits, targets)
        route_neutral = F.cross_entropy(ffn.block.router(z_neutral), neutral_target)
        route_task = F.cross_entropy(ffn.block.router(z_task), task_target)
        loss = task_ce + route_weight * route_task + neutral_route_weight * route_neutral
        loss.backward()
        optimizer.step()
        last = {
            "loss": float(loss.item()),
            "task_ce": float(task_ce.item()),
            "route_neutral": float(route_neutral.item()),
            "route_task": float(route_task.item()),
        }
    return last


@torch.no_grad()
def routing_stats(
    ffn: PortableFFN,
    model,
    x_neutral: torch.Tensor,
    ids: torch.Tensor,
    mask: torch.Tensor,
) -> Dict[str, float]:
    z_neutral = ffn.block.interface.encode(x_neutral)
    z_task = task_last_z(ffn, model, ids, mask)
    neutral = ffn.block.router(z_neutral).argmax(dim=-1)
    task = ffn.block.router(z_task).argmax(dim=-1)
    return {
        "neutral_expert1": float((neutral == 1).float().mean().item()),
        "task_expert1": float((task == 1).float().mean().item()),
        "neutral_expert0": float((neutral == 0).float().mean().item()),
        "task_expert0": float((task == 0).float().mean().item()),
    }


def variant_result(
    name: str,
    ffn: PortableFFN,
    model,
    tok,
    device: torch.device,
    x_neutral: torch.Tensor,
    ids: torch.Tensor,
    mask: torch.Tensor,
    targets: torch.Tensor,
    base_ppl: float,
    z_neutral: torch.Tensor,
    z_task: torch.Tensor,
    args: argparse.Namespace,
    train_router_flag: bool = True,
    calibrate: bool = True,
    router_steps: int | None = None,
) -> Dict[str, float]:
    if train_router_flag:
        router_loss = train_router(
            ffn,
            model,
            ids,
            mask,
            targets,
            z_neutral,
            z_task,
            args.router_steps if router_steps is None else router_steps,
            args.lr_router,
            args.route_weight,
            args.neutral_route_weight,
        )
    else:
        router_loss = {}
    calib = None
    if calibrate and not args.no_calibrate_router:
        calib = calibrate_router(ffn.block, z_neutral, z_task, task_expert=1)
    task_acc = recall(model, ids, mask, targets)
    ppl = measure_ppl(model, tok, device)
    result = {
        "task_acc": task_acc,
        "ppl": ppl,
        "ppl_drift_pct": abs(ppl - base_ppl) / base_ppl * 100.0,
        "router_loss": router_loss,
        "calibration": calib,
        "routing": routing_stats(ffn, model, x_neutral, ids, mask),
    }
    print(f"{name}: task={task_acc*100:.1f}% PPL={ppl:.2f} ({result['ppl_drift_pct']:.2f}%)", flush=True)
    return result


def build_variant(
    base_state: Dict[str, torch.Tensor],
    config: Dict[str, int],
    kind: str,
    expert_state: Dict[str, torch.Tensor] | None,
    device: torch.device,
) -> PortableMoEBlock:
    block = PortableMoEBlock(
        d_host=config["d_host"],
        k_z=config["k_z"],
        n_experts=1,
        expert_hidden=config["expert_hidden"],
        hard_routing=True,
    )
    block.load_state_dict(base_state, strict=True)
    block.to(device)
    block.add_expert(init_bias=0.0, kind="null" if kind == "zero" else "mlp")
    if expert_state is not None:
        block.bank.experts[1].load_state_dict(expert_state)
    for param in block.parameters():
        param.requires_grad_(False)
    block.eval()
    return block


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    donor_path = find_qwen("1.5b", args.donor)
    recipient_path = find_qwen("0.5b", args.recipient)
    print(f"donor={donor_path}\nrecipient={recipient_path}\ndevice={device}", flush=True)

    tok, donor_model = load_host(donor_path, device)
    facts_a, facts_b = build_tasks(tok, 0)
    facts = facts_a + facts_b
    ids, mask, targets = encode_facts(tok, facts, device)
    donor_base_ppl = measure_ppl(donor_model, tok, device)
    donor_base_acc = recall(donor_model, ids, mask, targets)
    donor_layer = donor_model.model.layers[args.layer]
    donor_x, donor_y = capture_teacher(donor_model, tok, donor_layer, device)
    donor_block, donor_ffn = make_portable_ffn(
        donor_model, args.layer, args.k_z, args.expert_hidden, device
    )
    donor_removed_ppl = measure_ppl(donor_model, tok, device)
    donor_distill_loss = distill(
        donor_ffn, donor_x, donor_y, args.distill_steps, args.lr_distill, device
    )
    donor_distill_ppl = measure_ppl(donor_model, tok, device)
    print(
        f"donor base={donor_base_ppl:.2f} removed={donor_removed_ppl:.2f} "
        f"distilled={donor_distill_ppl:.2f} relMSE={donor_distill_loss:.4f}",
        flush=True,
    )

    donor_block.add_expert(init_bias=8.0)
    donor_task_loss = train_donor_expert(
        donor_ffn, donor_model, ids, mask, targets, args.donor_task_steps, args.lr_task
    )
    z_donor_neutral = donor_block.interface.encode(donor_x).detach().cpu()
    z_donor_task = task_last_z(donor_ffn, donor_model, ids, mask).detach().cpu()
    donor_router_loss = train_router(
        donor_ffn,
        donor_model,
        ids,
        mask,
        targets,
        z_donor_neutral.to(device),
        z_donor_task.to(device),
        args.donor_router_steps,
        args.lr_router,
        args.route_weight,
        args.neutral_route_weight,
    )
    donor_calib = None
    if not args.no_calibrate_router:
        donor_calib = calibrate_router(
            donor_block,
            z_donor_neutral.to(device),
            z_donor_task.to(device),
            task_expert=1,
        )
    donor_task_acc = recall(donor_model, ids, mask, targets)
    donor_after_ppl = measure_ppl(donor_model, tok, device)
    donor_routing = routing_stats(
        donor_ffn, donor_model, donor_x, ids, mask
    )
    donor_expert = copy.deepcopy(donor_block.bank.experts[1]).cpu()
    donor_host_fp = host_fingerprint(donor_model.config)
    donor_summary = {
        "model": donor_path,
        "host_fp": donor_host_fp,
        "base_ppl": donor_base_ppl,
        "removed_ppl": donor_removed_ppl,
        "distill_ppl": donor_distill_ppl,
        "distill_rel_mse": donor_distill_loss,
        "base_task_acc": donor_base_acc,
        "task_loss": donor_task_loss,
        "task_acc": donor_task_acc,
        "after_ppl": donor_after_ppl,
        "router_loss": donor_router_loss,
        "calibration": donor_calib,
        "routing": donor_routing,
    }
    print(
        f"donor task {donor_base_acc*100:.1f}% -> {donor_task_acc*100:.1f}% "
        f"PPL={donor_after_ppl:.2f}",
        flush=True,
    )
    del donor_model, donor_block, donor_ffn, donor_x, donor_y
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    tok, recipient_model = load_host(recipient_path, device)
    recipient_ids, recipient_mask, recipient_targets = encode_facts(tok, facts, device)
    recipient_base_original_ppl = measure_ppl(recipient_model, tok, device)
    recipient_base_original_acc = recall(
        recipient_model, recipient_ids, recipient_mask, recipient_targets
    )
    recipient_layer = recipient_model.model.layers[args.layer]
    recipient_x, recipient_y = capture_teacher(recipient_model, tok, recipient_layer, device)
    recipient_block, recipient_ffn = make_portable_ffn(
        recipient_model, args.layer, args.k_z, args.expert_hidden, device
    )
    recipient_removed_ppl = measure_ppl(recipient_model, tok, device)
    recipient_distill_loss = distill(
        recipient_ffn,
        recipient_x,
        recipient_y,
        args.distill_steps,
        args.lr_distill,
        device,
    )
    recipient_base_ppl = measure_ppl(recipient_model, tok, device)
    recipient_base_acc = recall(
        recipient_model, recipient_ids, recipient_mask, recipient_targets
    )
    recipient_host_fp = host_fingerprint(recipient_model.config)
    print(
        f"recipient original={recipient_base_original_ppl:.2f} "
        f"removed={recipient_removed_ppl:.2f} distilled={recipient_base_ppl:.2f} "
        f"relMSE={recipient_distill_loss:.4f}",
        flush=True,
    )
    print(
        f"recipient task: original {recipient_base_original_acc*100:.1f}% -> "
        f"portable base {recipient_base_acc*100:.1f}%",
        flush=True,
    )

    z_recipient_neutral = recipient_block.interface.encode(recipient_x).detach().cpu()
    z_recipient_task = task_last_z(
        recipient_ffn, recipient_model, recipient_ids, recipient_mask
    ).detach().cpu()

    probe_groups: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    if args.align_probes in ("neutral", "neutral+task"):
        probe_groups["neutral"] = (z_donor_neutral, z_recipient_neutral)
    if args.align_probes in ("task", "neutral+task"):
        probe_groups["task"] = (z_donor_task, z_recipient_task)
    generator = torch.Generator().manual_seed(args.seed)
    fit_donor_parts: List[torch.Tensor] = []
    fit_recipient_parts: List[torch.Tensor] = []
    hold_groups: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    for group_name, (donor_group, recipient_group) in probe_groups.items():
        if donor_group.shape != recipient_group.shape:
            raise RuntimeError(
                f"{group_name} probes differ: donor {tuple(donor_group.shape)} "
                f"recipient {tuple(recipient_group.shape)}"
            )
        donor_fit, recipient_fit, donor_hold, recipient_hold = split_probes(
            donor_group, recipient_group, args.align_train_frac, generator
        )
        fit_donor_parts.append(donor_fit)
        fit_recipient_parts.append(recipient_fit)
        hold_groups[group_name] = (donor_hold, recipient_hold)
    fit_donor = torch.cat(fit_donor_parts, dim=0)
    fit_recipient = torch.cat(fit_recipient_parts, dim=0)
    if fit_donor.shape != fit_recipient.shape:
        raise RuntimeError("combined alignment probes differ")

    modes = [mode.strip() for mode in args.align_modes.split(",") if mode.strip()]
    if not modes:
        raise ValueError("--align-modes is empty")
    alignments: Dict[str, Dict] = {}
    alignment_objs = {}
    transports = {}
    for mode in modes:
        alignment = fit_alignment(
            fit_donor,
            fit_recipient,
            mode=mode,
            ridge=args.align_ridge,
        )
        holdout = {}
        inverse_holdout = {}
        for group_name, (donor_hold, recipient_hold) in hold_groups.items():
            if donor_hold.numel() == 0:
                holdout[group_name] = {}
                inverse_holdout[group_name] = {}
                continue
            holdout[group_name] = alignment_metrics(
                donor_hold,
                recipient_hold,
                alignment.donor_to_recipient,
            )
            inverse_holdout[group_name] = alignment_metrics(
                recipient_hold,
                donor_hold,
                alignment.recipient_to_donor,
            )
        transports[mode] = transport_expert(
            donor_expert,
            recipient_to_donor=alignment.recipient_to_donor,
            donor_to_recipient=alignment.donor_to_recipient,
        )
        alignment_objs[mode] = alignment
        alignments[mode] = {
            "mode": mode,
            "n_probe": int(sum(group[0].shape[0] for group in probe_groups.values())),
            "n_fit": int(fit_donor.shape[0]),
            "n_holdout": int(sum(group[0].shape[0] for group in hold_groups.values())),
            "fit": alignment.metrics,
            "holdout": holdout,
            "inverse_holdout": inverse_holdout,
        }
        torch.save(alignment.to_dict(), out_dir / f"alignment_{mode}.pt")
        torch.save(
            transports[mode].state_dict(),
            out_dir / f"donor_expert_transported_{mode}.pt",
        )
        print(f"alignment[{mode}] fit={alignment.metrics}\nholdout={holdout}", flush=True)

    identity = transport_expert(donor_expert)
    base_state = {
        key: value.detach().cpu().clone()
        for key, value in recipient_block.state_dict().items()
    }
    config = {
        "d_host": recipient_model.config.hidden_size,
        "k_z": args.k_z,
        "expert_hidden": args.expert_hidden,
    }
    z_neutral = recipient_block.interface.encode(recipient_x).detach().cpu()
    z_task = z_recipient_task

    variants: Dict[str, Dict] = {}
    donor_blocks = {}
    best_mode = None
    best_key: Tuple[float, float, float] | None = None
    for mode in modes:
        variant = build_variant(
            base_state, config, "mlp", transports[mode].state_dict(), device
        )
        recipient_ffn.block = variant
        name = f"donor_{mode}"
        variants[name] = variant_result(
            name,
            recipient_ffn,
            recipient_model,
            tok,
            device,
            recipient_x,
            recipient_ids,
            recipient_mask,
            recipient_targets,
            recipient_base_ppl,
            z_neutral.to(device),
            z_task.to(device),
            args,
            train_router_flag=True,
            calibrate=True,
        )
        donor_blocks[mode] = variant
        alignment_info = alignments[mode]
        task_cos = alignment_info["holdout"].get("task", {}).get("cosine_mean", 0.0)
        inverse_cos = alignment_info["inverse_holdout"].get("task", {}).get(
            "cosine_mean", 0.0
        )
        key = (
            float(variants[name]["task_acc"]),
            float(task_cos),
            float(inverse_cos),
        )
        if best_key is None or key > best_key:
            best_key = key
            best_mode = mode

    if best_mode is None:
        raise RuntimeError("no alignment mode was evaluated")
    if not args.skip_controls:
        control_specs: List[Tuple[str, str, Dict[str, torch.Tensor] | None, bool]] = [
            ("donor_no_router", "mlp", transports[best_mode].state_dict(), False),
            ("identity", "mlp", identity.state_dict(), True),
            ("random", "mlp", ExpertMLP(args.k_z, hidden=args.expert_hidden).state_dict(), True),
            ("zero", "zero", None, True),
        ]
        for name, kind, expert_state, train_router_flag in control_specs:
            variant = build_variant(base_state, config, kind, expert_state, device)
            recipient_ffn.block = variant
            variants[name] = variant_result(
                name,
                recipient_ffn,
                recipient_model,
                tok,
                device,
                recipient_x,
                recipient_ids,
                recipient_mask,
                recipient_targets,
                recipient_base_ppl,
                z_neutral.to(device),
                z_task.to(device),
                args,
                train_router_flag=train_router_flag,
                calibrate=train_router_flag,
            )

    torch.save(
        transports[best_mode].state_dict(),
        out_dir / "donor_expert_transported.pt",
    )
    torch.save(identity.state_dict(), out_dir / "donor_expert_untransported.pt")
    torch.save(alignment_objs[best_mode].to_dict(), out_dir / "alignment.pt")
    final_variant = donor_blocks[best_mode]
    alignment_summary = {
        "selected": best_mode,
        "all": alignments,
    }

    final_bundle = PortableMoEBundle.from_block(
        final_variant,
        host_fp=recipient_host_fp,
        layer_index=args.layer,
    )
    final_bundle.save(str(out_dir / "recipient_bundle"))

    summary = {
        "donor": donor_summary,
        "recipient": {
            "model": recipient_path,
            "host_fp": recipient_host_fp,
            "base_original_ppl": recipient_base_original_ppl,
            "base_original_task_acc": recipient_base_original_acc,
            "removed_ppl": recipient_removed_ppl,
            "distill_ppl": recipient_base_ppl,
            "distill_rel_mse": recipient_distill_loss,
            "base_task_acc": recipient_base_acc,
        },
        "alignment": alignment_summary,
        "variants": variants,
        "config": vars(args),
        "elapsed_s": time.time() - t0,
    }
    with open(out_dir / "summary.json", "w") as handle:
        json.dump(summary, handle, indent=2, default=str)
    print(f"\n=== cross-width donation summary ({time.time()-t0:.1f}s) ===", flush=True)
    print(json.dumps(summary, indent=2, default=str), flush=True)
    print(f"saved artifacts to {out_dir}", flush=True)


if __name__ == "__main__":
    main()