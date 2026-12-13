"""Train one portable expert through both hosts (Qwen2.5-1.5B -> 0.5B).

Protocol:
  1. Distill a portable base FFN for the donor (1.5B) and recipient (0.5B).
  2. Add ONE shared expert module to both banks.
  3. Train that expert plus both routers with task CE through both hosts.
  4. Compare against donor-only training, a random expert, and a zero expert.

The expert remains a single ``z -> z`` artifact; each host keeps its own interface/decoder. This is
the portability-regularized route: no post-hoc transport and no recipient-side distillation.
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

from onb.portable_bundle import (
    PortableFFN,
    PortableMoEBundle,
    calibrate_router,
    host_fingerprint,
)
from onb.portable_interface import PortableMoEBlock
from kaggle_cross_width_donation import load_host, make_portable_ffn, task_last_z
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
    parser.add_argument("--distill-steps", type=int, default=3000)
    parser.add_argument("--expert-steps", type=int, default=1200)
    parser.add_argument("--router-steps", type=int, default=300)
    parser.add_argument("--lr-distill", type=float, default=1e-3)
    parser.add_argument("--lr-expert", type=float, default=1e-3)
    parser.add_argument("--lr-router", type=float, default=3e-3)
    parser.add_argument("--route-weight", type=float, default=5.0)
    parser.add_argument("--neutral-route-weight", type=float, default=5.0)
    parser.add_argument("--anchor-weight", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", default="/kaggle/working/onb-portable-expert")
    parser.add_argument("--skip-controls", action="store_true")
    parser.add_argument("--no-calibrate-router", action="store_true")
    return parser.parse_args()


def clone_block(
    state: Dict[str, torch.Tensor],
    config: Dict[str, int],
    device: torch.device,
) -> PortableMoEBlock:
    block = PortableMoEBlock(
        d_host=config["d_host"],
        k_z=config["k_z"],
        n_experts=1,
        expert_hidden=config["expert_hidden"],
        hard_routing=True,
    )
    block.load_state_dict(state, strict=True)
    block.to(device)
    block.eval()
    for param in block.parameters():
        param.requires_grad_(False)
    return block


def add_shared_expert(
    donor: PortableMoEBlock,
    recipient: PortableMoEBlock,
    init_bias: float = 8.0,
) -> torch.nn.Module:
    donor.add_expert(init_bias=init_bias)
    recipient.add_expert(init_bias=init_bias)
    expert = donor.bank.experts[-1]
    recipient.bank.experts[-1] = expert
    with torch.no_grad():
        for block in (donor, recipient):
            bias = block.router.proj.bias
            bias[-1] = bias[:-1].max() + init_bias
    return expert


def set_router_expert(
    donor: PortableMoEBlock,
    recipient: PortableMoEBlock,
    train_expert: bool,
) -> None:
    for block in (donor, recipient):
        for param in block.parameters():
            param.requires_grad_(False)
        for param in block.router.parameters():
            param.requires_grad_(True)
    if train_expert:
        for param in donor.bank.experts[-1].parameters():
            param.requires_grad_(True)


def unique_trainable(donor: PortableMoEBlock, recipient: PortableMoEBlock):
    seen = {}
    for block in (donor, recipient):
        for param in block.parameters():
            if param.requires_grad:
                seen[id(param)] = param
    return list(seen.values())


def route_losses(
    block: PortableMoEBlock,
    z_task: torch.Tensor,
    z_neutral: torch.Tensor,
    route_weight: float,
    neutral_weight: float,
) -> torch.Tensor:
    task_target = torch.ones(z_task.shape[0], dtype=torch.long, device=z_task.device)
    neutral_target = torch.zeros(
        z_neutral.shape[0], dtype=torch.long, device=z_neutral.device
    )
    return (
        route_weight * F.cross_entropy(block.router(z_task), task_target)
        + neutral_weight * F.cross_entropy(block.router(z_neutral), neutral_target)
    )


def train_multi_host(
    donor_model,
    recipient_model,
    donor_block: PortableMoEBlock,
    recipient_block: PortableMoEBlock,
    donor_ids,
    donor_mask,
    donor_targets,
    recipient_ids,
    recipient_mask,
    recipient_targets,
    donor_ffn: PortableFFN,
    recipient_ffn: PortableFFN,
    donor_x: torch.Tensor,
    donor_y: torch.Tensor,
    recipient_x: torch.Tensor,
    recipient_y: torch.Tensor,
    z_task_donor,
    z_task_recipient,
    z_neutral_donor,
    z_neutral_recipient,
    steps: int,
    lr: float,
    route_weight: float,
    neutral_weight: float,
    anchor_weight: float,
    train_expert: bool,
) -> float:
    set_router_expert(donor_block, recipient_block, train_expert=train_expert)
    optimizer = torch.optim.AdamW(
        unique_trainable(donor_block, recipient_block),
        lr=lr,
        weight_decay=1e-4,
    )
    donor_scale = float(donor_y.var().item()) + 1e-6
    recipient_scale = float(recipient_y.var().item()) + 1e-6
    last = float("nan")
    for _ in range(steps):
        optimizer.zero_grad()
        donor_logits = donor_model(input_ids=donor_ids, attention_mask=donor_mask).logits[:, -1]
        recipient_logits = recipient_model(
            input_ids=recipient_ids, attention_mask=recipient_mask
        ).logits[:, -1]
        loss = F.cross_entropy(donor_logits, donor_targets)
        loss = loss + F.cross_entropy(recipient_logits, recipient_targets)
        loss = loss + route_losses(
            donor_block, z_task_donor, z_neutral_donor, route_weight, neutral_weight
        )
        loss = loss + route_losses(
            recipient_block,
            z_task_recipient,
            z_neutral_recipient,
            route_weight,
            neutral_weight,
        )
        neutral_anchor = (
            F.mse_loss(donor_ffn(donor_x), donor_y) / donor_scale
            + F.mse_loss(recipient_ffn(recipient_x), recipient_y) / recipient_scale
        )
        loss = loss + anchor_weight * neutral_anchor
        loss.backward()
        optimizer.step()
        last = float(loss.item())
    for block in (donor_block, recipient_block):
        block.eval()
    return last


def train_donor_only(
    donor_model,
    recipient_model,
    donor_block: PortableMoEBlock,
    recipient_block: PortableMoEBlock,
    donor_ids,
    donor_mask,
    donor_targets,
    recipient_ids,
    recipient_mask,
    recipient_targets,
    donor_ffn: PortableFFN,
    recipient_ffn: PortableFFN,
    donor_x: torch.Tensor,
    donor_y: torch.Tensor,
    recipient_x: torch.Tensor,
    recipient_y: torch.Tensor,
    z_task_donor,
    z_task_recipient,
    z_neutral_donor,
    z_neutral_recipient,
    expert_steps: int,
    router_steps: int,
    lr_expert: float,
    lr_router: float,
    route_weight: float,
    neutral_weight: float,
    anchor_weight: float,
) -> float:
    donor_scale = float(donor_y.var().item()) + 1e-6
    recipient_scale = float(recipient_y.var().item()) + 1e-6
    for block in (donor_block, recipient_block):
        for param in block.parameters():
            param.requires_grad_(False)
    for param in donor_block.bank.experts[-1].parameters():
        param.requires_grad_(True)
    for param in donor_block.router.parameters():
        param.requires_grad_(True)
    optimizer = torch.optim.AdamW(
        [p for p in donor_block.parameters() if p.requires_grad],
        lr=lr_expert,
        weight_decay=1e-4,
    )
    last = float("nan")
    for _ in range(expert_steps):
        optimizer.zero_grad()
        logits = donor_model(input_ids=donor_ids, attention_mask=donor_mask).logits[:, -1]
        loss = F.cross_entropy(logits, donor_targets)
        loss = loss + route_losses(
            donor_block, z_task_donor, z_neutral_donor, route_weight, neutral_weight
        )
        loss = loss + anchor_weight * F.mse_loss(donor_ffn(donor_x), donor_y) / donor_scale
        loss.backward()
        optimizer.step()
        last = float(loss.item())
    for param in donor_block.parameters():
        param.requires_grad_(False)
    for param in recipient_block.router.parameters():
        param.requires_grad_(True)
    optimizer = torch.optim.AdamW(
        recipient_block.router.parameters(),
        lr=lr_router,
        weight_decay=1e-4,
    )
    for _ in range(router_steps):
        optimizer.zero_grad()
        logits = recipient_model(
            input_ids=recipient_ids, attention_mask=recipient_mask
        ).logits[:, -1]
        loss = F.cross_entropy(logits, recipient_targets)
        loss = loss + route_losses(
            recipient_block,
            z_task_recipient,
            z_neutral_recipient,
            route_weight,
            neutral_weight,
        )
        loss = (
            loss
            + anchor_weight
            * F.mse_loss(recipient_ffn(recipient_x), recipient_y)
            / recipient_scale
        )
        loss.backward()
        optimizer.step()
        last = float(loss.item())
    for block in (donor_block, recipient_block):
        block.eval()
    return last


@torch.no_grad()
def routing_stats(
    block: PortableMoEBlock,
    z_task: torch.Tensor,
    z_neutral: torch.Tensor,
) -> Dict[str, float]:
    task = block.router(z_task).argmax(dim=-1)
    neutral = block.router(z_neutral).argmax(dim=-1)
    return {
        "task_expert1": float((task == 1).float().mean().item()),
        "neutral_expert0": float((neutral == 0).float().mean().item()),
        "neutral_expert1": float((neutral == 1).float().mean().item()),
    }


def run_variant(
    name: str,
    kind: str,
    donor_model,
    recipient_model,
    donor_block: PortableMoEBlock,
    recipient_block: PortableMoEBlock,
    base_recipient_ppl: float,
    donor_ids,
    donor_mask,
    donor_targets,
    recipient_ids,
    recipient_mask,
    recipient_targets,
    donor_ffn: PortableFFN,
    recipient_ffn: PortableFFN,
    donor_x: torch.Tensor,
    donor_y: torch.Tensor,
    recipient_x: torch.Tensor,
    recipient_y: torch.Tensor,
    tok_recipient,
    device: torch.device,
    z_task_donor,
    z_task_recipient,
    z_neutral_donor,
    z_neutral_recipient,
    args: argparse.Namespace,
    train_mode: str,
) -> Dict:
    add_shared_expert(donor_block, recipient_block)
    if kind == "zero":
        with torch.no_grad():
            for param in donor_block.bank.experts[-1].parameters():
                param.zero_()
    if train_mode == "multi":
        loss = train_multi_host(
            donor_model,
            recipient_model,
            donor_block,
            recipient_block,
            donor_ids,
            donor_mask,
            donor_targets,
            recipient_ids,
            recipient_mask,
            recipient_targets,
            donor_ffn,
            recipient_ffn,
            donor_x,
            donor_y,
            recipient_x,
            recipient_y,
            z_task_donor,
            z_task_recipient,
            z_neutral_donor,
            z_neutral_recipient,
            args.expert_steps if kind == "donor" else args.router_steps,
            args.lr_expert,
            args.route_weight,
            args.neutral_route_weight,
            args.anchor_weight,
            train_expert=kind == "donor",
        )
    elif train_mode == "donor_only":
        loss = train_donor_only(
            donor_model,
            recipient_model,
            donor_block,
            recipient_block,
            donor_ids,
            donor_mask,
            donor_targets,
            recipient_ids,
            recipient_mask,
            recipient_targets,
            donor_ffn,
            recipient_ffn,
            donor_x,
            donor_y,
            recipient_x,
            recipient_y,
            z_task_donor,
            z_task_recipient,
            z_neutral_donor,
            z_neutral_recipient,
            args.expert_steps,
            args.router_steps,
            args.lr_expert,
            args.lr_router,
            args.route_weight,
            args.neutral_route_weight,
            args.anchor_weight,
        )
    else:
        raise ValueError(f"unknown train mode {train_mode!r}")

    calibration = {}
    if not args.no_calibrate_router:
        calibration["donor"] = calibrate_router(
            donor_block, z_neutral_donor, z_task_donor, task_expert=1
        )
        calibration["recipient"] = calibrate_router(
            recipient_block, z_neutral_recipient, z_task_recipient, task_expert=1
        )
    donor_acc = recall(donor_model, donor_ids, donor_mask, donor_targets)
    recipient_acc = recall(recipient_model, recipient_ids, recipient_mask, recipient_targets)
    recipient_ppl = measure_ppl(recipient_model, tok_recipient, device)
    result = {
        "loss": loss,
        "donor_task_acc": donor_acc,
        "recipient_task_acc": recipient_acc,
        "recipient_ppl": recipient_ppl,
        "recipient_ppl_drift_pct": abs(recipient_ppl - base_recipient_ppl)
        / base_recipient_ppl
        * 100.0,
        "calibration": calibration,
        "routing": routing_stats(
            recipient_block, z_task_recipient, z_neutral_recipient
        ),
    }
    print(
        f"{name}: donor task={donor_acc*100:.1f}% recipient task={recipient_acc*100:.1f}% "
        f"PPL={recipient_ppl:.2f} ({result['recipient_ppl_drift_pct']:.2f}%)",
        flush=True,
    )
    return result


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

    tok_donor, donor_model = load_host(donor_path, device)
    facts_a, facts_b = build_tasks(tok_donor, 0)
    facts = facts_a + facts_b
    donor_ids, donor_mask, donor_targets = encode_facts(tok_donor, facts, device)
    donor_base_ppl = measure_ppl(donor_model, tok_donor, device)
    donor_base_acc = recall(donor_model, donor_ids, donor_mask, donor_targets)
    donor_layer = donor_model.model.layers[args.layer]
    donor_x, donor_y = capture_teacher(donor_model, tok_donor, donor_layer, device)
    donor_block, donor_ffn = make_portable_ffn(
        donor_model, args.layer, args.k_z, args.expert_hidden, device
    )
    donor_removed_ppl = measure_ppl(donor_model, tok_donor, device)
    donor_distill_loss = distill(
        donor_ffn, donor_x, donor_y, args.distill_steps, args.lr_distill, device
    )
    donor_distill_ppl = measure_ppl(donor_model, tok_donor, device)
    print(
        f"donor base={donor_base_ppl:.2f} removed={donor_removed_ppl:.2f} "
        f"distilled={donor_distill_ppl:.2f} relMSE={donor_distill_loss:.4f}",
        flush=True,
    )

    tok_recipient, recipient_model = load_host(recipient_path, device)
    recipient_ids, recipient_mask, recipient_targets = encode_facts(
        tok_recipient, facts, device
    )
    recipient_base_original_ppl = measure_ppl(recipient_model, tok_recipient, device)
    recipient_base_original_acc = recall(
        recipient_model, recipient_ids, recipient_mask, recipient_targets
    )
    recipient_layer = recipient_model.model.layers[args.layer]
    recipient_x, recipient_y = capture_teacher(
        recipient_model, tok_recipient, recipient_layer, device
    )
    recipient_block, recipient_ffn = make_portable_ffn(
        recipient_model, args.layer, args.k_z, args.expert_hidden, device
    )
    recipient_removed_ppl = measure_ppl(recipient_model, tok_recipient, device)
    recipient_distill_loss = distill(
        recipient_ffn,
        recipient_x,
        recipient_y,
        args.distill_steps,
        args.lr_distill,
        device,
    )
    recipient_base_ppl = measure_ppl(recipient_model, tok_recipient, device)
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

    z_neutral_donor = donor_block.interface.encode(donor_x).detach()
    z_neutral_recipient = recipient_block.interface.encode(recipient_x).detach()
    z_task_donor = task_last_z(donor_ffn, donor_model, donor_ids, donor_mask).detach()
    z_task_recipient = task_last_z(
        recipient_ffn, recipient_model, recipient_ids, recipient_mask
    ).detach()

    donor_base_state = {
        key: value.detach().cpu().clone()
        for key, value in donor_block.state_dict().items()
    }
    recipient_base_state = {
        key: value.detach().cpu().clone()
        for key, value in recipient_block.state_dict().items()
    }
    donor_config = {
        "d_host": donor_model.config.hidden_size,
        "k_z": args.k_z,
        "expert_hidden": args.expert_hidden,
    }
    recipient_config = {
        "d_host": recipient_model.config.hidden_size,
        "k_z": args.k_z,
        "expert_hidden": args.expert_hidden,
    }

    specs: List[Tuple[str, str, str]] = [
        ("multi_host", "donor", "multi"),
        ("donor_only", "donor", "donor_only"),
        ("random", "random", "multi"),
        ("zero", "zero", "multi"),
    ]
    if args.skip_controls:
        specs = specs[:1]
    variants: Dict[str, Dict] = {}
    final_donor_block = None
    final_recipient_block = None
    for name, kind, mode in specs:
        donor_variant = clone_block(donor_base_state, donor_config, device)
        recipient_variant = clone_block(
            recipient_base_state, recipient_config, device
        )
        donor_ffn.block = donor_variant
        recipient_ffn.block = recipient_variant
        variants[name] = run_variant(
            name,
            kind,
            donor_model,
            recipient_model,
            donor_variant,
            recipient_variant,
            recipient_base_ppl,
            donor_ids,
            donor_mask,
            donor_targets,
            recipient_ids,
            recipient_mask,
            recipient_targets,
            donor_ffn,
            recipient_ffn,
            donor_x,
            donor_y,
            recipient_x,
            recipient_y,
            tok_recipient,
            device,
            z_task_donor,
            z_task_recipient,
            z_neutral_donor,
            z_neutral_recipient,
            args,
            train_mode=mode,
        )
        if name == "multi_host":
            final_donor_block = donor_variant
            final_recipient_block = recipient_variant

    if final_recipient_block is None:
        raise RuntimeError("multi-host variant was not evaluated")
    expert = final_donor_block.bank.experts[-1]
    torch.save(expert.state_dict(), out_dir / "portable_expert.pt")
    bundle = PortableMoEBundle.from_block(
        final_recipient_block,
        host_fp=recipient_host_fp,
        layer_index=args.layer,
    )
    bundle.save(str(out_dir / "recipient_bundle"))

    summary = {
        "donor": {
            "model": donor_path,
            "base_ppl": donor_base_ppl,
            "removed_ppl": donor_removed_ppl,
            "distill_ppl": donor_distill_ppl,
            "distill_rel_mse": donor_distill_loss,
            "base_task_acc": donor_base_acc,
        },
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
        "variants": variants,
        "config": vars(args),
        "elapsed_s": time.time() - t0,
    }
    with open(out_dir / "summary.json", "w") as handle:
        json.dump(summary, handle, indent=2, default=str)
    print(f"\n=== portable expert summary ({time.time()-t0:.1f}s) ===", flush=True)
    print(json.dumps(summary, indent=2, default=str), flush=True)
    print(f"saved artifacts to {out_dir}", flush=True)


if __name__ == "__main__":
    main()