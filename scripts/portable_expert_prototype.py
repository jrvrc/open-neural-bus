"""Synthetic portability-regularized expert training.

Base hosts are trained jointly through one shared canonical readout.  A new task expert is then
trained in one of two ways:

* **multi-host:** the same expert module is mounted in both hosts and receives gradients from
  both host losses, so it is portable by construction.
* **donor-only:** the expert is trained only in the donor; the recipient router is fit afterward.
  This is the donation baseline.

Controls freeze a random or zero expert and train only the routers.

Usage:
    python scripts/portable_expert_prototype.py
    python scripts/portable_expert_prototype.py --quick
"""

from __future__ import annotations

import argparse
import copy
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

from onb.portable_interface import PortableMoELM
from onb.shared_readout import SharedReadout, attach_shared_readout, unique_parameters
from expert_donation_prototype import (
    build_dataset,
    build_rules,
    evaluate,
    repeat_add,
    train,
    unfreeze_last_expert,
)
from shared_readout_prototype import make_host, train_joint


def add_shared_expert(
    donor: PortableMoELM,
    recipient: PortableMoELM,
    init_bias: float = 8.0,
) -> None:
    donor.add_expert(init_bias=init_bias)
    recipient.add_expert(init_bias=init_bias)
    for donor_block, recipient_block in zip(donor.blocks, recipient.blocks):
        expert = donor_block.bank.experts[-1]
        recipient_block.bank.experts[-1] = expert
    with torch.no_grad():
        for model in (donor, recipient):
            for block in model.blocks:
                bias = block.router.proj.bias
                bias[-1] = bias[:-1].max() + init_bias


def _route_loss(
    probs: List[torch.Tensor],
    route_mask: torch.Tensor,
    n_experts: int,
) -> torch.Tensor:
    log_probs = torch.log(probs[-1][route_mask][:, -1, :].clamp_min(1e-8))
    target = torch.full(
        (int(route_mask.sum().item()),),
        n_experts - 1,
        dtype=torch.long,
        device=route_mask.device,
    )
    return F.nll_loss(log_probs, target)


def train_multi_host(
    donor: PortableMoELM,
    recipient: PortableMoELM,
    base_tokens: torch.Tensor,
    base_targets: torch.Tensor,
    add_tokens: torch.Tensor,
    add_targets: torch.Tensor,
    *,
    steps: int,
    add_repeat: int,
    route_weight: float,
    lr: float,
    train_expert: bool,
) -> float:
    for model in (donor, recipient):
        model.set_trainable(host_core=False, interface=False, router=False, experts=False)
        model.set_trainable(host_core=False, interface=False, router=True, experts=False)
    if train_expert:
        for block in donor.blocks:
            for param in block.bank.experts[-1].parameters():
                param.requires_grad_(True)
    params = [p for p in unique_parameters([donor, recipient]) if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    train_tokens, train_targets, route_mask = repeat_add(
        base_tokens, base_targets, add_tokens, add_targets, add_repeat
    )
    for model in (donor, recipient):
        model.train()
    last = float("nan")
    for _ in range(steps):
        optimizer.zero_grad()
        loss = train_tokens.new_zeros(())
        for model in (donor, recipient):
            logits, aux, probs = model(train_tokens)
            loss = loss + F.cross_entropy(logits[:, -1], train_targets)
            loss = loss + model.config.lb_coeff * aux
            loss = loss + route_weight * _route_loss(
                probs, route_mask, len(model.blocks[0].bank)
            )
        loss.backward()
        optimizer.step()
        last = float(loss.item())
    for model in (donor, recipient):
        model.eval()
    return last


def train_donor_only(
    donor: PortableMoELM,
    recipient: PortableMoELM,
    base_tokens: torch.Tensor,
    base_targets: torch.Tensor,
    add_tokens: torch.Tensor,
    add_targets: torch.Tensor,
    *,
    expert_steps: int,
    router_steps: int,
    add_repeat: int,
    route_weight: float,
    lr: float,
) -> None:
    donor.set_trainable(host_core=False, interface=False, router=False, experts=False)
    unfreeze_last_expert(donor)
    train(donor, add_tokens, add_targets, steps=expert_steps, lr=lr)
    donor.set_trainable(host_core=False, interface=False, router=True, experts=False)
    donor_tokens, donor_targets, donor_mask = repeat_add(
        base_tokens, base_targets, add_tokens, add_targets, add_repeat
    )
    train(
        donor,
        donor_tokens,
        donor_targets,
        steps=router_steps,
        lr=lr,
        route_mask=donor_mask,
        route_target=len(donor.blocks[0].bank) - 1,
        route_weight=route_weight,
    )
    recipient.set_trainable(host_core=False, interface=False, router=True, experts=False)
    recipient_tokens, recipient_targets, recipient_mask = repeat_add(
        base_tokens, base_targets, add_tokens, add_targets, add_repeat
    )
    train(
        recipient,
        recipient_tokens,
        recipient_targets,
        steps=router_steps,
        lr=lr,
        route_mask=recipient_mask,
        route_target=len(recipient.blocks[0].bank) - 1,
        route_weight=route_weight,
    )


def run_host_specific_multi(
    args: argparse.Namespace,
    base_tokens,
    base_targets,
    add_tokens,
    add_targets,
) -> Dict:
    donor = make_host(
        seed=args.seed,
        d_model=args.donor_width,
        n_experts=args.donor_experts,
        n_cues=args.n_cues,
        n_symbols=args.n_symbols,
        k_z=args.k_z,
        expert_hidden=args.expert_hidden,
        layers=args.layers,
    )
    recipient = make_host(
        seed=args.seed + 1,
        d_model=args.recipient_width,
        n_experts=1,
        n_cues=args.n_cues,
        n_symbols=args.n_symbols,
        k_z=args.k_z,
        expert_hidden=args.expert_hidden,
        layers=args.layers,
    )
    train(donor, base_tokens, base_targets, args.base_steps, args.lr)
    train(recipient, base_tokens, base_targets, args.base_steps, args.lr)
    before = evaluate(recipient, add_tokens, add_targets, args.n_cues)
    add_shared_expert(donor, recipient)
    loss = train_multi_host(
        donor,
        recipient,
        base_tokens,
        base_targets,
        add_tokens,
        add_targets,
        steps=args.expert_steps,
        add_repeat=args.add_repeat,
        route_weight=args.route_weight,
        lr=args.lr,
        train_expert=True,
    )
    return {
        "before": before,
        "donor": evaluate(donor, add_tokens, add_targets, args.n_cues),
        "recipient": evaluate(recipient, add_tokens, add_targets, args.n_cues),
        "loss": loss,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--task-seed", type=int, default=0)
    parser.add_argument("--n-cues", type=int, default=5)
    parser.add_argument("--n-symbols", type=int, default=8)
    parser.add_argument("--k-z", type=int, default=8)
    parser.add_argument("--d-shared", type=int, default=16)
    parser.add_argument("--expert-hidden", type=int, default=64)
    parser.add_argument("--donor-width", type=int, default=32)
    parser.add_argument("--recipient-width", type=int, default=48)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--donor-experts", type=int, default=4)
    parser.add_argument("--base-steps", type=int, default=1500)
    parser.add_argument("--align-weight", type=float, default=1.0)
    parser.add_argument("--expert-steps", type=int, default=1000)
    parser.add_argument("--router-steps", type=int, default=300)
    parser.add_argument("--add-repeat", type=int, default=8)
    parser.add_argument("--route-weight", type=float, default=5.0)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    if args.quick:
        args.base_steps = 600
        args.expert_steps = 500
        args.router_steps = 200
    return args


def main() -> None:
    args = parse_args()
    torch.set_num_threads(4)
    rules = build_rules(args.n_cues, args.n_symbols, seed=args.task_seed)
    rules[-1] = rules[0]
    base_tokens, base_targets = build_dataset(rules)
    add_rules = rules.clone()
    generator = torch.Generator().manual_seed(args.task_seed + 10_000)
    add_rules[-1] = torch.randperm(args.n_symbols, generator=generator)
    add_tokens, add_targets = build_dataset(add_rules)

    shared = SharedReadout(args.k_z, d_shared=args.d_shared)
    donor = make_host(
        seed=args.seed,
        d_model=args.donor_width,
        n_experts=args.donor_experts,
        n_cues=args.n_cues,
        n_symbols=args.n_symbols,
        k_z=args.k_z,
        expert_hidden=args.expert_hidden,
        layers=args.layers,
    )
    recipient = make_host(
        seed=args.seed + 1,
        d_model=args.recipient_width,
        n_experts=1,
        n_cues=args.n_cues,
        n_symbols=args.n_symbols,
        k_z=args.k_z,
        expert_hidden=args.expert_hidden,
        layers=args.layers,
    )
    attach_shared_readout([donor, recipient], shared)
    base_loss = train_joint(
        [donor, recipient],
        base_tokens,
        base_targets,
        args.base_steps,
        args.lr,
        args.align_weight,
    )
    donor_base = evaluate(donor, base_tokens, base_targets, args.n_cues)
    recipient_before = evaluate(recipient, add_tokens, add_targets, args.n_cues)

    rows: List[Tuple[str, Dict]] = [
        ("donor base (shared readout)", donor_base),
        ("recipient before donation", recipient_before),
    ]

    multi_donor, multi_recipient = copy.deepcopy((donor, recipient))
    add_shared_expert(multi_donor, multi_recipient)
    multi_loss = train_multi_host(
        multi_donor,
        multi_recipient,
        base_tokens,
        base_targets,
        add_tokens,
        add_targets,
        steps=args.expert_steps,
        add_repeat=args.add_repeat,
        route_weight=args.route_weight,
        lr=args.lr,
        train_expert=True,
    )
    rows.append(("multi-host expert (donor)", evaluate(multi_donor, add_tokens, add_targets, args.n_cues)))
    multi_recipient_metrics = evaluate(multi_recipient, add_tokens, add_targets, args.n_cues)
    rows.append(("multi-host expert (recipient)", multi_recipient_metrics))

    donor_only_donor, donor_only_recipient = copy.deepcopy((donor, recipient))
    add_shared_expert(donor_only_donor, donor_only_recipient)
    train_donor_only(
        donor_only_donor,
        donor_only_recipient,
        base_tokens,
        base_targets,
        add_tokens,
        add_targets,
        expert_steps=args.expert_steps,
        router_steps=args.router_steps,
        add_repeat=args.add_repeat,
        route_weight=args.route_weight,
        lr=args.lr,
    )
    rows.append(("donor-only expert (donor)", evaluate(donor_only_donor, add_tokens, add_targets, args.n_cues)))
    donor_only_metrics = evaluate(donor_only_recipient, add_tokens, add_targets, args.n_cues)
    rows.append(("donor-only expert (recipient)", donor_only_metrics))

    random_donor, random_recipient = copy.deepcopy((donor, recipient))
    add_shared_expert(random_donor, random_recipient)
    train_multi_host(
        random_donor,
        random_recipient,
        base_tokens,
        base_targets,
        add_tokens,
        add_targets,
        steps=args.expert_steps,
        add_repeat=args.add_repeat,
        route_weight=args.route_weight,
        lr=args.lr,
        train_expert=False,
    )
    rows.append(("random expert (recipient)", evaluate(random_recipient, add_tokens, add_targets, args.n_cues)))

    zero_donor, zero_recipient = copy.deepcopy((donor, recipient))
    add_shared_expert(zero_donor, zero_recipient)
    with torch.no_grad():
        for block in zero_donor.blocks:
            for param in block.bank.experts[-1].parameters():
                param.zero_()
    train_multi_host(
        zero_donor,
        zero_recipient,
        base_tokens,
        base_targets,
        add_tokens,
        add_targets,
        steps=args.expert_steps,
        add_repeat=args.add_repeat,
        route_weight=args.route_weight,
        lr=args.lr,
        train_expert=False,
    )
    rows.append(("zero expert (recipient)", evaluate(zero_recipient, add_tokens, add_targets, args.n_cues)))

    host_multi = run_host_specific_multi(
        args, base_tokens, base_targets, add_tokens, add_targets
    )

    print("\n=== Portable-regularized expert training (synthetic) ===\n")
    print(
        f"donor d_model={args.donor_width} -> recipient d_model={args.recipient_width}; "
        f"k_z={args.k_z}, d_shared={args.d_shared}, "
        f"experts={args.donor_experts}->{args.donor_experts + 1}/{1 + 1}"
    )
    print(f"base loss={base_loss:.4f}, multi-host expert loss={multi_loss:.4f}")
    header = f"{'run':45s} {'old':>7s} {'new':>7s} {'all':>7s}"
    print(header)
    print("-" * len(header))
    for name, metrics in rows:
        print(
            f"{name:45s} {metrics['old_acc'] * 100:6.1f}% "
            f"{metrics['new_acc'] * 100:6.1f}% {metrics['acc'] * 100:6.1f}%"
        )

    print("\nEffect:")
    print(
        f"  recipient new-cue: {recipient_before['new_acc'] * 100:.1f}% -> "
        f"multi-host {multi_recipient_metrics['new_acc'] * 100:.1f}% | "
        f"donor-only {donor_only_metrics['new_acc'] * 100:.1f}%"
    )
    print(
        f"  recipient old-cue: {recipient_before['old_acc'] * 100:.1f}% -> "
        f"multi-host {multi_recipient_metrics['old_acc'] * 100:.1f}% | "
        f"donor-only {donor_only_metrics['old_acc'] * 100:.1f}%"
    )
    print(
        f"  host-specific (no shared readout) new-cue: "
        f"{host_multi['before']['new_acc'] * 100:.1f}% -> "
        f"{host_multi['recipient']['new_acc'] * 100:.1f}% | "
        f"old-cue {host_multi['recipient']['old_acc'] * 100:.1f}% | "
        f"loss={host_multi['loss']:.4f}"
    )


if __name__ == "__main__":
    main()