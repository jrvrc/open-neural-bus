"""Synthetic demonstration of expert donation into a smaller MoE.

This is the M4.0/M4.1 mechanism check for ``v0.5.0``:

* a **donor** is a larger portable MoE (four experts);
* a **recipient** is a smaller portable MoE (one expert) built from the donor's host core and
  canonical interface, so the two share one expert space ``z``;
* the recipient never sees the donation task while training its base expert;
* the donor learns a new task expert; that expert is copied into the recipient;
* only the recipient router is refitted; host, interface, and all experts stay frozen.

The frozen interface/experts make the controls causal: a random or zero expert cannot solve the
new rule by adapting the interface.  This deliberately isolates expert-bank scaling.  Cross-width
transport (different ``d_model`` / depth) needs an alignment or functional-distillation step and is
the next M4.2 experiment, not this one.

Task: a modular permutation LM.  Each sequence is ``[BOS, cue, symbol]`` and the target is
``rule[cue][symbol]``.  The last cue is an expansion slot: during base training it aliases cue 0,
then it is switched to a fresh unseen rule for the donation test.

Usage:
    python scripts/expert_donation_prototype.py
    python scripts/expert_donation_prototype.py --quick
"""

from __future__ import annotations

import argparse
import copy
import math
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

from onb.portable_interface import HostConfig, PortableMoELM


BOS = 0


def build_rules(n_cues: int, n_symbols: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.stack(
        [torch.randperm(n_symbols, generator=generator) for _ in range(n_cues)]
    )


def build_dataset(rules: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    n_cues, n_symbols = rules.shape
    count = n_cues * n_symbols
    cue_index = torch.arange(count) // n_symbols
    symbol_index = torch.arange(count) % n_symbols
    tokens = torch.stack(
        [
            torch.full((count,), BOS),
            cue_index + 1,
            symbol_index + 1 + n_cues,
        ],
        dim=1,
    )
    targets = 1 + n_cues + rules[cue_index, symbol_index]
    return tokens, targets


def make_model(
    *,
    seed: int,
    n_cues: int,
    n_symbols: int,
    n_experts: int,
    layers: int,
    d_model: int,
    n_heads: int,
    n_kv_heads: int,
    k_z: int,
    expert_hidden: int,
) -> PortableMoELM:
    torch.manual_seed(seed)
    return PortableMoELM(
        HostConfig(
            vocab_size=1 + n_cues + n_symbols,
            d_model=d_model,
            n_layers=layers,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            k_z=k_z,
            n_experts=n_experts,
            max_len=3,
            pos="learned",
            attention="mha",
            expert_hidden=expert_hidden,
            lb_coeff=0.02,
            final_readout="delta",
            hard_routing=True,
        )
    )


def train(
    model: PortableMoELM,
    tokens: torch.Tensor,
    targets: torch.Tensor,
    steps: int,
    lr: float,
    *,
    route_mask: torch.Tensor | None = None,
    route_target: int | None = None,
    route_weight: float = 0.0,
) -> float:
    params = model.trainable_parameters()
    if not params or steps <= 0:
        return float("nan")
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    model.train()
    last = float("nan")
    for _ in range(steps):
        optimizer.zero_grad()
        logits, aux_loss, probs = model(tokens)
        loss = F.cross_entropy(logits[:, -1], targets)
        if route_mask is not None and route_target is not None and route_weight > 0:
            task_log_probs = torch.log(probs[-1][route_mask][:, -1, :].clamp_min(1e-8))
            route_loss = F.nll_loss(
                task_log_probs,
                torch.full(
                    (int(route_mask.sum().item()),),
                    int(route_target),
                    dtype=torch.long,
                    device=tokens.device,
                ),
            )
            loss = loss + route_weight * route_loss
        (loss + model.config.lb_coeff * aux_loss).backward()
        optimizer.step()
        last = float(loss.item())
    model.eval()
    return last


def repeat_add(
    base_tokens: torch.Tensor,
    base_targets: torch.Tensor,
    add_tokens: torch.Tensor,
    add_targets: torch.Tensor,
    repeat: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    tokens = torch.cat([base_tokens, add_tokens.repeat(repeat, 1)], dim=0)
    targets = torch.cat([base_targets, add_targets.repeat(repeat)], dim=0)
    mask = torch.cat(
        [
            torch.zeros(len(base_tokens), dtype=torch.bool),
            torch.ones(len(add_tokens) * repeat, dtype=torch.bool),
        ]
    )
    return tokens, targets, mask


@torch.no_grad()
def evaluate(model: PortableMoELM, tokens: torch.Tensor, targets: torch.Tensor, n_cues: int) -> Dict:
    model.eval()
    logits, _, _ = model(tokens)
    ce = float(F.cross_entropy(logits[:, -1], targets).item())
    correct = logits[:, -1].argmax(dim=-1) == targets
    cue_index = tokens[:, 1] - 1
    per_cue = [
        float(correct[cue_index == cue].float().mean().item())
        if bool((cue_index == cue).any())
        else float("nan")
        for cue in range(n_cues)
    ]
    return {
        "loss": ce,
        "ppl": math.exp(min(ce, 20.0)),
        "acc": float(correct.float().mean().item()),
        "old_acc": float(correct[cue_index < n_cues - 1].float().mean().item()),
        "new_acc": float(correct[cue_index == n_cues - 1].float().mean().item()),
        "per_cue": per_cue,
    }


def unfreeze_last_expert(model: PortableMoELM) -> None:
    for block in model.blocks:
        for param in block.bank.experts[-1].parameters():
            param.requires_grad_(True)


@torch.no_grad()
def copy_last_expert(dst: PortableMoELM, src: PortableMoELM) -> None:
    for dst_block, src_block in zip(dst.blocks, src.blocks):
        dst_block.bank.experts[-1].load_state_dict(
            src_block.bank.experts[-1].state_dict()
        )


@torch.no_grad()
def zero_last_expert(model: PortableMoELM) -> None:
    for block in model.blocks:
        for param in block.bank.experts[-1].parameters():
            param.zero_()


@torch.no_grad()
def make_smaller_recipient(donor: PortableMoELM) -> PortableMoELM:
    """Prune the donor to one expert while keeping its host core and canonical interface."""
    recipient = PortableMoELM(
        HostConfig(
            vocab_size=donor.config.vocab_size,
            d_model=donor.config.d_model,
            n_layers=donor.config.n_layers,
            n_heads=donor.config.n_heads,
            n_kv_heads=donor.config.n_kv_heads,
            k_z=donor.config.k_z,
            n_experts=1,
            max_len=donor.config.max_len,
            pos=donor.config.pos,
            attention=donor.config.attention,
            temperature=donor.config.temperature,
            expert_hidden=donor.config.expert_hidden,
            lb_coeff=donor.config.lb_coeff,
            final_readout=donor.config.final_readout,
            hard_routing=donor.config.hard_routing,
        )
    )
    recipient.copy_host_core_from(donor)
    recipient.copy_interfaces_from(donor)
    with torch.no_grad():
        for dst_block, src_block in zip(recipient.blocks, donor.blocks):
            dst_block.bank.experts[0].load_state_dict(
                src_block.bank.experts[0].state_dict()
            )
            dst_block.router.proj.weight.copy_(src_block.router.proj.weight[:1])
            dst_block.router.proj.bias.copy_(src_block.router.proj.bias[:1])
    return recipient


def train_donor_task_expert(
    donor: PortableMoELM,
    base_tokens: torch.Tensor,
    base_targets: torch.Tensor,
    add_tokens: torch.Tensor,
    add_targets: torch.Tensor,
    *,
    expert_steps: int,
    rebalance_steps: int,
    add_repeat: int,
    route_weight: float,
    lr: float,
) -> None:
    """Add and train one task expert with the host + interface + old experts frozen."""
    donor.add_expert(init_bias=8.0)
    donor.set_trainable(host_core=False, interface=False, router=False, experts=False)
    unfreeze_last_expert(donor)
    train(donor, add_tokens, add_targets, steps=expert_steps, lr=lr)

    # Keep the existing behaviors: router-only calibration on both old and new data.
    donor.set_trainable(host_core=False, interface=False, router=True, experts=False)
    train_tokens, train_targets, route_mask = repeat_add(
        base_tokens, base_targets, add_tokens, add_targets, add_repeat
    )
    train(
        donor,
        train_tokens,
        train_targets,
        steps=rebalance_steps,
        lr=lr,
        route_mask=route_mask,
        route_target=len(donor.blocks[0].bank) - 1,
        route_weight=route_weight,
    )


def add_donated_expert(
    recipient: PortableMoELM,
    donor: PortableMoELM,
    base_tokens: torch.Tensor,
    base_targets: torch.Tensor,
    add_tokens: torch.Tensor,
    add_targets: torch.Tensor,
    *,
    steps: int,
    add_repeat: int,
    route_weight: float,
    lr: float,
) -> PortableMoELM:
    model = copy.deepcopy(recipient)
    model.add_expert(init_bias=0.0)
    copy_last_expert(model, donor)
    model.set_trainable(host_core=False, interface=False, router=True, experts=False)
    train_tokens, train_targets, route_mask = repeat_add(
        base_tokens, base_targets, add_tokens, add_targets, add_repeat
    )
    train(
        model,
        train_tokens,
        train_targets,
        steps=steps,
        lr=lr,
        route_mask=route_mask,
        route_target=len(model.blocks[0].bank) - 1,
        route_weight=route_weight,
    )
    return model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--task-seed", type=int, default=0)
    parser.add_argument("--n-cues", type=int, default=9)
    parser.add_argument("--n-symbols", type=int, default=32)
    parser.add_argument("--k-z", type=int, default=16)
    parser.add_argument("--expert-hidden", type=int, default=96)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--donor-experts", type=int, default=4)
    parser.add_argument("--donor-steps", type=int, default=900)
    parser.add_argument("--recipient-steps", type=int, default=700)
    parser.add_argument("--expert-steps", type=int, default=500)
    parser.add_argument("--rebalance-steps", type=int, default=150)
    parser.add_argument("--donate-steps", type=int, default=300)
    parser.add_argument("--add-repeat", type=int, default=8)
    parser.add_argument("--route-weight", type=float, default=5.0)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    if args.quick:
        args.donor_steps = args.recipient_steps = 250
        args.expert_steps = 300
        args.rebalance_steps = 100
        args.donate_steps = 150
    return args


def run(args: argparse.Namespace) -> List[Dict]:
    n_cues = args.n_cues
    base_rules = build_rules(n_cues, args.n_symbols, seed=args.task_seed)
    base_rules[-1] = base_rules[0]
    base_tokens, base_targets = build_dataset(base_rules)

    add_rules = base_rules.clone()
    generator = torch.Generator().manual_seed(args.task_seed + 10_000)
    add_rules[-1] = torch.randperm(args.n_symbols, generator=generator)
    add_tokens, add_targets = build_dataset(add_rules)

    donor = make_model(
        seed=args.seed,
        n_cues=n_cues,
        n_symbols=args.n_symbols,
        n_experts=args.donor_experts,
        layers=args.layers,
        d_model=args.d_model,
        n_heads=4,
        n_kv_heads=2,
        k_z=args.k_z,
        expert_hidden=args.expert_hidden,
    )
    train(donor, base_tokens, base_targets, args.donor_steps, args.lr)
    donor_base = evaluate(donor, base_tokens, base_targets, n_cues)

    recipient = make_smaller_recipient(donor)
    recipient.set_trainable(host_core=False, interface=False, router=True, experts=True)
    train(recipient, base_tokens, base_targets, args.recipient_steps, args.lr)
    recipient_before = evaluate(recipient, add_tokens, add_targets, n_cues)

    train_donor_task_expert(
        donor,
        base_tokens,
        base_targets,
        add_tokens,
        add_targets,
        expert_steps=args.expert_steps,
        rebalance_steps=args.rebalance_steps,
        add_repeat=args.add_repeat,
        route_weight=args.route_weight,
        lr=args.lr,
    )
    donor_add = evaluate(donor, add_tokens, add_targets, n_cues)

    donated = add_donated_expert(
        recipient,
        donor,
        base_tokens,
        base_targets,
        add_tokens,
        add_targets,
        steps=args.donate_steps,
        add_repeat=args.add_repeat,
        route_weight=args.route_weight,
        lr=args.lr,
    )
    donated_metrics = evaluate(donated, add_tokens, add_targets, n_cues)

    random_control = copy.deepcopy(recipient)
    random_control.add_expert(init_bias=0.0)
    random_control.set_trainable(host_core=False, interface=False, router=True, experts=False)
    train_tokens, train_targets, route_mask = repeat_add(
        base_tokens, base_targets, add_tokens, add_targets, args.add_repeat
    )
    train(
        random_control,
        train_tokens,
        train_targets,
        steps=args.donate_steps,
        lr=args.lr,
        route_mask=route_mask,
        route_target=1,
        route_weight=args.route_weight,
    )
    random_metrics = evaluate(random_control, add_tokens, add_targets, n_cues)

    zero_control = copy.deepcopy(recipient)
    zero_control.add_expert(init_bias=0.0)
    zero_last_expert(zero_control)
    zero_control.set_trainable(host_core=False, interface=False, router=True, experts=False)
    train(
        zero_control,
        train_tokens,
        train_targets,
        steps=args.donate_steps,
        lr=args.lr,
        route_mask=route_mask,
        route_target=1,
        route_weight=args.route_weight,
    )
    zero_metrics = evaluate(zero_control, add_tokens, add_targets, n_cues)

    donor_without_router = copy.deepcopy(recipient)
    donor_without_router.add_expert(init_bias=0.0)
    copy_last_expert(donor_without_router, donor)
    no_router_metrics = evaluate(donor_without_router, add_tokens, add_targets, n_cues)

    rows = [
        ("donor base (4 experts)", donor_base),
        ("donor + task expert (5 experts)", donor_add),
        ("recipient before donation (1 expert)", recipient_before),
        ("recipient + donor expert, no router fit", no_router_metrics),
        ("recipient + donor expert + router fit", donated_metrics),
        ("control: random expert + router fit", random_metrics),
        ("control: zero expert + router fit", zero_metrics),
    ]

    print("\n=== Expert donation into a smaller MoE: synthetic demonstration ===\n")
    print(
        f"task: {n_cues} cues ({n_cues - 1} base + 1 unseen), {args.n_symbols} symbols, "
        f"k_z={args.k_z}, expert_hidden={args.expert_hidden}"
    )
    print(
        f"donor: d_model={args.d_model}, layers={args.layers}, "
        f"experts={args.donor_experts} -> {args.donor_experts + 1}"
    )
    print(
        f"recipient: same host + canonical interface, experts=1 -> 2 after donation\n"
    )
    header = f"{'run':45s} {'loss':>7s} {'old':>7s} {'new':>7s} {'all':>7s}"
    print(header)
    print("-" * len(header))
    for name, metrics in rows:
        print(
            f"{name:45s} {metrics['loss']:7.3f} "
            f"{metrics['old_acc'] * 100:6.1f}% {metrics['new_acc'] * 100:6.1f}% "
            f"{metrics['acc'] * 100:6.1f}%"
        )

    before_new = recipient_before["new_acc"]
    after_new = donated_metrics["new_acc"]
    print("\nDonation effect:")
    print(f"  new-cue accuracy: {before_new * 100:.1f}% -> {after_new * 100:.1f}% "
          f"({(after_new - before_new) * 100:+.1f} pts)")
    print(f"  old-cue accuracy: {recipient_before['old_acc'] * 100:.1f}% -> "
          f"{donated_metrics['old_acc'] * 100:.1f}% "
          f"({(donated_metrics['old_acc'] - recipient_before['old_acc']) * 100:+.1f} pts)")
    print(f"  donor new-cue accuracy: {donor_add['new_acc'] * 100:.1f}%")
    print(f"  random-expert control new-cue: {random_metrics['new_acc'] * 100:.1f}%")
    print(f"  zero-expert control new-cue: {zero_metrics['new_acc'] * 100:.1f}%")

    print("\nPer-cue accuracy (last cue is the unseen donation task):")
    for name, metrics in rows:
        cells = " ".join(f"{v * 100:5.1f}" for v in metrics["per_cue"])
        print(f"  {name:45s} {cells}")

    return [{"run": name, **metrics} for name, metrics in rows]


if __name__ == "__main__":
    run(parse_args())
