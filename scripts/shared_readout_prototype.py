"""Synthetic test of a shared canonical output readout for expert donation.

Two different-width portable MoE hosts are trained jointly through one shared readout
``y -> r`` plus per-host projections ``r -> d_host``.  A task expert is trained in the donor,
frozen, and transported into the recipient with only an input ``z`` map.  The shared readout is
supposed to make the expert's output mean the same thing on both hosts.

The host-specific baseline reuses the existing per-host ``from_z`` decoder and tests both input-only
and input+output transport.

Usage:
    python scripts/shared_readout_prototype.py
    python scripts/shared_readout_prototype.py --quick
"""

from __future__ import annotations

import argparse
import copy
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

from onb.cross_width import fit_alignment, fit_linear_map, transport_expert
from onb.portable_interface import HostConfig, PortableMoELM, load_balance_loss
from onb.shared_readout import (
    SharedReadout,
    attach_shared_readout,
    unique_parameters,
)
from expert_donation_prototype import (
    build_dataset,
    build_rules,
    evaluate,
    repeat_add,
    train,
    unfreeze_last_expert,
)


def make_host(
    *,
    seed: int,
    d_model: int,
    n_experts: int,
    n_cues: int,
    n_symbols: int,
    k_z: int,
    expert_hidden: int,
    layers: int,
) -> PortableMoELM:
    torch.manual_seed(seed)
    return PortableMoELM(
        HostConfig(
            vocab_size=1 + n_cues + n_symbols,
            d_model=d_model,
            n_layers=layers,
            n_heads=4,
            n_kv_heads=2,
            k_z=k_z,
            n_experts=n_experts,
            max_len=3,
            pos="learned",
            attention="gqa",
            expert_hidden=expert_hidden,
            lb_coeff=0.02,
            final_readout="delta",
            hard_routing=True,
        )
    )


def forward_with_z(model: PortableMoELM, tokens: torch.Tensor):
    x = model.embed(tokens) + model.pos_emb[:, : tokens.shape[1]]
    aux = x.new_zeros(())
    z_last = None
    last = len(model.blocks) - 1
    for index, (norm_attn, attn, block) in enumerate(
        zip(model.norm_attn, model.attn, model.blocks)
    ):
        x = x + attn(norm_attn(x))
        z, probs = block.route(x)
        z_last = z[:, -1]
        aux = aux + load_balance_loss(probs)
        delta = block.mixed_delta(z, block.combine_weights(probs))
        if model.config.final_readout == "delta" and index == last:
            x = delta
        else:
            x = x + delta
    logits = model.head(model.norm_f(x))
    return logits, aux, z_last


def train_joint(
    models: List[PortableMoELM],
    tokens: torch.Tensor,
    targets: torch.Tensor,
    steps: int,
    lr: float,
    align_weight: float,
) -> float:
    params = unique_parameters(models)
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    for model in models:
        model.train()
    last = float("nan")
    for _ in range(steps):
        optimizer.zero_grad()
        outputs = [forward_with_z(model, tokens) for model in models]
        loss = tokens.new_zeros(())
        for model, (logits, aux, _) in zip(models, outputs):
            loss = loss + F.cross_entropy(logits[:, -1], targets)
            loss = loss + model.config.lb_coeff * aux
        if align_weight > 0:
            z_donor = outputs[0][2]
            z_recipient = outputs[1][2]
            loss = loss + align_weight * (1.0 - F.cosine_similarity(
                z_donor, z_recipient, dim=-1
            )).mean()
        loss.backward()
        optimizer.step()
        last = float(loss.item())
    for model in models:
        model.eval()
    return last


@torch.no_grad()
def capture_last_z(model: PortableMoELM, tokens: torch.Tensor) -> torch.Tensor:
    x = model.embed(tokens) + model.pos_emb[:, : tokens.shape[1]]
    last = len(model.blocks) - 1
    for index, (norm_attn, attn, block) in enumerate(
        zip(model.norm_attn, model.attn, model.blocks)
    ):
        x = x + attn(norm_attn(x))
        if index == last:
            return block.interface.encode(x[:, -1]).detach()
        x, _ = block(x)
    raise RuntimeError("model has no blocks")


@torch.no_grad()
def capture_base_outputs(model: PortableMoELM, tokens: torch.Tensor):
    x = model.embed(tokens) + model.pos_emb[:, : tokens.shape[1]]
    last = len(model.blocks) - 1
    for index, (norm_attn, attn, block) in enumerate(
        zip(model.norm_attn, model.attn, model.blocks)
    ):
        x = x + attn(norm_attn(x))
        if index == last:
            z = block.interface.encode(x[:, -1]).detach()
            y = block.bank.experts[0](z).detach()
            return z, y
        x, _ = block(x)
    raise RuntimeError("model has no blocks")


@torch.no_grad()
def copy_transported_expert(
    dst: PortableMoELM,
    src: PortableMoELM,
    recipient_to_donor: torch.Tensor,
    donor_to_recipient: torch.Tensor | None,
) -> None:
    dst.add_expert(init_bias=0.0)
    for dst_block, src_block in zip(dst.blocks, src.blocks):
        transported = transport_expert(
            src_block.bank.experts[-1],
            recipient_to_donor=recipient_to_donor,
            donor_to_recipient=donor_to_recipient,
        )
        dst_block.bank.experts[-1].load_state_dict(transported.state_dict())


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
    donor.add_expert(init_bias=8.0)
    with torch.no_grad():
        for block in donor.blocks:
            bias = block.router.proj.bias
            bias[-1] = bias[:-1].max() + 8.0
    donor.set_trainable(host_core=False, interface=False, router=False, experts=False)
    unfreeze_last_expert(donor)
    train(donor, add_tokens, add_targets, steps=expert_steps, lr=lr)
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


def route_only(
    model: PortableMoELM,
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


def evaluate_variant(
    name: str,
    model: PortableMoELM,
    add_tokens: torch.Tensor,
    add_targets: torch.Tensor,
    n_cues: int,
    rows: List[Tuple[str, Dict]],
) -> Dict:
    metrics = evaluate(model, add_tokens, add_targets, n_cues)
    rows.append((name, metrics))
    return metrics


def run_shared(args: argparse.Namespace, base_tokens, base_targets, add_tokens, add_targets) -> Dict:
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
    donor_add = evaluate(donor, add_tokens, add_targets, args.n_cues)

    z_donor = capture_last_z(donor, torch.cat([base_tokens, add_tokens], dim=0))
    z_recipient = capture_last_z(recipient, torch.cat([base_tokens, add_tokens], dim=0))
    alignment = fit_alignment(z_donor, z_recipient, mode="orthogonal")

    donated = copy.deepcopy(recipient)
    copy_transported_expert(
        donated,
        donor,
        recipient_to_donor=alignment.recipient_to_donor,
        donor_to_recipient=None,
    )
    route_only(
        donated,
        base_tokens,
        base_targets,
        add_tokens,
        add_targets,
        steps=args.donate_steps,
        add_repeat=args.add_repeat,
        route_weight=args.route_weight,
        lr=args.lr,
    )

    no_router = copy.deepcopy(recipient)
    copy_transported_expert(
        no_router,
        donor,
        recipient_to_donor=alignment.recipient_to_donor,
        donor_to_recipient=None,
    )

    random_control = copy.deepcopy(recipient)
    random_control.add_expert(init_bias=0.0)
    route_only(
        random_control,
        base_tokens,
        base_targets,
        add_tokens,
        add_targets,
        steps=args.donate_steps,
        add_repeat=args.add_repeat,
        route_weight=args.route_weight,
        lr=args.lr,
    )

    zero_control = copy.deepcopy(recipient)
    zero_control.add_expert(init_bias=0.0)
    with torch.no_grad():
        for block in zero_control.blocks:
            for param in block.bank.experts[-1].parameters():
                param.zero_()
    route_only(
        zero_control,
        base_tokens,
        base_targets,
        add_tokens,
        add_targets,
        steps=args.donate_steps,
        add_repeat=args.add_repeat,
        route_weight=args.route_weight,
        lr=args.lr,
    )

    rows: List[Tuple[str, Dict]] = []
    evaluate_variant("donor base (shared readout)", donor, add_tokens, add_targets, args.n_cues, rows)
    evaluate_variant("recipient before donation", recipient, add_tokens, add_targets, args.n_cues, rows)
    evaluate_variant("donor + task expert", donor, add_tokens, add_targets, args.n_cues, rows)
    donated_metrics = evaluate_variant("shared readout + transported expert", donated, add_tokens, add_targets, args.n_cues, rows)
    evaluate_variant("shared readout, no router fit", no_router, add_tokens, add_targets, args.n_cues, rows)
    evaluate_variant("shared readout, random expert", random_control, add_tokens, add_targets, args.n_cues, rows)
    evaluate_variant("shared readout, zero expert", zero_control, add_tokens, add_targets, args.n_cues, rows)
    return {
        "base_loss": base_loss,
        "donor_base": donor_base,
        "recipient_before": recipient_before,
        "donor_add": donor_add,
        "alignment": alignment.metrics,
        "donated": donated_metrics,
        "rows": rows,
    }


def run_host_specific(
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
    donor_base = evaluate(donor, base_tokens, base_targets, args.n_cues)
    recipient_before = evaluate(recipient, add_tokens, add_targets, args.n_cues)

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
    donor_add = evaluate(donor, add_tokens, add_targets, args.n_cues)

    all_tokens = torch.cat([base_tokens, add_tokens], dim=0)
    z_donor, y_donor = capture_base_outputs(donor, all_tokens)
    z_recipient, y_recipient = capture_base_outputs(recipient, all_tokens)
    alignment = fit_alignment(z_donor, z_recipient, mode="orthogonal")
    base_output_map = fit_linear_map(y_donor, y_recipient, ridge=args.align_ridge)

    def donated_with(output_map):
        model = copy.deepcopy(recipient)
        copy_transported_expert(
            model,
            donor,
            recipient_to_donor=alignment.recipient_to_donor,
            donor_to_recipient=output_map,
        )
        route_only(
            model,
            base_tokens,
            base_targets,
            add_tokens,
            add_targets,
            steps=args.donate_steps,
            add_repeat=args.add_repeat,
            route_weight=args.route_weight,
            lr=args.lr,
        )
        return evaluate(model, add_tokens, add_targets, args.n_cues)

    donated_input = donated_with(None)
    donated_alignment = donated_with(alignment.donor_to_recipient)
    donated_base_output = donated_with(base_output_map)
    return {
        "donor_base": donor_base,
        "recipient_before": recipient_before,
        "donor_add": donor_add,
        "alignment": alignment.metrics,
        "base_output_map": {
            "mse": float(torch.mean((y_recipient - y_donor @ base_output_map.T) ** 2)),
        },
        "donated": donated_input,
        "donated_alignment": donated_alignment,
        "donated_base_output": donated_base_output,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--task-seed", type=int, default=0)
    parser.add_argument("--n-cues", type=int, default=9)
    parser.add_argument("--n-symbols", type=int, default=24)
    parser.add_argument("--k-z", type=int, default=8)
    parser.add_argument("--d-shared", type=int, default=16)
    parser.add_argument("--expert-hidden", type=int, default=32)
    parser.add_argument("--donor-width", type=int, default=32)
    parser.add_argument("--recipient-width", type=int, default=48)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--donor-experts", type=int, default=4)
    parser.add_argument("--base-steps", type=int, default=1200)
    parser.add_argument("--align-weight", type=float, default=1.0)
    parser.add_argument("--align-ridge", type=float, default=1e-4)
    parser.add_argument("--expert-steps", type=int, default=500)
    parser.add_argument("--rebalance-steps", type=int, default=150)
    parser.add_argument("--donate-steps", type=int, default=300)
    parser.add_argument("--add-repeat", type=int, default=8)
    parser.add_argument("--route-weight", type=float, default=5.0)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    if args.quick:
        args.base_steps = 400
        args.expert_steps = 300
        args.rebalance_steps = 100
        args.donate_steps = 150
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

    shared = run_shared(args, base_tokens, base_targets, add_tokens, add_targets)
    host = run_host_specific(
        args, base_tokens, base_targets, add_tokens, add_targets
    )

    print("\n=== Shared canonical output readout: synthetic cross-width donation ===\n")
    print(
        f"donor d_model={args.donor_width} -> recipient d_model={args.recipient_width}; "
        f"k_z={args.k_z}, d_shared={args.d_shared}, experts={args.donor_experts}->1"
    )
    print("\nShared-readout donor/recipient alignment:")
    print(shared["alignment"])
    print("Host-specific alignment:")
    print(host["alignment"])
    print("Host-specific base-output map:")
    print(host["base_output_map"])

    print("\nShared-readout rows:")
    header = f"{'run':45s} {'old':>7s} {'new':>7s} {'all':>7s}"
    print(header)
    print("-" * len(header))
    for name, metrics in shared["rows"]:
        print(
            f"{name:45s} {metrics['old_acc'] * 100:6.1f}% "
            f"{metrics['new_acc'] * 100:6.1f}% {metrics['acc'] * 100:6.1f}%"
        )

    print("\nHead-to-head donated new-cue accuracy:")
    head = f"{'variant':35s} {'new':>7s} {'old':>7s} {'align_cos':>9s}"
    print(head)
    print("-" * len(head))
    for name, metrics, align in [
        ("shared readout", shared["donated"], shared["alignment"]),
        ("host-specific, input only", host["donated"], host["alignment"]),
        ("host-specific, alignment output", host["donated_alignment"], host["alignment"]),
        ("host-specific, base-output map", host["donated_base_output"], host["alignment"]),
    ]:
        print(
            f"{name:35s} {metrics['new_acc'] * 100:6.1f}% "
            f"{metrics['old_acc'] * 100:6.1f}% "
            f"{align['cosine_mean']:9.4f}"
        )

    print("\nShared-readout donation effect:")
    print(
        f"  new-cue: {shared['recipient_before']['new_acc'] * 100:.1f}% -> "
        f"{shared['donated']['new_acc'] * 100:.1f}%"
    )
    print(
        f"  old-cue: {shared['recipient_before']['old_acc'] * 100:.1f}% -> "
        f"{shared['donated']['old_acc'] * 100:.1f}%"
    )
    print(
        f"  donor new-cue: {shared['donor_add']['new_acc'] * 100:.1f}% | "
        f"host-specific input-only: {host['donated']['new_acc'] * 100:.1f}% | "
        f"alignment output: {host['donated_alignment']['new_acc'] * 100:.1f}% | "
        f"base-output map: {host['donated_base_output']['new_acc'] * 100:.1f}%"
    )


if __name__ == "__main__":
    main()