"""Synthetic probe for the learned per-host interface (``onb.portable_interface``).

Task: a modular permutation LM.  Each sequence is ``[BOS, cue, symbol]`` and the target is
``rule[cue][symbol]``.  The tiny host is attention-only, so the portable MoE blocks are its
*only* feed-forward nonlinearity and the final logits are read from the expert delta (not the
host residual).  Expert reuse is therefore falsifiable: if the transplanted bank does not carry
task knowledge, the loss cannot recover.

The last cue is a pre-allocated "expansion" slot: during base training it aliases rule 0 (so its
token embedding is trained), then it is switched to a fresh unseen rule for the expert-add test.

Runs (all CPU, deterministic):
  1. ``A/mha``                      full end-to-end host A (learned pos, MHA).
  2. ``B/gqa scratch``              full end-to-end host B (sinusoidal pos, GQA) from random init.
  3. ``B frozen + scratch experts`` freeze B's trained backbone, train interface+router+experts.
  4. ``B frozen + A experts``       freeze B backbone + A experts, train interface+router
                                    (experts amortized across hosts).
  5. ``B frozen + A experts, iface only``  freeze B backbone + A experts + A router, train only
                                    the interface (strongest amortization).
  6. ``B frozen + random experts``  same capacity as (4), untrained bank (control).
  7. ``B frozen + zeroed experts``  proves the expert path is load-bearing.
  8. ``B zero-shot (ONB-style)``    freeze everything, reuse A's interface/router/experts.
  9. ``A + new expert``             freeze A backbone/interface/old experts, train new expert +
                                    router on a fresh rule (the amortization claim for adding).

Usage:
    python scripts/portable_interface_prototype.py
    python scripts/portable_interface_prototype.py --steps 2000 --transplant-steps 1000
"""

from __future__ import annotations

import argparse
import math
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

from onb.portable_interface import HostConfig, PortableMoELM, routing_summary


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
    cues = cue_index + 1
    symbols = symbol_index + 1 + n_cues
    tokens = torch.stack([torch.full((count,), BOS), cues, symbols], dim=1)
    targets = 1 + n_cues + rules[cue_index, symbol_index]
    return tokens, targets


def make_model(kind: str, seed: int, args: argparse.Namespace, n_experts: int = 4) -> PortableMoELM:
    torch.manual_seed(seed)
    vocab = 1 + args.n_cues + args.n_symbols
    config = HostConfig(
        vocab_size=vocab,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=4,
        n_kv_heads=2 if kind == "gqa" else 4,
        k_z=args.k_z,
        n_experts=n_experts,
        max_len=3,
        pos="sinusoidal" if kind == "gqa" else "learned",
        attention=kind,
        expert_hidden=args.expert_hidden,
        lb_coeff=args.lb_coeff,
        final_readout="delta",
        hard_routing=True,
    )
    return PortableMoELM(config)


def train(
    model: PortableMoELM,
    tokens: torch.Tensor,
    targets: torch.Tensor,
    steps: int,
    lr: float,
    aux_weight: float = 1.0,
    history_steps: Tuple[int, ...] = (),
) -> Dict[int, float]:
    params = model.trainable_parameters()
    history: Dict[int, float] = {}
    if not params:
        return history
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    model.train()
    wanted = set(history_steps)
    for step in range(steps):
        optimizer.zero_grad()
        logits, aux_loss, _ = model(tokens)
        loss = F.cross_entropy(logits[:, -1], targets)
        if step in wanted:
            history[step] = float(loss.item())
        (loss + aux_weight * model.config.lb_coeff * aux_loss).backward()
        optimizer.step()
    model.eval()
    return history


@torch.no_grad()
def evaluate(model: PortableMoELM, tokens: torch.Tensor, targets: torch.Tensor, n_cues: int) -> Dict:
    model.eval()
    logits, _, probs = model(tokens)
    ce = float(F.cross_entropy(logits[:, -1], targets).item())
    correct = (logits[:, -1].argmax(dim=-1) == targets).float()
    cue_index = tokens[:, 1] - 1
    per_cue = []
    for cue in range(n_cues):
        mask = cue_index == cue
        per_cue.append(float(correct[mask].mean().item()) if bool(mask.any()) else float("nan"))
    summaries = [routing_summary(p) for p in probs]
    return {
        "loss": ce,
        "ppl": math.exp(min(ce, 20.0)),
        "acc": float(correct.mean().item()),
        "per_cue": per_cue,
        "routing": summaries,
    }


def _load_summary(routing: List[dict]) -> str:
    parts = []
    for layer, summary in enumerate(routing):
        mean = "/".join(f"{v:.2f}" for v in summary["mean_prob"])
        parts.append(f"L{layer}[{mean}] H={summary['entropy_norm']:.2f} A={summary['active']}")
    return "  ".join(parts)


def _row(name: str, model: PortableMoELM, metrics: Dict) -> Dict:
    return {
        "run": name,
        "trainable": model.trainable_parameter_count(),
        "loss": metrics["loss"],
        "ppl": metrics["ppl"],
        "acc": metrics["acc"],
        "per_cue": metrics["per_cue"],
        "load": _load_summary(metrics["routing"]),
    }


def _snapshot_experts(model: PortableMoELM) -> List[Dict[str, torch.Tensor]]:
    return [block.bank.state_dict() for block in model.blocks]


def _experts_unchanged(model: PortableMoELM, before: List[Dict[str, torch.Tensor]]) -> bool:
    for block, old in zip(model.blocks, before):
        new = block.bank.state_dict()
        for key, value in old.items():
            if not torch.equal(value, new[key]):
                return False
    return True


def run(args: argparse.Namespace) -> List[Dict]:
    n_cues = args.n_cues
    base_rules = build_rules(n_cues, args.n_symbols, seed=args.task_seed)
    base_rules[-1] = base_rules[0]
    tokens, targets = build_dataset(base_rules)

    add_rules = base_rules.clone()
    generator = torch.Generator().manual_seed(args.task_seed + 10_000)
    add_rules[-1] = torch.randperm(args.n_symbols, generator=generator)
    add_tokens, add_targets = build_dataset(add_rules)

    rows: List[Dict] = []

    host_a = make_model("mha", seed=args.seed, args=args)
    train(host_a, tokens, targets, steps=args.steps, lr=args.lr)
    rows.append(_row("A / mha (end-to-end)", host_a, evaluate(host_a, tokens, targets, n_cues)))

    host_b = make_model("gqa", seed=args.seed + 1, args=args)
    train(host_b, tokens, targets, steps=args.steps, lr=args.lr)
    rows.append(_row("B / gqa (scratch, e2e)", host_b, evaluate(host_b, tokens, targets, n_cues)))

    b_scratch_experts = make_model("gqa", seed=args.seed + 2, args=args)
    b_scratch_experts.copy_host_core_from(host_b)
    b_scratch_experts.set_trainable(host_core=False, interface=True, router=True, experts=True)
    scratch_hist = train(
        b_scratch_experts, tokens, targets, steps=args.transplant_steps, lr=args.lr,
        history_steps=args.history_steps,
    )
    rows.append(
        _row(
            "B frozen + scratch experts",
            b_scratch_experts,
            evaluate(b_scratch_experts, tokens, targets, n_cues),
        )
    )

    b_transplant = make_model("gqa", seed=args.seed + 3, args=args)
    b_transplant.copy_host_core_from(host_b)
    b_transplant.copy_experts_from(host_a)
    b_transplant.set_trainable(host_core=False, interface=True, router=True, experts=False)
    frozen_experts = _snapshot_experts(b_transplant)
    transplant_hist = train(
        b_transplant, tokens, targets, steps=args.transplant_steps, lr=args.lr,
        history_steps=args.history_steps,
    )
    rows.append(
        _row(
            "B frozen + A experts (TRANSPLANT)",
            b_transplant,
            evaluate(b_transplant, tokens, targets, n_cues),
        )
    )
    transplant_preserved = _experts_unchanged(b_transplant, frozen_experts)

    b_iface_only = make_model("gqa", seed=args.seed + 8, args=args)
    b_iface_only.copy_host_core_from(host_b)
    b_iface_only.copy_experts_from(host_a)
    b_iface_only.copy_routers_from(host_a)
    b_iface_only.set_trainable(host_core=False, interface=True, router=False, experts=False)
    train(b_iface_only, tokens, targets, steps=args.transplant_steps, lr=args.lr)
    rows.append(
        _row(
            "B frozen + A experts, iface only",
            b_iface_only,
            evaluate(b_iface_only, tokens, targets, n_cues),
        )
    )

    b_random = make_model("gqa", seed=args.seed + 4, args=args)
    b_random.copy_host_core_from(host_b)
    b_random.set_trainable(host_core=False, interface=True, router=True, experts=False)
    random_hist = train(
        b_random, tokens, targets, steps=args.transplant_steps, lr=args.lr,
        history_steps=args.history_steps,
    )
    rows.append(
        _row(
            "B frozen + random experts (control)",
            b_random,
            evaluate(b_random, tokens, targets, n_cues),
        )
    )

    b_zeroed = make_model("gqa", seed=args.seed + 7, args=args)
    b_zeroed.copy_host_core_from(host_b)
    b_zeroed.set_trainable(host_core=False, interface=True, router=True, experts=False)
    with torch.no_grad():
        for block in b_zeroed.blocks:
            for param in block.bank.parameters():
                param.zero_()
    train(b_zeroed, tokens, targets, steps=args.transplant_steps, lr=args.lr)
    rows.append(
        _row(
            "B frozen + ZEROED experts (path control)",
            b_zeroed,
            evaluate(b_zeroed, tokens, targets, n_cues),
        )
    )

    b_zero = make_model("gqa", seed=args.seed + 5, args=args)
    b_zero.copy_host_core_from(host_b)
    b_zero.copy_interfaces_from(host_a)
    b_zero.copy_routers_from(host_a)
    b_zero.copy_experts_from(host_a)
    b_zero.set_trainable(host_core=False, interface=False, router=False, experts=False)
    rows.append(
        _row(
            "B zero-shot (ONB-style)",
            b_zero,
            evaluate(b_zero, tokens, targets, n_cues),
        )
    )

    host_a_add = make_model("mha", seed=args.seed + 6, args=args)
    host_a_add.load_state_dict(host_a.state_dict())
    host_a_add.add_expert()
    host_a_add.set_trainable(host_core=False, interface=False, router=True, experts=False)
    for block in host_a_add.blocks:
        for param in block.bank.experts[-1].parameters():
            param.requires_grad_(True)
    before_add = evaluate(host_a_add, add_tokens, add_targets, n_cues)
    snapshots = _snapshot_experts(host_a_add)
    old_experts = [
        {
            key: value
            for key, value in snapshot.items()
            if not key.startswith(f"experts.{len(block.bank) - 1}.")
        }
        for block, snapshot in zip(host_a_add.blocks, snapshots)
    ]
    train(host_a_add, add_tokens, add_targets, steps=args.add_steps, lr=args.lr)
    add_metrics = evaluate(host_a_add, add_tokens, add_targets, n_cues)
    rows.append(_row("A + new expert (frozen interface)", host_a_add, add_metrics))
    add_preserved = all(
        all(torch.equal(value, block.bank.state_dict()[key]) for key, value in snapshot.items())
        for block, snapshot in zip(host_a_add.blocks, old_experts)
    )

    host_a_refit = make_model("mha", seed=args.seed + 9, args=args)
    host_a_refit.load_state_dict(host_a.state_dict())
    host_a_refit.add_expert()
    host_a_refit.set_trainable(host_core=False, interface=True, router=True, experts=False)
    for block in host_a_refit.blocks:
        for param in block.bank.experts[-1].parameters():
            param.requires_grad_(True)
    train(host_a_refit, add_tokens, add_targets, steps=args.add_steps, lr=args.lr)
    refit_metrics = evaluate(host_a_refit, add_tokens, add_targets, n_cues)
    rows.append(_row("A + new expert + interface refit", host_a_refit, refit_metrics))

    print("\n=== Learned per-host interface: synthetic portability probe ===\n")
    print(
        f"task: cues={n_cues} (last = expansion slot) symbols={args.n_symbols} "
        f"d_model={args.d_model} k_z={args.k_z} experts={args.n_experts} "
        f"expert_hidden={args.expert_hidden}\n"
    )
    header = f"{'run':40s} {'trainable':>10s} {'loss':>7s} {'ppl':>8s} {'acc':>7s}  load"
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row['run']:40s} {row['trainable']:10d} {row['loss']:7.3f} "
            f"{row['ppl']:8.2f} {row['acc']*100:6.1f}%  {row['load']}"
        )

    print("\nPer-cue accuracy (last cue is the expansion slot):")
    for row in rows:
        per_cue = " ".join(f"{v*100:5.1f}" for v in row["per_cue"])
        print(f"  {row['run']:40s} {per_cue}")

    print("\nConvergence (training cross-entropy at step):")
    points = list(args.history_steps)
    print(f"  {'run':34s} " + " ".join(f"{p:>8d}" for p in points) + f" {'final':>8s}")
    for label, hist, row in (
        ("B frozen + scratch experts", scratch_hist, rows[2]),
        ("B frozen + A experts", transplant_hist, rows[3]),
        ("B frozen + random experts", random_hist, rows[5]),
    ):
        cells = " ".join(f"{hist.get(p, float('nan')):8.3f}" for p in points)
        print(f"  {label:34s} {cells} {row['loss']:8.3f}")

    print("\nExpert-add (fresh unseen rule on the last cue):")
    print(f"  before add:                 overall {before_add['acc']*100:5.1f}%  "
          f"old-cue {sum(before_add['per_cue'][:-1])/(n_cues-1)*100:5.1f}%  "
          f"new-cue {before_add['per_cue'][-1]*100:5.1f}%")
    print(f"  frozen interface:           overall {add_metrics['acc']*100:5.1f}%  "
          f"old-cue {sum(add_metrics['per_cue'][:-1])/(n_cues-1)*100:5.1f}%  "
          f"new-cue {add_metrics['per_cue'][-1]*100:5.1f}%")
    print(f"  + interface refit:          overall {refit_metrics['acc']*100:5.1f}%  "
          f"old-cue {sum(refit_metrics['per_cue'][:-1])/(n_cues-1)*100:5.1f}%  "
          f"new-cue {refit_metrics['per_cue'][-1]*100:5.1f}%")

    print("\nChecks:")
    print(f"  transplanted experts bit-identical after training: {transplant_preserved}")
    print(f"  old experts bit-identical after adding expert:     {add_preserved}")

    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--task-seed", type=int, default=0)
    parser.add_argument("--n-cues", type=int, default=9)
    parser.add_argument("--n-symbols", type=int, default=32)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--k-z", type=int, default=16)
    parser.add_argument("--n-experts", type=int, default=4)
    parser.add_argument("--expert-hidden", type=int, default=64)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--transplant-steps", type=int, default=900)
    parser.add_argument("--add-steps", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--lb-coeff", type=float, default=0.02)
    parser.add_argument(
        "--history-steps", type=int, nargs="+", default=[100, 300, 600]
    )
    args = parser.parse_args()
    args.history_steps = tuple(args.history_steps)
    return args


if __name__ == "__main__":
    run(parse_args())
