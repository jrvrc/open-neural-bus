"""Portable-interface probe on a *real* tiny Mixtral decoder (transformers).

The synthetic probe in ``scripts/portable_interface_prototype.py`` uses a hand-written host. Here
we keep the real Mixtral stack (RoPE attention, RMSNorm, GQA, causal LM head) and replace each
``MixtralSparseMoeBlock`` with :class:`onb.portable_interface.PortableMoEBlock`, so the expert FFN
lives in the canonical space ``z``.

Host A = MHA (``num_key_value_heads == num_attention_heads``, rope theta 1e4).
Host B = GQA (half the KV heads, rope theta 1e6) -- a genuinely different attention module with the
same width, so the expert bank can be transplanted with an interface (+ router) refit.

Usage:
    python scripts/portable_moe_real_probe.py
    python scripts/portable_moe_real_probe.py --steps 800 --transplant-steps 500
"""

from __future__ import annotations

import argparse
import math
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import MixtralConfig, MixtralForCausalLM

from onb.portable_interface import PortableMoEBlock, load_balance_loss, routing_summary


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


class PortableMixtralMoE(nn.Module):
    """Drop-in replacement for ``MixtralSparseMoeBlock`` (returns the residual delta)."""

    def __init__(self, d_model: int, k_z: int, n_experts: int, expert_hidden: int):
        super().__init__()
        self.block = PortableMoEBlock(
            d_host=d_model,
            k_z=k_z,
            n_experts=n_experts,
            expert_hidden=expert_hidden,
            hard_routing=True,
        )
        self.last_probs = None

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        z, probs = self.block.route(hidden_states)
        self.last_probs = probs
        weights = self.block.combine_weights(probs)
        return self.block.interface.decode(self.block.bank(z, weights))


def _patch_delta_readout(model: MixtralForCausalLM) -> None:
    """Make the last decoder layer emit only its expert delta (no residual add).

    This is the real-backbone analogue of the synthetic probe's ``final_readout="delta"``: the
    final prediction must flow through the portable expert bank, so zeroed/random banks cannot be
    bypassed by the attention residual + linear head.
    """
    layer = model.model.layers[-1]

    def forward(
        hidden_states,
        position_embeddings=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        **kwargs,
    ):
        residual = hidden_states
        hidden_states = layer.input_layernorm(hidden_states)
        hidden_states, _ = layer.self_attn(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            **kwargs,
        )
        hidden_states = residual + hidden_states
        hidden_states = layer.post_attention_layernorm(hidden_states)
        return layer.mlp(hidden_states)

    layer.forward = forward


def make_model(kind: str, seed: int, args: argparse.Namespace) -> MixtralForCausalLM:
    torch.manual_seed(seed)
    config = MixtralConfig(
        vocab_size=1 + args.n_cues + args.n_symbols,
        hidden_size=args.d_model,
        intermediate_size=args.intermediate_size,
        num_hidden_layers=args.n_layers,
        num_attention_heads=4,
        num_key_value_heads=2 if kind == "gqa" else 4,
        num_local_experts=args.n_experts,
        num_experts_per_tok=min(2, args.n_experts),
        max_position_embeddings=args.max_len,
        tie_word_embeddings=False,
        rope_theta=1_000_000.0 if kind == "gqa" else 10_000.0,
    )
    model = MixtralForCausalLM(config)
    for layer in model.model.layers:
        layer.mlp = PortableMixtralMoE(
            args.d_model, args.k_z, args.n_experts, args.expert_hidden
        )
    if args.delta_readout:
        _patch_delta_readout(model)
    return model


def portable_blocks(model: MixtralForCausalLM) -> List[PortableMixtralMoE]:
    return [layer.mlp for layer in model.model.layers]


def set_trainable(
    model: MixtralForCausalLM,
    host_core: bool,
    interface: bool,
    router: bool,
    experts: bool,
) -> None:
    for name, param in model.named_parameters():
        if ".mlp.block." not in name:
            param.requires_grad_(host_core)
        elif ".interface." in name:
            param.requires_grad_(interface)
        elif ".router." in name:
            param.requires_grad_(router)
        elif ".bank." in name:
            param.requires_grad_(experts)
        else:
            param.requires_grad_(False)


def trainable_count(model: MixtralForCausalLM) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _forward(model: MixtralForCausalLM, tokens: torch.Tensor):
    return model(tokens, use_cache=False).logits


def train(
    model: MixtralForCausalLM,
    tokens: torch.Tensor,
    targets: torch.Tensor,
    steps: int,
    lr: float,
    aux_coeff: float = 0.01,
    history_steps: Tuple[int, ...] = (),
) -> Dict[int, float]:
    params = [p for p in model.parameters() if p.requires_grad]
    history: Dict[int, float] = {}
    if not params:
        return history
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    wanted = set(history_steps)
    model.train()
    for step in range(steps):
        optimizer.zero_grad()
        logits = _forward(model, tokens)
        loss = F.cross_entropy(logits[:, -1], targets)
        aux = logits.new_zeros(())
        for module in portable_blocks(model):
            aux = aux + load_balance_loss(module.last_probs)
        if step in wanted:
            history[step] = float(loss.item())
        (loss + aux_coeff * aux).backward()
        optimizer.step()
    model.eval()
    return history


@torch.no_grad()
def evaluate(
    model: MixtralForCausalLM,
    tokens: torch.Tensor,
    targets: torch.Tensor,
    n_cues: int,
) -> Dict:
    model.eval()
    logits = _forward(model, tokens)
    ce = float(F.cross_entropy(logits[:, -1], targets).item())
    correct = (logits[:, -1].argmax(dim=-1) == targets).float()
    cue_index = tokens[:, 1] - 1
    per_cue = [
        float(correct[cue_index == cue].mean().item()) for cue in range(n_cues)
    ]
    summaries = [routing_summary(module.last_probs) for module in portable_blocks(model)]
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


def _row(name: str, model: MixtralForCausalLM, metrics: Dict) -> Dict:
    return {
        "run": name,
        "trainable": trainable_count(model),
        "loss": metrics["loss"],
        "ppl": metrics["ppl"],
        "acc": metrics["acc"],
        "per_cue": metrics["per_cue"],
        "load": _load_summary(metrics["routing"]),
    }


@torch.no_grad()
def copy_host_core(dst: MixtralForCausalLM, src: MixtralForCausalLM) -> None:
    src_state = src.state_dict()
    dst_state = dst.state_dict()
    merged = {
        key: (src_state[key] if ".mlp.block." not in key else dst_state[key])
        for key in dst_state
    }
    dst.load_state_dict(merged)


@torch.no_grad()
def copy_experts(dst: MixtralForCausalLM, src: MixtralForCausalLM) -> None:
    for dst_layer, src_layer in zip(portable_blocks(dst), portable_blocks(src)):
        dst_layer.block.bank.load_state_dict(src_layer.block.bank.state_dict())


@torch.no_grad()
def copy_interfaces(dst: MixtralForCausalLM, src: MixtralForCausalLM) -> None:
    for dst_layer, src_layer in zip(portable_blocks(dst), portable_blocks(src)):
        dst_layer.block.interface.load_state_dict(src_layer.block.interface.state_dict())


@torch.no_grad()
def copy_routers(dst: MixtralForCausalLM, src: MixtralForCausalLM) -> None:
    for dst_layer, src_layer in zip(portable_blocks(dst), portable_blocks(src)):
        dst_layer.block.router.load_state_dict(src_layer.block.router.state_dict())


def _expert_snapshot(model: MixtralForCausalLM):
    return [module.block.bank.state_dict() for module in portable_blocks(model)]


def _experts_unchanged(model: MixtralForCausalLM, before) -> bool:
    for module, old in zip(portable_blocks(model), before):
        new = module.block.bank.state_dict()
        for key, value in old.items():
            if not torch.equal(value, new[key]):
                return False
    return True


def run(args: argparse.Namespace) -> List[Dict]:
    rules = build_rules(args.n_cues, args.n_symbols, seed=args.task_seed)
    tokens, targets = build_dataset(rules)
    rows: List[Dict] = []

    host_a = make_model("mha", args.seed, args)
    train(host_a, tokens, targets, args.steps, args.lr, args.aux_coeff)
    rows.append(_row("A / mixtral MHA (e2e)", host_a, evaluate(host_a, tokens, targets, args.n_cues)))

    host_b = make_model("gqa", args.seed + 1, args)
    train(host_b, tokens, targets, args.steps, args.lr, args.aux_coeff)
    rows.append(_row("B / mixtral GQA (scratch e2e)", host_b, evaluate(host_b, tokens, targets, args.n_cues)))

    b_scratch = make_model("gqa", args.seed + 2, args)
    copy_host_core(b_scratch, host_b)
    set_trainable(b_scratch, host_core=False, interface=True, router=True, experts=True)
    scratch_hist = train(
        b_scratch, tokens, targets, args.transplant_steps, args.lr, args.aux_coeff,
        history_steps=args.history_steps,
    )
    rows.append(_row("B frozen + scratch experts", b_scratch, evaluate(b_scratch, tokens, targets, args.n_cues)))

    b_transplant = make_model("gqa", args.seed + 3, args)
    copy_host_core(b_transplant, host_b)
    copy_experts(b_transplant, host_a)
    set_trainable(b_transplant, host_core=False, interface=True, router=True, experts=False)
    snapshot = _expert_snapshot(b_transplant)
    transplant_hist = train(
        b_transplant, tokens, targets, args.transplant_steps, args.lr, args.aux_coeff,
        history_steps=args.history_steps,
    )
    rows.append(
        _row(
            "B frozen + A experts (TRANSPLANT)",
            b_transplant,
            evaluate(b_transplant, tokens, targets, args.n_cues),
        )
    )
    transplant_preserved = _experts_unchanged(b_transplant, snapshot)

    b_iface = make_model("gqa", args.seed + 8, args)
    copy_host_core(b_iface, host_b)
    copy_experts(b_iface, host_a)
    copy_routers(b_iface, host_a)
    set_trainable(b_iface, host_core=False, interface=True, router=False, experts=False)
    train(b_iface, tokens, targets, args.transplant_steps, args.lr, args.aux_coeff)
    rows.append(
        _row(
            "B frozen + A experts, iface only",
            b_iface,
            evaluate(b_iface, tokens, targets, args.n_cues),
        )
    )

    b_random = make_model("gqa", args.seed + 4, args)
    copy_host_core(b_random, host_b)
    set_trainable(b_random, host_core=False, interface=True, router=True, experts=False)
    random_hist = train(
        b_random, tokens, targets, args.transplant_steps, args.lr, args.aux_coeff,
        history_steps=args.history_steps,
    )
    rows.append(_row("B frozen + random experts (control)", b_random, evaluate(b_random, tokens, targets, args.n_cues)))

    b_zeroed = make_model("gqa", args.seed + 7, args)
    copy_host_core(b_zeroed, host_b)
    set_trainable(b_zeroed, host_core=False, interface=True, router=True, experts=False)
    with torch.no_grad():
        for module in portable_blocks(b_zeroed):
            for param in module.block.bank.parameters():
                param.zero_()
    train(b_zeroed, tokens, targets, args.transplant_steps, args.lr, args.aux_coeff)
    rows.append(_row("B frozen + ZEROED experts (path)", b_zeroed, evaluate(b_zeroed, tokens, targets, args.n_cues)))

    b_zero = make_model("gqa", args.seed + 5, args)
    copy_host_core(b_zero, host_b)
    copy_interfaces(b_zero, host_a)
    copy_routers(b_zero, host_a)
    copy_experts(b_zero, host_a)
    set_trainable(b_zero, host_core=False, interface=False, router=False, experts=False)
    rows.append(_row("B zero-shot (ONB-style)", b_zero, evaluate(b_zero, tokens, targets, args.n_cues)))

    print("\n=== Real tiny Mixtral + portable interface ===\n")
    print(
        f"Mixtral({args.n_layers}L, d={args.d_model}, experts={args.n_experts}, "
        f"k_z={args.k_z}) | A=MHA/B=GQA | cues={args.n_cues} symbols={args.n_symbols}\n"
    )
    header = f"{'run':38s} {'trainable':>10s} {'loss':>7s} {'ppl':>8s} {'acc':>7s}  load"
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row['run']:38s} {row['trainable']:10d} {row['loss']:7.3f} "
            f"{row['ppl']:8.2f} {row['acc']*100:6.1f}%  {row['load']}"
        )

    print("\nConvergence (training cross-entropy at step):")
    points = list(args.history_steps)
    print(f"  {'run':32s} " + " ".join(f"{p:>8d}" for p in points) + f" {'final':>8s}")
    for label, hist, row in (
        ("B frozen + scratch experts", scratch_hist, rows[2]),
        ("B frozen + A experts", transplant_hist, rows[3]),
        ("B frozen + random experts", random_hist, rows[5]),
    ):
        cells = " ".join(f"{hist.get(p, float('nan')):8.3f}" for p in points)
        print(f"  {label:32s} {cells} {row['loss']:8.3f}")

    print("\nChecks:")
    print(f"  transplanted experts bit-identical after training: {transplant_preserved}")

    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--task-seed", type=int, default=0)
    parser.add_argument("--n-cues", type=int, default=9)
    parser.add_argument("--n-symbols", type=int, default=32)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--intermediate-size", type=int, default=256)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--k-z", type=int, default=16)
    parser.add_argument("--n-experts", type=int, default=4)
    parser.add_argument("--expert-hidden", type=int, default=64)
    parser.add_argument("--max-len", type=int, default=4)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--transplant-steps", type=int, default=500)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--aux-coeff", type=float, default=0.01)
    parser.add_argument("--delta-readout", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--history-steps", type=int, nargs="+", default=[100, 250, 400])
    args = parser.parse_args()
    args.history_steps = tuple(args.history_steps)
    return args


if __name__ == "__main__":
    run(parse_args())
