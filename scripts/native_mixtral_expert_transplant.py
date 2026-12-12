"""Native Mixtral expert transplant: freeze the model, retrain only the router.

This is the literal "transplant an expert, retrain only the router" check on a real HF MoE
(transformers 5.x stores Mixtral experts as stacked 3-D tensors: ``gate_up_proj`` / ``down_proj``).

The last decoder layer is patched to emit only its expert delta, so the final prediction must flow
through the native MoE experts (otherwise the attention residual + linear head solves the toy task
without them).

Runs:
  1. A same-task and A other-task hosts (MHA / GQA attention variants).
  2. B base host trained on the task.
  3. Transplant ONE same-task expert into B -> zero-shot, then router-only retrain.
  4. Transplant ALL same-task experts into B -> zero-shot, then router-only retrain.
  5. Transplant ALL other-task experts -> zero-shot, then router-only retrain (content control).
  6. Transplant random / zeroed experts -> router-only retrain.

Usage:
    python scripts/native_mixtral_expert_transplant.py
"""

from __future__ import annotations

import argparse
import math
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from transformers import MixtralConfig, MixtralForCausalLM

from onb.portable_interface import load_balance_loss, routing_summary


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


def clone_from(src: MixtralForCausalLM, seed: int, args: argparse.Namespace) -> MixtralForCausalLM:
    dst = make_model("gqa", seed, args)
    dst.load_state_dict(src.state_dict())
    return dst


def _patch_delta_readout(model: MixtralForCausalLM) -> None:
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
    _patch_delta_readout(model)
    return model


def _gate_handles(model: MixtralForCausalLM, sink: List[torch.Tensor]):
    handles = []
    for layer in model.model.layers:
        handles.append(
            layer.mlp.gate.register_forward_hook(
                lambda module, inputs, output: sink.append(output[0])
            )
        )
    return handles


def train(
    model: MixtralForCausalLM,
    tokens: torch.Tensor,
    targets: torch.Tensor,
    steps: int,
    lr: float,
    aux_coeff: float = 0.01,
) -> None:
    sink: List[torch.Tensor] = []
    handles = _gate_handles(model, sink)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    model.train()
    try:
        for _ in range(steps):
            optimizer.zero_grad()
            sink.clear()
            logits = model(tokens, use_cache=False).logits
            loss = F.cross_entropy(logits[:, -1], targets)
            aux = logits.new_zeros(())
            for router_logits in sink:
                aux = aux + load_balance_loss(F.softmax(router_logits.float(), dim=-1))
            (loss + aux_coeff * aux).backward()
            optimizer.step()
    finally:
        for handle in handles:
            handle.remove()
    model.eval()


@torch.no_grad()
def evaluate(
    model: MixtralForCausalLM,
    tokens: torch.Tensor,
    targets: torch.Tensor,
    n_cues: int,
) -> Dict:
    sink: List[torch.Tensor] = []
    handles = _gate_handles(model, sink)
    model.eval()
    try:
        logits = model(tokens, use_cache=False).logits
    finally:
        for handle in handles:
            handle.remove()
    ce = float(F.cross_entropy(logits[:, -1], targets).item())
    correct = (logits[:, -1].argmax(dim=-1) == targets).float()
    cue_index = tokens[:, 1] - 1
    per_cue = [float(correct[cue_index == cue].mean().item()) for cue in range(n_cues)]
    routing = [routing_summary(F.softmax(r.float(), dim=-1)) for r in sink]
    return {
        "loss": ce,
        "ppl": math.exp(min(ce, 20.0)),
        "acc": float(correct.mean().item()),
        "per_cue": per_cue,
        "routing": routing,
    }


def _load_summary(routing: List[dict]) -> str:
    return "  ".join(
        f"L{i}[" + "/".join(f"{v:.2f}" for v in s["mean_prob"]) + f"]"
        for i, s in enumerate(routing)
    )


def router_only(model: MixtralForCausalLM) -> MixtralForCausalLM:
    for param in model.parameters():
        param.requires_grad_(False)
    for layer in model.model.layers:
        layer.mlp.gate.weight.requires_grad_(True)
    return model


@torch.no_grad()
def transplant(
    dst: MixtralForCausalLM,
    src: MixtralForCausalLM,
    expert: int | None = None,
) -> None:
    for dst_layer, src_layer in zip(dst.model.layers, src.model.layers):
        if expert is None:
            dst_layer.mlp.experts.gate_up_proj.copy_(src_layer.mlp.experts.gate_up_proj)
            dst_layer.mlp.experts.down_proj.copy_(src_layer.mlp.experts.down_proj)
        else:
            dst_layer.mlp.experts.gate_up_proj[expert].copy_(
                src_layer.mlp.experts.gate_up_proj[expert]
            )
            dst_layer.mlp.experts.down_proj[expert].copy_(
                src_layer.mlp.experts.down_proj[expert]
            )


@torch.no_grad()
def zero_experts(model: MixtralForCausalLM) -> None:
    for layer in model.model.layers:
        layer.mlp.experts.gate_up_proj.zero_()
        layer.mlp.experts.down_proj.zero_()


@torch.no_grad()
def experts_unchanged(model: MixtralForCausalLM, before) -> bool:
    for layer, old in zip(model.model.layers, before):
        if not torch.equal(layer.mlp.experts.gate_up_proj, old[0]):
            return False
        if not torch.equal(layer.mlp.experts.down_proj, old[1]):
            return False
    return True


def _expert_snapshot(model: MixtralForCausalLM):
    return [
        (layer.mlp.experts.gate_up_proj.detach().clone(), layer.mlp.experts.down_proj.detach().clone())
        for layer in model.model.layers
    ]


def run(args: argparse.Namespace) -> List[Dict]:
    rules_same = build_rules(args.n_cues, args.n_symbols, args.task_seed)
    rules_other = build_rules(args.n_cues, args.n_symbols, args.task_seed + 1)
    tok_same, tgt_same = build_dataset(rules_same)
    tok_other, tgt_other = build_dataset(rules_other)

    host_a = make_model("mha", args.seed, args)
    train(host_a, tok_same, tgt_same, args.steps, args.lr)
    host_a_other = make_model("mha", args.seed + 1, args)
    train(host_a_other, tok_other, tgt_other, args.steps, args.lr)
    host_b = make_model("gqa", args.seed + 2, args)
    train(host_b, tok_same, tgt_same, args.steps, args.lr)
    host_b_same = make_model("gqa", args.seed + 3, args)
    train(host_b_same, tok_same, tgt_same, args.steps, args.lr)
    host_b_other = make_model("gqa", args.seed + 4, args)
    train(host_b_other, tok_other, tgt_other, args.steps, args.lr)

    rows: List[Dict] = []
    rows.append(
        {
            "run": "A same-task (MHA)",
            "acc": evaluate(host_a, tok_same, tgt_same, args.n_cues)["acc"],
            "load": _load_summary(evaluate(host_a, tok_same, tgt_same, args.n_cues)["routing"]),
        }
    )
    rows.append(
        {
            "run": "A other-task (MHA)",
            "acc": evaluate(host_a_other, tok_other, tgt_other, args.n_cues)["acc"],
            "load": _load_summary(evaluate(host_a_other, tok_other, tgt_other, args.n_cues)["routing"]),
        }
    )
    base = evaluate(host_b, tok_same, tgt_same, args.n_cues)
    rows.append({"run": "B base (GQA)", "acc": base["acc"], "load": _load_summary(base["routing"])})

    checks = []

    clone_counter = [0]

    def variant(name: str, source, expert: int | None, retrain: bool, zero: bool = False):
        clone_counter[0] += 1
        model = clone_from(host_b, args.seed + 100 + clone_counter[0], args)
        if zero:
            zero_experts(model)
        else:
            transplant(model, source, expert=expert)
        router_only(model)
        before = evaluate(model, tok_same, tgt_same, args.n_cues)
        label = f"{name} (zero-shot)" if not retrain else f"{name} (router retrain)"
        if not retrain:
            rows.append({"run": label, "acc": before["acc"], "load": _load_summary(before["routing"])})
            return
        snap = _expert_snapshot(model)
        train(model, tok_same, tgt_same, args.retrain_steps, args.lr)
        after = evaluate(model, tok_same, tgt_same, args.n_cues)
        checks.append(experts_unchanged(model, snap))
        rows.append({"run": label, "acc": after["acc"], "load": _load_summary(after["routing"])})

    variant("1 expert same-task", host_a, 0, retrain=False)
    variant("1 expert same-task", host_a, 0, retrain=True)
    variant("ALL experts same-task", host_a, None, retrain=False)
    variant("ALL experts same-task", host_a, None, retrain=True)
    variant("ALL experts other-task", host_a_other, None, retrain=False)
    variant("ALL experts other-task", host_a_other, None, retrain=True)
    variant("ALL experts B-same task", host_b_same, None, retrain=False)
    variant("ALL experts B-same task", host_b_same, None, retrain=True)
    variant("ALL experts B-other task", host_b_other, None, retrain=False)
    variant("ALL experts B-other task", host_b_other, None, retrain=True)
    variant("ALL experts zeroed", host_b, None, retrain=True, zero=True)

    print("\n=== Native Mixtral expert transplant (freeze model, retrain router only) ===\n")
    print(
        f"Mixtral({args.n_layers}L, d={args.d_model}, experts={args.n_experts}, "
        f"top_k=2); B=GQA; last-layer delta readout; {args.n_cues}x{args.n_symbols} task\n"
    )
    header = f"{'run':40s} {'acc':>7s}  router load"
    print(header)
    print("-" * len(header))
    for row in rows:
        print(f"{row['run']:40s} {row['acc']*100:6.1f}%  {row['load']}")
    print("\nFrozen expert tensors bit-identical after router training:", all(checks))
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
    parser.add_argument("--n-experts", type=int, default=4)
    parser.add_argument("--max-len", type=int, default=6)
    parser.add_argument("--steps", type=int, default=700)
    parser.add_argument("--retrain-steps", type=int, default=400)
    parser.add_argument("--lr", type=float, default=2e-3)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
