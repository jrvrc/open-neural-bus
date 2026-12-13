"""Universal-adapter probe: can one adapter serve a whole host family?

Question: the portable-interface probe showed a *per-host* adapter makes an expert bank
portable.  Can the adapter itself be standardized -- one shared map into the canonical bus for
all hosts, plus a single shared router/experts/readout -- and still generalize to a held-out
host (here: an unseen KV-head count, 1 KV head as in MQA)?

Protocol:
  1. Pretrain every host end-to-end with its own adapter/experts/head (same task).
  2. Throw away those per-host buses; attach ONE shared router + expert bank + readout.
  3. Align the frozen host backbones to the shared bus with one of:
       - per-host adapters (upper bound; new adapter for a new host)
       - one shared adapter (unconditional; the strongest "standard adapter" claim)
       - one descriptor-conditioned adapter (FiLM on [attn type, n_kv/4, pos type])
  4. Held-out host: freeze the shared bus and either use the shared adapter frozen (true
     zero-shot), fine-tune only the adapter on the held-out host, or train a fresh per-host
     adapter (cheap-adaptation baseline). Re-check the training hosts for forgetting.

Usage:
    python scripts/universal_adapter_probe.py
"""

from __future__ import annotations

import argparse
import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from onb.portable_interface import (
    ExpertBank,
    HostConfig,
    HostInterface,
    PortableMoELM,
    Router,
    canonicalize,
    routing_summary,
)


BOS = 0


class ConditionalHostInterface(HostInterface):
    """Shared adapter whose `to_z`/`from_z` are modulated by a small host descriptor."""

    def __init__(self, d_host: int, k_z: int, desc_dim: int, hidden: int = 32):
        super().__init__(d_host, k_z)
        self.desc_dim = int(desc_dim)
        self.to_mod = nn.Sequential(
            nn.Linear(desc_dim, hidden), nn.GELU(), nn.Linear(hidden, 2 * k_z)
        )
        self.from_mod = nn.Sequential(
            nn.Linear(desc_dim, hidden), nn.GELU(), nn.Linear(hidden, 2 * d_host)
        )
        for head in (self.to_mod[-1], self.from_mod[-1]):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        self.desc: Optional[torch.Tensor] = None

    def _mod(self, net: nn.Sequential) -> Tuple[torch.Tensor, torch.Tensor]:
        return net(self.desc).chunk(2, dim=-1)

    def encode(self, h: torch.Tensor) -> torch.Tensor:
        z = self.to_z(self.norm(h))
        if self.desc is not None:
            scale, shift = self._mod(self.to_mod)
            z = z * (1.0 + scale) + shift
        return canonicalize(z)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        y = self.from_z(z)
        if self.desc is not None:
            scale, shift = self._mod(self.from_mod)
            y = y * (1.0 + scale) + shift
        return y * self.residual_scale


def make_host(spec: Dict, seed: int, args: argparse.Namespace) -> PortableMoELM:
    torch.manual_seed(seed)
    config = HostConfig(
        vocab_size=1 + args.n_cues + args.n_symbols,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=4,
        n_kv_heads=spec["n_kv"],
        k_z=args.k_z,
        n_experts=args.n_experts,
        max_len=3,
        pos=spec["pos"],
        attention=spec["kind"],
        expert_hidden=args.expert_hidden,
        lb_coeff=args.lb_coeff,
        final_readout="delta",
        hard_routing=True,
    )
    return PortableMoELM(config)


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


def descriptor(spec: Dict) -> torch.Tensor:
    return torch.tensor(
        [
            1.0 if spec["kind"] == "gqa" else 0.0,
            spec["n_kv"] / 4.0,
            1.0 if spec["pos"] == "sinusoidal" else 0.0,
            1.0,
        ],
        dtype=torch.float32,
    )


def unique_params(modules: Sequence[nn.Module], trainable_only: bool = True) -> List[nn.Parameter]:
    seen: set[int] = set()
    out: List[nn.Parameter] = []
    for module in modules:
        for param in module.parameters():
            if param.requires_grad or not trainable_only:
                if id(param) not in seen:
                    seen.add(id(param))
                    out.append(param)
    return out


def collect(hosts: Sequence[PortableMoELM], shared: Dict, ifaces: Sequence[nn.Module]) -> List[nn.Module]:
    modules: List[nn.Module] = [shared["norm_f"], shared["head"]]
    modules.extend(shared["routers"])
    modules.extend(shared["banks"])
    modules.extend(ifaces)
    return modules


@torch.no_grad()
def evaluate(
    host: PortableMoELM,
    tokens: torch.Tensor,
    targets: torch.Tensor,
    n_cues: int,
    desc: Optional[torch.Tensor] = None,
) -> Dict:
    host.eval()
    if desc is not None:
        for block in host.blocks:
            if isinstance(block.interface, ConditionalHostInterface):
                block.interface.desc = desc
    logits, _, probs = host(tokens)
    ce = float(F.cross_entropy(logits[:, -1], targets).item())
    correct = (logits[:, -1].argmax(dim=-1) == targets).float()
    cue_index = tokens[:, 1] - 1
    per_cue = [
        float(correct[cue_index == cue].mean().item()) for cue in range(n_cues)
    ]
    return {
        "loss": ce,
        "ppl": math.exp(min(ce, 20.0)),
        "acc": float(correct.mean().item()),
        "per_cue": per_cue,
        "routing": [routing_summary(p) for p in probs],
    }


def train(
    hosts: Sequence[PortableMoELM],
    descs: Sequence[Optional[torch.Tensor]],
    tokens: torch.Tensor,
    targets: torch.Tensor,
    steps: int,
    lr: float,
    aux_coeff: float,
) -> None:
    modules: List[nn.Module] = []
    for host in hosts:
        modules.append(host)
    optimizer = torch.optim.AdamW(unique_params(modules), lr=lr, weight_decay=1e-4)
    for host in hosts:
        host.train()
    for _ in range(steps):
        optimizer.zero_grad()
        for host, desc in zip(hosts, descs):
            if desc is not None:
                for block in host.blocks:
                    if isinstance(block.interface, ConditionalHostInterface):
                        block.interface.desc = desc
            logits, aux, _ = host(tokens)
            loss = F.cross_entropy(logits[:, -1], targets)
            (loss + aux_coeff * aux).backward()
        optimizer.step()
    for host in hosts:
        host.eval()


def set_trainable(modules: Sequence[nn.Module], flag: bool) -> None:
    for module in modules:
        for param in module.parameters():
            param.requires_grad_(flag)


def freeze_hosts(hosts: Sequence[PortableMoELM]) -> None:
    for host in hosts:
        for param in host.parameters():
            param.requires_grad_(False)


def attach(
    host: PortableMoELM,
    shared: Dict,
    ifaces: Sequence[nn.Module],
) -> None:
    for layer, block in enumerate(host.blocks):
        block.router = shared["routers"][layer]
        block.bank = shared["banks"][layer]
        block.interface = ifaces[layer]
    host.norm_f = shared["norm_f"]
    host.head = shared["head"]


def make_shared(kind: str, args: argparse.Namespace, desc_dim: int = 4) -> Tuple[Dict, List[nn.Module]]:
    shared = {
        "routers": [Router(args.k_z, args.n_experts) for _ in range(args.n_layers)],
        "banks": [ExpertBank(args.k_z, args.n_experts, hidden=args.expert_hidden) for _ in range(args.n_layers)],
        "norm_f": nn.LayerNorm(args.d_model),
        "head": nn.Linear(args.d_model, 1 + args.n_cues + args.n_symbols),
    }
    if kind == "per_host":
        ifaces: List[nn.Module] = []
    elif kind == "shared":
        ifaces = [HostInterface(args.d_model, args.k_z) for _ in range(args.n_layers)]
    elif kind == "conditional":
        ifaces = [
            ConditionalHostInterface(args.d_model, args.k_z, desc_dim)
            for _ in range(args.n_layers)
        ]
    else:
        raise ValueError(kind)
    return shared, ifaces


def shared_param_count(shared: Dict) -> int:
    modules = [shared["norm_f"], shared["head"], *shared["routers"], *shared["banks"]]
    return sum(p.numel() for module in modules for p in module.parameters())


def _fmt(metrics: Dict) -> str:
    return f"loss {metrics['loss']:.3f}  acc {metrics['acc']*100:5.1f}%"


def run(args: argparse.Namespace) -> None:
    rules = build_rules(args.n_cues, args.n_symbols, args.task_seed)
    tokens, targets = build_dataset(rules)

    train_specs = [
        {"name": "T0 MHA4/learn", "kind": "mha", "n_kv": 4, "pos": "learned"},
        {"name": "T1 GQA2/sin", "kind": "gqa", "n_kv": 2, "pos": "sinusoidal"},
        {"name": "T2 MHA4/sin", "kind": "mha", "n_kv": 4, "pos": "sinusoidal"},
        {"name": "T3 GQA2/learn", "kind": "gqa", "n_kv": 2, "pos": "learned"},
    ]
    heldout_spec = {"name": "H MQA1/sin (held-out)", "kind": "gqa", "n_kv": 1, "pos": "sinusoidal"}
    desc_dim = 4

    print("\n=== Universal adapter / standard bus probe ===\n")
    print(
        f"task cues={args.n_cues} symbols={args.n_symbols} chance={100/args.n_symbols:.1f}% | "
        f"d={args.d_model} k_z={args.k_z} experts={args.n_experts} layers={args.n_layers}\n"
    )

    # Phase 1: pretrain every host end-to-end with its own bus.
    pretrained: Dict[str, Dict[str, torch.Tensor]] = {}
    reference_acc: Dict[str, float] = {}
    for index, spec in enumerate(train_specs + [heldout_spec]):
        host = make_host(spec, args.seed + index, args)
        train([host], [None], tokens, targets, args.pretrain_steps, args.lr, args.lb_coeff)
        metrics = evaluate(host, tokens, targets, args.n_cues)
        pretrained[spec["name"]] = host.state_dict()
        reference_acc[spec["name"]] = metrics["acc"]
    print("Phase 1 — pretrained hosts (own adapter+experts+head):")
    for name, acc in reference_acc.items():
        print(f"  {name:26s} acc {acc*100:5.1f}%")

    results: List[Dict] = []

    print("\nPhase 2 — align frozen backbones to ONE shared bus (router+experts+readout):\n")
    print(f"{'variant':34s} {'shared':>9s} {'adapter':>9s}  training-host acc")
    print("-" * 78)

    variants: Dict[str, Dict] = {}
    for kind in ("per_host", "shared", "conditional"):
        hosts = []
        descs: List[Optional[torch.Tensor]] = []
        for index, spec in enumerate(train_specs):
            host = make_host(spec, args.seed + index, args)
            host.load_state_dict(pretrained[spec["name"]])
            hosts.append(host)
            descs.append(descriptor(spec) if kind == "conditional" else None)

        shared, ifaces = make_shared(kind, args, desc_dim)
        if kind == "per_host":
            ifaces = [
                [HostInterface(args.d_model, args.k_z) for _ in range(args.n_layers)]
                for _ in train_specs
            ]
            for host, host_ifaces in zip(hosts, ifaces):
                attach(host, shared, host_ifaces)
            all_ifaces = [module for group in ifaces for module in group]
        else:
            for host in hosts:
                attach(host, shared, ifaces)
            all_ifaces = list(ifaces)

        freeze_hosts(hosts)
        set_trainable([shared["norm_f"], shared["head"], *shared["routers"], *shared["banks"]], True)
        set_trainable(all_ifaces, True)
        train(hosts, descs, tokens, targets, args.align_steps, args.lr, args.lb_coeff)

        train_accs = []
        for host, desc in zip(hosts, descs):
            train_accs.append(evaluate(host, tokens, targets, args.n_cues, desc)["acc"])
        adapter_params = sum(p.numel() for module in all_ifaces for p in module.parameters())
        variants[kind] = {
            "shared": shared,
            "ifaces": ifaces,
            "hosts": hosts,
            "adapter_params": adapter_params,
        }
        results.append(
            {
                "variant": kind,
                "shared": shared_param_count(shared),
                "adapter": adapter_params,
                "train_acc": train_accs,
            }
        )
        print(
            f"{kind:34s} {shared_param_count(shared):9d} {adapter_params:9d}  "
            + " ".join(f"{a*100:5.1f}" for a in train_accs)
        )

    print("\nHeld-out host H (1 KV head, sinusoidal; unseen KV count):")
    print(f"{'scenario':44s} {'adapter params':>14s}  metrics")
    print("-" * 88)

    def heldout_host() -> PortableMoELM:
        host = make_host(heldout_spec, args.seed + 99, args)
        host.load_state_dict(pretrained[heldout_spec["name"]])
        return host

    def training_accs(kind: str) -> List[float]:
        out: List[float] = []
        for host, spec in zip(variants[kind]["hosts"], train_specs):
            desc = descriptor(spec) if kind == "conditional" else None
            out.append(evaluate(host, tokens, targets, args.n_cues, desc)["acc"])
        return out

    held_desc = descriptor(heldout_spec)

    # (a) per-host adapter trained on H, shared bus frozen.
    host = heldout_host()
    h_ifaces = [HostInterface(args.d_model, args.k_z) for _ in range(args.n_layers)]
    attach(host, variants["per_host"]["shared"], h_ifaces)
    freeze_hosts([host])
    set_trainable(h_ifaces, True)
    train([host], [None], tokens, targets, args.adapt_steps, args.lr, args.lb_coeff)
    metrics = evaluate(host, tokens, targets, args.n_cues)
    print(f"{'per-host adapter, trained on H (bus frozen)':44s} "
          f"{sum(p.numel() for m in h_ifaces for p in m.parameters()):14d}  {_fmt(metrics)}")

    # (b) shared adapter frozen on H.
    host = heldout_host()
    shared = variants["shared"]["shared"]
    ifaces = variants["shared"]["ifaces"]
    attach(host, shared, ifaces)
    freeze_hosts([host])
    set_trainable(ifaces, False)
    metrics = evaluate(host, tokens, targets, args.n_cues)
    print(f"{'shared adapter, FROZEN on H':44s} {variants['shared']['adapter_params']:14d}  {_fmt(metrics)}")

    # (c) the single shared adapter fine-tuned *in place* on H (forgetting check below).
    host = heldout_host()
    attach(host, shared, ifaces)
    freeze_hosts([host])
    set_trainable(ifaces, True)
    train([host], [None], tokens, targets, args.adapt_steps, args.lr, args.lb_coeff)
    metrics = evaluate(host, tokens, targets, args.n_cues)
    print(f"{'shared adapter, fine-tuned on H':44s} {variants['shared']['adapter_params']:14d}  {_fmt(metrics)}")

    # (d) conditional adapter frozen on H.
    host = heldout_host()
    shared_c = variants["conditional"]["shared"]
    ifaces_c = variants["conditional"]["ifaces"]
    attach(host, shared_c, ifaces_c)
    freeze_hosts([host])
    set_trainable(ifaces_c, False)
    metrics = evaluate(host, tokens, targets, args.n_cues, held_desc)
    print(f"{'conditional adapter, FROZEN on H':44s} {variants['conditional']['adapter_params']:14d}  {_fmt(metrics)}")

    # (e) the single conditional adapter fine-tuned in place on H.
    host = heldout_host()
    attach(host, shared_c, ifaces_c)
    freeze_hosts([host])
    set_trainable(ifaces_c, True)
    train([host], [held_desc], tokens, targets, args.adapt_steps, args.lr, args.lb_coeff)
    metrics = evaluate(host, tokens, targets, args.n_cues, held_desc)
    print(f"{'conditional adapter, fine-tuned on H':44s} {variants['conditional']['adapter_params']:14d}  {_fmt(metrics)}")

    print("\nForgetting check — training hosts with the same (now fine-tuned) adapter:")
    for kind in ("shared", "conditional"):
        accs = training_accs(kind)
        print("  " + f"{kind:12s} " + " ".join(f"{a*100:5.1f}" for a in accs))

    print("\nInterpretation guide:")
    print("  per-host >> shared-frozen  => one adapter does not zero-shot a new host; keep per-host.")
    print("  shared-frozen high         => a single standard adapter transfers across hosts.")
    print("  conditioned-frozen > shared-frozen => descriptor conditioning buys generalization.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--task-seed", type=int, default=0)
    parser.add_argument("--n-cues", type=int, default=8)
    parser.add_argument("--n-symbols", type=int, default=32)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--k-z", type=int, default=16)
    parser.add_argument("--n-experts", type=int, default=4)
    parser.add_argument("--expert-hidden", type=int, default=64)
    parser.add_argument("--pretrain-steps", type=int, default=700)
    parser.add_argument("--align-steps", type=int, default=500)
    parser.add_argument("--adapt-steps", type=int, default=500)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--lb-coeff", type=float, default=0.02)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
