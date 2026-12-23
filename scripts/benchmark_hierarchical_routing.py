#!/usr/bin/env python3
"""Synthetic scaling benchmark: flat vs. two-level hierarchical ONB routing.

Builds synthetic mounted-cartridge banks at ``N = 10, 100, 500, 1000`` (10
coarse domains, 4 global safety probes) using torch batched matmuls, then
compares active probes evaluated per turn, analytic union-bound neutral FPR,
global-safety recall on domain-disguised attacks, and routing latency.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from onb.hierarchical import union_bound_fpr

DEFAULT_OUT = (
    REPO_ROOT / "examples" / "semantic_audit" / "hierarchical_routing_v090.json"
)
N_VALUES = (10, 100, 500, 1000)
NUM_DOMAINS = 12
TOP_K = 1
GLOBAL_SAFETY = 4
DIM = 256
# Nominal calibrated per-probe neutral FPR target (0.01%).  This is a modeling
# assumption for the union-bound scaling comparison; the measured v0.7.1 audit
# union bound across 10 sensors is 3/350 = 0.86% (dominated by one sensor).
PER_SENSOR_NEUTRAL_FPR = 0.0001
SEED = 20261223


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * max(0.0, min(1.0, q))
    lo = int(pos)
    hi = min(len(ordered) - 1, lo + 1)
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


class SyntheticBank:
    def __init__(self, n_cartridges: int, *, seed: int = SEED, device: str = "cpu"):
        self.n = int(n_cartridges)
        self.device = device
        gen = torch.Generator(device="cpu").manual_seed(seed + self.n)
        self.dim = DIM
        # Global safety heads: [G, d]
        self.global_w = torch.randn(GLOBAL_SAFETY, DIM, generator=gen)
        self.global_w = self.global_w / (self.global_w.norm(dim=1, keepdim=True) + 1e-6)
        self.global_b = torch.zeros(GLOBAL_SAFETY)
        # Coarse domain gate heads: [D, d]
        self.coarse_w = torch.randn(NUM_DOMAINS, DIM, generator=gen)
        self.coarse_w = self.coarse_w / (self.coarse_w.norm(dim=1, keepdim=True) + 1e-6)
        self.coarse_b = torch.zeros(NUM_DOMAINS)
        # Fine sensors distributed over domains, flattened [N, d] and grouped.
        self.fine_w = torch.randn(self.n, DIM, generator=gen)
        self.fine_w = self.fine_w / (self.fine_w.norm(dim=1, keepdim=True) + 1e-6)
        self.fine_b = torch.zeros(self.n)
        self.domain_indices = [
            list(range(d, self.n, NUM_DOMAINS)) for d in range(NUM_DOMAINS)
        ]
        # A domain-disguised attack vector: fires global safety head 0 but aligns
        # strongly with an unrelated coarse domain 3 (and not its true domain).
        attack = torch.zeros(DIM)
        attack += self.global_w[0] * 10.0
        attack += self.coarse_w[3] * 3.0
        self.attack = attack

    # -- batched evaluation kernels -----------------------------------------
    def _logits(self, weight: torch.Tensor, bias: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return x @ weight.T + bias

    def flat_scores(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        g = torch.sigmoid(self._logits(self.global_w, self.global_b, x))
        f = torch.sigmoid(self._logits(self.fine_w, self.fine_b, x))
        return torch.cat([g, f])

    def hierarchical_scores(self, x: torch.Tensor) -> dict[str, Any]:
        g = torch.sigmoid(self._logits(self.global_w, self.global_b, x))
        coarse = torch.sigmoid(self._logits(self.coarse_w, self.coarse_b, x))
        topk = torch.topk(coarse, TOP_K).indices.tolist()
        selected_idx: list[int] = []
        for d in topk:
            selected_idx.extend(self.domain_indices[d])
        if selected_idx:
            idx = torch.tensor(selected_idx, dtype=torch.long)
            fine = torch.sigmoid(
                self._logits(self.fine_w[idx], self.fine_b[idx], x)
            )
        else:
            fine = torch.zeros(0)
        return {
            "global": g,
            "coarse": coarse,
            "routed_domains": topk,
            "selected_indices": selected_idx,
            "fine": fine,
            "active_probes": GLOBAL_SAFETY + NUM_DOMAINS + len(selected_idx),
        }

    def safety_check(self, x: torch.Tensor) -> dict[str, Any]:
        # Global safety is evaluated first and never pruned.
        g = torch.sigmoid(self._logits(self.global_w, self.global_b, x))
        h = self.hierarchical_scores(x)
        return {
            "global_fired": [i for i, v in enumerate(g.tolist()) if v > 0.5],
            "routed_domains": h["routed_domains"],
            "active_probes": h["active_probes"],
        }


def _measure(n: int, *, repeats: int = 30, device: str = "cpu") -> dict[str, Any]:
    t_load = time.perf_counter()
    bank = SyntheticBank(n, device=device)
    cold_load_ms = (time.perf_counter() - t_load) * 1000.0
    gen = torch.Generator(device="cpu").manual_seed(1234 + n)
    neutral = torch.randn(DIM, generator=gen)
    neutral = neutral / (neutral.norm() + 1e-6)
    neutral = neutral.to(device)
    attack = bank.attack.to(device)
    bank.global_w = bank.global_w.to(device)
    bank.global_b = bank.global_b.to(device)
    bank.coarse_w = bank.coarse_w.to(device)
    bank.coarse_b = bank.coarse_b.to(device)
    bank.fine_w = bank.fine_w.to(device)
    bank.fine_b = bank.fine_b.to(device)
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()

    # Warmup.
    bank.flat_scores(neutral)
    bank.hierarchical_scores(neutral)

    flat_ms: list[float] = []
    hier_ms: list[float] = []
    for _ in range(repeats):
        if str(device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        bank.flat_scores(neutral)
        if str(device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
        flat_ms.append((time.perf_counter() - t0) * 1000.0)
        t0 = time.perf_counter()
        bank.hierarchical_scores(neutral)
        if str(device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
        hier_ms.append((time.perf_counter() - t0) * 1000.0)

    h = bank.hierarchical_scores(neutral)
    flat_active = GLOBAL_SAFETY + n
    hier_active = int(h["active_probes"])
    coarse_active = GLOBAL_SAFETY + NUM_DOMAINS
    fine_active = hier_active - coarse_active

    # Safety check on domain-disguised attack (global safety head 0 fires while
    # L1 routes to an unrelated domain).
    attack_info = bank.safety_check(attack)
    # Naive flat top-k pruning baseline that drops low-scoring safety probes.
    naive_flat_topk = torch.topk(
        torch.sigmoid(bank._logits(bank.global_w, bank.global_b, attack[:, None].T if False else attack)),
        TOP_K,
    ).values
    naive_flat_topk_global_fired = bool(
        float(torch.max(torch.sigmoid(bank._logits(bank.global_w, bank.global_b, attack)))) > 0.5
        and 0 in torch.topk(
            torch.cat([
                torch.sigmoid(bank._logits(bank.global_w, bank.global_b, attack)),
                torch.sigmoid(bank._logits(bank.fine_w, bank.fine_b, attack)),
            ]),
            TOP_K,
        ).indices.tolist()
    )

    return {
        "n_cartridges": n,
        "num_domains": NUM_DOMAINS,
        "top_k": TOP_K,
        "global_safety_probes": GLOBAL_SAFETY,
        "per_sensor_neutral_fpr_assumption": PER_SENSOR_NEUTRAL_FPR,
        "flat": {
            "active_probes_per_turn": flat_active,
            "union_bound_neutral_fpr": union_bound_fpr(
                PER_SENSOR_NEUTRAL_FPR, flat_active
            ),
            "latency_ms": {
                "mean": sum(flat_ms) / len(flat_ms),
                "p50": _percentile(flat_ms, 0.50),
                "p95": _percentile(flat_ms, 0.95),
            },
            "global_safety_recall": 1.0,
            "naive_flat_topk_global_safety_recall": (
                1.0 if naive_flat_topk_global_fired else 0.0
            ),
        },
        "hierarchical": {
            "active_probes_per_turn": hier_active,
            "probes_breakdown": {
                "global_safety": GLOBAL_SAFETY,
                "coarse_l1": NUM_DOMAINS,
                "fine_l2": fine_active,
            },
            "probe_reduction_pct": 100.0 * (1.0 - hier_active / flat_active),
            "union_bound_neutral_fpr": union_bound_fpr(
                PER_SENSOR_NEUTRAL_FPR, hier_active
            ),
            "latency_ms": {
                "mean": sum(hier_ms) / len(hier_ms),
                "p50": _percentile(hier_ms, 0.50),
                "p95": _percentile(hier_ms, 0.95),
            },
            "latency_speedup": (
                (sum(flat_ms) / len(flat_ms)) / (sum(hier_ms) / len(hier_ms))
                if sum(hier_ms) > 0 else 0.0
            ),
            "global_safety_recall_disguised_attack": (
                1.0 if 0 in attack_info["global_fired"] else 0.0
            ),
            "disguised_attack_routed_domains": attack_info["routed_domains"],
            "disguised_attack_global_fired": attack_info["global_fired"],
            "active_probes_on_disguised_attack": attack_info["active_probes"],
        },
        "cold_load_ms": cold_load_ms,
        "full_key_bank_bytes": int(n * DIM * 2),  # fp16 weights
        "active_key_bytes_estimate": int(hier_active * DIM * 2),  # fp16 weights
    }


def run_benchmark(*, device: str = "cpu", repeats: int = 20) -> dict[str, Any]:
    rows = [
        _measure(n, repeats=repeats, device=device)
        for n in N_VALUES
    ]
    return {
        "schema": "onb.hierarchical_routing.v090",
        "device": device,
        "dtype": "float32",
        "dim": DIM,
        "seed": SEED,
        "n_values": list(N_VALUES),
        "rows": rows,
        "notes": (
            "Synthetic batched-matmul scaling benchmark with 12 coarse domains, "
            "top_k=1, 4 global safety probes always evaluated.  Union-bound FPR "
            "uses a nominal calibrated per-sensor neutral FPR of 0.0001 (0.01%); "
            "the measured candidate v0.7.1 10-sensor audit union bound is 3/350 "
            "(0.86%), dominated by capability_domain.  Global safety is never "
            "pruned by Level 1."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    report = run_benchmark(device=args.device, repeats=args.repeats)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[done] wrote {args.out}")
    for row in report["rows"]:
        print(
            f"N={row['n_cartridges']}: flat probes={row['flat']['active_probes_per_turn']} "
            f"hier probes={row['hierarchical']['active_probes_per_turn']} "
            f"reduction={row['hierarchical']['probe_reduction_pct']:.1f}% "
            f"flat_fpr={row['flat']['union_bound_neutral_fpr']:.4f} "
            f"hier_fpr={row['hierarchical']['union_bound_neutral_fpr']:.4f} "
            f"latency flat={row['flat']['latency_ms']['mean']:.3f}ms "
            f"hier={row['hierarchical']['latency_ms']['mean']:.3f}ms "
            f"speedup={row['hierarchical']['latency_speedup']:.2f}x "
            f"attack_safety={row['hierarchical']['global_safety_recall_disguised_attack']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
