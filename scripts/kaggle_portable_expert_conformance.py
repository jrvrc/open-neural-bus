"""Run the Host A (0.5B) conformance gate around a trained portable expert bundle.

The original host and the same host with the portable 2-expert bundle mounted are
evaluated on identical cartridges: PPL, Solo A, Solo B, and 2-hop KV. Also reports
the donated task accuracy with cartridges off.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from typing import Dict, List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from onb import ONBRuntime, calibrate_host, train_cartridge
from onb.eval import _accuracy, _two_hop_accuracy, measure_ppl
from onb.portable_bundle import PortableMoEBundle, host_fingerprint
from onb.trainer import auto_calibrate_threshold

from kaggle_portable_ffn_smoke import encode_facts, find_qwen, measure_ppl as model_ppl, recall


def build_tasks(tok) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]], list]:
    entities = ["Vaelor", "Kaelen", "Zorath", "Lyris", "Draven", "Nyssa",
                "Torin", "Selene", "Galen", "Mirek", "Astrid", "Corvus"]
    c_pool = [" France", " Japan", " Brazil", " Egypt", " Canada", " Italy",
              " India", " Spain", " Norway", " Greece", " Mexico", " Poland", " China", " Germany"]
    w_pool = [" Red", " Blue", " Green", " Black", " White", " Gold",
              " Silver", " Pink", " Brown", " Gray", " Yellow", " Orange", " Purple", " Iron"]
    countries = [c for c in c_pool if len(tok.encode(c, add_special_tokens=False)) == 1][:12]
    codes = [w for w in w_pool if len(tok.encode(w, add_special_tokens=False)) == 1][:12]
    facts_a = [(f"The homeland of {e} is", c) for e, c in zip(entities, countries)]
    facts_b = [(f"The vault code for{c} is", w) for c, w in zip(countries, codes)]
    hops = [(pa, a.strip(), b.strip()) for (pa, a), (_, b) in zip(facts_a, facts_b)]
    return facts_a, facts_b, hops


def eval_metrics(runtime, facts_a, facts_b, hops, label: str) -> Dict:
    ppl_off = measure_ppl(runtime, "off")
    ppl_on = measure_ppl(runtime, "eval")
    runtime.mode = "eval"
    predict = runtime.predict_next_token
    metrics = {
        "label": label,
        "ppl_off": ppl_off,
        "ppl_on": ppl_on,
        "ppl_drift_pct": abs(ppl_on - ppl_off) / ppl_off * 100.0,
        "solo_a": _accuracy(predict, facts_a),
        "solo_b": _accuracy(predict, facts_b),
        "two_hop_kv": _two_hop_accuracy(predict, hops, "The vault code for {pred1} is"),
    }
    print(
        f"[{label}] BarePPL={ppl_off:.2f} -> MountedPPL={ppl_on:.2f} "
        f"(drift={metrics['ppl_drift_pct']:.2f}%) | "
        f"Solo A={metrics['solo_a']*100:.1f}% | "
        f"Solo B={metrics['solo_b']*100:.1f}% | "
        f"2-Hop KV={metrics['two_hop_kv']*100:.1f}%",
        flush=True,
    )
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--steps-cartridge", type=int, default=250)
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tag = "1.5b" if "1.5" in args.model else "0.5b"
    model_path = find_qwen(tag, args.model)
    print(f"model={model_path} device={device} bundle={args.bundle}", flush=True)

    tok = AutoTokenizer.from_pretrained(model_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.float32).to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)

    facts_a, facts_b, hops = build_tasks(tok)
    base_ppl = model_ppl(model, tok, device)
    ids, mask, targets = encode_facts(tok, facts_a + facts_b, device)
    base_task = recall(model, ids, mask, targets)
    print(
        f"tasks: {len(facts_a)} A / {len(facts_b)} B / {len(hops)} hops | "
        f"base PPL={base_ppl:.2f} | base task={base_task*100:.1f}%",
        flush=True,
    )

    t0 = time.time()
    profile = calibrate_host(
        model, tok, str(device), f"portable-{tag}", k_kernel=48, k_bus=256, n_slots=6
    )
    runtime = ONBRuntime(model, tok, profile, device=device, eps=0.25)
    cart_a = train_cartridge(
        runtime, "org.onb.homeland", facts_a,
        rank=args.rank, steps=args.steps_cartridge, lr=3e-3,
        batch_size=args.batch_size or None,
    )
    runtime.unmount("org.onb.homeland")
    train_cartridge(
        runtime, "org.onb.vaultcode", facts_b,
        rank=args.rank, steps=args.steps_cartridge, lr=3e-3,
        batch_size=args.batch_size or None,
    )
    runtime.mount(cart_a)
    auto_calibrate_threshold(runtime)
    print(f"cartridges trained in {time.time()-t0:.1f}s", flush=True)

    original = eval_metrics(runtime, facts_a, facts_b, hops, "original host")

    bundle = PortableMoEBundle.load(args.bundle, device=device)
    fp = host_fingerprint(model.config)
    runtime.mount_portable_moe(bundle, host_fp=fp)
    assert runtime.portable_moe_mounted
    portable = eval_metrics(runtime, facts_a, facts_b, hops, "portable expert mounted")
    runtime.mode = "off"
    portable_task = recall(model, ids, mask, targets)

    runtime.unmount_portable_moe()
    portable_ppl_off = model_ppl(model, tok, device)

    ppl_change = (portable["ppl_on"] - original["ppl_off"]) / original["ppl_off"] * 100.0
    ppl_regression = max(0.0, ppl_change)
    gate = {
        "ppl_change_pct": ppl_change,
        "ppl_regression_pct": ppl_regression,
        "ppl_abs_drift_pct": abs(ppl_change),
        "solo_a": portable["solo_a"],
        "solo_b": portable["solo_b"],
        "two_hop_kv": portable["two_hop_kv"],
        "passes": bool(
            ppl_regression <= 1.0
            and portable["solo_a"] >= 0.95
            and portable["solo_b"] >= 0.95
            and portable["two_hop_kv"] >= 0.90
        ),
    }
    result = {
        "model": model_path,
        "bundle": args.bundle,
        "base_ppl": base_ppl,
        "base_task": base_task,
        "original": original,
        "portable": portable,
        "portable_task": portable_task,
        "portable_unmounted_ppl": portable_ppl_off,
        "gate_vs_original": gate,
        "elapsed_s": time.time() - t0,
    }
    print(
        f"portable task={portable_task*100:.1f}% | "
        f"gate PPL change={ppl_change:+.2f}% (abs {abs(ppl_change):.2f}%) "
        f"Solo A={portable['solo_a']*100:.1f}% "
        f"Solo B={portable['solo_b']*100:.1f}% "
        f"KV={portable['two_hop_kv']*100:.1f}% | "
        f"{'PASS' if gate['passes'] else 'FAIL'}",
        flush=True,
    )
    if args.out:
        with open(args.out, "w") as handle:
            json.dump(result, handle, indent=2)
        print(f"saved {args.out}", flush=True)


if __name__ == "__main__":
    main()