"""Few-shot cross-host re-seat ladder.

Train cartridges on Host A, then adapt only ``up.weight`` on Host B with ``k`` facts per skill.
Evaluate on the **held-out** facts/pairs (and on all facts for the ``k=all`` row).

Env: ``ONB_FEWSHOT_KS=0,1,2,4,8,12`` (12 = all), ``ONB_FEWSHOT_STEPS=30``.
"""

import gc
import os
import random
import tempfile

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch

from onb import (
    ONBRuntime,
    adapt_cartridge,
    calibrate_host,
    load_nmod,
    save_nmod,
    train_cartridge,
)
from onb.eval import evaluate_single_pass_two_hop, measure_ppl
from onb.trainer import auto_calibrate_threshold

import kaggle_cross_host_demo as demo


def main():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    ks = sorted({int(part.strip()) for part in os.environ.get("ONB_FEWSHOT_KS", "0,1,2,4,8,12").split(",") if part.strip()})
    steps = int(os.environ.get("ONB_FEWSHOT_STEPS", "30"))

    tok_a, model_a = demo.load_frozen(demo.find_qwen("0.5b", "Qwen/Qwen2.5-0.5B"), device)
    facts_a, facts_b, hops = demo.build_tasks(tok_a)
    n = len(facts_a)
    ks = [k for k in ks if 0 <= k <= n]
    print(f"Host A facts: {n} A / {n} B | k ladder: {ks} | adapt steps: {steps}")

    prof_a = calibrate_host(model_a, tok_a, device, "qwen2.5-0.5b", k_kernel=48, k_bus=256, n_slots=6)
    rt_a = ONBRuntime(model_a, tok_a, prof_a, device=device, eps=0.25)
    cart_a = train_cartridge(rt_a, "org.onb.homeland", facts_a, rank=64, steps=250, lr=3e-3, concept_weight=0.0)
    rt_a.unmount("org.onb.homeland")
    cart_b = train_cartridge(rt_a, "org.onb.vaultcode", facts_b, rank=64, steps=250, lr=3e-3, concept_weight=0.0)
    rt_a.mount(cart_a)
    rt_a.mount(cart_b)
    auto_calibrate_threshold(rt_a)
    evaluate_single_pass_two_hop(rt_a, facts_a, facts_b, hops, "Host A native")

    tmp = tempfile.mkdtemp(prefix="onb_fewshot_")
    save_nmod(cart_a, os.path.join(tmp, "homeland.nmod"))
    save_nmod(cart_b, os.path.join(tmp, "vaultcode.nmod"))
    anchors_a = prof_a.reference_anchors
    rt_a.detach()
    del rt_a, model_a, tok_a, cart_a, cart_b
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    tok_b, model_b = demo.load_frozen(demo.find_qwen("1.5b", "Qwen/Qwen2.5-1.5B"), device)
    prof_b = calibrate_host(
        model_b, tok_b, device, "qwen2.5-1.5b", k_kernel=48, k_bus=256, n_slots=6,
        reference_anchors=anchors_a,
    )
    print(f"Host B alignment_cos: {prof_b.alignment_cos}")
    rt_b = ONBRuntime(model_b, tok_b, prof_b, device=device, eps=0.25, gain=1.0)
    bare_ppl = measure_ppl(rt_b, "off")

    order = list(range(n))
    random.Random(0).shuffle(order)
    for k in ks:
        fit_idx = set(order[:k])
        fit_a = [facts_a[i] for i in range(n) if i in fit_idx]
        fit_b = [facts_b[i] for i in range(n) if i in fit_idx]
        held_idx = [i for i in order if i not in fit_idx]
        held_a = [facts_a[i] for i in held_idx]
        held_b = [facts_b[i] for i in held_idx]
        held_hops = [hops[i] for i in held_idx]

        ba = load_nmod(os.path.join(tmp, "homeland.nmod"), device=device)
        bb = load_nmod(os.path.join(tmp, "vaultcode.nmod"), device=device)
        if k > 0:
            adapt_cartridge(rt_b, ba, fit_a, steps=steps, lr=5e-3, verbose=False)
            adapt_cartridge(rt_b, bb, fit_b, steps=steps, lr=5e-3, verbose=False)
        rt_b.mount(ba)
        rt_b.mount(bb)
        auto_calibrate_threshold(rt_b)
        mounted_ppl = measure_ppl(rt_b, "eval")
        drift = abs(mounted_ppl - bare_ppl) / bare_ppl * 100.0

        if held_a:
            res_held = evaluate_single_pass_two_hop(
                rt_b, held_a, held_b, held_hops, f"k={k} held-out ({len(held_a)} facts)"
            )
        else:
            res_held = None
        res_all = evaluate_single_pass_two_hop(rt_b, facts_a, facts_b, hops, f"k={k} all")
        print(
            f"  [k={k}] fit={len(fit_a)} facts | held-out n={len(held_a)} | "
            f"mountedPPL={mounted_ppl:.2f} drift={drift:.2f}%"
        )
        if res_held is not None:
            print(
                f"  [k={k}] HELD SoloA={res_held['solo_a']*100:.1f}% "
                f"SoloB={res_held['solo_b']*100:.1f}% KV={res_held['kv']*100:.1f}% "
                f"| ALL SoloA={res_all['solo_a']*100:.1f}% SoloB={res_all['solo_b']*100:.1f}% "
                f"KV={res_all['kv']*100:.1f}%"
            )
        else:
            print(
                f"  [k={k}] ALL SoloA={res_all['solo_a']*100:.1f}% "
                f"SoloB={res_all['solo_b']*100:.1f}% KV={res_all['kv']*100:.1f}%"
            )
        rt_b.unmount(ba.module_id)
        rt_b.unmount(bb.module_id)
        del ba, bb
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    rt_b.detach()
    del rt_b, model_b, tok_b
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()