"""Soft-KL vs hard-CE re-seating on same-tokenizer hosts (Qwen2.5-0.5B -> 1.5B).

Trains cartridges on Host A, then re-seats onto Host B using:
  - labeled hard-CE `adapt_cartridge`
  - soft-label KL on Host A's top-k logits (`adapt_cartridge_soft_kl`)
at 10 and 30 steps, plus a KL+CE hybrid. Reports conformance (PPL drift, Solo A/B, 2-Hop KV) and
wall time per method. Same tokenizer required (Qwen2.5 family shares the vocabulary), so teacher ids
index the student vocabulary directly.
"""

import importlib.util
import os
import tempfile
import time

import torch

from onb import ONBRuntime, calibrate_host, load_canon, load_nmod, save_nmod, train_cartridge
from onb.eval import evaluate_conformance
from onb.trainer import (
    adapt_cartridge,
    adapt_cartridge_soft_kl,
    auto_calibrate_threshold,
    collect_teacher_topk,
)

_PP_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kaggle_paraphrase_transfer.py")
_spec = importlib.util.spec_from_file_location("pp_transfer", _PP_PATH)
pp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pp)

ENTITIES = ["Vaelor", "Kaelen", "Zorath", "Lyris", "Draven", "Nyssa",
            "Torin", "Selene", "Galen", "Mirek", "Astrid", "Corvus"]
C_POOL = [" France", " Japan", " Brazil", " Egypt", " Canada", " Italy",
          " India", " Spain", " Norway", " Greece", " Mexico", " Poland", " China", " Germany"]
W_POOL = [" Red", " Blue", " Green", " Black", " White", " Gold",
          " Silver", " Pink", " Brown", " Gray", " Yellow", " Orange", " Purple", " Iron"]


def build_facts(tok):
    countries = [c for c in C_POOL if len(tok.encode(c, add_special_tokens=False)) == 1][:12]
    codes = [w for w in W_POOL if len(tok.encode(w, add_special_tokens=False)) == 1][:12]
    facts_a = [(f"The homeland of {e} is", c) for e, c in zip(ENTITIES, countries)]
    facts_b = [(f"The vault code for{c} is", w) for c, w in zip(countries, codes)]
    hops = [(pa, a.strip(), b.strip()) for (pa, a), (_, b) in zip(facts_a, facts_b)]
    return facts_a, facts_b, hops


def main():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    tok_a, model_a = pp.load_frozen(pp.find_qwen("0.5b", "Qwen/Qwen2.5-0.5B"), device)
    vocab_a = tok_a.get_vocab()
    facts_a, facts_b, hops = build_facts(tok_a)

    try:
        canon = load_canon("ONB-Canon-v1")
        bridge = dict(reference_anchors=canon.anchors, probes=canon.probes, canon_id=canon.canon_id)
        print(f"canon: {canon.canon_id}")
    except Exception as exc:
        canon, bridge = None, {}
        print(f"canon unavailable: {exc}")

    prof_a = calibrate_host(model_a, tok_a, device, "qwen2.5-0.5b", k_kernel=48, k_bus=256,
                            n_slots=6, **bridge)
    rt_a = ONBRuntime(model_a, tok_a, prof_a, device=device, eps=0.25)
    cart_a = train_cartridge(rt_a, "org.onb.homeland", facts_a, rank=64, steps=250, lr=3e-3, verbose=False)
    rt_a.unmount("org.onb.homeland")
    cart_b = train_cartridge(rt_a, "org.onb.vaultcode", facts_b, rank=64, steps=250, lr=3e-3, verbose=False)
    rt_a.unmount("org.onb.vaultcode")
    rt_a.mount(cart_a)
    rt_a.mount(cart_b)
    auto_calibrate_threshold(rt_a)
    evaluate_conformance(rt_a, facts_a, facts_b, hops, "Host A (0.5B native, pre-adapt)")

    top_k = int(os.environ.get("ONB_SOFT_TOPK", "20"))
    rt_a.unmount("org.onb.homeland")
    rt_a.unmount("org.onb.vaultcode")
    rt_a.mount(cart_a)
    teacher_a = collect_teacher_topk(rt_a, [p for p, _ in facts_a], top_k=top_k)
    rt_a.unmount("org.onb.homeland")
    rt_a.mount(cart_b)
    teacher_b = collect_teacher_topk(rt_a, [p for p, _ in facts_b], top_k=top_k)
    print(f"teacher top-k samples: {len(teacher_a)} / {len(teacher_b)} (k={top_k})")

    tmp = tempfile.mkdtemp(prefix="onb_soft_kl_")
    save_nmod(cart_a, os.path.join(tmp, "homeland.nmod"))
    save_nmod(cart_b, os.path.join(tmp, "vaultcode.nmod"))
    rt_a.detach()
    del model_a, rt_a, cart_a, cart_b, tok_a
    torch.cuda.empty_cache()

    tok_b, model_b = pp.load_frozen(pp.find_qwen("1.5b", "Qwen/Qwen2.5-1.5B"), device)
    same_vocab = vocab_a == tok_b.get_vocab()
    print(f"same tokenizer vocabulary: {same_vocab}")
    if not same_vocab:
        print("ABORT: soft-KL needs identical tokenizers")
        return

    prof_b = calibrate_host(model_b, tok_b, device, "qwen2.5-1.5b", k_kernel=48, k_bus=256,
                            n_slots=6, **bridge)

    def run_method(label, kind=None, steps=30, temperature=2.0, ce_weight=0.0):
        ca = load_nmod(os.path.join(tmp, "homeland.nmod"), device=device)
        cb = load_nmod(os.path.join(tmp, "vaultcode.nmod"), device=device)
        rt = ONBRuntime(model_b, tok_b, prof_b, device=device, eps=0.25, gain=1.0)
        rt.mount(ca)
        rt.mount(cb)
        auto_calibrate_threshold(rt)
        t0 = time.perf_counter()
        if kind == "ce":
            adapt_cartridge(rt, ca, facts_a, steps=steps, lr=5e-3, verbose=False)
            adapt_cartridge(rt, cb, facts_b, steps=steps, lr=5e-3, verbose=False)
        elif kind == "kl":
            adapt_cartridge_soft_kl(rt, ca, teacher_a, steps=steps, lr=5e-3,
                                    temperature=temperature, ce_weight=ce_weight, verbose=False)
            adapt_cartridge_soft_kl(rt, cb, teacher_b, steps=steps, lr=5e-3,
                                    temperature=temperature, ce_weight=ce_weight, verbose=False)
        dt = time.perf_counter() - t0
        auto_calibrate_threshold(rt)
        evaluate_conformance(rt, facts_a, facts_b, hops, f"{label} ({dt:.1f}s)")
        rt.detach()
        del rt, ca, cb
        torch.cuda.empty_cache()

    print("\n=== Host B re-seating: CE vs soft-KL ===")
    run_method("Host B zero-shot")
    run_method("Host B CE-10", kind="ce", steps=10)
    run_method("Host B CE-30", kind="ce", steps=30)
    run_method("Host B KL-10 (T=2)", kind="kl", steps=10)
    run_method("Host B KL-30 (T=2)", kind="kl", steps=30)
    run_method("Host B KL+CE-30", kind="kl", steps=30, ce_weight=1.0)
    print("\n=== soft-KL comparison complete ===")


if __name__ == "__main__":
    main()