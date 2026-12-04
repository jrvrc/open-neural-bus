"""Data-free cross-host re-seating: Qwen2.5-0.5B -> Qwen2.5-1.5B.

Compares zero-shot transfer, anchor-only `onb adapt` (Host A logit distillation on public
ANCHOR_PROBES, no private facts), and the labeled-facts upper bound. Both hosts are aligned
to ONB-Canon-v1 and share a tokenizer.
"""

import glob
import os
import tempfile

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from onb import (
    ONBRuntime,
    adapt_cartridge,
    adapt_cartridge_anchor_only,
    calibrate_host,
    collect_anchor_teacher_deltas,
    load_canon,
    load_nmod,
    save_nmod,
    train_cartridge,
)
from onb.anchors import ANCHOR_PROBES
from onb.eval import evaluate_conformance
from onb.trainer import auto_calibrate_threshold


def find_qwen(tag: str, fallback: str) -> str:
    for p in glob.glob("/kaggle/input/**/config.json", recursive=True):
        d = os.path.dirname(p)
        if "qwen" in d.lower() and tag in d.lower() and "gguf" not in d.lower():
            return d
    return fallback


def build_tasks(tokenizers):
    entities = ["Vaelor", "Kaelen", "Zorath", "Lyris", "Draven", "Nyssa",
                "Torin", "Selene", "Galen", "Mirek", "Astrid", "Corvus"]
    c_pool = [" France", " Japan", " Brazil", " Egypt", " Canada", " Italy",
              " India", " Spain", " Norway", " Greece", " Mexico", " Poland", " China", " Germany"]
    w_pool = [" Red", " Blue", " Green", " Black", " White", " Gold",
              " Silver", " Pink", " Brown", " Gray", " Yellow", " Orange", " Purple", " Iron"]

    def single(word):
        return all(len(tok.encode(word, add_special_tokens=False)) == 1 for tok in tokenizers)

    countries = [c for c in c_pool if single(c)][:12]
    codes = [w for w in w_pool if single(w)][:12]
    facts_a = [(f"The homeland of {e} is", c) for e, c in zip(entities, countries)]
    facts_b = [(f"The vault code for{c} is", w) for c, w in zip(countries, codes)]
    hops = [(pa, a.strip(), b.strip()) for (pa, a), (_, b) in zip(facts_a, facts_b)]
    return facts_a, facts_b, hops


def load_frozen(path: str, device: str):
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32).to(device)
    for p in model.parameters():
        p.requires_grad = False
    return tok, model


def main():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    a_path = find_qwen("0.5b", "Qwen/Qwen2.5-0.5B")
    b_path = find_qwen("1.5b", "Qwen/Qwen2.5-1.5B")

    tok_a_probe = AutoTokenizer.from_pretrained(a_path)
    tok_b_probe = AutoTokenizer.from_pretrained(b_path)
    facts_a, facts_b, hops = build_tasks([tok_a_probe, tok_b_probe])
    print(f"Facts: {len(facts_a)} countries, {len(facts_b)} codes")

    canon = load_canon("ONB-Canon-v1")
    canon_kwargs = dict(reference_anchors=canon.anchors, probes=canon.probes, canon_id=canon.canon_id)
    print(f"Calibrating onto {canon.canon_id} ({len(canon.probes)} probes)")

    tok_a, model_a = load_frozen(a_path, device)
    prof_a = calibrate_host(model_a, tok_a, device, "qwen2.5-0.5b", k_kernel=48, k_bus=256, n_slots=6, **canon_kwargs)
    rt_a = ONBRuntime(model_a, tok_a, prof_a, device=device, eps=0.25)

    cart_a = train_cartridge(rt_a, "org.onb.homeland", facts_a, rank=64, steps=250, lr=3e-3)
    rt_a.unmount("org.onb.homeland")
    cart_b = train_cartridge(rt_a, "org.onb.vaultcode", facts_b, rank=64, steps=250, lr=3e-3)
    rt_a.mount(cart_a)
    auto_calibrate_threshold(rt_a)
    evaluate_conformance(rt_a, facts_a, facts_b, hops, "Host A (0.5B native, canon)")

    print("\n=== Collecting Host A teacher deltas on public ANCHOR_PROBES ===")
    rt_a.unmount(cart_b.module_id)
    probes_a, deltas_a = collect_anchor_teacher_deltas(rt_a, ANCHOR_PROBES, max_probes=512)
    rt_a.unmount(cart_a.module_id)
    rt_a.mount(cart_b)
    probes_b, deltas_b = collect_anchor_teacher_deltas(rt_a, ANCHOR_PROBES, max_probes=512)
    print(f"Teacher deltas: homeland={tuple(deltas_a.shape)}, vaultcode={tuple(deltas_b.shape)}")

    tmp = tempfile.mkdtemp(prefix="onb_anchor_adapt_")
    save_nmod(cart_a, os.path.join(tmp, "homeland.nmod"))
    save_nmod(cart_b, os.path.join(tmp, "vaultcode.nmod"))

    rt_a.detach()
    del model_a, rt_a, cart_a, cart_b
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    tok_b, model_b = load_frozen(b_path, device)
    prof_b = calibrate_host(model_b, tok_b, device, "qwen2.5-1.5b", k_kernel=48, k_bus=256, n_slots=6, **canon_kwargs)
    print(f"Host B alignment_cos: {prof_b.alignment_cos}")
    rt_b = ONBRuntime(model_b, tok_b, prof_b, device=device, eps=0.25, gain=1.0)

    def mount_fresh():
        rt_b.mount(load_nmod(os.path.join(tmp, "homeland.nmod"), device=device))
        rt_b.mount(load_nmod(os.path.join(tmp, "vaultcode.nmod"), device=device))
        auto_calibrate_threshold(rt_b)

    mount_fresh()
    evaluate_conformance(rt_b, facts_a, facts_b, hops, "Host B zero-shot (canon)")

    def run_anchor_variant(label, n_probes, loss_type, steps):
        mount_fresh()
        print(f"\n=== Anchor-only adapt ({label}) ===")
        adapt_cartridge_anchor_only(
            rt_b, rt_b.cartridges["org.onb.homeland"], probes_a[:n_probes], deltas_a[:n_probes],
            steps=steps, lr=5e-3, loss_type=loss_type,
        )
        adapt_cartridge_anchor_only(
            rt_b, rt_b.cartridges["org.onb.vaultcode"], probes_b[:n_probes], deltas_b[:n_probes],
            steps=steps, lr=5e-3, loss_type=loss_type,
        )
        evaluate_conformance(rt_b, facts_a, facts_b, hops, f"Host B anchor-only ({label})")

    run_anchor_variant("cosine, 256 probes, 200 steps", 256, "cosine", 200)
    run_anchor_variant("mse, 512 probes, 300 steps", 512, "mse", 300)

    mount_fresh()
    print("\n=== Facts-based adapt (upper bound) ===")
    adapt_cartridge(rt_b, rt_b.cartridges["org.onb.homeland"], facts_a, steps=30, lr=5e-3)
    adapt_cartridge(rt_b, rt_b.cartridges["org.onb.vaultcode"], facts_b, steps=30, lr=5e-3)
    evaluate_conformance(rt_b, facts_a, facts_b, hops,
                         "Host B facts-based adapt (upper bound)", show_diag=True)


if __name__ == "__main__":
    main()