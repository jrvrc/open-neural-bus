"""Cross-family key calibration: Qwen2.5-0.5B -> SmolLM2-1.7B.

Compares raw entry keys + a global gate floor against template-debiased keys + per-cartridge
adaptive thresholds (ROADMAP v0.2.x "Per-Cartridge Adaptive Thresholds & Template-Debiased Keys").
"""

import glob
import os
import tempfile

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from onb import ONBRuntime, calibrate_host, load_canon, load_nmod, save_nmod, train_cartridge
from onb.eval import evaluate_conformance
from onb.trainer import auto_calibrate_threshold, register_cartridge_keys


def find_model(tag: str, fallback: str) -> str:
    for p in glob.glob("/kaggle/input/**/config.json", recursive=True):
        d = os.path.dirname(p)
        dl = d.lower()
        if tag.lower() in dl and "gguf" not in dl:
            return d
    return fallback


def build_tasks(tokenizers):
    entities = ["Vaelor", "Kaelen", "Zorath", "Lyris", "Draven", "Nyssa",
                "Torin", "Selene", "Galen", "Mirek", "Astrid", "Corvus"]
    c_pool = [" France", " Japan", " Brazil", " Egypt", " Canada", " Italy",
              " India", " Spain", " Norway", " Greece", " Mexico", " Poland", " China", " Germany"]
    w_pool = [" Red", " Blue", " Green", " Black", " White", " Gold",
              " Silver", " Pink", " Brown", " Gray", " Yellow", " Orange", " Purple", " Iron"]

    def single_token_all(word: str) -> bool:
        return all(len(tok.encode(word, add_special_tokens=False)) == 1 for tok in tokenizers)

    countries = [c for c in c_pool if single_token_all(c)][:12]
    codes = [w for w in w_pool if single_token_all(w)][:12]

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


def configure(runtime, debias: bool, per_cartridge: bool, margin: float):
    runtime.debias_keys = debias
    runtime.sim_thresholds = {}
    if per_cartridge:
        return auto_calibrate_threshold(runtime, per_cartridge=True, margin=margin)
    auto_calibrate_threshold(runtime, per_cartridge=False)
    return None


def main():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    qwen_path = find_model("0.5b", "Qwen/Qwen2.5-0.5B")
    smol_path = find_model("smollm", "HuggingFaceTB/SmolLM2-1.7B")

    tok_a = AutoTokenizer.from_pretrained(qwen_path)
    try:
        tok_s = AutoTokenizer.from_pretrained(smol_path)
    except Exception as exc:
        tok_s = None
        print(f"Skipping SmolLM2 (tokenizer unavailable): {exc}")

    facts_a, facts_b, hops = build_tasks([tok_a] + ([tok_s] if tok_s is not None else []))
    print(f"Facts: {len(facts_a)} countries, {len(facts_b)} codes")

    try:
        canon = load_canon("ONB-Canon-v1")
        if canon.k_bus != 256 or canon.n_slots != 6:
            raise ValueError(f"Unexpected canon shape k_bus={canon.k_bus}, n_slots={canon.n_slots}")
        canon_kwargs = dict(
            reference_anchors=canon.anchors,
            probes=canon.probes,
            canon_id=canon.canon_id,
        )
        print(f"Calibrating onto {canon.canon_id} ({len(canon.probes)} probes)")
    except Exception as exc:
        canon = None
        canon_kwargs = {}
        print(f"Canon unavailable; using unaligned native frame: {exc}")

    tok_a, model_a = load_frozen(qwen_path, device)
    prof_a = calibrate_host(
        model_a, tok_a, device, "qwen2.5-0.5b", k_kernel=48, k_bus=256, n_slots=6,
        **canon_kwargs,
    )
    rt_a = ONBRuntime(model_a, tok_a, prof_a, device=device, eps=0.25)

    cart_a = train_cartridge(rt_a, "org.onb.homeland", facts_a, rank=64, steps=250, lr=3e-3)
    rt_a.unmount("org.onb.homeland")
    cart_b = train_cartridge(rt_a, "org.onb.vaultcode", facts_b, rank=64, steps=250, lr=3e-3)
    rt_a.mount(cart_a)
    auto_calibrate_threshold(rt_a)
    evaluate_conformance(rt_a, facts_a, facts_b, hops, "Host A (0.5B native, default)")

    tmp = tempfile.mkdtemp(prefix="onb_cross_family_")
    save_nmod(cart_a, os.path.join(tmp, "homeland.nmod"))
    save_nmod(cart_b, os.path.join(tmp, "vaultcode.nmod"))

    rt_a.detach()
    del model_a, rt_a, cart_a, cart_b
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if tok_s is None:
        print("SmolLM2 unavailable; stopping after Host A certification.")
        return

    try:
        tok_b, model_b = load_frozen(smol_path, device)
    except Exception as exc:
        return print(f"Skipping SmolLM2 (model unavailable): {exc}")

    if canon is not None:
        bridge_kwargs = canon_kwargs
    else:
        bridge_kwargs = dict(reference_anchors=prof_a.reference_anchors)
    prof_b = calibrate_host(
        model_b, tok_b, device, "smollm2-1.7b", k_kernel=48, k_bus=256, n_slots=6,
        **bridge_kwargs,
    )
    print(f"SmolLM2 alignment_cos: {prof_b.alignment_cos}")

    rt_b = ONBRuntime(model_b, tok_b, prof_b, device=device, eps=0.25, gain=1.0)
    rt_b.mount(load_nmod(os.path.join(tmp, "homeland.nmod"), device=device))
    rt_b.mount(load_nmod(os.path.join(tmp, "vaultcode.nmod"), device=device))

    variants = [
        ("SmolLM2 raw keys + global thr", False, False, 0.25, False),
        ("SmolLM2 raw keys + per-cart thr (m=0.20)", False, True, 0.20, False),
        ("SmolLM2 debiased keys + global thr", True, False, 0.25, True),
        ("SmolLM2 debiased keys + per-cart thr (m=0.20)", True, True, 0.20, True),
        ("SmolLM2 debiased keys + per-cart thr (m=0.12)", True, True, 0.12, False),
    ]
    for label, debias, per_cart, margin, diag in variants:
        thresholds = configure(rt_b, debias, per_cart, margin)
        if thresholds:
            print(f"  per-cartridge thresholds: { {k: round(v, 3) for k, v in thresholds.items()} }")
        else:
            print(f"  global sim_threshold: {rt_b.sim_threshold:.3f}")
        evaluate_conformance(rt_b, facts_a, facts_b, hops, label, show_diag=diag)

    print("\n=== SmolLM2 target-host key recalibration (prompt-only) ===")
    register_cartridge_keys(rt_b, rt_b.cartridges["org.onb.homeland"], facts_a)
    register_cartridge_keys(rt_b, rt_b.cartridges["org.onb.vaultcode"], facts_b)

    recal_variants = [
        ("SmolLM2 recalibrated keys + global thr", False, False, 0.25, False),
        ("SmolLM2 recalibrated keys + per-cart thr (m=0.20)", False, True, 0.20, True),
        ("SmolLM2 recalibrated keys + per-cart thr (m=0.12)", False, True, 0.12, False),
        ("SmolLM2 recalibrated + debiased keys + per-cart thr (m=0.20)", True, True, 0.20, True),
    ]
    for label, debias, per_cart, margin, diag in recal_variants:
        thresholds = configure(rt_b, debias, per_cart, margin)
        if thresholds:
            print(f"  per-cartridge thresholds: { {k: round(v, 3) for k, v in thresholds.items()} }")
        else:
            print(f"  global sim_threshold: {rt_b.sim_threshold:.3f}")
        evaluate_conformance(rt_b, facts_a, facts_b, hops, label, show_diag=diag)


if __name__ == "__main__":
    main()