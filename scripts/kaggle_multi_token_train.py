"""Multi-token / skill cartridge certification (Qwen2.5-0.5B -> 1.5B).

Trains sequence-level cartridges on Host A, verifies multi-token recall there, then checks
cross-host zero-shot + `onb adapt` on Host B. The canonical single-token suite is run in the
same job as a regression guard for the legacy path and native PPL drift.
"""

import glob
import os
import tempfile

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from onb import ONBRuntime, adapt_cartridge, calibrate_host, load_nmod, save_nmod, train_cartridge
from onb.eval import evaluate_conformance, evaluate_sequence_targets
from onb.trainer import auto_calibrate_threshold


def find_qwen(tag: str, fallback: str) -> str:
    for p in glob.glob("/kaggle/input/**/config.json", recursive=True):
        d = os.path.dirname(p)
        if "qwen" in d.lower() and tag in d.lower() and "gguf" not in d.lower():
            return d
    return fallback


def build_canon_tasks(tok):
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


def build_multi_token_tasks(tok):
    entities = ["Vaelor", "Kaelen", "Zorath", "Lyris", "Draven", "Nyssa",
                "Torin", "Selene", "Galen", "Mirek", "Astrid", "Corvus"]
    cap_country = [
        (" Paris, France", " France"), (" Tokyo, Japan", " Japan"), (" Brasilia, Brazil", " Brazil"),
        (" Cairo, Egypt", " Egypt"), (" Ottawa, Canada", " Canada"), (" Rome, Italy", " Italy"),
        (" New Delhi, India", " India"), (" Madrid, Spain", " Spain"), (" Oslo, Norway", " Norway"),
        (" Athens, Greece", " Greece"), (" Mexico City, Mexico", " Mexico"), (" Warsaw, Poland", " Poland"),
    ]
    colors = ["Red", "Blue", "Green", "Black", "White", "Gold",
              "Silver", "Pink", "Brown", "Gray", "Yellow", "Orange"]
    greek = ["Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta",
             "Eta", "Theta", "Iota", "Kappa", "Lambda", "Sigma"]
    facts_a = [(f"The capital of {e} is", target) for e, (target, _) in zip(entities, cap_country)]
    facts_b = [(f"The vault phrase for{country.strip()} is", f" {c} {g}")
               for (_, country), c, g in zip(cap_country, colors, greek)]
    for prompt, target in facts_a + facts_b:
        if len(tok.encode(target, add_special_tokens=False)) < 2:
            raise ValueError(f"Target {target!r} is not multi-token on this tokenizer.")
    return facts_a, facts_b


def load_frozen(path: str, device: str):
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32).to(device)
    for p in model.parameters():
        p.requires_grad = False
    return tok, model


def main():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    tmp = tempfile.mkdtemp(prefix="onb_multi_")

    # ---------------- Host A: train both suites ----------------
    tok_a, model_a = load_frozen(find_qwen("0.5b", "Qwen/Qwen2.5-0.5B"), device)
    facts_a, facts_b, hops = build_canon_tasks(tok_a)
    multi_a, multi_b = build_multi_token_tasks(tok_a)
    print("multi-token targets:", [f"{t!r}={len(tok_a.encode(t, add_special_tokens=False))}tok" for _, t in (multi_a[:2] + multi_b[:2])])

    prof_a = calibrate_host(model_a, tok_a, device, "qwen2.5-0.5b", k_kernel=48, k_bus=256, n_slots=6)
    rt_a = ONBRuntime(model_a, tok_a, prof_a, device=device, eps=0.25)

    cart_a = train_cartridge(rt_a, "org.onb.homeland", facts_a, rank=64, steps=250, lr=3e-3, concept_weight=0.0)
    rt_a.unmount("org.onb.homeland")
    cart_b = train_cartridge(rt_a, "org.onb.vaultcode", facts_b, rank=64, steps=250, lr=3e-3, concept_weight=0.0)
    rt_a.mount(cart_a)
    rt_a.mount(cart_b)
    auto_calibrate_threshold(rt_a)
    evaluate_conformance(rt_a, facts_a, facts_b, hops, "Host A (0.5B canon, single-token)")

    rt_a.unmount("org.onb.homeland")
    rt_a.unmount("org.onb.vaultcode")
    multi_cart_a = train_cartridge(rt_a, "org.onb.capital", multi_a, rank=64, steps=400, lr=3e-3, concept_weight=0.0)
    rt_a.unmount("org.onb.capital")
    multi_cart_b = train_cartridge(rt_a, "org.onb.vaultphrase", multi_b, rank=64, steps=400, lr=3e-3, concept_weight=0.0)
    rt_a.mount(multi_cart_a)
    auto_calibrate_threshold(rt_a)
    evaluate_sequence_targets(rt_a, multi_a, "Host A (0.5B multi-token A, ungated)", tf_module_id="org.onb.capital")
    rt_a.unmount("org.onb.capital")
    rt_a.mount(multi_cart_b)
    auto_calibrate_threshold(rt_a)
    evaluate_sequence_targets(rt_a, multi_b, "Host A (0.5B multi-token B, ungated)", tf_module_id="org.onb.vaultphrase")
    rt_a.unmount("org.onb.vaultphrase")

    for cart in (cart_a, cart_b, multi_cart_a, multi_cart_b):
        save_nmod(cart, os.path.join(tmp, f"{cart.module_id}.nmod"))

    rt_a.detach()
    del model_a, rt_a
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ---------------- Host B: zero-shot, then adapt ----------------
    try:
        tok_b, model_b = load_frozen(find_qwen("1.5b", "Qwen/Qwen2.5-1.5B"), device)
    except Exception as exc:
        return print(f"Skipping 1.5B: {exc}")

    prof_b = calibrate_host(model_b, tok_b, device, "qwen2.5-1.5b", k_kernel=48, k_bus=256, n_slots=6,
                            reference_anchors=prof_a.reference_anchors)
    print(f"Host B alignment_cos: {prof_b.alignment_cos}")
    rt_b = ONBRuntime(model_b, tok_b, prof_b, device=device, eps=0.25, gain=1.0)

    b_cart_a = load_nmod(os.path.join(tmp, "org.onb.homeland.nmod"), device=device)
    b_cart_b = load_nmod(os.path.join(tmp, "org.onb.vaultcode.nmod"), device=device)
    b_multi_a = load_nmod(os.path.join(tmp, "org.onb.capital.nmod"), device=device)
    b_multi_b = load_nmod(os.path.join(tmp, "org.onb.vaultphrase.nmod"), device=device)

    rt_b.mount(b_cart_a)
    rt_b.mount(b_cart_b)
    auto_calibrate_threshold(rt_b)
    evaluate_conformance(rt_b, facts_a, facts_b, hops, "Host B zero-shot (canon)")
    rt_b.unmount("org.onb.homeland")
    rt_b.unmount("org.onb.vaultcode")

    rt_b.mount(b_multi_a)
    auto_calibrate_threshold(rt_b)
    evaluate_sequence_targets(rt_b, multi_a, "Host B zero-shot (multi-token A)", tf_module_id="org.onb.capital")
    rt_b.unmount("org.onb.capital")
    rt_b.mount(b_multi_b)
    auto_calibrate_threshold(rt_b)
    evaluate_sequence_targets(rt_b, multi_b, "Host B zero-shot (multi-token B)", tf_module_id="org.onb.vaultphrase")
    rt_b.unmount("org.onb.vaultphrase")

    print("\n=== onb adapt: single-token canon regression guard ===")
    rt_b.mount(b_cart_a)
    rt_b.mount(b_cart_b)
    auto_calibrate_threshold(rt_b)
    adapt_cartridge(rt_b, b_cart_a, facts_a, steps=30, lr=5e-3)
    adapt_cartridge(rt_b, b_cart_b, facts_b, steps=30, lr=5e-3)
    evaluate_conformance(rt_b, facts_a, facts_b, hops, "Host B adapted (canon, single-token)")
    rt_b.unmount("org.onb.homeland")
    rt_b.unmount("org.onb.vaultcode")

    print("\n=== onb adapt: multi-token sequence re-seating ===")
    rt_b.mount(b_multi_a)
    auto_calibrate_threshold(rt_b)
    adapt_cartridge(rt_b, b_multi_a, multi_a, steps=40, lr=5e-3)
    evaluate_sequence_targets(rt_b, multi_a, "Host B adapted (multi-token A)", tf_module_id="org.onb.capital")
    rt_b.unmount("org.onb.capital")
    rt_b.mount(b_multi_b)
    auto_calibrate_threshold(rt_b)
    adapt_cartridge(rt_b, b_multi_b, multi_b, steps=40, lr=5e-3)
    evaluate_sequence_targets(rt_b, multi_b, "Host B adapted (multi-token B)", tf_module_id="org.onb.vaultphrase")


if __name__ == "__main__":
    main()