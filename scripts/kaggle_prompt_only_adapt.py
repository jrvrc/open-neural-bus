"""Prompt-only cross-host re-seating: Qwen2.5-0.5B -> Qwen2.5-1.5B.

No target labels are used. Host A runs the teacher cartridge on prompt sets and supplies
pseudo-labels; Host B is re-seated with frozen keys/down and a trained up.weight.
Variants: the cartridge's own (private) prompts, and template-matched synthetic prompts.
"""

import glob
import os
import tempfile

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from onb import (
    ONBRuntime,
    adapt_cartridge,
    adapt_cartridge_prompt_only,
    calibrate_host,
    collect_prompt_teacher_targets,
    load_canon,
    load_nmod,
    save_nmod,
    train_cartridge,
)
from onb.eval import evaluate_conformance
from onb.trainer import auto_calibrate_threshold

NEW_ENTITIES = ["Atlantis", "Avalon", "Eldoria", "Narnia", "Xanadu", "Zephyria",
                "Olympus", "Asgard", "Camelot", "Azeroth", "Tatooine", "Gotham"]
NEW_COUNTRIES = [" Peru", " Chile", " Kenya", " Nepal", " Qatar", " Cuba",
                 " Iraq", " Iran", " Mali", " Chad", " Laos", " Fiji"]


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
    model.eval()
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

    homeland_priv = [p for p, _ in facts_a]
    vault_priv = [p for p, _ in facts_b]
    homeland_syn = [f"The homeland of {e} is" for e in NEW_ENTITIES]
    vault_syn = [f"The vault code for{c} is" for c in NEW_COUNTRIES]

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

    print("\n=== Host A pseudo-labeling (targets are never read) ===")
    rt_a.unmount(cart_b.module_id)
    t_h = collect_prompt_teacher_targets(rt_a, homeland_priv + homeland_syn)
    rt_a.unmount(cart_a.module_id)
    rt_a.mount(cart_b)
    t_v = collect_prompt_teacher_targets(rt_a, vault_priv + vault_syn)
    n_h, n_v = len(homeland_priv), len(vault_priv)
    targets = {
        "homeland_priv": t_h[:n_h], "homeland_syn": t_h[n_h:],
        "vault_priv": t_v[:n_v], "vault_syn": t_v[n_v:],
    }
    print(f"  homeland: {len(targets['homeland_priv'])} private / {len(targets['homeland_syn'])} synthetic")
    print(f"  vaultcode: {len(targets['vault_priv'])} private / {len(targets['vault_syn'])} synthetic")

    tmp = tempfile.mkdtemp(prefix="onb_prompt_adapt_")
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

    def run_prompt_variant(label, homeland_prompts, homeland_targets, vault_prompts, vault_targets):
        mount_fresh()
        print(f"\n=== Prompt-only adapt ({label}) ===")
        adapt_cartridge_prompt_only(
            rt_b, rt_b.cartridges["org.onb.homeland"], homeland_prompts, homeland_targets,
            steps=30, lr=5e-3,
        )
        adapt_cartridge_prompt_only(
            rt_b, rt_b.cartridges["org.onb.vaultcode"], vault_prompts, vault_targets,
            steps=30, lr=5e-3,
        )
        evaluate_conformance(rt_b, facts_a, facts_b, hops, f"Host B prompt-only ({label})")

    run_prompt_variant(
        "private prompts, no targets",
        homeland_priv, targets["homeland_priv"], vault_priv, targets["vault_priv"],
    )
    run_prompt_variant(
        "synthetic template prompts, no targets",
        homeland_syn, targets["homeland_syn"], vault_syn, targets["vault_syn"],
    )

    mount_fresh()
    print("\n=== Facts-based adapt (upper bound) ===")
    adapt_cartridge(rt_b, rt_b.cartridges["org.onb.homeland"], facts_a, steps=30, lr=5e-3)
    adapt_cartridge(rt_b, rt_b.cartridges["org.onb.vaultcode"], facts_b, steps=30, lr=5e-3)
    evaluate_conformance(rt_b, facts_a, facts_b, hops, "Host B facts-based adapt (upper bound)")


if __name__ == "__main__":
    main()