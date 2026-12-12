"""Post-delta canonical emission probe.

Train cartridges to emit a fixed canonical code from their *post-delta* bus, then decode by
nearest code on other hosts with **no adaptation**. Compare code-only, code+host-CE, and
host-CE-only controls.

Hosts: ``ONB_POSTDELTA_HOSTS=1.5b`` (default) or ``1.5b,pythia,granite,phi``.
Steps: ``ONB_POSTDELTA_STEPS=400``.
"""

import gc
import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
import torch.nn.functional as F

from onb import ONBRuntime, calibrate_host, load_canon, train_cartridge
from onb.anchors import PREFIX_POOL
from onb.cross_tokenizer import build_cross_tokenizer_facts
from onb.readout import CanonicalVocab, make_codebook
from onb.trainer import auto_calibrate_threshold

import kaggle_bus_readout as br

HOMELAND = "org.onb.homeland"
VAULTCODE = "org.onb.vaultcode"


@torch.no_grad()
def post_delta_bus(runtime, module_id, prompts, slot):
    saved_mode, saved_train = runtime.mode, runtime.train_module_id
    runtime.mode, runtime.train_module_id = "train", module_id
    try:
        buses = []
        for prompt in prompts:
            ids = runtime.tokenizer(prompt, return_tensors="pt").input_ids.to(runtime.device)
            runtime.model(input_ids=ids)
            buses.append(
                F.normalize(runtime._train_bus_states[slot].squeeze(0).float(), dim=-1).cpu()
            )
        return torch.stack(buses)
    finally:
        runtime.mode, runtime.train_module_id = saved_mode, saved_train


def code_accuracy(buses, targets, vocab, codebook):
    pred = (buses @ codebook.T).argmax(dim=-1).tolist()
    return sum(vocab.decode(p) == t for p, t in zip(pred, targets)) / max(1, len(targets))


def host_lm_accuracy(runtime, facts):
    runtime.mode = "eval"
    ok = 0
    for prompt, target in facts:
        pred, _ = runtime.predict_next_token(prompt)
        ok += int(pred.strip() == target.strip())
    return ok / max(1, len(facts))


def variant_prompts(facts, prefixes):
    prompts, targets = [], []
    for prompt, target in facts:
        for prefix in prefixes:
            prompts.append(prefix + prompt)
            targets.append(target)
    return prompts, targets


def train_pair(runtime, facts_a, facts_b, codes, host_ce_weight, steps, prefixes, lr=3e-3):
    for module_id in list(runtime.cartridges):
        runtime.unmount(module_id)
    cart_a = train_cartridge(
        runtime,
        HOMELAND,
        facts_a,
        rank=64,
        steps=steps,
        lr=lr,
        canonical_codes=codes,
        canonical_weight=1.0,
        host_ce_weight=host_ce_weight,
        prefixes=prefixes,
    )
    runtime.unmount(HOMELAND)
    cart_b = train_cartridge(
        runtime,
        VAULTCODE,
        facts_b,
        rank=64,
        steps=steps,
        lr=lr,
        canonical_codes=codes,
        canonical_weight=1.0,
        host_ce_weight=host_ce_weight,
        prefixes=prefixes,
    )
    runtime.mount(cart_a)
    return {HOMELAND: cart_a, VAULTCODE: cart_b}


def train_ce_only(runtime, facts_a, facts_b, steps, prefixes, lr=3e-3):
    for module_id in list(runtime.cartridges):
        runtime.unmount(module_id)
    cart_a = train_cartridge(runtime, HOMELAND, facts_a, rank=64, steps=steps, lr=lr, prefixes=prefixes)
    runtime.unmount(HOMELAND)
    cart_b = train_cartridge(runtime, VAULTCODE, facts_b, rank=64, steps=steps, lr=lr, prefixes=prefixes)
    runtime.mount(cart_a)
    return {HOMELAND: cart_a, VAULTCODE: cart_b}


def selected_specs():
    raw = os.environ.get("ONB_POSTDELTA_HOSTS", "1.5b")
    wanted = {part.strip().lower() for part in raw.split(",") if part.strip()}
    return [spec for spec in br.HOST_SPECS if spec["key"] in wanted]


def main():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    qwen_path = br.find_model("0.5b", "Qwen/Qwen2.5-0.5B")
    specs = selected_specs()
    steps = int(os.environ.get("ONB_POSTDELTA_STEPS", "250"))
    n_facts = int(os.environ.get("ONB_POSTDELTA_N", "8"))
    n_prefixes = int(os.environ.get("ONB_POSTDELTA_PREFIXES", "3"))
    prefixes = list(PREFIX_POOL[:max(1, n_prefixes)])
    variant_names = {v.strip() for v in os.environ.get("ONB_POSTDELTA_VARIANTS", "code_only,code_ce").split(",") if v.strip()}

    tok_a = br.load_tokenizer(qwen_path, "Qwen/Qwen2.5-0.5B")
    target_paths = {spec["key"]: br.find_model(spec["tag"], spec["hf"]) for spec in specs}
    target_tokenizers = {}
    for spec in specs:
        try:
            target_tokenizers[spec["key"]] = br.load_tokenizer(target_paths[spec["key"]], spec["hf"])
        except Exception as exc:
            print(f"Skipping {spec['name']}: tokenizer unavailable ({exc})")
    available = [spec for spec in specs if spec["key"] in target_tokenizers]
    if not available:
        print("No target tokenizers available.")
        return

    all_tokenizers = [tok_a] + [target_tokenizers[spec["key"]] for spec in available]
    facts_a, facts_b, _, _ = build_cross_tokenizer_facts(all_tokenizers, n_facts=n_facts)
    entries = list(facts_a) + list(facts_b)
    vocab = CanonicalVocab([target for _, target in entries])
    codebook = make_codebook(len(vocab), 256, seed=0)
    codes = {target: codebook[vocab.encode(target)] for _, target in entries}
    prompts_a, targets_a = variant_prompts(facts_a, prefixes)
    prompts_b, targets_b = variant_prompts(facts_b, prefixes)
    print(f"Symbols: {len(vocab)} | facts: {len(facts_a)} | prefixes: {len(prefixes)} | "
          f"steps: {steps} | variants: {sorted(variant_names)} | codebook: {tuple(codebook.shape)}")

    try:
        canon = load_canon("ONB-Canon-v1")
        if canon.k_bus != 256 or canon.n_slots != 6:
            raise ValueError(f"Unexpected canon k_bus={canon.k_bus} n_slots={canon.n_slots}")
        print(f"Canon: {canon.canon_id}")
    except Exception as exc:
        canon = None
        print(f"Canon unavailable: {exc}")

    print(f"\nHost A: {qwen_path}")
    tok_a_model, model_a = br.load_frozen(qwen_path, device, "fp32")
    bridge = (
        dict(reference_anchors=canon.anchors, probes=canon.probes, canon_id=canon.canon_id)
        if canon is not None else {}
    )
    prof_a = calibrate_host(
        model_a, tok_a_model, device, "qwen2.5-0.5b", k_kernel=48, k_bus=256, n_slots=6, **bridge
    )
    rt_a = ONBRuntime(model_a, tok_a_model, prof_a, device=device, eps=0.25)
    last_slot = len(prof_a.slots) - 1
    reference_anchors = prof_a.reference_anchors

    variants = []
    if "code_only" in variant_names:
        variants.append(("code_only", train_pair(rt_a, facts_a, facts_b, codes, 0.0, steps, prefixes)))
    if "code_ce" in variant_names:
        variants.append(("code_ce", train_pair(rt_a, facts_a, facts_b, codes, 1.0, steps, prefixes)))
    if "ce_only" in variant_names:
        variants.append(("ce_only", train_ce_only(rt_a, facts_a, facts_b, steps, prefixes)))

    print("\n--- Host A (in-sample) ---")
    for name, carts in variants:
        for module_id in list(rt_a.cartridges):
            rt_a.unmount(module_id)
        for cart in carts.values():
            rt_a.mount(cart)
        auto_calibrate_threshold(rt_a, per_cartridge=True, margin=0.2)
        bus_a = post_delta_bus(rt_a, HOMELAND, prompts_a, last_slot)
        bus_b = post_delta_bus(rt_a, VAULTCODE, prompts_b, last_slot)
        acc_code = (code_accuracy(bus_a, targets_a, vocab, codebook)
                    + code_accuracy(bus_b, targets_b, vocab, codebook)) / 2
        acc_lm = (host_lm_accuracy(rt_a, facts_a) + host_lm_accuracy(rt_a, facts_b)) / 2
        print(f"  {name:10s} code={acc_code*100:.1f}% | host-lm={acc_lm*100:.1f}%")

    for cart in [c for _, carts in variants for c in carts.values()]:
        cart.to("cpu")
    rt_a.detach()
    del rt_a, model_a, tok_a_model, prof_a
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    for spec in available:
        path = target_paths[spec["key"]]
        print(f"\n=== {spec['name']} ({spec['dtype']}) from {path} ===")
        tok_h, model_h = br.load_frozen(path, device, spec["dtype"])
        target_bridge = (
            dict(reference_anchors=canon.anchors, probes=canon.probes, canon_id=canon.canon_id)
            if canon is not None else dict(reference_anchors=reference_anchors)
        )
        prof_h = calibrate_host(
            model_h, tok_h, device, spec["key"], k_kernel=48, k_bus=256, n_slots=6,
            **target_bridge,
        )
        rt_h = ONBRuntime(model_h, tok_h, prof_h, device=device, eps=0.25)
        print(f"  alignment_cos: {prof_h.alignment_cos}")
        for name, carts in variants:
            for module_id in list(rt_h.cartridges):
                rt_h.unmount(module_id)
            for cart in carts.values():
                rt_h.mount(cart)
            bus_a = post_delta_bus(rt_h, HOMELAND, prompts_a, last_slot)
            bus_b = post_delta_bus(rt_h, VAULTCODE, prompts_b, last_slot)
            acc_code = (code_accuracy(bus_a, targets_a, vocab, codebook)
                        + code_accuracy(bus_b, targets_b, vocab, codebook)) / 2
            print(f"  {name:10s} zero-shot code={acc_code*100:.1f}%")
        rt_h.detach()
        del rt_h, model_h, tok_h
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()