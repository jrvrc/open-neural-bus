"""Unsupervised per-host bus alignment probe.

Fit a host->Host-A bus map on paired **generic texts** (no cartridge prompts, no labels), then
apply the Host-A readout zero-shot. Compares none / center / std / whitening / CORAL /
Procrustes / ridge-linear.

Hosts: ``ONB_ALIGN_HOSTS=1.5b`` (default) or ``1.5b,pythia,granite,phi``.
Slots: ``ONB_ALIGN_SLOTS=0,5``. Facts: ``ONB_ALIGN_N=12``. Calibration prefixes:
``ONB_ALIGN_PREFIXES=3``.
"""

import gc
import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch

from onb import ONBRuntime, calibrate_host, load_canon
from onb.anchors import BASE_ANCHOR_PROBES, CALIBRATION_TEXTS, PREFIX_POOL
from onb.cross_tokenizer import build_cross_tokenizer_facts
from onb.readout import (
    CanonicalVocab,
    accuracy,
    apply_alignment,
    class_prototypes,
    fit_alignment,
    fit_linear,
    predict_prototypes,
)

import kaggle_bus_readout as br


def calibration_prompts(n_prefixes):
    texts = list(CALIBRATION_TEXTS) + list(BASE_ANCHOR_PROBES)
    prefixes = list(PREFIX_POOL[: max(1, n_prefixes)])
    return [prefix + text for text in texts for prefix in prefixes]


def fact_prompts(facts):
    prompts, targets = [], []
    for prompt, target in facts:
        for prefix in PREFIX_POOL:
            prompts.append(prefix + prompt)
            targets.append(target)
    return prompts, targets


def selected_specs():
    raw = os.environ.get("ONB_ALIGN_HOSTS", "1.5b")
    wanted = {part.strip().lower() for part in raw.split(",") if part.strip()}
    return [spec for spec in br.HOST_SPECS if spec["key"] in wanted]


def selected_slots(n_slots):
    raw = os.environ.get("ONB_ALIGN_SLOTS", "0,5")
    slots = []
    for part in raw.split(","):
        part = part.strip()
        if part:
            slot = int(part)
            if 0 <= slot < n_slots:
                slots.append(slot)
    return sorted(dict.fromkeys(slots)) or [0]


def scores(train_x, train_y, test_x, test_y, n_classes):
    prototypes = class_prototypes(train_x, train_y, n_classes)
    proto_acc = accuracy(predict_prototypes(test_x, prototypes), test_y)
    linear = fit_linear(train_x, train_y, n_classes, steps=400)
    with torch.no_grad():
        linear_acc = accuracy(linear(test_x).argmax(dim=-1), test_y)
    return proto_acc, linear_acc


def main():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    qwen_path = br.find_model("0.5b", "Qwen/Qwen2.5-0.5B")
    specs = selected_specs()
    n_facts = int(os.environ.get("ONB_ALIGN_N", "12"))
    n_cal_prefixes = int(os.environ.get("ONB_ALIGN_PREFIXES", "3"))
    kinds = [k.strip() for k in os.environ.get(
        "ONB_ALIGN_KINDS", "none,center,std,coral,procrustes,linear"
    ).split(",") if k.strip()]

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
    prompts, targets = fact_prompts(entries)
    labels = vocab.encode_many(targets)
    cal_prompts = calibration_prompts(n_cal_prefixes)
    print(f"Symbols: {len(vocab)} | fact states: {len(prompts)} | calibration prompts: {len(cal_prompts)}")
    print(f"Kinds: {kinds}")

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
    slots = selected_slots(len(prof_a.slots))
    rt_a = ONBRuntime(model_a, tok_a_model, prof_a, device=device, eps=0.25)
    fact_a = br.capture_bus(rt_a, prompts, slots)
    cal_a = br.capture_bus(rt_a, cal_prompts, slots)
    rt_a.detach()
    reference_anchors = prof_a.reference_anchors
    del rt_a, model_a, tok_a_model, prof_a
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    for slot in slots:
        proto_acc, linear_acc = scores(fact_a[slot], labels, fact_a[slot], labels, len(vocab))
        print(f"[Host A] slot={slot} proto={proto_acc*100:.1f}% linear={linear_acc*100:.1f}%")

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
        fact_h = br.capture_bus(rt_h, prompts, slots)
        cal_h = br.capture_bus(rt_h, cal_prompts, slots)
        print(f"  alignment_cos: {prof_h.alignment_cos}")
        for slot in slots:
            values = []
            for kind in kinds:
                W, b = fit_alignment(cal_h[slot], cal_a[slot], kind=kind)
                aligned = apply_alignment(fact_h[slot], W, b)
                proto_acc, linear_acc = scores(fact_a[slot], labels, aligned, labels, len(vocab))
                values.append(f"{kind}={proto_acc*100:.1f}/{linear_acc*100:.1f}")
            print(f"  slot={slot} " + " | ".join(values))
        rt_h.detach()
        del rt_h, model_h, tok_h, fact_h, cal_h
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()