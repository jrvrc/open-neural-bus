"""Multi-host canonical readout probe (leave-one-family-out).

Train one shared readout on bus states from several hosts, then evaluate on a held-out host with
**no adaptation**. Pair with `scripts/colab_multihost.py` for a streaming Colab T4 run.

Env:
  ONB_MULTIHOST_TRAIN=0.5b,1.5b,pythia
  ONB_MULTIHOST_TEST=granite
  ONB_MULTIHOST_SLOTS=0,5
  ONB_MULTIHOST_N=12
  ONB_MULTIHOST_ALIGN=none,center,std
  ONB_MULTIHOST_CAL_PREFIXES=2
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
    apply_alignment,
    fit_alignment,
    make_codebook,
)

import kaggle_bus_readout as br


def spec_for(key):
    if key == "0.5b":
        return {"key": "0.5b", "name": "Qwen2.5-0.5B", "tag": "0.5b",
                "hf": "Qwen/Qwen2.5-0.5B", "dtype": "fp32"}
    for spec in br.HOST_SPECS:
        if spec["key"] == key:
            return spec
    raise KeyError(f"Unknown host key {key!r}")


def selected_keys(env_name, default):
    raw = os.environ.get(env_name, default)
    return [part.strip().lower() for part in raw.split(",") if part.strip()]


def selected_slots(n_slots):
    raw = os.environ.get("ONB_MULTIHOST_SLOTS", "0,5")
    slots = []
    for part in raw.split(","):
        part = part.strip()
        if part:
            slot = int(part)
            if 0 <= slot < n_slots:
                slots.append(slot)
    return sorted(dict.fromkeys(slots)) or [0]


def fact_prompts(entries):
    prompts, targets = [], []
    for prompt, target in entries:
        for prefix in PREFIX_POOL:
            prompts.append(prefix + prompt)
            targets.append(target)
    return prompts, targets


def calibration_prompts(n_prefixes):
    texts = list(CALIBRATION_TEXTS) + list(BASE_ANCHOR_PROBES)
    prefixes = list(PREFIX_POOL[: max(1, n_prefixes)])
    return [prefix + text for text in texts for prefix in prefixes]


def capture_host(spec, path, prompts, cal_prompts, slots, bridge, device, reference_anchors=None):
    tok, model = br.load_frozen(path, device, spec["dtype"])
    kwargs = dict(bridge) if bridge else {}
    if not kwargs and reference_anchors is not None:
        kwargs["reference_anchors"] = reference_anchors
    try:
        prof = calibrate_host(
            model, tok, device, spec["key"], k_kernel=48, k_bus=256, n_slots=6, **kwargs
        )
        rt = ONBRuntime(model, tok, prof, device=device, eps=0.25)
        facts = br.capture_bus(rt, prompts, slots)
        cal = br.capture_bus(rt, cal_prompts, slots)
        cos = prof.alignment_cos
        anchors = prof.reference_anchors
        rt.detach()
        return facts, cal, cos, anchors
    finally:
        del model, tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def aligned_states(states, cal, reference_cal, kind):
    if kind == "none":
        return states
    out = {}
    for slot in states:
        W, b = fit_alignment(cal[slot], reference_cal[slot], kind=kind)
        out[slot] = apply_alignment(states[slot], W, b)
    return out


def main():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    train_keys = selected_keys("ONB_MULTIHOST_TRAIN", "0.5b,1.5b,pythia")
    test_keys = selected_keys("ONB_MULTIHOST_TEST", "granite")
    n_facts = int(os.environ.get("ONB_MULTIHOST_N", "12"))
    n_cal_prefixes = int(os.environ.get("ONB_MULTIHOST_CAL_PREFIXES", "2"))
    kinds = selected_keys("ONB_MULTIHOST_ALIGN", "none,center,std")

    specs = {key: spec_for(key) for key in dict.fromkeys(train_keys + test_keys)}
    paths, tokenizers = {}, {}
    for key, spec in specs.items():
        paths[key] = br.find_model(spec["tag"], spec["hf"])
        try:
            tokenizers[key] = br.load_tokenizer(paths[key], spec["hf"])
        except Exception as exc:
            print(f"Skipping {spec['name']}: tokenizer unavailable ({exc})")
    available = [key for key in specs if key in tokenizers]
    train_keys = [key for key in train_keys if key in available]
    test_keys = [key for key in test_keys if key in available]
    if not train_keys or not test_keys:
        print("Need at least one train host and one test host.")
        return

    all_tokenizers = [tokenizers[key] for key in train_keys + test_keys]
    facts_a, facts_b, _, meta = build_cross_tokenizer_facts(all_tokenizers, n_facts=n_facts)
    entries = list(facts_a) + list(facts_b)
    vocab = CanonicalVocab([target for _, target in entries])
    prompts, targets = fact_prompts(entries)
    labels = vocab.encode_many(targets)
    cal_prompts = calibration_prompts(n_cal_prefixes)
    print(f"Symbols: {len(vocab)} | fact prompts: {len(prompts)} | calibration prompts: {len(cal_prompts)}")
    print(f"Train hosts: {train_keys} | test host: {test_keys} | align: {kinds}")

    try:
        canon = load_canon("ONB-Canon-v1")
        if canon.k_bus != 256 or canon.n_slots != 6:
            raise ValueError(f"unexpected canon k_bus={canon.k_bus} n_slots={canon.n_slots}")
        bridge = dict(reference_anchors=canon.anchors, probes=canon.probes, canon_id=canon.canon_id)
        print(f"Canon: {canon.canon_id}")
    except Exception as exc:
        canon = None
        bridge = {}
        print(f"Canon unavailable; using a reference host: {exc}")

    states, cals = {}, {}
    reference_anchors = None
    for key in train_keys + test_keys:
        spec = specs[key]
        print(f"\nCapturing {spec['name']} ({spec['dtype']}) from {paths[key]}")
        try:
            facts, cal, cos, anchors = capture_host(
                spec, paths[key], prompts, cal_prompts, [0, 1, 2, 3, 4, 5],
                bridge, device, reference_anchors,
            )
        except Exception as exc:
            print(f"Skipping {spec['name']}: {type(exc).__name__}: {exc}")
            continue
        if reference_anchors is None:
            reference_anchors = anchors
        states[key] = facts
        cals[key] = cal
        print(f"  alignment_cos: {cos}")

    train_keys = [key for key in train_keys if key in states]
    test_keys = [key for key in test_keys if key in states]
    if not train_keys or not test_keys:
        print("After loading, no usable train/test host.")
        return
    ref_key = train_keys[0]
    slots = selected_slots(len(cals[ref_key]))
    slots = [slot for slot in slots if slot in states[ref_key] and slot in cals[ref_key]]
    if not slots:
        slots = sorted(states[ref_key])[:1]
    print(f"\nReference host: {ref_key} | slots: {slots} | chance={100.0/len(vocab):.1f}%")

    codebook = make_codebook(len(vocab), 256, seed=0)
    for kind in kinds:
        aligned = {key: aligned_states(states[key], cals[key], cals[ref_key], kind) for key in train_keys + test_keys}
        for slot in slots:
            train_x = torch.cat([aligned[key][slot] for key in train_keys], dim=0)
            train_y = labels.repeat(len(train_keys))
            for test_key in test_keys:
                test_x, test_y = aligned[test_key][slot], labels
                shared, _ = br._readout_scores(train_x, train_y, test_x, test_y, len(vocab), codebook)
                ref_only, _ = br._readout_scores(
                    aligned[ref_key][slot], labels, test_x, test_y, len(vocab), codebook
                )
                print(
                    f"[{kind}] slot={slot} test={test_key} shared: proto={shared['proto']*100:.1f}% "
                    f"linear={shared['linear']*100:.1f}% mlp={shared['mlp']*100:.1f}% "
                    f"codebook={shared['codebook']*100:.1f}% cb_mlp={shared['codebook_mlp']*100:.1f}% "
                    f"| ref-only: proto={ref_only['proto']*100:.1f}% linear={ref_only['linear']*100:.1f}% "
                    f"mlp={ref_only['mlp']*100:.1f}%"
                )


if __name__ == "__main__":
    main()