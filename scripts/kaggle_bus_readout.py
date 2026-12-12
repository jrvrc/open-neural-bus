"""Zero-shot canonical bus readout probe (no host adaptation).

Train a readout over Host A ``S_bus`` states, then apply it unchanged to other hosts. If the bus
is truly canonical, the readout should decode the same symbol without re-seating ``up.weight`` or
touching the host unembedding.

Hosts: ``ONB_READOUT_HOSTS=1.5b`` (default), or ``1.5b,pythia,granite,phi``.
Slots: ``ONB_READOUT_SLOTS=0,5`` (default ``0``; clamped to the profile).
"""

import glob
import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch

from transformers import AutoModelForCausalLM, AutoTokenizer

from onb import ONBRuntime, calibrate_host, load_canon
from onb.anchors import PREFIX_POOL
from onb.arch import get_hidden_layers
from onb.cross_tokenizer import build_cross_tokenizer_facts, resolve_torch_dtype
from onb.readout import (
    CanonicalVocab,
    accuracy,
    class_prototypes,
    fit_codebook,
    fit_linear,
    fit_mlp,
    make_codebook,
    normalize_states,
    predict_prototypes,
)

HOST_SPECS = [
    {"key": "1.5b", "name": "Qwen2.5-1.5B", "tag": "1.5b", "hf": "Qwen/Qwen2.5-1.5B", "dtype": "fp16"},
    {"key": "pythia", "name": "Pythia-1.4B", "tag": "pythia", "hf": "EleutherAI/pythia-1.4b", "dtype": "fp32"},
    {"key": "granite", "name": "Granite-3.3-2B-base", "tag": "granite-3.3-2b-base",
     "hf": "ibm-granite/granite-3.3-2b-base", "dtype": "fp16"},
    {"key": "phi", "name": "Phi-4-mini", "tag": "phi-4-mini",
     "hf": "microsoft/Phi-4-mini-instruct", "dtype": "fp16"},
]


def find_model(tag: str, fallback: str) -> str:
    for path in glob.glob("/kaggle/input/**/config.json", recursive=True):
        directory = os.path.dirname(path)
        if tag.lower() in directory.lower() and "gguf" not in directory.lower():
            return directory
    return fallback


def load_tokenizer(path: str, fallback: str):
    try:
        tok = AutoTokenizer.from_pretrained(path)
    except Exception as exc:
        if path == fallback:
            raise
        print(f"  tokenizer load from {path} failed ({exc}); retrying {fallback}")
        tok = AutoTokenizer.from_pretrained(fallback)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_frozen(path: str, device: str, dtype_name: str):
    dtype = resolve_torch_dtype(dtype_name, device)
    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=dtype, low_cpu_mem_usage=True
    ).to(device)
    for param in model.parameters():
        param.requires_grad = False
    model.eval()
    return tok, model


@torch.no_grad()
def capture_bus(runtime, prompts, slots):
    """Captures last-token ``S_bus`` states at every requested slot in one forward pass."""
    captured = {slot: [] for slot in slots}
    handles = []
    layers = get_hidden_layers(runtime.model)
    for slot in slots:
        layer = layers[runtime.profile.slots[slot].layer_idx]

        def make_hook(slot_idx):
            def hook(module, inp, out):
                h = out[0] if isinstance(out, tuple) else out
                captured[slot_idx].append(
                    runtime.encode_bus(h[:, -1, :].detach(), slot_idx).float().cpu()
                )
            return hook

        handles.append(layer.register_forward_hook(make_hook(slot)))
    try:
        for prompt in prompts:
            ids = runtime.tokenizer(prompt, return_tensors="pt").input_ids.to(runtime.device)
            runtime.model(input_ids=ids)
    finally:
        for handle in handles:
            handle.remove()
    return {slot: torch.cat(rows, dim=0) for slot, rows in captured.items()}


def _readout_scores(train_x, train_y, test_x, test_y, n_classes, codebook):
    scores = {}
    prototypes = class_prototypes(train_x, train_y, n_classes)
    scores["proto"] = accuracy(predict_prototypes(test_x, prototypes), test_y)

    linear = fit_linear(train_x, train_y, n_classes, steps=400)
    with torch.no_grad():
        scores["linear"] = accuracy(linear(test_x).argmax(dim=-1), test_y)

    mlp = fit_mlp(train_x, train_y, n_classes, hidden=128, steps=400)
    with torch.no_grad():
        scores["mlp"] = accuracy(mlp(test_x).argmax(dim=-1), test_y)

    codebook_head = fit_codebook(train_x, train_y, codebook, steps=400)
    with torch.no_grad():
        scores["codebook"] = accuracy(codebook_head(test_x).argmax(dim=-1), test_y)

    codebook_mlp = fit_codebook(train_x, train_y, codebook, hidden=128, steps=400)
    with torch.no_grad():
        scores["codebook_mlp"] = accuracy(codebook_mlp(test_x).argmax(dim=-1), test_y)
    return scores, prototypes


def _per_task_accuracy(train_x, train_y, test_x, test_y, n_classes, task_slices):
    values = []
    for indices in task_slices:
        idx = torch.tensor(indices, dtype=torch.long)
        prototypes = class_prototypes(train_x[idx], train_y[idx], n_classes)
        values.append(accuracy(predict_prototypes(test_x[idx], prototypes), test_y[idx]))
    return sum(values) / len(values)


def _heldout_transfer(train_x, train_y, test_x, test_y, prefix_ids, n_classes, n_prefixes, codebook):
    """Train on all prompt prefixes except one, evaluate on that unseen prefix."""
    proto_values, linear_values, codebook_values = [], [], []
    for prefix in range(n_prefixes):
        fit_mask = prefix_ids != prefix
        eval_mask = prefix_ids == prefix
        prototypes = class_prototypes(train_x[fit_mask], train_y[fit_mask], n_classes)
        proto_values.append(
            accuracy(predict_prototypes(test_x[eval_mask], prototypes), test_y[eval_mask])
        )
        linear = fit_linear(train_x[fit_mask], train_y[fit_mask], n_classes, steps=400)
        with torch.no_grad():
            linear_values.append(
                accuracy(linear(test_x[eval_mask]).argmax(dim=-1), test_y[eval_mask])
            )
        codebook_head = fit_codebook(train_x[fit_mask], train_y[fit_mask], codebook, steps=400)
        with torch.no_grad():
            codebook_values.append(
                accuracy(codebook_head(test_x[eval_mask]).argmax(dim=-1), test_y[eval_mask])
            )
    return (
        sum(proto_values) / n_prefixes,
        sum(linear_values) / n_prefixes,
        sum(codebook_values) / n_prefixes,
    )


def selected_specs():
    raw = os.environ.get("ONB_READOUT_HOSTS", "1.5b")
    wanted = {part.strip().lower() for part in raw.split(",") if part.strip()}
    return [spec for spec in HOST_SPECS if spec["key"] in wanted]


def selected_slots(n_slots):
    raw = os.environ.get("ONB_READOUT_SLOTS", "0")
    slots = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        slot = int(part)
        if 0 <= slot < n_slots:
            slots.append(slot)
    return sorted(dict.fromkeys(slots)) or [0]


def main():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    qwen_path = find_model("0.5b", "Qwen/Qwen2.5-0.5B")
    specs = selected_specs()
    if not specs:
        print("No target hosts selected (ONB_READOUT_HOSTS).")
        return

    tok_a = load_tokenizer(qwen_path, "Qwen/Qwen2.5-0.5B")
    target_paths = {spec["key"]: find_model(spec["tag"], spec["hf"]) for spec in specs}
    target_tokenizers = {}
    for spec in specs:
        try:
            target_tokenizers[spec["key"]] = load_tokenizer(target_paths[spec["key"]], spec["hf"])
        except Exception as exc:
            print(f"  Skipping {spec['name']}: tokenizer unavailable ({exc})")
    available = [spec for spec in specs if spec["key"] in target_tokenizers]
    if not available:
        print("No target tokenizers available.")
        return

    all_tokenizers = [tok_a] + [target_tokenizers[spec["key"]] for spec in available]
    facts_a, facts_b, _, meta = build_cross_tokenizer_facts(all_tokenizers, n_facts=12)
    entries = list(facts_a) + list(facts_b)
    vocab = CanonicalVocab([target for _, target in entries])
    variants = [(prefix + prompt, target) for prompt, target in entries for prefix in PREFIX_POOL]
    prompts = [prompt for prompt, _ in variants]
    labels = vocab.encode_many([target for _, target in variants])
    prefix_ids = torch.arange(len(variants)) % len(PREFIX_POOL)
    task_slices = [
        list(range(0, len(facts_a) * len(PREFIX_POOL))),
        list(range(len(facts_a) * len(PREFIX_POOL), len(entries) * len(PREFIX_POOL))),
    ]
    print(f"Canonical symbols: {len(vocab)} | variants: {len(variants)} | prefixes: {len(PREFIX_POOL)}")
    print(f"Intermediates: {meta['intermediates']}")
    print(f"Codes: {meta['codes']}")

    try:
        canon = load_canon("ONB-Canon-v1")
        if canon.k_bus != 256 or canon.n_slots != 6:
            raise ValueError(f"Unexpected canon k_bus={canon.k_bus} n_slots={canon.n_slots}")
        print(f"Calibrating onto {canon.canon_id}")
    except Exception as exc:
        canon = None
        print(f"Canon unavailable; using pairwise anchors: {exc}")

    tok_a_model, model_a = load_frozen(qwen_path, device, "fp32")
    bridge = (
        dict(reference_anchors=canon.anchors, probes=canon.probes, canon_id=canon.canon_id)
        if canon is not None else {}
    )
    prof_a = calibrate_host(
        model_a, tok_a_model, device, "qwen2.5-0.5b", k_kernel=48, k_bus=256, n_slots=6, **bridge
    )
    slots = selected_slots(len(prof_a.slots))
    rt_a = ONBRuntime(model_a, tok_a_model, prof_a, device=device, eps=0.25)
    states_a = capture_bus(rt_a, prompts, slots)
    rt_a.detach()
    del rt_a, model_a, tok_a_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"\nHost A states: " + ", ".join(f"slot{s}={tuple(states_a[s].shape)}" for s in slots))
    codebook = make_codebook(len(vocab), states_a[slots[0]].shape[-1], seed=0)
    for slot in slots:
        prototypes = class_prototypes(states_a[slot], labels, len(vocab))
        pred = predict_prototypes(states_a[slot], prototypes)
        print(f"[Host A] slot={slot} prototype in-sample acc={accuracy(pred, labels)*100:.1f}%")

    for spec in available:
        path = target_paths[spec["key"]]
        print(f"\n=== {spec['name']} ({spec['dtype']}) from {path} ===")
        tok_h, model_h = load_frozen(path, device, spec["dtype"])
        target_bridge = (
            dict(reference_anchors=canon.anchors, probes=canon.probes, canon_id=canon.canon_id)
            if canon is not None else dict(reference_anchors=prof_a.reference_anchors)
        )
        prof_h = calibrate_host(
            model_h, tok_h, device, spec["key"], k_kernel=48, k_bus=256, n_slots=6, **target_bridge
        )
        print(f"  alignment_cos: {prof_h.alignment_cos}")
        rt_h = ONBRuntime(model_h, tok_h, prof_h, device=device, eps=0.25)
        states_h = capture_bus(rt_h, prompts, slots)
        for slot in slots:
            scores, _ = _readout_scores(
                states_a[slot], labels, states_h[slot], labels, len(vocab), codebook
            )
            per_task = _per_task_accuracy(
                states_a[slot], labels, states_h[slot], labels, len(vocab), task_slices
            )
            held_proto, held_linear, held_codebook = _heldout_transfer(
                states_a[slot], labels, states_h[slot], labels,
                prefix_ids, len(vocab), len(PREFIX_POOL), codebook,
            )
            protos_a = class_prototypes(states_a[slot], labels, len(vocab))
            protos_h = class_prototypes(states_h[slot], labels, len(vocab))
            mean_cos = float(
                (normalize_states(protos_a) * normalize_states(protos_h)).sum(dim=-1).mean().item()
            )
            print(
                f"  slot={slot} shared: proto={scores['proto']*100:.1f}% "
                f"linear={scores['linear']*100:.1f}% mlp={scores['mlp']*100:.1f}% "
                f"codebook={scores['codebook']*100:.1f}% cb_mlp={scores['codebook_mlp']*100:.1f}% | "
                f"per-task={per_task*100:.1f}% | heldout: proto={held_proto*100:.1f}% "
                f"linear={held_linear*100:.1f}% codebook={held_codebook*100:.1f}% | "
                f"class-mean cos={mean_cos:.4f}"
            )
        rt_h.detach()
        del rt_h, model_h, tok_h
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()