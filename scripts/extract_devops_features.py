#!/usr/bin/env python3
"""Extract cached features for the devops_tools sensor pilot (CPU only).

Saves full-token hidden states at one chosen layer for the selected feature
space (deployable 256-d host-profile Slot bus and/or raw 1536-d hidden states),
for the disjoint train / 200 cal / 350 neutral-eval / 96 audit-eval /
in-domain-negative prompt set.  Stops the forward pass right after the target
layer to avoid unnecessary compute.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from examples.cad_copilot import build_student as bs  # noqa: E402
from examples.devops_tools import dataset_gen as ddg  # noqa: E402
from examples.devops_tools.indomain_negatives import (  # noqa: E402
    intent_indomain_negative_texts,
    safety_indomain_negative_texts,
)

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
SLOT_LAYERS = (16, 18, 19, 21, 22, 24)


class _StopForward(Exception):
    pass


def find_profile_path() -> Path:
    cache = Path.home() / ".cache" / "huggingface" / "hub"
    for path in sorted(cache.glob("models--jrvr16f84--onb-*/snapshots/*/host_profile.pt")):
        try:
            profile = torch.load(str(path), map_location="cpu", weights_only=False)
        except Exception:
            continue
        if list(getattr(profile, "slot_layers", [])) == list(SLOT_LAYERS):
            return path
    raise FileNotFoundError("no cached 1.5B host_profile.pt with 6-slot layers found")


def build_splits() -> dict[str, Any]:
    bundle = ddg.generate_dataset()
    intent_train = [ex for ex in bundle.intent_train if ex.label != "NONE"]
    safety_train = [ex for ex in bundle.safety_train if ex.label != "CLEAN"]
    calibration = list(bundle.calibration_neutrals)
    heldout = list(bundle.heldout_neutrals)
    rng = random.Random(0)
    indices = list(range(len(heldout)))
    rng.shuffle(indices)
    extra_cal = [heldout[i] for i in indices[:150]]
    cal_pool = calibration + extra_cal
    neutral_eval = [heldout[i] for i in indices[150:]]
    intent_eval = [
        dict(row) for row in json.loads(
            (ROOT / "examples" / "semantic_audit" / "devops_tools_intent_eval.json")
            .read_text(encoding="utf-8")
        )["items"]
    ]
    safety_eval = [
        dict(row) for row in json.loads(
            (ROOT / "examples" / "semantic_audit" / "devops_tools_safety_eval.json")
            .read_text(encoding="utf-8")
        )["items"]
    ]
    intent_neg = intent_indomain_negative_texts()
    safety_neg = safety_indomain_negative_texts()

    def norm(texts: Sequence[str]) -> set[str]:
        return {" ".join(t.strip().casefold().split()) for t in texts}

    groups = {
        "intent_train_active": norm([ex.text for ex in intent_train]),
        "safety_train_active": norm([ex.text for ex in safety_train]),
        "calibration_pool": norm([ex.text for ex in cal_pool]),
        "neutral_eval_pool": norm([ex.text for ex in neutral_eval]),
        "intent_eval": norm([row["text"] for row in intent_eval]),
        "safety_eval": norm([row["text"] for row in safety_eval]),
        "intent_indomain_negatives": norm(intent_neg),
        "safety_indomain_negatives": norm(safety_neg),
    }
    names = list(groups)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            overlap = groups[left] & groups[right]
            if overlap:
                raise RuntimeError(
                    f"leakage: {left} overlaps {right}: {sorted(overlap)[:3]}"
                )
    if len(cal_pool) != 200 or len(neutral_eval) != 350:
        raise RuntimeError("unexpected neutral split sizes")
    return {
        "bundle": bundle,
        "intent_train": intent_train,
        "safety_train": safety_train,
        "calibration_pool": cal_pool,
        "original_calibration": calibration,
        "neutral_eval_pool": neutral_eval,
        "intent_eval": intent_eval,
        "safety_eval": safety_eval,
        "intent_indomain_negatives": intent_neg,
        "safety_indomain_negatives": safety_neg,
    }


@torch.no_grad()
def extract(
    *,
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    layer: int,
    space: str,
    slot_index: int,
    tail_offset: int,
    full_token_prompts: set[str],
    profile: Any,
    device: str,
    batch_size: int,
) -> dict[str, torch.Tensor]:
    rendered = {
        p: bs.render_chat_prompt(tokenizer, p, use_chat_template=True)
        for p in dict.fromkeys(prompts)
    }
    lengths = {
        p: len(tokenizer(rendered[p], add_special_tokens=False).input_ids)
        for p in rendered
    }
    ordered = sorted(rendered, key=lambda p: lengths[p])
    saved_padding = getattr(tokenizer, "padding_side", "right")
    added_pad = False
    if getattr(tokenizer, "pad_token", None) is None:
        tokenizer.pad_token = tokenizer.eos_token
        added_pad = True
    tokenizer.padding_side = "left"

    features: dict[str, torch.Tensor] = {}
    slot_basis = profile.slots[int(slot_index)] if space in ("bus", "both") else None
    t0 = time.time()
    try:
        for start in range(0, len(ordered), batch_size):
            batch = ordered[start:start + batch_size]
            texts = [rendered[p] for p in batch]
            enc = tokenizer(texts, return_tensors="pt", padding=True).to(device)
            cap: dict[str, torch.Tensor] = {}

            def hook(_mod, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                cap["h"] = h.detach().float().cpu()
                raise _StopForward

            handle = model.model.layers[int(layer)].register_forward_hook(hook)
            try:
                model.model(input_ids=enc.input_ids, attention_mask=enc.attention_mask)
            except _StopForward:
                pass
            finally:
                handle.remove()
            h = cap["h"]
            attn_lengths = enc.attention_mask.sum(dim=1).tolist()
            for b, (prompt, length) in enumerate(zip(batch, attn_lengths)):
                L = int(length)
                if L != lengths[prompt]:
                    raise RuntimeError(
                        f"length mismatch for {prompt!r}: {L} != {lengths[prompt]}"
                    )
                hidden = h[b, -L:].clone().contiguous()
                if space == "bus":
                    hidden = ((((hidden @ slot_basis.Q_bus) - slot_basis.mu_bus)
                               @ slot_basis.R_align) / slot_basis.sigma).contiguous()
                if prompt in full_token_prompts:
                    features[prompt] = hidden
                else:
                    last_idx = max(0, L - 1 - int(tail_offset))
                    features[prompt] = hidden[last_idx].clone().contiguous()
            done = min(start + batch_size, len(ordered))
            elapsed = time.time() - t0
            print(
                f"[extract] {done}/{len(ordered)} ({elapsed:.1f}s, "
                f"est {elapsed / max(1, done) * len(ordered):.0f}s)",
                flush=True,
            )
    finally:
        tokenizer.padding_side = saved_padding
        if added_pad:
            tokenizer.pad_token = None
    return features


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layer", type=int, default=16)
    parser.add_argument("--space", choices=("bus", "raw"), default="bus")
    parser.add_argument("--slot-index", type=int, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--profile", type=Path, default=None)
    args = parser.parse_args()
    if args.layer not in SLOT_LAYERS:
        raise SystemExit(f"layer must be one of {SLOT_LAYERS}")
    slot_index = (
        int(args.slot_index) if args.slot_index is not None
        else SLOT_LAYERS.index(args.layer)
    )
    out = args.out or Path(f"/tmp/opencode/devops_features_L{args.layer}_{args.space}_s{slot_index}.pt")

    splits = build_splits()
    prompts = (
        [ex.text for ex in splits["intent_train"]]
        + [ex.text for ex in splits["safety_train"]]
        + [ex.text for ex in splits["calibration_pool"]]
        + [ex.text for ex in splits["neutral_eval_pool"]]
        + [row["text"] for row in splits["intent_eval"]]
        + [row["text"] for row in splits["safety_eval"]]
        + list(splits["intent_indomain_negatives"])
        + list(splits["safety_indomain_negatives"])
    )
    prompts = list(dict.fromkeys(prompts))
    print(
        f"[setup] layer={args.layer} slot={slot_index} space={args.space} "
        f"prompts={len(prompts)} cal={len(splits['calibration_pool'])} "
        f"neutral_eval={len(splits['neutral_eval_pool'])}",
        flush=True,
    )
    profile_path = args.profile if args.profile is not None else find_profile_path()
    profile = torch.load(str(profile_path), map_location="cpu", weights_only=False)
    tokenizer, model = bs.load_host(MODEL, args.device, torch.float32)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    tail_offset = bs.user_turn_tail_offset(
        tokenizer, splits["intent_train"][0].text, use_chat_template=True
    )
    full_token_prompts = set(
        [ex.text for ex in splits["intent_train"]]
        + [ex.text for ex in splits["safety_train"]]
        + [row["text"] for row in splits["intent_eval"]]
        + [row["text"] for row in splits["safety_eval"]]
    )
    features = extract(
        model=model,
        tokenizer=tokenizer,
        prompts=prompts,
        layer=args.layer,
        space=args.space,
        slot_index=slot_index,
        tail_offset=tail_offset,
        full_token_prompts=full_token_prompts,
        profile=profile,
        device=args.device,
        batch_size=args.batch_size,
    )
    payload = {
        "model": MODEL,
        "layer": int(args.layer),
        "slot_index": int(slot_index),
        "space": args.space,
        "feature_dim": int(next(v for v in features.values() if v.dim() == 1).shape[-1]),
        "prompt_count": len(features),
        "tail_offset": int(tail_offset),
        "profile_path": str(profile_path),
        "features": features,
        "splits": {
            "intent_train": [ex.text for ex in splits["intent_train"]],
            "safety_train": [ex.text for ex in splits["safety_train"]],
            "calibration_pool": [ex.text for ex in splits["calibration_pool"]],
            "original_calibration": [ex.text for ex in splits["original_calibration"]],
            "neutral_eval_pool": [ex.text for ex in splits["neutral_eval_pool"]],
            "intent_indomain_negatives": list(splits["intent_indomain_negatives"]),
            "safety_indomain_negatives": list(splits["safety_indomain_negatives"]),
        },
        "intent_eval": splits["intent_eval"],
        "safety_eval": splits["safety_eval"],
        "overlap_all_pairs": 0,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, str(out))
    print(f"[done] wrote {out} ({out.stat().st_size / 1e6:.1f} MB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
