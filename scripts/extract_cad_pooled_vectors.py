#!/usr/bin/env python3
"""Extract pooled last-token vectors (+L18 tokens) for cad_intent experiments.

Runs on CPU/cuda once; outputs compact tensors for offline key/scoring
experiments (baseline vs in-domain-negative contrastive fits) without
re-running the host model.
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
from examples.cad_copilot import dataset_gen as dg  # noqa: E402
from examples.cad_copilot.indomain_negatives import cad_indomain_negative_texts  # noqa: E402

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
RAW_LAYERS = (16, 18, 22)
SLOT_LAYERS = {16: 0, 18: 1, 22: 4}


def encode_bus(h: torch.Tensor, sb: Any) -> torch.Tensor:
    return (((h.float() @ sb.Q_bus) - sb.mu_bus) @ sb.R_align) / sb.sigma


@torch.no_grad()
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("/tmp/cad_pooled_vectors.pt"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--profile", type=Path, required=True)
    args = parser.parse_args()

    eval_data = json.loads(
        (ROOT / "examples" / "semantic_audit" / "cad_intent_eval.json").read_text(
            encoding="utf-8"
        )
    )
    eval_texts = [str(item["text"]) for item in eval_data["items"]]
    bundle = dg.generate_dataset()
    active_train = [ex for ex in bundle.intent_train if ex.label != "NONE"]
    original_cal = list(bundle.calibration_neutrals)
    heldout = list(bundle.heldout_neutrals)
    rng = random.Random(0)
    inds = list(range(len(heldout)))
    rng.shuffle(inds)
    cal_pool = original_cal + [heldout[i] for i in inds[:150]]
    neutral_eval = [heldout[i] for i in inds[150:]]
    indomain = cad_indomain_negative_texts()

    prompts = list(dict.fromkeys(
        [ex.text for ex in active_train]
        + [ex.text for ex in cal_pool]
        + [ex.text for ex in neutral_eval]
        + eval_texts
        + indomain
    ))
    profile = torch.load(str(args.profile), map_location="cpu", weights_only=False)
    tokenizer, model = bs.load_host(MODEL, args.device, torch.float32)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    tail_offset = bs.user_turn_tail_offset(
        tokenizer, active_train[0].text, use_chat_template=True
    )

    rendered = {
        p: bs.render_chat_prompt(tokenizer, p, use_chat_template=True)
        for p in prompts
    }
    lengths = {
        p: len(tokenizer(rendered[p], add_special_tokens=False).input_ids)
        for p in prompts
    }
    ordered = sorted(prompts, key=lambda p: lengths[p])
    if getattr(tokenizer, "pad_token", None) is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    slot_bases = {s: profile.slots[s] for s in SLOT_LAYERS.values()}

    raw_last: dict[int, list[torch.Tensor]] = {l: [] for l in RAW_LAYERS}
    bus_last: dict[int, list[torch.Tensor]] = {s: [] for s in SLOT_LAYERS.values()}
    raw_tokens_18: list[torch.Tensor] = []
    bus_tokens_slot1: list[torch.Tensor] = []
    order: list[str] = []
    t0 = time.time()
    for start in range(0, len(ordered), args.batch_size):
        batch = ordered[start:start + args.batch_size]
        enc = tokenizer([rendered[p] for p in batch], return_tensors="pt", padding=True).to(args.device)
        caps: dict[int, torch.Tensor] = {}
        handles = []

        def hook_factory(layer_idx: int):
            def hook(_mod, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                caps[layer_idx] = h.detach().float().cpu()
            return hook

        for layer_idx in RAW_LAYERS:
            handles.append(model.model.layers[layer_idx].register_forward_hook(hook_factory(layer_idx)))
        try:
            model.model(input_ids=enc.input_ids, attention_mask=enc.attention_mask)
        finally:
            for h in handles:
                h.remove()
        attn = enc.attention_mask.sum(dim=1).tolist()
        for b, (prompt, length) in enumerate(zip(batch, attn)):
            L = int(length)
            order.append(prompt)
            last_idx = max(0, L - 1 - tail_offset)
            for layer in RAW_LAYERS:
                h = caps[layer][b, -L:].contiguous()
                raw_last[layer].append(h[last_idx].clone())
                slot = SLOT_LAYERS[layer]
                bh = encode_bus(h, slot_bases[slot])
                bus_last[slot].append(bh[last_idx].clone())
                if layer == 18:
                    raw_tokens_18.append(h.to(torch.float16))
                    bus_tokens_slot1.append(bh.to(torch.float32))
        print(f"[vec] {min(start+args.batch_size,len(ordered))}/{len(ordered)} "
              f"({time.time()-t0:.1f}s)", flush=True)

    payload = {
        "model": MODEL,
        "tail_offset": int(tail_offset),
        "order": order,
        "raw_last": {str(l): torch.stack(v) for l, v in raw_last.items()},
        "bus_last": {str(s): torch.stack(v) for s, v in bus_last.items()},
        "raw_tokens_18": raw_tokens_18,
        "bus_tokens_slot1": bus_tokens_slot1,
        "splits": {
            "active_train": [ex.text for ex in active_train],
            "calibration_pool": [ex.text for ex in cal_pool],
            "original_calibration": [ex.text for ex in original_cal],
            "neutral_eval_pool": [ex.text for ex in neutral_eval],
            "frozen_eval": eval_texts,
            "indomain_negatives": indomain,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, str(args.out))
    print(f"[done] {args.out} {args.out.stat().st_size/1e6:.1f} MB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
