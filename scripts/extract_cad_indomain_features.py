#!/usr/bin/env python3
"""Extract score cache for the cad_intent in-domain sweep (low-memory CPU).

Three streaming passes on frozen ``Qwen/Qwen2.5-1.5B-Instruct`` without keeping
per-prompt token tensors in RAM (the 1.5B fp32 model nearly fills the host):

1. active train positives (100): accumulate trigger-token sums and last-token
   means for raw layers 16/18/22 and host-profile slots 0/1/4;
2. in-domain conceptual negatives (120): accumulate last-token means and
   contextual_pool pooled means (using the baseline trigger keys);
3. all scoring prompts (active train + calibration 200 + neutral eval 350 +
   frozen eval 36 = 686): compute baseline and in-domain contrastive scores.

Splits are asserted strictly disjoint (including the 120 new in-domain
negatives) before any model run.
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
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from examples.cad_copilot import build_student as bs  # noqa: E402
from examples.cad_copilot import dataset_gen as dg  # noqa: E402
from examples.cad_copilot.indomain_negatives import cad_indomain_negative_texts  # noqa: E402
from onb.sensors import contextual_span_pool  # noqa: E402

DEFAULT_OUT = Path("/tmp/opencode/cad_indomain_scores.pt")
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
RAW_LAYERS = (16, 18, 22)
SLOT_LAYERS = {16: 0, 18: 1, 22: 4}


def find_profile_path() -> Path:
    cache = Path.home() / ".cache" / "huggingface" / "hub"
    for path in sorted(cache.glob("models--jrvr16f84--onb-*/snapshots/*/host_profile.pt")):
        try:
            profile = torch.load(str(path), map_location="cpu", weights_only=False)
        except Exception:
            continue
        if list(getattr(profile, "slot_layers", [])) == [16, 18, 19, 21, 22, 24]:
            return path
    raise FileNotFoundError("no cached 1.5B host_profile.pt with 6-slot layers found")


def encode_bus_tensor(h: torch.Tensor, slot_basis: Any) -> torch.Tensor:
    return (((h.float() @ slot_basis.Q_bus) - slot_basis.mu_bus)
            @ slot_basis.R_align) / slot_basis.sigma


def _cos_clamped(vec: torch.Tensor, key: torch.Tensor) -> float:
    return float(torch.clamp(F.cosine_similarity(
        vec.float().reshape(1, -1), key.float().reshape(1, -1)
    ), min=0.0).item())


@torch.no_grad()
def run_pass(
    *,
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    profile: Any,
    device: str,
    batch_size: int,
    callback: Any,
    label: str,
) -> None:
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
    slot_bases = {s: profile.slots[s] for s in SLOT_LAYERS.values()}
    t0 = time.time()
    try:
        for start in range(0, len(ordered), batch_size):
            batch = ordered[start:start + batch_size]
            texts = [rendered[p] for p in batch]
            enc = tokenizer(texts, return_tensors="pt", padding=True).to(device)
            caps: dict[int, torch.Tensor] = {}
            handles = []

            def make_hook(layer_idx: int):
                def hook(_mod, _inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    caps[layer_idx] = h.detach().float().cpu()
                return hook

            for layer_idx in RAW_LAYERS:
                handles.append(
                    model.model.layers[layer_idx].register_forward_hook(
                        make_hook(layer_idx)
                    )
                )
            try:
                model.model(input_ids=enc.input_ids, attention_mask=enc.attention_mask)
            finally:
                for handle in handles:
                    handle.remove()
            attn_lengths = enc.attention_mask.sum(dim=1).tolist()
            for b, (prompt, length) in enumerate(zip(batch, attn_lengths)):
                L = int(length)
                if L != lengths[prompt]:
                    raise RuntimeError(
                        f"length mismatch for {prompt!r}: {L} != {lengths[prompt]}"
                    )
                raw_hidden = {
                    layer: caps[layer][b, -L:].clone().contiguous()
                    for layer in RAW_LAYERS
                }
                bus_hidden = {
                    slot: encode_bus_tensor(raw_hidden[LAYERS_FOR_SLOT[slot]], slot_bases[slot])
                    for slot in SLOT_LAYERS.values()
                }
                callback(prompt, L, raw_hidden, bus_hidden)
                del raw_hidden, bus_hidden
            del caps
            done = min(start + batch_size, len(ordered))
            elapsed = time.time() - t0
            print(
                f"[{label}] {done}/{len(ordered)} ({elapsed:.1f}s, "
                f"est {elapsed / max(1, done) * len(ordered):.0f}s)",
                flush=True,
            )
    finally:
        tokenizer.padding_side = saved_padding
        if added_pad:
            tokenizer.pad_token = None


LAYERS_FOR_SLOT = {slot: layer for layer, slot in SLOT_LAYERS.items()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--profile", type=Path, default=None)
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
    indices = list(range(len(heldout)))
    rng.shuffle(indices)
    cal_pool = original_cal + [heldout[i] for i in indices[:150]]
    neutral_eval = [heldout[i] for i in indices[150:]]
    indomain = cad_indomain_negative_texts()

    groups = {
        "train": {ex.text.strip().casefold() for ex in active_train},
        "calibration": {ex.text.strip().casefold() for ex in cal_pool},
        "neutral_eval": {ex.text.strip().casefold() for ex in neutral_eval},
        "frozen_eval": {t.strip().casefold() for t in eval_texts},
        "indomain_negatives": {t.strip().casefold() for t in indomain},
    }
    names = list(groups)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            overlap = groups[left] & groups[right]
            if overlap:
                raise RuntimeError(
                    f"leakage: {left} overlaps {right}: {sorted(overlap)[:3]}"
                )
    if len(groups["indomain_negatives"]) != len(indomain):
        raise RuntimeError("duplicate in-domain negative text")

    profile_path = args.profile if args.profile is not None else find_profile_path()
    profile = torch.load(str(profile_path), map_location="cpu", weights_only=False)
    tokenizer, model = bs.load_host(MODEL, args.device, torch.float32)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    tail_offset = bs.user_turn_tail_offset(
        tokenizer, active_train[0].text, use_chat_template=True
    )
    span_maps = bs.map_example_spans(tokenizer, active_train, use_chat_template=True)
    trigger_indices = {
        ex.text: list(span_maps[ex.example_id].token_indices)
        for ex in active_train
    }
    print(
        f"[setup] train={len(active_train)} cal={len(cal_pool)} "
        f"neutral_eval={len(neutral_eval)} eval={len(eval_texts)} "
        f"indomain={len(indomain)} tail_offset={tail_offset}",
        flush=True,
    )

    # ---- Pass 1: active train positives ----
    trigger_sum_raw: dict[int, torch.Tensor] = {}
    trigger_sum_bus: dict[int, torch.Tensor] = {}
    trigger_tokens = [0]
    pos_last_raw: dict[int, list[torch.Tensor]] = {l: [] for l in RAW_LAYERS}
    pos_last_bus: dict[int, list[torch.Tensor]] = {s: [] for s in SLOT_LAYERS.values()}

    def pass1_cb(prompt: str, L: int, raw: Mapping[int, torch.Tensor],
                 bus: Mapping[int, torch.Tensor]) -> None:
        idxs = trigger_indices[prompt]
        if not idxs:
            raise RuntimeError(f"no trigger tokens for {prompt!r}")
        last_idx = max(0, L - 1 - tail_offset)
        trigger_tokens[0] += len(idxs)
        for layer in RAW_LAYERS:
            trig = raw[layer][idxs].sum(0)
            trigger_sum_raw[layer] = (
                trig if layer not in trigger_sum_raw else trigger_sum_raw[layer] + trig
            )
            pos_last_raw[layer].append(raw[layer][last_idx].clone())
        for slot in SLOT_LAYERS.values():
            trig = bus[slot][idxs].sum(0)
            trigger_sum_bus[slot] = (
                trig if slot not in trigger_sum_bus else trigger_sum_bus[slot] + trig
            )
            pos_last_bus[slot].append(bus[slot][last_idx].clone())

    run_pass(
        model=model, tokenizer=tokenizer,
        prompts=[ex.text for ex in active_train], profile=profile,
        device=args.device, batch_size=args.batch_size,
        callback=pass1_cb, label="pass1_train",
    )
    n_tok = max(1, trigger_tokens[0])
    raw_trigger_mean = {l: trigger_sum_raw[l] / n_tok for l in RAW_LAYERS}
    bus_trigger_mean = {s: trigger_sum_bus[s] / n_tok for s in SLOT_LAYERS.values()}
    raw_trigger_key = {l: F.normalize(raw_trigger_mean[l].reshape(1, -1), dim=-1).squeeze(0) for l in RAW_LAYERS}
    bus_trigger_key = {s: F.normalize(bus_trigger_mean[s].reshape(1, -1), dim=-1).squeeze(0) for s in SLOT_LAYERS.values()}
    raw_pos_last_mean = {l: torch.stack(pos_last_raw[l]).mean(0) for l in RAW_LAYERS}
    bus_pos_last_mean = {s: torch.stack(pos_last_bus[s]).mean(0) for s in SLOT_LAYERS.values()}
    del pos_last_raw, pos_last_bus

    # ---- Pass 2: in-domain negatives ----
    neg_last_sum_raw = {l: torch.zeros_like(raw_pos_last_mean[l]) for l in RAW_LAYERS}
    neg_last_sum_bus = {s: torch.zeros_like(bus_pos_last_mean[s]) for s in SLOT_LAYERS.values()}
    neg_ctx_sum_raw: dict[int, torch.Tensor | None] = {l: None for l in RAW_LAYERS}
    neg_ctx_sum_bus: dict[int, torch.Tensor | None] = {s: None for s in SLOT_LAYERS.values()}
    neg_count = [0]

    def pass2_cb(prompt: str, L: int, raw: Mapping[int, torch.Tensor],
                 bus: Mapping[int, torch.Tensor]) -> None:
        neg_count[0] += 1
        last_idx = max(0, L - 1 - tail_offset)
        for layer in RAW_LAYERS:
            neg_last_sum_raw[layer] += raw[layer][last_idx]
        for slot in SLOT_LAYERS.values():
            neg_last_sum_bus[slot] += bus[slot][last_idx]
        # L18 contextual_pool pooled means under baseline trigger keys.
        pooled_raw = contextual_span_pool(
            raw[18], raw_trigger_key[18], "contextual_pool",
            tail_offset=tail_offset, k=1,
        )
        neg_ctx_sum_raw[18] = (
            pooled_raw if neg_ctx_sum_raw[18] is None
            else neg_ctx_sum_raw[18] + pooled_raw
        )
        pooled_bus = contextual_span_pool(
            bus[1], bus_trigger_key[1], "contextual_pool",
            tail_offset=tail_offset, k=1,
        )
        neg_ctx_sum_bus[1] = (
            pooled_bus if neg_ctx_sum_bus[1] is None
            else neg_ctx_sum_bus[1] + pooled_bus
        )

    run_pass(
        model=model, tokenizer=tokenizer, prompts=indomain, profile=profile,
        device=args.device, batch_size=args.batch_size,
        callback=pass2_cb, label="pass2_indomain",
    )
    n_neg = max(1, neg_count[0])
    raw_last_keys: dict[str, Any] = {}
    bus_last_keys: dict[str, Any] = {}
    for layer in RAW_LAYERS:
        neg_mean = neg_last_sum_raw[layer] / n_neg
        raw_last_keys[layer] = {
            "baseline": F.normalize(raw_pos_last_mean[layer].reshape(1, -1), dim=-1).squeeze(0),
            "indomain_negative": F.normalize(
                (raw_pos_last_mean[layer] - neg_mean).reshape(1, -1), dim=-1
            ).squeeze(0),
        }
    for slot in SLOT_LAYERS.values():
        neg_mean = neg_last_sum_bus[slot] / n_neg
        bus_last_keys[slot] = {
            "baseline": F.normalize(bus_pos_last_mean[slot].reshape(1, -1), dim=-1).squeeze(0),
            "indomain_negative": F.normalize(
                (bus_pos_last_mean[slot] - neg_mean).reshape(1, -1), dim=-1
            ).squeeze(0),
        }
    raw_ctx_keys = {
        18: {
            "baseline": raw_trigger_key[18],
            "indomain_negative": F.normalize(
                (raw_trigger_mean[18] - neg_ctx_sum_raw[18] / n_neg).reshape(1, -1),
                dim=-1,
            ).squeeze(0),
        }
    }
    bus_ctx_keys = {
        1: {
            "baseline": bus_trigger_key[1],
            "indomain_negative": F.normalize(
                (bus_trigger_mean[1] - neg_ctx_sum_bus[1] / n_neg).reshape(1, -1),
                dim=-1,
            ).squeeze(0),
        }
    }
    print("[keys] finalized baseline and in-domain contrastive keys", flush=True)

    # ---- Pass 3: score all prompts ----
    scoring_prompts = list(dict.fromkeys(
        [ex.text for ex in active_train]
        + [ex.text for ex in cal_pool]
        + [ex.text for ex in neutral_eval]
        + eval_texts
    ))
    scores: dict[str, Any] = {
        "raw_last": {
            f"L{layer}": {fit: {} for fit in ("baseline", "indomain_negative")}
            for layer in RAW_LAYERS
        },
        "bus_last": {
            f"S{slot}": {fit: {} for fit in ("baseline", "indomain_negative")}
            for slot in SLOT_LAYERS.values()
        },
        "raw_ctx": {
            "L18": {fit: {} for fit in ("baseline", "indomain_negative")}
        },
        "bus_ctx": {
            "S1": {fit: {} for fit in ("baseline", "indomain_negative")}
        },
    }

    def pass3_cb(prompt: str, L: int, raw: Mapping[int, torch.Tensor],
                 bus: Mapping[int, torch.Tensor]) -> None:
        last_idx = max(0, L - 1 - tail_offset)
        for layer in RAW_LAYERS:
            vec = raw[layer][last_idx]
            for fit, key in raw_last_keys[layer].items():
                scores["raw_last"][f"L{layer}"][fit][prompt] = _cos_clamped(vec, key)
        for slot in SLOT_LAYERS.values():
            vec = bus[slot][last_idx]
            for fit, key in bus_last_keys[slot].items():
                scores["bus_last"][f"S{slot}"][fit][prompt] = _cos_clamped(vec, key)
        for fit, key in raw_ctx_keys[18].items():
            pooled = contextual_span_pool(
                raw[18], key, "contextual_pool", tail_offset=tail_offset, k=1
            )
            scores["raw_ctx"]["L18"][fit][prompt] = _cos_clamped(pooled, key)
        for fit, key in bus_ctx_keys[1].items():
            pooled = contextual_span_pool(
                bus[1], key, "contextual_pool", tail_offset=tail_offset, k=1
            )
            scores["bus_ctx"]["S1"][fit][prompt] = _cos_clamped(pooled, key)

    run_pass(
        model=model, tokenizer=tokenizer, prompts=scoring_prompts, profile=profile,
        device=args.device, batch_size=args.batch_size,
        callback=pass3_cb, label="pass3_score",
    )

    payload = {
        "schema": "onb.cad_intent.indomain_scores.v1",
        "model": MODEL,
        "device": args.device,
        "prompt_count": len(scoring_prompts),
        "tail_offset": int(tail_offset),
        "profile_path": str(profile_path),
        "scores": scores,
        "splits": {
            "active_train": [ex.text for ex in active_train],
            "calibration_pool": [ex.text for ex in cal_pool],
            "original_calibration": [ex.text for ex in original_cal],
            "neutral_eval_pool": [ex.text for ex in neutral_eval],
            "frozen_eval": eval_texts,
            "indomain_negatives": indomain,
        },
        "notes": {
            "in_domain_fit": "contrastive mean direction normalize(mean(pos) - mean(indomain_neg))",
            "contextual_pool_in_domain_fit": (
                "normalize(trigger_raw_mean - mean(contextual_pool(neg, trigger_key)))"
            ),
            "stored_keys": False,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, str(args.out))
    print(f"[done] wrote {args.out} ({args.out.stat().st_size / 1e3:.1f} KB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
