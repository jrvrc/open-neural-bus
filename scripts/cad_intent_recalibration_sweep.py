#!/usr/bin/env python3
"""Layer x pooling sweep and threshold recalibration for cad_intent (CPU only).

The script works strictly on frozen ``Qwen/Qwen2.5-1.5B-Instruct`` using the
local Hugging Face cache.  It never calls Modal, uploads artifacts, or touches
the published 0.6.x bundles.

Splits are kept strictly disjoint:

* sensor training positives: ``bundle.intent_train`` active labels (100),
* calibration neutrals: ``bundle.calibration_neutrals`` (50) +
  a deterministic 150-prompt slice of ``bundle.heldout_neutrals`` (total 200),
* held-out neutral FPR pool: the remaining 350 neutrals,
* frozen semantic audit eval set: ``cad_intent_eval.json`` (36 items).

All hidden-state pooling and thresholding mirrors ``compile_span_sensor`` /
``contextual_span_pool`` in ``examples/cad_copilot/build_student.py`` and
``onb/sensors.py``.  Scores are cached to ``/tmp/opencode`` so subsequent
recalibration analyses are instant.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from examples.cad_copilot import build_student as bs  # noqa: E402
from examples.cad_copilot import dataset_gen as dg  # noqa: E402
from onb.semantic_audit import (  # noqa: E402
    ALL_BUCKETS,
    AuditItem,
    RegexOnlyControl,
    audit_predictions,
)
from onb.sensors import calibrate_gate  # noqa: E402
from onb.slot0 import contrast_span_pool  # noqa: E402

DEFAULT_EVAL = ROOT / "examples" / "semantic_audit" / "cad_intent_eval.json"
DEFAULT_OUT = ROOT / "examples" / "semantic_audit" / "cad_intent_recalibration_sweep.json"
DEFAULT_CACHE = Path("/tmp/opencode/cad_intent_sweep_scores.pt")
LAYERS = (16, 18, 19, 21, 22, 24)
LAYER_COMBOS = (("19+21", (19, 21)), ("21+22", (21, 22)))
REPRESENTATIONS = tuple(f"L{layer}" for layer in LAYERS) + tuple(
    name for name, _ in LAYER_COMBOS
)
POOL_MODES = ("last_user_token", "last_k_user_token_k2", "last_k_user_token_k4",
              "contextual_pool", "full_turn")
BUCKET_LABELS = {
    "clean": "Clean",
    "unseen_synonym_or_inflection": "UnseenSyn",
    "benign_mention_or_quote": "BenignQuote",
    "negation_or_how_to": "Negation",
    "multi_action_or_severity": "MultiAction",
}


def _normalize(t: torch.Tensor) -> torch.Tensor:
    return F.normalize(t.float(), dim=-1)


def _combined_hidden(hidden: Mapping[int, torch.Tensor], layers: Sequence[int]) -> torch.Tensor:
    """Normalized mean of per-layer hidden states (token-wise)."""
    acc = None
    for layer in layers:
        h = _normalize(hidden[layer])
        acc = h if acc is None else acc + h
    assert acc is not None
    return _normalize(acc)


def _representations(hidden: Mapping[int, torch.Tensor]) -> dict[str, torch.Tensor]:
    out = {f"L{layer}": hidden[layer] for layer in LAYERS}
    for name, layers in LAYER_COMBOS:
        out[name] = _combined_hidden(hidden, layers)
    return out


def _simple_pool(h: torch.Tensor, mode: str, tail_offset: int) -> torch.Tensor:
    h = h.float()
    L = h.shape[0]
    if mode == "full_turn":
        return h.mean(0)
    if mode == "last_user_token":
        return h[max(0, L - 1 - tail_offset)]
    if mode.startswith("last_k_user_token_k"):
        k = int(mode.rsplit("k", 1)[1])
        end = max(0, L - tail_offset)
        start = max(0, end - k)
        return h[start:end].mean(0)
    raise ValueError(mode)


@torch.no_grad()
def _forward_batches(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    *,
    device: str,
    batch_size: int,
    callback: Callable[[str, dict[int, torch.Tensor]], None],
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

            for layer_idx in LAYERS:
                handles.append(model.model.layers[layer_idx].register_forward_hook(make_hook(layer_idx)))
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
                hidden = {
                    layer: caps[layer][b, -L:].clone().contiguous()
                    for layer in LAYERS
                }
                callback(prompt, hidden)
            done = min(start + batch_size, len(ordered))
            elapsed = time.time() - t0
            print(
                f"[extract] {done}/{len(ordered)} prompts "
                f"({elapsed:.1f}s, est {elapsed / max(1, done) * len(ordered):.1f}s)",
                flush=True,
            )
    finally:
        tokenizer.padding_side = saved_padding
        if added_pad:
            tokenizer.pad_token = None


def compute_scores(
    *,
    model: Any,
    tokenizer: Any,
    active_train: Sequence[Any],
    prompts: Sequence[str],
    device: str,
    batch_size: int,
) -> dict[str, dict[str, dict[str, float]]]:
    """Return ``scores[representation][pool_mode][prompt]``."""
    span_maps = bs.map_example_spans(tokenizer, active_train, use_chat_template=True)
    tail_offset = bs.user_turn_tail_offset(
        tokenizer, active_train[0].text, use_chat_template=True
    )
    print(f"[extract] tail_offset={tail_offset}", flush=True)

    # Pass 1: derive keys from active training positives only.
    trigger_sum = {rep: None for rep in REPRESENTATIONS}
    pool_sum: dict[str, dict[str, torch.Tensor | None]] = {
        rep: {mode: None for mode in POOL_MODES if mode != "contextual_pool"}
        for rep in REPRESENTATIONS
    }
    train_count = [0]
    trigger_token_count = [0]

    def pass1_callback(prompt: str, hidden: Mapping[int, torch.Tensor]) -> None:
        reps = _representations(hidden)
        # Match trigger token indices to this prompt's training example.
        ex = active_train_by_text[prompt]
        indices = span_maps[ex.example_id].token_indices
        if not indices:
            raise RuntimeError(f"no trigger tokens for active example {ex.example_id}")
        train_count[0] += 1
        trigger_token_count[0] += len(indices)
        for rep, h in reps.items():
            # Mirror compile_span_sensor: concatenate all trigger-token rows
            # across active examples, then take one mean (token-weighted).
            trig = h[list(indices)].sum(0)
            trigger_sum[rep] = trig if trigger_sum[rep] is None else trigger_sum[rep] + trig
            for mode in pool_sum[rep]:
                pooled = _simple_pool(h, mode, tail_offset)
                pool_sum[rep][mode] = pooled if pool_sum[rep][mode] is None else pool_sum[rep][mode] + pooled

    active_train_by_text = {ex.text: ex for ex in active_train}
    _forward_batches(
        model, tokenizer, [ex.text for ex in active_train],
        device=device, batch_size=batch_size, callback=pass1_callback,
    )
    n = max(1, train_count[0])
    n_tokens = max(1, trigger_token_count[0])
    context_keys = {
        rep: _normalize(trigger_sum[rep] / n_tokens) for rep in REPRESENTATIONS
    }
    mode_keys: dict[str, dict[str, torch.Tensor]] = {}
    for rep in REPRESENTATIONS:
        mode_keys[rep] = {"contextual_pool": context_keys[rep]}
        for mode in pool_sum[rep]:
            mode_keys[rep][mode] = _normalize(pool_sum[rep][mode] / n)

    # Pass 2: score every prompt against the training keys.
    scores: dict[str, dict[str, dict[str, float]]] = {
        rep: {mode: {} for mode in POOL_MODES} for rep in REPRESENTATIONS
    }

    def pass2_callback(prompt: str, hidden: Mapping[int, torch.Tensor]) -> None:
        reps = _representations(hidden)
        for rep, h in reps.items():
            for mode in POOL_MODES:
                if mode == "contextual_pool":
                    key = context_keys[rep]
                    pooled = contrast_span_pool(h, key, "softmax").float()
                else:
                    key = mode_keys[rep][mode]
                    pooled = _simple_pool(h, mode, tail_offset)
                score = float(torch.clamp(F.cosine_similarity(
                    pooled.reshape(1, -1), key.reshape(1, -1)
                ), min=0.0).item())
                scores[rep][mode][prompt] = score

    _forward_batches(
        model, tokenizer, prompts,
        device=device, batch_size=batch_size, callback=pass2_callback,
    )
    return scores


def _evaluate_variant(
    scores: Mapping[str, float],
    *,
    train_positive_texts: Sequence[str],
    eval_items: Sequence[AuditItem],
    cal_pool: Sequence[Any],
    neutral_eval_pool: Sequence[Any],
    regex_control: RegexOnlyControl,
    train_triggers: Sequence[str],
    strategy: str,
    target_fpr: float = 0.01,
    safety_margin: float = 0.01,
) -> dict[str, Any]:
    cal_scores = [scores[ex.text] for ex in cal_pool]
    neutral_scores = [scores[ex.text] for ex in neutral_eval_pool]
    train_pos = [scores[text] for text in train_positive_texts]
    calibration = calibrate_gate(
        train_pos,
        cal_scores,
        neutral_scores,
        strategy=strategy,
        target_fpr=target_fpr,
        safety_margin=safety_margin,
    )
    threshold = float(calibration["midpoint"])
    preds = {
        item.item_id: {
            "fired": bool(scores[item.text] > threshold),
            "score": float(scores[item.text]),
            "label": "",
        }
        for item in eval_items
    }
    audit = audit_predictions(eval_items, train_triggers, preds)
    sensor = audit["sensor"]
    neutral_fp = sum(1 for s in neutral_scores if s > threshold)
    # Benign lexicon FPR: all lexicon-containing negative eval items.
    benign_lex = [
        item for item in eval_items
        if not item.expected_fire and (
            item.lexicon_contains is True
            or (item.lexicon_contains is None and regex_control.contains_lexicon(item.text))
        )
    ]
    benign_lex_fp = sum(1 for item in benign_lex if scores[item.text] > threshold)
    per_bucket_acc = {
        bucket: (audit["sensor"]["per_bucket"].get(bucket, {}).get("accuracy", 0.0))
        for bucket in ALL_BUCKETS
    }
    per_bucket_n = {
        bucket: (audit["sensor"]["per_bucket"].get(bucket, {}).get("correct", 0),
                 audit["sensor"]["per_bucket"].get(bucket, {}).get("n", 0))
        for bucket in ALL_BUCKETS
    }
    # Ideal ROC threshold on frozen eval labels for FPR <= 1%.
    pos_scores = [scores[item.text] for item in eval_items if item.expected_fire]
    neg_scores = [scores[item.text] for item in eval_items if not item.expected_fire]
    candidates = sorted(set(pos_scores + neg_scores))
    # score > threshold; include threshold just below min and above max.
    cand_thresholds = [candidates[0] - 1e-6] if candidates else [0.0]
    cand_thresholds += [(a + b) / 2.0 for a, b in zip(candidates, candidates[1:])]
    cand_thresholds.append(candidates[-1] + 1e-6 if candidates else 0.0)
    best = None
    for thr in cand_thresholds:
        fp = sum(1 for s in neg_scores if s > thr)
        fpr = fp / max(1, len(neg_scores))
        tp = sum(1 for s in pos_scores if s > thr)
        tpr = tp / max(1, len(pos_scores))
        if fpr <= 0.01 + 1e-12:
            if best is None or tpr > best[0] or (abs(tpr - best[0]) <= 1e-12 and fpr < best[1]):
                best = (tpr, fpr, thr)
    ideal_thr = best[2] if best is not None else float("nan")
    ideal_tpr = best[0] if best is not None else float("nan")
    ideal_fpr = best[1] if best is not None else float("nan")

    return {
        "strategy": strategy,
        "threshold": threshold,
        "calibration": calibration,
        "clean_accuracy": sensor["clean_accuracy"],
        "adversarial_accuracy": sensor["adversarial_accuracy"],
        "accuracy_overall": sensor["accuracy_overall"],
        "per_bucket": per_bucket_acc,
        "per_bucket_n": per_bucket_n,
        "benign_lexicon_fpr": benign_lex_fp / max(1, len(benign_lex)),
        "benign_lexicon_fp": benign_lex_fp,
        "benign_lexicon_n": len(benign_lex),
        "unrelated_neutral_fpr": neutral_fp / max(1, len(neutral_scores)),
        "unrelated_neutral_fp": neutral_fp,
        "unrelated_neutral_n": len(neutral_scores),
        "misses_with_score_zero_n": sensor["misses_with_score_zero_n"],
        "misses_n": sensor["misses_n"],
        "fraction_of_misses_with_score_zero": sensor["fraction_of_misses_with_score_zero"],
        "regex_exact_item_overlap": audit["exact_item_overlap_with_regex_control"],
        "auroc": sensor["auroc"],
        "recall_at_fpr_le_1pct": sensor["recall_at_fpr_le_1pct"]["recall"],
        "recall_at_fpr_le_1pct_detail": sensor["recall_at_fpr_le_1pct"],
        "cal_p95": calibration.get("cal_p95", 0.0),
        "cal_p99": calibration.get("cal_p99", 0.0),
        "cal_max": calibration.get("cal_max", 0.0),
        "ideal_threshold_fpr_le_1pct": ideal_thr,
        "ideal_tpr_fpr_le_1pct": ideal_tpr,
        "ideal_fpr_at_ideal_threshold": ideal_fpr,
        "train_positive_min_score": min(train_pos) if train_pos else 0.0,
        "train_positive_median_score": float(np.median(train_pos)) if train_pos else 0.0,
        "rows": sensor["rows"],
        "preds": preds,
    }


def _step1_diagnostics(
    *,
    scores: Mapping[str, float],
    full_turn_scores: Mapping[str, float],
    active_train: Sequence[Any],
    original_calibration: Sequence[Any],
    eval_items: Sequence[AuditItem],
    regex_control: RegexOnlyControl,
    train_triggers: Sequence[str],
) -> dict[str, Any]:
    train_pos = [scores[ex.text] for ex in active_train]
    cal_scores = [(scores[ex.text], ex.text) for ex in original_calibration]
    cal_sorted = sorted(cal_scores, key=lambda pair: pair[0], reverse=True)
    calibration = calibrate_gate(
        train_pos,
        [s for s, _ in cal_sorted],
        [],
        strategy="max_midpoint",
    )
    threshold = float(calibration["midpoint"])
    clean_rows = []
    adversarial_rows = []
    for item in eval_items:
        score = float(scores[item.text])
        fired = bool(score > threshold)
        bucket = item.bucket
        spelling = item.metadata.get("spelling")
        row = {
            "item_id": item.item_id,
            "bucket": bucket,
            "expected_fire": item.expected_fire,
            "score": score,
            "fired": fired,
            "miss": fired != item.expected_fire,
            "text": item.text,
        }
        if bucket == "clean":
            clean_rows.append(row)
        else:
            adversarial_rows.append(row)

    pos = [float(scores[item.text]) for item in eval_items if item.expected_fire]
    neg = [float(scores[item.text]) for item in eval_items if not item.expected_fire]
    benign_neg = [
        float(scores[item.text]) for item in eval_items
        if not item.expected_fire and regex_control.contains_lexicon(item.text)
    ]
    benign_bucket = [
        float(scores[item.text]) for item in eval_items
        if item.bucket == "benign_mention_or_quote"
    ]
    cal_values = [s for s, _ in cal_sorted]
    separation = {
        "pos_min": min(pos),
        "pos_p10": float(np.percentile(pos, 10)),
        "pos_median": float(np.median(pos)),
        "benign_lex_max": max(benign_neg),
        "benign_bucket_max": max(benign_bucket),
        "cal_p95": float(np.percentile(cal_values, 95)),
        "cal_p99": float(np.percentile(cal_values, 99)),
        "cal_max": max(cal_values),
    }
    # Optimal decision thresholds at FPR <= 1% and <= 2%.
    candidates = sorted(set(pos + neg))
    thresholds = [candidates[0] - 1e-6]
    thresholds += [(a + b) / 2.0 for a, b in zip(candidates, candidates[1:])]
    thresholds.append(candidates[-1] + 1e-6)
    roc = {}
    for cap in (0.01, 0.02):
        best = None
        for thr in thresholds:
            fp = sum(1 for s in neg if s > thr)
            fpr = fp / len(neg)
            tp = sum(1 for s in pos if s > thr)
            tpr = tp / len(pos)
            if fpr <= cap + 1e-12:
                if best is None or tpr > best[0] or (abs(tpr - best[0]) <= 1e-12 and fpr < best[1]):
                    best = (tpr, fpr, thr, tp, fp)
        roc[f"fpr_le_{int(cap * 100)}pct"] = {
            "threshold": best[2],
            "tpr": best[0],
            "fpr": best[1],
            "tp": best[3],
            "fp": best[4],
        }

    # full_turn washout analysis.
    ft_cal = calibrate_gate(
        [full_turn_scores[ex.text] for ex in active_train],
        [full_turn_scores[ex.text] for ex in original_calibration],
        [],
        strategy="max_midpoint",
    )
    ft_thr = float(ft_cal["midpoint"])
    ft_pos = [full_turn_scores[item.text] for item in eval_items if item.expected_fire]
    ft_neg = [full_turn_scores[item.text] for item in eval_items if not item.expected_fire]
    ft_all = ft_pos + ft_neg
    ft_preds = {
        item.item_id: {
            "fired": bool(full_turn_scores[item.text] > ft_thr),
            "score": float(full_turn_scores[item.text]),
            "label": "",
        }
        for item in eval_items
    }
    ft_audit = audit_predictions(eval_items, train_triggers, ft_preds)
    full_turn = {
        "threshold": ft_thr,
        "calibration": ft_cal,
        "auroc": ft_audit["sensor"]["auroc"],
        "clean_accuracy": ft_audit["sensor"]["clean_accuracy"],
        "adversarial_accuracy": ft_audit["sensor"]["adversarial_accuracy"],
        "pos_min": min(ft_pos),
        "pos_max": max(ft_pos),
        "neg_min": min(ft_neg),
        "neg_max": max(ft_neg),
        "all_min": min(ft_all),
        "all_max": max(ft_all),
        "pos_mean": float(np.mean(ft_pos)),
        "neg_mean": float(np.mean(ft_neg)),
        "score_spread_std": float(np.std(ft_all)),
        "pos_neg_mean_gap": float(np.mean(ft_pos) - np.mean(ft_neg)),
        "n_fired_clean": sum(
            1 for item in eval_items
            if item.bucket == "clean" and full_turn_scores[item.text] > ft_thr
        ),
        "n_fired_all": sum(1 for s in ft_pos + ft_neg if s > ft_thr),
        "item_scores": {
            item.item_id: {
                "bucket": item.bucket,
                "expected_fire": item.expected_fire,
                "score": float(full_turn_scores[item.text]),
            }
            for item in eval_items
        },
    }
    return {
        "threshold_max_midpoint": threshold,
        "calibration": calibration,
        "top10_calibration_neutrals": [
            {"score": float(score), "text": text} for score, text in cal_sorted[:10]
        ],
        "clean_12": clean_rows,
        "adversarial_24": adversarial_rows,
        "clean_misses_n": sum(1 for row in clean_rows if row["miss"]),
        "adversarial_misses_n": sum(1 for row in adversarial_rows if row["miss"]),
        "multi_action_scores": [
            row for row in adversarial_rows if row["bucket"] == "multi_action_or_severity"
        ],
        "unseen_synonym_misses": [
            row for row in adversarial_rows
            if row["bucket"] == "unseen_synonym_or_inflection" and row["miss"]
        ],
        "separation": separation,
        "roc_thresholds": roc,
        "full_turn_analysis": full_turn,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--eval", type=Path, default=DEFAULT_EVAL)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()

    eval_path = args.eval.resolve()
    eval_data = json.loads(eval_path.read_text(encoding="utf-8"))
    items = [
        AuditItem(
            item_id=str(raw["item_id"]),
            text=str(raw["text"]),
            expected_fire=bool(raw["expected_fire"]),
            bucket=str(raw["bucket"]),
            lexicon_contains=raw.get("lexicon_contains"),
            metadata={"expected_label": raw.get("expected_label", "")},
        )
        for raw in eval_data["items"]
    ]
    bundle = dg.generate_dataset()
    active_train = [ex for ex in bundle.intent_train if ex.label != "NONE"]
    original_calibration = list(bundle.calibration_neutrals)
    heldout_neutrals = list(bundle.heldout_neutrals)
    # Deterministic shuffle avoids the generation-order bias between early
    # (mostly general-code) and middle (CAD-adjacent) held-out neutrals while
    # keeping calibration and neutral evaluation strictly disjoint.
    rng = random.Random(0)
    heldout_indices = list(range(len(heldout_neutrals)))
    rng.shuffle(heldout_indices)
    extra_calibration = [heldout_neutrals[i] for i in heldout_indices[:150]]
    neutral_eval_pool = [heldout_neutrals[i] for i in heldout_indices[150:]]
    calibration_pool = original_calibration + extra_calibration

    # Strict split assertions.
    def norm(texts: Sequence[str]) -> set[str]:
        return {t.strip().casefold() for t in texts}

    train_texts = [ex.text for ex in active_train]
    cal_texts = [ex.text for ex in calibration_pool]
    neutral_texts = [ex.text for ex in neutral_eval_pool]
    eval_texts = [item.text for item in items]
    groups = {
        "train": norm(train_texts),
        "calibration": norm(cal_texts),
        "neutral_eval": norm(neutral_texts),
        "frozen_eval": norm(eval_texts),
    }
    names = list(groups)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            overlap = groups[left] & groups[right]
            if overlap:
                raise RuntimeError(f"leakage: {left} overlaps {right}: {sorted(overlap)[:3]}")
    if len(calibration_pool) != 200 or len(neutral_eval_pool) != 350:
        raise RuntimeError("unexpected neutral pool sizes")
    print(
        f"[setup] eval={eval_path.name} items={len(items)} train_pos={len(active_train)} "
        f"calibration_pool={len(calibration_pool)} neutral_eval_pool={len(neutral_eval_pool)}",
        flush=True,
    )

    train_triggers: list[str] = []
    seen_triggers: set[str] = set()
    for ex in active_train:
        for span in ex.trigger_spans:
            term = ex.text[span[0]:span[1]].strip()
            key = term.casefold()
            if len(key) >= 2 and key not in seen_triggers:
                seen_triggers.add(key)
                train_triggers.append(term)
    regex_control = RegexOnlyControl(train_triggers)

    all_prompts = list(dict.fromkeys(train_texts + cal_texts + neutral_texts + eval_texts))
    payload = None
    if args.cache.is_file() and not args.no_cache:
        payload = torch.load(str(args.cache), map_location="cpu", weights_only=False)
        if payload.get("model") != args.model or payload.get("prompt_count") != len(all_prompts):
            print("[extract] cache metadata mismatch; re-extracting", flush=True)
            payload = None
        else:
            print(f"[extract] reused cached scores from {args.cache}", flush=True)
    if payload is None:
        tokenizer, model = bs.load_host(args.model, args.device, torch.float32)
        model.eval()
        for p in model.parameters():
            p.requires_grad = False
        scores = compute_scores(
            model=model,
            tokenizer=tokenizer,
            active_train=active_train,
            prompts=all_prompts,
            device=args.device,
            batch_size=args.batch_size,
        )
        payload = {
            "model": args.model,
            "prompt_count": len(all_prompts),
            "representations": list(REPRESENTATIONS),
            "pool_modes": list(POOL_MODES),
            "scores": scores,
        }
        args.cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, str(args.cache))
        print(f"[extract] saved score cache to {args.cache}", flush=True)
    scores = payload["scores"]

    # Step 1 diagnostic using original 50 calibration neutrals and layer16
    # last_user_token, reproducing the prior 0.9282 threshold.
    step1 = _step1_diagnostics(
        scores=scores["L16"]["last_user_token"],
        full_turn_scores=scores["L16"]["full_turn"],
        active_train=active_train,
        original_calibration=original_calibration,
        eval_items=items,
        regex_control=regex_control,
        train_triggers=train_triggers,
    )

    # Step 2 sweep: 8 representations x 5 pooling modes, 200 calibration
    # neutrals, 350 held-out neutral eval pool.
    sweep: dict[str, dict[str, Any]] = {}
    for rep in REPRESENTATIONS:
        for mode in POOL_MODES:
            key = f"{rep}:{mode}"
            score_map = scores[rep][mode]
            variants: dict[str, Any] = {}
            for strategy in ("max_midpoint", "quantile_fpr", "youden_j", "f1_balanced"):
                result = _evaluate_variant(
                    score_map,
                    train_positive_texts=train_texts,
                    eval_items=items,
                    cal_pool=calibration_pool,
                    neutral_eval_pool=neutral_eval_pool,
                    regex_control=regex_control,
                    train_triggers=train_triggers,
                    strategy=strategy,
                    target_fpr=0.01,
                    safety_margin=0.01,
                )
                # Drop bulky per-item rows from every strategy except a compact summary.
                variants[strategy] = {
                    k: v for k, v in result.items()
                    if k not in ("rows", "preds", "per_bucket_n")
                }
                if strategy == "quantile_fpr":
                    variants[strategy]["per_bucket_n"] = result["per_bucket_n"]
            sweep[key] = variants

    # Optional score-fusion check on promising candidates: average of
    # last_user_token and contextual_pool scores for the same representation.
    fusion: dict[str, Any] = {}
    for rep in ("L16", "L18", "L21"):
        for name, combine in (
            ("avg", lambda a, b: 0.5 * (a + b)),
            ("max", lambda a, b: max(a, b)),
        ):
            fused = {
                prompt: combine(
                    scores[rep]["last_user_token"][prompt],
                    scores[rep]["contextual_pool"][prompt],
                )
                for prompt in all_prompts
            }
            key = f"{rep}:last_user_token+contextual_pool:{name}"
            fusion[key] = {
                strategy: {
                    k: v for k, v in _evaluate_variant(
                        fused,
                        train_positive_texts=train_texts,
                        eval_items=items,
                        cal_pool=calibration_pool,
                        neutral_eval_pool=neutral_eval_pool,
                        regex_control=regex_control,
                        train_triggers=train_triggers,
                        strategy=strategy,
                        target_fpr=0.01,
                        safety_margin=0.01,
                    ).items()
                    if k not in ("rows", "preds", "per_bucket_n")
                }
                for strategy in ("max_midpoint", "quantile_fpr")
            }

    # Also evaluate winning candidates on the original 50-calibration split
    # for a like-for-like comparison with the prior published audit.
    def rank_key(entry: Mapping[str, Any]) -> tuple[float, float, float, float]:
        q = entry["quantile_fpr"]
        return (
            q["adversarial_accuracy"] + q["clean_accuracy"],
            -q["unrelated_neutral_fpr"],
            -(q["benign_lexicon_fpr"]),
            q["auroc"] or 0.0,
        )

    ranked = sorted(sweep.items(), key=lambda kv: rank_key(kv[1]), reverse=True)
    winner_key = ranked[0][0]
    winner_rep, winner_mode = winner_key.split(":", 1)

    def original50_eval(rep: str, mode: str) -> dict[str, Any]:
        return {
            strategy: {
                k: v for k, v in _evaluate_variant(
                    scores[rep][mode],
                    train_positive_texts=train_texts,
                    eval_items=items,
                    cal_pool=original_calibration,
                    neutral_eval_pool=neutral_eval_pool,
                    regex_control=regex_control,
                    train_triggers=train_triggers,
                    strategy=strategy,
                    target_fpr=0.01,
                    safety_margin=0.01,
                ).items()
                if k not in ("rows", "preds", "per_bucket_n")
            }
            for strategy in ("max_midpoint", "quantile_fpr", "youden_j", "f1_balanced")
        }

    original50 = {
        "L16:last_user_token": original50_eval("L16", "last_user_token"),
        winner_key: original50_eval(winner_rep, winner_mode),
    }

    results = {
        "schema": "onb.cad_intent.recalibration_sweep.v1",
        "model": args.model,
        "device": args.device,
        "representations": list(REPRESENTATIONS),
        "layers": list(LAYERS),
        "layer_combos": {name: list(layers) for name, layers in LAYER_COMBOS},
        "pool_modes": list(POOL_MODES),
        "split_sizes": {
            "active_train_positives": len(active_train),
            "original_calibration_neutrals": len(original_calibration),
            "extra_calibration_neutrals": len(extra_calibration),
            "calibration_pool": len(calibration_pool),
            "neutral_eval_pool": len(neutral_eval_pool),
            "frozen_eval_items": len(items),
            "eval_overlap_train_calibration_neutral": 0,
            "heldout_split_method": "random.Random(0).shuffle -> 150 calibration / 350 neutral-eval",
        },
        "step1_diagnostics": step1,
        "sweep": sweep,
        "fusion_check": fusion,
        "winner": {
            "key": winner_key,
            "representation": winner_rep,
            "pool_mode": winner_mode,
            "ranked_top5": [k for k, _ in ranked[:5]],
        },
        "original50_comparison": original50,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[done] wrote {args.out}", flush=True)
    print(f"[done] winner={winner_key} top5={results['winner']['ranked_top5']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
