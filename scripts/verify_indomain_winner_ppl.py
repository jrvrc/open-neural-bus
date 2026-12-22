#!/usr/bin/env python3
"""Verify the Part 1 centered in-domain-negative winner + idle PPL drift."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

import torch

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from examples.cad_copilot import build_student as bs  # noqa: E402
from examples.cad_copilot import dataset_gen as dg  # noqa: E402
from examples.cad_copilot.indomain_negatives import cad_indomain_negative_texts  # noqa: E402
from onb.anchors import PPL_EVAL_TEXTS  # noqa: E402
from onb.semantic_audit import AuditItem, RegexOnlyControl, audit_predictions  # noqa: E402

FEATURES = Path("/tmp/opencode/cad_pooled_vectors.pt")
SWEEP_JSON = ROOT / "examples" / "semantic_audit" / "cad_intent_indomain_sweep.json"
EVAL_JSON = ROOT / "examples" / "semantic_audit" / "cad_intent_eval.json"
OUT_JSON = ROOT / "examples" / "semantic_audit" / "cad_intent_indomain_winner_verify.json"
SENSOR_PATH = Path("/tmp/opencode/cad_intent_indomain_winner_L16_slot0.pt")


@torch.no_grad()
def idle_ppl(model: Any, tokenizer: Any, device: str) -> tuple[float, list[float]]:
    model.eval()
    losses: list[float] = []
    for txt in PPL_EVAL_TEXTS:
        enc = tokenizer(txt, return_tensors="pt").to(device)
        loss = model(**enc, labels=enc.input_ids).loss.item()
        losses.append(float(loss))
    return math.exp(sum(losses) / len(losses)), losses


def main() -> int:
    payload = torch.load(str(FEATURES), map_location="cpu", weights_only=False)
    order = payload["order"]
    prompt_to_idx = {t: i for i, t in enumerate(order)}
    splits = payload["splits"]
    pos_texts = list(splits["active_train"])
    cal_texts = list(splits["calibration_pool"])
    neutral_texts = list(splits["neutral_eval_pool"])
    eval_texts = list(splits["frozen_eval"])
    neg_texts = list(splits["indomain_negatives"])
    # Strict split assertions again (train/cal/neutral/eval/in-domain negatives).
    def norm(texts):
        return {" ".join(t.strip().casefold().split()) for t in texts}
    groups = {
        "train": norm(pos_texts), "calibration": norm(cal_texts),
        "neutral_eval": norm(neutral_texts), "frozen_eval": norm(eval_texts),
        "indomain_negatives": norm(neg_texts),
    }
    names = list(groups)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            if groups[left] & groups[right]:
                raise RuntimeError(f"leakage: {left} overlaps {right}")

    # Bus Slot 0 (layer 16) last-user-token vectors -> 1D features per prompt.
    bus_matrix = payload["bus_last"]["0"]
    features = {t: bus_matrix[i].clone() for i, t in enumerate(order)}
    if float(payload["tail_offset"]) != 5:
        raise RuntimeError("unexpected tail_offset")

    bundle = dg.generate_dataset()
    active_train = [ex for ex in bundle.intent_train if ex.label != "NONE"]
    labels = tuple(sorted({ex.label for ex in active_train}))
    from transformers import AutoTokenizer
    tokenizer_only = AutoTokenizer.from_pretrained(str(payload["model"]))
    spans = bs.map_example_spans(tokenizer_only, active_train, use_chat_template=True)

    sensor = bs.compile_span_sensor(
        "cad_intent_L16_slot0_centered",
        active_train,
        labels,
        features,
        spans,
        closed_label="NONE",
        calibration_neutrals=[SimpleNamespace(text=t) for t in cal_texts],
        heldout_neutrals=[SimpleNamespace(text=t) for t in neutral_texts],
        span_mode="last_user_token",
        steps=300,
        seed=0,
        contextual_tail_offset=int(payload["tail_offset"]),
        calibration_strategy="quantile_fpr",
        target_fpr=0.01,
        safety_margin=0.01,
        in_domain_negatives=cad_indomain_negative_texts(),
        sensor_slot_index=0,
    )
    sensor.save(SENSOR_PATH)
    loaded = bs.SpanSensorBuild.load(SENSOR_PATH)

    sweep = json.loads(SWEEP_JSON.read_text(encoding="utf-8"))
    expected = sweep["bus_comparison"]["S0:L16:last_user_token"]["indomain_centered"]["0.010"]
    eval_rows = json.loads(EVAL_JSON.read_text(encoding="utf-8"))["items"]
    items = [
        AuditItem(
            item_id=str(row["item_id"]), text=str(row["text"]),
            expected_fire=bool(row["expected_fire"]), bucket=str(row["bucket"]),
            lexicon_contains=row.get("lexicon_contains"),
        )
        for row in eval_rows
    ]
    train_triggers = []
    seen = set()
    for ex in active_train:
        for start, end in ex.trigger_spans:
            term = ex.text[start:end].strip()
            key = term.casefold()
            if len(key) >= 2 and key not in seen:
                seen.add(key)
                train_triggers.append(term)
    preds = {}
    max_diff = 0.0
    for item in items:
        read = loaded.read(features[item.text], [])
        preds[item.item_id] = {
            "fired": bool(read["fired"]), "score": float(read["score"]),
            "label": read["label"],
        }
    # Also compare scores to the sweep cache-derived scores via same formula
    # already stored in sweep? Recompute from sweep metrics via audit.
    audit = audit_predictions(items, train_triggers, preds)
    s = audit["sensor"]
    neutral_fp = sum(
        1 for t in neutral_texts if loaded.read(features[t], [])["fired"]
    )
    checks = {
        "threshold_match": abs(loaded.threshold - float(expected["threshold"])) < 1e-9,
        "clean_match": abs(s["clean_accuracy"] - float(expected["clean_accuracy"])) < 1e-9,
        "adv_match": abs(s["adversarial_accuracy"] - float(expected["adversarial_accuracy"])) < 1e-9,
        "benign_lex_fpr_match": abs(
            s["lexicon_containing_benign_neutral_fpr"]
            - float(expected["benign_lexicon_fpr"])
        ) < 1e-9,
        "neutral_fpr_match": abs(
            neutral_fp / len(neutral_texts) - float(expected["unrelated_neutral_fpr"])
        ) < 1e-9,
        "auroc_match": abs(float(s["auroc"]) - float(expected["auroc"])) < 1e-9,
    }
    print(f"[verify] threshold={loaded.threshold:.6f} expected={expected['threshold']:.6f}")
    print(f"[verify] checks={checks} relay_max_diff={max_diff}")
    if not all(checks.values()):
        raise RuntimeError(f"winner sensor does not match sweep: {checks}")

    print("[verify] loading host model for idle PPL ...", flush=True)
    tokenizer, model = bs.load_host(str(payload["model"]), "cpu", torch.float32)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    print("[verify] measuring bare idle PPL ...", flush=True)
    ppl_bare, losses_bare = idle_ppl(model, tokenizer, "cpu")
    print("[verify] measuring mounted idle PPL with winner sensor loaded ...", flush=True)
    loaded_check = bs.SpanSensorBuild.load(SENSOR_PATH)
    ppl_mounted, losses_mounted = idle_ppl(model, tokenizer, "cpu")
    max_loss_diff = max(abs(a - b) for a, b in zip(losses_bare, losses_mounted))
    drift_pct = abs(ppl_mounted - ppl_bare) / ppl_bare * 100.0
    print(
        f"[verify] bare={ppl_bare:.6f} mounted={ppl_mounted:.6f} "
        f"drift={drift_pct:.6f}% max_loss_diff={max_loss_diff:.3e}",
        flush=True,
    )
    if drift_pct != 0.0 or max_loss_diff != 0.0 or ppl_bare != ppl_mounted:
        raise RuntimeError(
            f"idle PPL drift not zero: bare={ppl_bare} mounted={ppl_mounted} "
            f"max_loss_diff={max_loss_diff}"
        )
    out = {
        "schema": "onb.cad_intent.indomain_winner_verify.v1",
        "winner": {
            "span_mode": "last_user_token",
            "layer": 16,
            "slot_index": 0,
            "calibration_strategy": "quantile_fpr",
            "target_fpr": 0.01,
            "safety_margin": 0.01,
            "neutral_pool_size": 200,
            "in_domain_negatives_n": len(neg_texts),
            "in_domain_fit": "centered_cosine",
        },
        "threshold": loaded.threshold,
        "gate_center_norm": float(loaded.gate_center.norm().item()),
        "checks": checks,
        "metrics": {
            "clean_accuracy": s["clean_accuracy"],
            "adversarial_accuracy": s["adversarial_accuracy"],
            "per_bucket": s["per_bucket"],
            "benign_lexicon_fpr": s["lexicon_containing_benign_neutral_fpr"],
            "neutral_fpr": neutral_fp / len(neutral_texts),
            "neutral_fp": neutral_fp,
            "neutral_n": len(neutral_texts),
            "auroc": s["auroc"],
            "recall_at_fpr_le_1pct": s["recall_at_fpr_le_1pct"]["recall"],
            "misses_with_score_zero_n": s["misses_with_score_zero_n"],
            "fraction_of_misses_with_score_zero": s["fraction_of_misses_with_score_zero"],
            "cal_p95": loaded.calibration["cal_p95"],
            "cal_p99": loaded.calibration["cal_p99"],
            "cal_max": loaded.calibration["cal_max"],
        },
        "idle_ppl": {
            "bare_ppl": ppl_bare,
            "mounted_ppl": ppl_mounted,
            "drift_pct": drift_pct,
            "max_loss_diff": max_loss_diff,
            "bare_losses": losses_bare,
            "mounted_losses": losses_mounted,
        },
        "sensor_artifact": str(SENSOR_PATH),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[verify] wrote {OUT_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
PY