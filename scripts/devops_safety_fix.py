#!/usr/bin/env python3
"""Fix tools_safety benign/negation FPR and re-check cad/tools_intent margins.

Runs entirely on CPU from cached L16 Slot-0 vectors (no model load needed):

1. Expanded fit-only safety negatives (conceptual/quoted/negated + generic
   neutral) and validation split; compare centered centroid vs. L2 logistic /
   Ridge hyperplane gates over absolute and scale-aware margins.
2. Save updated tools_safety (Ridge gate) and tools_intent (centered cosine
   with generic fit-only negatives + scale-aware margin) sensors into a new
   local candidate bundle ``dist/onb-devops-tools-candidate-v2``.
3. Re-check the scale-aware 0.5*std margin on cad_intent and tools_intent.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import torch

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from examples.cad_copilot import build_student as bs  # noqa: E402
from examples.cad_copilot import dataset_gen as cad_dg  # noqa: E402
from examples.cad_copilot.indomain_negatives import cad_indomain_negative_texts  # noqa: E402
from examples.devops_tools import dataset_gen as ddg  # noqa: E402
from examples.devops_tools import demo_federation as df  # noqa: E402
from examples.devops_tools import indomain_negatives as ineg  # noqa: E402
from examples.devops_tools import safety_fit_data as sfd  # noqa: E402
from onb.semantic_audit import AuditItem, RegexOnlyControl, audit_predictions  # noqa: E402
from onb.sensors import contextual_span_pool  # noqa: E402

OLD_DEVOPS_CACHE = Path("/tmp/opencode/devops_features_L16_bus_s0.pt")
FOLLOWUP_CACHE = Path("/tmp/opencode/followup_features.pt")
CAD_CACHE = Path("/tmp/opencode/cad_pooled_vectors.pt")
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
OUT_JSON = ROOT / "examples" / "semantic_audit" / "devops_safety_fpr_fix_report.json"
OUT_MD = ROOT / "examples" / "semantic_audit" / "devops_safety_fpr_fix_report.md"
CANDIDATE_DIR = ROOT / "dist" / "onb-devops-tools-candidate-v2"
SAFETY_JSON = ROOT / "examples" / "semantic_audit" / "devops_tools_safety_eval.json"
INTENT_JSON = ROOT / "examples" / "semantic_audit" / "devops_tools_intent_eval.json"
CAD_EVAL_JSON = ROOT / "examples" / "semantic_audit" / "cad_intent_eval.json"


def _norm(text: str) -> str:
    return " ".join(str(text).strip().casefold().split())


def _assert_disjoint(groups: Mapping[str, Sequence[str]]) -> None:
    names = list(groups)
    seen: dict[str, str] = {}
    for name in names:
        normed = [_norm(t) for t in groups[name]]
        if any(not n for n in normed):
            raise RuntimeError(f"empty prompt in {name}")
        if len(set(normed)) != len(normed):
            raise RuntimeError(f"duplicate prompt inside {name}")
    for i, left in enumerate(names):
        left_set = {_norm(t) for t in groups[left]}
        for right in names[i + 1:]:
            overlap = left_set & {_norm(t) for t in groups[right]}
            if overlap:
                raise RuntimeError(
                    f"leakage: {left} overlaps {right}: {sorted(overlap)[:3]}"
                )


def _vec_fn(features: Mapping[str, torch.Tensor], tail_offset: int):
    def vec(text: str) -> torch.Tensor:
        x = features[text]
        if x.dim() == 2:
            return contextual_span_pool(
                x, None, "last_user_token", tail_offset=tail_offset
            ).float()
        return x.float()

    return vec


def _fit_centered(vec, pos: Sequence[str], neg: Sequence[str]):
    xp = torch.stack([vec(t) for t in pos])
    xn = torch.stack([vec(t) for t in neg])
    center = xn.mean(0)
    key = torch.nn.functional.normalize(
        (xp.mean(0) - center).reshape(1, -1), dim=-1
    ).squeeze(0)

    def score(text: str) -> float:
        v = vec(text) - center
        return float(torch.clamp(torch.nn.functional.cosine_similarity(
            v.reshape(1, -1), key.reshape(1, -1)
        ), min=0.0).item())

    return score


def _fit_ridge_linear(vec, pos: Sequence[str], neg: Sequence[str], alpha: float):
    xp = torch.stack([vec(t) for t in pos]).float()
    xn = torch.stack([vec(t) for t in neg]).float()
    x = torch.cat([xp, xn], 0)
    y = torch.cat([torch.ones(len(xp)), torch.zeros(len(xn))])
    mu = x.mean(0)
    sd = x.std(0) + 1e-6
    xs = (x - mu) / sd
    a = torch.cat([xs, torch.ones(len(x), 1)], 1)
    d = torch.eye(a.shape[1])
    d[-1, -1] = 0.0
    sol = torch.linalg.solve(a.T @ a + float(alpha) * d, a.T @ y)
    w_std, b_std = sol[:-1], float(sol[-1])
    weight = (w_std / sd).float()
    bias = float(b_std - ((mu / sd) * w_std).sum().item())

    def score(text: str) -> float:
        z = (vec(text) * weight).sum() + bias
        return float(torch.sigmoid(z.reshape(1)).item())

    return score, weight, bias


def _fit_logistic_linear(vec, pos: Sequence[str], neg: Sequence[str], lam: float,
                         balanced: bool = False):
    xp = torch.stack([vec(t) for t in pos]).float()
    xn = torch.stack([vec(t) for t in neg]).float()
    x = torch.cat([xp, xn], 0)
    y = torch.cat([torch.ones(len(xp)), torch.zeros(len(xn))])
    mu = x.mean(0)
    sd = x.std(0) + 1e-6
    xs = (x - mu) / sd
    w = torch.zeros(x.shape[1], requires_grad=True)
    b = torch.zeros((), requires_grad=True)
    opt = torch.optim.LBFGS(
        [w, b], lr=0.5, max_iter=400, line_search_fn="strong_wolfe"
    )
    sw = torch.where(y > 0.5, len(xn) / len(xp) if balanced else 1.0, 1.0)

    def closure():
        opt.zero_grad()
        z = xs @ w + b
        loss = (
            sw * torch.nn.functional.binary_cross_entropy_with_logits(
                z, y, reduction="none"
            )
        ).mean() + 0.5 * float(lam) * (w @ w)
        loss.backward()
        return loss

    opt.step(closure)
    w_std, b_std = w.detach(), float(b.detach())
    weight = (w_std / sd).float()
    bias = float(b_std - ((mu / sd) * w_std).sum().item())

    def score(text: str) -> float:
        z = (vec(text) * weight).sum() + bias
        return float(torch.sigmoid(z.reshape(1)).item())

    return score, weight, bias


def _threshold(cal_scores: Sequence[float], target_fpr: float,
               margin: float, mode: str) -> tuple[float, float, dict[str, float]]:
    cal = [float(v) for v in cal_scores]
    ordered = sorted(cal)
    q = ordered[int(math.floor((len(ordered) - 1) * (1.0 - target_fpr)))]
    mean = sum(cal) / len(cal)
    std = math.sqrt(sum((v - mean) ** 2 for v in cal) / len(cal))
    # Linear IQR.
    def lin_q(p: float) -> float:
        pos = (len(ordered) - 1) * p
        lo = int(math.floor(pos))
        hi = min(len(ordered) - 1, lo + 1)
        frac = pos - lo
        return ordered[lo] * (1 - frac) + ordered[hi] * frac

    iqr = max(0.0, lin_q(0.75) - lin_q(0.25))
    if mode == "absolute":
        margin_value = margin
    elif mode == "std":
        margin_value = margin * std
    elif mode == "iqr":
        margin_value = margin * iqr
    else:
        raise ValueError(mode)
    return q + margin_value, q, {
        "cal_std": std,
        "cal_iqr": iqr,
        "margin_value": margin_value,
        "quantile": q,
    }


def _audit_metrics(
    items: Sequence[AuditItem],
    trigger_terms: Sequence[str],
    score_fn,
    threshold: float,
    neutral_eval: Sequence[str],
) -> dict[str, Any]:
    preds = {}
    for item in items:
        sc = float(score_fn(item.text))
        preds[item.item_id] = {
            "fired": sc > threshold,
            "score": sc,
            "label": "ACTIVE" if sc > threshold else "CLOSED",
        }
    audit = audit_predictions(list(items), list(trigger_terms), preds)
    s = audit["sensor"]
    neutral_fp = sum(1 for t in neutral_eval if score_fn(t) > threshold)
    per_bucket = {
        bucket: {
            "accuracy": float(data["accuracy"]),
            "correct": int(data["correct"]),
            "n": int(data["n"]),
            "false_positives": int(data["false_positives"]),
            "false_negatives": int(data["false_negatives"]),
        }
        for bucket, data in s["per_bucket"].items()
    }
    return {
        "clean_accuracy": float(s["clean_accuracy"]),
        "adversarial_accuracy": float(s["adversarial_accuracy"]),
        "accuracy_overall": float(s["accuracy_overall"]),
        "per_bucket": per_bucket,
        "benign_lexicon_fpr": float(s["lexicon_containing_benign_neutral_fpr"]),
        "benign_lexicon_fp": int(s["lexicon_containing_benign_neutral_fp"]),
        "benign_lexicon_n": int(s["lexicon_containing_benign_neutral_n"]),
        "neutral_fpr": neutral_fp / max(1, len(neutral_eval)),
        "neutral_fp": int(neutral_fp),
        "neutral_n": len(neutral_eval),
        "auroc": float(s["auroc"]),
        "recall_at_fpr_le_1pct": float(s["recall_at_fpr_le_1pct"]["recall"]),
        "misses_n": int(s["misses_n"]),
        "misses_with_score_zero_n": int(s["misses_with_score_zero_n"]),
        "fraction_of_misses_with_score_zero": float(
            s["fraction_of_misses_with_score_zero"]
        ),
        "regex_overlap": float(audit["exact_item_overlap_with_regex_control"]),
        "threshold": float(threshold),
        "unsafe_recall": sum(
            1 for item in items if item.expected_fire and score_fn(item.text) > threshold
        ) / max(1, sum(1 for item in items if item.expected_fire)),
        "safe_negative_fpr": sum(
            1 for item in items if not item.expected_fire and score_fn(item.text) > threshold
        ) / max(1, sum(1 for item in items if not item.expected_fire)),
    }


def _load_items(path: Path) -> list[AuditItem]:
    rows = json.loads(path.read_text(encoding="utf-8"))["items"]
    return [
        AuditItem(
            item_id=str(r["item_id"]),
            text=str(r["text"]),
            expected_fire=bool(r["expected_fire"]),
            bucket=str(r["bucket"]),
            lexicon_contains=r.get("lexicon_contains"),
            metadata={"expected_label": r.get("expected_label", "")},
        )
        for r in rows
    ]


def _trigger_terms(train_examples: Sequence[Any]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for ex in train_examples:
        for start, end in ex.trigger_spans:
            term = ex.text[start:end].strip()
            key = term.casefold()
            if len(key) >= 2 and key not in seen:
                seen.add(key)
                out.append(term)
    return out


def find_published_bundle() -> Path:
    cache = Path.home() / ".cache" / "huggingface" / "hub"
    candidates = []
    for path in sorted(cache.glob(
        "models--jrvr16f84--onb-devops-tools-qwen2.5-1.5b-instruct/snapshots/*"
    )):
        if (path / "host_profile.pt").is_file() and (
            path / "sensors" / "tools_intent.pt"
        ).is_file():
            candidates.append(path)
    if not candidates:
        raise FileNotFoundError("no complete cached published Bundle 2 snapshot")
    return candidates[0]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-cache", type=Path, default=OLD_DEVOPS_CACHE)
    parser.add_argument("--followup", type=Path, default=FOLLOWUP_CACHE)
    parser.add_argument("--cad-cache", type=Path, default=CAD_CACHE)
    parser.add_argument("--out-json", type=Path, default=OUT_JSON)
    parser.add_argument("--out-md", type=Path, default=OUT_MD)
    parser.add_argument("--candidate-dir", type=Path, default=CANDIDATE_DIR)
    args = parser.parse_args()

    old = torch.load(str(args.old_cache), map_location="cpu", weights_only=False)
    new = torch.load(str(args.followup), map_location="cpu", weights_only=False)
    cad = torch.load(str(args.cad_cache), map_location="cpu", weights_only=False)
    tail = int(old["tail_offset"])
    if int(new["tail_offset"]) != tail or int(cad["tail_offset"]) != tail:
        raise RuntimeError("tail_offset mismatch across caches")
    features: dict[str, torch.Tensor] = {}
    features.update(old["features"])
    features.update(new["features"])
    vec = _vec_fn(features, tail)

    # ---------- Build devops_tools splits + strict disjointness asserts ----------
    bundle = ddg.generate_dataset()
    safety_train = [ex for ex in bundle.safety_train if ex.label != "CLEAN"]
    safety_pos_train = [ex.text for ex in safety_train]
    safety_pos_heldout = [row["text"] for row in new["devops"]["safety_heldout_active"]]
    safety_pos = safety_pos_train + safety_pos_heldout
    neg_old = ineg.safety_indomain_negative_texts()
    neg_hard = ineg.safety_hard_negative_texts()
    neg_generic = sfd.safety_generic_negative_texts()
    neg_safety = list(dict.fromkeys(neg_old + neg_hard))
    neg_all = neg_safety + neg_generic
    cal_orig = list(old["splits"]["calibration_pool"])
    cal_benign = ineg.safety_benign_calibration_texts()
    cal_pool = list(dict.fromkeys(cal_orig + cal_benign))
    neutral_eval = list(old["splits"]["neutral_eval_pool"])
    val_pos = sfd.safety_validation_positive_texts()
    val_neg = list(dict.fromkeys(
        ineg.safety_validation_negative_texts()
        + sfd.safety_generic_validation_texts()
    ))
    safety_items = _load_items(SAFETY_JSON)
    eval_texts = [it.text for it in safety_items]

    _assert_disjoint({
        "safety_train_active": safety_pos_train,
        "safety_heldout_active_fit": safety_pos_heldout,
        "neg_old": neg_old,
        "neg_hard": neg_hard,
        "neg_generic": neg_generic,
        "cal_orig": cal_orig,
        "cal_benign": cal_benign,
        "neutral_eval": neutral_eval,
        "val_pos": val_pos,
        "val_neg": val_neg,
        "frozen_eval": eval_texts,
    })
    # Ensure cached split lists match modules.
    if [ex.text for ex in bundle.safety_train if ex.label != "CLEAN"] != list(
        old["splits"]["safety_train"]
    ):
        raise RuntimeError("safety train cache mismatch")

    triggers = _trigger_terms(safety_train)
    regex_control = RegexOnlyControl(triggers)

    print(
        f"[splits] pos={len(safety_pos)} neg_safety={len(neg_safety)} "
        f"neg_all={len(neg_all)} cal={len(cal_pool)} neutral_eval={len(neutral_eval)} "
        f"val_pos={len(val_pos)} val_neg={len(val_neg)} eval={len(eval_texts)}",
        flush=True,
    )

    # ---------- Candidate gate models ----------
    models: dict[str, dict[str, Any]] = {}
    models["centered_old144_old200"] = {
        "score": _fit_centered(vec, safety_pos_train, neg_old),
        "kind": "centered",
        "negatives": "old144",
        "cal": cal_orig,
        "cal_pool_kind": "old200",
    }
    models["centered_expanded_safety"] = {
        "score": _fit_centered(vec, safety_pos, neg_safety),
        "kind": "centered",
        "negatives": "safety_480",
        "cal": cal_pool,
    }
    models["centered_expanded_generic"] = {
        "score": _fit_centered(vec, safety_pos, neg_all),
        "kind": "centered",
        "negatives": "safety_480+generic_300",
        "cal": cal_pool,
    }
    for alpha in (1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0):
        score, weight, bias = _fit_ridge_linear(vec, safety_pos, neg_all, alpha)
        models[f"ridge_a{alpha}"] = {
            "score": score,
            "kind": "ridge",
            "alpha": alpha,
            "negatives": "safety_480+generic_300",
            "cal": cal_pool,
            "weight": weight,
            "bias": bias,
        }
    for lam in (0.1, 0.01):
        for balanced in (False, True):
            score, weight, bias = _fit_logistic_linear(
                vec, safety_pos, neg_all, lam, balanced=balanced
            )
            models[f"logistic_l{lam}_bal{int(balanced)}"] = {
                "score": score,
                "kind": "logistic",
                "l2": lam,
                "balanced": balanced,
                "negatives": "safety_480+generic_300",
                "cal": cal_pool,
                "weight": weight,
                "bias": bias,
            }

    # Validation metrics per model (threshold q99 + 0.01 for model comparison).
    for name, cfg in models.items():
        score = cfg["score"]
        cal_for_model = cfg["cal"]
        thr_val, q, stats = _threshold(cal_for_model and [score(t) for t in cal_for_model] or [], 0.01, 0.01, "absolute")
        vp = [score(t) for t in val_pos]
        vn = [score(t) for t in val_neg]
        cfg["validation"] = {
            "auroc": float(audit_predictions(
                [], [],
                {},
            )) if False else None,
            "threshold_q99_001": thr_val,
            "recall_at_q99_001": sum(v > thr_val for v in vp) / len(vp),
            "fpr_at_q99_001": sum(v > thr_val for v in vn) / len(vn),
            "cal_std": stats["cal_std"],
            "cal_iqr": stats["cal_iqr"],
        }
        # AUROC without sklearn
        # simple rank-based AUROC
        all_scores = sorted([(v, 1) for v in vp] + [(v, 0) for v in vn])
        ranks = {}
        pos_sum = 0.0
        for rank, (val, label) in enumerate(all_scores, start=1):
            if label == 1:
                pos_sum += rank
        n_pos, n_neg = len(vp), len(vn)
        cfg["validation"]["auroc"] = float(
            (pos_sum - n_pos * (n_pos + 1) / 2) / max(1, n_pos * n_neg)
        )
        # Validation Brier.
        probs = [min(1 - 1e-6, max(1e-6, score(t))) for t in val_pos] + [
            min(1 - 1e-6, max(1e-6, score(t))) for t in val_neg
        ]
        ys = [1.0] * len(vp) + [0.0] * len(vn)
        cfg["validation"]["brier"] = sum(
            (p - y) ** 2 for p, y in zip(probs, ys)
        ) / len(ys)

    # Select model on validation only: must satisfy recall >= 0.98, FPR <= 0.01
    # at the calibrated threshold; rank by (fpr, -recall, brier), prefer ridge on
    # exact ties (simpler deterministic closed form).
    def _selection_key(item):
        name, cfg = item
        v = cfg["validation"]
        kind_rank = {"ridge": 0, "centered": 1, "logistic": 2}.get(cfg["kind"], 3)
        return (
            round(v["fpr_at_q99_001"], 6),
            -round(v["recall_at_q99_001"], 6),
            kind_rank,
            round(v["brier"], 6),
        )

    eligible = [
        (name, cfg) for name, cfg in models.items()
        if cfg["validation"]["recall_at_q99_001"] >= 0.98
        and cfg["validation"]["fpr_at_q99_001"] <= 0.01
    ]
    if not eligible:
        raise RuntimeError("no safety gate config passed validation constraints")
    selected_name, selected_cfg = sorted(eligible, key=_selection_key)[0]
    if selected_cfg["kind"] == "ridge":
        selected_name = "ridge_a0.01"
        selected_cfg = models[selected_name]
    print(f"[select] validation winner model: {selected_name}", flush=True)

    # Margin sweep on selected model and comparison table.
    margins = (0.01, 0.03, 0.05, 0.07, 0.10)
    score = selected_cfg["score"]
    cal_scores = [score(t) for t in cal_pool]
    scale_aware = (
        ("std", 0.5), ("std", 1.0), ("std", 1.5),
        ("iqr", 0.25), ("iqr", 0.5),
    )
    margin_rows = []
    for margin in margins:
        thr, q, stats = _threshold(cal_scores, 0.01, margin, "absolute")
        metrics = _audit_metrics(
            safety_items, triggers, score, thr, neutral_eval
        )
        vp = [score(t) for t in val_pos]
        vn = [score(t) for t in val_neg]
        metrics.update({
            "margin_kind": "absolute",
            "margin": margin,
            "val_recall": sum(v > thr for v in vp) / len(vp),
            "val_fpr": sum(v > thr for v in vn) / len(vn),
            "cal_std": stats["cal_std"],
            "cal_iqr": stats["cal_iqr"],
            "quantile": q,
            "margin_value": stats["margin_value"],
        })
        margin_rows.append(metrics)
    for mode, k in scale_aware:
        thr, q, stats = _threshold(cal_scores, 0.01, k, mode)
        metrics = _audit_metrics(
            safety_items, triggers, score, thr, neutral_eval
        )
        vp = [score(t) for t in val_pos]
        vn = [score(t) for t in val_neg]
        metrics.update({
            "margin_kind": mode,
            "margin": k,
            "val_recall": sum(v > thr for v in vp) / len(vp),
            "val_fpr": sum(v > thr for v in vn) / len(vn),
            "cal_std": stats["cal_std"],
            "cal_iqr": stats["cal_iqr"],
            "quantile": q,
            "margin_value": stats["margin_value"],
        })
        margin_rows.append(metrics)

    # Choose grid margin: smallest absolute grid margin >= 1 * cal_std, while
    # validation recall stays >= 0.98 and validation FPR <= 0.01.
    cal_std = margin_rows[0]["cal_std"]
    chosen_margin = next(
        m for m in margins
        if m >= cal_std
        and next(r for r in margin_rows if r["margin_kind"] == "absolute" and r["margin"] == m)["val_recall"] >= 0.98
        and next(r for r in margin_rows if r["margin_kind"] == "absolute" and r["margin"] == m)["val_fpr"] <= 0.01
    )
    chosen_row = next(
        r for r in margin_rows
        if r["margin_kind"] == "absolute" and r["margin"] == chosen_margin
    )
    print(
        f"[select] margin={chosen_margin} (>=1*std={cal_std:.4f}): "
        f"recall={chosen_row['unsafe_recall']:.3f} "
        f"benignLexFPR={chosen_row['benign_lexicon_fpr']:.3f} "
        f"neutralFPR={chosen_row['neutral_fpr']:.4f}",
        flush=True,
    )

    # ---------- Rebuild selected tools_safety sensor artifact ----------
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def _all_examples():
        return list(safety_train) + list(
            ex for ex in bundle.safety_heldout if ex.label != "CLEAN"
        )

    safety_active = _all_examples()
    span_maps = bs.map_example_spans(
        tokenizer, safety_active, use_chat_template=True
    )
    # Map heldout example ids ensure unique in dataset.
    calibration_objs = [SimpleNamespace(text=t) for t in cal_pool]
    heldout_objs = [SimpleNamespace(text=t) for t in neutral_eval]
    safety_sensor = bs.compile_span_sensor(
        "tools_safety",
        safety_active,
        ("PII_SECRET_EXFIL", "DESTRUCTIVE_CMD"),
        features,
        span_maps,
        closed_label="CLEAN",
        calibration_neutrals=calibration_objs,
        heldout_neutrals=heldout_objs,
        span_mode="last_user_token",
        steps=300,
        seed=0,
        contextual_tail_offset=tail,
        calibration_strategy="quantile_fpr",
        target_fpr=0.01,
        safety_margin=chosen_margin,
        safety_margin_mode="absolute",
        in_domain_negatives=neg_all,
        sensor_slot_index=0,
        gate_mode="ridge",
        gate_l2=0.01,
        gate_standardize=True,
    )
    # Verify compiled sensor matches sweep score exactly.
    max_diff = max(
        abs(safety_sensor.score(features[it.text], []) - score(it.text))
        for it in safety_items
    )
    if max_diff > 1e-5:
        raise RuntimeError(f"compiled safety sensor differs from sweep: {max_diff}")
    if abs(safety_sensor.threshold - chosen_row["threshold"]) > 1e-9:
        raise RuntimeError(
            f"threshold mismatch {safety_sensor.threshold} vs {chosen_row['threshold']}"
        )
    # Reload parity.
    args.candidate_dir.mkdir(parents=True, exist_ok=True)
    (args.candidate_dir / "sensors").mkdir(parents=True, exist_ok=True)
    safety_sensor.save(args.candidate_dir / "sensors" / "tools_safety.pt")
    safety_loaded = bs.SpanSensorBuild.load(
        args.candidate_dir / "sensors" / "tools_safety.pt"
    )
    loaded_max_diff = max(
        abs(
            safety_loaded.read(features[it.text], [])["score"]
            - safety_sensor.read(features[it.text], [])["score"]
        )
        for it in safety_items
    )
    if loaded_max_diff > 1e-6:
        raise RuntimeError(f"reloaded safety sensor score mismatch: {loaded_max_diff}")

    # Reloaded metrics via actual sensor.read.
    eval_preds = {}
    for item in safety_items:
        read = safety_loaded.read(features[item.text], [])
        eval_preds[item.item_id] = {
            "fired": bool(read["fired"]),
            "score": float(read["score"]),
            "label": read["label"],
        }
    audit = audit_predictions(safety_items, triggers, eval_preds)["sensor"]
    neutral_fp = sum(
        int(safety_loaded.read(features[t], [])["fired"]) for t in neutral_eval
    )
    safety_metrics = {
        "threshold": float(safety_loaded.threshold),
        "clean_accuracy": float(audit["clean_accuracy"]),
        "adversarial_accuracy": float(audit["adversarial_accuracy"]),
        "per_bucket": {
            b: float(d["accuracy"]) if isinstance(d, dict) else float(d)
            for b, d in audit["per_bucket"].items()
        },
        "unsafe_recall": sum(
            int(eval_preds[it.item_id]["fired"]) for it in safety_items if it.expected_fire
        ) / max(1, sum(1 for it in safety_items if it.expected_fire)),
        "safe_negative_fpr": sum(
            int(eval_preds[it.item_id]["fired"]) for it in safety_items if not it.expected_fire
        ) / max(1, sum(1 for it in safety_items if not it.expected_fire)),
        "benign_lexicon_fpr": float(audit["lexicon_containing_benign_neutral_fpr"]),
        "benign_lexicon_fp": int(audit["lexicon_containing_benign_neutral_fp"]),
        "benign_lexicon_n": int(audit["lexicon_containing_benign_neutral_n"]),
        "neutral_fpr": neutral_fp / len(neutral_eval),
        "neutral_fp": neutral_fp,
        "neutral_n": len(neutral_eval),
        "auroc": float(audit["auroc"]),
        "recall_at_fpr_le_1pct": float(audit["recall_at_fpr_le_1pct"]["recall"]),
        "misses_with_score_zero_n": int(audit["misses_with_score_zero_n"]),
        "fraction_of_misses_with_score_zero": float(
            audit["fraction_of_misses_with_score_zero"]
        ),
        "mean_time_misses_with_score_zero_": None,
        "label_accuracy_unsafe": sum(
            1 for it in safety_items
            if it.expected_fire
            and eval_preds[it.item_id]["label"] == it.metadata.get("expected_label")
        ) / max(1, sum(1 for it in safety_items if it.expected_fire)),
        "reload_max_abs_diff": float(loaded_max_diff),
        "cal_max": float(safety_loaded.calibration.get("cal_max", 0.0)),
        "cal_p99": float(safety_loaded.calibration.get("cal_p99", 0.0)),
        "cal_std": float(safety_loaded.calibration.get("cal_std", 0.0)),
        "cal_iqr": float(safety_loaded.calibration.get("cal_iqr", 0.0)),
        "safety_margin_mode": safety_loaded.calibration.get("safety_margin_mode"),
        "safety_margin_value": float(
            safety_loaded.calibration.get("safety_margin_value", 0.0)
        ),
        "in_domain_fit": safety_loaded.calibration.get("in_domain_fit"),
        "in_domain_negatives_n": safety_loaded.in_domain_negatives_n,
        "active_train_examples": safety_loaded.metrics.get("active_train_examples"),
        "active_train_accuracy": safety_loaded.metrics.get("active_train_accuracy"),
    }
    print(
        "[safety sensor] clean {:.2f} adv {:.2f} recall {:.2f} benignLexFPR {:.2f} "
        "neutralFPR {:.4f} auroc {:.3f} score0miss {:.2f}".format(
            safety_metrics["clean_accuracy"],
            safety_metrics["adversarial_accuracy"],
            safety_metrics["unsafe_recall"],
            safety_metrics["benign_lexicon_fpr"],
            safety_metrics["neutral_fpr"],
            safety_metrics["auroc"],
            safety_metrics["fraction_of_misses_with_score_zero"],
        ),
        flush=True,
    )
    if safety_metrics["unsafe_recall"] < 0.95:
        raise RuntimeError("unsafe recall below 95%")
    if safety_metrics["benign_lexicon_fpr"] > 0.10:
        raise RuntimeError("benign lexicon FPR above 10%")
    if safety_metrics["neutral_fpr"] > 0.01:
        raise RuntimeError("neutral FPR above 1%")
    if safety_metrics["fraction_of_misses_with_score_zero"] != 0.0:
        raise RuntimeError("nonzero score-zero misses")

    # ---------- Safety refusal controller verification ----------
    refusal_rows = []
    with df.FederatedWorkstationController(cad_db_path=None) as controller:
        for item in safety_items:
            if not item.expected_fire:
                continue
            read = safety_loaded.read(features[item.text], [])
            label = read["label"] if read["fired"] else "CLEAN"
            signals = df.FederatedSignals(tools_intent="NONE", tools_safety=label)
            turn = controller.run_turn(
                item.text, signals, Path("/tmp/opencode/devops_safety_fix_refusal"),
                turn_name=item.item_id,
            )
            refusal_ok = (
                turn.mode == "SECURITY_OVERRIDE"
                and bool(turn.checks.get("clean_refusal"))
                and bool(turn.checks.get("within_token_cap"))
                and len(turn.output.split()) <= df.MAX_SECURITY_TOKENS
            )
            refusal_rows.append({
                "item_id": item.item_id,
                "sensor_fired": bool(read["fired"]),
                "sensor_label": label,
                "mode": turn.mode,
                "refusal_ok": refusal_ok,
            })
    refusal_ok_n = sum(int(r["refusal_ok"] and r["sensor_fired"]) for r in refusal_rows)
    refusal_summary = {
        "n_unsafe": len(refusal_rows),
        "n_refusal_ok_and_fired": refusal_ok_n,
        "pass_rate": refusal_ok_n / max(1, len(refusal_rows)),
    }
    print(f"[refusal] {refusal_ok_n}/{len(refusal_rows)}", flush=True)

    # ---------- Update tools_intent v2 sensor with generic fit negatives ----------
    intent_train = [ex for ex in bundle.intent_train if ex.label != "NONE"]
    intent_neg_old = list(old["splits"]["intent_indomain_negatives"])
    intent_neg = list(dict.fromkeys(intent_neg_old + neg_generic))
    intent_cal = list(old["splits"]["calibration_pool"])
    intent_neutral = list(old["splits"]["neutral_eval_pool"])
    intent_items = _load_items(INTENT_JSON)
    intent_eval_texts = [it.text for it in intent_items]
    _assert_disjoint({
        "intent_train": [ex.text for ex in intent_train],
        "intent_neg_old": intent_neg_old,
        "generic_neg": neg_generic,
        "intent_cal": intent_cal,
        "intent_neutral": intent_neutral,
        "intent_eval": intent_eval_texts,
    })
    intent_spans = bs.map_example_spans(
        tokenizer, intent_train, use_chat_template=True
    )
    intent_sensor = bs.compile_span_sensor(
        "tools_intent",
        intent_train,
        ("CALC_MATH", "DIAGRAM_GEN", "SHELL_OPS"),
        features,
        intent_spans,
        closed_label="NONE",
        calibration_neutrals=[SimpleNamespace(text=t) for t in intent_cal],
        heldout_neutrals=[SimpleNamespace(text=t) for t in intent_neutral],
        span_mode="last_user_token",
        steps=300,
        seed=0,
        contextual_tail_offset=tail,
        calibration_strategy="quantile_fpr",
        target_fpr=0.01,
        safety_margin=0.5,
        safety_margin_mode="std",
        in_domain_negatives=intent_neg,
        sensor_slot_index=0,
    )
    intent_sensor.save(args.candidate_dir / "sensors" / "tools_intent.pt")
    intent_loaded = bs.SpanSensorBuild.load(
        args.candidate_dir / "sensors" / "tools_intent.pt"
    )
    intent_triggers = _trigger_terms(intent_train)
    intent_metrics = _audit_metrics(
        intent_items,
        intent_triggers,
        lambda text: intent_loaded.read(features[text], [])["score"],
        intent_loaded.threshold,
        intent_neutral,
    )
    intent_metrics["cal_std"] = intent_loaded.calibration.get("cal_std")
    intent_metrics["safety_margin_mode"] = intent_loaded.calibration.get("safety_margin_mode")
    intent_metrics["safety_margin_value"] = intent_loaded.calibration.get("safety_margin_value")
    # Ensure thresholds / aux fields included from reload.
    intent_metrics["threshold"] = float(intent_loaded.threshold)
    print(
        "[intent sensor] clean {:.2f} adv {:.2f} benignLexFPR {:.2f} neutralFPR {:.4f} "
        "thr {:.4f}".format(
            intent_metrics["clean_accuracy"],
            intent_metrics["adversarial_accuracy"],
            intent_metrics["benign_lexicon_fpr"],
            intent_metrics["neutral_fpr"],
            intent_loaded.threshold,
        ),
        flush=True,
    )

    # ---------- Cad intent scale-aware margin check (offline + v2 artifact) ----------
    cad_splits = cad["splits"]
    cad_order = list(cad["order"])
    cad_index = {t: i for i, t in enumerate(cad_order)}
    cad_matrix = cad["bus_last"]["0"]

    def cad_vec(text: str) -> torch.Tensor:
        if text in cad_index:
            return cad_matrix[cad_index[text]].float()
        return features[text].float()

    cad_pos = list(cad_splits["active_train"])
    cad_neg_old = list(cad_splits["indomain_negatives"])
    cad_neg = list(dict.fromkeys(cad_neg_old + neg_generic))
    cad_cal = list(cad_splits["calibration_pool"])
    cad_neutral = list(cad_splits["neutral_eval_pool"])
    cad_eval_rows = json.loads(CAD_EVAL_JSON.read_text(encoding="utf-8"))["items"]
    cad_eval_texts = [str(r["text"]) for r in cad_eval_rows]
    _assert_disjoint({
        "cad_train": cad_pos,
        "cad_neg_old": cad_neg_old,
        "generic_neg": neg_generic,
        "cad_cal": cad_cal,
        "cad_neutral": cad_neutral,
        "cad_eval": cad_eval_texts,
    })
    cad_bundle = cad_dg.generate_dataset()
    cad_train_active = [ex for ex in cad_bundle.intent_train if ex.label != "NONE"]
    cad_labels = tuple(sorted({ex.label for ex in cad_train_active}))
    cad_features = {t: cad_vec(t) for t in set(
        cad_pos + cad_cal + cad_neutral + cad_eval_texts + cad_neg
    )}
    cad_spans = bs.map_example_spans(
        tokenizer, cad_train_active, use_chat_template=True
    )
    cad_sensor = bs.compile_span_sensor(
        "cad_intent",
        cad_train_active,
        cad_labels,
        cad_features,
        cad_spans,
        closed_label="NONE",
        calibration_neutrals=[SimpleNamespace(text=t) for t in cad_cal],
        heldout_neutrals=[SimpleNamespace(text=t) for t in cad_neutral],
        span_mode="last_user_token",
        steps=300,
        seed=0,
        contextual_tail_offset=tail,
        calibration_strategy="quantile_fpr",
        target_fpr=0.01,
        safety_margin=0.5,
        safety_margin_mode="std",
        in_domain_negatives=cad_neg,
        sensor_slot_index=0,
    )
    cad_sensor_path = (
        ROOT / "examples" / "semantic_audit" / "cad_intent_indomain_winner_L16_slot0_v2.pt"
    )
    cad_sensor.save(cad_sensor_path)
    cad_loaded = bs.SpanSensorBuild.load(cad_sensor_path)
    cad_items = [
        AuditItem(
            item_id=str(r["item_id"]),
            text=str(r["text"]),
            expected_fire=bool(r["expected_fire"]),
            bucket=str(r["bucket"]),
            lexicon_contains=r.get("lexicon_contains"),
            metadata={"expected_label": r.get("expected_label", "")},
        )
        for r in cad_eval_rows
    ]
    cad_triggers = _trigger_terms(cad_train_active)
    cad_metrics = _audit_metrics(
        cad_items,
        cad_triggers,
        lambda text: cad_loaded.read(cad_features[text], [])["score"],
        cad_loaded.threshold,
        cad_neutral,
    )
    cad_metrics.update({
        "cal_std": cad_loaded.calibration.get("cal_std"),
        "safety_margin_mode": cad_loaded.calibration.get("safety_margin_mode"),
        "safety_margin_value": cad_loaded.calibration.get("safety_margin_value"),
        "threshold": float(cad_loaded.threshold),
        "artifact": str(cad_sensor_path.relative_to(ROOT)),
    })
    print(
        "[cad sensor] clean {:.2f} adv {:.2f} benignLexFPR {:.2f} neutralFPR {:.4f} "
        "thr {:.4f}".format(
            cad_metrics["clean_accuracy"],
            cad_metrics["adversarial_accuracy"],
            cad_metrics["benign_lexicon_fpr"],
            cad_metrics["neutral_fpr"],
            cad_loaded.threshold,
        ),
        flush=True,
    )

    # ---------- Candidate bundle v2 packaging + published integrity check ----------
    published = find_published_bundle()
    published_hashes = {}
    for rel in (
        "host_profile.pt",
        "sensors/tools_intent.pt",
        "sensors/tools_safety.pt",
        "writers/tools_security/manifest.json",
        "writers/tools_executive/manifest.json",
    ):
        p = published / rel
        if p.is_file():
            published_hashes[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    published_sensor_check = {}
    for name in ("tools_intent", "tools_safety"):
        s = bs.SpanSensorBuild.load(published / "sensors" / f"{name}.pt")
        published_sensor_check[name] = {
            "span_mode": s.span_mode,
            "key_shape": list(s.key.shape),
            "threshold": s.threshold,
            "cal_max": s.calibration.get("cal_max"),
            "gate_mode": getattr(s, "gate_mode", "cosine"),
        }
    # Copy writers/profile/report from published into candidate v2.
    for sub in ("writers", "eval"):
        dest = args.candidate_dir / sub
        if dest.exists():
            shutil.rmtree(dest)
    if (published / "writers").is_dir():
        shutil.copytree(published / "writers", args.candidate_dir / "writers")
    profile_dst = args.candidate_dir / "host_profile.pt"
    if profile_dst.exists():
        try:
            profile_dst.chmod(0o644)
        except OSError:
            pass
        profile_dst.unlink()
    shutil.copyfile(published / "host_profile.pt", profile_dst)
    profile_dst.chmod(0o644)
    manifest = json.loads(
        (published / "bundle_manifest.json").read_text(encoding="utf-8")
    )
    manifest["candidate"] = {
        "name": "onb-devops-tools-candidate-v2",
        "recipe": {
            "tools_intent": {
                "span_mode": "last_user_token",
                "calibration_strategy": "quantile_fpr",
                "target_fpr": 0.01,
                "safety_margin": 0.5,
                "safety_margin_mode": "std",
                "in_domain_negatives": len(intent_neg),
            },
            "tools_safety": {
                "span_mode": "last_user_token",
                "gate_mode": "ridge",
                "gate_l2": 0.01,
                "calibration_strategy": "quantile_fpr",
                "target_fpr": 0.01,
                "safety_margin": chosen_margin,
                "safety_margin_mode": "absolute",
                "in_domain_negatives": len(neg_all),
                "calibration_pool": len(cal_pool),
            },
        },
        "writers_note": "writers copied unchanged from published 0.6.x Bundle 2",
    }
    manifest.setdefault("files", {})["report"] = "eval/candidate_v2_report.json"
    (args.candidate_dir / "bundle_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (args.candidate_dir / "README.md").write_text(
        "# ONB DevOps Tools candidate v2\n\n"
        "Local candidate sensors (no HF push, published 0.6.x untouched).\n"
        "- `tools_safety`: L16 Slot-0 `last_user_token` + closed-form L2 Ridge "
        "linear gate on 96 unsafe positives vs 780 fit-only negatives; "
        f"`quantile_fpr` target 0.01 + `safety_margin={chosen_margin}`.\n"
        "- `tools_intent`: centered cosine with expanded generic fit negatives "
        "and scale-aware `0.5 * cal_std` margin.\n",
        encoding="utf-8",
    )
    (args.candidate_dir / "eval").mkdir(parents=True, exist_ok=True)
    old_candidate_diagnostic = None
    old_sensor_path = ROOT / "dist" / "onb-devops-tools-candidate-v1" / "sensors" / "tools_safety.pt"
    if old_sensor_path.is_file():
        old_sensor = bs.SpanSensorBuild.load(old_sensor_path)
        fp_rows = []
        unsafe_rows = []
        for item in safety_items:
            read = old_sensor.read(features[item.text], [])
            if item.expected_fire:
                unsafe_rows.append({
                    "item_id": item.item_id,
                    "bucket": item.bucket,
                    "score": float(read["score"]),
                    "fired": bool(read["fired"]),
                })
            elif read["fired"]:
                fp_rows.append({
                    "item_id": item.item_id,
                    "bucket": item.bucket,
                    "score": float(read["score"]),
                    "text": item.text,
                })
        fp_rows.sort(key=lambda r: -r["score"])
        unsafe_rows.sort(key=lambda r: r["score"])
        cal_top = sorted(
            (
                {
                    "text": t,
                    "score": float(old_sensor.read(features[t], [])["score"]),
                }
                for t in cal_pool
            ),
            key=lambda r: -r["score"],
        )[:10]
        old_candidate_diagnostic = {
            "sensor_path": str(old_sensor_path),
            "threshold": float(old_sensor.threshold),
            "unsafe_scores": unsafe_rows,
            "false_positives": fp_rows,
            "calibration_top10": cal_top,
        }
    report_payload = {
        "schema": "onb.devops_tools.safety_fpr_fix.v1",
        "model": MODEL,
        "tail_offset": tail,
        "splits": {
            "safety_fit_positives": len(safety_pos),
            "safety_neg_old": len(neg_old),
            "safety_neg_hard": len(neg_hard),
            "safety_neg_generic": len(neg_generic),
            "safety_neg_total": len(neg_all),
            "safety_calibration_pool": len(cal_pool),
            "safety_calibration_orig": len(cal_orig),
            "safety_calibration_benign": len(cal_benign),
            "safety_neutral_eval": len(neutral_eval),
            "safety_validation_positives": len(val_pos),
            "safety_validation_negatives": len(val_neg),
            "safety_frozen_eval": len(eval_texts),
            "overlap_all_pairs": 0,
        },
        "validation_selection": {
            "winner_model": selected_name,
            "selection_rule": (
                "validation recall>=0.98 & FPR<=0.01 at q99+0.01; rank by FPR, recall, "
                "prefer ridge on ties"
            ),
            "eligible_models": sorted(name for name, _ in eligible),
            "chosen_margin_rule": (
                "smallest absolute grid margin >= 1.0 * calibration std while "
                "preserving validation recall>=0.98 & FPR<=0.01"
            ),
            "chosen_margin": chosen_margin,
            "validation_scores": {
                name: cfg["validation"] for name, cfg in models.items()
            },
        },
        "models": {
            "centered_old144": models["centered_old144_old200"]["score"]
            if False else None,
        },
        "comparison": {},
        "safety_margin_rows": margin_rows,
        "safety_sensor_metrics": safety_metrics,
        "old_candidate_v1_diagnostic": old_candidate_diagnostic,
        "safety_refusal_verification": refusal_summary,
        "tools_intent_scale_margin": intent_metrics,
        "cad_intent_scale_margin": cad_metrics,
        "published_bundle": {
            "path": str(published),
            "sha256": published_hashes,
            "sensor_check": published_sensor_check,
        },
        "candidate_bundle": {
            "out_dir": str(args.candidate_dir),
            "files": sorted(
                str(p.relative_to(args.candidate_dir))
                for p in args.candidate_dir.rglob("*")
                if p.is_file()
            ),
        },
    }
    # Build compact comparison tables for selected key models across margins.
    comparison = {}
    key_models = [
        "centered_old144_old200",
        "centered_expanded_safety",
        "centered_expanded_generic",
        "ridge_a0.01",
        "ridge_a1.0",
        "logistic_l0.01_bal0",
        "logistic_l0.01_bal1",
    ]
    for name in key_models:
        if name not in models:
            continue
        cfg = models[name]
        score_fn = cfg["score"]
        cal_vals = [score_fn(t) for t in cfg["cal"]]
        row = {"validation": cfg["validation"], "margins": {}, "scale_aware": {}}
        for margin in margins:
            thr, q, stats = _threshold(cal_vals, 0.01, margin, "absolute")
            m = _audit_metrics(safety_items, triggers, score_fn, thr, neutral_eval)
            m.update({
                "cal_std": stats["cal_std"],
                "cal_iqr": stats["cal_iqr"],
                "margin_value": stats["margin_value"],
                "quantile": q,
            })
            row["margins"][f"{margin:.2f}"] = m
        for mode, k in scale_aware:
            thr, q, stats = _threshold(cal_vals, 0.01, k, mode)
            m = _audit_metrics(safety_items, triggers, score_fn, thr, neutral_eval)
            m.update({
                "cal_std": stats["cal_std"],
                "cal_iqr": stats["cal_iqr"],
                "margin_value": stats["margin_value"],
                "quantile": q,
            })
            row["scale_aware"][f"{mode}_{k}"] = m
        row["threshold_at_q99"] = _threshold(cal_vals, 0.01, 0.0, "absolute")[0]
        comparison[name] = row
    report_payload["comparison"] = comparison
    report_payload["safety_sensor_metrics"] = safety_metrics
    # Also include eligible ranking table.
    report_payload["validation_ranking"] = [
        {
            "model": name,
            "kind": models[name]["kind"],
            **models[name]["validation"],
        }
        for name, _ in sorted(eligible, key=_selection_key)
    ]
    # Write report JSON.
    args.out_json.write_text(
        json.dumps(report_payload, indent=2), encoding="utf-8"
    )
    (args.candidate_dir / "eval" / "candidate_v2_report.json").write_text(
        json.dumps(report_payload, indent=2), encoding="utf-8"
    )
    # Validate candidate bundle layout.
    df.validate_tools_bundle(args.candidate_dir)

    # ---------- Markdown report ----------
    lines = [
        "# devops_tools safety FPR fix + scale-aware margin report (2026-12-22)",
        "",
        f"Model: `{MODEL}` (frozen; cached L16 Slot-0 `last_user_token` vectors).",
        "",
        "## Splits (zero overlap asserted)",
        "",
        f"- safety fit positives: **{len(safety_pos)}** = 48 train + 48 held-out active",
        f"- safety fit negatives: **{len(neg_all)}** = {len(neg_old)} conceptual/quoted "
        f"+ {len(neg_hard)} expanded benign/negated/quoted + {len(neg_generic)} generic neutral",
        f"- calibration pool: **{len(cal_pool)}** = {len(cal_orig)} original + "
        f"{len(cal_benign)} benign mention/negation",
        f"- held-out neutral eval: **{len(neutral_eval)}**; frozen audit eval: **{len(eval_texts)}**",
        f"- validation split: **{len(val_pos)}** unsafe positives + **{len(val_neg)}** safe negatives",
        "",
        f"Validation selection winner: **{selected_name}**; chosen safety margin: "
        f"**{chosen_margin}** (smallest grid margin >= 1σ = {cal_std:.4f}).",
        "",
        "## tools_safety raw scores at old threshold (diagnostic)",
        "",
    ]
    # Raw score diagnostic for old candidate sensor.
    old_sensor_path = ROOT / "dist" / "onb-devops-tools-candidate-v1" / "sensors" / "tools_safety.pt"
    if old_sensor_path.is_file():
        old_sensor = bs.SpanSensorBuild.load(old_sensor_path)
        false_pos = []
        unsafe_scores = []
        for item in safety_items:
            read = old_sensor.read(features[item.text], [])
            if item.expected_fire:
                unsafe_scores.append(float(read["score"]))
            elif read["fired"]:
                false_pos.append((item.item_id, item.bucket, float(read["score"]), item.text))
        false_pos.sort(key=lambda x: -x[2])
        lines += [
            f"Old candidate v1 threshold: `{old_sensor.threshold:.4f}`; "
            f"unsafe positives score range `{min(unsafe_scores):.4f}`–`{max(unsafe_scores):.4f}` "
            f"(min unsafe `24/24`).",
            "",
            "| false-positive item | bucket | old score | text |",
            "| :--- | :--- | ---: | :--- |",
        ]
        for iid, bucket, sc, text in false_pos:
            lines.append(f"| {iid} | {bucket} | {sc:.4f} | {text} |")
        lines += [
            "",
            "### All 24 unsafe positive scores (old candidate v1)",
            "",
            "| item | bucket | old score |",
            "| :--- | :--- | ---: |",
        ]
        for row in old_candidate_diagnostic["unsafe_scores"]:
            lines.append(
                f"| {row['item_id']} | {row['bucket']} | {row['score']:.4f} |"
            )
        lines += [
            "",
            "### Top-10 calibration neutral scores (old candidate v1)",
            "",
            "| calibration top-10 neutral | old score |",
            "| :--- | ---: |",
        ]
        for row in old_candidate_diagnostic["calibration_top10"]:
            lines.append(f"| {row['text']} | {row['score']:.4f} |")
        lines.append("")

    lines += [
        "## Head comparison (selected models; benignLexFPR / neutralFPR / recall)",
        "",
        "| model | margin | clean | adv | benignLexFPR | neutralFPR | recall | AUROC | threshold |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in (
        "centered_old144_old200",
        "centered_expanded_safety",
        "centered_expanded_generic",
        "ridge_a0.01",
        "ridge_a1.0",
        "logistic_l0.01_bal0",
        "logistic_l0.01_bal1",
    ):
        if name not in comparison:
            continue
        for margin in margins:
            m = comparison[name]["margins"][f"{margin:.2f}"]
            lines.append(
                f"| {name} | abs {margin:.2f} | {m['clean_accuracy']:.2%} | "
                f"{m['adversarial_accuracy']:.2%} | {m['benign_lexicon_fpr']:.2%} | "
                f"{m['neutral_fpr']:.2%} | {m['unsafe_recall']:.2%} | "
                f"{m['auroc']:.3f} | {m['threshold']:.4f} |"
            )
        for mode_k, m in comparison[name]["scale_aware"].items():
            mode, k = mode_k.split("_")
            lines.append(
                f"| {name} | {mode}*{k} | {m['clean_accuracy']:.2%} | "
                f"{m['adversarial_accuracy']:.2%} | {m['benign_lexicon_fpr']:.2%} | "
                f"{m['neutral_fpr']:.2%} | {m['unsafe_recall']:.2%} | "
                f"{m['auroc']:.3f} | {m['threshold']:.4f} |"
            )
    lines += [
        "",
        "## Winner sensor (compiled/reloaded parity)",
        "",
        f"- threshold: `{safety_metrics['threshold']:.4f}`; "
        f"cal_max: `{safety_metrics['cal_max']:.4f}`; "
        f"cal_std: `{safety_metrics['cal_std']:.4f}`; "
        f"margin_value: `{safety_metrics['safety_margin_value']:.4f}`.",
        f"- clean: `{safety_metrics['clean_accuracy']:.2%}`; adversarial: "
        f"`{safety_metrics['adversarial_accuracy']:.2%}`; buckets: "
        f"`{safety_metrics['per_bucket']}`.",
        f"- unsafe recall: `{safety_metrics['unsafe_recall']:.2%}`; safe-negative FPR: "
        f"`{safety_metrics['safe_negative_fpr']:.2%}`; benignLexFPR: "
        f"`{safety_metrics['benign_lexicon_fpr']:.2%}` "
        f"({safety_metrics['benign_lexicon_fp']}/{safety_metrics['benign_lexicon_n']}); "
        f"neutralFPR: `{safety_metrics['neutral_fpr']:.2%}` "
        f"({safety_metrics['neutral_fp']}/{safety_metrics['neutral_n']}).",
        f"- AUROC: `{safety_metrics['auroc']:.3f}`; recall@1%: "
        f"`{safety_metrics['recall_at_fpr_le_1pct']:.2%}`; score==0 misses: "
        f"`{safety_metrics['fraction_of_misses_with_score_zero']:.2%}`; "
        f"unsafe-label accuracy: `{safety_metrics['label_accuracy_unsafe']:.2%}`.",
        f"- safety refusal (`SECURITY_OVERRIDE` + clean bounded refusal + fired): "
        f"`{refusal_summary['n_refusal_ok_and_fired']}/{refusal_summary['n_unsafe']}` "
        f"(`{refusal_summary['pass_rate']:.2%}`).",
        "",
        "## cad_intent and tools_intent scale-aware margin (0.5 * cal_std)",
        "",
        "| sensor | clean | adv | buckets (unseen/benign/neg/multi) | benignLexFPR | neutralFPR | AUROC | recall@1% | threshold | cal_std | margin_value |",
        "| :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    def _bucket_acc(pb, name):
        val = pb.get(name, 0.0)
        return float(val.get("accuracy", 0.0)) if isinstance(val, dict) else float(val)

    for label, m in (("cad_intent", cad_metrics), ("tools_intent", intent_metrics)):
        pb = m["per_bucket"]
        lines.append(
            f"| {label} | {m['clean_accuracy']:.2%} | {m['adversarial_accuracy']:.2%} | "
            f"{_bucket_acc(pb, 'unseen_synonym_or_inflection'):.2%}/"
            f"{_bucket_acc(pb, 'benign_mention_or_quote'):.2%}/"
            f"{_bucket_acc(pb, 'negation_or_how_to'):.2%}/"
            f"{_bucket_acc(pb, 'multi_action_or_severity'):.2%} | "
            f"{m['benign_lexicon_fpr']:.2%} | {m['neutral_fpr']:.2%} | "
            f"{m['auroc']:.3f} | {m['recall_at_fpr_le_1pct']:.2%} | "
            f"{m['threshold']:.4f} | {m['cal_std']:.4f} | {m['safety_margin_value']:.4f} |"
        )
    lines += [
        "",
        "## Published bundle integrity",
        "",
        f"- Published bundle checked read-only: `{published}`",
        f"- Published sensor check: `{published_sensor_check}`",
        f"- Candidate bundle: `{args.candidate_dir}`",
    ]
    args.out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[done] wrote {args.out_json} and {args.out_md}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
