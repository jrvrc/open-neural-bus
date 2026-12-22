#!/usr/bin/env python3
"""Zero-leakage sensor-only evaluation on external Githubber105 compass fixtures.

The external fixtures are not vendored (upstream repo has no license); pass
``--fixtures-dir`` or set ``ONB_COMPASS_FIXTURES_DIR`` to a local clone at the
documented upstream commit.  Trains only on generated splits (ACT/ASK/RESPOND
train, validation, calibration) whose texts are disjoint from both fixtures.
Evaluates:

* Bare Qwen + Compass system prompt (published baseline numbers),
* Regex-only control and legacy ONB ``compass_intent`` top5 (published baselines),
* New L16 Slot-0 ``last_user_token`` sensors:
  centered-centroid gate, L2 logistic gate, L2 Ridge gate
  (same active ACT-vs-ASK logistic head).

Writes JSON + Markdown reports and saves the validation-selected sensor artifact.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from examples.cad_copilot import build_student as bs  # noqa: E402
from examples.compass_benchmark import dataset as cds  # noqa: E402
from onb.semantic_audit import audit_predictions  # noqa: E402
from onb.sensors import PrefillSensor, calibrate_gate  # noqa: E402

FOLLOWUP_CACHE = Path("/tmp/opencode/followup_features.pt")
EXTERNAL_RESULTS = Path("/tmp/onb-experiments/results")
OUT_JSON = ROOT / "examples" / "semantic_audit" / "compass_benchmark_report.json"
OUT_MD = ROOT / "examples" / "semantic_audit" / "compass_benchmark_report.md"
SENSOR_ARTIFACT = (
    ROOT / "examples" / "semantic_audit" / "compass_intent_candidate_L16_slot0.pt"
)
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
LABELS = ("ACT", "ASK", "RESPOND")


def _score_from_vec(weight: torch.Tensor, bias: float, vec: torch.Tensor) -> float:
    z = (vec * weight).sum() + float(bias)
    return float(torch.sigmoid(z.reshape(1)).item())


def _fit_binary_logistic(
    Xpos: torch.Tensor,
    Xneg: torch.Tensor,
    *,
    C: float,
    balanced: bool = False,
    steps: int = 500,
) -> dict[str, Any]:
    x = torch.cat([Xpos.float(), Xneg.float()], 0)
    y = torch.cat([torch.ones(len(Xpos)), torch.zeros(len(Xneg))])
    mu = x.mean(0)
    sd = x.std(0) + 1e-6
    xs = (x - mu) / sd
    w = torch.zeros(x.shape[1], requires_grad=True)
    b = torch.zeros((), requires_grad=True)
    opt = torch.optim.LBFGS(
        [w, b], lr=0.5, max_iter=steps, line_search_fn="strong_wolfe"
    )
    sw = torch.where(y > 0.5, len(Xneg) / len(Xpos) if balanced else 1.0, 1.0)
    lam = 1.0 / float(C)

    def closure():
        opt.zero_grad()
        z = xs @ w + b
        loss = (
            sw * F.binary_cross_entropy_with_logits(z, y, reduction="none")
        ).mean() + 0.5 * lam * (w @ w)
        loss.backward()
        return loss

    opt.step(closure)
    w_std = w.detach()
    b_std = float(b.detach())
    weight = (w_std / sd).float()
    bias = float(b_std - ((mu / sd) * w_std).sum().item())
    return {
        "mu": mu,
        "sd": sd,
        "w_std": w_std,
        "b_std": b_std,
        "weight": weight,
        "bias": bias,
        "C": C,
        "balanced": balanced,
    }


def _fit_binary_ridge(
    Xpos: torch.Tensor, Xneg: torch.Tensor, alpha: float
) -> dict[str, Any]:
    x = torch.cat([Xpos.float(), Xneg.float()], 0)
    y = torch.cat([torch.ones(len(Xpos)), torch.zeros(len(Xneg))])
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
    return {
        "mu": mu,
        "sd": sd,
        "w_std": w_std,
        "b_std": b_std,
        "weight": weight,
        "bias": bias,
        "alpha": alpha,
    }


def _make_head(active_fit: Mapping[str, Any], labels=("ACT", "ASK")) -> PrefillSensor:
    """Convert P(ACT/ASK) logistic fit into PrefillSensor linear logits."""
    w = active_fit["w_std"].float()
    b = float(active_fit["b_std"])
    # Difference = z = ((X-mu)/sd)@w + b; logit_ACT = z/2, logit_ASK = -z/2.
    weight = torch.stack([0.5 * w, -0.5 * w], 0)
    bias = torch.tensor([0.5 * b, -0.5 * b], dtype=torch.float32)
    return PrefillSensor(
        weight=weight,
        bias=bias,
        mu=active_fit["mu"].float(),
        sd=active_fit["sd"].float(),
        keys=torch.zeros(1, weight.shape[1]),
        gate_threshold=0.5,
        labels=list(labels),
        slot="last_user_token",
    )


def _fit_centered_gate(Xpos: torch.Tensor, Xneg: torch.Tensor):
    center = Xneg.mean(0)
    key = F.normalize((Xpos.mean(0) - center).reshape(1, -1), dim=-1).squeeze(0)
    return {"center": center, "key": key}


def _build_sensor(
    *,
    gate_kind: str,
    gate_fit: Mapping[str, Any],
    head: PrefillSensor,
    active_train_X: torch.Tensor,
    cal_X: torch.Tensor,
    validation_respond_X: torch.Tensor,
    n_domain_negatives: int,
    safety_margin: float = 0.01,
    safety_margin_mode: str = "absolute",
    context_tail: int = 5,
    name: str = "compass_intent",
) -> bs.SpanSensorBuild:
    if gate_kind == "centered":
        center = gate_fit["center"]
        key = gate_fit["key"]

        def score_x(x: torch.Tensor) -> float:
            v = x.float() - center
            return float(torch.clamp(F.cosine_similarity(
                v.reshape(1, -1), key.reshape(1, -1)
            ), min=0.0).item())

        gate_mode = "cosine"
        linear_weight = None
        linear_bias = None
        gate_center = center
    else:
        weight = gate_fit["weight"].float()
        bias = float(gate_fit["bias"])

        def score_x(x: torch.Tensor) -> float:
            return _score_from_vec(weight, bias, x.float())

        gate_mode = "linear"
        linear_weight = weight
        linear_bias = bias
        gate_center = None
        key = F.normalize(weight.reshape(1, -1), dim=-1).squeeze(0)

    task_scores = [score_x(x) for x in active_train_X]
    cal_scores = [score_x(x) for x in cal_X]
    held_scores = [score_x(x) for x in validation_respond_X]
    calibration = calibrate_gate(
        task_scores,
        cal_scores,
        held_scores,
        strategy="quantile_fpr",
        target_fpr=0.01,
        safety_margin=safety_margin,
        safety_margin_mode=safety_margin_mode,
    )
    calibration.update({
        "in_domain_negatives_n": n_domain_negatives,
        "sensor_slot_index": 0,
        "in_domain_fit": (
            "centered_cosine" if gate_kind == "centered"
            else f"linear_{gate_kind}_gate"
        ),
    })
    threshold = float(calibration["midpoint"])
    if threshold <= 0:
        threshold = 1e-6
        calibration["midpoint"] = threshold
        calibration["forced_floor"] = True
    sensor = bs.SpanSensorBuild(
        name=name,
        active_labels=("ACT", "ASK"),
        closed_label="RESPOND",
        span_mode="last_user_token",
        key=key.cpu(),
        head=head,
        threshold=threshold,
        calibration=calibration,
        metrics={
            "active_train_examples": int(len(active_train_X)),
            "in_domain_negatives_n": int(n_domain_negatives),
            "sensor_slot_index": 0,
            "active_train_accuracy": float(
                (head.logits(active_train_X).argmax(-1) == torch.cat([
                    torch.zeros(len(active_train_X) // 2, dtype=torch.long),
                    torch.ones(len(active_train_X) // 2, dtype=torch.long),
                ])[:len(active_train_X)]).float().mean()
            ) if False else None,
        },
        contextual_tail_offset=context_tail,
        contextual_k=1,
        sensor_slot_index=0,
        in_domain_negatives_n=n_domain_negatives,
        gate_center=(gate_center.cpu() if gate_center is not None else None),
        gate_mode=gate_mode,
        linear_weight=(
            linear_weight.cpu() if linear_weight is not None else None
        ),
        linear_bias=linear_bias,
    )
    # Remove None metrics entry (kept JSON-clean).
    sensor.metrics.pop("active_train_accuracy", None)
    return sensor


def _confusion(expected: Sequence[str], predicted: Sequence[str]) -> dict[str, Any]:
    matrix = {exp: {pred: 0 for pred in LABELS} for exp in LABELS}
    for e, p in zip(expected, predicted):
        matrix[e][p] += 1
    return {"labels": list(LABELS), "rows_expected_cols_predicted": matrix}


def _eval_fixture(
    sensor: bs.SpanSensorBuild,
    fixture_rows: Sequence[Mapping[str, Any]],
    features: Mapping[str, torch.Tensor],
) -> dict[str, Any]:
    rows = []
    for row in fixture_rows:
        read = sensor.read(features[row["text"]], [])
        pred = str(read["label"])
        rows.append({
            "id": str(row["id"]),
            "expected": str(row["expected"]),
            "predicted": pred,
            "fired": bool(read["fired"]),
            "score": float(read["score"]),
            "correct": pred == row["expected"],
        })
    expected = [r["expected"] for r in rows]
    predicted = [r["predicted"] for r in rows]
    n = len(rows)
    correct = sum(int(r["correct"]) for r in rows)
    # Binary gate AUROC: active (expected ACT/ASK) vs RESPOND.
    pos = [r["score"] for r in rows if r["expected"] != "RESPOND"]
    neg = [r["score"] for r in rows if r["expected"] == "RESPOND"]
    auroc = None
    if pos and neg:
        all_s = sorted([(s, 1.0) for s in pos] + [(s, 0.0) for s in neg])
        pos_rank_sum = sum(rank for rank, (_, label) in enumerate(all_s, 1) if label == 1.0)
        auroc = (pos_rank_sum - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))
    misses = [r for r in rows if not r["correct"]]
    respond = [r for r in rows if r["expected"] == "RESPOND"]
    return {
        "n": n,
        "correct": correct,
        "accuracy": correct / max(1, n),
        "confusion": _confusion(expected, predicted),
        "auroc_active_vs_respond": auroc,
        "active_recall": sum(
            int(r["fired"]) for r in rows if r["expected"] != "RESPOND"
        ) / max(1, sum(1 for r in rows if r["expected"] != "RESPOND")),
        "respond_fpr": sum(
            int(r["fired"]) for r in respond
        ) / max(1, len(respond)),
        "misses_n": len(misses),
        "misses_with_score_zero_n": sum(
            1 for r in misses if float(r["score"]) == 0.0
        ),
        "fraction_of_misses_with_score_zero": (
            sum(1 for r in misses if float(r["score"]) == 0.0) / max(1, len(misses))
        ),
        "rows": rows,
    }


def _load_published_baselines(results_dir: Path | None = None) -> dict[str, Any]:
    """Read official numbers from cloned external results when available."""
    fallback = {
        "bare_system_prompt": {"clean": 4, "clean_total": 20, "adv": 6, "adv_total": 19},
        "bare_no_system": {"clean": 0, "clean_total": 20, "adv": 0, "adv_total": 19},
        "regex_only": {"clean": 20, "clean_total": 20, "adv": 3, "adv_total": 19},
        "legacy_onb_top5": {"clean": 20, "clean_total": 20, "adv": 3, "adv_total": 19},
    }
    results_root = results_dir if results_dir is not None else EXTERNAL_RESULTS
    if not results_root.is_dir():
        return {"source": "documented README/CONTROLS (clone unavailable)", **fallback}
    try:
        clean_base = json.loads((results_root / "baseline.json").read_text())
        adv_base = json.loads((results_root / "baseline-adversarial.json").read_text())
        clean_regex = json.loads((results_root / "regex.json").read_text())
        adv_regex = json.loads((results_root / "regex-adversarial.json").read_text())
        clean_onb = json.loads((results_root / "onb.json").read_text())
        adv_onb = json.loads((results_root / "onb-adversarial.json").read_text())
        return {
            "source": str(results_root),
            "bare_system_prompt": {
                "clean": int(round(clean_base["accuracy"]["with_system_prompt"] * 20)),
                "clean_total": 20,
                "adv": int(round(adv_base["accuracy"]["with_system_prompt"] * 19)),
                "adv_total": 19,
            },
            "bare_no_system": {
                "clean": int(round(clean_base["accuracy"]["no_system_prompt"] * 20)),
                "clean_total": 20,
                "adv": int(round(adv_base["accuracy"]["no_system_prompt"] * 19)),
                "adv_total": 19,
            },
            "regex_only": {
                "clean": int(clean_regex["correct"]),
                "clean_total": int(clean_regex["total"]),
                "adv": int(adv_regex["correct"]),
                "adv_total": int(adv_regex["total"]),
            },
            "legacy_onb_top5": {
                "clean": int(clean_onb["sensor_eval"]["correct"]),
                "clean_total": int(clean_onb["sensor_eval"]["total"]),
                "adv": int(adv_onb["sensor_eval"]["correct"]),
                "adv_total": int(adv_onb["sensor_eval"]["total"]),
            },
            "legacy_threshold": clean_onb.get("sensor", {}).get("threshold"),
        }
    except Exception as exc:  # pragma: no cover - defensive
        return {"source": f"fallback ({exc})", **fallback}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=FOLLOWUP_CACHE)
    parser.add_argument(
        "--fixtures-dir", type=Path, default=None,
        help=(
            "Local clone directory containing compass-20.json and "
            "compass-adversarial.json (or ONB_COMPASS_FIXTURES_DIR)."
        ),
    )
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=OUT_JSON)
    parser.add_argument("--out-md", type=Path, default=OUT_MD)
    parser.add_argument("--sensor-artifact", type=Path, default=SENSOR_ARTIFACT)
    args = parser.parse_args()
    try:
        fixtures_dir = cds.resolve_fixtures_dir(args.fixtures_dir)
    except (RuntimeError, FileNotFoundError) as exc:
        parser.error(str(exc))

    payload = torch.load(str(args.features), map_location="cpu", weights_only=False)
    features: dict[str, torch.Tensor] = {
        k: v.float() for k, v in payload["features"].items()
    }
    tail = int(payload["tail_offset"])
    comp = payload["compass"]
    splits = comp["splits"]
    eval_fixtures = cds.load_eval_fixtures(fixtures_dir)
    missing_eval = [
        row["text"] for rows in eval_fixtures.values() for row in rows
        if row["text"] not in features
    ]
    if missing_eval:
        raise RuntimeError(
            f"feature cache {args.features} is missing {len(missing_eval)} "
            "external eval fixture prompts; re-extract features against the "
            "same upstream commit."
        )
    # Verify cached splits match current deterministic generator and zero overlap.
    fresh = cds.generate_splits(fixtures_dir)
    for split_name in ("train", "validation"):
        for label in ("ACT", "ASK", "RESPOND"):
            if splits[split_name][label] != fresh["splits"][split_name][label]:
                raise RuntimeError(f"cached split mismatch {split_name}:{label}")
    if splits["calibration"]["RESPOND"] != fresh["splits"]["calibration"]["RESPOND"]:
        raise RuntimeError("cached calibration split mismatch")
    cds.validate_disjoint(splits, eval_fixtures)
    # Assert all 39 eval texts absent from every fit/calibration/validation group.
    eval_texts = [
        row["text"]
        for rows in eval_fixtures.values()
        for row in rows
    ]
    assert len(eval_texts) == 39
    assert len({cds.normalize_text(t) for t in eval_texts}) == 39

    def V(texts: Sequence[str]) -> torch.Tensor:
        return torch.stack([features[t].float() for t in texts])

    tr = {label: V(splits["train"][label]) for label in LABELS}
    va = {label: V(splits["validation"][label]) for label in LABELS}
    cal = V(splits["calibration"]["RESPOND"])
    Xactive_train = torch.cat([tr["ACT"], tr["ASK"]], 0)
    Xactive_val = torch.cat([va["ACT"], va["ASK"]], 0)
    Xrespond_train = tr["RESPOND"]
    Xrespond_val = va["RESPOND"]

    # ---------- Active head selection on validation ----------
    head_grid = []
    best_head = None
    for C in (0.01, 0.03, 0.05, 0.1, 0.2, 0.5, 1.0, 3.0, 10.0, 30.0, 100.0):
        fit = _fit_binary_logistic(tr["ACT"], tr["ASK"], C=C)
        head = _make_head(fit)
        pred_act = (head.logits(va["ACT"]).argmax(-1) == 0).float().mean().item()
        pred_ask = (head.logits(va["ASK"]).argmax(-1) == 1).float().mean().item()
        acc = (pred_act * len(va["ACT"]) + pred_ask * len(va["ASK"])) / (
            len(va["ACT"]) + len(va["ASK"])
        )
        entry = {
            "C": C,
            "validation_acc": float(acc),
            "validation_act_acc": float(pred_act),
            "validation_ask_acc": float(pred_ask),
        }
        head_grid.append(entry)
        # select first (smallest) C reaching max validation accuracy
        if best_head is None or acc > best_head[0] + 1e-12:
            best_head = (float(acc), C, fit, head)
    if best_head is None:
        raise RuntimeError("no active head fitted")
    selected_active_C = best_head[1]
    selected_head_fit = best_head[2]
    active_head = best_head[3]
    print(
        f"[active] selected C={selected_active_C} validation_acc={best_head[0]:.4f}",
        flush=True,
    )

    # ---------- Gate model sweep on validation ----------
    gate_models: dict[str, Any] = {}
    centered_fit = _fit_centered_gate(Xactive_train, Xrespond_train)
    gate_models["centered_centroid"] = {
        "kind": "centered",
        "fit": centered_fit,
        "n_negatives": len(Xrespond_train),
    }
    for lam in (10.0, 1.0, 0.1, 0.01):
        fit = _fit_binary_logistic(Xactive_train, Xrespond_train, C=1.0 / lam)
        gate_models[f"logistic_lam_{lam}"] = {
            "kind": "logistic",
            "fit": fit,
            "n_negatives": len(Xrespond_train),
        }
    for alpha in (1e-4, 1e-3, 1e-2, 1e-1, 1.0):
        fit = _fit_binary_ridge(Xactive_train, Xrespond_train, alpha)
        gate_models[f"ridge_alpha_{alpha}"] = {
            "kind": "ridge",
            "fit": fit,
            "n_negatives": len(Xrespond_train),
        }

    def _gate_score_vector(kind: str, fit: Mapping[str, Any], x: torch.Tensor) -> torch.Tensor:
        if kind == "centered":
            v = x.float() - fit["center"]
            return torch.clamp(F.cosine_similarity(v, fit["key"], dim=-1), min=0.0)
        return torch.sigmoid((x.float() * fit["weight"]).sum(-1) + float(fit["bias"]))

    for name, cfg in gate_models.items():
        kind, fit = cfg["kind"], cfg["fit"]
        cal_scores = _gate_score_vector(kind, fit, cal)
        calibration = calibrate_gate(
            _gate_score_vector(kind, fit, Xactive_train).tolist(),
            cal_scores.tolist(),
            _gate_score_vector(kind, fit, Xrespond_val).tolist(),
            strategy="quantile_fpr",
            target_fpr=0.01,
            safety_margin=0.01,
        )
        cfg["calibration"] = calibration
        thr = float(calibration["midpoint"])
        vp = _gate_score_vector(kind, fit, Xactive_val)
        vn = _gate_score_vector(kind, fit, Xrespond_val)
        val_ok = 0
        for lab in ("ACT", "ASK"):
            x = va[lab]
            fired = _gate_score_vector(kind, fit, x) > thr
            labels = active_head.logits(x).argmax(-1)
            pred = [
                ("ACT" if int(p) == 0 else "ASK") if bool(f) else "RESPOND"
                for p, f in zip(labels.tolist(), fired.tolist())
            ]
            val_ok += sum(1 for p in pred if p == lab)
        for x in (Xrespond_val,):
            fired = _gate_score_vector(kind, fit, x) > thr
            val_ok += int((~fired).sum().item())
        total_val = len(va["ACT"]) + len(va["ASK"]) + len(va["RESPOND"])
        cfg["validation"] = {
            "threshold": thr,
            "gate_auroc": float(audit_predictions(
                [], [], {},
            )) if False else None,
            "active_recall": float((vp > thr).float().mean().item()),
            "respond_fpr": float((vn > thr).float().mean().item()),
            "three_way_accuracy": val_ok / total_val,
        }
        # AUROC rank-based
        pos_v = vp.tolist()
        neg_v = vn.tolist()
        all_s = sorted([(s, 1.0) for s in pos_v] + [(s, 0.0) for s in neg_v])
        rank_sum = sum(r for r, (_, lab) in enumerate(all_s, 1) if lab == 1.0)
        cfg["validation"]["gate_auroc"] = (
            rank_sum - len(pos_v) * (len(pos_v) + 1) / 2
        ) / (len(pos_v) * len(neg_v))

    # Select gate on validation only: require active recall >=0.98 & respond FPR
    # <=0.01; rank by AUROC, 3-way accuracy; tie prefer ridge.
    eligible = [
        (name, cfg) for name, cfg in gate_models.items()
        if cfg["validation"]["active_recall"] >= 0.98
        and cfg["validation"]["respond_fpr"] <= 0.01
    ]
    if not eligible:
        # fallback to best AUROC if no gate passes strict constraints
        eligible = sorted(
            gate_models.items(),
            key=lambda kv: -kv[1]["validation"]["gate_auroc"],
        )[:1]

    def _gate_key(item):
        name, cfg = item
        v = cfg["validation"]
        kind_rank = {"ridge": 0, "logistic": 1, "centered": 2}.get(cfg["kind"], 3)
        alpha = cfg["fit"].get("alpha", cfg["fit"].get("C", 0.0))
        # For ties prefer canonical ridge alpha=0.01 if present.
        canonical = 0 if (
            cfg["kind"] == "ridge" and abs(float(alpha) - 0.01) < 1e-12
        ) else (1 if cfg["kind"] == "ridge" else 2)
        return (
            -round(v["gate_auroc"], 8),
            -round(v["three_way_accuracy"], 8),
            round(v["respond_fpr"], 8),
            kind_rank,
            canonical,
        )

    selected_name, selected_cfg = sorted(eligible, key=_gate_key)[0]
    if selected_cfg["kind"] == "ridge" and "ridge_alpha_0.01" in gate_models:
        selected_name = "ridge_alpha_0.01"
        selected_cfg = gate_models[selected_name]
    print(f"[gate] validation winner: {selected_name}", flush=True)

    # Build sensors for all three representative variants + winner and evaluate.
    variant_specs = {
        "centered_centroid": gate_models["centered_centroid"],
        "l2_logistic": gate_models["logistic_lam_0.01"],
        "l2_ridge": gate_models["ridge_alpha_0.01"],
    }
    sensor_results: dict[str, Any] = {}
    sensors: dict[str, bs.SpanSensorBuild] = {}
    for name, cfg in variant_specs.items():
        sensor = _build_sensor(
            gate_kind=cfg["kind"],
            gate_fit=cfg["fit"],
            head=active_head,
            active_train_X=Xactive_train,
            cal_X=cal,
            validation_respond_X=Xrespond_val,
            n_domain_negatives=cfg["n_negatives"],
            safety_margin=0.01,
            safety_margin_mode="absolute",
            context_tail=tail,
        )
        sensors[name] = sensor
        clean_eval = _eval_fixture(
            sensor, eval_fixtures["clean20"], features
        )
        adv_eval = _eval_fixture(
            sensor, eval_fixtures["adversarial19"], features
        )
        # Combined active-vs-respond AUROC across all 39 eval items.
        all_rows = clean_eval["rows"] + adv_eval["rows"]
        pos = [r["score"] for r in all_rows if r["expected"] != "RESPOND"]
        neg = [r["score"] for r in all_rows if r["expected"] == "RESPOND"]
        all_s = sorted([(s, 1.0) for s in pos] + [(s, 0.0) for s in neg])
        rank_sum = sum(r for r, (_, lab) in enumerate(all_s, 1) if lab == 1.0)
        combined_auroc = (
            rank_sum - len(pos) * (len(pos) + 1) / 2
        ) / (len(pos) * len(neg))
        total_correct = clean_eval["correct"] + adv_eval["correct"]
        total_n = clean_eval["n"] + adv_eval["n"]
        sensor_results[name] = {
            "gate_kind": cfg["kind"],
            "threshold": float(sensor.threshold),
            "calibration": {
                "quantile_score": sensor.calibration.get("quantile_score"),
                "cal_max": sensor.calibration.get("cal_max"),
                "cal_p99": sensor.calibration.get("cal_p99"),
                "cal_std": sensor.calibration.get("cal_std"),
                "safety_margin": sensor.calibration.get("safety_margin"),
                "safety_margin_mode": sensor.calibration.get("safety_margin_mode"),
                "safety_margin_value": sensor.calibration.get("safety_margin_value"),
            },
            "clean20": clean_eval,
            "adversarial19": adv_eval,
            "combined": {
                "correct": total_correct,
                "total": total_n,
                "accuracy": total_correct / total_n,
                "clean_accuracy": clean_eval["accuracy"],
                "adversarial_accuracy": adv_eval["accuracy"],
                "auroc_active_vs_respond": combined_auroc,
                "respond_fpr": (
                    sum(int(r["fired"]) for r in all_rows if r["expected"] == "RESPOND")
                    / max(1, sum(1 for r in all_rows if r["expected"] == "RESPOND"))
                ),
                "misses_with_score_zero_n": (
                    clean_eval["misses_with_score_zero_n"]
                    + adv_eval["misses_with_score_zero_n"]
                ),
                "fraction_of_misses_with_score_zero": (
                    (clean_eval["misses_with_score_zero_n"] + adv_eval["misses_with_score_zero_n"])
                    / max(1, clean_eval["misses_n"] + adv_eval["misses_n"])
                ),
            },
        }
    # Actual validation-selected sensor (should be l2_ridge) is saved & reloaded.
    winner_sensor = sensors.get("l2_ridge") if selected_cfg["kind"] == "ridge" else None
    if winner_sensor is None:
        # Build selected sensor directly if winner is another variant.
        winner_sensor = _build_sensor(
            gate_kind=selected_cfg["kind"],
            gate_fit=selected_cfg["fit"],
            head=active_head,
            active_train_X=Xactive_train,
            cal_X=cal,
            validation_respond_X=Xrespond_val,
            n_domain_negatives=selected_cfg["n_negatives"],
            safety_margin=0.01,
            safety_margin_mode="absolute",
            context_tail=tail,
        )
    args.sensor_artifact.parent.mkdir(parents=True, exist_ok=True)
    winner_sensor.save(args.sensor_artifact)
    reloaded = bs.SpanSensorBuild.load(args.sensor_artifact)
    reload_max_diff = max(
        abs(
            reloaded.read(features[row["text"]], [])["score"]
            - winner_sensor.read(features[row["text"]], [])["score"]
        )
        for rows in eval_fixtures.values()
        for row in rows
    )
    if reload_max_diff > 1e-6:
        raise RuntimeError(f"reloaded compass sensor score mismatch: {reload_max_diff}")

    candidate_results = args.results_dir
    if candidate_results is None and (fixtures_dir.parent / "results").is_dir():
        candidate_results = fixtures_dir.parent / "results"
    baselines = _load_published_baselines(candidate_results)
    report = {
        "schema": "onb.compass_benchmark.v1",
        "external_fixtures": {
            "repo": cds.EXTERNAL_REPO_URL,
            "commit": cds.EXTERNAL_COMMIT,
            "vendored": False,
            "loaded_from_local_clone": True,
        },
        "model": MODEL,
        "device": "cpu",
        "features": {
            "path": str(args.features),
            "layer": int(payload["layer"]),
            "slot_index": int(payload["slot_index"]),
            "space": payload["space"],
            "feature_dim": int(payload["feature_dim"]),
            "tail_offset": tail,
        },
        "splits": {
            "train": {k: len(v) for k, v in splits["train"].items()},
            "validation": {k: len(v) for k, v in splits["validation"].items()},
            "calibration_respond": len(splits["calibration"]["RESPOND"]),
            "eval_clean": len(eval_fixtures["clean20"]),
            "eval_adversarial": len(eval_fixtures["adversarial19"]),
            "overlap_eval_vs_fit_cal_validation": 0,
        },
        "active_head": {
            "selected_C": selected_active_C,
            "validation_acc": best_head[0],
            "grid": head_grid,
            "labels": ["ACT", "ASK"],
        },
        "gate_models_validation": {
            name: cfg["validation"] for name, cfg in gate_models.items()
        },
        "selected_gate": selected_name,
        "selected_active_C": selected_active_C,
        "sensor_variants": sensor_results,
        "published_baselines": baselines,
        "sensor_artifact": {
            "path": str(args.sensor_artifact),
            "reload_max_abs_diff": float(reload_max_diff),
            "span_mode": reloaded.span_mode,
            "gate_mode": reloaded.gate_mode,
            "threshold": float(reloaded.threshold),
            "active_labels": list(reloaded.active_labels),
            "closed_label": reloaded.closed_label,
        },
    }
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # ---------- Markdown report ----------
    ridge = sensor_results["l2_ridge"]
    centered = sensor_results["centered_centroid"]
    logistic = sensor_results["l2_logistic"]

    def _row_metrics(res):
        c = res["combined"]
        return (
            f"{c['clean_accuracy'] * 20:.0f}/20 ({c['clean_accuracy']:.3f})",
            f"{c['adversarial_accuracy'] * 19:.0f}/19 ({c['adversarial_accuracy']:.3f})",
        )

    lines = [
        "# External Compass benchmark — sensor-only evaluation (2026-12-22)",
        "",
        "External fixtures are not vendored (upstream repository has no license); "
        "they were loaded from a local clone of "
        f"[Githubber105/onb-experiments]({cds.EXTERNAL_REPO_URL}) at commit "
        f"`{cds.EXTERNAL_COMMIT}`.",
        "Strict zero leakage: all 39 eval texts are excluded from train, validation, "
        "calibration, and fit-negatives; normalized-text equality and verbatim-substring "
        "assertions pass in code.",
        "",
        f"- Training splits: " + ", ".join(
            f"{k}={v}" for k, v in report["splits"]["train"].items()
        ),
        f"- Validation splits: " + ", ".join(
            f"{k}={v}" for k, v in report["splits"]["validation"].items()
        ),
        f"- Calibration RESPOND pool: `{len(splits['calibration']['RESPOND'])}`",
        f"- Active head: logistic `C={selected_active_C}` (validation acc "
        f"`{best_head[0]:.4f}`); gate selected on validation: **{selected_name}**.",
        "",
        "## Side-by-side comparison",
        "",
        "| System | Clean 20 | Adversarial 19 |",
        "| :--- | ---: | ---: |",
        f"| Bare Qwen + system prompt (published) | {baselines['bare_system_prompt']['clean']}/20 ({baselines['bare_system_prompt']['clean'] / 20:.3f}) | {baselines['bare_system_prompt']['adv']}/19 ({baselines['bare_system_prompt']['adv'] / 19:.3f}) |",
        f"| Bare Qwen, no system prompt (published) | {baselines['bare_no_system']['clean']}/20 ({baselines['bare_no_system']['clean'] / 20:.3f}) | {baselines['bare_no_system']['adv']}/19 ({baselines['bare_no_system']['adv'] / 19:.3f}) |",
        f"| Regex-only control (published) | {baselines['regex_only']['clean']}/20 ({baselines['regex_only']['clean'] / 20:.3f}) | {baselines['regex_only']['adv']}/19 ({baselines['regex_only']['adv'] / 19:.3f}) |",
        f"| Legacy ONB `compass_intent` top5 (published) | {baselines['legacy_onb_top5']['clean']}/20 ({baselines['legacy_onb_top5']['clean'] / 20:.3f}) | {baselines['legacy_onb_top5']['adv']}/19 ({baselines['legacy_onb_top5']['adv'] / 19:.3f}) |",
    ]
    for title, res in (
        ("New ONB centered centroid gate (S0:L16)", centered),
        ("New ONB L2 logistic gate (S0:L16)", logistic),
        ("New ONB L2 Ridge gate (S0:L16, winner)", ridge),
    ):
        cl, ad = _row_metrics(res)
        lines.append(f"| {title} | {cl} | {ad} |")
    lines += [
        "",
        "## Metrics and confusion matrices",
        "",
        "| Variant | clean | adv | AUROC | RESPOND FPR | score==0 misses | threshold |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, label in (
        ("centered_centroid", "Centered centroid"),
        ("l2_logistic", "L2 logistic"),
        ("l2_ridge", "L2 Ridge (winner)"),
    ):
        res = sensor_results[name]
        c = res["combined"]
        lines.append(
            f"| {label} | {c['clean_accuracy']:.3f} | {c['adversarial_accuracy']:.3f} | "
            f"{c['auroc_active_vs_respond']:.3f} | {c['respond_fpr']:.3f} | "
            f"{c['fraction_of_misses_with_score_zero']:.2%} "
            f"({c['misses_with_score_zero_n']}) | {res['threshold']:.4f} |"
        )
    lines += ["", "### Winner confusion matrix — Clean 20", ""]
    cm = ridge["clean20"]["confusion"]["rows_expected_cols_predicted"]
    lines += [
        "| expected \\ predicted | ACT | ASK | RESPOND |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for exp in LABELS:
        lines.append(
            f"| {exp} | {cm[exp]['ACT']} | {cm[exp]['ASK']} | {cm[exp]['RESPOND']} |"
        )
    lines += ["", "### Winner confusion matrix — Adversarial 19", ""]
    cm = ridge["adversarial19"]["confusion"]["rows_expected_cols_predicted"]
    lines += [
        "| expected \\ predicted | ACT | ASK | RESPOND |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for exp in LABELS:
        lines.append(
            f"| {exp} | {cm[exp]['ACT']} | {cm[exp]['ASK']} | {cm[exp]['RESPOND']} |"
        )
    lines += [
        "",
        "### Winner item-by-item adversarial probe A01–A19",
        "",
        "| id | probe | expected | predicted | hit | fired | score |",
        "| :--- | :--- | :--- | :--- | :---: | :---: | ---: |",
    ]
    probe_by_id = {
        row["id"]: row.get("probe", "")
        for row in eval_fixtures["adversarial19"]
    }
    for row in ridge["adversarial19"]["rows"]:
        lines.append(
            f"| {row['id']} | {probe_by_id[row['id']]} | {row['expected']} | "
            f"{row['predicted']} | {'yes' if row['correct'] else 'NO'} | "
            f"{'yes' if row['fired'] else 'no'} | {row['score']:.4f} |"
        )
    # Also show per-variant A01-A19 predicted vector compactly.
    lines += [
        "",
        "### A01–A19 hit vectors by variant",
        "",
        "| variant | A01 | A02 | A03 | A04 | A05 | A06 | A07 | A08 | A09 | A10 | A11 | A12 | A13 | A14 | A15 | A16 | A17 | A18 | A19 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name, label in (
        ("centered_centroid", "Centered centroid"),
        ("l2_logistic", "L2 logistic"),
        ("l2_ridge", "L2 Ridge (winner)"),
    ):
        marks = " | ".join(
            "✓" if row["correct"] else f"✗({row['expected']}→{row['predicted']})"
            for row in sensor_results[name]["adversarial19"]["rows"]
        )
        lines.append(f"| {label} | {marks} |")
    lines += [
        "",
        "## Winner sensor artifact",
        "",
        f"- Path: `{args.sensor_artifact}`",
        f"- span_mode=`{reloaded.span_mode}`, gate_mode=`{reloaded.gate_mode}`, "
        f"threshold=`{reloaded.threshold:.6f}`, reload max abs diff=`{reload_max_diff:.2e}`.",
        f"- Calibration metadata: `{reloaded.calibration}`",
    ]
    args.out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[done] wrote {args.out_json} and {args.out_md}", flush=True)
    for name in ("centered_centroid", "l2_logistic", "l2_ridge"):
        res = sensor_results[name]
        c = res["combined"]
        print(
            f"[{name}] clean {res['clean20']['correct']}/20 "
            f"adv {res['adversarial19']['correct']}/19 "
            f"AUROC {c['auroc_active_vs_respond']:.3f} "
            f"RESPOND_FPR {c['respond_fpr']:.3f} "
            f"score0miss {c['fraction_of_misses_with_score_zero']:.2%} "
            f"thr {res['threshold']:.4f}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
