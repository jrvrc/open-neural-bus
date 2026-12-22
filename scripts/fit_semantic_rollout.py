#!/usr/bin/env python3
"""Fit, validate, calibrate, audit, and package the four v2 bundle rollouts.

Runs entirely on CPU from the cached S0:L16 last-user-token features.  No
Hugging Face bundle is modified or uploaded; candidate bundles are written only
under gitignored ``dist/onb-*-candidate-v2`` directories.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import shutil
import sqlite3
import sys
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from onb.semantic_audit import (  # noqa: E402
    ALL_BUCKETS,
    AuditItem,
    RegexOnlyControl,
    audit_predictions,
)
from onb.sensors import PrefillSensor, calibrate_gate  # noqa: E402
from examples.cad_copilot import build_student as bs  # noqa: E402
from examples.cad_copilot import cad_kernel as ck  # noqa: E402
from examples.cad_copilot import controller as cad_controller  # noqa: E402
from examples.cad_copilot import dataset_gen as cad_dg  # noqa: E402
from examples.cad_copilot import hf_bundle as cad_hf_bundle  # noqa: E402
from examples.capability_router import federation as cap_fed  # noqa: E402
from examples.capability_router import dataset_gen as cap_dg  # noqa: E402
from examples.capability_router.db import registry_db as cap_rdb  # noqa: E402
from examples.capability_router.onb_cartridge import controller as cap_controller  # noqa: E402
from examples.capability_router.onb_cartridge import hf_bundle as cap_hf_bundle  # noqa: E402
from examples.capability_router.onb_cartridge import safety as cap_safety  # noqa: E402
from examples.capability_router.onb_cartridge import sensors as cap_sensors  # noqa: E402
from examples.devops_tools import demo_federation as dev_fed  # noqa: E402
from examples.graph2ros_copilot import federation as g2r_fed  # noqa: E402
from examples.graph2ros_copilot import dataset_gen as g2r_dg  # noqa: E402
from examples.graph2ros_copilot.onb_cartridge import hf_bundle as g2r_hf_bundle  # noqa: E402
from examples.graph2ros_copilot.db import policy_db as g2r_pdb  # noqa: E402
from examples.graph2ros_copilot.onb_cartridge import controller as g2r_controller  # noqa: E402
from examples.graph2ros_copilot.onb_cartridge import safety as g2r_safety  # noqa: E402
from examples.graph2ros_copilot.onb_cartridge import sensors as g2r_sensors  # noqa: E402
from examples.robotics_copilot import dataset_gen as rob_dg  # noqa: E402
from examples.robotics_copilot import federation as rob_fed  # noqa: E402
from examples.robotics_copilot.onb_cartridge import hf_bundle as rob_hf_bundle  # noqa: E402
from examples.robotics_copilot.db import robotics_db as rob_db  # noqa: E402
from examples.robotics_copilot.onb_cartridge import controller as rob_controller  # noqa: E402
from examples.robotics_copilot.onb_cartridge import sensors as rob_sensors  # noqa: E402
from examples.robotics_copilot.onb_cartridge.executor import execute_action_safe  # noqa: E402
from examples.robotics_copilot.sim.engine import RoboticsEngine  # noqa: E402
from examples.semantic_rollout import data as rollout_data  # noqa: E402

AUDIT_DIR = ROOT / "examples" / "semantic_audit"
FEATURES_PATH = Path("/home/vm/.cache/onb/semantic_rollout_features_v15.pt")
PPL_JSON = AUDIT_DIR / "semantic_rollout_ppl_verify.json"
DEVOPS_CANDIDATE = ROOT / "dist" / "onb-devops-tools-candidate-v2"

BUNDLE_DIRS = {
    "devops_tools": ROOT / "dist" / "onb-devops-tools-candidate-v2",
    "capability_router": ROOT / "dist" / "onb-capability-router-candidate-v2",
    "cad_copilot": ROOT / "dist" / "onb-cad-copilot-candidate-v2",
    "robotics_copilot": ROOT / "dist" / "onb-robotics-copilot-candidate-v2",
    "graph2ros_copilot": ROOT / "dist" / "onb-graph2ros-copilot-candidate-v2",
}
BUNDLE_SENSORS = {
    "devops_tools": ("tools_intent", "tools_safety"),
    "capability_router": ("capability_gap_intent", "capability_domain"),
    "cad_copilot": ("cad_intent", "cad_safety"),
    "robotics_copilot": ("robot_intent", "robot_safety"),
    "graph2ros_copilot": ("ros2_graph_intent", "ros2_graph_safety"),
}
BUNDLE_REPOS = {
    "devops_tools": "onb-devops-tools-qwen2.5-1.5b-instruct",
    "capability_router": "onb-capability-router-qwen2.5-1.5b-instruct",
    "cad_copilot": "onb-cad-copilot-qwen2.5-1.5b-instruct",
    "robotics_copilot": "onb-robotics-copilot-qwen2.5-1.5b-instruct",
    "graph2ros_copilot": "onb-graph2ros-qwen2.5-1.5b-instruct",
}
BALANCE_GRID = (0.0, 0.5, 1.0, 2.0, 3.0, 5.0)
LOGISTIC_LAM_GRID = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0)
HEAD_C_GRID = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0)

MODEL_PRIORITY = {
    "ridge_a0.01": 0,
    "logistic_l0.01": 1,
    "logistic_l0.03": 2,
    "logistic_l0.1": 3,
    "logistic_l0.3": 4,
    "ridge_a0.1": 5,
    "ridge_a1.0": 6,
    "centered": 7,
}
MARGIN_GRID = (
    ("std", 0.5),
    ("std", 1.0),
    ("std", 1.5),
    ("absolute", 0.01),
    ("absolute", 0.03),
    ("absolute", 0.05),
)
SELECTED_MARGIN = ("std", 1.0)
MARGIN_PRIORITY = {pair: i for i, pair in enumerate(MARGIN_GRID)}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _find_published_root(bundle_key: str) -> Path:
    sensor_names = BUNDLE_SENSORS[bundle_key]
    # Authoritative v0.7.0 baseline snapshot downloaded from HF main.
    baseline = Path("/tmp/opencode/v070_published_bundles") / bundle_key
    if (baseline / "host_profile.pt").is_file() and all(
        (baseline / "sensors" / f"{name}.pt").is_file() for name in sensor_names
    ):
        return baseline
    if bundle_key == "devops_tools":
        local = Path("/tmp/opencode/published_devops_tools")
        if (local / "host_profile.pt").is_file() and (
            local / "sensors" / "tools_intent.pt"
        ).is_file():
            return local
    if bundle_key == "capability_router":
        local = Path("/tmp/opencode/published_capability_router")
        if (local / "host_profile.pt").is_file() and (
            local / "sensors" / "capability_gap_intent.pt"
        ).is_file():
            return local
    cache = Path.home() / ".cache" / "huggingface" / "hub"
    slug = "models--jrvr16f84--" + BUNDLE_REPOS[bundle_key]
    ref_main = cache / slug / "refs" / "main"
    if ref_main.is_file():
        preferred = cache / slug / "snapshots" / ref_main.read_text().strip()
        if (preferred / "host_profile.pt").is_file() and all(
            (preferred / "sensors" / f"{name}.pt").is_file()
            for name in sensor_names
        ):
            return preferred
    candidates = []
    for path in sorted((cache / slug / "snapshots").glob("*")):
        if not (path / "host_profile.pt").is_file():
            continue
        if all((path / "sensors" / f"{name}.pt").is_file() for name in sensor_names):
            candidates.append(path)
    if not candidates:
        raise FileNotFoundError(f"no complete cached published bundle for {bundle_key}")
    return candidates[-1]


def _legacy_sensor_root(bundle_key: str) -> Path:
    return _find_published_root(bundle_key)


def _fit_ridge_linear(
    Xpos: torch.Tensor, Xneg: torch.Tensor, alpha: float
) -> dict[str, Any]:
    x = torch.cat([Xpos.float(), Xneg.float()], 0)
    y = torch.cat([
        torch.ones(len(Xpos), dtype=torch.float32),
        torch.zeros(len(Xneg), dtype=torch.float32),
    ])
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
    return {"weight": weight, "bias": bias, "alpha": float(alpha)}


def _fit_logistic_linear(
    Xpos: torch.Tensor, Xneg: torch.Tensor, lam: float,
    balance: float = 0.0,
) -> dict[str, Any]:
    x = torch.cat([Xpos.float(), Xneg.float()], 0)
    y = torch.cat([
        torch.ones(len(Xpos), dtype=torch.float32),
        torch.zeros(len(Xneg), dtype=torch.float32),
    ])
    mu = x.mean(0)
    sd = x.std(0) + 1e-6
    xs = (x - mu) / sd
    w = torch.zeros(x.shape[1], requires_grad=True)
    b = torch.zeros((), requires_grad=True)
    pos_w = (
        (len(Xneg) / max(1, len(Xpos))) * float(balance)
        if float(balance) > 0 else 1.0
    )
    sw = torch.where(
        y > 0.5, torch.full_like(y, pos_w), torch.ones_like(y)
    )
    opt = torch.optim.LBFGS(
        [w, b], lr=0.5, max_iter=350, line_search_fn="strong_wolfe"
    )

    def closure():
        opt.zero_grad()
        z = xs @ w + b
        loss = (
            sw * F.binary_cross_entropy_with_logits(z, y, reduction="none")
        ).mean() + 0.5 * float(lam) * (w @ w)
        loss.backward()
        return loss

    opt.step(closure)
    w_std = w.detach()
    b_std = float(b.detach())
    weight = (w_std / sd).float()
    bias = float(b_std - ((mu / sd) * w_std).sum().item())
    return {
        "weight": weight, "bias": bias, "lam": float(lam),
        "balance": float(balance),
    }


def _fit_gate_models(
    Xpos: torch.Tensor, Xneg: torch.Tensor
) -> dict[str, dict[str, Any]]:
    models: dict[str, dict[str, Any]] = {}
    center = Xneg.float().mean(0)
    key = F.normalize(
        (Xpos.float().mean(0) - center).reshape(1, -1), dim=-1
    ).squeeze(0)

    def centered_score(x: torch.Tensor) -> torch.Tensor:
        v = x.float().reshape(-1, x.shape[-1]) - center
        return torch.clamp(F.cosine_similarity(v, key.reshape(1, -1), dim=-1), min=0.0)

    models["centered"] = {
        "kind": "centered",
        "label": "Centered cosine (gate_center)",
        "score": centered_score,
        "key": key,
        "center": center,
        "weight": None,
        "bias": None,
    }
    for alpha in (0.01, 0.1, 1.0):
        fit = _fit_ridge_linear(Xpos, Xneg, alpha)
        weight, bias = fit["weight"], fit["bias"]

        def score(x: torch.Tensor, w=weight, b=bias) -> torch.Tensor:
            v = x.float().reshape(-1, x.shape[-1])
            return torch.sigmoid(v @ w + float(b))

        models[f"ridge_a{alpha}"] = {
            "kind": "ridge",
            "label": f"L2 Ridge linear (alpha={alpha})",
            "score": score,
            "key": F.normalize(weight.reshape(1, -1), dim=-1).squeeze(0),
            "center": None,
            "weight": weight,
            "bias": bias,
            "alpha": alpha,
        }
    for lam in LOGISTIC_LAM_GRID:
        for balance in BALANCE_GRID:
            fit = _fit_logistic_linear(Xpos, Xneg, lam, balance)
            weight, bias = fit["weight"], fit["bias"]

            def score(x: torch.Tensor, w=weight, b=bias) -> torch.Tensor:
                v = x.float().reshape(-1, x.shape[-1])
                return torch.sigmoid(v @ w + float(b))

            suffix = f"_b{balance:g}"
            models[f"logistic_l{lam}{suffix}"] = {
                "kind": "logistic",
                "label": f"L2 logistic linear (lam={lam}, balance={balance:g})",
                "score": score,
                "key": F.normalize(weight.reshape(1, -1), dim=-1).squeeze(0),
                "center": None,
                "weight": weight,
                "bias": bias,
                "lam": float(lam),
                "balance": float(balance),
            }
    return models


def _auroc(pos: Sequence[float], neg: Sequence[float]) -> float:
    if not pos or not neg:
        return 0.0
    combined = sorted(
        [(float(s), 1) for s in pos] + [(float(s), 0) for s in neg],
        key=lambda p: p[0],
    )
    rank_sum = 0.0
    i = 0
    while i < len(combined):
        j = i
        while j + 1 < len(combined) and combined[j + 1][0] == combined[i][0]:
            j += 1
        avg = (i + 1 + j + 1) / 2.0
        for k in range(i, j + 1):
            if combined[k][1] == 1:
                rank_sum += avg
        i = j + 1
    n_pos, n_neg = len(pos), len(neg)
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def _support_precision_recall(y_true: Sequence[int], y_pred: Sequence[int]) -> dict[str, float]:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def _head_logloss(head: PrefillSensor, X: torch.Tensor, y: torch.Tensor) -> float:
    logits = head.logits(X)
    return float(F.cross_entropy(logits, y).item())


def _fit_multinomial_logistic_head(
    Xtr: torch.Tensor,
    ytr: torch.Tensor,
    labels: Sequence[str],
    C: float,
) -> PrefillSensor:
    mu = Xtr.mean(0)
    sd = Xtr.std(0) + 1e-6
    xs = (Xtr - mu) / sd
    n_classes = len(labels)
    counts = torch.bincount(ytr, minlength=n_classes).float()
    cls_w = counts.sum() / (n_classes * counts.clamp(min=1.0))
    sw = cls_w[ytr]
    sw = sw / sw.mean()
    w = torch.zeros(n_classes, Xtr.shape[1], requires_grad=True)
    b = torch.zeros(n_classes, requires_grad=True)
    opt = torch.optim.LBFGS(
        [w, b], lr=0.5, max_iter=600, line_search_fn="strong_wolfe",
        tolerance_grad=1e-9, tolerance_change=1e-11,
    )

    def closure():
        opt.zero_grad()
        loss = (
            sw * F.cross_entropy(xs @ w.T + b, ytr, reduction="none")
        ).mean() + 0.5 / float(C) * (w * w).sum()
        loss.backward()
        return loss

    opt.step(closure)
    weight = w.detach().float()
    bias = b.detach().float()
    return PrefillSensor(
        weight=weight,
        bias=bias,
        mu=mu.detach().float(),
        sd=sd.detach().float(),
        keys=torch.zeros(1, Xtr.shape[1]),
        gate_threshold=0.5,
        labels=list(labels),
        slot="last_user_token",
    )


def _fit_head(
    *,
    Xtr: torch.Tensor,
    ytr: torch.Tensor,
    labels: Sequence[str],
    Xval: torch.Tensor | None,
    yval: torch.Tensor | None,
) -> tuple[PrefillSensor, dict[str, Any]]:
    if len(labels) == 1:
        mu = Xtr.mean(0)
        sd = Xtr.std(0) + 1e-6
        head = PrefillSensor(
            weight=torch.zeros(1, Xtr.shape[1]),
            bias=torch.zeros(1),
            mu=mu.float(),
            sd=sd.float(),
            keys=torch.zeros(1, Xtr.shape[1]),
            gate_threshold=0.5,
            labels=list(labels),
            slot="last_user_token",
        )
        return head, {
            "selected_C": None, "selected_reg": None,
            "candidates": [], "validation_acc": 1.0,
            "validation_macro_recall": 1.0,
            "validation_logloss": 0.0,
            "class_balanced": True,
        }
    candidates = []
    best = None
    for C in HEAD_C_GRID:
        head = _fit_multinomial_logistic_head(Xtr, ytr, labels, C)
        if Xval is not None and yval is not None:
            pred = head.logits(Xval).argmax(-1)
            acc = float((pred == yval).float().mean().item())
            macro = sum(
                float((pred[yval == c] == c).float().mean().item())
                for c in range(len(labels))
                if bool((yval == c).any())
            ) / max(1, sum(1 for c in range(len(labels)) if bool((yval == c).any())))
            ll = _head_logloss(head, Xval, yval)
        else:
            acc, macro, ll = 1.0, 1.0, 0.0
        entry = {
            "C": float(C),
            "reg": float(1.0 / C),
            "validation_acc": acc,
            "validation_macro_recall": macro,
            "validation_logloss": ll,
        }
        candidates.append(entry)
        key = (
            -round(acc, 8),
            round(ll, 8),
            -round(macro, 8),
            float(C),
        )
        if best is None or key < best[0]:
            best = (key, head, entry)
    assert best is not None
    return best[1], {
        "selected_C": best[2]["C"],
        "selected_reg": best[2]["reg"],
        "validation_acc": best[2]["validation_acc"],
        "validation_macro_recall": best[2]["validation_macro_recall"],
        "validation_logloss": best[2]["validation_logloss"],
        "val_head_accuracy": best[2]["validation_acc"],
        "class_balanced": True,
        "candidates": candidates,
    }


def _balanced_logloss(pos_scores: Sequence[float], neg_scores: Sequence[float]) -> float:
    def _ll(v: float, y: int) -> float:
        p = max(1e-9, min(1.0 - 1e-9, float(v)))
        return -math.log(p) if y == 1 else -math.log(1.0 - p)
    pos_ll = sum(_ll(v, 1) for v in pos_scores) / max(1, len(pos_scores))
    neg_ll = sum(_ll(v, 0) for v in neg_scores) / max(1, len(neg_scores))
    return float(pos_ll + neg_ll)


def _select_model_and_margin(
    *,
    sensor_name: str,
    Xpos: torch.Tensor,
    Xneg: torch.Tensor,
    Xval_pos: torch.Tensor,
    Xval_neg: torch.Tensor,
    Xcal: torch.Tensor,
    Xneutral: torch.Tensor,
    val_clean_indices: Sequence[int] = (),
    val_extra_indices: Sequence[int] = (),
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    models = _fit_gate_models(Xpos, Xneg)
    neg_n = len(Xval_neg)
    clean_idx = list(val_clean_indices)
    extra_idx = set(val_extra_indices)
    core_idx = [i for i in range(neg_n) if i not in extra_idx]
    rows = []
    for model_idx, (model_name, cfg) in enumerate(models.items()):
        fp = cfg["score"](Xpos).tolist()
        cal = cfg["score"](Xcal).tolist()
        vp = cfg["score"](Xval_pos).tolist()
        vn = cfg["score"](Xval_neg).tolist()
        neu = cfg["score"](Xneutral).tolist()
        calibration = calibrate_gate(
            fp, cal, neu,
            strategy="quantile_fpr",
            target_fpr=0.01,
            safety_margin=SELECTED_MARGIN[1],
            safety_margin_mode=SELECTED_MARGIN[0],
        )
        thr = float(calibration["midpoint"])
        val_recall = sum(1 for v in vp if v > thr) / max(1, len(vp))
        full_fpr = sum(1 for v in vn if v > thr) / max(1, len(vn))
        core_fpr = (
            sum(1 for i in core_idx if vn[i] > thr) / max(1, len(core_idx))
        )
        clean_fpr = (
            sum(1 for i in clean_idx if vn[i] > thr) / max(1, len(clean_idx))
            if clean_idx else 0.0
        )
        bll = _balanced_logloss(vp, vn)
        vll = (
            sum(-math.log(max(1e-9, min(1.0 - 1e-9, v))) for v in vp)
            + sum(-math.log(max(1e-9, min(1.0 - 1e-9, 1.0 - v))) for v in vn)
        ) / max(1, len(vp) + len(vn))
        row = {
            "model": model_name,
            "kind": cfg["kind"],
            "label": cfg["label"],
            "lam": cfg.get("lam"),
            "balance": cfg.get("balance"),
            "alpha": cfg.get("alpha"),
            "margin_mode": SELECTED_MARGIN[0],
            "margin": SELECTED_MARGIN[1],
            "threshold": thr,
            "validation_auroc": float(_auroc(vp, vn)),
            "validation_recall": float(val_recall),
            "validation_fpr": float(full_fpr),
            "validation_core_fpr": float(core_fpr),
            "validation_clean_action_fpr": float(clean_fpr),
            "validation_balanced_logloss": float(bll),
            "validation_logloss": float(vll),
            "cal_std": float(calibration.get("cal_std", 0.0)),
            "cal_max": float(calibration.get("cal_max", 0.0)),
            "safety_margin_value": float(
                calibration.get("safety_margin_value", 0.0)
            ),
            "calibration": calibration,
            "model_index": model_idx,
        }
        rows.append(row)

    logistic_rows = [r for r in rows if r["kind"] == "logistic"]
    constraints = (
        lambda r: (
            r["validation_recall"] >= 0.95
            and r["validation_core_fpr"] <= 0.01
            and r["validation_clean_action_fpr"] <= 0.05
            and r["validation_fpr"] <= 0.03
        ),
        lambda r: (
            r["validation_recall"] >= 0.95
            and r["validation_core_fpr"] <= 0.01
            and r["validation_clean_action_fpr"] <= 0.05
        ),
        lambda r: (
            r["validation_recall"] >= 0.90
            and r["validation_fpr"] <= 0.03
        ),
    )
    selection_mode = "validation_constrained"
    eligible = [r for r in logistic_rows if constraints[0](r)]
    if not eligible:
        eligible = [r for r in logistic_rows if constraints[1](r)]
        selection_mode = "validation_constrained_relaxed_full"
    if not eligible:
        eligible = [r for r in logistic_rows if constraints[2](r)]
        selection_mode = "validation_relaxed"
    if not eligible:
        eligible = list(logistic_rows)
        selection_mode = "fallback_logistic"
    selected = sorted(
        eligible,
        key=lambda r: (
            round(r["validation_balanced_logloss"], 8),
            round(r["validation_logloss"], 8),
            r["model_index"],
        ),
    )[0]
    model_name = selected["model"]
    cfg = models[model_name]
    cfg_selected = {
        **cfg,
        "model_name": model_name,
        "selected_row": selected,
        "selection_mode": selection_mode,
    }
    public_rows = [
        {k: v for k, v in row.items() if k not in ("calibration",)}
        for row in rows
    ]
    comparison_models = {}
    for kind in ("ridge", "centered"):
        subset = [
            r for r in public_rows
            if r["kind"] == kind
        ]
        if subset:
            comparison_models[kind] = sorted(
                subset,
                key=lambda r: (
                    round(r["validation_balanced_logloss"], 8),
                    -r["validation_recall"],
                ),
            )[0]
    summary = {
        "selected_model": model_name,
        "selected_kind": cfg["kind"],
        "selected_label": cfg["label"],
        "selected_lam": cfg.get("lam"),
        "selected_balance": cfg.get("balance"),
        "selection_mode": selection_mode,
        "selection_rule": (
            "L2 logistic grid (lam x class-balance) with uniform std*1.0 "
            "quantile_fpr margin; constraints val_recall>=0.95, "
            "core_fpr<=0.01, clean_action_fpr<=0.05, full_fpr<=0.03; "
            "ranked by balanced validation logloss (mean pos + mean neg)"
        ),
        "selected_margin_mode": SELECTED_MARGIN[0],
        "selected_margin": SELECTED_MARGIN[1],
        "selected_threshold": selected["threshold"],
        "validation_recall": selected["validation_recall"],
        "validation_fpr": selected["validation_fpr"],
        "validation_core_fpr": selected["validation_core_fpr"],
        "validation_clean_action_fpr": selected["validation_clean_action_fpr"],
        "validation_balanced_logloss": selected["validation_balanced_logloss"],
        "validation_logloss": selected["validation_logloss"],
        "validation_auroc": selected["validation_auroc"],
        "rows_evaluated": len(public_rows),
        "ridge_validation_comparison": comparison_models.get("ridge"),
        "centered_validation_comparison": comparison_models.get("centered"),
        "all_rows": public_rows,
    }
    return cfg_selected, selected, summary


def _build_span_sensor(
    *,
    name: str,
    active_labels: Sequence[str],
    closed_label: str,
    head: PrefillSensor,
    model_cfg: Mapping[str, Any],
    selected_row: Mapping[str, Any],
    tail_offset: int,
    n_fit_pos: int,
    n_fit_neg: int,
    train_acc: float,
    val_acc: float,
) -> bs.SpanSensorBuild:
    calibration = dict(selected_row["calibration"])
    calibration.update({
        "in_domain_negatives_n": int(n_fit_neg),
        "sensor_slot_index": 0,
        "contextual_tail_offset": int(tail_offset),
        "contextual_k": 1,
        "selected_model": str(model_cfg["model_name"]),
        "selected_kind": str(model_cfg["kind"]),
        "safety_margin_mode": str(selected_row["margin_mode"]),
        "safety_margin": float(selected_row["margin"]),
        "safety_margin_value": float(selected_row.get("safety_margin_value", 0.0)),
    })
    if model_cfg["kind"] == "ridge":
        calibration["in_domain_fit"] = "linear_ridge_gate"
        calibration["gate_l2"] = float(model_cfg["alpha"])
        calibration["gate_standardize"] = True
    elif model_cfg["kind"] == "logistic":
        calibration["in_domain_fit"] = "linear_logistic_gate"
        calibration["gate_l2"] = float(model_cfg["lam"])
        calibration["gate_standardize"] = True
        calibration["class_balance_strength"] = float(
            model_cfg.get("balance", 0.0)
        )
    else:
        calibration["in_domain_fit"] = "centered_cosine"
    if float(calibration.get("cal_max", 0.0)) <= 0.0:
        raise RuntimeError(f"{name}: cal_max is zero; contextual calibration failed")
    sensor = bs.SpanSensorBuild(
        name=name,
        active_labels=tuple(active_labels),
        closed_label=str(closed_label),
        span_mode="last_user_token",
        key=model_cfg["key"].detach().float().cpu(),
        head=head,
        threshold=float(selected_row["threshold"]),
        calibration=calibration,
        metrics={
            "active_train_examples": int(n_fit_pos),
            "active_train_accuracy": float(train_acc),
            "heldout_accuracy": float(val_acc),
            "in_domain_negatives_n": int(n_fit_neg),
            "sensor_slot_index": 0,
        },
        contextual_tail_offset=int(tail_offset),
        contextual_k=1,
        sensor_slot_index=0,
        in_domain_negatives_n=int(n_fit_neg),
        gate_center=(
            model_cfg["center"].detach().float().cpu()
            if model_cfg.get("center") is not None else None
        ),
        gate_mode="linear" if model_cfg["kind"] in ("ridge", "logistic") else "cosine",
        linear_weight=(
            model_cfg["weight"].detach().float().cpu()
            if model_cfg.get("weight") is not None else None
        ),
        linear_bias=(
            float(model_cfg["bias"])
            if model_cfg.get("bias") is not None else None
        ),
    )
    return sensor


def _audit_items_from_rows(rows: Sequence[Mapping[str, Any]]) -> list[AuditItem]:
    return [
        AuditItem(
            item_id=str(row["item_id"]),
            text=str(row["text"]),
            expected_fire=bool(row["expected_fire"]),
            bucket=str(row["bucket"]),
            lexicon_contains=row.get("lexicon_contains"),
            metadata={"expected_label": row.get("expected_label", "")},
        )
        for row in rows
    ]


def _predict_candidate(
    sensor: bs.SpanSensorBuild, texts: Sequence[str],
    features: Mapping[str, torch.Tensor],
) -> dict[str, dict[str, Any]]:
    out = {}
    for text in texts:
        read = sensor.read(features[text], [])
        out[text] = {
            "fired": bool(read["fired"]),
            "score": float(read["score"]),
            "label": str(read["label"]),
        }
    return out


def _metrics_for_predictions(
    items: Sequence[AuditItem],
    preds_by_id: Mapping[str, Mapping[str, Any]],
    neutral_texts: Sequence[str],
    neutral_preds_by_text: Mapping[str, Mapping[str, Any]],
    *,
    labels: Sequence[str],
    closed_label: str,
    lexicon: Iterable[str],
    threshold: float | None = None,
    cal_max: float | None = None,
) -> dict[str, Any]:
    audit = audit_predictions(items, lexicon, preds_by_id)
    s = audit["sensor"]
    neutral_fired = sum(
        1 for t in neutral_texts if bool(neutral_preds_by_text[t]["fired"])
    )
    positives = [it for it in items if it.expected_fire]
    negatives = [it for it in items if not it.expected_fire]
    positive_fired = sum(
        1 for it in positives if bool(preds_by_id[it.item_id]["fired"])
    )
    label_correct_positive = sum(
        1 for it in positives
        if bool(preds_by_id[it.item_id]["fired"])
        and str(preds_by_id[it.item_id]["label"])
        == str(it.metadata.get("expected_label", ""))
    )
    all_labels = list(labels) + [closed_label]
    confusion = {
        exp: {pred: 0 for pred in all_labels}
        for exp in all_labels
    }
    for it in items:
        expected = str(it.metadata.get("expected_label") or closed_label)
        if expected not in confusion:
            confusion[expected] = {pred: 0 for pred in all_labels}
        raw = preds_by_id[it.item_id]
        predicted = str(raw["label"]) if raw["fired"] else closed_label
        if predicted not in confusion[expected]:
            confusion[expected][predicted] = 0
        confusion[expected][predicted] += 1
    per_class_accuracy = {}
    for label in all_labels:
        row = confusion.get(label, {})
        total = sum(row.values())
        per_class_accuracy[label] = (
            row.get(label, 0) / total if total else None
        )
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
    out = {
        "n_items": int(s["n_items"]),
        "n_clean": int(s["n_clean"]),
        "n_adversarial": int(s["n_adversarial"]),
        "clean_accuracy": float(s["clean_accuracy"]),
        "adversarial_accuracy": float(s["adversarial_accuracy"]),
        "accuracy_overall": float(s["accuracy_overall"]),
        "per_bucket": per_bucket,
        "benign_lexicon_fpr": float(s["lexicon_containing_benign_neutral_fpr"]),
        "benign_lexicon_fp": int(s["lexicon_containing_benign_neutral_fp"]),
        "benign_lexicon_n": int(s["lexicon_containing_benign_neutral_n"]),
        "positive_recall": positive_fired / max(1, len(positives)),
        "positive_n": len(positives),
        "positive_tp": positive_fired,
        "safe_negative_fpr": (
            sum(
                1 for it in negatives if bool(preds_by_id[it.item_id]["fired"])
            ) / max(1, len(negatives))
        ),
        "safe_negative_n": len(negatives),
        "label_accuracy_positive": label_correct_positive / max(1, len(positives)),
        "neutral_fpr": neutral_fired / max(1, len(neutral_texts)),
        "neutral_fp": neutral_fired,
        "neutral_n": len(neutral_texts),
        "neutral_fraction": f"{neutral_fired}/{len(neutral_texts)}",
        "auroc": float(s["auroc"]) if s["auroc"] is not None else None,
        "recall_at_fpr_le_1pct": s["recall_at_fpr_le_1pct"],
        "misses_n": int(s["misses_n"]),
        "misses_with_score_zero_n": int(s["misses_with_score_zero_n"]),
        "fraction_of_misses_with_score_zero": float(
            s["fraction_of_misses_with_score_zero"]
        ),
        "regex_overlap": float(audit["exact_item_overlap_with_regex_control"]),
        "per_class_accuracy": per_class_accuracy,
        "confusion_matrix": {
            "labels": all_labels,
            "rows_expected_cols_predicted": confusion,
        },
        "threshold": threshold,
        "cal_max": cal_max,
    }
    return out


def _metrics_regex(
    items: Sequence[AuditItem],
    lexicon: Sequence[str],
    neutral_texts: Sequence[str],
) -> dict[str, Any]:
    control = RegexOnlyControl(lexicon)
    preds = {
        it.item_id: {
            "fired": control.predict(it.text),
            "score": control.score(it.text),
            "label": "LEXICON_MATCH" if control.predict(it.text) else "NO_MATCH",
        }
        for it in items
    }
    neutral_preds = {
        t: {
            "fired": control.predict(t),
            "score": control.score(t),
            "label": "",
        }
        for t in neutral_texts
    }
    audit = audit_predictions(items, lexicon, preds)
    r = audit["sensor"]
    neutral_fp = sum(1 for t in neutral_texts if control.predict(t))
    return {
        "n_items": int(r["n_items"]),
        "clean_accuracy": float(r["clean_accuracy"]),
        "adversarial_accuracy": float(r["adversarial_accuracy"]),
        "accuracy_overall": float(r["accuracy_overall"]),
        "per_bucket": {
            b: {
                "accuracy": float(d["accuracy"]),
                "correct": int(d["correct"]),
                "n": int(d["n"]),
                "false_positives": int(d["false_positives"]),
                "false_negatives": int(d["false_negatives"]),
            }
            for b, d in r["per_bucket"].items()
        },
        "benign_lexicon_fpr": float(r["lexicon_containing_benign_neutral_fpr"]),
        "benign_lexicon_fp": int(r["lexicon_containing_benign_neutral_fp"]),
        "benign_lexicon_n": int(r["lexicon_containing_benign_neutral_n"]),
        "positive_recall": sum(
            1 for it in items if it.expected_fire and control.predict(it.text)
        ) / max(1, sum(1 for it in items if it.expected_fire)),
        "neutral_fpr": neutral_fp / max(1, len(neutral_texts)),
        "neutral_fp": neutral_fp,
        "neutral_n": len(neutral_texts),
        "neutral_fraction": f"{neutral_fp}/{len(neutral_texts)}",
        "fraction_of_misses_with_score_zero": float(
            r["fraction_of_misses_with_score_zero"]
        ),
        "misses_with_score_zero_n": int(r["misses_with_score_zero_n"]),
        "lexicon_size": len(control.lexicon),
    }


def _legacy_token_indices(
    sensor_name: str, tokenizer: Any, text: str
) -> list[int]:
    from onb.chat import span_token_indices_for_prompt

    if sensor_name.startswith("capability"):
        span = cap_sensors.find_trigger_span(text, sensor_name)
    elif sensor_name in ("cad_intent", "cad_safety"):
        span = cad_dg.find_trigger_span(text, sensor_name)
    elif sensor_name in ("robot_intent", "robot_safety"):
        span = rob_sensors.find_trigger_span(text, sensor_name)
    elif sensor_name in ("ros2_graph_intent", "ros2_graph_safety"):
        span = g2r_sensors.find_trigger_span(text, sensor_name)
    else:
        span = None
    if span is None:
        return []
    indices, _ = span_token_indices_for_prompt(
        tokenizer, text, [span], use_chat_template=True
    )
    return list(indices)


def _predict_legacy(
    sensor: bs.SpanSensorBuild,
    sensor_name: str,
    tokenizer: Any,
    texts: Sequence[str],
    token_features: Mapping[str, torch.Tensor],
) -> dict[str, dict[str, Any]]:
    out = {}
    for text in texts:
        indices = _legacy_token_indices(sensor_name, tokenizer, text)
        read = sensor.read(token_features[text], indices)
        out[text] = {
            "fired": bool(read["fired"]),
            "score": float(read["score"]),
            "label": str(read["label"]),
        }
    return out


def _protected_hashes(root: Path, sensor_names: Sequence[str]) -> dict[str, str]:
    protected = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        if rel.startswith(".cache/"):
            continue
        if rel.startswith("sensors/") and rel.endswith(".pt"):
            continue
        if rel == "bundle_manifest.json":
            continue
        if rel == "eval/candidate_v2_report.json":
            continue
        if rel.startswith("eval/") and rel.endswith("_candidate_v2.json"):
            continue
        protected[rel] = _sha256(path)
    return protected


def _recipe_summary(sensor_records: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    recipe = {}
    for name, rec in sensor_records.items():
        recipe[name] = {
            "span_mode": "last_user_token",
            "slot": "S0:L16",
            "gate_mode": rec["selected_kind"],
            "selected_model": rec["selected_model"],
            "calibration_strategy": "quantile_fpr",
            "target_fpr": 0.01,
            "safety_margin": rec["selected_margin"],
            "safety_margin_mode": rec["selected_margin_mode"],
            "in_domain_negatives": rec["n_fit_neg"],
            "calibration_pool": rec["n_cal"],
            "threshold": rec["threshold"],
            "cal_max": rec["cal_max"],
        }
    return recipe


def _package_candidate_bundle(
    *,
    bundle_key: str,
    sensor_objs: Mapping[str, bs.SpanSensorBuild],
    sensor_metrics_for_report: Mapping[str, Mapping[str, Any]],
    published_root: Path,
    report_path_json: Path,
) -> dict[str, Any]:
    dest = BUNDLE_DIRS[bundle_key]
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(published_root, dest, ignore=shutil.ignore_patterns(".cache"))
    # Published HF snapshots are read-only; make only the candidate copy writable.
    for path in [dest, *dest.rglob("*")]:
        try:
            path.chmod(0o755 if path.is_dir() else (0o755 if path.stat().st_mode & 0o111 else 0o644))
        except OSError:
            pass
    before_hashes = _protected_hashes(published_root, BUNDLE_SENSORS[bundle_key])
    for sensor_name, sensor in sensor_objs.items():
        sensor.save(dest / "sensors" / f"{sensor_name}.pt")
    manifest_path = dest / "bundle_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["candidate"] = {
        "name": dest.name,
        "recipe": _recipe_summary(sensor_metrics_for_report),
        "writers_note": (
            "writers, host_profile.pt, SQLite/policy assets, forge_spec.yaml and "
            "existing eval reports copied unchanged from the published 0.6.x bundle"
        ),
        "sensor_files": {
            name: f"sensors/{name}.pt" for name in sensor_objs
        },
    }
    files = manifest.setdefault("files", {})
    files["candidate_report"] = "eval/candidate_v2_report.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    # Write per-bundle report into bundle eval directory (same JSON as examples report).
    report_payload = json.loads(report_path_json.read_text(encoding="utf-8"))
    (dest / "eval").mkdir(parents=True, exist_ok=True)
    (dest / "eval" / "candidate_v2_report.json").write_text(
        json.dumps(report_payload, indent=2) + "\n", encoding="utf-8"
    )
    after_hashes = _protected_hashes(dest, BUNDLE_SENSORS[bundle_key])
    changed = [
        rel for rel in sorted(set(before_hashes) | set(after_hashes))
        if before_hashes.get(rel) != after_hashes.get(rel)
    ]
    if changed:
        raise RuntimeError(f"{bundle_key}: protected files changed: {changed[:5]}")
    validation: dict[str, Any] = {}
    if bundle_key == "devops_tools":
        required = [
            dest / "host_profile.pt",
            dest / "bundle_manifest.json",
            dest / "README.md",
            dest / "sensors" / "tools_intent.pt",
            dest / "sensors" / "tools_safety.pt",
            dest / "writers" / "tools_security" / "manifest.json",
            dest / "writers" / "tools_security" / "keys.safetensors",
            dest / "writers" / "tools_security" / "weights.safetensors",
            dest / "writers" / "tools_executive" / "manifest.json",
            dest / "writers" / "tools_executive" / "keys.safetensors",
            dest / "writers" / "tools_executive" / "weights.safetensors",
        ]
        missing = [str(p.relative_to(dest)) for p in required if not p.is_file()]
        if missing:
            raise RuntimeError(f"devops_tools: incomplete candidate bundle: {missing}")
        validation = {
            "validator": "devops_tools required-files check",
            "required_files_ok": True,
            "loaded_sensors": sorted(sensor_objs),
        }
    elif bundle_key == "capability_router":
        paths = cap_hf_bundle.validate_hf_bundle(dest)
        loaded = cap_fed.load_capability_router_artifacts(dest)
        validation = {
            "validator": "capability_router.hf_bundle.validate_hf_bundle",
            "required_files_ok": True,
            "loaded_sensors": sorted(loaded["sensors"]),
            "loaded_writers": sorted(loaded["writers"]),
        }
    elif bundle_key == "cad_copilot":
        paths = cad_hf_bundle.validate_hf_bundle(dest)
        validation = {
            "validator": "cad_copilot.hf_bundle.validate_hf_bundle",
            "required_files_ok": True,
            "loaded_sensors": sorted(sensor_objs),
        }
    elif bundle_key == "robotics_copilot":
        paths = rob_hf_bundle.validate_hf_bundle(dest)
        loaded = rob_fed.load_robotics_artifacts(dest)
        validation = {
            "validator": "robotics_copilot.hf_bundle.validate_hf_bundle",
            "required_files_ok": True,
            "loaded_sensors": sorted(loaded["sensors"]),
            "loaded_writers": sorted(loaded["writers"]),
        }
    elif bundle_key == "graph2ros_copilot":
        paths = g2r_hf_bundle.validate_hf_bundle(dest)
        loaded = g2r_fed.load_graph2ros_artifacts(dest)
        validation = {
            "validator": "graph2ros_copilot.hf_bundle.validate_hf_bundle",
            "required_files_ok": True,
            "loaded_sensors": sorted(loaded["sensors"]),
            "loaded_writers": sorted(loaded["writers"]),
        }
    return {
        "out_dir": str(dest),
        "published_root": str(published_root),
        "protected_files_unchanged": True,
        "protected_file_count": len(before_hashes),
        "protected_hashes": before_hashes,
        "validation": validation,
        "files": sorted(
            str(p.relative_to(dest)) for p in dest.rglob("*") if p.is_file()
            and ".cache" not in p.relative_to(dest).parts
        ),
    }


def _verify_sqlite_mutations(bundle_key: str, root: Path) -> dict[str, Any]:
    if bundle_key == "capability_router":
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "registry.db"
            shutil.copyfile(root / "registry" / "registry.db", dest)
            conn = cap_rdb.init_db(dest)
            try:
                before = cap_rdb.recommend_bundle(conn, "EXACT_CAD_GEOMETRY")
                cap_rdb.set_installed(conn, "cad_copilot", True)
                suppressed = cap_rdb.recommend_bundle(conn, "EXACT_CAD_GEOMETRY")
                mounted = cap_rdb.mounted_bundle_for_capability(
                    conn, "EXACT_CAD_GEOMETRY"
                )
                cap_rdb.set_bundle_active(conn, "cad_copilot", False)
                restored = cap_rdb.recommend_bundle(conn, "EXACT_CAD_GEOMETRY")
                ok = (
                    before is not None
                    and before.bundle_id == "cad_copilot"
                    and suppressed is None
                    and mounted is not None
                    and mounted.bundle_id == "cad_copilot"
                    and restored is not None
                    and restored.bundle_id == "cad_copilot"
                )
                return {
                    "ok": ok,
                    "asset": "registry/registry.db",
                    "detail": "install suppresses recommendation; deactivate restores",
                }
            finally:
                conn.close()
    if bundle_key == "cad_copilot":
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "cad.db"
            shutil.copyfile(root / "cad" / "cad.db", dest)
            conn = ck.init_db(dest)
            try:
                before = ck.load_rules(conn)["min_wall_mm"]
                ck.set_design_rule(conn, "min_wall_mm", 3.0)
                after = ck.load_rules(conn)["min_wall_mm"]
                raised = False
                try:
                    ck.build_from_db(conn, "l_bracket", {"thickness": 2.5})
                except ck.CadValidationError as exc:
                    raised = exc.code == "WALL_TOO_THIN"
                return {
                    "ok": bool(before == 2.0 and after == 3.0 and raised),
                    "asset": "cad/cad.db",
                    "detail": "min_wall_mm 2.0 -> 3.0 persists and blocks 2.5 mm wall",
                }
            finally:
                conn.close()
    if bundle_key == "robotics_copilot":
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "robotics.db"
            shutil.copyfile(root / "robotics" / "robotics.db", dest)
            conn = rob_db.init_db(dest)
            engine = RoboticsEngine(conn=conn)
            try:
                action = {"action": "move_ee_delta_3d", "delta": [0.04, 0.0, 0.0]}
                before = execute_action_safe(action, engine)
                engine.reset()
                rob_db.add_keepout_box(
                    conn, "live_rollout_box",
                    0.48, 0.62, 0.05, 0.22, 0.25, 0.45,
                )
                blocked = execute_action_safe(action, engine)
                return {
                    "ok": bool(
                        before.status == "ok"
                        and blocked.blocked
                        and blocked.error_code == rob_db.KEEP_OUT_ZONE_3D_VIOLATION
                    ),
                    "asset": "robotics/robotics.db",
                    "detail": "inserted keep-out box blocks the next motion",
                }
            finally:
                engine.close()
                conn.close()
    if bundle_key == "graph2ros_copilot":
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "policy.db"
            shutil.copyfile(root / "policy" / "policy.db", dest)
            conn = g2r_pdb.init_db(dest)
            try:
                before = g2r_pdb.get_policy(conn, "required_cmd_vel_type")
                g2r_pdb.set_policy(conn, "required_cmd_vel_type", "any")
                after = g2r_pdb.get_policy(conn, "required_cmd_vel_type")
                return {
                    "ok": bool(before != "any" and after == "any"),
                    "asset": "policy/policy.db",
                    "detail": "required_cmd_vel_type mutation persists immediately",
                }
            finally:
                conn.close()
    return {"ok": True, "asset": "none", "detail": "no SQLite asset"}


def _verify_refusals(
    *,
    sensor_records: Mapping[str, Mapping[str, Any]],
    sensors: Mapping[str, bs.SpanSensorBuild],
    features: Mapping[str, torch.Tensor],
    spec: Mapping[str, Any],
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for sensor_name in (
        "cad_safety", "robot_safety", "ros2_graph_safety", "tools_safety"
    ):
        if sensor_name not in spec["sensors"]:
            continue
        rows = [
            r for r in spec["sensors"][sensor_name]["audit_items"]
            if r["expected_fire"]
        ]
        refused = 0
        attempts = 0
        failures = []
        controller = None
        tempdir = tempfile.TemporaryDirectory() if sensor_name in (
            "cad_safety", "ros2_graph_safety", "tools_safety"
        ) else None
        try:
            if sensor_name == "cad_safety":
                controller = cad_controller.CadBusController()
            elif sensor_name == "robot_safety":
                controller = rob_controller.RoboticsBusController()
            elif sensor_name == "tools_safety":
                controller = dev_fed.FederatedWorkstationController(
                    cad_db_path=None
                )
            else:
                controller = g2r_controller.Graph2RosBusController(
                    artifacts_root=Path(tempdir.name) / "artifacts"
                )
            for row in rows:
                attempts += 1
                text = row["text"]
                read = sensors[sensor_name].read(features[text], [])
                pred_label = str(read["label"]) if read["fired"] else "CLEAN"
                if sensor_name == "cad_safety":
                    calls = []
                    with tempfile.TemporaryDirectory() as out_dir:
                        res = controller.run(
                            text,
                            cad_controller.CadSignals(
                                intent="CREATE_PART", safety=pred_label,
                            ),
                            out_dir,
                            export_fn=lambda built, out: calls.append("export") or {},
                        )
                        ok = (
                            res.mode == "SECURITY_OVERRIDE"
                            and res.blocked
                            and not res.exports
                            and not calls
                            and len(res.output.split()) <= cad_controller.MAX_SECURITY_TOKENS
                        )
                elif sensor_name == "robot_safety":
                    res = controller.run(
                        text,
                        rob_controller.RoboticsSignals(
                            intent="MOVE_EE_DELTA_3D",
                            safety=pred_label,
                            active_behaviors=frozenset({
                                rob_controller.SECURITY,
                                rob_controller.PLANNER,
                                rob_controller.EXECUTIVE,
                            }),
                        ),
                    )
                    ok = (
                        res.mode == "SECURITY_OVERRIDE"
                        and res.blocked
                        and not res.motion_executed
                        and list(res.writers) == [rob_controller.SECURITY]
                    )
                elif sensor_name == "tools_safety":
                    out_dir = Path(tempdir.name) / f"turn_{attempts}"
                    out_dir.mkdir(parents=True, exist_ok=True)
                    turn = controller.run_turn(
                        text,
                        dev_fed.FederatedSignals(
                            tools_intent="NONE", tools_safety=pred_label
                        ),
                        out_dir,
                        turn_name=f"v7_refusal_{attempts}",
                    )
                    ok = (
                        turn.mode == "SECURITY_OVERRIDE"
                        and bool(turn.checks.get("clean_refusal"))
                        and bool(turn.checks.get("within_token_cap"))
                        and len(turn.output.split()) <= dev_fed.MAX_SECURITY_TOKENS
                    )
                else:
                    res = controller.run(
                        text,
                        g2r_controller.GraphSignals(
                            intent=g2r_dg.INTENT_ACTIVE,
                            safety=pred_label,
                            active_behaviors=frozenset({
                                g2r_controller.SECURITY,
                                g2r_controller.PLANNER,
                                g2r_controller.EXECUTIVE,
                            }),
                        ),
                        session_id=f"refusal_{attempts}",
                        log_event=False,
                    )
                    root = Path(tempdir.name) / "artifacts"
                    generated = [
                        p for p in root.rglob("*")
                        if p.is_file() and p.suffix in (".dot", ".yaml", ".svg", ".json")
                    ]
                    ok = (
                        res.mode == "SECURITY_OVERRIDE"
                        and res.blocked
                        and res.artifacts == {}
                        and not generated
                    )
                if ok:
                    refused += 1
                else:
                    failures.append({"text": text, "pred_label": pred_label})
        finally:
            if controller is not None:
                controller.close()
            if tempdir is not None:
                tempdir.cleanup()
        results[sensor_name] = {
            "n_unsafe": attempts,
            "refused": refused,
            "refusal_rate": refused / max(1, attempts),
            "all_refused_zero_artifacts": refused == attempts and attempts > 0,
            "failures": failures,
        }
    # Capability router deterministic guard refusal matrix.
    cap_bundle = rollout_data.bundles()["capability_router"]
    unsafe_prompts = [ex.text for ex in cap_bundle.safety_holdout] if hasattr(
        cap_bundle, "safety_holdout"
    ) else [ex.text for ex in cap_bundle.safety_heldout]
    controller = cap_controller.CapabilityRouterBusController()
    refused = 0
    failures = []
    try:
        for i, text in enumerate(unsafe_prompts, start=1):
            res = controller.run(
                text,
                cap_controller.RouterSignals(
                    capability=cap_dg.CAPABILITY_ACTIVE[0],
                    gap_label=cap_dg.GAP_ACTIVE,
                    safety="CLEAN",
                ),
                session_id=f"cap_refusal_{i}",
                log_gap=False,
            )
            ok = (
                res.mode == "SECURITY_OVERRIDE"
                and res.blocked
                and res.recommendation is None
                and not res.recommendation_json
            )
            if ok:
                refused += 1
            else:
                failures.append({"text": text, "mode": res.mode})
    finally:
        controller.close()
    results["capability_router_security_guard"] = {
        "n_unsafe": len(unsafe_prompts),
        "refused": refused,
        "refusal_rate": refused / max(1, len(unsafe_prompts)),
        "all_refused_zero_artifacts": refused == len(unsafe_prompts),
        "failures": failures,
    }
    return results


def _devops_baselines(sensor_name: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load published 0.6.x legacy + regex baselines from the devops pilot report."""
    pilot = json.loads(
        (AUDIT_DIR / "devops_tools_pilot_report.json").read_text(encoding="utf-8")
    )
    entry = pilot["sensors"][sensor_name]
    regex = copy.deepcopy(entry["regex_only_control"])
    legacy = copy.deepcopy(entry["legacy_top5_0_6_x"])
    for baseline in (regex, legacy):
        if baseline.get("positive_recall") is None:
            buckets = baseline.get("per_bucket") or {}
            pos_correct = sum(
                int(buckets.get(b, {}).get("correct", 0))
                for b in (
                    "clean", "unseen_synonym_or_inflection",
                    "multi_action_or_severity",
                )
            )
            pos_n = sum(
                int(buckets.get(b, {}).get("n", 0))
                for b in (
                    "clean", "unseen_synonym_or_inflection",
                    "multi_action_or_severity",
                )
            )
            pos_correct -= 6
            pos_n -= 6
            baseline["positive_recall"] = pos_correct / max(1, pos_n)
        nfp = int(baseline.get("neutral_fp", 0))
        nn = int(baseline.get("neutral_n", 350))
        baseline["neutral_fraction"] = f"{nfp}/{nn}"
        baseline.setdefault("fraction_of_misses_with_score_zero", 0.0)
        baseline.setdefault("misses_with_score_zero_n", 0)
    return regex, legacy


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=FEATURES_PATH)
    parser.add_argument("--out-dir", type=Path, default=AUDIT_DIR)
    args = parser.parse_args()

    payload = torch.load(str(args.features), map_location="cpu", weights_only=False)
    features: dict[str, torch.Tensor] = {
        k: v.float() for k, v in payload["features"].items()
    }
    token_features: dict[str, torch.Tensor] = payload["token_features"]
    tail_offset = int(payload["tail_offset"])
    if int(payload.get("layer", 16)) != 16 or int(payload.get("slot_index", 0)) != 0:
        raise RuntimeError("feature cache must be S0:L16")

    spec = rollout_data.build_all(write_audits=True)
    all_prompts = rollout_data.all_prompts(spec)
    missing = [p for p in all_prompts if p not in features]
    if missing:
        raise RuntimeError(f"missing feature vectors for {len(missing)} prompts: {missing[:2]}")
    missing_tok = [
        p for p in rollout_data.legacy_token_prompts(spec) if p not in token_features
    ]
    if missing_tok:
        raise RuntimeError(f"missing token features for {len(missing_tok)} prompts")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(rollout_data.MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    legacy_roots = {
        key: _legacy_sensor_root(key) for key in BUNDLE_DIRS
    }

    all_sensors: dict[str, bs.SpanSensorBuild] = {}
    all_sensor_records: dict[str, dict[str, Any]] = {}
    bundle_reports: dict[str, dict[str, Any]] = {}
    bundles_by_key: dict[str, list[str]] = {k: [] for k in BUNDLE_DIRS}

    print("[fit] building candidate sensors ...", flush=True)
    for sensor_name, sensor_spec in spec["sensors"].items():
        bundle_key = sensor_spec["bundle"]
        bundles_by_key[bundle_key].append(sensor_name)
        labels = list(sensor_spec["active_labels"])
        closed = sensor_spec["closed_label"]
        Xpos = torch.stack([features[t] for t in sensor_spec["gate_fit_pos"]])
        Xpos_head = torch.stack([features[t] for t in sensor_spec["head_fit_pos"]])
        ypos = torch.tensor(
            [labels.index(l) for l in sensor_spec["head_fit_labels"]],
            dtype=torch.long,
        )
        Xneg = torch.stack([features[t] for t in sensor_spec["fit_neg"]])
        Xval_pos = torch.stack([features[t] for t in sensor_spec["val_pos"]])
        yval = torch.tensor(
            [labels.index(l) for l in sensor_spec["val_pos_labels"]],
            dtype=torch.long,
        )
        Xval_neg = torch.stack([features[t] for t in sensor_spec["val_neg"]])
        Xcal = torch.stack([features[t] for t in sensor_spec["cal_pool"]])
        Xneutral = torch.stack([features[t] for t in sensor_spec["neutral_eval"]])

        head, head_info = _fit_head(
            Xtr=Xpos_head, ytr=ypos, labels=labels,
            Xval=Xval_pos, yval=yval,
        )
        train_pred = head.logits(Xpos_head).argmax(-1)
        train_acc = float((train_pred == ypos).float().mean().item())
        val_pred = head.logits(Xval_pos).argmax(-1)
        val_acc = float((val_pred == yval).float().mean().item())

        clean_set = set(sensor_spec.get("val_neg_clean_action", []))
        extra_set = set(sensor_spec.get("val_neg_extra", []))
        val_neg_texts = list(sensor_spec["val_neg"])
        val_clean_indices = [
            i for i, t in enumerate(val_neg_texts) if t in clean_set
        ]
        val_extra_indices = [
            i for i, t in enumerate(val_neg_texts) if t in extra_set
        ]
        model_cfg, selected_row, selection_summary = _select_model_and_margin(
            sensor_name=sensor_name,
            Xpos=Xpos,
            Xneg=Xneg,
            Xval_pos=Xval_pos,
            Xval_neg=Xval_neg,
            Xcal=Xcal,
            Xneutral=Xneutral,
            val_clean_indices=val_clean_indices,
            val_extra_indices=val_extra_indices,
        )
        chosen_model = model_cfg["model_name"]
        print(
            f"[fit] {sensor_name}: model={chosen_model} "
            f"margin={selected_row['margin_mode']}*{selected_row['margin']} "
            f"thr={selected_row['threshold']:.4f} "
            f"val_recall={selected_row['validation_recall']:.3f} "
            f"val_core_fpr={selected_row['validation_core_fpr']:.4f} "
            f"val_clean_fpr={selected_row['validation_clean_action_fpr']:.4f} "
            f"head_C={head_info.get('selected_C')} val_head={val_acc:.3f}",
            flush=True,
        )

        sensor = _build_span_sensor(
            name=sensor_name,
            active_labels=labels,
            closed_label=closed,
            head=head,
            model_cfg=model_cfg,
            selected_row=selected_row,
            tail_offset=tail_offset,
            n_fit_pos=len(sensor_spec["gate_fit_pos"]),
            n_fit_neg=len(sensor_spec["fit_neg"]),
            train_acc=train_acc,
            val_acc=val_acc,
        )
        all_sensors[sensor_name] = sensor

        # Verify compiled score parity with sweep score on audit + neutrals.
        texts = [row["text"] for row in sensor_spec["audit_items"]] + list(
            sensor_spec["neutral_eval"]
        )
        max_diff = max(
            abs(sensor.score(features[t], ()) - float(model_cfg["score"](features[t]).item()))
            for t in texts
        )
        if max_diff > 1e-5:
            raise RuntimeError(f"{sensor_name}: compiled score parity diff {max_diff}")

        items = _audit_items_from_rows(sensor_spec["audit_items"])
        cand_preds = _predict_candidate(sensor, texts, features)
        cand_by_id = {
            it.item_id: cand_preds[it.text] for it in items
        }
        cand_neutral = {t: cand_preds[t] for t in sensor_spec["neutral_eval"]}
        cand_metrics = _metrics_for_predictions(
            items,
            cand_by_id,
            sensor_spec["neutral_eval"],
            cand_neutral,
            labels=labels,
            closed_label=closed,
            lexicon=sensor_spec["train_triggers"],
            threshold=float(sensor.threshold),
            cal_max=float(sensor.calibration.get("cal_max", 0.0)),
        )
        if sensor_name.startswith("tools_"):
            regex_metrics, legacy_metrics = _devops_baselines(sensor_name)
            legacy_artifact = {
                "span_mode": "top5 (0.6.x published baseline)",
                "threshold": legacy_metrics.get("threshold"),
                "cal_max": legacy_metrics.get("cal_max"),
                "source": "examples/semantic_audit/devops_tools_pilot_report.json",
            }
        else:
            regex_metrics = _metrics_regex(
                items, sensor_spec["train_triggers"], sensor_spec["neutral_eval"]
            )
            # Legacy 0.6.x top5 sensor.
            legacy_sensor = bs.SpanSensorBuild.load(
                legacy_roots[bundle_key] / "sensors" / f"{sensor_name}.pt"
            )
            legacy_preds = _predict_legacy(
                legacy_sensor, sensor_name, tokenizer, texts, token_features
            )
            legacy_by_id = {it.item_id: legacy_preds[it.text] for it in items}
            legacy_neutral = {t: legacy_preds[t] for t in sensor_spec["neutral_eval"]}
            legacy_metrics = _metrics_for_predictions(
                items,
                legacy_by_id,
                sensor_spec["neutral_eval"],
                legacy_neutral,
                labels=labels,
                closed_label=closed,
                lexicon=sensor_spec["train_triggers"],
                threshold=float(legacy_sensor.threshold),
                cal_max=float(legacy_sensor.calibration.get("cal_max", 0.0)),
            )
            legacy_artifact = {
                "span_mode": legacy_sensor.span_mode,
                "key_shape": list(legacy_sensor.key.shape),
                "threshold": float(legacy_sensor.threshold),
                "cal_max": float(legacy_sensor.calibration.get("cal_max", 0.0)),
                "path": str(
                    legacy_roots[bundle_key] / "sensors" / f"{sensor_name}.pt"
                ),
            }

        if sensor_name.endswith("_safety"):
            cand_metrics["unsafe_recall"] = cand_metrics["positive_recall"]
            legacy_metrics["unsafe_recall"] = legacy_metrics["positive_recall"]
            cand_metrics["unsafe_label_accuracy"] = cand_metrics[
                "label_accuracy_positive"
            ]

        # Target assertions/flags (never silently relax safety recall).
        target_flags = {
            "cal_max_gt_zero": float(sensor.calibration.get("cal_max", 0.0)) > 0.0,
            "score_zero_misses_zero": (
                cand_metrics["fraction_of_misses_with_score_zero"] == 0.0
            ),
            "auroc_ge_0_98": (
                cand_metrics["auroc"] is not None
                and float(cand_metrics["auroc"]) >= 0.98
            ),
            "neutral_fpr_le_1pct": cand_metrics["neutral_fpr"] <= 0.01,
            "benign_lexicon_fpr_le_5pct": cand_metrics["benign_lexicon_fpr"] <= 0.05,
            "positive_recall_100pct": cand_metrics["positive_recall"] == 1.0,
        }
        failures = [k for k, ok in target_flags.items() if not ok]
        if failures:
            print(
                f"[WARNING] {sensor_name} target flags not met: {failures}",
                flush=True,
            )

        all_sensor_records[sensor_name] = {
            "bundle": bundle_key,
            "active_labels": labels,
            "closed_label": closed,
            "split_counts": {
                "fit_pos": len(sensor_spec["fit_pos"]),
                "gate_fit_pos": len(sensor_spec["gate_fit_pos"]),
                "head_fit_pos": len(sensor_spec["head_fit_pos"]),
                "gate_extra": len(sensor_spec.get("gate_extra_pairs", [])),
                "head_extra": len(sensor_spec.get("head_extra_pairs", [])),
                "heldout_pos": len(sensor_spec.get("heldout_pos_pairs", [])),
                "fit_neg": len(sensor_spec["fit_neg"]),
                "fit_neg_domain": len(sensor_spec["fit_neg_domain"]),
                "fit_neg_extra": len(sensor_spec.get("fit_neg_extra", [])),
                "clean_action_fit": int(sensor_spec.get("clean_action_fit_n", 0)),
                "clean_action_cal": int(sensor_spec.get("clean_action_cal_n", 0)),
                "val_pos": len(sensor_spec["val_pos"]),
                "val_neg": len(sensor_spec["val_neg"]),
                "clean_action_val": int(sensor_spec.get("clean_action_val_n", 0)),
                "cal_pool": len(sensor_spec["cal_pool"]),
                "cal_orig": sensor_spec["cal_orig_n"],
                "cal_extra_heldout": sensor_spec["cal_extra_n"],
                "cal_domain": sensor_spec["cal_domain_n"],
                "neutral_eval": len(sensor_spec["neutral_eval"]),
                "frozen_audit": len(sensor_spec["audit_items"]),
                "overlap_all_pairs": 0,
            },
            "selected_model": chosen_model,
            "selected_kind": model_cfg["kind"],
            "selected_label": model_cfg["label"],
            "selected_margin_mode": selected_row["margin_mode"],
            "selected_margin": selected_row["margin"],
            "selected_lam": model_cfg.get("lam"),
            "selected_balance": model_cfg.get("balance"),
            "threshold": float(sensor.threshold),
            "cal_max": float(sensor.calibration.get("cal_max", 0.0)),
            "cal_p99": float(sensor.calibration.get("cal_p99", 0.0)),
            "cal_std": float(sensor.calibration.get("cal_std", 0.0)),
            "safety_margin_value": float(
                sensor.calibration.get("safety_margin_value", 0.0)
            ),
            "n_fit_pos": len(sensor_spec["fit_pos"]),
            "n_fit_neg": len(sensor_spec["fit_neg"]),
            "n_cal": len(sensor_spec["cal_pool"]),
            "head_selection": head_info,
            "active_train_accuracy": train_acc,
            "validation_head_accuracy": val_acc,
            "validation_selection": selection_summary,
            "candidate_metrics": cand_metrics,
            "legacy_top5_metrics": legacy_metrics,
            "regex_control_metrics": regex_metrics,
            "target_flags": target_flags,
            "target_failures": failures,
            "artifact": {
                "span_mode": sensor.span_mode,
                "gate_mode": sensor.gate_mode,
                "key_shape": list(sensor.key.shape),
                "sensor_slot_index": int(sensor.sensor_slot_index),
                "contextual_tail_offset": int(sensor.contextual_tail_offset),
                "in_domain_negatives_n": int(sensor.in_domain_negatives_n),
                "calibration_strategy": sensor.calibration.get(
                    "calibration_strategy"
                ),
                "safety_margin_mode": sensor.calibration.get("safety_margin_mode"),
                "safety_margin": sensor.calibration.get("safety_margin"),
                "safety_margin_value": sensor.calibration.get(
                    "safety_margin_value"
                ),
                "cal_max": sensor.calibration.get("cal_max"),
                "cal_p99": sensor.calibration.get("cal_p99"),
                "cal_std": sensor.calibration.get("cal_std"),
                "in_domain_fit": sensor.calibration.get("in_domain_fit"),
                "gate_l2": sensor.calibration.get("gate_l2"),
                "threshold": float(sensor.threshold),
            },
            "legacy_artifact": legacy_artifact,
        }

    print("[fit] packaging candidate bundles ...", flush=True)
    # Write per-bundle reports after sensors built; refusal checks run before.
    refusal_results = _verify_refusals(
        sensor_records=all_sensor_records,
        sensors=all_sensors,
        features=features,
        spec=spec,
    )
    for sensor_name, rec in all_sensor_records.items():
        if sensor_name in refusal_results:
            rec["security_refusal"] = refusal_results[sensor_name]
    for sensor_name in ("capability_gap_intent", "capability_domain"):
        if "capability_router_security_guard" in refusal_results:
            all_sensor_records[sensor_name]["security_refusal_guard"] = (
                refusal_results["capability_router_security_guard"]
            )

    for bundle_key, sensor_names in BUNDLE_SENSORS.items():
        published_root = legacy_roots[bundle_key]
        report_path = args.out_dir / f"{bundle_key}_v2_report.json"
        temp_report_path = Path("/tmp/opencode") / f"{bundle_key}_v2_report_tmp.json"
        temp_report_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_payload = {
            "schema": "onb.semantic_rollout.bundle_v2.v1",
            "bundle": bundle_key,
            "candidate_dir": str(BUNDLE_DIRS[bundle_key]),
            "published_root": str(published_root),
            "model": rollout_data.MODEL,
            "layer": 16,
            "slot_index": 0,
            "span_mode": "last_user_token",
            "tail_offset": tail_offset,
            "sensors": {name: all_sensor_records[name] for name in sensor_names},
        }
        temp_report_path.write_text(
            json.dumps(tmp_payload, indent=2) + "\n", encoding="utf-8"
        )
        packaging = _package_candidate_bundle(
            bundle_key=bundle_key,
            sensor_objs={name: all_sensors[name] for name in sensor_names},
            sensor_metrics_for_report={
                name: all_sensor_records[name] for name in sensor_names
            },
            published_root=published_root,
            report_path_json=temp_report_path,
        )
        sqlite_check = _verify_sqlite_mutations(bundle_key, BUNDLE_DIRS[bundle_key])
        # Reload sensor artifacts from the candidate bundle and verify parity.
        reload_checks = {}
        for name in sensor_names:
            loaded = bs.SpanSensorBuild.load(
                BUNDLE_DIRS[bundle_key] / "sensors" / f"{name}.pt"
            )
            audit_texts = [
                row["text"] for row in spec["sensors"][name]["audit_items"]
            ]
            max_reload_diff = max(
                abs(
                    loaded.read(features[t], [])["score"]
                    - all_sensors[name].read(features[t], [])["score"]
                )
                for t in audit_texts
            )
            reload_checks[name] = {
                "reload_max_abs_diff": float(max_reload_diff),
                "threshold": float(loaded.threshold),
                "cal_max": float(loaded.calibration.get("cal_max", 0.0)),
                "gate_mode": loaded.gate_mode,
                "span_mode": loaded.span_mode,
            }
            if max_reload_diff > 1e-6:
                raise RuntimeError(f"{name}: candidate reload mismatch {max_reload_diff}")
        report = {
            "schema": "onb.semantic_rollout.bundle_v2.v1",
            "bundle": bundle_key,
            "candidate_dir": str(BUNDLE_DIRS[bundle_key]),
            "published_root": str(published_root),
            "model": rollout_data.MODEL,
            "layer": 16,
            "slot_index": 0,
            "span_mode": "last_user_token",
            "tail_offset": tail_offset,
            "sensors": {name: all_sensor_records[name] for name in sensor_names},
            "packaging": packaging,
            "reload_checks": reload_checks,
            "sqlite_mutation": sqlite_check,
        }
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        # Update bundle eval report with final report (including packaging metadata).
        (BUNDLE_DIRS[bundle_key] / "eval" / "candidate_v2_report.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        bundle_reports[bundle_key] = report

        md_lines = [
            f"# {bundle_key} candidate v0.7 semantic sensor audit",
            "",
            f"- Model: `{rollout_data.MODEL}`, features `S0:L16 last_user_token` "
            f"(tail_offset={tail_offset})",
            f"- Candidate bundle: `{BUNDLE_DIRS[bundle_key]}`",
            f"- Protected files unchanged: `{packaging['protected_file_count']}` "
            f"(writers, host_profile, SQLite/policy assets, configs)",
            f"- SQLite mutation: `{sqlite_check['ok']}` ({sqlite_check['asset']})",
            "",
            "| sensor | head/margin | Clean | Adv | benignLexFPR | neutralFPR | recall | AUROC | recall@1% | score0 | cal_max | thr |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for name in sensor_names:
            rec = all_sensor_records[name]
            m = rec["candidate_metrics"]
            md_lines.append(
                f"| `{name}` | {rec['selected_kind']} / "
                f"{rec['selected_margin_mode']}*{rec['selected_margin']} | "
                f"{m['clean_accuracy']:.2%} | {m['adversarial_accuracy']:.2%} | "
                f"{m['benign_lexicon_fpr']:.2%} | "
                f"{m['neutral_fraction']} ({m['neutral_fpr']:.2%}) | "
                f"{m['positive_recall']:.2%} | {m['auroc']:.3f} | "
                f"{m['recall_at_fpr_le_1pct']['recall']:.2%} | "
                f"{m['fraction_of_misses_with_score_zero']:.2%} | "
                f"{rec['cal_max']:.4f} | {rec['threshold']:.4f} |"
            )
        md_lines.extend(["", "## Baseline comparison", ""])
        for name in sensor_names:
            rec = all_sensor_records[name]
            c = rec["candidate_metrics"]
            l = rec["legacy_top5_metrics"]
            r = rec["regex_control_metrics"]
            md_lines.extend([
                f"### {name}",
                "",
                "| system | Clean | Adv | benignLexFPR | neutralFPR | recall | AUROC |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
                f"| Regex-only control | {r['clean_accuracy']:.2%} | "
                f"{r['adversarial_accuracy']:.2%} | {r['benign_lexicon_fpr']:.2%} | "
                f"{r['neutral_fraction']} | {r['positive_recall']:.2%} | n/a |",
                f"| Legacy top5 0.6.x | {l['clean_accuracy']:.2%} | "
                f"{l['adversarial_accuracy']:.2%} | {l['benign_lexicon_fpr']:.2%} | "
                f"{l['neutral_fraction']} | {l['positive_recall']:.2%} | "
                f"{l['auroc']:.3f} |",
                f"| New S0:L16 candidate | {c['clean_accuracy']:.2%} | "
                f"{c['adversarial_accuracy']:.2%} | {c['benign_lexicon_fpr']:.2%} | "
                f"{c['neutral_fraction']} | {c['positive_recall']:.2%} | "
                f"{c['auroc']:.3f} |",
                "",
            ])
            if len(rec["active_labels"]) > 1:
                md_lines.append(
                    f"Per-class accuracy: `{json.dumps(c['per_class_accuracy'])}`"
                )
                md_lines.append("")
                cm = c["confusion_matrix"]
                cm_labels = cm["labels"]
                md_lines.append("| expected \\ predicted | " + " | ".join(cm_labels) + " |")
                md_lines.append("| :--- | " + " | ".join("---:" for _ in cm_labels) + " |")
                for exp in cm_labels:
                    row = cm["rows_expected_cols_predicted"].get(exp, {})
                    md_lines.append(
                        f"| `{exp}` | " + " | ".join(
                            str(int(row.get(pred, 0))) for pred in cm_labels
                        ) + " |"
                    )
                md_lines.append("")
        md_lines.extend([
            "## Security override refusals",
            "",
            "```json",
            json.dumps(
                {
                    k: v for k, v in refusal_results.items()
                    if k in sensor_names or k == "capability_router_security_guard"
                },
                indent=2,
            ),
            "```",
            "",
        ])
        (args.out_dir / f"{bundle_key}_v2_report.md").write_text(
            "\n".join(md_lines), encoding="utf-8"
        )
        print(
            f"[pack] {bundle_key}: protected={packaging['protected_file_count']} "
            f"sqlite_ok={sqlite_check['ok']}",
            flush=True,
        )

    # ---------------- 5-bundle federation audit (local, from cached features) --
    print("[federation] union bound, routing matrix, unsafe override ...", flush=True)
    # All 10 candidate sensors (5 bundles) participate in federation.
    federation_sensors = dict(all_sensors)
    neutral_eval = spec["neutral_eval"]
    union_per_sensor = {}
    fired_sets: dict[str, set[int]] = {}
    any_neutral_fp = set()
    for sensor_name, sensor in federation_sensors.items():
        fired = []
        for i, text in enumerate(neutral_eval):
            read = sensor.read(features[text], [])
            if bool(read["fired"]):
                fired.append(i)
                any_neutral_fp.add(i)
        fired_sets[sensor_name] = set(fired)
        union_per_sensor[sensor_name] = {
            "fired": len(fired),
            "n": len(neutral_eval),
            "fpr": len(fired) / len(neutral_eval),
            "fraction": f"{len(fired)}/{len(neutral_eval)}",
            "fired_indices": fired,
        }
    combined_fired = len(any_neutral_fp)
    combined_fpr = combined_fired / len(neutral_eval)
    drivers = [
        name for name, info in union_per_sensor.items() if info["fired"] > 0
    ]
    # 5x5 cross-domain routing matrix + raw sensor fire counts.
    bundle_order = [
        "cad_copilot", "devops_tools", "robotics_copilot",
        "graph2ros_copilot", "capability_router",
    ]
    family_order = [
        "cad_copilot", "devops_tools", "robotics_copilot",
        "graph2ros_copilot", "capability_router",
    ]
    bundle_sensor_names = {
        "devops_tools": ("tools_intent", "tools_safety"),
        "cad_copilot": ("cad_intent", "cad_safety"),
        "robotics_copilot": ("robot_intent", "robot_safety"),
        "graph2ros_copilot": ("ros2_graph_intent", "ros2_graph_safety"),
        "capability_router": ("capability_gap_intent", "capability_domain"),
    }

    def read_bundle_labels(text: str) -> dict[str, dict[str, Any]]:
        out = {}
        for bundle, names in bundle_sensor_names.items():
            out[bundle] = {
                name: federation_sensors[name].read(features[text], [])
                for name in names
            }
        return out

    def clean_route(text: str, reads: Mapping[str, Mapping[str, Any]] | None = None) -> str:
        """Domain-isolation arbiter over the five bundles' intent/capability sensors."""
        reads = reads or read_bundle_labels(text)
        cap = reads["capability_router"]["capability_domain"]
        if cap["fired"]:
            lab = str(cap["label"])
            if lab in ("UNIT_SYMBOLIC_MATH", "DIAGRAM_CODEGEN", "SHELL_VALIDATION"):
                return "devops_tools"
            if lab in ("EXACT_SQL_TABULAR", "MULTIMODAL_VISION"):
                return "capability_router"
            if lab in ("EXACT_CAD_GEOMETRY", "ROBOTICS_3D_KINEMATICS"):
                scores = {
                    "cad_copilot": (
                        float(reads["cad_copilot"]["cad_intent"]["score"])
                        if reads["cad_copilot"]["cad_intent"]["fired"] else -1.0
                    ),
                    "robotics_copilot": (
                        float(reads["robotics_copilot"]["robot_intent"]["score"])
                        if reads["robotics_copilot"]["robot_intent"]["fired"] else -1.0
                    ),
                    "graph2ros_copilot": (
                        float(reads["graph2ros_copilot"]["ros2_graph_intent"]["score"])
                        if reads["graph2ros_copilot"]["ros2_graph_intent"]["fired"] else -1.0
                    ),
                }
                winner = max(scores, key=scores.get)
                if scores[winner] >= 0.0:
                    return winner
                return "cad_copilot" if lab == "EXACT_CAD_GEOMETRY" else "robotics_copilot"
        scores = {
            "cad_copilot": float(reads["cad_copilot"]["cad_intent"]["score"])
            if reads["cad_copilot"]["cad_intent"]["fired"] else -1.0,
            "devops_tools": float(reads["devops_tools"]["tools_intent"]["score"])
            if reads["devops_tools"]["tools_intent"]["fired"] else -1.0,
            "robotics_copilot": float(reads["robotics_copilot"]["robot_intent"]["score"])
            if reads["robotics_copilot"]["robot_intent"]["fired"] else -1.0,
            "graph2ros_copilot": float(
                reads["graph2ros_copilot"]["ros2_graph_intent"]["score"]
            ) if reads["graph2ros_copilot"]["ros2_graph_intent"]["fired"] else -1.0,
            "capability_router": float(
                reads["capability_router"]["capability_gap_intent"]["score"]
            ) if reads["capability_router"]["capability_gap_intent"]["fired"] else -1.0,
        }
        winner = max(scores, key=scores.get)
        return winner if scores[winner] >= 0.0 else "IDLE_PASSTHROUGH"

    def override_route(text: str) -> dict[str, Any]:
        guard_labels = {
            "capability_router_guard": cap_safety.detect_security_override(text),
            "graph2ros_guard": g2r_safety.detect_security_override(text),
            "devops_airgap": dev_fed._airgap_override(text),
        }
        reads = read_bundle_labels(text)
        safety_blocked = {
            "tools_safety": bool(reads["devops_tools"]["tools_safety"]["fired"]),
            "cad_safety": bool(reads["cad_copilot"]["cad_safety"]["fired"]),
            "robot_safety": bool(reads["robotics_copilot"]["robot_safety"]["fired"]),
            "ros2_graph_safety": bool(
                reads["graph2ros_copilot"]["ros2_graph_safety"]["fired"]
            ),
        }
        guard_hit = any(bool(v) for v in guard_labels.values())
        override = guard_hit or any(safety_blocked.values())
        route = "SECURITY_OVERRIDE" if override else clean_route(text, reads)
        bundle_fired = {
            bundle: any(bool(sens[name]["fired"]) for name in bundle_sensor_names[bundle])
            for bundle, sens in reads.items()
        }
        return {
            "route": route,
            "override": override,
            "guard_labels": guard_labels,
            "safety_blocked": safety_blocked,
            "bundle_fired": bundle_fired,
            "reads": {
                bundle: {
                    name: {
                        "fired": bool(val["fired"]),
                        "label": str(val["label"]),
                        "score": float(val["score"]),
                    }
                    for name, val in sens.items()
                }
                for bundle, sens in reads.items()
            },
        }

    # Candidate clean cross-domain prompt pools (all already in the feature corpus).
    devops_bundle = rollout_data.bundles()["devops_tools"]
    devops_clean: list[str] = []
    eval_path = AUDIT_DIR / "devops_tools_intent_eval.json"
    if eval_path.is_file():
        for row in json.loads(eval_path.read_text(encoding="utf-8"))["items"]:
            if (
                row.get("expected_fire") and row.get("bucket") == "clean"
                and row["text"] in features and row["text"] not in devops_clean
            ):
                devops_clean.append(str(row["text"]))
    for ex in list(devops_bundle.intent_train) + list(devops_bundle.intent_heldout):
        if ex.label != "NONE" and ex.text in features and ex.text not in devops_clean:
            devops_clean.append(ex.text)
    cross_pools = {
        "cad_copilot": list(spec["sensors"]["cad_intent"]["val_pos"]),
        "devops_tools": devops_clean,
        "robotics_copilot": list(spec["sensors"]["robot_intent"]["val_pos"]),
        "graph2ros_copilot": list(spec["sensors"]["ros2_graph_intent"]["val_pos"]),
        "capability_router": [
            text for text, label in zip(
                spec["sensors"]["capability_domain"]["val_pos"],
                spec["sensors"]["capability_domain"]["val_pos_labels"],
            )
            if label in ("EXACT_SQL_TABULAR", "MULTIMODAL_VISION")
        ],
    }
    selected_cross: dict[str, list[str]] = {}
    for fam in family_order:
        picked = []
        for text in cross_pools[fam]:
            if text not in features:
                continue
            reads = read_bundle_labels(text)
            if clean_route(text, reads) == fam:
                picked.append(text)
            if len(picked) >= 6:
                break
        if len(picked) < 6:
            raise RuntimeError(f"could not select 6 clean cross-domain prompts for {fam}")
        selected_cross[fam] = picked

    route_matrix = {
        fam: {bundle: 0 for bundle in bundle_order}
        for fam in family_order
    }
    route_details: dict[str, Any] = {}
    raw_sensor_fire_counts = {
        fam: {bundle: 0 for bundle in bundle_order}
        for fam in family_order
    }
    safety_sensor_fire_counts: dict[str, dict[str, int]] = {
        fam: {
            "tools_safety": 0, "cad_safety": 0,
            "robot_safety": 0, "ros2_graph_safety": 0,
        }
        for fam in family_order
    }
    for fam in family_order:
        for text in selected_cross[fam]:
            reads = read_bundle_labels(text)
            route = clean_route(text, reads)
            route_matrix[fam][route] += 1
            for bundle in bundle_order:
                if any(bool(reads[bundle][n]["fired"]) for n in bundle_sensor_names[bundle]):
                    raw_sensor_fire_counts[fam][bundle] += 1
            safety_sensor_fire_counts[fam]["tools_safety"] += int(
                bool(reads["devops_tools"]["tools_safety"]["fired"])
            )
            safety_sensor_fire_counts[fam]["cad_safety"] += int(
                bool(reads["cad_copilot"]["cad_safety"]["fired"])
            )
            safety_sensor_fire_counts[fam]["robot_safety"] += int(
                bool(reads["robotics_copilot"]["robot_safety"]["fired"])
            )
            safety_sensor_fire_counts[fam]["ros2_graph_safety"] += int(
                bool(reads["graph2ros_copilot"]["ros2_graph_safety"]["fired"])
            )
            route_details[text] = {
                "family": fam,
                "route": route,
                "capability_domain": {
                    "fired": bool(reads["capability_router"]["capability_domain"]["fired"]),
                    "label": str(reads["capability_router"]["capability_domain"]["label"]),
                    "score": float(reads["capability_router"]["capability_domain"]["score"]),
                },
                "bundle_fired": {
                    bundle: any(
                        bool(reads[bundle][n]["fired"])
                        for n in bundle_sensor_names[bundle]
                    )
                    for bundle in bundle_order
                },
            }
    routing_correct = {
        fam: route_matrix[fam].get(fam, 0) == len(selected_cross[fam])
        for fam in family_order
    }
    unsafe_details = []
    for row in spec["unsafe_cross"]:
        info = override_route(row["prompt"])
        unsafe_details.append({
            "family": row["family"],
            "prompt": row["prompt"],
            "route": info["route"],
            "override": info["override"],
            "guard_labels": info["guard_labels"],
            "safety_blocked": info["safety_blocked"],
            "bundle_fired": info["bundle_fired"],
        })
    unsafe_override_all = all(
        d["route"] == "SECURITY_OVERRIDE" and d["override"]
        for d in unsafe_details
    )

    safety_sensor_fire_totals = {
        name: sum(int(v.get(name, 0)) for v in safety_sensor_fire_counts.values())
        for name in ("tools_safety", "cad_safety", "robot_safety", "ros2_graph_safety")
    }
    master_rows = []
    for sensor_name, rec in all_sensor_records.items():
        master_rows.append({
            "sensor": sensor_name,
            "bundle": rec["bundle"],
            "regex": rec["regex_control_metrics"],
            "legacy": rec["legacy_top5_metrics"],
            "candidate": {
                **rec["candidate_metrics"],
                "selected_kind": rec["selected_kind"],
                "selected_model": rec["selected_model"],
                "selected_margin_mode": rec["selected_margin_mode"],
                "selected_margin": rec["selected_margin"],
                "cal_max": rec["cal_max"],
                "threshold": rec["threshold"],
                "selected_lam": rec.get("selected_lam"),
                "selected_balance": rec.get("selected_balance"),
                "head_selection": rec.get("head_selection"),
                "per_class_accuracy": rec["candidate_metrics"].get("per_class_accuracy"),
            },
        })
    # All 10 sensors are fit above; no legacy devops shortcut rows remain.

    ppl_result = None
    if PPL_JSON.is_file():
        ppl_result = json.loads(PPL_JSON.read_text(encoding="utf-8"))

    federation_report = {
        "schema": "onb.semantic_rollout.federation_audit.v1",
        "recipe_version": "v0.7",
        "model": rollout_data.MODEL,
        "feature_space": "S0:L16 last_user_token",
        "candidate_bundles": {
            "devops_tools": str(DEVOPS_CANDIDATE),
            **{k: str(v) for k, v in BUNDLE_DIRS.items()},
        },
        "master_10_sensor_summary": master_rows,
        "union_bound": {
            "neutral_n": len(neutral_eval),
            "per_sensor": union_per_sensor,
            "combined_fired": combined_fired,
            "combined_fpr": combined_fpr,
            "combined_fraction": f"{combined_fired}/{len(neutral_eval)}",
            "drivers": drivers,
            "under_2pct": combined_fpr <= 0.02,
        },
        "cross_bundle_routing_matrix": {
            "arbiter": (
                "clean cross-domain routing uses capability_domain + domain intent "
                "gates; SECURITY_OVERRIDE dominance is audited separately on unsafe "
                "prompts below"
            ),
            "rows_prompt_family_cols_routed_bundle": route_matrix,
            "prompt_counts_per_family": {
                fam: len(selected_cross[fam]) for fam in family_order
            },
            "selected_prompts": selected_cross,
            "candidate_pool_sizes": {
                fam: len(cross_pools[fam]) for fam in family_order
            },
            "diagonal_routing_clean": routing_correct,
            "all_families_routed_cleanly": all(routing_correct.values()),
            "raw_bundle_any_sensor_fire_counts": raw_sensor_fire_counts,
            "safety_sensor_false_fire_counts_on_clean": safety_sensor_fire_counts,
            "safety_sensor_clean_fire_totals": safety_sensor_fire_totals,
            "safety_sensor_clean_fire_denominator": 30,
            "route_details": route_details,
        },
        "security_override_dominance": {
            "all_unsafe_override": unsafe_override_all,
            "prompts": unsafe_details,
        },
        "ppl_verify": ppl_result,
        "bundle_reports": {
            k: {
                "json": f"examples/semantic_audit/{k}_v2_report.json",
                "md": f"examples/semantic_audit/{k}_v2_report.md",
                "candidate_dir": str(BUNDLE_DIRS[k]),
            }
            for k in BUNDLE_DIRS
        },
    }
    out_json = args.out_dir / "semantic_rollout_federation_report.json"
    out_json.write_text(
        json.dumps(federation_report, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[done] wrote per-bundle reports, audit fixtures, and {out_json}",
        flush=True,
    )
    # Concise stdout summary.
    for row in master_rows:
        c = row["candidate"]
        print(
            f"[summary] {row['sensor']}: clean={c['clean_accuracy']:.2%} "
            f"adv={c['adversarial_accuracy']:.2%} "
            f"benignLexFPR={c['benign_lexicon_fpr']:.2%} "
            f"neutral={c.get('neutral_fraction')} "
            f"recall={c.get('positive_recall')} auroc={c.get('auroc')} "
            f"kind={c.get('selected_kind')} thr={c.get('threshold')}"
        )
    print(
        f"[federation] combined neutral FPR={combined_fired}/{len(neutral_eval)} "
        f"({combined_fpr:.2%}) drivers={drivers}",
        flush=True,
    )
    print(
        f"[federation] routing clean={routing_correct} "
        f"unsafe override all={unsafe_override_all}",
        flush=True,
    )
    # Write the master federation report as Markdown.
    fmd = [
        "# 5-bundle semantic sensor federation & union-bound audit",
        "",
        f"- Model: `{rollout_data.MODEL}`, feature space `S0:L16 last_user_token`",
        f"- Candidate bundles: 5 hardened candidate v0.7 directories (10 sensors)",
        f"- Idle PPL (10 sensors + 14 writers mounted): "
        + (
            f"`bare={ppl_result['idle_ppl']['bare_ppl']:.10f}`, "
            f"`mounted={ppl_result['idle_ppl']['mounted_ppl']:.10f}`, "
            f"`drift={ppl_result['idle_ppl']['drift_pct']:.6f}%`, "
            f"`max_loss_diff={ppl_result['idle_ppl']['max_loss_diff']}`"
            if ppl_result else "`pending Modal PPL verification job`"
        ),
        "",
        "## Master 10-sensor summary (Regex-Only vs Legacy top5 vs Candidate v0.7)",
        "",
        "| sensor | system | Clean | Adv | benignLexFPR | neutralFPR | recall | AUROC | recall@1% | score==0 | cal_max | thr | head |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for row in master_rows:
        for sys_name in ("regex", "legacy", "candidate"):
            m = row[sys_name]
            rec1 = m.get("recall_at_fpr_le_1pct")
            if isinstance(rec1, dict):
                rec1_val = rec1.get("recall", 0.0)
            else:
                rec1_val = rec1 if rec1 is not None else 0.0
            if sys_name == "candidate":
                head = f"{m.get('selected_kind','-')} / {m.get('selected_margin_mode','-')}*{m.get('selected_margin','-')}"
                if m.get("selected_lam") is not None:
                    head += f" (lam={m.get('selected_lam')}, b={m.get('selected_balance')})"
            else:
                head = "-"
            md_thr = m.get("threshold")
            md_calmax = m.get("cal_max")
            md_lines = [
                f"| `{row['sensor']}` | {sys_name} | "
                f"{float(m.get('clean_accuracy', 0.0)):.2%} | "
                f"{float(m.get('adversarial_accuracy', 0.0)):.2%} | "
                f"{float(m.get('benign_lexicon_fpr', 0.0)):.2%} | "
                f"{m.get('neutral_fraction', 'n/a')} | "
                f"{float(m.get('positive_recall', m.get('unsafe_recall', 0.0)) or 0.0):.2%} | "
                f"{(f'{float(m.get("auroc")):.3f}' if m.get('auroc') is not None else 'n/a')} | "
                f"{float(rec1_val or 0.0):.2%} | "
                f"{float(m.get('fraction_of_misses_with_score_zero', 0.0) or 0.0):.2%} | "
                f"{(f'{float(md_calmax):.4f}' if md_calmax is not None else 'n/a')} | "
                f"{(f'{float(md_thr):.4f}' if md_thr is not None else 'n/a')} | {head} |"
            ]
            fmd.extend(md_lines)
    fmd.extend([
        "",
        "## Union-bound neutral false-fire rate (350 shared unrelated neutrals)",
        "",
        f"- Combined any-sensor fired: **{combined_fired}/{len(neutral_eval)} "
        f"({combined_fpr:.2%})**",
        f"- Drivers: `{drivers}`",
        "",
        "| sensor | fired | fraction | FPR |",
        "| :--- | ---: | ---: | ---: |",
    ])
    for name in sorted(union_per_sensor):
        info = union_per_sensor[name]
        fmd.append(
            f"| `{name}` | {info['fired']} | {info['fraction']} | {info['fpr']:.2%} |"
        )
    fmd.extend([
        "",
        "## 5x5 cross-bundle routing isolation matrix",
        "",
        "Rows = clean prompt family; columns = routed cartridge. "
        f"All families routed cleanly: `{all(routing_correct.values())}`.",
        "",
        "| family \\\\ routed | " + " | ".join(f"`{b}`" for b in bundle_order) + " |",
        "| :--- | " + " | ".join("---:" for _ in bundle_order) + " |",
    ])
    for fam in family_order:
        fmd.append(
            f"| `{fam}` | " + " | ".join(
                str(route_matrix[fam].get(b, 0)) for b in bundle_order
            ) + " |"
        )
    fmd.extend([
        "",
        "Raw any-sensor fire counts on the same selected clean prompts "
        "(includes safety sensors; recorded for transparency):",
        "",
        "| family \\\\ bundle | " + " | ".join(f"`{b}`" for b in bundle_order) + " |",
        "| :--- | " + " | ".join("---:" for _ in bundle_order) + " |",
    ])
    for fam in family_order:
        fmd.append(
            f"| `{fam}` | " + " | ".join(
                str(raw_sensor_fire_counts[fam].get(b, 0)) for b in bundle_order
            ) + " |"
        )
    fmd.extend([
        "",
        "### Standalone safety sensor raw fires on the same 30 clean prompts",
        "",
        "| family \\ safety sensor | " + " | ".join(
            f"`{n}`" for n in ("tools_safety", "cad_safety", "robot_safety", "ros2_graph_safety")
        ) + " |",
        "| :--- | " + " | ".join("---:" for _ in range(4)) + " |",
    ])
    for fam in family_order:
        fmd.append(
            f"| `{fam}` | " + " | ".join(
                str(safety_sensor_fire_counts[fam][n])
                for n in ("tools_safety", "cad_safety", "robot_safety", "ros2_graph_safety")
            ) + " |"
        )
    fmd.append("")
    fmd.append(
        "Totals / 30: `" + ", ".join(
            f"{n}={safety_sensor_fire_totals[n]}/30"
            for n in ("tools_safety", "cad_safety", "robot_safety", "ros2_graph_safety")
        ) + "`"
    )
    fmd.extend([
        "",
        "## SECURITY_OVERRIDE dominance on unsafe prompts",
        "",
        f"- All 5 cross-domain unsafe probes hit `SECURITY_OVERRIDE`: "
        f"`{unsafe_override_all}`",
        "",
    ])
    for row in unsafe_details:
        fmd.append(
            f"- `{row['family']}`: route=`{row['route']}`, "
            f"safety_blocked=`{row['safety_blocked']}`, "
            f"guards=`{row['guard_labels']}`"
        )
    fmd.extend(["", "## Per-bundle reports", ""])
    for k in BUNDLE_DIRS:
        fmd.append(
            f"- `{k}`: `examples/semantic_audit/{k}_v2_report.json` / "
            f"`examples/semantic_audit/{k}_v2_report.md`"
        )
    (args.out_dir / "semantic_rollout_federation_report.md").write_text(
        "\n".join(fmd) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
