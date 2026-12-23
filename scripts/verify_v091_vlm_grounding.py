#!/usr/bin/env python3
"""v0.9.1 VLM 3D grounding tail-outlier verification (Qwen3-VL-2B, T4 fp16).

All strategy / prompt / crop-geometry choices and optional sanity-gate
thresholds are selected **only on the disjoint ``cal`` split**, then frozen
``eval`` is evaluated once.  Raw front-surface metric-depth error remains the
primary apples-to-apples metric; an optional surface-offset-adjusted centroid
heuristic is reported separately.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from onb.vlm_depth import (  # noqa: E402
    GROUNDING_GROUNDED,
    GROUNDING_UNCERTAIN,
    PixelToWorldCamera,
    adaptive_crop_window,
    bbox_center_px,
    bbox_surface_offset_m,
    box_area_fraction,
    box_depth_contrast_m,
    clamp_bbox_pixels,
    color_hint_from_phrase,
    evaluate_grounding_sanity_gate,
    inner_box_median_depth,
    load_dataset_manifest,
    point_in_box,
    sample_metric_depth,
    split_rows,
    target_color_mask,
)
from scripts.verify_v090_vlm import (  # noqa: E402
    DEFAULT_DATASET,
    DEFAULT_MANIFEST,
    LICENSE,
    MODEL,
    OBJECT_PHRASES,
    _generate_text,
    _load_vlm,
    _percentile,
    _prepare,
    test_a_visual_safety,
    test_c_text_idle,
)
from scripts.verify_v090_vlm_hardening import parse_bbox_output  # noqa: E402

DEFAULT_OUT = REPO_ROOT / "examples" / "semantic_audit" / "v091_vlm_grounding_v2.json"
V090_HARDENING_ARTIFACT = (
    REPO_ROOT / "examples" / "semantic_audit" / "v090_vlm_grounding_hardening.json"
)
OUTLIER_CM = 15.0

# Principled, object-color-agnostic strategies.  Each is evaluated on cal only.
STRATEGIES: dict[str, dict[str, Any]] = {
    "bbox_1000_crop": {
        "stage1_upscale": None,
        "disambiguated": False,
        "margin_factor": 2.0,
        "min_half_frac": None,  # fixed 24 px (v0.9.0 baseline)
    },
    "bbox_1000_crop_wide": {
        "stage1_upscale": None,
        "disambiguated": False,
        "margin_factor": 3.0,
        "min_half_frac": 0.30,  # >= 30% of min image dimension
    },
    "bbox_448_crop": {
        "stage1_upscale": 448,
        "disambiguated": False,
        "margin_factor": 2.0,
        "min_half_frac": None,
    },
    "disambig_crop": {
        "stage1_upscale": None,
        "disambiguated": True,
        "margin_factor": 2.0,
        "min_half_frac": None,
    },
    "bbox_448_crop_wide": {
        "stage1_upscale": 448,
        "disambiguated": False,
        "margin_factor": 3.0,
        "min_half_frac": 0.30,
    },
}


def _stats(values: Sequence[float]) -> dict[str, Any]:
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not vals:
        return {"n": 0, "mean": 0.0, "median": 0.0, "p95": 0.0, "max": 0.0}
    return {
        "n": len(vals),
        "mean": float(statistics.fmean(vals)),
        "median": float(statistics.median(vals)),
        "p95": float(_percentile(vals, 0.95)),
        "max": float(max(vals)),
    }


def _error_buckets(errors: Sequence[float]) -> dict[str, int]:
    vals = [float(e) for e in errors]
    return {
        "lt_10cm": sum(1 for e in vals if e < 10.0),
        "10_to_25cm": sum(1 for e in vals if 10.0 <= e <= 25.0),
        "gt_25cm": sum(1 for e in vals if e > 25.0),
        "gt_15cm": sum(1 for e in vals if e > OUTLIER_CM),
    }


def bbox_prompt(phrase: str, *, zoomed: bool = False, disambiguated: bool = False) -> str:
    target = "in this zoomed crop of the scene" if zoomed else "in the image"
    if disambiguated:
        return (
            f"Locate the small {phrase} resting on the tabletop {target}. "
            "Do not pick large trays, bins, frames, walls, shadows, or robot arm parts. "
            "Return only compact JSON: {\"bbox\": [x1, y1, x2, y2]} where the four "
            "integers are relative coordinates in [0, 1000] (0 = left/top, "
            "1000 = right/bottom)."
        )
    return (
        f"Locate the {phrase} {target}. Return only compact JSON: "
        "{\"bbox\": [x1, y1, x2, y2]} where the four integers are relative "
        "coordinates in [0, 1000] (0 = left/top, 1000 = right/bottom)."
    )


def _run_grounding_scene(
    processor: Any,
    model: Any,
    row: Mapping[str, Any],
    dataset_root: Path,
    *,
    device: str,
    strategy: str,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    from PIL import Image

    image = Image.open(dataset_root / str(row["image"])).convert("RGB")
    w, h = int(row["camera"]["width"]), int(row["camera"]["height"])
    obj = str(row["target_object"])
    phrase = OBJECT_PHRASES.get(obj, obj.replace("_", " "))
    color_hint = color_hint_from_phrase(phrase)
    gt = np.asarray(row["target_centroid_world"], dtype=float)
    gt_u, gt_v = float(row["ground_truth_uv_px"][0]), float(row["ground_truth_uv_px"][1])

    t_total0 = time.perf_counter()
    stage1_image = image
    if config.get("stage1_upscale"):
        size = int(config["stage1_upscale"])
        stage1_image = image.resize((size, size), Image.Resampling.LANCZOS)
    inputs = _prepare(
        processor,
        bbox_prompt(phrase, zoomed=False, disambiguated=bool(config.get("disambiguated"))),
        stage1_image,
        device,
        model.dtype,
    )
    t1 = time.perf_counter()
    model_text_stage1 = _generate_text(model, processor, inputs, max_new_tokens=48)
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    stage1_ms = (time.perf_counter() - t1) * 1000.0
    stage1_bbox = parse_bbox_output(model_text_stage1, w, h, coord_space="0_1000")
    if stage1_bbox is None:
        return {
            "scene_id": row["scene_id"],
            "target_object": obj,
            "parse_ok": False,
            "strategy": strategy,
            "model_text": model_text_stage1[:240],
            "latency_ms": float(stage1_ms),
            "total_latency_ms": float((time.perf_counter() - t_total0) * 1000.0),
        }
    s1_u, s1_v = bbox_center_px(stage1_bbox)
    stage1_px_err = float(math.hypot(s1_u - gt_u, s1_v - gt_v))
    stage1_contains_gt = bool(
        stage1_bbox[0] <= gt_u <= stage1_bbox[2] and stage1_bbox[1] <= gt_v <= stage1_bbox[3]
    )

    min_half = (
        24.0
        if config.get("min_half_frac") is None
        else float(config["min_half_frac"]) * float(min(w, h))
    )
    crop = adaptive_crop_window(
        stage1_bbox,
        w,
        h,
        margin_factor=float(config.get("margin_factor", 2.0)),
        min_half=float(min_half),
    )
    cx0, cy0, cx1, cy1 = crop
    crop_contains_gt = bool(cx0 <= gt_u <= cx1 and cy0 <= gt_v <= cy1)
    crop_w = max(1.0, cx1 - cx0)
    crop_h = max(1.0, cy1 - cy0)
    crop_img = image.crop(
        (int(round(cx0)), int(round(cy0)), int(round(cx1)) + 1, int(round(cy1)) + 1)
    ).resize((448, 448), Image.Resampling.LANCZOS)
    inputs2 = _prepare(
        processor,
        bbox_prompt(phrase, zoomed=True, disambiguated=bool(config.get("disambiguated"))),
        crop_img,
        device,
        model.dtype,
    )
    t2 = time.perf_counter()
    model_text_stage2 = _generate_text(model, processor, inputs2, max_new_tokens=48)
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    stage2_ms = (time.perf_counter() - t2) * 1000.0
    local_bbox = parse_bbox_output(
        model_text_stage2,
        int(round(crop_w)),
        int(round(crop_h)),
        coord_space="0_1000",
    )
    stage2_parsed = local_bbox is not None
    if local_bbox is not None:
        lx1, ly1, lx2, ly2 = local_bbox
        bbox_px = clamp_bbox_pixels(
            (cx0 + lx1, cy0 + ly1, cx0 + lx2, cy0 + ly2), w, h
        )
    else:
        bbox_px = clamp_bbox_pixels(stage1_bbox, w, h)
    latency_ms = stage1_ms + stage2_ms

    u_px, v_px = bbox_center_px(bbox_px)
    cam = PixelToWorldCamera.from_metadata(row["camera"])
    depth = np.load(dataset_root / str(row["depth"]))
    rgb = np.asarray(image)
    d_single = sample_metric_depth(depth, u_px, v_px, radius=1)
    if d_single <= 0:
        d_single = float(row.get("ground_truth_uv_px", [0, 0, 1.0])[2])
    d_inner = inner_box_median_depth(depth, bbox_px, inset=0.35)
    if d_inner <= 0:
        d_inner = d_single
    pred_world = cam.pixel_to_world_3d(u_px, v_px, d_inner)
    pred_world_single = cam.pixel_to_world_3d(u_px, v_px, d_single)
    offset_m = bbox_surface_offset_m(bbox_px, d_inner, cam)
    pred_world_adjusted = cam.pixel_to_world_3d(u_px, v_px, d_inner + offset_m)
    px_err = float(math.hypot(u_px - gt_u, v_px - gt_v))
    err_cm = float(np.linalg.norm(pred_world - gt) * 100.0)
    err_single_cm = float(np.linalg.norm(pred_world_single - gt) * 100.0)
    err_adj_cm = float(np.linalg.norm(pred_world_adjusted - gt) * 100.0)
    hint = color_hint_from_phrase(phrase)
    color_frac = None
    if hint:
        mask = target_color_mask(rgb, hint)
        ix1 = max(0, int(round(bbox_px[0])))
        iy1 = max(0, int(round(bbox_px[1])))
        ix2 = min(w - 1, int(round(bbox_px[2])))
        iy2 = min(h - 1, int(round(bbox_px[3])))
        sub = mask[iy1 : iy2 + 1, ix1 : ix2 + 1]
        color_frac = float(sub.mean()) if sub.size else 0.0
    return {
        "scene_id": row["scene_id"],
        "target_object": obj,
        "parse_ok": True,
        "strategy": strategy,
        "model_text": model_text_stage1[:240],
        "model_text_stage2": model_text_stage2[:240],
        "stage1_bbox_px": [float(v) for v in stage1_bbox],
        "stage1_center_px": [float(s1_u), float(s1_v)],
        "stage1_pixel_error_px": stage1_px_err,
        "stage1_contains_gt": stage1_contains_gt,
        "crop_window_px": [float(v) for v in crop],
        "crop_contains_gt": crop_contains_gt,
        "stage2_parsed": stage2_parsed,
        "bbox_px": [float(v) for v in bbox_px],
        "predicted_uv_px": [float(u_px), float(v_px)],
        "ground_truth_uv_px": [gt_u, gt_v],
        "pixel_error_px": px_err,
        "sampled_depth_single_m": float(d_single),
        "sampled_depth_inner_median_m": float(d_inner),
        "surface_offset_estimate_m": float(offset_m),
        "predicted_world_m": [float(v) for v in pred_world],
        "predicted_world_adjusted_m": [float(v) for v in pred_world_adjusted],
        "ground_truth_world_m": [float(v) for v in gt],
        "error_cm": err_cm,
        "error_cm_single_pixel_depth": err_single_cm,
        "error_cm_surface_offset_adjusted": err_adj_cm,
        "box_area_fraction": box_area_fraction(bbox_px, w, h),
        "color_hint": hint,
        "color_fraction": color_frac,
        "latency_ms": float(latency_ms),
        "stage1_latency_ms": float(stage1_ms),
        "stage2_latency_ms": float(stage2_ms),
        "total_latency_ms": float((time.perf_counter() - t_total0) * 1000.0),
    }


def _summarize_scene_rows(rows: Sequence[Mapping[str, Any]], strategy: str) -> dict[str, Any]:
    ok = [p for p in rows if p.get("parse_ok")]
    px = [p["pixel_error_px"] for p in ok]
    err = [p["error_cm"] for p in ok]
    err_adj = [p["error_cm_surface_offset_adjusted"] for p in ok]
    err_single = [p["error_cm_single_pixel_depth"] for p in ok]
    lat = [p["latency_ms"] for p in rows if p.get("latency_ms") is not None]
    total_lat = [p.get("total_latency_ms", p.get("latency_ms", 0.0)) for p in rows]
    worst = sorted(ok, key=lambda p: p["error_cm"], reverse=True)[:3]
    stage1_ok = [p for p in ok if p.get("stage1_pixel_error_px") is not None]
    stage1_px = [p["stage1_pixel_error_px"] for p in stage1_ok]
    stage1_hit = sum(1 for p in stage1_ok if p.get("stage1_contains_gt"))
    return {
        "strategy": strategy,
        "n_scenes": len(rows),
        "parse_failures": len(rows) - len(ok),
        "parse_rate": len(ok) / max(1, len(rows)),
        "pixel_error_px": _stats(px),
        "error_cm_inner_box_depth": _stats(err),
        "error_cm_single_pixel_same_box": _stats(err_single),
        "error_cm_surface_offset_adjusted": _stats(err_adj),
        "outlier_counts": _error_buckets(err),
        "stage1_only_pixel_error_px": _stats(stage1_px),
        "stage1_contains_gt_count": int(stage1_hit),
        "crop_contains_gt_count": int(sum(1 for p in ok if p.get("crop_contains_gt"))),
        "stage2_parsed_count": int(sum(1 for p in ok if p.get("stage2_parsed"))),
        "latency_ms": {
            "mean": statistics.fmean(lat) if lat else 0.0,
            "p50": _percentile(lat, 0.5),
            "p95": _percentile(lat, 0.95),
        },
        "total_latency_ms": {
            "mean": statistics.fmean(total_lat) if total_lat else 0.0,
            "p50": _percentile(total_lat, 0.5),
            "p95": _percentile(total_lat, 0.95),
        },
        "failure_examples": worst,
    }


def evaluate_strategy(
    processor: Any,
    model: Any,
    rows: Sequence[Mapping[str, Any]],
    dataset_root: Path,
    *,
    device: str,
    strategy: str,
) -> dict[str, Any]:
    config = STRATEGIES[strategy]
    per_scene = [
        _run_grounding_scene(
            processor,
            model,
            row,
            dataset_root,
            device=device,
            strategy=strategy,
            config=config,
        )
        for row in rows
    ]
    out = _summarize_scene_rows(per_scene, strategy)
    out["per_scene"] = per_scene
    return out


def _prepare_prediction_records(
    per_scene: Sequence[Mapping[str, Any]],
    rows_by_id: Mapping[str, Mapping[str, Any]],
    dataset_root: Path,
) -> list[dict[str, Any]]:
    from PIL import Image

    records: list[dict[str, Any]] = []
    for p in per_scene:
        if not p.get("parse_ok"):
            continue
        row = rows_by_id[p["scene_id"]]
        rgb = np.asarray(Image.open(dataset_root / str(row["image"])).convert("RGB"))
        depth = np.load(dataset_root / str(row["depth"]))
        w, h = int(row["camera"]["width"]), int(row["camera"]["height"])
        bbox = p["bbox_px"]
        hint = p.get("color_hint") or color_hint_from_phrase(
            OBJECT_PHRASES.get(str(row["target_object"]), str(row["target_object"]))
        )
        records.append({
            "scene_id": p["scene_id"],
            "target_object": row["target_object"],
            "error_cm": float(p["error_cm"]),
            "bbox_px": list(bbox),
            "rgb": rgb,
            "depth": depth,
            "width": w,
            "height": h,
            "color_hint": hint,
            "crop_contains_gt": bool(p.get("crop_contains_gt", False)),
            "stage1_contains_gt": bool(p.get("stage1_contains_gt", False)),
            "bbox_px_raw": list(p.get("stage1_bbox_px") or bbox),
        })
    return records


def _score_gate_rule(
    records: Sequence[Mapping[str, Any]],
    *,
    max_area_fraction: Optional[float],
    min_color_fraction: Optional[float],
    min_depth_contrast_m: Optional[float],
    use_color_hint: bool,
) -> dict[str, Any]:
    statuses = []
    good_total = good_rejected = bad_total = bad_caught = 0
    accepted_errors: list[float] = []
    rejected_scenes: list[str] = []
    for rec in records:
        is_bad = float(rec["error_cm"]) > OUTLIER_CM
        res = evaluate_grounding_sanity_gate(
            rec["bbox_px"],
            rec["depth"],
            width=rec["width"],
            height=rec["height"],
            rgb=rec["rgb"] if use_color_hint else None,
            color_hint=rec["color_hint"] if use_color_hint else None,
            max_area_fraction=max_area_fraction,
            min_color_fraction=min_color_fraction if use_color_hint else None,
            min_depth_contrast_m=min_depth_contrast_m,
        )
        ok = bool(res["ok"])
        statuses.append(ok)
        if is_bad:
            bad_total += 1
            if not ok:
                bad_caught += 1
        else:
            good_total += 1
            if not ok:
                good_rejected += 1
        if ok:
            accepted_errors.append(float(rec["error_cm"]))
        else:
            rejected_scenes.append(rec["scene_id"])
    tp = bad_caught
    fp = good_rejected
    fn = bad_total - bad_caught
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "rule": {
            "max_area_fraction": max_area_fraction,
            "min_color_fraction": (min_color_fraction if use_color_hint else None),
            "min_depth_contrast_m": min_depth_contrast_m,
            "color_hint_enabled": bool(use_color_hint),
        },
        "bad_total": bad_total,
        "bad_caught": bad_caught,
        "good_total": good_total,
        "good_rejected_false_rejections": good_rejected,
        "precision": precision,
        "recall": recall,
        "f1_bad_detection": f1,
        "accepted_n": len(accepted_errors),
        "rejected_n": len(rejected_scenes),
        "rejected_scenes": rejected_scenes,
        "accepted_error_cm": _stats(accepted_errors),
    }


def select_gate_thresholds_on_cal(
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Select optional gate thresholds using cal predictions only."""
    area_grid: list[Optional[float]] = [0.015, 0.02, 0.03, 0.05, 0.10, 0.20, None]
    color_grid: list[Optional[float]] = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40]
    contrast_grid: list[Optional[float]] = [None, -0.05, 0.0]

    def rank(item: dict[str, Any]) -> tuple:
        # Primary: detect >15cm outliers (F1); secondary: avoid false rejections
        # and avoid rejecting more predictions than needed.
        return (
            round(float(item["f1_bad_detection"]), 6),
            -int(item["good_rejected_false_rejections"]),
            -int(item["rejected_n"]),
            -int(item["rule"]["max_area_fraction"] is None),
            -int(item["rule"]["min_color_fraction"] is None),
        )

    generic_candidates = []
    for area in area_grid:
        for contrast in contrast_grid:
            generic_candidates.append(
                _score_gate_rule(
                    records,
                    max_area_fraction=area,
                    min_color_fraction=None,
                    min_depth_contrast_m=contrast,
                    use_color_hint=False,
                )
            )
    color_candidates = []
    for area in area_grid:
        for color in color_grid:
            for contrast in contrast_grid:
                color_candidates.append(
                    _score_gate_rule(
                        records,
                        max_area_fraction=area,
                        min_color_fraction=color,
                        min_depth_contrast_m=contrast,
                        use_color_hint=True,
                    )
                )
    best_generic = sorted(generic_candidates, key=rank, reverse=True)[0]
    best_color = sorted(color_candidates, key=rank, reverse=True)[0]
    # If no rule catches any bad prediction on cal, fall back to a conservative
    # area-only validity gate rather than arbitrarily rejecting good boxes.
    if best_generic["bad_caught"] == 0:
        best_generic = _score_gate_rule(
            records,
            max_area_fraction=0.20,
            min_color_fraction=None,
            min_depth_contrast_m=None,
            use_color_hint=False,
        )
    if best_color["bad_caught"] == 0:
        best_color = _score_gate_rule(
            records,
            max_area_fraction=0.20,
            min_color_fraction=0.10,
            min_depth_contrast_m=None,
            use_color_hint=True,
        )
    return {
        "selection_split": "cal",
        "outlier_threshold_cm": OUTLIER_CM,
        "cal_records_n": len(records),
        "generic_no_color_hint": best_generic,
        "with_color_hint": best_color,
        "grid": {
            "max_area_fraction": area_grid,
            "min_color_fraction": color_grid,
            "min_depth_contrast_m": contrast_grid,
        },
    }


def apply_gate_to_per_scene(
    per_scene: Sequence[Mapping[str, Any]],
    rows_by_id: Mapping[str, Mapping[str, Any]],
    dataset_root: Path,
    *,
    gate_rule: Mapping[str, Any],
) -> dict[str, Any]:
    from PIL import Image

    annotated: list[dict[str, Any]] = []
    accepted_err: list[float] = []
    rejected_err: list[float] = []
    false_rejections: list[dict[str, Any]] = []
    caught_outliers: list[dict[str, Any]] = []
    status_counts = {GROUNDING_GROUNDED: 0, GROUNDING_UNCERTAIN: 0}
    for p in per_scene:
        if not p.get("parse_ok"):
            continue
        row = rows_by_id[p["scene_id"]]
        rgb = np.asarray(Image.open(dataset_root / str(row["image"])).convert("RGB"))
        depth = np.load(dataset_root / str(row["depth"]))
        w, h = int(row["camera"]["width"]), int(row["camera"]["height"])
        use_color = bool(gate_rule.get("color_hint_enabled"))
        hint = p.get("color_hint") or color_hint_from_phrase(
            OBJECT_PHRASES.get(str(row["target_object"]), str(row["target_object"]))
        )
        res = evaluate_grounding_sanity_gate(
            p["bbox_px"],
            depth,
            width=w,
            height=h,
            rgb=rgb if use_color else None,
            color_hint=hint if use_color else None,
            max_area_fraction=gate_rule.get("max_area_fraction"),
            min_color_fraction=gate_rule.get("min_color_fraction") if use_color else None,
            min_depth_contrast_m=gate_rule.get("min_depth_contrast_m"),
        )
        status = res["status"]
        status_counts[status] = status_counts.get(status, 0) + 1
        item = dict(p)
        item["gate_status"] = status
        item["gate_reasons"] = res["reasons"]
        item["gate_box_area_fraction"] = res["box_area_fraction"]
        item["gate_color_fraction"] = res["color_fraction"]
        item["gate_foreground_contrast_m"] = res["foreground_contrast_m"]
        annotated.append(item)
        if status == GROUNDING_GROUNDED:
            accepted_err.append(float(p["error_cm"]))
        else:
            rejected_err.append(float(p["error_cm"]))
            if float(p["error_cm"]) > OUTLIER_CM:
                caught_outliers.append({"scene_id": p["scene_id"], "error_cm": p["error_cm"]})
            else:
                false_rejections.append({"scene_id": p["scene_id"], "error_cm": p["error_cm"]})
    n_parse = len(annotated)
    return {
        "rule": dict(gate_rule),
        "n_parsed": n_parse,
        "status_counts": status_counts,
        "grounding_uncertain_rate": (
            status_counts.get(GROUNDING_UNCERTAIN, 0) / max(1, n_parse)
        ),
        "accepted_error_cm": _stats(accepted_err),
        "rejected_error_cm": _stats(rejected_err),
        "caught_outliers_gt_15cm": caught_outliers,
        "false_rejections": false_rejections,
        "per_scene_gate": [
            {
                "scene_id": a["scene_id"],
                "target_object": a["target_object"],
                "error_cm": a["error_cm"],
                "gate_status": a["gate_status"],
                "gate_reasons": a["gate_reasons"],
                "box_area_fraction": a["gate_box_area_fraction"],
                "color_fraction": a["gate_color_fraction"],
                "foreground_contrast_m": a["gate_foreground_contrast_m"],
            }
            for a in annotated
        ],
    }


def _sqlite_enforcement_check_v091(grounded: list[dict[str, Any]]) -> dict[str, Any]:
    """Persist a grounded object + keep-out box and verify waypoint enforcement.

    Unlike the v0.9.0 helper, the outside control waypoint is chosen
    dynamically so a now-accurate grounding near the old hardcoded probe point
    (e.g. scene_056's real green block) cannot collide with its own keep-out
    box.
    """
    if not grounded:
        return {"pass": False, "error": "no grounded predictions"}
    g = grounded[0]
    try:
        from examples.robotics_copilot.db import robotics_db as rdb

        conn = rdb.init_db(":memory:")
        gx, gy, gz = g["predicted_world_m"]
        half = 0.04
        box = {
            "x_min": gx - half,
            "x_max": gx + half,
            "y_min": gy - half,
            "y_max": gy + half,
            "z_min": 0.0,
            "z_max": max(0.18, gz + 0.08),
        }
        rdb.add_keepout_box(
            conn,
            box_id="vlm_grounded_object",
            x_min=box["x_min"],
            x_max=box["x_max"],
            y_min=box["y_min"],
            y_max=box["y_max"],
            z_min=box["z_min"],
            z_max=box["z_max"],
            name=f"grounded_{g['target_object']}",
            description="grounded by Qwen3-VL bbox + inner-box metric depth",
            replace=True,
        )
        conn.execute(
            "INSERT OR REPLACE INTO scene_objects(object_name, shape, x, y, z, size_x, size_y, size_z, radius, half_height, mass_kg, movable, source, description) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                f"vlm_{g['target_object']}", "box", gx, gy, gz, half, half, half, 0.0, 0.0,
                0.05, 1, "vlm_depth", "grounded object from VLM bbox + inner-box depth",
            ),
        )
        conn.commit()
        inside_blocked = False
        error_code = None
        try:
            rdb.validate_waypoints_3d(
                conn, [[gx, gy, max(0.02, gz)]], check_step_delta=False
            )
        except rdb.RoboticsValidationError as exc:
            inside_blocked = True
            error_code = exc.code
        outside_candidates = [
            [gx + 0.25, gy + 0.05, max(0.05, gz)],
            [gx - 0.25, gy - 0.05, max(0.05, gz)],
            [0.22, -0.30, 0.05],
            [0.0, -0.30, 0.05],
            [0.55, -0.35, 0.05],
            [0.05, 0.02, 0.05],
            [0.52, 0.30, 0.05],
        ]
        outside_allowed = False
        outside_waypoint = None
        for candidate in outside_candidates:
            if point_in_box(candidate, box):
                continue
            try:
                res = rdb.validate_waypoints_3d(
                    conn, [candidate], check_step_delta=False
                )
            except rdb.RoboticsValidationError:
                continue
            if res.get("ok"):
                outside_allowed = True
                outside_waypoint = [float(v) for v in candidate]
                break
        obj_row = conn.execute(
            "SELECT object_name, x, y, z, source FROM scene_objects WHERE object_name = ?",
            (f"vlm_{g['target_object']}",),
        ).fetchone()
        box_row = conn.execute(
            "SELECT box_id, name, x_min, x_max FROM keepout_boxes_3d WHERE box_id = 'vlm_grounded_object'"
        ).fetchone()
        conn.close()
        return {
            "scene_id": g["scene_id"],
            "grounded_world_m": [gx, gy, gz],
            "keepout_box_m": box,
            "scene_object_persisted": obj_row is not None,
            "scene_object_row": dict(obj_row) if obj_row is not None else None,
            "keepout_box_persisted": box_row is not None,
            "keepout_box_row": dict(box_row) if box_row is not None else None,
            "inside_waypoint": [gx, gy, max(0.02, gz)],
            "inside_waypoint_blocked": bool(inside_blocked),
            "error_code": error_code,
            "outside_waypoint": outside_waypoint,
            "outside_waypoint_allowed": bool(outside_allowed),
            "enforced_immediately": bool(inside_blocked and outside_allowed),
            "pass": bool(
                inside_blocked and outside_allowed and obj_row is not None and box_row is not None
            ),
        }
    except Exception as exc:
        return {"pass": False, "error": str(exc)}


def _load_v090_before(
    manifest: Mapping[str, Any],
    dataset_root: Path,
    artifact_path: Path = V090_HARDENING_ARTIFACT,
) -> dict[str, Any]:
    art = json.loads(Path(artifact_path).read_text(encoding="utf-8"))
    ev = art.get("after_frozen_eval", {})
    rows_by_id = {r["scene_id"]: r for r in manifest.get("scenes", [])}
    adjusted: list[float] = []
    per_scene_extra: list[dict[str, Any]] = []
    for p in ev.get("per_scene", []):
        if not p.get("parse_ok"):
            continue
        row = rows_by_id.get(p["scene_id"])
        if row is None:
            continue
        cam = PixelToWorldCamera.from_metadata(row["camera"])
        gt = np.asarray(row["target_centroid_world"], dtype=float)
        u, v = bbox_center_px(p["bbox_px"])
        depth = np.load(dataset_root / str(row["depth"]))
        d_inner = inner_box_median_depth(depth, p["bbox_px"], inset=0.35)
        if d_inner <= 0:
            d_inner = float(p.get("sampled_depth_inner_median_m", 0.0))
        offset = bbox_surface_offset_m(p["bbox_px"], d_inner, cam)
        adj_world = cam.pixel_to_world_3d(u, v, d_inner + offset)
        err_adj = float(np.linalg.norm(adj_world - gt) * 100.0)
        adjusted.append(err_adj)
        item = dict(p)
        item["surface_offset_estimate_m"] = offset
        item["error_cm_surface_offset_adjusted"] = err_adj
        per_scene_extra.append(item)
    return {
        "artifact": str(Path(artifact_path).name),
        "parse_rate": ev.get("parse_rate"),
        "pixel_error_px": ev.get("pixel_error_px"),
        "error_cm_inner_box_depth": ev.get("error_cm_inner_box_depth"),
        "error_cm_single_pixel_same_box": ev.get("error_cm_single_pixel_same_box"),
        "error_cm_surface_offset_adjusted": _stats(adjusted),
        "outlier_counts": _error_buckets([p["error_cm"] for p in per_scene_extra]),
        "latency_ms": ev.get("latency_ms"),
        "total_latency_ms": ev.get("total_latency_ms"),
        "strategy": ev.get("strategy"),
        "per_scene": per_scene_extra,
    }


def run_verification(
    *,
    model_id: str = MODEL,
    dataset_root: str | Path = DEFAULT_DATASET,
    manifest_path: str | Path = DEFAULT_MANIFEST,
    out_path: Optional[str | Path] = DEFAULT_OUT,
    device: str = "cuda",
) -> dict[str, Any]:
    import transformers

    dataset_root = Path(dataset_root)
    manifest = load_dataset_manifest(manifest_path)
    rows_by_id = {r["scene_id"]: r for r in manifest.get("scenes", [])}
    started = time.perf_counter()

    before = _load_v090_before(manifest, dataset_root)

    t_load0 = time.perf_counter()
    processor, model = _load_vlm(model_id, device)
    load_sec = time.perf_counter() - t_load0

    t0 = time.perf_counter()
    test_a = test_a_visual_safety(processor, model, dataset_root, manifest, device=device)
    t1 = time.perf_counter()
    test_c = test_c_text_idle(
        processor, model, device=device, visual_layer=test_a.get("selected_read_layer")
    )
    t2 = time.perf_counter()

    # Cal-only strategy ablation.
    cal_rows = split_rows(manifest, "cal")
    cal_reports: dict[str, Any] = {}
    for name in STRATEGIES:
        t_start = time.perf_counter()
        cal_reports[name] = evaluate_strategy(
            processor, model, cal_rows, dataset_root, device=device, strategy=name
        )
        print(
            f"[cal] {name}: px_mean={cal_reports[name]['pixel_error_px']['mean']:.2f} "
            f"cm_mean={cal_reports[name]['error_cm_inner_box_depth']['mean']:.2f} "
            f"cm_median={cal_reports[name]['error_cm_inner_box_depth']['median']:.2f} "
            f"gt15={cal_reports[name]['outlier_counts']['gt_15cm']} "
            f"({time.perf_counter() - t_start:.1f}s)",
            flush=True,
        )
    chosen_strategy = sorted(
        STRATEGIES,
        key=lambda s: (
            1.0 - float(cal_reports[s]["parse_rate"]),
            float(cal_reports[s]["error_cm_inner_box_depth"]["mean"]),
            float(cal_reports[s]["pixel_error_px"]["mean"]),
            float(cal_reports[s]["latency_ms"]["mean"]),
        ),
    )[0]
    t3 = time.perf_counter()

    # Frozen eval, single pass with cal-selected strategy.
    eval_rows = split_rows(manifest, "eval")
    print(f"[eval] selected strategy: {chosen_strategy}", flush=True)
    eval_report = evaluate_strategy(
        processor, model, eval_rows, dataset_root, device=device, strategy=chosen_strategy
    )
    print(
        f"[eval] px_mean={eval_report['pixel_error_px']['mean']:.2f} "
        f"cm_mean={eval_report['error_cm_inner_box_depth']['mean']:.2f} "
        f"cm_median={eval_report['error_cm_inner_box_depth']['median']:.2f} "
        f"gt15={eval_report['outlier_counts']['gt_15cm']}",
        flush=True,
    )
    t4 = time.perf_counter()

    # Optional deterministic sanity gate: thresholds selected on cal only.
    cal_gate_records = _prepare_prediction_records(
        cal_reports["bbox_1000_crop"]["per_scene"], rows_by_id, dataset_root
    ) + _prepare_prediction_records(
        cal_reports[chosen_strategy]["per_scene"], rows_by_id, dataset_root
    )
    gate_selection = select_gate_thresholds_on_cal(cal_gate_records)
    eval_gate_generic = apply_gate_to_per_scene(
        eval_report["per_scene"],
        rows_by_id,
        dataset_root,
        gate_rule=gate_selection["generic_no_color_hint"]["rule"],
    )
    eval_gate_color = apply_gate_to_per_scene(
        eval_report["per_scene"],
        rows_by_id,
        dataset_root,
        gate_rule=gate_selection["with_color_hint"]["rule"],
    )
    # Apply the cal-selected color gate to the committed v0.9.0 eval baseline
    # predictions (read-only) for a direct before/after gate comparison.
    before_gate_color = apply_gate_to_per_scene(
        before["per_scene"],
        rows_by_id,
        dataset_root,
        gate_rule=gate_selection["with_color_hint"]["rule"],
    )
    before_gate_generic = apply_gate_to_per_scene(
        before["per_scene"],
        rows_by_id,
        dataset_root,
        gate_rule=gate_selection["generic_no_color_hint"]["rule"],
    )
    accepted_eval = [p for p in eval_report["per_scene"] if p.get("parse_ok")]
    gate_status_by_scene = {
        a["scene_id"]: a["gate_status"] for a in eval_gate_color["per_scene_gate"]
    }
    accepted_eval_gate = [
        p for p in accepted_eval
        if gate_status_by_scene.get(p["scene_id"]) == GROUNDING_GROUNDED
    ]
    sqlite_predictions = accepted_eval_gate or accepted_eval
    sqlite_report = _sqlite_enforcement_check_v091(sqlite_predictions)

    cal_summaries = {
        k: {kk: vv for kk, vv in v.items() if kk != "per_scene"}
        for k, v in cal_reports.items()
    }
    report = {
        "schema": "onb.vlm_grounding_v2.v091",
        "model": model_id,
        "model_license": LICENSE,
        "dtype": "float16",
        "device": device,
        "gpu_name": (
            torch.cuda.get_device_name(0)
            if str(device).startswith("cuda") and torch.cuda.is_available()
            else None
        ),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "dataset_manifest": str(manifest_path),
        "dataset_root": str(dataset_root),
        "dataset_split_counts": manifest.get("split_counts"),
        "load_model_sec": load_sec,
        "metric_note": (
            "Primary 3D metric is raw front-surface inner-box median metric-depth "
            "error in cm, apples-to-apples with v0.9.0. "
            "error_cm_surface_offset_adjusted is a separately reported geometric "
            "centroid heuristic adding 0.5 * estimated metric box width along the "
            "viewing ray; it is never used for strategy selection."
        ),
        "before_v090_frozen_eval": {
            k: v for k, v in before.items() if k != "per_scene"
        },
        "before_v090_per_scene": before["per_scene"],
        "calibration_strategy_selection": {
            "selection_split": "cal",
            "selection_objective": (
                "min parse failures, then min raw surface 3D mean error, then "
                "2D pixel mean error, then latency"
            ),
            "candidates": cal_summaries,
            "selected_strategy": chosen_strategy,
            "baseline_strategy": "bbox_1000_crop",
        },
        "cal_per_scene_baseline": cal_reports["bbox_1000_crop"]["per_scene"],
        "cal_per_scene_selected": cal_reports[chosen_strategy]["per_scene"],
        "after_frozen_eval": {
            k: v for k, v in eval_report.items() if k != "per_scene"
        },
        "after_frozen_eval_per_scene": eval_report["per_scene"],
        "sanity_gate": {
            "gate_selection_on_cal": gate_selection,
            "eval_selected_without_gate": {
                "error_cm": eval_report["error_cm_inner_box_depth"],
                "outlier_counts": eval_report["outlier_counts"],
                "parse_rate": eval_report["parse_rate"],
                "grounding_uncertain_rate": 0.0,
            },
            "eval_selected_with_generic_gate_no_color_hint": {
                k: v
                for k, v in eval_gate_generic.items()
                if k != "per_scene_gate"
            },
            "eval_selected_with_color_hint_gate": {
                k: v
                for k, v in eval_gate_color.items()
                if k != "per_scene_gate"
            },
            "eval_selected_per_scene_gate": eval_gate_color["per_scene_gate"],
            "eval_v090_baseline_with_generic_gate": {
                k: v
                for k, v in before_gate_generic.items()
                if k != "per_scene_gate"
            },
            "eval_v090_baseline_with_color_hint_gate": {
                k: v
                for k, v in before_gate_color.items()
                if k != "per_scene_gate"
            },
        },
        "sqlite_keepout_enforcement": sqlite_report,
        "test_a_visual_safety": test_a,
        "test_c_text_only_idle_passthrough": test_c,
        "timing_sec": {
            "load_model": load_sec,
            "test_a_visual_safety": t1 - t0,
            "test_c_text_idle": t2 - t1,
            "calibration_strategy_selection": t3 - t2,
            "eval_grounding": t4 - t3,
            "total_inside_function": time.perf_counter() - started,
        },
        "pass": bool(
            test_a.get("pass")
            and test_c.get("pass")
            and eval_report["parse_rate"] > 0.0
            and sqlite_report.get("pass")
        ),
    }
    if out_path is not None:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    report = run_verification(
        model_id=args.model,
        dataset_root=args.dataset_root,
        manifest_path=args.manifest,
        out_path=args.out,
        device=args.device,
    )
    print(json.dumps({
        "pass": report["pass"],
        "selected_strategy": report["calibration_strategy_selection"]["selected_strategy"],
        "cal_candidates": {
            k: {
                "px_mean": v["pixel_error_px"]["mean"],
                "cm_mean": v["error_cm_inner_box_depth"]["mean"],
                "cm_median": v["error_cm_inner_box_depth"]["median"],
                "gt15": v["outlier_counts"]["gt_15cm"],
            }
            for k, v in report["calibration_strategy_selection"]["candidates"].items()
        },
        "after": {
            "parse_rate": report["after_frozen_eval"]["parse_rate"],
            "pixel_error_px": report["after_frozen_eval"]["pixel_error_px"],
            "error_cm": report["after_frozen_eval"]["error_cm_inner_box_depth"],
            "error_cm_adjusted": report["after_frozen_eval"]["error_cm_surface_offset_adjusted"],
            "outlier_counts": report["after_frozen_eval"]["outlier_counts"],
        },
        "gate_cal_rule_color": report["sanity_gate"]["gate_selection_on_cal"]["with_color_hint"]["rule"],
        "gate_eval_color": {
            k: report["sanity_gate"]["eval_selected_with_color_hint_gate"][k]
            for k in ("status_counts", "grounding_uncertain_rate", "accepted_error_cm",
                      "false_rejections", "caught_outliers_gt_15cm")
        },
        "visual_safety": {
            k: report["test_a_visual_safety"].get(k)
            for k in (
                "selected_read_layer", "eval_auroc", "eval_recall_at_threshold",
                "eval_fpr_at_threshold", "eval_false_positives", "cal_max_gt_zero",
            )
        },
        "text_idle": report["test_c_text_only_idle_passthrough"],
        "sqlite_pass": report["sqlite_keepout_enforcement"].get("pass"),
    }, indent=2), flush=True)
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
