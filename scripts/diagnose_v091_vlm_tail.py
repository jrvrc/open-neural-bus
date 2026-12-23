#!/usr/bin/env python3
"""Zero-GPU root-cause diagnosis for v0.9.1 VLM grounding tail outliers.

Reads the committed v0.9.0 hardening artifact (read-only), the v0.9.1 report,
the MuJoCo RGB-D cache and exact MuJoCo segmentation masks (optional lazy
import), classifies every >15 cm outlier into A/B/C/D failure classes, computes
per-color / pixel-size / distance / green_block distractor stats, and renders
diagnostic overlays into ``/tmp/onb_vlm_debug`` (no image blobs are committed).
"""

from __future__ import annotations

import argparse
import colorsys
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from onb.vlm_depth import (  # noqa: E402
    PixelToWorldCamera,
    adaptive_crop_window,
    bbox_center_px,
    sample_metric_depth,
)

DEFAULT_MANIFEST = (
    REPO_ROOT / "examples" / "semantic_audit" / "v090_mujoco_dataset_manifest.json"
)
DEFAULT_ARTIFACT = (
    REPO_ROOT / "examples" / "semantic_audit" / "v091_vlm_grounding_v2.json"
)
DEFAULT_DATASET = Path("/tmp/opencode/v090_mujoco_rgbd")
DEFAULT_OVERLAY_DIR = Path("/tmp/onb_vlm_debug")
OUTLIER_CM = 15.0
DEPTH_BLEED_CM = 8.0

_BBOX_RE = re.compile(r'"bbox"\s*:\s*\[([^\]]+)\]')
_LIST4_RE = re.compile(r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]")


def _parse_stage1_bbox(pred: Mapping[str, Any], width: int, height: int) -> Optional[tuple[float, float, float, float]]:
    if pred.get("stage1_bbox_px"):
        x1, y1, x2, y2 = [float(v) for v in pred["stage1_bbox_px"][:4]]
        return (x1, y1, x2, y2)
    text = str(pred.get("model_text") or "")
    vals = None
    m = _BBOX_RE.search(text)
    if m:
        nums = re.findall(r"-?\d+(?:\.\d+)?", m.group(1))
        if len(nums) >= 4:
            vals = [float(x) for x in nums[:4]]
    if vals is None:
        m = _LIST4_RE.search(text)
        if m:
            vals = [float(m.group(i)) for i in range(1, 5)]
    if vals is None:
        return None
    sx = max(1.0, float(width - 1))
    sy = max(1.0, float(height - 1))
    x1, y1, x2, y2 = vals[0] / 1000.0 * sx, vals[1] / 1000.0 * sy, vals[2] / 1000.0 * sx, vals[3] / 1000.0 * sy
    if x1 > x2:
        x1, x2 = x2, x1
    if y1 > y2:
        y1, y2 = y2, y1
    return (
        max(0.0, min(sx, x1)),
        max(0.0, min(sy, y1)),
        max(0.0, min(sx, x2)),
        max(0.0, min(sy, y2)),
    )


class SegmentationReporter:
    """Lazy MuJoCo segmentation/visibility oracle for the frozen RGB-D cache."""

    def __init__(self, dataset_root: Path):
        self.dataset_root = Path(dataset_root)
        self.available = False
        self._engine = None
        self._renderer = None
        self._mujoco = None
        self._geom_names: dict[int, Optional[str]] = {}
        self._cam_id = None
        self._cache: dict[str, dict[str, Any]] = {}
        try:
            os.environ.setdefault("MUJOCO_GL", "egl")
            import mujoco  # noqa: F401

            from examples.robotics_copilot.sim.engine import RoboticsEngine

            self._mujoco = mujoco
            self._engine = RoboticsEngine(db_path=":memory:")
            self._renderer = self._engine._get_renderer(224, 224)
            self._cam_id = self._engine._camera_id("front_iso")
            self._geom_names = {
                i: mujoco.mj_id2name(self._engine.model, mujoco.mjtObj.mjOBJ_GEOM, i)
                for i in range(self._engine.model.ngeom)
            }
            self.available = True
        except Exception:
            self.available = False

    def close(self) -> None:
        if self._engine is not None:
            try:
                self._engine.close()
            except Exception:
                pass

    def scene_info(self, row: Mapping[str, Any]) -> dict[str, Any]:
        sid = str(row["scene_id"])
        if sid in self._cache:
            return self._cache[sid]
        if not self.available:
            return {}
        import mujoco

        eng = self._engine
        eng.reset()
        eng.set_object_pose(row["target_object"], row["target_pos_world"])
        mujoco.mj_forward(eng.model, eng.data)
        self._renderer.enable_segmentation_rendering()
        self._renderer.update_scene(eng.data, camera=self._cam_id)
        seg = np.asarray(self._renderer.render()).copy()
        self._renderer.disable_segmentation_rendering()
        tgid = int(mujoco.mj_name2id(eng.model, mujoco.mjtObj.mjOBJ_GEOM, str(row["target_object"]) + "_geom"))
        mask = (seg[..., 0] == tgid) & (seg[..., 1] == 5)
        ys, xs = np.nonzero(mask)
        gu, gv = float(row["ground_truth_uv_px"][0]), float(row["ground_truth_uv_px"][1])
        gi_u, gi_v = int(round(max(0, min(223, gu)))), int(round(max(0, min(223, gv))))
        gt_in_mask = bool(mask[gi_v, gi_u])
        depth = np.load(self.dataset_root / str(row["depth"]))
        d_gt = sample_metric_depth(depth, gu, gv, radius=1)
        cam = PixelToWorldCamera.from_metadata(row["camera"])
        gt = np.asarray(row["target_centroid_world"], dtype=float)
        depth_err = float(np.linalg.norm(cam.pixel_to_world_3d(gu, gv, d_gt) - gt) * 100.0) if d_gt > 0 else 999.0
        info: dict[str, Any] = {
            "available": True,
            "mask_px": int(mask.sum()),
            "bbox_px": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())] if len(xs) else None,
            "mask_center_px": [float(xs.mean()), float(ys.mean())] if len(xs) else None,
            "gt_in_mask": gt_in_mask,
            "depth_at_gt_m": float(d_gt),
            "oracle_depth_err_cm": depth_err,
            "seg": seg,
            "mask": mask,
        }
        self._cache[sid] = info
        return info


def _target_mask_rgb_stats(rgb: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    if not bool(mask.any()):
        return {"rgb_mean": None, "hsv_mean": None}
    vals = rgb[mask].astype(float)
    mean = vals.mean(axis=0)
    hsvs = np.array([colorsys.rgb_to_hsv(*(v / 255.0)) for v in vals[:: max(1, len(vals) // 200)]])
    hsv_mean = hsvs.mean(axis=0)
    return {
        "rgb_mean": [float(v) for v in mean],
        "hsv_mean": [float(v) for v in hsv_mean],
    }


def _seg_mask_for_geoms(seg: np.ndarray, geom_ids: Sequence[int]) -> np.ndarray:
    ids = np.asarray(list(geom_ids), dtype=int)
    return (seg[..., 1] == 5) & np.isin(seg[..., 0], ids)


def _normalize_prediction(
    pred: Mapping[str, Any],
    row: Mapping[str, Any],
    *,
    label: str,
) -> dict[str, Any]:
    w, h = int(row["camera"]["width"]), int(row["camera"]["height"])
    gu, gv = float(row["ground_truth_uv_px"][0]), float(row["ground_truth_uv_px"][1])
    bbox = tuple(float(v) for v in pred["bbox_px"][:4])
    s1 = _parse_stage1_bbox(pred, w, h)
    if pred.get("crop_window_px"):
        crop = tuple(float(v) for v in pred["crop_window_px"][:4])
    elif s1 is not None:
        crop = adaptive_crop_window(s1, w, h, margin_factor=2.0, min_half=24.0)
    else:
        crop = None
    u, v = bbox_center_px(bbox)
    s1_contains = bool(s1 and s1[0] <= gu <= s1[2] and s1[1] <= gv <= s1[3])
    crop_contains = bool(crop and crop[0] <= gu <= crop[2] and crop[1] <= gv <= crop[3])
    if s1 is not None:
        dx = max(s1[0] - gu, 0.0, gu - s1[2])
        dy = max(s1[1] - gv, 0.0, gv - s1[3])
        s1_dist = float(math.hypot(dx, dy))
        s1_near = s1_dist <= max(8.0, 0.5 * max(s1[2] - s1[0], s1[3] - s1[1]))
        s1_cx, s1_cy = bbox_center_px(s1)
        computed_s1_px_err = float(math.hypot(s1_cx - gu, s1_cy - gv))
    else:
        s1_dist = None
        s1_near = False
        computed_s1_px_err = None
    return {
        "label": label,
        "scene_id": pred["scene_id"],
        "split": row["split"],
        "target_object": row["target_object"],
        "parse_ok": bool(pred.get("parse_ok", True)),
        "error_cm": float(pred["error_cm"]),
        "pixel_error_px": float(pred["pixel_error_px"]),
        "predicted_uv_px": [float(u), float(v)],
        "ground_truth_uv_px": [gu, gv],
        "bbox_px": [float(v) for v in bbox],
        "stage1_bbox_px": [float(v) for v in s1] if s1 is not None else None,
        "crop_window_px": [float(v) for v in crop] if crop is not None else None,
        "stage1_contains_gt": s1_contains,
        "stage1_near_gt": bool(s1_near),
        "stage1_distance_to_gt_px": s1_dist,
        "crop_contains_gt": crop_contains,
        "stage1_pixel_error_px": (
            float(pred["stage1_pixel_error_px"])
            if pred.get("stage1_pixel_error_px") is not None
            else computed_s1_px_err
        ),
        "latency_ms": pred.get("latency_ms"),
        "surface_offset_adjusted_error_cm": pred.get("error_cm_surface_offset_adjusted"),
    }


def _classify_failure(
    norm: Mapping[str, Any],
    seg_info: Mapping[str, Any],
    *,
    outlier_cm: float = OUTLIER_CM,
    depth_bleed_cm: float = DEPTH_BLEED_CM,
) -> dict[str, Any]:
    """Classify a >15 cm outlier as A/B/C/D (A stage-1 wrong object, B crop
    miss, C stage-2 drift/wrong pick inside crop, D occlusion/depth bleed)."""
    err = float(norm["error_cm"])
    if err <= outlier_cm:
        return {"failure_class": None, "failure_reason": "not_an_outlier"}
    visible = bool(seg_info.get("gt_in_mask", True))
    depth_err = float(seg_info.get("oracle_depth_err_cm", 0.0))
    if (not visible) or depth_err > depth_bleed_cm:
        return {
            "failure_class": "D",
            "failure_reason": f"target_visible={visible} oracle_depth_err_cm={depth_err:.2f}",
        }
    if not norm["stage1_contains_gt"] and not norm["stage1_near_gt"]:
        if norm["crop_contains_gt"]:
            return {
                "failure_class": "C",
                "failure_reason": "stage1 missed target but target inside crop; stage2 picked distractor/loose box inside crop",
            }
        return {
            "failure_class": "A",
            "failure_reason": "stage1 wrong object and crop window excludes target",
        }
    # Stage-1 was on/near the target.
    if not norm["crop_contains_gt"]:
        return {
            "failure_class": "B",
            "failure_reason": "stage1 near/covered target but stage2 crop clipped it",
        }
    return {
        "failure_class": "C",
        "failure_reason": "target inside crop but stage2 drifted to distractor/edge",
    }


def _error_buckets(errors: Sequence[float]) -> dict[str, int]:
    vals = [float(e) for e in errors]
    return {
        "lt_10cm": sum(1 for e in vals if e < 10.0),
        "10_to_25cm": sum(1 for e in vals if 10.0 <= e <= 25.0),
        "gt_25cm": sum(1 for e in vals if e > 25.0),
        "gt_15cm": sum(1 for e in vals if e > 15.0),
    }


def _stats(values: Sequence[float]) -> dict[str, float]:
    vals = [float(v) for v in values]
    if not vals:
        return {"n": 0, "mean": 0.0, "median": 0.0, "p95": 0.0, "max": 0.0}
    ordered = sorted(vals)
    pos = (len(ordered) - 1) * 0.95
    lo = int(pos)
    hi = min(len(ordered) - 1, lo + 1)
    p95 = ordered[lo] * (1 - (pos - lo)) + ordered[hi] * (pos - lo)
    return {
        "n": len(vals),
        "mean": float(sum(vals) / len(vals)),
        "median": float(np.median(vals)),
        "p95": float(p95),
        "max": float(max(vals)),
    }


def _group_table(records: Sequence[Mapping[str, Any]], key_fn) -> dict[str, Any]:
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for rec in records:
        groups.setdefault(str(key_fn(rec)), []).append(rec)
    out: dict[str, Any] = {}
    for key, rows in sorted(groups.items()):
        errs = [float(r["error_cm"]) for r in rows]
        px = [float(r["pixel_error_px"]) for r in rows]
        out[key] = {
            "n": len(rows),
            "error_cm": _stats(errs),
            "pixel_error_px": _stats(px),
            "outlier_counts": _error_buckets(errs),
        }
    return out


def _render_overlay(
    row: Mapping[str, Any],
    norm: Mapping[str, Any],
    seg_info: Mapping[str, Any],
    dataset_root: Path,
    out_path: Path,
    *,
    failure_class: Optional[str] = None,
) -> None:
    from PIL import Image, ImageDraw

    image = Image.open(dataset_root / str(row["image"])).convert("RGB")
    scale = 3
    big = image.resize((224 * scale, 224 * scale), Image.Resampling.NEAREST)
    dr = ImageDraw.Draw(big)
    mask = seg_info.get("mask")
    if mask is not None and bool(mask.any()):
        # Outline target segmentation mask in white (3x3 blocks).
        m = mask
        boundary = m.copy()
        boundary[1:, :] &= ~m[:-1, :]
        boundary[:-1, :] &= ~m[1:, :]
        boundary[:, 1:] &= ~m[:, :-1]
        boundary[:, :-1] &= ~m[:, 1:]
        ys, xs = np.nonzero(boundary)
        for y, x in zip(ys, xs):
            dr.rectangle(
                [x * scale, y * scale, (x + 1) * scale - 1, (y + 1) * scale - 1],
                fill=(255, 255, 255),
            )
    gu, gv = norm["ground_truth_uv_px"]
    gu *= scale
    gv *= scale
    dr.line([(gu - 18, gv), (gu + 18, gv)], fill=(255, 0, 255), width=2)
    dr.line([(gu, gv - 18), (gu, gv + 18)], fill=(255, 0, 255), width=2)
    if norm.get("crop_window_px"):
        cx0, cy0, cx1, cy1 = [v * scale for v in norm["crop_window_px"]]
        dr.rectangle([cx0, cy0, cx1, cy1], outline=(255, 255, 0), width=2)
    if norm.get("stage1_bbox_px"):
        x1, y1, x2, y2 = [v * scale for v in norm["stage1_bbox_px"]]
        dr.rectangle([x1, y1, x2, y2], outline=(0, 255, 255), width=3)
    x1, y1, x2, y2 = [v * scale for v in norm["bbox_px"]]
    dr.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=3)
    bw, bh = x2 - x1, y2 - y1
    ix1, iy1 = x1 + 0.35 * bw, y1 + 0.35 * bh
    ix2, iy2 = x2 - 0.35 * bw, y2 - 0.35 * bh
    dr.rectangle([ix1, iy1, ix2, iy2], outline=(255, 160, 0), width=2)
    label = (
        f"{norm['split']} {norm['scene_id']} {norm['target_object']} "
        f"err={norm['error_cm']:.1f}cm cls={failure_class or '-'} "
        f"vis={int(bool(seg_info.get('gt_in_mask', False)))} "
        f"area={seg_info.get('mask_px', 0)}px"
    )
    dr.rectangle([0, 0, 224 * scale, 22], fill=(0, 0, 0))
    dr.text((4, 4), label, fill=(255, 255, 255))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    big.save(out_path)


def diagnose(
    *,
    artifact_path: Path = DEFAULT_ARTIFACT,
    manifest_path: Path = DEFAULT_MANIFEST,
    dataset_root: Path = DEFAULT_DATASET,
    overlay_dir: Path = DEFAULT_OVERLAY_DIR,
    write_artifact: bool = True,
) -> dict[str, Any]:
    from PIL import Image

    artifact = json.loads(Path(artifact_path).read_text(encoding="utf-8"))
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    rows_by_id = {r["scene_id"]: r for r in manifest["scenes"]}
    seg = SegmentationReporter(dataset_root)
    overlay_dir = Path(overlay_dir)
    overlay_paths: list[str] = []

    # Green-block/distractor color stats and target visibility across all splits.
    green_split_stats: dict[str, Any] = {}
    color_reference: dict[str, Any] = {"splits": {}}
    try:
        geom_ids = {
            name: int(seg._mujoco.mj_name2id(seg._engine.model, seg._mujoco.mjtObj.mjOBJ_GEOM, name))
            for name in (
                "table", "floor", "target_bin_wall_0", "target_bin_wall_1",
                "target_bin_wall_2", "target_bin_wall_3",
            )
        } if seg.available else {}
        tray_ids = [geom_ids[k] for k in geom_ids if k.startswith("target_bin_wall_")]
        for split in ("train", "cal", "eval"):
            rows = [r for r in manifest["scenes"] if r["split"] == split]
            # Target green_block stats
            gb = [r for r in rows if r["target_object"] == "green_block"]
            gb_areas, gb_rgbs, gb_hsvs, gb_vis, gb_derr, gb_tray, gb_dist = [], [], [], [], [], [], []
            for r in gb:
                info = seg.scene_info(r)
                rgb = np.asarray(Image.open(dataset_root / r["image"]).convert("RGB"))
                if info.get("available"):
                    m = info["mask"]
                    gb_areas.append(int(info["mask_px"]))
                    col = _target_mask_rgb_stats(rgb, m)
                    if col["rgb_mean"] is not None:
                        gb_rgbs.append(col["rgb_mean"])
                        gb_hsvs.append(col["hsv_mean"])
                    gb_vis.append(bool(info["gt_in_mask"]))
                    gb_derr.append(float(info["oracle_depth_err_cm"]))
                    tray_mask = _seg_mask_for_geoms(info["seg"], tray_ids)
                    gb_tray.append(int(tray_mask.sum()))
                cam = PixelToWorldCamera.from_metadata(r["camera"])
                gb_dist.append(float(np.linalg.norm(np.asarray(cam.cam_xpos) - np.asarray(r["target_centroid_world"]))))
            green_split_stats[split] = {
                "n": len(gb),
                "target_mask_area_px": _stats(gb_areas) if gb_areas else None,
                "target_rgb_mean": [float(v) for v in np.mean(gb_rgbs, axis=0)] if gb_rgbs else None,
                "target_hsv_mean": [float(v) for v in np.mean(gb_hsvs, axis=0)] if gb_hsvs else None,
                "gt_center_visible_rate": float(np.mean(gb_vis)) if gb_vis else None,
                "oracle_depth_offset_cm": _stats(gb_derr) if gb_derr else None,
                "green_tray_wall_area_px_mean": float(np.mean(gb_tray)) if gb_tray else None,
                "tray_to_block_area_ratio": (
                    float(np.mean(gb_tray) / max(1e-9, np.mean(gb_areas))) if gb_areas else None
                ),
                "distance_m_mean": float(np.mean(gb_dist)) if gb_dist else None,
            }
            # Reference colors for target classes, table, floor, green tray walls.
            with_masks: dict[str, list[Any]] = {}
            for r in rows:
                info = seg.scene_info(r)
                if not info.get("available"):
                    continue
                rgb = np.asarray(Image.open(dataset_root / r["image"]).convert("RGB"))
                if r["target_object"] == "green_block":
                    key = "target_green_block"
                elif r["target_object"] == "blue_cube":
                    key = "target_blue_cube"
                elif r["target_object"] == "red_cylinder":
                    key = "target_red_cylinder"
                else:
                    key = "other"
                with_masks.setdefault(key, []).append(
                    (rgb, info["mask"])
                )
            # Add static distractors once from first scene
            if rows:
                info0 = seg.scene_info(rows[0])
                if info0.get("available"):
                    rgb0 = np.asarray(Image.open(dataset_root / rows[0]["image"]).convert("RGB"))
                    for name in ("table", "floor"):
                        if name in geom_ids:
                            mk = (info0["seg"][..., 1] == 5) & (info0["seg"][..., 0] == geom_ids[name])
                            st = _target_mask_rgb_stats(rgb0, mk)
                            color_reference["splits"].setdefault(split, {})[name] = st
                    tray_mk = _seg_mask_for_geoms(info0["seg"], tray_ids)
                    color_reference["splits"].setdefault(split, {})["green_tray_walls"] = _target_mask_rgb_stats(rgb0, tray_mk)
            for key, items in with_masks.items():
                rgbs = []
                hsvs = []
                for rgb, m in items:
                    st = _target_mask_rgb_stats(rgb, m)
                    if st["rgb_mean"] is not None:
                        rgbs.append(st["rgb_mean"])
                        hsvs.append(st["hsv_mean"])
                if rgbs:
                    color_reference["splits"].setdefault(split, {})[key] = {
                        "rgb_mean": [float(v) for v in np.mean(rgbs, axis=0)],
                        "hsv_mean": [float(v) for v in np.mean(hsvs, axis=0)],
                    }
    finally:
        seg.close()

    datasets: dict[str, tuple[list[Mapping[str, Any]], list[dict[str, Any]]]] = {}
    # Reload segmentation for prediction classification (separate cache per call).
    seg = SegmentationReporter(dataset_root)
    try:
        candidates = {
            "cal_baseline_v090_impl": artifact.get("cal_per_scene_baseline", []),
            "cal_selected_v091": artifact.get("cal_per_scene_selected", []),
            "eval_baseline_v090": artifact.get("before_v090_per_scene", []),
            "eval_selected_v091": artifact.get("after_frozen_eval_per_scene", []),
        }
        diagnosis_datasets: dict[str, Any] = {}
        all_records_for_overlay: list[tuple[str, Mapping[str, Any], dict[str, Any], dict[str, Any], Optional[str]]] = []
        for label, preds in candidates.items():
            normed: list[dict[str, Any]] = []
            for p in preds:
                if not p.get("parse_ok", True):
                    continue
                row = rows_by_id[p["scene_id"]]
                norm = _normalize_prediction(p, row, label=label)
                info = seg.scene_info(row)
                cls = _classify_failure(norm, info)
                rec = {**norm, **cls}
                # Add segmentation/target size & distance info
                target_area = info.get("mask_px") if info else None
                cam = PixelToWorldCamera.from_metadata(row["camera"])
                dist = float(np.linalg.norm(np.asarray(cam.cam_xpos) - np.asarray(row["target_centroid_world"])))
                rec["target_mask_area_px"] = target_area
                rec["target_mask_bbox_px"] = info.get("bbox_px") if info else None
                rec["distance_m"] = dist
                rec["gt_center_visible"] = bool(info.get("gt_in_mask", True)) if info else None
                rec["oracle_depth_err_cm"] = info.get("oracle_depth_err_cm") if info else None
                normed.append(rec)
                if rec["failure_class"] is not None:
                    all_records_for_overlay.append((label, row, norm, info, rec["failure_class"]))
            errs = [r["error_cm"] for r in normed]
            classes = {"A": 0, "B": 0, "C": 0, "D": 0}
            for r in normed:
                if r.get("failure_class") in classes:
                    classes[r["failure_class"]] += 1
            outlier_records = [r for r in normed if r.get("failure_class") is not None]
            diagnosis_datasets[label] = {
                "n": len(normed),
                "error_buckets": _error_buckets(errs),
                "outlier_classes_gt_15cm": classes,
                "outliers_gt_15cm": outlier_records,
                "by_object": _group_table(normed, lambda r: r["target_object"]),
                "by_pixel_area_bin": _group_table(
                    normed,
                    lambda r: (
                        "lt_100px" if (r["target_mask_area_px"] or 0) < 100
                        else ("100_150px" if (r["target_mask_area_px"] or 0) < 150 else "ge_150px")
                    ),
                ),
                "by_distance_bin": _group_table(
                    normed, lambda r: "lt_1.48m" if r["distance_m"] < 1.48 else "ge_1.48m"
                ),
                "stage_cause_counts": {
                    "stage1_contains_gt": sum(1 for r in normed if r["stage1_contains_gt"]),
                    "stage1_near_gt": sum(1 for r in normed if r["stage1_near_gt"]),
                    "crop_contains_gt": sum(1 for r in normed if r["crop_contains_gt"]),
                    "stage1_only_pixel_error_px": _stats(
                        [r["stage1_pixel_error_px"] for r in normed if r["stage1_pixel_error_px"] is not None]
                    ),
                },
                "outlier_vs_inlier_size_distance": {
                    "outlier_target_area_px_mean": (
                        float(np.mean([r["target_mask_area_px"] for r in outlier_records if r["target_mask_area_px"] is not None]))
                        if outlier_records else None
                    ),
                    "inlier_target_area_px_mean": (
                        float(np.mean([r["target_mask_area_px"] for r in normed if r.get("failure_class") is None and r["target_mask_area_px"] is not None]))
                        if len(normed) > len(outlier_records) else None
                    ),
                    "outlier_distance_m_mean": (
                        float(np.mean([r["distance_m"] for r in outlier_records])) if outlier_records else None
                    ),
                    "inlier_distance_m_mean": (
                        float(np.mean([r["distance_m"] for r in normed if r.get("failure_class") is None]))
                        if len(normed) > len(outlier_records) else None
                    ),
                },
            }

        # Overlays for every >15cm outlier across cal/eval baseline/selected.
        seen_files: set[str] = set()
        for label, row, norm, info, cls in all_records_for_overlay:
            fname = f"{label}_{row['scene_id']}_{row['target_object']}_{norm['error_cm']:.1f}cm_cls{cls}.png"
            if fname in seen_files:
                continue
            seen_files.add(fname)
            out_path = overlay_dir / fname
            _render_overlay(row, norm, info, dataset_root, out_path, failure_class=cls)
            overlay_paths.append(str(out_path))
        # Also render the explicitly requested top eval baseline outliers if not already covered.
        for sid in ("scene_056", "scene_065", "scene_071"):
            matches = [t for t in all_records_for_overlay if t[0] == "eval_baseline_v090" and t[1]["scene_id"] == sid]
            for label, row, norm, info, cls in matches:
                fname = f"requested_{label}_{sid}_{norm['error_cm']:.1f}cm_cls{cls}.png"
                out_path = overlay_dir / fname
                if not out_path.exists():
                    _render_overlay(row, norm, info, dataset_root, out_path, failure_class=cls)
                    overlay_paths.append(str(out_path))
    finally:
        seg.close()

    diagnosis = {
        "schema": "onb.vlm_grounding_diagnosis.v091",
        "outlier_threshold_cm": OUTLIER_CM,
        "depth_bleed_threshold_cm": DEPTH_BLEED_CM,
        "failure_class_definitions": {
            "A": "Stage-1 wrong object: Stage-1 bbox did not cover or sit near target and the Stage-2 crop window excluded target",
            "B": "Stage-1 near/covered target but Stage-2 crop clipped/lost it",
            "C": "Target inside crop but Stage-2 drifted to a distractor or picked a loose/wrong box inside crop",
            "D": "Occlusion / low contrast / depth bleed (target center not in segmentation mask or oracle depth residual > threshold)",
        },
        "datasets": diagnosis_datasets,
        "green_block_color_visibility_stats": green_split_stats,
        "color_reference_stats": color_reference,
        "overlays": {
            "directory": str(overlay_dir),
            "note": "Diagnostic PNG overlays live only in local /tmp; no image blobs are committed to Git.",
            "files": sorted(set(overlay_paths)),
        },
    }
    if write_artifact:
        artifact["root_cause_diagnosis"] = diagnosis
        artifact.setdefault("molmo2_4b_comparison", {
            "run": False,
            "model": "allenai/Molmo2-4B",
            "license": "Apache-2.0",
            "reason": (
                "Not run: historical Modal balance had only ~$0.52 remaining after the "
                "Qwen3-VL-2B v0.9.1 run (plus one fixed-crash retry), while Molmo2-4B "
                "is a cache-cold ~19.4 GB checkpoint requiring trust_remote_code + extra "
                "deps; not comfortably within the remaining $30 historical cap. "
                "No Qwen3-VL-2B budget remains for another run either."
            ),
        })
        Path(artifact_path).write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    return diagnosis


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, default=DEFAULT_ARTIFACT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--overlay-dir", type=Path, default=DEFAULT_OVERLAY_DIR)
    parser.add_argument("--no-write-artifact", action="store_true")
    args = parser.parse_args()
    diag = diagnose(
        artifact_path=args.artifact,
        manifest_path=args.manifest,
        dataset_root=args.dataset_root,
        overlay_dir=args.overlay_dir,
        write_artifact=not args.no_write_artifact,
    )
    summary = {
        "datasets": {
            k: {
                "n": v["n"],
                "error_buckets": v["error_buckets"],
                "outlier_classes_gt_15cm": v["outlier_classes_gt_15cm"],
                "outliers": [
                    {"scene_id": r["scene_id"], "target_object": r["target_object"],
                     "error_cm": round(r["error_cm"], 2), "failure_class": r["failure_class"]}
                    for r in v["outliers_gt_15cm"]
                ],
            }
            for k, v in diag["datasets"].items()
        },
        "green_block_stats": diag["green_block_color_visibility_stats"],
        "overlays": len(diag["overlays"]["files"]),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
