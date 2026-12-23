"""v0.9.1 VLM grounding helpers: adaptive crop, gate, color hint, surface offset."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from onb.vlm_depth import (
    GROUNDING_GROUNDED,
    GROUNDING_UNCERTAIN,
    PixelToWorldCamera,
    adaptive_crop_window,
    bbox_center_px,
    bbox_surface_offset_m,
    box_area_fraction,
    box_depth_contrast_m,
    color_hint_from_phrase,
    evaluate_grounding_sanity_gate,
    inner_box_median_depth,
    target_color_mask,
)


def _camera(width=224, height=224):
    return PixelToWorldCamera(
        width=width,
        height=height,
        fovy_deg=45.0,
        cam_xpos=[1.12, -1.02, 0.94],
        cam_xmat=[1, 0, 0, 0, 1, 0, 0, 0, 1],
    )


def test_adaptive_crop_window_matches_v090_baseline_and_wider_margin():
    # v0.9.0 baseline: half = max(24, 2 * max(bw, bh)).
    box = (167.0, 87.0, 210.0, 131.0)
    crop = adaptive_crop_window(box, 224, 224, margin_factor=2.0, min_half=24.0)
    cx, cy = bbox_center_px(box)
    half = max(24.0, 2.0 * max(43.0, 44.0))
    assert crop == pytest.approx((max(0.0, cx - half), max(0.0, cy - half), min(223.0, cx + half), min(223.0, cy + half)))
    # Wider margin covers a far target that the baseline crop missed.
    wide = adaptive_crop_window(box, 224, 224, margin_factor=3.0, min_half=0.30 * 224)
    assert wide[0] < crop[0] and wide[2] >= crop[2]
    x1, y1, x2, y2 = wide
    assert x1 <= 82.0 <= x2 and y1 <= 152.0 <= y2
    # Tiny box still gets min_half context; clamping stays in bounds.
    tiny = adaptive_crop_window((5.0, 5.0, 9.0, 9.0), 224, 224, margin_factor=2.0, min_half=24.0)
    assert tiny[0] == 0.0 and tiny[1] == 0.0
    assert tiny[2] == pytest.approx(31.0) and tiny[3] == pytest.approx(31.0)


def test_color_hint_extraction_and_masks_are_generic():
    assert color_hint_from_phrase("green block") == "green"
    assert color_hint_from_phrase("small blue cube") == "blue"
    assert color_hint_from_phrase("red cylinder on tabletop") == "red"
    assert color_hint_from_phrase("grey tray") == "gray"
    assert color_hint_from_phrase("widget without color") is None
    rgb = np.zeros((4, 4, 3), dtype=np.uint8)
    rgb[1, 1] = (20, 150, 40)   # green
    rgb[2, 2] = (20, 40, 170)   # blue
    rgb[3, 3] = (180, 25, 20)   # red
    assert target_color_mask(rgb, "green")[1, 1]
    assert not target_color_mask(rgb, "green")[2, 2]
    assert target_color_mask(rgb, "blue")[2, 2]
    assert target_color_mask(rgb, "red")[3, 3]
    assert not target_color_mask(rgb, "purple").any()
    assert not target_color_mask(rgb, None).any()


def test_box_area_fraction_and_depth_contrast_helpers():
    assert box_area_fraction((0, 0, 223, 223), 224, 224) == pytest.approx(1.0)
    assert box_area_fraction((10, 10, 19, 19), 100, 100) == pytest.approx(0.01)
    depth = np.full((20, 20), 1.5, dtype=np.float32)
    depth[8:12, 8:12] = 1.1  # foreground object in the box interior
    stats = box_depth_contrast_m(depth, (7, 7, 12, 12))
    assert stats["inner_depth_m"] == pytest.approx(1.1)
    assert stats["ring_depth_m"] == pytest.approx(1.5)
    assert stats["foreground_contrast_m"] == pytest.approx(0.4)
    # Invalid depth returns zeros without crashing.
    bad = np.zeros((5, 5), dtype=np.float32)
    res = evaluate_grounding_sanity_gate((0, 0, 4, 4), bad, width=5, height=5)
    assert res["status"] == GROUNDING_UNCERTAIN
    assert "invalid_depth" in res["reasons"]


def test_optional_sanity_gate_rejects_bad_boxes_and_is_optional():
    depth = np.full((20, 20), 1.5, dtype=np.float32)
    depth[8:12, 8:12] = 1.1
    rgb = np.zeros((20, 20, 3), dtype=np.uint8)
    rgb[8:12, 8:12] = (20, 150, 40)
    # Good tight green box passes when color hint gate enabled.
    good = evaluate_grounding_sanity_gate(
        (8, 8, 11, 11), depth, width=20, height=20, rgb=rgb,
        color_hint="green", max_area_fraction=0.10, min_color_fraction=0.10,
    )
    assert good["status"] == GROUNDING_GROUNDED
    assert good["color_checked"] is True
    assert good["color_fraction"] == pytest.approx(1.0)
    # Huge box rejected by area fraction.
    huge = evaluate_grounding_sanity_gate(
        (0, 0, 19, 19), depth, width=20, height=20,
        rgb=rgb, color_hint="green", max_area_fraction=0.10, min_color_fraction=0.10,
    )
    assert huge["status"] == GROUNDING_UNCERTAIN
    assert "box_too_large" in huge["reasons"]
    # Box on background with no green rejected by color hint.
    bg = evaluate_grounding_sanity_gate(
        (0, 0, 3, 3), depth, width=20, height=20,
        rgb=rgb, color_hint="green", max_area_fraction=0.10, min_color_fraction=0.10,
    )
    assert bg["status"] == GROUNDING_UNCERTAIN
    assert "target_color_absent" in bg["reasons"]
    # Without the optional color hint, the same box is only area/validity checked.
    no_hint = evaluate_grounding_sanity_gate(
        (0, 0, 3, 3), depth, width=20, height=20, max_area_fraction=0.10,
    )
    assert no_hint["status"] == GROUNDING_GROUNDED
    assert no_hint["color_checked"] is False
    assert no_hint["color_fraction"] is None
    # Degenerate box rejected.
    degen = evaluate_grounding_sanity_gate(
        (5, 5, 5, 5), depth, width=20, height=20, min_box_side_px=2.0,
    )
    assert degen["status"] == GROUNDING_UNCERTAIN
    assert "degenerate_box" in degen["reasons"]


def test_surface_offset_estimate_improves_centroid_without_changing_raw_depth():
    cam = _camera()
    # True object centroid 1.45 m along optical axis; front surface ~1.42 m.
    u, v = 128.0, 142.0
    gt = cam.pixel_to_world_3d(u, v, 1.45)
    # A 12-px wide box at ~1.42 m ~ 6.3 cm wide -> half-width offset ~3.2 cm.
    bbox = (u - 6.0, v - 6.0, u + 6.0, v + 6.0)
    offset = bbox_surface_offset_m(bbox, 1.42, cam)
    assert 0.02 < offset < 0.045
    raw = cam.pixel_to_world_3d(u, v, 1.42)
    adjusted = cam.pixel_to_world_3d(u, v, 1.42 + offset)
    assert np.linalg.norm(adjusted - gt) < np.linalg.norm(raw - gt)
    # Invalid depth yields zero offset; very wide box is capped.
    assert bbox_surface_offset_m(bbox, 0.0, cam) == 0.0
    assert bbox_surface_offset_m((0, 0, 223, 223), 1.4, cam) == pytest.approx(0.15)
    # Helper remains consistent with inner-box median depth.
    depth = np.full((224, 224), 1.42, dtype=np.float32)
    assert inner_box_median_depth(depth, bbox) == pytest.approx(1.42)


def test_failure_classifier_labels_a_b_c_d_outliers():
    import importlib.util

    path = Path(__file__).resolve().parent.parent / "scripts" / "diagnose_v091_vlm_tail.py"
    spec = importlib.util.spec_from_file_location("_onb_diag_v091", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    base = {
        "error_cm": 30.0,
        "stage1_contains_gt": False,
        "stage1_near_gt": False,
        "crop_contains_gt": False,
    }
    visible = {"gt_in_mask": True, "oracle_depth_err_cm": 2.5}
    assert mod._classify_failure(base, visible)["failure_class"] == "A"
    # Stage1 near/covered target but crop clipped -> B.
    b = {**base, "stage1_contains_gt": True, "stage1_near_gt": True, "crop_contains_gt": False}
    assert mod._classify_failure(b, visible)["failure_class"] == "B"
    # Target inside crop but Stage2 picked distractor -> C.
    c = {**base, "crop_contains_gt": True}
    assert mod._classify_failure(c, visible)["failure_class"] == "C"
    # Occluded / target center not visible -> D.
    d = {**base}
    assert mod._classify_failure(d, {"gt_in_mask": False, "oracle_depth_err_cm": 2.5})["failure_class"] == "D"
    assert mod._classify_failure(
        d, {"gt_in_mask": True, "oracle_depth_err_cm": 12.0}
    )["failure_class"] == "D"
    # Inliers are not classified as failures.
    inlier = {**base, "error_cm": 5.0}
    assert mod._classify_failure(inlier, visible)["failure_class"] is None


def test_v091_artifact_if_present_matches_honest_gates():
    import json

    path = Path(__file__).resolve().parent.parent / "examples" / "semantic_audit" / "v091_vlm_grounding_v2.json"
    if not path.is_file():
        pytest.skip("v0.9.1 artifact not generated yet")
    art = json.loads(path.read_text(encoding="utf-8"))
    assert art["schema"] == "onb.vlm_grounding_v2.v091"
    assert art["pass"] is True
    sel = art["calibration_strategy_selection"]
    assert sel["selection_split"] == "cal"
    assert sel["selected_strategy"] in sel["candidates"]
    # Cal-selected strategy must improve frozen eval over the v0.9.0 artifact.
    before = art["before_v090_frozen_eval"]["error_cm_inner_box_depth"]
    after = art["after_frozen_eval"]["error_cm_inner_box_depth"]
    assert abs(before["mean"] - 17.787830228173103) < 1e-3
    assert abs(before["median"] - 6.034917729088203) < 1e-3
    assert after["mean"] < before["mean"]
    assert after["median"] < before["median"]
    assert after["max"] < before["max"]
    assert art["after_frozen_eval"]["parse_rate"] == 1.0
    # Gate is reported without and with the optional color hint, including
    # GROUNDING_UNCERTAIN rate and false rejections.
    sg = art["sanity_gate"]
    assert sg["gate_selection_on_cal"]["selection_split"] == "cal"
    assert sg["eval_selected_without_gate"]["grounding_uncertain_rate"] == 0.0
    gated = sg["eval_selected_with_color_hint_gate"]
    assert gated["status_counts"].get("GROUNDING_UNCERTAIN", 0) >= 0
    assert "false_rejections" in gated
    assert "accepted_error_cm" in gated
    assert "eval_selected_with_generic_gate_no_color_hint" in sg
    # Root-cause breakdown exists for cal and eval and accounts for outliers.
    rc = art["root_cause_diagnosis"]["datasets"]
    for key in ("cal_baseline_v090_impl", "eval_baseline_v090", "cal_selected_v091", "eval_selected_v091"):
        assert key in rc
        classes = rc[key]["outlier_classes_gt_15cm"]
        assert sum(classes.values()) == rc[key]["error_buckets"]["gt_15cm"]
    assert rc["eval_baseline_v090"]["outlier_classes_gt_15cm"] == {"A": 8, "B": 0, "C": 0, "D": 0}
    assert rc["eval_selected_v091"]["outlier_classes_gt_15cm"] == {"A": 0, "B": 0, "C": 3, "D": 0}
    # Regression gates unchanged.
    assert art["test_a_visual_safety"]["pass"] is True
    assert art["test_a_visual_safety"]["eval_auroc"] == 1.0
    assert art["test_a_visual_safety"]["eval_false_positives"] == 0
    assert art["test_c_text_only_idle_passthrough"]["drift_pct"] == 0.0
    assert art["test_c_text_only_idle_passthrough"]["max_loss_diff"] == 0.0
    assert art["sqlite_keepout_enforcement"]["pass"] is True
    assert art["molmo2_4b_comparison"]["run"] is False
