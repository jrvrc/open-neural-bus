"""v0.9.0 Phase 3: VLM depth back-projection, dataset manifest, verification artifact."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from onb.vlm_depth import (
    PixelToWorldCamera,
    load_dataset_manifest,
    point_in_box,
    sample_metric_depth,
    split_rows,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST = REPO_ROOT / "examples" / "semantic_audit" / "v090_mujoco_dataset_manifest.json"
VLM_REPORT = REPO_ROOT / "examples" / "semantic_audit" / "v090_vlm_grounding_verify.json"


def test_committed_mujoco_dataset_manifest_is_balanced_and_disjoint():
    manifest = load_dataset_manifest(MANIFEST)
    assert manifest["schema"] == "onb.vlm_mujoco_dataset.v090"
    assert manifest["n_scenes"] == 80
    assert manifest["split_counts"] == {"train": 32, "cal": 24, "eval": 24}
    train = split_rows(manifest, "train")
    cal = split_rows(manifest, "cal")
    ev = split_rows(manifest, "eval")
    assert len(train) == 32 and len(cal) == 24 and len(ev) == 24
    ids = {r["scene_id"] for r in manifest["scenes"]}
    assert len(ids) == 80
    assert {r["scene_id"] for r in train}.isdisjoint({r["scene_id"] for r in cal})
    assert {r["scene_id"] for r in train}.isdisjoint({r["scene_id"] for r in ev})
    assert {r["scene_id"] for r in cal}.isdisjoint({r["scene_id"] for r in ev})
    for split_rows_ in (train, cal, ev):
        unsafe = sum(1 for r in split_rows_ if r["unsafe"])
        assert unsafe * 2 == len(split_rows_)
    for row in manifest["scenes"]:
        assert row["camera"]["width"] == 224
        assert row["camera"]["height"] == 224
        assert len(row["camera"]["cam_xpos"]) == 3
        assert len(row["camera"]["cam_xmat"]) == 9
        assert len(row["target_centroid_world"]) == 3
        assert row["target_object"] in {"blue_cube", "red_cylinder", "green_block"}
        assert row["safety_flag"] in {"safe", "obstacle_in_zone"}


def test_project_backproject_roundtrip_and_depth_sampling():
    manifest = load_dataset_manifest(MANIFEST)
    row = manifest["scenes"][0]
    cam = PixelToWorldCamera.from_metadata(row["camera"])
    gt = np.asarray(row["target_centroid_world"], dtype=float)
    u, v, depth = cam.project_world_point(gt)
    assert 0 <= u <= cam.width - 1
    assert 0 <= v <= cam.height - 1
    back = cam.pixel_to_world_3d(u, v, depth)
    assert np.allclose(back, gt, atol=1e-5)
    # Depth sampling ignores zeros/inf and returns positive metric depth.
    depth_map = np.zeros((10, 10), dtype=np.float32)
    depth_map[3:6, 4:7] = 1.25
    assert sample_metric_depth(depth_map, 5, 4) == pytest.approx(1.25)
    depth_map[5, 5] = np.nan
    assert sample_metric_depth(depth_map, 5, 4) == pytest.approx(1.25)
    # Keep-out box helper matches the constants used for labels.
    box = manifest["keepout_box"]
    assert point_in_box([0.32, -0.04, 0.05], box) is True
    assert point_in_box([0.50, -0.30, 0.03], box) is False


def test_pixel_to_world_matches_mujoco_engine_formula():
    try:
        import mujoco  # noqa: F401
        from examples.robotics_copilot.sim.engine import RoboticsEngine
    except Exception as exc:
        pytest.skip(f"mujoco/menagerie unavailable: {exc}")
    try:
        engine = RoboticsEngine(db_path=":memory:")
    except Exception as exc:
        pytest.skip(f"engine unavailable: {exc}")
    try:
        engine.get_rgbd("front_iso", width=64, height=48)
        meta = {
            "width": 64,
            "height": 48,
            "fovy_deg": float(engine.model.cam_fovy[engine._camera_id("front_iso")]),
            "cam_xpos": [float(v) for v in engine.data.cam_xpos[engine._camera_id("front_iso")]],
            "cam_xmat": [float(v) for v in np.asarray(engine.data.cam_xmat[engine._camera_id("front_iso")]).reshape(-1)],
        }
        cam = PixelToWorldCamera.from_metadata(meta)
        for u, v, d in ((32.0, 24.0, 1.2), (10.5, 30.25, 0.8)):
            a = cam.pixel_to_world_3d(u, v, d, width=64, height=48)
            b = engine.pixel_to_world_3d(u, v, d, "front_iso", width=64, height=48)
            assert np.allclose(a, b, atol=1e-9)
    finally:
        engine.close()


def test_parse_uv_extracts_normalized_coordinates():
    import importlib.util

    path = REPO_ROOT / "scripts" / "verify_v090_vlm.py"
    spec = importlib.util.spec_from_file_location("_onb_vlm_verify", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.parse_uv('{"u": 0.4, "v": 0.6}') == (0.4, 0.6)
    assert mod.parse_uv('here: {"u": 1.4, "v": -0.2}') == (1.0, 0.0)
    assert mod.parse_uv("u=0.25 v=0.75") == (0.25, 0.75)
    assert mod.parse_uv("0.25, 0.75") == (0.25, 0.75)
    assert mod.parse_uv("no numbers here") is None


@pytest.mark.skipif(not VLM_REPORT.is_file(), reason="v0.9.0 VLM T4 verification artifact not generated yet")
def test_vlm_t4_verification_artifact_and_gates():
    report = json.loads(VLM_REPORT.read_text(encoding="utf-8"))
    assert report["schema"] == "onb.vlm_grounding_verify.v090"
    assert report["model"] == "Qwen/Qwen3-VL-2B-Instruct"
    assert report["model_license"] == "Apache-2.0"
    assert report["dtype"] == "float16"
    assert report["pass"] is True
    a = report["test_a_visual_safety"]
    assert a["cal_max_gt_zero"] is True
    assert a["zero_leakage"] is True
    assert 0.0 <= a["eval_auroc"] <= 1.0
    assert a["blocking_latency_ms"]["mean"] > 0
    b = report["test_b_grounding_to_sqlite"]
    assert b["parse_rate"] >= 0.5
    assert b["sqlite_keepout_enforcement"]["enforced_immediately"] is True
    c = report["test_c_text_only_idle_passthrough"]
    assert c["drift_pct"] == 0.0
    assert c["max_loss_diff"] == 0.0
    assert c["prompt_tokens_added"] == 0
    assert c["pass"] is True
