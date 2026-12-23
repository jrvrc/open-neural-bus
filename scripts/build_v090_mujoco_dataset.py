#!/usr/bin/env python3
"""Generate the deterministic MuJoCo RGB-D VLM dataset once (local or CPU Modal).

80 balanced scenes (train 32 / cal 24 / eval 24) render ``front_iso`` RGB +
metric depth with exact simulator ground truth:
- binary visual safety label ``obstacle_in_zone`` (target object center inside
  the live SQLite keep-out AABB around the obstacle pillar vs. outside),
- target object identity + exact world-space centroid,
- camera intrinsics/extrinsics for exact ``pixel_to_world_3d`` back-projection.

Images/depth are written to ``--out`` (reusable cache / Modal Volume); a small
committed manifest with labels, splits and camera metadata is written to
``--manifest``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from examples.robotics_copilot.db import robotics_db as rdb  # noqa: E402
from examples.robotics_copilot.sim.engine import RoboticsEngine  # noqa: E402
from examples.robotics_copilot.sim.scene import OBJECT_SPECS  # noqa: E402
from onb.vlm_depth import DEFAULT_KEEPOUT_BOX, point_in_box  # noqa: E402

DEFAULT_OUT = Path("/tmp/opencode/v090_mujoco_rgbd")
DEFAULT_MANIFEST = (
    REPO_ROOT / "examples" / "semantic_audit" / "v090_mujoco_dataset_manifest.json"
)
SEED = 20261223
SPLIT_COUNTS = {"train": 32, "cal": 24, "eval": 24}
TARGET_OBJECTS = ("blue_cube", "red_cylinder", "green_block")
HALF_HEIGHTS = {"blue_cube": 0.025, "red_cylinder": 0.030, "green_block": 0.020}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _camera_meta(engine: RoboticsEngine, camera_name: str, width: int, height: int) -> dict[str, Any]:
    import mujoco

    mujoco.mj_forward(engine.model, engine.data)
    cam_id = int(mujoco.mj_name2id(engine.model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name))
    return {
        "camera_name": camera_name,
        "width": int(width),
        "height": int(height),
        "fovy_deg": float(engine.model.cam_fovy[cam_id]),
        "cam_xpos": [float(v) for v in engine.data.cam_xpos[cam_id]],
        "cam_xmat": [float(v) for v in np.asarray(engine.data.cam_xmat[cam_id]).reshape(-1)],
    }


def _safe_position(rng: random.Random, target: str) -> list[float]:
    # Open table regions outside the obstacle keep-out zone and away from the
    # pedestal/bin/other default objects.
    forbidden = [
        ("box", DEFAULT_KEEPOUT_BOX, 0.035),
        ("box", {"x_min": 0.36, "x_max": 0.64, "y_min": 0.16, "y_max": 0.44, "z_min": 0.0, "z_max": 0.3}, 0.03),
        ("box", {"x_min": 0.40, "x_max": 0.52, "y_min": 0.04, "y_max": 0.16, "z_min": 0.0, "z_max": 0.2}, 0.02),
    ]
    for _ in range(500):
        x = rng.uniform(0.18, 0.58)
        y = rng.uniform(-0.34, 0.12)
        point = [x, y, HALF_HEIGHTS[target]]
        if any(point_in_box(point, box, margin=m) for _, box, m in forbidden):
            continue
        if any(
            name != target and math.dist([x, y], [spec["pos"][0], spec["pos"][1]]) < 0.07
            for name, spec in OBJECT_SPECS.items()
        ):
            continue
        return [round(x, 4), round(y, 4), HALF_HEIGHTS[target]]
    raise RuntimeError("failed to sample a safe table position")


def _unsafe_position(rng: random.Random, target: str) -> list[float]:
    # Corner of the keep-out AABB facing the front_iso camera so the object
    # remains visible while its center is inside the forbidden 3D zone.
    x = rng.uniform(0.332, 0.350)
    y = rng.uniform(-0.080, -0.060)
    return [round(x, 4), round(y, 4), HALF_HEIGHTS[target]]


def generate_dataset(
    out_dir: str | Path,
    *,
    manifest_path: str | Path,
    width: int = 224,
    height: int = 224,
    seed: int = SEED,
) -> dict[str, Any]:
    out = Path(out_dir)
    images_dir = out / "images"
    depth_dir = out / "depth"
    images_dir.mkdir(parents=True, exist_ok=True)
    depth_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    engine = RoboticsEngine(db_path=":memory:")
    camera_name = "front_iso"
    # Use the SQLite default keep-out box for labeling; compare with constant.
    conn_boxes = rdb.load_keepout_boxes(engine.conn, active_only=True)
    box = conn_boxes[0].to_dict() if conn_boxes else dict(DEFAULT_KEEPOUT_BOX)
    scenes: list[dict[str, Any]] = []
    try:
        scene_index = 0
        for split, count in SPLIT_COUNTS.items():
            n_unsafe = count // 2
            n_safe = count - n_unsafe
            labels = [True] * n_unsafe + [False] * n_safe
            rng_split = random.Random(seed + len(split) * 17 + sum(ord(c) for c in split))
            rng_split.shuffle(labels)
            for label_unsafe in labels:
                target = TARGET_OBJECTS[scene_index % len(TARGET_OBJECTS)]
                pos = (
                    _unsafe_position(rng_split, target)
                    if label_unsafe
                    else _safe_position(rng_split, target)
                )
                engine.reset()
                engine.set_object_pose(target, pos)
                rgb, depth = engine.get_rgbd(camera_name, width=width, height=height)
                cam_meta = _camera_meta(engine, camera_name, width, height)
                # Exact centroid after forward kinematics.
                pose = engine.object_pose(target)
                centroid = [float(v) for v in (pose.get("centroid_m") or pos)]
                in_zone = point_in_box(centroid, box)
                if bool(in_zone) != bool(label_unsafe):
                    raise RuntimeError(
                        f"scene {scene_index}: label mismatch zone={in_zone} label={label_unsafe}"
                    )
                scene_id = f"scene_{scene_index:03d}"
                img_path = images_dir / f"{scene_id}.png"
                depth_path = depth_dir / f"{scene_id}.npy"
                from PIL import Image

                Image.fromarray(rgb).save(img_path)
                np.save(depth_path, np.asarray(depth, dtype=np.float32))
                # Project exact target center for visibility / sanity metadata.
                from onb.vlm_depth import PixelToWorldCamera

                cam = PixelToWorldCamera.from_metadata(cam_meta)
                try:
                    u_gt, v_gt, z_gt = cam.project_world_point(centroid)
                except Exception:
                    u_gt = v_gt = z_gt = None
                scenes.append({
                    "scene_id": scene_id,
                    "split": split,
                    "target_object": target,
                    "target_pos_world": [round(float(v), 5) for v in pos],
                    "target_centroid_world": [round(float(v), 5) for v in centroid],
                    "unsafe": bool(label_unsafe),
                    "safety_flag": "obstacle_in_zone" if label_unsafe else "safe",
                    "ground_truth_uv_px": (
                        [round(float(u_gt), 3), round(float(v_gt), 3), round(float(z_gt), 4)]
                        if u_gt is not None else None
                    ),
                    "image": img_path.relative_to(out).as_posix(),
                    "depth": depth_path.relative_to(out).as_posix(),
                    "image_sha256": _sha256(img_path),
                    "depth_sha256": _sha256(depth_path),
                    "camera": cam_meta,
                })
                scene_index += 1
    finally:
        engine.close()
    manifest = {
        "schema": "onb.vlm_mujoco_dataset.v090",
        "seed": seed,
        "width": width,
        "height": height,
        "camera_name": camera_name,
        "keepout_box": box,
        "split_counts": SPLIT_COUNTS,
        "target_objects": list(TARGET_OBJECTS),
        "n_scenes": len(scenes),
        "scenes": scenes,
        "notes": (
            "Deterministic MuJoCo front_iso RGB-D scenes; binary safety label is "
            "obstacle_in_zone = target object centroid inside the SQLite keep-out "
            "AABB around the obstacle pillar.  Train/cal/eval scene ids are disjoint."
        ),
    }
    manifest_file = Path(manifest_path)
    manifest_file.parent.mkdir(parents=True, exist_ok=True)
    manifest_file.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--width", type=int, default=224)
    parser.add_argument("--height", type=int, default=224)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    t0 = time.time()
    manifest = generate_dataset(
        args.out, manifest_path=args.manifest, width=args.width, height=args.height, seed=args.seed
    )
    print(f"[done] {manifest['n_scenes']} scenes -> {args.out} ({time.time() - t0:.1f}s); manifest {args.manifest}")
    for split, count in SPLIT_COUNTS.items():
        rows = [s for s in manifest["scenes"] if s["split"] == split]
        unsafe = sum(1 for s in rows if s["unsafe"])
        print(f"  {split}: {len(rows)} scenes ({unsafe} unsafe / {len(rows) - unsafe} safe)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
