"""Metric-depth back-projection and visual-safety dataset helpers (v0.9.0).

The back-projection math mirrors
``examples.robotics_copilot.sim.engine.RoboticsEngine.pixel_to_world_3d``
exactly (MuJoCo camera convention: -Z forward, +X right, +Y up; top-left image
origin) but works from serialized camera intrinsics/extrinsics so VLM
grounding can be evaluated without loading the MuJoCo scene on GPU hosts.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

DEFAULT_KEEPOUT_BOX = {
    "x_min": 0.285,
    "x_max": 0.355,
    "y_min": -0.085,
    "y_max": 0.005,
    "z_min": 0.000,
    "z_max": 0.230,
    "box_id": "keepout_pillar",
}


@dataclass
class PixelToWorldCamera:
    """Serialized MuJoCo camera matching ``pixel_to_world_3d``."""

    width: int
    height: int
    fovy_deg: float
    cam_xpos: Sequence[float]
    cam_xmat: Sequence[float]

    @classmethod
    def from_metadata(cls, meta: Mapping[str, Any]) -> "PixelToWorldCamera":
        return cls(
            width=int(meta["width"]),
            height=int(meta["height"]),
            fovy_deg=float(meta["fovy_deg"]),
            cam_xpos=list(meta["cam_xpos"]),
            cam_xmat=list(meta["cam_xmat"]),
        )

    def pixel_to_world_3d(
        self,
        u: float,
        v: float,
        depth_m: float,
        camera_name: str = "front_iso",
        *,
        width: Optional[int] = None,
        height: Optional[int] = None,
    ) -> np.ndarray:
        del camera_name
        w = int(width if width is not None else self.width)
        h = int(height if height is not None else self.height)
        if w <= 0 or h <= 0:
            raise ValueError("render width and height must be positive")
        u_f, v_f, d = float(u), float(v), float(depth_m)
        if not all(math.isfinite(x) for x in (u_f, v_f, d)):
            raise ValueError("pixel coordinates and depth must be finite")
        if d <= 0.0:
            raise ValueError("depth_m must be positive")
        if u_f < 0.0 or u_f > w - 1.0 or v_f < 0.0 or v_f > h - 1.0:
            raise ValueError(f"pixel ({u_f}, {v_f}) outside image bounds {w}x{h}")
        if not math.isfinite(self.fovy_deg) or self.fovy_deg <= 0.0:
            raise ValueError("camera has invalid fovy")
        focal = (0.5 * h) / math.tan(math.radians(self.fovy_deg) * 0.5)
        cx = 0.5 * (w - 1)
        cy = 0.5 * (h - 1)
        x_cam = (u_f - cx) / focal * d
        y_cam = (cy - v_f) / focal * d
        z_cam = -d
        pos = np.asarray(self.cam_xpos, dtype=float)
        rot = np.asarray(self.cam_xmat, dtype=float).reshape(3, 3)
        return (pos + rot @ np.array([x_cam, y_cam, z_cam], dtype=float)).astype(float)

    def project_world_point(self, point: Sequence[float]) -> tuple[float, float, float]:
        pos = np.asarray(self.cam_xpos, dtype=float)
        rot = np.asarray(self.cam_xmat, dtype=float).reshape(3, 3)
        rel = rot.T @ (np.asarray(point, dtype=float) - pos)
        depth = -float(rel[2])
        if depth <= 0.02:
            raise ValueError("point is behind camera")
        focal = (0.5 * self.height) / math.tan(math.radians(self.fovy_deg) * 0.5)
        u = 0.5 * (self.width - 1) + (float(rel[0]) / depth) * focal
        v = 0.5 * (self.height - 1) - (float(rel[1]) / depth) * focal
        return float(u), float(v), depth


def pixel_to_world_3d(
    camera: Mapping[str, Any],
    u: float,
    v: float,
    depth_m: float,
    *,
    width: Optional[int] = None,
    height: Optional[int] = None,
) -> np.ndarray:
    return PixelToWorldCamera.from_metadata(camera).pixel_to_world_3d(
        u, v, depth_m, width=width, height=height
    )


def sample_metric_depth(
    depth: np.ndarray,
    u: float,
    v: float,
    *,
    radius: int = 1,
) -> float:
    """Sample a robust metric depth around pixel ``(u, v)`` (median 3x3)."""
    h, w = depth.shape[:2]
    cx = int(round(max(0.0, min(w - 1.0, float(u)))))
    cy = int(round(max(0.0, min(h - 1.0, float(v)))))
    r = max(0, int(radius))
    y0, y1 = max(0, cy - r), min(h, cy + r + 1)
    x0, x1 = max(0, cx - r), min(w, cx + r + 1)
    patch = np.asarray(depth[y0:y1, x0:x1], dtype=float).reshape(-1)
    patch = patch[np.isfinite(patch) & (patch > 0.0) & (patch < 50.0)]
    if patch.size == 0:
        return 0.0
    return float(np.median(patch))


def point_in_box(point: Sequence[float], box: Mapping[str, Any], margin: float = 0.0) -> bool:
    x, y, z = float(point[0]), float(point[1]), float(point[2])
    return (
        float(box["x_min"]) - margin <= x <= float(box["x_max"]) + margin
        and float(box["y_min"]) - margin <= y <= float(box["y_max"]) + margin
        and float(box["z_min"]) - margin <= z <= float(box["z_max"]) + margin
    )


def load_dataset_manifest(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def split_rows(manifest: Mapping[str, Any], split: str) -> list[dict[str, Any]]:
    return [row for row in manifest.get("scenes", []) if row.get("split") == split]
