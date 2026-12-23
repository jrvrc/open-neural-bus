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




def clamp_bbox_pixels(
    bbox: Sequence[float],
    width: int,
    height: int,
) -> tuple[float, float, float, float]:
    """Order/clamp a pixel-space ``(x1, y1, x2, y2)`` box to image bounds."""
    x1, y1, x2, y2 = (float(v) for v in bbox)
    if x1 > x2:
        x1, x2 = x2, x1
    if y1 > y2:
        y1, y2 = y2, y1
    x1 = max(0.0, min(float(width - 1), x1))
    x2 = max(0.0, min(float(width - 1), x2))
    y1 = max(0.0, min(float(height - 1), y1))
    y2 = max(0.0, min(float(height - 1), y2))
    return x1, y1, x2, y2


def inner_box_median_depth(
    depth: np.ndarray,
    bbox_px: Sequence[float],
    *,
    inset: float = 0.35,
    min_size: int = 1,
    max_depth_m: float = 50.0,
) -> float:
    """Median valid metric depth inside the inset (inner) part of a 2D box.

    Sampling the central inset avoids background-wall/floor depth bleed at the
    edges of a loose box around a small object.  Tiny boxes always retain at
    least a ``min_size x min_size`` centre patch.
    """
    arr = np.asarray(depth, dtype=float)
    if arr.ndim != 2 or arr.size == 0:
        return 0.0
    h, w = arr.shape
    x1, y1, x2, y2 = clamp_bbox_pixels(bbox_px, w, h)
    bw = max(0.0, x2 - x1)
    bh = max(0.0, y2 - y1)
    frac = max(0.0, min(0.49, float(inset)))
    ix1 = x1 + bw * frac
    ix2 = x2 - bw * frac
    iy1 = y1 + bh * frac
    iy2 = y2 - bh * frac
    c0 = int(round(ix1))
    c1 = int(round(ix2))
    r0 = int(round(iy1))
    r1 = int(round(iy2))
    if c1 - c0 + 1 < min_size:
        cx = int(round(0.5 * (x1 + x2)))
        c0 = max(0, cx - (min_size - 1) // 2)
        c1 = min(w - 1, c0 + min_size - 1)
    if r1 - r0 + 1 < min_size:
        cy = int(round(0.5 * (y1 + y2)))
        r0 = max(0, cy - (min_size - 1) // 2)
        r1 = min(h - 1, r0 + min_size - 1)
    c0 = max(0, min(w - 1, c0))
    c1 = max(c0, min(w - 1, c1))
    r0 = max(0, min(h - 1, r0))
    r1 = max(r0, min(h - 1, r1))
    patch = arr[r0 : r1 + 1, c0 : c1 + 1].reshape(-1)
    patch = patch[np.isfinite(patch) & (patch > 0.0) & (patch < max_depth_m)]
    if patch.size == 0:
        return 0.0
    return float(np.median(patch))


def bbox_center_px(bbox_px: Sequence[float]) -> tuple[float, float]:
    x1, y1, x2, y2 = (float(v) for v in bbox_px)
    return 0.5 * (x1 + x2), 0.5 * (y1 + y2)


# ---------------------------------------------------------------------------
# v0.9.1: generic crop geometry, optional sanity gate, surface-offset helpers
# ---------------------------------------------------------------------------

GROUNDING_GROUNDED = "GROUNDED"
GROUNDING_UNCERTAIN = "GROUNDING_UNCERTAIN"

_COLOR_HINTS = (
    "red", "green", "blue", "yellow", "orange", "purple", "violet",
    "cyan", "magenta", "pink", "brown", "black", "white", "gray", "grey",
)


def adaptive_crop_window(
    bbox_px: Sequence[float],
    width: int,
    height: int,
    *,
    margin_factor: float = 2.0,
    min_half: float = 24.0,
    min_span: float = 16.0,
) -> tuple[float, float, float, float]:
    """Return a clamped pixel crop window centered on ``bbox_px``.

    ``margin_factor`` multiplies the larger box side to set the half-window;
    ``min_half`` guarantees enough context even for a tiny first-stage box.
    The v0.9.0 baseline is ``margin_factor=2.0, min_half=24.0``.
    """
    w, h = int(width), int(height)
    if w <= 0 or h <= 0:
        raise ValueError("render width and height must be positive")
    x1, y1, x2, y2 = clamp_bbox_pixels(bbox_px, w, h)
    cx, cy = bbox_center_px((x1, y1, x2, y2))
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    half = max(float(min_half), float(margin_factor) * max(bw, bh))
    cx0 = max(0.0, cx - half)
    cx1 = min(float(w - 1), cx + half)
    cy0 = max(0.0, cy - half)
    cy1 = min(float(h - 1), cy + half)
    if cx1 - cx0 < float(min_span):
        cx0, cx1 = 0.0, float(w - 1)
    if cy1 - cy0 < float(min_span):
        cy0, cy1 = 0.0, float(h - 1)
    return (float(cx0), float(cy0), float(cx1), float(cy1))


def color_hint_from_phrase(phrase: str) -> Optional[str]:
    """Extract a generic color hint (e.g. ``"green"``) from an object phrase."""
    import re

    tokens = re.findall(r"[a-z]+", str(phrase).lower())
    for token in tokens:
        if token in _COLOR_HINTS:
            return "gray" if token == "grey" else token
    return None


def target_color_mask(rgb: np.ndarray, color_hint: Optional[str]) -> np.ndarray:
    """Offline RGB color mask for an optional caller-supplied color hint.

    This is a simple, dependency-free HSV-like RGB heuristic used only for the
    optional sanity gate; it is never required for projection/depth math and
    returns an all-False mask when no recognized hint is supplied.
    """
    arr = np.asarray(rgb)
    if arr.ndim != 3 or arr.shape[2] < 3:
        return np.zeros(arr.shape[:2], dtype=bool)
    r = arr[..., 0].astype(float)
    g = arr[..., 1].astype(float)
    b = arr[..., 2].astype(float)
    hint = (color_hint or "").lower().strip()
    if hint == "green":
        return (g > 70.0) & (g > 1.4 * r) & (g > 1.2 * b)
    if hint == "blue":
        return (b > 70.0) & (b > 1.5 * r) & (b > 1.2 * g)
    if hint == "red":
        return (r > 70.0) & (r > 1.5 * g) & (r > 1.5 * b)
    if hint == "yellow":
        return (r > 80.0) & (g > 80.0) & (b < 0.6 * np.minimum(r, g))
    if hint == "orange":
        return (r > 100.0) & (g > 35.0) & (g < 0.8 * r) & (b < 0.6 * r)
    if hint in ("purple", "violet"):
        return (r > 55.0) & (b > 55.0) & (b > 1.2 * g) & (r > 1.15 * g)
    if hint == "cyan":
        return (g > 80.0) & (b > 80.0) & (r < 0.75 * np.minimum(g, b))
    if hint in ("magenta", "pink"):
        return (r > 80.0) & (b > 80.0) & (g < 0.8 * np.minimum(r, b))
    if hint == "brown":
        return (r > 55.0) & (g > 25.0) & (g < 0.8 * r) & (b < 0.65 * r)
    if hint == "black":
        return np.maximum(np.maximum(r, g), b) < 55.0
    if hint == "white":
        return np.minimum(np.minimum(r, g), b) > 200.0
    if hint == "gray":
        return (np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b) < 28.0) & (r > 55.0) & (r < 200.0)
    return np.zeros(r.shape, dtype=bool)


def box_area_fraction(
    bbox_px: Sequence[float],
    width: int,
    height: int,
) -> float:
    """Fraction of the image area covered by the clamped box."""
    w, h = int(width), int(height)
    if w <= 0 or h <= 0:
        return 0.0
    x1, y1, x2, y2 = clamp_bbox_pixels(bbox_px, w, h)
    bw = max(0.0, x2 - x1 + 1.0)
    bh = max(0.0, y2 - y1 + 1.0)
    return float((bw * bh) / float(w * h))


def box_depth_contrast_m(
    depth: np.ndarray,
    bbox_px: Sequence[float],
    *,
    pad: Optional[float] = None,
    inset: float = 0.35,
) -> dict[str, Any]:
    """Compare inner-box metric depth with a surrounding ring depth median.

    Positive ``foreground_contrast_m`` means the box interior is closer to the
    camera than its surrounding ring (foreground object vs background plane).
    """
    arr = np.asarray(depth, dtype=float)
    if arr.ndim != 2 or arr.size == 0:
        return {"inner_depth_m": 0.0, "ring_depth_m": 0.0, "foreground_contrast_m": 0.0}
    h, w = arr.shape
    x1, y1, x2, y2 = clamp_bbox_pixels(bbox_px, w, h)
    inner = inner_box_median_depth(arr, (x1, y1, x2, y2), inset=inset)
    bw = max(0.0, x2 - x1)
    bh = max(0.0, y2 - y1)
    pad_px = max(2.0, 0.5 * max(bw, bh)) if pad is None else float(pad)
    ox1 = max(0, int(round(x1 - pad_px)))
    oy1 = max(0, int(round(y1 - pad_px)))
    ox2 = min(w - 1, int(round(x2 + pad_px)))
    oy2 = min(h - 1, int(round(y2 + pad_px)))
    outer = arr[oy1 : oy2 + 1, ox1 : ox2 + 1]
    ring_mask = np.ones(outer.shape, dtype=bool)
    ix1 = max(0, int(round(x1)) - ox1)
    iy1 = max(0, int(round(y1)) - oy1)
    ix2 = min(outer.shape[1], int(round(x2)) - ox1 + 1)
    iy2 = min(outer.shape[0], int(round(y2)) - oy1 + 1)
    ring_mask[iy1:iy2, ix1:ix2] = False
    vals = outer[ring_mask & np.isfinite(outer) & (outer > 0.0) & (outer < 50.0)]
    ring = float(np.median(vals)) if vals.size else 0.0
    contrast = float(ring - inner) if ring > 0.0 and inner > 0.0 else 0.0
    return {
        "inner_depth_m": float(inner),
        "ring_depth_m": float(ring),
        "foreground_contrast_m": contrast,
    }


def evaluate_grounding_sanity_gate(
    bbox_px: Sequence[float],
    depth: np.ndarray,
    *,
    width: int,
    height: int,
    rgb: Optional[np.ndarray] = None,
    color_hint: Optional[str] = None,
    max_area_fraction: Optional[float] = None,
    min_color_fraction: Optional[float] = None,
    min_depth_contrast_m: Optional[float] = None,
    min_box_side_px: float = 2.0,
) -> dict[str, Any]:
    """Optional deterministic sanity gate for a 2D grounding box.

    Returns a status of ``GROUNDED`` or ``GROUNDING_UNCERTAIN``.  Thresholds
    are optional: omitting them disables that check.  The color check only runs
    when the caller supplies a recognized ``color_hint`` and an RGB image, so
    it is strictly optional and reported separately from raw model metrics.
    """
    w, h = int(width), int(height)
    x1, y1, x2, y2 = clamp_bbox_pixels(bbox_px, w, h)
    bw = max(0.0, x2 - x1)
    bh = max(0.0, y2 - y1)
    reasons: list[str] = []
    if (bw + 1.0) < float(min_box_side_px) or (bh + 1.0) < float(min_box_side_px):
        reasons.append("degenerate_box")
    area_frac = box_area_fraction((x1, y1, x2, y2), w, h)
    if max_area_fraction is not None and area_frac > float(max_area_fraction):
        reasons.append("box_too_large")
    color_frac: Optional[float] = None
    color_checked = False
    if rgb is not None and color_hint:
        hint = str(color_hint).lower().strip()
        if hint in _COLOR_HINTS:
            color_checked = True
            mask = target_color_mask(rgb, hint)
            ix1 = max(0, int(round(x1)))
            iy1 = max(0, int(round(y1)))
            ix2 = min(w - 1, int(round(x2)))
            iy2 = min(h - 1, int(round(y2)))
            sub = mask[iy1 : iy2 + 1, ix1 : ix2 + 1]
            color_frac = float(sub.mean()) if sub.size else 0.0
            if min_color_fraction is not None and color_frac < float(min_color_fraction):
                reasons.append("target_color_absent")
    depth_stats = box_depth_contrast_m(np.asarray(depth), (x1, y1, x2, y2))
    if depth_stats["inner_depth_m"] <= 0.0:
        reasons.append("invalid_depth")
    contrast_checked = False
    if min_depth_contrast_m is not None:
        contrast_checked = True
        if depth_stats["foreground_contrast_m"] < float(min_depth_contrast_m):
            reasons.append("no_foreground_depth_contrast")
    ok = len(reasons) == 0
    return {
        "status": GROUNDING_GROUNDED if ok else GROUNDING_UNCERTAIN,
        "ok": bool(ok),
        "reasons": reasons,
        "box_area_fraction": area_frac,
        "color_hint": color_hint,
        "color_checked": bool(color_checked),
        "color_fraction": color_frac,
        "depth_contrast_checked": bool(contrast_checked),
        "foreground_contrast_m": float(depth_stats["foreground_contrast_m"]),
        "inner_depth_m": float(depth_stats["inner_depth_m"]),
    }


def bbox_surface_offset_m(
    bbox_px: Sequence[float],
    depth_m: float,
    camera: "PixelToWorldCamera",
    *,
    max_offset_m: float = 0.15,
) -> float:
    """Heuristic front-surface-to-centroid offset along the viewing ray.

    Estimates the metric width of the box from its pixel width and depth and
    returns half of that width (clamped to ``max_offset_m``).  This is an
    optional geometric diagnostic reported separately from raw surface depth.
    """
    d = float(depth_m)
    if not math.isfinite(d) or d <= 0.0:
        return 0.0
    h = int(camera.height)
    if h <= 0 or not math.isfinite(camera.fovy_deg) or camera.fovy_deg <= 0.0:
        return 0.0
    focal = (0.5 * h) / math.tan(math.radians(camera.fovy_deg) * 0.5)
    x1, _, x2, _ = clamp_bbox_pixels(bbox_px, camera.width, camera.height)
    width_px = max(0.0, float(x2 - x1))
    width_m = width_px * d / focal
    return float(max(0.0, min(float(max_offset_m), 0.5 * width_m)))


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
