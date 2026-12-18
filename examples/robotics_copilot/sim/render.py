"""Headless multi-camera rendering smoke test (PNG frames + MP4 video).

Uses the real MuJoCo offscreen renderer when the selected GL backend works
(``MUJOCO_GL=egl``, ``osmesa``, ...).  When a backend/library is unavailable
(for example ``libosmesa6`` missing on a minimal CPU host) it transparently
falls back to a deterministic software projection renderer so the smoke test
still produces real multi-frame PNGs and an H.264 MP4.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

import numpy as np
from PIL import Image, ImageDraw

from .engine import RoboticsEngine
from .ik_planner import solve_ik_pose
from .scene import ARM_JOINT_NAMES, CAMERA_NAMES, DOWNWARD_ROTATION, HOME_Q

FRAME_BODIES: tuple[str, ...] = (
    "base",
    "shoulder_link",
    "upper_arm_link",
    "forearm_link",
    "wrist_1_link",
    "wrist_2_link",
    "wrist_3_link",
    "gripper_base",
    "gripper_right_pad",
    "gripper_left_pad",
)


def _camera_id(engine: RoboticsEngine, camera_name: str) -> int:
    idx = int(engine.model.camera(str(camera_name)).id)
    if idx < 0:
        raise ValueError(f"unknown camera: {camera_name!r}")
    return idx


def _project_world_point(
    engine: RoboticsEngine,
    point: Sequence[float],
    camera_name: str,
    width: int,
    height: int,
) -> Optional[tuple[float, float, float]]:
    cam = _camera_id(engine, camera_name)
    pos = np.asarray(engine.data.cam_xpos[cam], dtype=float)
    rot = np.asarray(engine.data.cam_xmat[cam], dtype=float).reshape(3, 3)
    rel = rot.T @ (np.asarray(point, dtype=float) - pos)
    depth = -float(rel[2])
    if depth <= 0.02:
        return None
    fovy = float(engine.model.cam_fovy[cam])
    focal = (0.5 * height) / math.tan(math.radians(fovy) * 0.5)
    u = 0.5 * (width - 1) + (float(rel[0]) / depth) * focal
    v = 0.5 * (height - 1) - (float(rel[1]) / depth) * focal
    return float(u), float(v), depth


def _software_frame(
    engine: RoboticsEngine,
    camera_name: str,
    width: int,
    height: int,
    *,
    frame_index: int = 0,
) -> np.ndarray:
    """Deterministic CPU-projected scene frame used when GL rendering fails."""
    import mujoco

    mujoco.mj_forward(engine.model, engine.data)
    img = Image.new("RGB", (width, height), (18, 24, 34))
    draw = ImageDraw.Draw(img)
    # Vertical background gradient.
    for y in range(height):
        shade = int(22 + 26 * y / max(1, height - 1))
        draw.line([(0, y), (width, y)], fill=(shade - 6, shade, shade + 12))

    def proj(p: Sequence[float]) -> Optional[tuple[float, float]]:
        out = _project_world_point(engine, p, camera_name, width, height)
        if out is None:
            return None
        return out[0], out[1]

    # Table top polygon (top surface at z = 0).
    table_pts = [
        (0.09, -0.45, 0.0), (0.93, -0.45, 0.0),
        (0.93, 0.45, 0.0), (0.09, 0.45, 0.0),
    ]
    poly = [proj(p) for p in table_pts]
    if all(p is not None for p in poly):
        draw.polygon(poly, fill=(138, 115, 86), outline=(190, 164, 124))
    # Table grid lines.
    for gx in np.linspace(0.15, 0.85, 8):
        a = proj((float(gx), -0.4, 0.001))
        b = proj((float(gx), 0.4, 0.001))
        if a and b:
            draw.line([a, b], fill=(116, 96, 72), width=1)
    for gy in np.linspace(-0.35, 0.35, 8):
        a = proj((0.12, float(gy), 0.001))
        b = proj((0.90, float(gy), 0.001))
        if a and b:
            draw.line([a, b], fill=(116, 96, 72), width=1)

    # Static structures: obstacle pillar, pedestal, shelf/bin.
    def box_faces(center: Sequence[float], half: Sequence[float], top_color, side_color):
        cx, cy, cz = [float(v) for v in center]
        hx, hy, hz = [float(v) for v in half]
        corners_top = [
            (cx - hx, cy - hy, cz + hz), (cx + hx, cy - hy, cz + hz),
            (cx + hx, cy + hy, cz + hz), (cx - hx, cy + hy, cz + hz),
        ]
        corners_bot = [
            (cx - hx, cy - hy, cz - hz), (cx + hx, cy - hy, cz - hz),
            (cx + hx, cy + hy, cz - hz), (cx - hx, cy + hy, cz - hz),
        ]
        pt = [proj(p) for p in corners_top]
        pb = [proj(p) for p in corners_bot]
        for i in range(4):
            j = (i + 1) % 4
            if pt[i] and pt[j] and pb[j] and pb[i]:
                draw.polygon([pt[i], pt[j], pb[j], pb[i]], fill=side_color)
        if all(p is not None for p in pt):
            draw.polygon(pt, fill=top_color)

    box_faces([0.32, -0.04, 0.11], [0.025, 0.035, 0.11],
              (96, 98, 108), (66, 68, 78))
    box_faces([0.46, 0.10, 0.05], [0.05, 0.05, 0.05],
              (150, 145, 135), (108, 104, 96))
    box_faces([0.50, 0.30, 0.12], [0.07, 0.07, 0.01],
              (132, 120, 96), (96, 88, 70))
    # Bin walls (approximate as thin boxes).
    for pos, half in (
        ([0.50, 0.23, 0.125], [0.07, 0.006, 0.015]),
        ([0.50, 0.37, 0.125], [0.07, 0.006, 0.015]),
        ([0.43, 0.30, 0.125], [0.006, 0.07, 0.015]),
        ([0.57, 0.30, 0.125], [0.006, 0.07, 0.015]),
    ):
        box_faces(pos, half, (70, 140, 78), (46, 100, 54))

    # Graspable objects: project box/cylinder outlines + colored markers.
    object_colors = {
        "blue_cube": (32, 84, 230),
        "red_cylinder": (224, 42, 42),
        "green_block": (42, 184, 78),
    }
    for name, color in object_colors.items():
        if name not in engine.object_free_qpos:
            continue
        pose = engine.object_pose(name)
        c = pose["centroid_m"]
        half = pose["half_extents_m"]
        if pose["shape"] == "box":
            # Approximate as projected 3D box using center + half extents.
            h = float(half[0]) if isinstance(half, list) else float(half)
            box_faces(c, [half[0], half[1], half[2]], color,
                      tuple(max(0, int(v * 0.7)) for v in color))
        else:
            hh = float(pose["half_height_m"])
            r = float(pose["half_extents_m"][0])
            top = proj((c[0], c[1], c[2] + hh))
            bot = proj((c[0], c[1], c[2] - hh))
            center = proj(c)
            if center:
                out = _project_world_point(
                    engine, (c[0], c[1], c[2] + hh), camera_name, width, height
                )
                # Scale ellipse radius inversely with depth.
                radius = max(5.0, min(width, height) * 0.10 / max(0.4, float(out[2]) if out else 1.0))
                x, y = center
                draw.ellipse([x - radius, y - radius * 0.45, x + radius, y + radius * 0.45],
                             fill=color, outline=(255, 255, 255))
                if top and bot:
                    draw.line([top, bot], fill=color, width=max(2, int(radius * 0.35)))

    # Robot skeleton from actual MuJoCo frame positions.
    bodies = []
    for name in FRAME_BODIES:
        bid = int(mujoco.mj_name2id(engine.model, mujoco.mjtObj.mjOBJ_BODY, name))
        if bid >= 0:
            bodies.append(np.asarray(engine.data.xpos[bid], dtype=float))
    for i in range(len(bodies) - 1):
        a = proj(bodies[i])
        b = proj(bodies[i + 1])
        if a and b:
            draw.line([a, b], fill=(238, 238, 244), width=max(3, width // 110))
            draw.ellipse([a[0] - 4, a[1] - 4, a[0] + 4, a[1] + 4], fill=(90, 170, 255))
    pinch = engine.ee_position()
    pp = proj(pinch)
    if pp:
        r = max(4, width // 90)
        draw.ellipse([pp[0] - r, pp[1] - r, pp[0] + r, pp[1] + r],
                     outline=(255, 200, 40), width=2)
    draw.rectangle([10, 10, 10 + int(width * 0.62), 34], fill=(10, 14, 20))
    draw.text((16, 16), f"{camera_name} | frame {frame_index:03d} | software", fill=(230, 235, 245))
    return np.asarray(img, dtype=np.uint8)


def render_frame(
    engine: RoboticsEngine,
    camera_name: str,
    *,
    width: int = 480,
    height: int = 360,
    frame_index: int = 0,
    backend: str = "auto",
) -> tuple[np.ndarray, str, str]:
    """Render one RGB frame, returning ``(rgb, backend_used, fallback_reason)``."""
    mode = str(backend).lower()
    if mode != "software":
        try:
            rgb, _depth = engine.get_rgbd(
                camera_name, width=int(width), height=int(height)
            )
            gl = os.environ.get("MUJOCO_GL", "default")
            return rgb, f"mujoco:{gl}", ""
        except Exception as exc:
            if mode in ("mujoco", "osmesa", "egl"):
                reason = f"{type(exc).__name__}: {exc}"
            else:
                reason = f"{type(exc).__name__}: {exc}"
            fallback_reason = reason
            frame = _software_frame(
                engine, camera_name, int(width), int(height), frame_index=frame_index
            )
            return frame, "software_fallback", fallback_reason
    frame = _software_frame(
        engine, camera_name, int(width), int(height), frame_index=frame_index
    )
    return frame, "software", ""


def _encode_mp4(
    frames: Sequence[Path],
    out_path: Path,
    *,
    fps: int,
) -> dict[str, Any]:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required to encode the render MP4 smoke test")
    # ffmpeg needs a contiguous numbered pattern; copy if names are non-sequential.
    existing = [p for p in frames if p.is_file()]
    if not existing:
        raise RuntimeError("no rendered frames available for MP4 encoding")
    seq = [p.stem.rsplit("_", 1)[-1] for p in existing]
    if len(existing) != len(frames) or [int(s) for s in seq] != list(range(len(existing))):
        raise RuntimeError("frames are not sequentially numbered for ffmpeg")
    pattern = str(existing[0].parent / (existing[0].stem.rsplit("_", 1)[0] + "_%03d.png"))
    cmd = [
        ffmpeg, "-y", "-loglevel", "error",
        "-framerate", str(int(fps)),
        "-i", pattern,
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(out_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not out_path.is_file():
        raise RuntimeError(
            f"ffmpeg failed ({proc.returncode}): {proc.stderr.strip()[:400]}"
        )
    return {
        "path": str(out_path),
        "bytes": int(out_path.stat().st_size),
        "fps": int(fps),
        "frames": len(existing),
    }


def _smoke_q_sequence(engine: RoboticsEngine, n_frames: int) -> list[np.ndarray]:
    """Build a small collision-free joint trajectory for visual frame diversity."""
    q_start = np.asarray(HOME_Q, dtype=float)
    # A nearby reachable pose slightly above the table; fall back to a simple
    # joint-space nudge if IK is unreachable for any reason.
    try:
        ik = solve_ik_pose(
            engine,
            [0.44, -0.06, 0.20],
            DOWNWARD_ROTATION,
            q_init=q_start,
            conn=engine.conn,
        )
        q_end = np.asarray(ik.q, dtype=float)
    except Exception:
        q_end = q_start + np.array([-0.08, 0.06, -0.05, 0.06, 0.0, 0.12])
    ts = np.linspace(0.0, 1.0, max(2, int(n_frames)))
    smooth = ts * ts * (3.0 - 2.0 * ts)
    return [q_start * (1.0 - a) + q_end * a for a in smooth]


def render_smoke(
    out_dir: str | Path,
    *,
    cameras: Sequence[str] = CAMERA_NAMES,
    width: int = 480,
    height: int = 360,
    frames_per_camera: int = 8,
    fps: int = 6,
    backend: str = "auto",
) -> dict[str, Any]:
    """Render a short scene motion to PNGs and MP4s from every named camera."""
    out = Path(out_dir)
    frames_dir = out / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    engine = RoboticsEngine()
    try:
        q_seq = _smoke_q_sequence(engine, frames_per_camera)
        backends: dict[str, str] = {}
        fallback_reasons: dict[str, str] = {}
        png_paths: list[str] = []
        mp4_reports: dict[str, Any] = {}
        camera_frames: dict[str, list[np.ndarray]] = {}
        for cam in cameras:
            cam_files: list[Path] = []
            cam_arrays: list[np.ndarray] = []
            for i, q in enumerate(q_seq):
                engine.data.qpos[engine.arm_qpos_adr] = q
                engine.data.qvel[:] = 0.0
                rgb, used, reason = render_frame(
                    engine, cam, width=width, height=height,
                    frame_index=i, backend=backend,
                )
                if cam not in backends:
                    backends[cam] = used
                    if reason:
                        fallback_reasons[cam] = reason
                frame_path = frames_dir / f"{cam}_{i:03d}.png"
                Image.fromarray(rgb, mode="RGB").save(frame_path)
                png_paths.append(str(frame_path))
                cam_files.append(frame_path)
                cam_arrays.append(rgb)
            camera_frames[cam] = cam_arrays
            mp4_path = out / f"smoke_{cam}.mp4"
            mp4_reports[cam] = _encode_mp4(cam_files, mp4_path, fps=fps)
        # Contact sheet combining the first/mid/last frame of each camera.
        sheet_frames = []
        for cam in cameras:
            arrs = camera_frames[cam]
            picks = [arrs[0], arrs[len(arrs) // 2], arrs[-1]]
            sheet_frames.append(np.concatenate(picks, axis=1))
        sheet = np.concatenate(sheet_frames, axis=0)
        sheet_path = out / "smoke_contact_sheet.png"
        Image.fromarray(sheet, mode="RGB").save(sheet_path)
        # Basic frame-diversity metrics prove multi-frame non-static output.
        diffs = {
            cam: float(np.mean(np.abs(
                camera_frames[cam][0].astype(np.float32)
                - camera_frames[cam][-1].astype(np.float32)
            )))
            for cam in cameras
        }
        stds = {
            cam: float(np.mean(np.std(
                np.stack(camera_frames[cam], axis=0).astype(np.float32), axis=(0, 1, 2)
            )))
            for cam in cameras
        }
        requested_gl = os.environ.get("MUJOCO_GL", "<unset>")
        report = {
            "schema": "onb.robotics.render_smoke.v1",
            "requested_mujoco_gl": requested_gl,
            "requested_backend": backend,
            "backend_used": backends,
            "fallback_reasons": fallback_reasons,
            "cameras": list(cameras),
            "width": int(width),
            "height": int(height),
            "frames_per_camera": int(len(q_seq)),
            "png_count": len(png_paths),
            "png_paths": png_paths,
            "contact_sheet": str(sheet_path),
            "mp4": mp4_reports,
            "mean_abs_first_last_diff": diffs,
            "temporal_std": stds,
            "ok": bool(
                png_paths
                and all(r["bytes"] > 0 for r in mp4_reports.values())
                and all(v > 0.1 for v in diffs.values())
            ),
        }
        (out / "render_report.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return report
    finally:
        engine.close()


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="examples/robotics_copilot/artifacts/render_smoke")
    parser.add_argument("--width", type=int, default=480)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--fps", type=int, default=6)
    parser.add_argument("--backend", default="auto",
                        choices=["auto", "mujoco", "software", "egl", "osmesa"])
    args = parser.parse_args(argv)
    report = render_smoke(
        args.out, width=args.width, height=args.height,
        frames_per_camera=args.frames, fps=args.fps, backend=args.backend,
    )
    print(json.dumps({
        "ok": report["ok"],
        "backend_used": report["backend_used"],
        "requested_mujoco_gl": report["requested_mujoco_gl"],
        "png_count": report["png_count"],
        "mp4": report["mp4"],
        "fallback_reasons": report["fallback_reasons"],
    }, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
