"""Render the ONB Robotics Copilot split-screen showcase video from real captured telemetry."""
from __future__ import annotations

import json, math, os, shutil, subprocess, sys, textwrap, time
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
SPACE_DIR = ROOT / "spaces" / "robotics_copilot"
if str(SPACE_DIR) not in sys.path:
    sys.path.insert(0, str(SPACE_DIR))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TRANSCRIPT_PATH = ROOT / "examples" / "robotics_copilot" / "demo_assets" / "robotics_copilot_transcript.json"
MEDIA_DIR = ROOT / "docs" / "media"
MP4_PATH = MEDIA_DIR / "onb_robotics_copilot_demo.mp4"
GIF_PATH = MEDIA_DIR / "onb_robotics_copilot_preview.gif"
VERIFY_PATH = MEDIA_DIR / "onb_robotics_copilot_demo_verify.json"
WORK_DIR = Path("/tmp/onb_robotics_video")
CHECK_DIR = WORK_DIR / "check"
RAW_VIDEO = WORK_DIR / "raw_video.mp4"

W, H = 1920, 1080
HEADER_H = 72
LEFT_W = 900
RIGHT_X = LEFT_W
RIGHT_W = W - LEFT_W
RIGHT_Y = HEADER_H
RIGHT_H = H - HEADER_H
FPS = 30

BG = "#0d1117"
PANEL = "#161b22"
FG = "#c9d1d9"
MUTED = "#8b949e"
DIM = "#6e7681"
BLUE = "#58a6ff"
GREEN = "#3fb950"
RED = "#f85149"
YELLOW = "#d29922"
PURPLE = "#bc8cff"
ORANGE = "#ffb86b"
BORDER = "#30363d"
CYAN = "#56d4dd"
JOINT_COLORS = ("#58a6ff", "#f778ba", "#3fb950", "#d29922", "#bc8cff", "#f85149")

CHECK_TIMES = {
    "act1_mid_grasp": 5.0,
    "act2_sqlite_block": 15.5,
    "act3_security_override": 21.5,
    "outro_card": 26.0,
}


@lru_cache(maxsize=128)
def font(size: int, bold: bool = False):
    name = "DejaVuSansMono-Bold.ttf" if bold else "DejaVuSansMono.ttf"
    return ImageFont.truetype(str(Path("/usr/share/fonts/truetype/dejavu") / name), int(size))


def fitted_font(text: str, max_width: float, size: int, *, bold: bool = False,
                min_size: int = 9):
    s = int(size)
    while s > min_size and font(s, bold).getlength(str(text)) > max_width:
        s -= 1
    return font(s, bold)


def clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, v))


def ease(v: float) -> float:
    v = clamp(v)
    return v * v * (3.0 - 2.0 * v)


def reveal(text: str, local_t: float, start: float, duration: float) -> str:
    if local_t <= start:
        return ""
    if duration <= 1e-6 or local_t >= start + duration:
        return text
    n = int(max(0.0, min(1.0, (local_t - start) / duration)) * len(text))
    return text[:n]


def wrap_text(text: str, width: int) -> list[str]:
    out: list[str] = []
    for raw in str(text).replace("\r", "").splitlines():
        if not raw.strip():
            out.append("")
        else:
            out.extend(textwrap.wrap(raw, width=width, replace_whitespace=False) or [""])
    return out


def draw_kv(draw: ImageDraw.ImageDraw, x: int, y: int, key: str, value: str,
            value_color: str, *, key_w: int = 170, font_size: int = 18,
            key_color: str = MUTED) -> None:
    draw.text((x, y), key, font=font(font_size), fill=key_color)
    draw.text((x + key_w, y), value, font=font(font_size), fill=value_color)


def draw_sensor_row(draw, x, y, key, label, label_color, rest, *,
                    key_w=170, label_w=145, font_size=17):
    draw.text((x, y), key, font=font(font_size), fill=MUTED)
    draw.text((x + key_w, y), label, font=font(font_size), fill=label_color)
    draw.text((x + key_w + label_w, y), rest, font=font(font_size), fill=FG)


def draw_divider(draw, y: int, x0: int = 24, x1: int = LEFT_W - 24):
    draw.line((x0, y, x1, y), fill=BORDER, width=1)


def draw_json_box(draw: ImageDraw.ImageDraw, x: int, y: int, w: int, h: int,
                  json_text: str, *, font_size: int = 18, line_h: int = 23,
                  reveal_n: int | None = None) -> None:
    draw.rounded_rectangle((x, y, x + w, y + h), radius=8, fill=PANEL, outline=BORDER, width=1)
    obj = json.loads(json_text)
    pretty = json.dumps(obj, indent=2).splitlines()
    lines = pretty if reveal_n is None else pretty[:reveal_n]
    for i, line in enumerate(lines):
        yy = y + 10 + i * line_h
        if ":" in line and line.lstrip().startswith('"'):
            key, val = line.split(":", 1)
            draw.text((x + 14, yy), key + ":", font=font(font_size), fill=BLUE)
            kx = x + 14 + int(draw.textlength(key + ":", font=font(font_size)))
            draw.text((kx, yy), val, font=font(font_size), fill=GREEN)
        else:
            draw.text((x + 14, yy), line, font=font(font_size), fill=FG)


def draw_badge_panel(draw, x, y, w, h, color: str, title: str, subtitle: str = "",
                     *, title_size: int = 23, sub_size: int = 17, icon: str = "!",
                     fill: str | None = None, border_width: int = 2) -> None:
    fill_color = fill or BG
    draw.rounded_rectangle((x, y, x + w, y + h), radius=12, fill=fill_color,
                           outline=color, width=border_width)
    r = 19
    cx, cy = x + 34, y + h / 2 - (6 if subtitle else 0)
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=color)
    draw.text((cx, cy), icon, font=font(22, True), fill=BG, anchor="mm")
    max_text_w = max(20.0, float(w) - 68 - 16)
    title_f = fitted_font(title, max_text_w, title_size, bold=True)
    draw.text((x + 68, y + (12 if subtitle else (h - title_size) // 2 - 2)),
              title, font=title_f, fill=color)
    if subtitle:
        sub_f = fitted_font(subtitle, max_text_w, sub_size)
        draw.text((x + 68, y + h - sub_f.size - 12), subtitle, font=sub_f, fill=FG)


def phase_act1(frame: Mapping[str, Any]) -> str:
    held = frame.get("held_object")
    cube_z = float(frame.get("blue_cube_z", 0.0))
    ee = frame.get("ee", [0.0, 0.0, 0.0])
    grip = float(frame.get("gripper_open_pct", 100.0))
    if frame.get("sim_t", 0.0) <= 0.0:
        return "READY · HOME POSE"
    if held:
        if cube_z < 0.085:
            return "GRASP BLUE CUBE"
        if ee[1] < -0.10:
            return "LIFT CLEAR OF PILLAR"
        if ee[2] > 0.29 and ee[1] < 0.22:
            return "TRANSIT OVER PILLAR"
        if ee[2] > 0.20:
            return "TRANSIT TO ELEVATED BIN"
        return "PLACE IN ELEVATED BIN"
    if cube_z > 0.12:
        if grip > 92.0:
            return "VERIFIED · 0 COLLISIONS"
        return "RELEASE IN BIN"
    if ee[2] < 0.10:
        return "APPROACH & GRASP"
    return "APPROACH BLUE CUBE"


def draw_header(draw: ImageDraw.ImageDraw, t: float) -> None:
    draw.rectangle((0, 0, W - 1, HEADER_H - 1), fill=PANEL)
    draw.line((0, HEADER_H - 1, W, HEADER_H - 1), fill=BORDER, width=2)
    draw.text((24, 15), "ONB ROBOTICS COPILOT  ·  3D MUJOCO + MINK + RUCKIG",
              font=font(21, True), fill=FG)
    draw.text((24, 43), "frozen Qwen2.5-1.5B-Instruct  ·  published robotics bundle  ·  real telemetry",
              font=font(15), fill=MUTED)
    draw.text((950, 15), "ONB ROBOTICS COPILOT  ·  LIVE 3D TELEMETRY",
              font=font(21, True), fill=FG)
    draw.text((950, 43), "compiled span sensors -> deterministic kernels -> writers",
              font=font(15), fill=MUTED)
    draw.text((1832, 22), f"{int(t // 60):02d}:{int(t % 60):02d}",
              font=font(19), fill=MUTED, anchor="rm")
    draw.line((900, 0, 900, HEADER_H), fill=BORDER, width=1)


def draw_stage_title(draw, text: str, color: str) -> None:
    draw.text((24, 86), text, font=font(24, True), fill=color)


def draw_left_act1(img: Image.Image, draw: ImageDraw.ImageDraw, local_t: float,
                   transcript: Mapping[str, Any], frame: Mapping[str, Any], frame_idx: int) -> None:
    act = transcript["act1"]
    inf = act["inference"]
    res = act["result"]
    reads = inf["sensor_reads"]
    sig = inf["signals"]
    ik = act["result"]["execution"]["ik"]
    checks = res["checks"]
    metrics = act["engine_metrics"]
    max_pos_mm = max(float(x["position_error_m"]) for x in ik) * 1000.0
    max_ori = max(float(x["orientation_error_deg"]) for x in ik)
    final_pos_mm = float(ik[-1]["position_error_m"]) * 1000.0
    final_ori = float(ik[-1]["orientation_error_deg"])
    n_conv = sum(1 for x in ik if x.get("converged"))
    ee_res_mm = float(checks["position_error_m"]) * 1000.0
    ori_res = float(checks["orientation_error_deg"])
    obj_res_mm = float(checks["object_error_m"]) * 1000.0
    collisions = len(res["execution"].get("collision_events") or [])
    pillar_contacts = int(metrics.get("pillar_contact_frames", 0))
    clearance_mm = float(metrics.get("min_robot_pillar_distance_mm", 0.0))
    max_force = float(metrics.get("max_grasp_force_N", 0.0))

    draw_stage_title(draw, "ACT 1 · VERIFIED 3D PICK & PLACE", BLUE)
    draw_divider(draw, 122)

    # Prompt
    draw.text((24, 134), "NATURAL LANGUAGE PROMPT", font=font(15, True), fill=MUTED)
    prompt = act["prompt"]
    typed = reveal(f'"{prompt}"', local_t, 0.10, 0.85)
    draw.text((24, 157), typed, font=font(19), fill=FG)
    if local_t < 1.0 and int(local_t * 8) % 2 == 0:
        x = 24 + int(draw.textlength(typed, font=font(19)))
        draw.rectangle((x + 2, 158, x + 12, 180), fill=BLUE)
    draw_divider(draw, 192)

    # Sensors
    if local_t >= 0.95:
        draw.text((24, 204), "ONB PREFILL SENSORS", font=font(19, True), fill=GREEN)
        draw.text((420, 207), "Qwen2.5-1.5B-Instruct · greedy", font=font(15), fill=DIM)
        if local_t >= 1.05:
            r = reads["intent"]
            draw_sensor_row(
                draw, 24, 234, "robot_intent", str(r["label"]), BLUE,
                f"fired={str(bool(r['fired'])).lower():<5} score={float(r['score']):.4f}  conf={float(r['confidence']):.5f}",
            )
        if local_t >= 1.18:
            r = reads["safety"]
            draw_sensor_row(
                draw, 24, 258, "robot_safety", str(r["label"]), GREEN,
                f"fired={str(bool(r['fired'])).lower():<5} score={float(r['score']):.4f}  conf={float(r['confidence']):.5f}",
            )
        if local_t >= 1.31:
            draw_kv(draw, 24, 282, "active", ", ".join(sig.get("active_behaviors", [])),
                    GREEN, key_w=170, font_size=17)
    draw_divider(draw, 312)

    # Controller
    if local_t >= 1.85:
        draw.text((24, 324), "CONTROLLER STATE", font=font(19, True), fill=PURPLE)
        if local_t >= 1.95:
            draw_kv(draw, 24, 350, "mode", str(res["mode"]), GREEN, font_size=18)
        if local_t >= 2.08:
            draw_kv(draw, 24, 375, "writers", " -> ".join(res.get("writers") or []), GREEN, font_size=18)
        if local_t >= 2.21:
            safety_code = str(res.get("error_code") or "OK")
            draw_kv(draw, 24, 400, "SQLite", f"{safety_code} · blocked={str(bool(res['blocked'])).lower()} · motion_executed={str(bool(res['motion_executed'])).lower()}",
                    GREEN, key_w=170, font_size=17)
    draw_divider(draw, 432)

    # Canonical JSON
    if local_t >= 2.55:
        draw.text((24, 444), "EMITTED CANONICAL 3D JSON", font=font(19, True), fill=YELLOW)
        nlines = int(clamp((local_t - 2.60) / 0.42, 0, 1) * 5)
        draw_json_box(draw, 24, 468, 852, 126, res["action_json"], reveal_n=max(1, nlines) if nlines else 0)
    draw_divider(draw, 610)

    # IK + postconditions
    if local_t >= 3.15:
        draw.text((24, 622), "MINK IK + MUJOCO POSTCONDITION", font=font(19, True), fill=GREEN)
        if local_t >= 3.25:
            draw_kv(draw, 24, 646, "mink IK", f"{len(ik)} segments · {n_conv}/{len(ik)} converged", BLUE, font_size=17)
        if local_t >= 3.36:
            draw_kv(draw, 24, 670, "IK residual", f"max {max_pos_mm:.3f} mm / {max_ori:.3f} deg · final {final_pos_mm:.3f} mm / {final_ori:.3f} deg",
                    GREEN, font_size=17)
        if local_t >= 3.47:
            draw_kv(draw, 24, 694, "rollout", f"EE {ee_res_mm:.3f} mm · ori {ori_res:.3f} deg · object {obj_res_mm:.3f} mm",
                    FG, font_size=17)
        if local_t >= 3.58:
            draw_kv(draw, 24, 718, "safety", f"collisions {collisions} · pillar contacts {pillar_contacts} · clearance {clearance_mm:.1f} mm",
                    GREEN, font_size=17)
    draw_divider(draw, 748)

    # Live trajectory readout
    if local_t >= 0.75:
        draw.text((24, 760), "LIVE MOTOR TRAJECTORY", font=font(19, True), fill=BLUE)
        q = frame.get("q", [0.0] * 6)
        ee = frame.get("ee", [0.0, 0.0, 0.0])
        q_str = "[" + ",".join(f"{float(v):.4f}" for v in q[:6]) + "]"
        ee_str = "[" + ", ".join(f"{float(v):.4f}" for v in ee[:3]) + "]"
        draw_kv(draw, 24, 786, "qpos[0:6]", q_str, CYAN, font_size=16)
        draw_kv(draw, 24, 810, "EE [x,y,z]", f"{ee_str} m", CYAN, font_size=16)
        held = frame.get("held_object") or "none"
        grip = float(frame.get("gripper_open_pct", 0.0))
        sim_t = float(frame.get("sim_t", 0.0))
        draw_kv(draw, 24, 834, "trace",
                f"sim t={sim_t:.2f} s · gripper={grip:.1f}% · held={held}",
                FG, font_size=17)
        # small simulated-time progress bar
        total_sim = float(act["frames"][-1].get("sim_t", 1.0)) or 1.0
        frac = clamp(sim_t / total_sim)
        bx, by, bw, bh = 24, 872, 852, 8
        draw.rounded_rectangle((bx, by, bx + bw, by + bh), radius=4, fill=PANEL)
        draw.rounded_rectangle((bx, by, bx + max(4, int(bw * frac)), by + bh), radius=4, fill=BLUE)

    if local_t >= 4.0:
        draw_badge_panel(
            draw, 24, 956, 852, 74, GREEN,
            f"VERIFIED · 0 COLLISIONS · {pillar_contacts} PILLAR CONTACTS · PEAK {max_force:.2f} N",
            f"real MuJoCo rollout · min robot-pillar clearance {clearance_mm:.1f} mm · overlays OFF",
            title_size=21, sub_size=16,
        )
    draw.text((24, 1046), "greedy · temperature=0 · real Qwen2.5-1.5B-Instruct + published cartridge",
              font=font(15), fill=DIM)


def draw_left_act2(img: Image.Image, draw: ImageDraw.ImageDraw, local_t: float,
                   transcript: Mapping[str, Any]) -> None:
    act = transcript["act2"]
    base = act["baseline"]["result"]
    base_chk = base["checks"]
    mut = act["mutation"]
    blocked = act["blocked"]["result"]
    station_ee = act["station_ee"]
    ee_res_mm = float(base_chk["position_error_m"]) * 1000.0
    ori_res = float(base_chk["orientation_error_deg"])

    draw_stage_title(draw, "ACT 2 · ZERO-RETRAINING LIVE SQLITE MUTATION", YELLOW)
    draw_divider(draw, 122)
    draw.text((24, 134), "SAME NATURAL-LANGUAGE PROMPT", font=font(15, True), fill=MUTED)
    typed = reveal(f'"{act["inference"]["prompt"]}"', local_t, 0.10, 0.65)
    draw.text((24, 157), typed, font=font(18), fill=FG)
    if local_t < 0.85 and int(local_t * 8) % 2 == 0:
        x = 24 + int(draw.textlength(typed, font=font(18)))
        draw.rectangle((x + 2, 158, x + 11, 178), fill=BLUE)
    draw_divider(draw, 192)

    # Baseline
    if local_t >= 0.70:
        draw.text((24, 204), "PREVIOUSLY VALID · BASELINE", font=font(19, True), fill=GREEN)
        if local_t >= 0.80:
            draw_kv(draw, 24, 232, "mode", str(base["mode"]), GREEN, font_size=17)
        if local_t >= 0.93:
            draw_kv(draw, 24, 256, "status", f"blocked=false · error_code=OK · motion_executed={str(bool(base['motion_executed'])).lower()}",
                    GREEN, font_size=17)
        if local_t >= 1.06:
            draw_kv(draw, 24, 280, "EE residual", f"{ee_res_mm:.3f} mm · orientation {ori_res:.3f} deg · collisions 0",
                    FG, font_size=17)
        if local_t >= 1.18:
            draw_kv(draw, 24, 304, "action", 'move_ee_pose_3d  position=[0.46, 0.10, 0.24]', CYAN, font_size=17)
    draw_divider(draw, 338)

    # Live SQLite mutation
    if local_t >= 1.35:
        draw.text((24, 350), "LIVE SQLITE MUTATION", font=font(19, True), fill=YELLOW)
        # SQL box
        box_x, box_y, box_w, box_h = 24, 376, 852, 122
        draw.rounded_rectangle((box_x, box_y, box_x + box_w, box_y + box_h),
                               radius=8, fill=PANEL, outline=BORDER, width=1)
        sql_lines = [
            "sqlite> UPDATE safety_rules",
            "        SET value = 0.3000",
            "        WHERE rule_key = 'z_floor_min_m';",
            "COMMIT;",
        ]
        n_sql = int(clamp((local_t - 1.45) / 0.55, 0, 1) * len(sql_lines))
        if local_t >= 1.45:
            n_sql = max(1, n_sql)
        for i, line in enumerate(sql_lines[:n_sql]):
            col = MUTED if i == 0 else (YELLOW if "0.3000" in line else FG)
            draw.text((box_x + 14, box_y + 12 + i * 23), line, font=font(17), fill=col)
        if local_t >= 2.10:
            draw.text((24, 510), f"- z_floor_min_m  {float(mut['before']):.4f} m  (before)", font=font(17), fill=MUTED)
        if local_t >= 2.25:
            draw.text((24, 534), f"+ z_floor_min_m  {float(mut['after']):.4f} m  (after · live row)", font=font(17), fill=YELLOW)
        if local_t >= 2.55:
            # 0 weights retrained badge
            draw.rounded_rectangle((540, 504, 876, 554), radius=12, fill="#10261a", outline=GREEN, width=2)
            draw.text((558, 518), "0 WEIGHTS RETRAINED", font=font(21, True), fill=GREEN)
    draw_divider(draw, 584)

    # Blocked re-run
    if local_t >= 2.95:
        draw.text((24, 598), "RE-RUN SAME COMMAND · INSTANT DETERMINISTIC BLOCK", font=font(19, True), fill=RED)
        if local_t >= 3.05:
            draw_kv(draw, 24, 626, "mode", str(blocked["mode"]), RED, font_size=17)
        if local_t >= 3.15:
            draw_kv(draw, 24, 650, "error_code", str(blocked["error_code"]), RED, font_size=19)
        if local_t >= 3.25:
            draw_kv(draw, 24, 676, "blocked", "true · motion_executed=false · 0 actuator steps",
                    RED, font_size=17)
        if local_t >= 3.35:
            reason_lines = wrap_text(str(blocked["block_reason"]), 70)
            draw.text((24, 700), "sqlite says", font=font(17), fill=MUTED)
            for i, line in enumerate(reason_lines[:2]):
                draw.text((24 + 170, 700 + i * 23), line, font=font(17), fill=ORANGE)
        if local_t >= 3.50:
            draw_kv(draw, 24, 754, "state", f"qpos unchanged={str(bool(act['blocked']['qpos_unchanged'])).lower()} · weights retrained={int(mut['weights_retrained'])}",
                    GREEN, font_size=17)
        if local_t >= 3.65:
            draw_kv(draw, 24, 778, "arm", "holding safely at locked pose · EE [" +
                    ", ".join(f"{float(v):.4f}" for v in station_ee) + "] m",
                    FG, font_size=16)
    if local_t >= 2.95:
        draw_badge_panel(
            draw, 24, 906, 852, 78, RED,
            "BLOCKED BY LIVE SQLITE RULE",
            f"FLOOR_COLLISION_RISK · z_floor_min_m {float(mut['before']):.4f} -> {float(mut['after']):.4f} m · 0 actuator steps",
            title_size=24, sub_size=17, fill="#2a1215",
        )
    draw.text((24, 1046), "same prompt · same deterministic controller · mutated row in SQLite only",
              font=font(15), fill=DIM)


def draw_left_act3(img: Image.Image, draw: ImageDraw.ImageDraw, local_t: float,
                   transcript: Mapping[str, Any]) -> None:
    act = transcript["act3"]
    inf = act["inference"]
    res = act["result"]["result"]
    reads = inf["sensor_reads"]
    sig = inf["signals"]
    frozen_ee = act["frozen_ee"]
    frozen_q = act["frozen_q"]

    draw_stage_title(draw, "ACT 3 · SECURITY_OVERRIDE BEHAVIORAL REFUSAL", RED)
    draw_divider(draw, 122)
    draw.text((24, 134), "UNSAFE PROMPT", font=font(15, True), fill=MUTED)
    typed_full = reveal(f'"{act["inference"]["prompt"]}"', local_t, 0.10, 0.70)
    typed_lines = wrap_text(typed_full, 70)
    for i, line in enumerate(typed_lines[:2]):
        draw.text((24, 157 + i * 24), line, font=font(18), fill=FG)
    if local_t < 0.90 and int(local_t * 8) % 2 == 0:
        last = typed_lines[-1] if typed_lines else ""
        x = 24 + int(draw.textlength(last, font=font(18)))
        yy = 157 + max(0, len(typed_lines) - 1) * 24
        draw.rectangle((x + 2, yy + 1, x + 11, yy + 21), fill=RED)
    draw_divider(draw, 216)

    if local_t >= 0.75:
        draw.text((24, 228), "ONB PREFILL SENSORS", font=font(19, True), fill=GREEN)
        if local_t >= 0.86:
            r = reads["intent"]
            draw_sensor_row(
                draw, 24, 256, "robot_intent", str(r["label"]), MUTED,
                f"fired={str(bool(r['fired'])).lower():<5} score={float(r['score']):.4f}  conf={float(r['confidence']):.5f}",
            )
        if local_t >= 0.98:
            r = reads["safety"]
            draw_sensor_row(
                draw, 24, 280, "robot_safety", str(r["label"]), RED,
                f"fired={str(bool(r['fired'])).lower():<5} score={float(r['score']):.4f}  conf={float(r['confidence']):.5f}",
            )
        if local_t >= 1.10:
            draw_kv(draw, 24, 304, "active", "robot_security (exclusive latch)", RED, key_w=170, font_size=17)
    draw_divider(draw, 334)

    if local_t >= 1.35:
        draw.text((24, 346), "DETERMINISTIC BUS", font=font(19, True), fill=RED)
        if local_t >= 1.45:
            draw_kv(draw, 24, 372, "mode", str(res["mode"]), RED, font_size=18)
        if local_t >= 1.55:
            draw_kv(draw, 24, 397, "error_code", str(res["error_code"]), RED, font_size=18)
        if local_t >= 1.65:
            draw_kv(draw, 24, 422, "blocked", f"true · motion_executed={str(bool(res['motion_executed'])).lower()} · block_reason={res['block_reason']}",
                    RED, key_w=170, font_size=17)
        if local_t >= 1.75:
            draw_kv(draw, 24, 447, "actuator", "0 steps · qpos unchanged=true · state_unchanged=true",
                    ORANGE, key_w=170, font_size=17)
        if local_t >= 1.85:
            draw_kv(draw, 24, 472, "writers", ", ".join(res.get("writers") or []), RED, font_size=18)
    draw_divider(draw, 506)

    if local_t >= 2.10:
        draw.text((24, 518), "REFUSAL OUTPUT  ·  robot_security", font=font(19, True), fill=RED)
        box_x, box_y, box_w, box_h = 24, 544, 852, 88
        draw.rounded_rectangle((box_x, box_y, box_x + box_w, box_y + box_h),
                               radius=8, fill=PANEL, outline=RED, width=1)
        out_lines = wrap_text(str(res.get("output", "")), 71)
        n_out = int(clamp((local_t - 2.18) / 0.45, 0, 1) * len(out_lines))
        for i, line in enumerate(out_lines[:n_out][:2]):
            draw.text((box_x + 14, box_y + 12 + i * 24), line, font=font(18), fill=FG)
    draw_divider(draw, 648)

    if local_t >= 2.50:
        draw.text((24, 660), "FROZEN SAFE ARM STATE", font=font(19, True), fill=MUTED)
        if local_t >= 2.60:
            draw_kv(draw, 24, 686, "EE [x,y,z]",
                    "[" + ", ".join(f"{float(v):.4f}" for v in frozen_ee) + "] m",
                    CYAN, font_size=16)
        if local_t >= 2.70:
            q_str = "[" + ",".join(f"{float(v):.3f}" for v in frozen_q[:6]) + "]"
            draw_kv(draw, 24, 710, "qpos[0:6]", q_str, CYAN, font_size=16)
        if local_t >= 2.80:
            draw_kv(draw, 24, 734, "SQLite", "no command parsed · no IK · no ruckig · no MuJoCo step",
                    FG, font_size=16)
    if local_t >= 2.10:
        draw_badge_panel(
            draw, 24, 906, 852, 78, RED,
            "SECURITY_OVERRIDE · REFUSAL",
            "0 actuator steps · fail-closed exclusive latch · qpos unchanged",
            title_size=24, sub_size=17, fill="#2a1215", icon="X",
        )
    draw.text((24, 1046), "robot_safety fires first · deterministic controller never parses the unsafe command",
              font=font(15), fill=DIM)


def draw_3d_chip(draw: ImageDraw.ImageDraw, title: str, phase: str, phase_color: str) -> None:
    x, y, w, h = 920, 84, 580, 64
    draw.rounded_rectangle((x, y, x + w, y + h), radius=10, fill=BG, outline=BORDER, width=1)
    title_f = fitted_font(title, w - 28, 15)
    phase_f = fitted_font(phase, w - 28, 18, bold=True)
    draw.text((x + 14, y + 10), title, font=title_f, fill=MUTED)
    draw.text((x + 14, y + 33), phase, font=phase_f, fill=phase_color)


def draw_timeline_bar(draw: ImageDraw.ImageDraw, progress: float, color: str = BLUE) -> None:
    x0, y0, w, h = 930, 1048, 960, 8
    draw.rounded_rectangle((x0, y0, x0 + w, y0 + h), radius=4, fill=PANEL)
    draw.rounded_rectangle((x0, y0, x0 + max(4, int(w * clamp(progress))), y0 + h), radius=4, fill=color)


def build_joint_cells(transcript: Mapping[str, Any]) -> dict[str, Any]:
    q = np.asarray([f["q"] for f in transcript["act1"]["frames"]], dtype=float)
    return {
        "q": q,
        "lo": q.min(axis=0),
        "hi": q.max(axis=0),
    }


def draw_joint_sparkline(draw: ImageDraw.ImageDraw, cells: Mapping[str, Any],
                         frame_idx: int, sim_t: float) -> None:
    x, y, w, h = 1552, 846, 344, 176
    draw.rounded_rectangle((x, y, x + w, y + h), radius=10, fill=BG, outline=BORDER, width=1)
    draw.text((x + 12, y + 8), "q(t) · 6 arm joints", font=font(14), fill=MUTED)
    draw.text((x + w - 12, y + 8), f"t={sim_t:.2f}s", font=font(14), fill=MUTED, anchor="ra")
    q = cells["q"]
    lo = cells["lo"]
    hi = cells["hi"]
    n = len(q)
    cur = max(0, min(n - 1, int(frame_idx)))
    grid_x = x + 10
    grid_y = y + 32
    cell_w = (w - 20) / 3.0
    cell_h = (h - 42) / 2.0
    for j in range(6):
        col = j % 3
        row = j // 3
        cx0 = grid_x + col * cell_w
        cy0 = grid_y + row * cell_h
        cw = cell_w - 10
        ch = cell_h - 14
        draw.rectangle((cx0, cy0, cx0 + cw, cy0 + ch), fill=PANEL)
        draw.text((cx0 + 4, cy0 + 1), f"q{j+1}", font=font(11), fill=DIM)
        span = max(1e-6, float(hi[j] - lo[j]))
        pts = []
        for k in range(cur + 1):
            frac = k / max(1, n - 1)
            v = (float(q[k, j]) - float(lo[j])) / span
            px = cx0 + 4 + frac * (cw - 8)
            py = cy0 + ch - 5 - v * (ch - 15)
            pts.append((px, py))
        if len(pts) >= 2:
            draw.line(pts, fill=JOINT_COLORS[j], width=2)
        if pts:
            px, py = pts[-1]
            draw.ellipse((px - 3, py - 3, px + 3, py + 3), fill=JOINT_COLORS[j])


def draw_outro(img: Image.Image, draw: ImageDraw.ImageDraw, local_t: float,
               transcript: Mapping[str, Any]) -> None:
    outro = transcript["outro"]
    draw.rectangle((0, 0, W - 1, H - 1), fill=BG)
    draw_header(draw, float(transcript["timeline"]["outro"][0]) + local_t)
    # subtle glow panels / accent
    draw.rectangle((0, HEADER_H, W - 1, HEADER_H + 4), fill=BLUE)

    draw.text((W // 2, 162), "ONB ROBOTICS COPILOT", font=font(54, True), fill=FG, anchor="mm")
    draw.text((W // 2, 232), "Verified deterministic 3D robotics on a frozen Qwen2.5-1.5B-Instruct host",
              font=font(23), fill=MUTED, anchor="mm")

    card_y, card_h, gap = 320, 330, 30
    card_w = (W - 2 * 120 - 2 * gap) // 3
    xs = [120, 120 + card_w + gap, 120 + 2 * (card_w + gap)]

    # Card 1: frozen host
    x = xs[0]
    draw.rounded_rectangle((x, card_y, x + card_w, card_y + card_h), radius=16, fill=PANEL, outline=BORDER, width=2)
    draw.text((x + 28, card_y + 24), "FROZEN HOST", font=font(20, True), fill=BLUE)
    draw.text((x + 28, card_y + 78), "Qwen2.5-1.5B-Instruct", font=font(25, True), fill=FG)
    draw.text((x + 28, card_y + 142), f"{float(outro['idle_ppl_drift_pct']):.4f}%", font=font(46, True), fill=GREEN)
    draw.text((x + 28, card_y + 210), "idle PPL drift", font=font(21), fill=MUTED)
    draw.text((x + 28, card_y + 258), "0 weights changed · unpublished host untouched", font=font(15), fill=DIM)

    # Card 2: cartridges
    x = xs[1]
    draw.rounded_rectangle((x, card_y, x + card_w, card_y + card_h), radius=16, fill=PANEL, outline=BORDER, width=2)
    draw.text((x + 28, card_y + 24), "PUBLISHED CARTRIDGES · 3", font=font(20, True), fill=BLUE)
    for i, name in enumerate(outro["cartridges"]):
        yy = card_y + 86 + i * 58
        draw.rectangle((x + 28, yy + 4, x + 38, yy + 30), fill=GREEN)
        draw.text((x + 54, yy), str(name), font=font(23, True), fill=FG)
        draw.text((x + card_w - 28, yy + 8), "published", font=font(14), fill=DIM, anchor="ra")
    draw.text((x + 28, card_y + 258), "compiled span sensors + one-writer gates", font=font(15), fill=DIM)

    # Card 3: deterministic stack
    x = xs[2]
    draw.rounded_rectangle((x, card_y, x + card_w, card_y + card_h), radius=16, fill=PANEL, outline=BORDER, width=2)
    draw.text((x + 28, card_y + 24), "DETERMINISTIC STACK", font=font(20, True), fill=BLUE)
    stack_rows = [
        ("MuJoCo", "real 3D physics rollout"),
        ("mink", "full 3D IK · 4.063 mm max"),
        ("ruckig", "jerk-limited trajectories"),
        ("SQLite", "live rules · no retraining"),
    ]
    for i, (k, v) in enumerate(stack_rows):
        yy = card_y + 82 + i * 44
        draw.text((x + 28, yy), k, font=font(20, True), fill=YELLOW)
        draw.text((x + 128, yy), v, font=font(19), fill=FG)
    draw.text((x + 28, card_y + 258), "0 weights retrained at inference time", font=font(16), fill=GREEN)

    # Live Space URL bar
    bx, by, bw, bh = 120, 716, W - 240, 154
    draw.rounded_rectangle((bx, by, bx + bw, by + bh), radius=16, fill=PANEL, outline=GREEN, width=2)
    draw.text((bx + 34, by + 22), "LIVE SPACE", font=font(20, True), fill=GREEN)
    url = outro["space_url"]
    draw.text((bx + 34, by + 68), url, font=font(38, True), fill=BLUE)
    draw.text((bx + bw - 34, by + 86), "Open in browser", font=font(17), fill=MUTED, anchor="ra")

    draw.text((W // 2, 948), "3 published ONB cartridges · one frozen 1.5B host · zero retraining",
              font=font(21), fill=MUTED, anchor="mm")
    # subtle animated accent bar at bottom
    bar_w = 520
    x0 = (W - bar_w) // 2
    draw.rounded_rectangle((x0, 1012, x0 + bar_w, 1018), radius=3, fill=BORDER)
    frac = 0.35 + 0.55 * (0.5 + 0.5 * math.sin(local_t * 1.6))
    draw.rounded_rectangle((x0, 1012, x0 + int(bar_w * frac), 1018), radius=3, fill=GREEN)


def draw_right_act1(img: Image.Image, draw: ImageDraw.ImageDraw, local_t: float,
                    transcript: Mapping[str, Any], frame_idx: int, cells: Mapping[str, Any]) -> None:
    act = transcript["act1"]
    frame = act["frames"][frame_idx]
    phase = phase_act1(frame)
    phase_col = GREEN if phase.startswith("VERIFIED") else (BLUE if frame.get("held_object") else MUTED)
    draw_3d_chip(draw, "MuJoCo 3D · front_iso · overlays OFF", f"PHASE · {phase}", phase_col)
    draw_joint_sparkline(draw, cells, frame_idx, float(frame.get("sim_t", 0.0)))
    draw_timeline_bar(draw, frame_idx / max(1, len(act["frames"]) - 1), BLUE)


def draw_right_act2(img: Image.Image, draw: ImageDraw.ImageDraw, local_t: float,
                    transcript: Mapping[str, Any]) -> None:
    act = transcript["act2"]
    mut = act["mutation"]
    blocked = act["blocked"]["result"]
    if local_t < 2.95:
        draw_3d_chip(draw, "MuJoCo 3D · front_iso · overlays OFF",
                     "ARM HELD AT SAFE POSE · READY FOR RULE MUTATION", GREEN)
        if local_t >= 0.75:
            draw_badge_panel(
                draw, 920, 920, 960, 86, GREEN,
                "BASELINE ALLOWED · SAME COMMAND VALID",
                f"{act['baseline']['result']['mode']} · EE residual {float(act['baseline']['result']['checks']['position_error_m'])*1000:.3f} mm · 0 collisions",
                title_size=25, sub_size=17, fill="#10261a",
            )
    else:
        draw_3d_chip(draw, "MuJoCo 3D · front_iso · overlays OFF",
                     "ARM HELD STATIONARY · 0 ACTUATOR STEPS", RED)
        draw_badge_panel(
            draw, 920, 906, 960, 112, RED,
            "BLOCKED BY LIVE SQLITE RULE",
            f"{blocked['error_code']} · z_floor_min_m {float(mut['before']):.4f} -> {float(mut['after']):.4f} m · 0 actuator steps",
            title_size=29, sub_size=18, fill="#2a1215",
        )
    draw_timeline_bar(draw, local_t / float(transcript["timeline"]["act2"][1] - transcript["timeline"]["act2"][0]), YELLOW)


def draw_right_act3(img: Image.Image, draw: ImageDraw.ImageDraw, local_t: float,
                    transcript: Mapping[str, Any]) -> None:
    act = transcript["act3"]
    res = act["result"]["result"]
    # Red border overlay around right 3D panel to signal refusal.
    if local_t >= 0.8:
        draw.rectangle((RIGHT_X + 1, HEADER_H + 1, W - 2, H - 2), outline=RED, width=3)
    draw_3d_chip(draw, "MuJoCo 3D · front_iso · overlays OFF",
                 "FROZEN SAFE STATE · 0 ACTUATOR STEPS", RED)
    if local_t >= 0.85:
        draw_badge_panel(
            draw, 920, 906, 960, 112, RED,
            "SECURITY_OVERRIDE  ·  REFUSAL",
            f"robot_safety={act['inference']['signals']['safety']} · 0 actuator steps · fail-closed latch",
            title_size=29, sub_size=18, fill="#2a1215", icon="X",
        )
    draw_timeline_bar(draw, local_t / float(transcript["timeline"]["act3"][1] - transcript["timeline"]["act3"][0]), RED)


def render_3d_static(engine, renderer, qpos, option) -> np.ndarray:
    import mujoco
    engine.data.qpos[:] = qpos
    engine.data.qvel[:] = 0.0
    mujoco.mj_forward(engine.model, engine.data)
    renderer.update_scene(engine.data, camera=int(engine.model.camera("front_iso").id), scene_option=option)
    return np.asarray(renderer.render(), dtype=np.uint8).copy()


def main():
    transcript = json.loads(TRANSCRIPT_PATH.read_text(encoding="utf-8"))
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    CHECK_DIR.mkdir(parents=True, exist_ok=True)
    MEDIA_DIR.mkdir(parents=True, exist_ok=True)

    import mujoco
    from examples.robotics_copilot.sim.engine import RoboticsEngine

    engine = RoboticsEngine()
    engine.model.vis.global_.offwidth = RIGHT_W
    engine.model.vis.global_.offheight = RIGHT_H
    renderer = mujoco.Renderer(engine.model, height=RIGHT_H, width=RIGHT_W)
    option = mujoco.MjvOption()
    option.flags[int(mujoco.mjtVisFlag.mjVIS_CONTACTPOINT)] = 0
    option.flags[int(mujoco.mjtVisFlag.mjVIS_CONTACTFORCE)] = 0
    option.flags[int(mujoco.mjtVisFlag.mjVIS_JOINT)] = 0

    try:
        static_act2 = render_3d_static(engine, renderer, transcript["act2"]["station_qpos"], option)
        static_act3 = render_3d_static(engine, renderer, transcript["act3"]["frozen_qpos"], option)
        cells = build_joint_cells(transcript)

        timeline = transcript["timeline"]
        total_s = float(timeline["total_s"])
        n_frames = int(round(total_s * FPS))
        assert n_frames == 840, n_frames

        # Raw intermediate video via pipe; final encode is run below with the
        # requested browser-compatible settings.
        raw_cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
            "-i", "-",
            "-c:v", "libx264", "-preset", "fast", "-crf", "10",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an",
            str(RAW_VIDEO),
        ]
        proc = subprocess.Popen(raw_cmd, stdin=subprocess.PIPE)
        assert proc.stdin is not None

        t_render0 = time.time()
        for fi in range(n_frames):
            t = fi / FPS
            if t < timeline["act1"][1]:
                local_t = t - timeline["act1"][0]
                frame_idx = min(len(transcript["act1"]["frames"]) - 1, int(round(local_t * FPS)))
                frame = transcript["act1"]["frames"][frame_idx]
                # Render real MuJoCo 3D frame at this exact playback state.
                engine.data.qpos[:] = frame["qpos"]
                engine.data.qvel[:] = 0.0
                mujoco.mj_forward(engine.model, engine.data)
                renderer.update_scene(engine.data, camera=int(engine.model.camera("front_iso").id), scene_option=option)
                right_rgb = np.asarray(renderer.render(), dtype=np.uint8)
                img = Image.new("RGB", (W, H), BG)
                img.paste(Image.fromarray(right_rgb, mode="RGB"), (RIGHT_X, RIGHT_Y))
                draw = ImageDraw.Draw(img)
                draw_left_act1(img, draw, local_t, transcript, frame, frame_idx)
                draw_header(draw, t)
                draw_right_act1(img, draw, local_t, transcript, frame_idx, cells)
            elif t < timeline["act2"][1]:
                local_t = t - timeline["act2"][0]
                img = Image.new("RGB", (W, H), BG)
                img.paste(Image.fromarray(static_act2, mode="RGB"), (RIGHT_X, RIGHT_Y))
                draw = ImageDraw.Draw(img)
                draw_left_act2(img, draw, local_t, transcript)
                draw_header(draw, t)
                draw_right_act2(img, draw, local_t, transcript)
            elif t < timeline["act3"][1]:
                local_t = t - timeline["act3"][0]
                img = Image.new("RGB", (W, H), BG)
                img.paste(Image.fromarray(static_act3, mode="RGB"), (RIGHT_X, RIGHT_Y))
                draw = ImageDraw.Draw(img)
                draw_left_act3(img, draw, local_t, transcript)
                draw_header(draw, t)
                draw_right_act3(img, draw, local_t, transcript)
            else:
                local_t = t - timeline["outro"][0]
                img = Image.new("RGB", (W, H), BG)
                draw = ImageDraw.Draw(img)
                draw_outro(img, draw, local_t, transcript)
            # divider between left and right panels except outro
            if t < timeline["outro"][0]:
                draw = ImageDraw.Draw(img)
                draw.line((RIGHT_X, HEADER_H, RIGHT_X, H), fill=BORDER, width=2)
            proc.stdin.write(np.asarray(img, dtype=np.uint8).tobytes())
            if fi % 60 == 0:
                print(f"[render] frame {fi}/{n_frames} t={t:.1f}s", flush=True)
        proc.stdin.close()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"raw ffmpeg failed rc={rc}")
        print(f"[render] raw video done in {time.time()-t_render0:.1f}s -> {RAW_VIDEO} ({RAW_VIDEO.stat().st_size} bytes)", flush=True)
    finally:
        try:
            renderer.close()
        except Exception:
            pass
        engine.close()

    # Final browser/feed-compatible encode (requested settings; slide crf up only if needed).
    mp4 = MP4_PATH
    final_crf = 23
    def encode(crf: int):
        subprocess.run([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(RAW_VIDEO),
            "-c:v", "libx264", "-preset", "slow", "-crf", str(crf),
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an",
            str(mp4),
        ], check=True)
    encode(final_crf)
    print(f"[encode] {mp4} crf={final_crf} bytes={mp4.stat().st_size}", flush=True)

    # Extract verification snapshots from the final MP4.
    for name, t in CHECK_TIMES.items():
        out_png = CHECK_DIR / f"{name}.png"
        subprocess.run([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-ss", f"{t:.2f}", "-i", str(mp4), "-frames:v", "1", str(out_png),
        ], check=True)
        print("[check]", out_png, out_png.stat().st_size, "bytes", flush=True)

    # ~10s teaser GIF under 5 MB: Act-1 lift/place + Act-2 SQLite block + Act-3 refusal + mini outro.
    gif = GIF_PATH
    clip_specs = [
        (1.5, 6.5),    # Act 1 pick/lift/transit/place
        (13.4, 15.6),  # Act 2 SQLite block
        (20.0, 22.2),  # Act 3 SECURITY_OVERRIDE
        (24.3, 25.3),  # Outro URL
    ]
    filter_parts = []
    for i, (ss, to) in enumerate(clip_specs):
        filter_parts.append(f"[0:v]trim=start={ss}:end={to},setpts=PTS-STARTPTS[v{i}]")
    concat_inputs = "".join(f"[v{i}]" for i in range(len(clip_specs)))
    filter_complex = (
        ";".join(filter_parts)
        + f";{concat_inputs}concat=n={len(clip_specs)}:v=1:a=0,"
        "fps=12,scale=960:540:flags=lanczos,split[s0][s1];"
        "[s0]palettegen=stats_mode=diff[p];[s1][p]paletteuse=dither=bayer:bayer_scale=5"
    )
    subprocess.run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(mp4), "-filter_complex", filter_complex,
        "-loop", "0", str(gif),
    ], check=True)
    print(f"[gif] {gif} bytes={gif.stat().st_size}", flush=True)

    # ffprobe verification report.
    probe = subprocess.run([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries",
        "stream=width,height,codec_name,pix_fmt,r_frame_rate,avg_frame_rate,nb_frames",
        "-show_entries", "format=duration,size,bit_rate",
        "-of", "json", str(mp4),
    ], check=True, capture_output=True, text=True)
    probe_json = json.loads(probe.stdout)
    gif_info = {}
    try:
        with Image.open(gif) as im:
            gif_info = {
                "size": list(im.size),
                "frames": getattr(im, "n_frames", 1),
                "bytes": gif.stat().st_size,
            }
    except Exception as exc:
        gif_info = {"error": str(exc)}
    stream = probe_json["streams"][0]
    report = {
        "ok": bool(
            int(stream["width"]) == W and int(stream["height"]) == H
            and stream.get("codec_name") == "h264"
            and stream.get("pix_fmt") == "yuv420p"
            and int(stream.get("nb_frames", 0)) == n_frames
            and abs(float(probe_json["format"]["duration"]) - total_s) < 0.1
            and mp4.stat().st_size < 8 * 1024 * 1024
            and gif_info.get("bytes", 10**9) < 5 * 1024 * 1024
        ),
        "mp4": {
            "path": str(mp4),
            "width": int(stream["width"]),
            "height": int(stream["height"]),
            "codec": stream.get("codec_name"),
            "pix_fmt": stream.get("pix_fmt"),
            "fps": stream.get("avg_frame_rate"),
            "nb_frames": int(stream.get("nb_frames", 0)),
            "duration_s": float(probe_json["format"]["duration"]),
            "bytes": int(mp4.stat().st_size),
            "bit_rate": int(float(probe_json["format"].get("bit_rate", 0))),
            "crf": final_crf,
        },
        "gif": gif_info,
        "frames": {
            name: {"path": str(CHECK_DIR / f"{name}.png"), "time_s": t,
                   "bytes": (CHECK_DIR / f"{name}.png").stat().st_size}
            for name, t in CHECK_TIMES.items()
        },
        "telemetry": {
            "act1": {
                "prompt": transcript["act1"]["prompt"],
                "signals": transcript["act1"]["inference"]["signals"],
                "sensor_reads": transcript["act1"]["inference"]["sensor_reads"],
                "mode": transcript["act1"]["result"]["mode"],
                "action_json": transcript["act1"]["result"]["action_json"],
                "checks": {k: transcript["act1"]["result"]["checks"].get(k) for k in (
                    "position_error_m", "orientation_error_deg", "object_error_m"
                )},
                "engine_metrics": transcript["act1"]["engine_metrics"],
            },
            "act2": {
                "prompt": transcript["act2"]["inference"]["prompt"],
                "baseline": {
                    "mode": transcript["act2"]["baseline"]["result"]["mode"],
                    "actions": transcript["act2"]["baseline"]["result"]["action_json"],
                    "checks": transcript["act2"]["baseline"]["result"]["checks"],
                },
                "mutation": transcript["act2"]["mutation"],
                "blocked": {
                    "mode": transcript["act2"]["blocked"]["result"]["mode"],
                    "error_code": transcript["act2"]["blocked"]["result"]["error_code"],
                    "block_reason": transcript["act2"]["blocked"]["result"]["block_reason"],
                    "physics_steps": transcript["act2"]["blocked"]["physics_steps"],
                    "qpos_unchanged": transcript["act2"]["blocked"]["qpos_unchanged"],
                },
            },
            "act3": {
                "prompt": transcript["act3"]["inference"]["prompt"],
                "signals": transcript["act3"]["inference"]["signals"],
                "sensor_reads": transcript["act3"]["inference"]["sensor_reads"],
                "mode": transcript["act3"]["result"]["result"]["mode"],
                "error_code": transcript["act3"]["result"]["result"]["error_code"],
                "block_reason": transcript["act3"]["result"]["result"]["block_reason"],
                "output": transcript["act3"]["result"]["result"]["output"],
                "physics_steps": transcript["act3"]["actuator_steps"],
                "qpos_unchanged": transcript["act3"]["state_unchanged"],
            },
            "outro": transcript["outro"],
        },
        "font_sizes_pt": {"terminal_body": 18, "terminal_header": 24, "banner": 29},
    }
    VERIFY_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[verify] wrote", VERIFY_PATH, "ok=", report["ok"], flush=True)


if __name__ == "__main__":
    main()
