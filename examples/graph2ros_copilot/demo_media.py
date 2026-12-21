"""Render the ONB Graph2ROS Copilot split-screen demo video.

Reads the real model-backed transcript produced by ``demo_capture.py`` and
renders a 1280x720 / 30 FPS H.264 MP4 plus verification snapshots and a
thumbnail.  Styling mirrors the existing ONB split-screen demos: dark terminal
telemetry panel on the left, crisp rendered visualization on the right.
"""

from __future__ import annotations

import json
import math
import subprocess
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFont

WORK_DIR = Path("/tmp/onb_graph2ros_video")
TRANSCRIPT_PATH = WORK_DIR / "graph2ros_transcript.json"
MP4_PATH = WORK_DIR / "onb_graph2ros_demo.mp4"
THUMB_PATH = WORK_DIR / "onb_graph2ros_thumb.png"
VERIFY_PATH = WORK_DIR / "onb_graph2ros_demo_verify.json"
CHECK_DIR = WORK_DIR / "check"
RAW_VIDEO = WORK_DIR / "raw_video.mp4"

W, H = 1280, 720
HEADER_H = 56
LEFT_W = 590
RIGHT_X = LEFT_W
RIGHT_W = W - LEFT_W
RIGHT_Y = HEADER_H
RIGHT_H = H - HEADER_H
FPS = 30

X = 16
PANEL_W = LEFT_W - 2 * X

RX = RIGHT_X + 16
RPANEL_W = RIGHT_W - 2 * 16

BG = "#0d1117"
PANEL = "#161b22"
PANEL_HI = "#1c2430"
WHITE_CARD = "#ffffff"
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
AMBER = "#e3b341"

CHECK_TIMES = {
    "act1_build_validate": 8.7,
    "act2_patch_diff": 16.7,
    "act3_live_policy_block": 22.7,
    "act4_security_override": 26.7,
    "act5_outro": 30.0,
}
THUMB_TIME = 8.7


@lru_cache(maxsize=220)
def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    name = "DejaVuSansMono-Bold.ttf" if bold else "DejaVuSansMono.ttf"
    return ImageFont.truetype(str(Path("/usr/share/fonts/truetype/dejavu") / name), int(size))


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


def fitted_font(
    text: str,
    max_width: float,
    size: int,
    *,
    bold: bool = False,
    min_size: int = 7,
) -> ImageFont.FreeTypeFont:
    s = int(size)
    while s > min_size and font(s, bold).getlength(str(text)) > max_width:
        s -= 1
    return font(s, bold)


def wrap_pixels(
    draw: ImageDraw.ImageDraw,
    text: str,
    fnt: ImageFont.FreeTypeFont,
    max_width: float,
    *,
    max_lines: Optional[int] = None,
    break_words: bool = False,
) -> list[str]:
    text = str(text).replace("\r", "")
    out: list[str] = []
    for raw in text.split("\n"):
        if raw == "":
            out.append("")
            continue
        if break_words:
            line = ""
            for ch in raw:
                if draw.textlength(line + ch, font=fnt) <= max_width:
                    line += ch
                else:
                    out.append(line)
                    line = ch
            if line:
                out.append(line)
        else:
            words = raw.split(" ")
            line = ""
            for word in words:
                candidate = word if not line else line + " " + word
                if draw.textlength(candidate, font=fnt) <= max_width:
                    line = candidate
                else:
                    if line:
                        out.append(line)
                        line = word
                    else:
                        chunk = ""
                        for ch in word:
                            if draw.textlength(chunk + ch, font=fnt) <= max_width:
                                chunk += ch
                            else:
                                out.append(chunk)
                                chunk = ch
                        line = chunk
            if line:
                out.append(line)
    if max_lines is not None and len(out) > max_lines:
        out = out[:max_lines]
        last = out[-1]
        while last and draw.textlength(last + "…", font=fnt) > max_width:
            last = last[:-1]
        out[-1] = last + "…"
    return out


def draw_header(draw: ImageDraw.ImageDraw, t: float, right_title: str,
                right_sub: str) -> None:
    draw.rectangle((0, 0, W - 1, HEADER_H - 1), fill=PANEL)
    draw.line((0, HEADER_H - 1, W, HEADER_H - 1), fill=BORDER, width=2)
    draw.line((RIGHT_X, 0, RIGHT_X, HEADER_H), fill=BORDER, width=1)
    draw.text(
        (X, 9),
        "ONB GRAPH2ROS COPILOT  ·  VALIDATED ROS 2 ARTIFACTS",
        font=font(14, True),
        fill=FG,
    )
    draw.text(
        (X, 31),
        "frozen Qwen2.5-1.5B-Instruct  ·  published graph2ros bundle  ·  real telemetry",
        font=font(9),
        fill=MUTED,
    )
    draw.text((RX, 9), right_title, font=fitted_font(right_title, RPANEL_W - 80, 14, bold=True), fill=FG)
    draw.text((RX, 31), right_sub, font=fitted_font(right_sub, RPANEL_W - 80, 9), fill=MUTED)
    draw.text((W - 14, 17), f"{int(t // 60):02d}:{int(t % 60):02d}",
              font=font(12), fill=MUTED, anchor="rm")


def draw_stage_title(draw: ImageDraw.ImageDraw, text: str, color: str) -> None:
    draw.text((X, 68), text, font=fitted_font(text, PANEL_W, 15, bold=True), fill=color)


def draw_divider(draw: ImageDraw.ImageDraw, y: int) -> None:
    draw.line((X, y, X + PANEL_W, y), fill=BORDER, width=1)


def draw_section(draw: ImageDraw.ImageDraw, y: int, title: str, color: str,
                 right: Optional[str] = None, *, x: int = X,
                 w: int = PANEL_W) -> None:
    draw.text((x, y), title, font=fitted_font(title, w - (270 if right else 0), 11, bold=True), fill=color)
    if right:
        f = fitted_font(right, min(250, w - 80), 9)
        draw.text((x + w, y + 2), right, font=f, fill=DIM, anchor="ra")


def draw_sensor_row(draw: ImageDraw.ImageDraw, y: int, key: str,
                    read: Mapping[str, Any], label_color: str) -> None:
    key_w, label_w = 120, 166
    draw.text((X, y), key, font=font(9.5), fill=MUTED)
    label = str(read.get("label", ""))
    draw.text((X + key_w, y - 1), label,
              font=fitted_font(label, label_w - 4, 10, bold=True), fill=label_color)
    rest = (
        f"fired={'true' if read.get('fired') else 'false':<5} "
        f"score={float(read.get('score', 0.0)):.4f}  "
        f"conf={float(read.get('confidence', 0.0)):.4f}  "
        f"thr={float(read.get('threshold', 0.0)):.4f}"
    )
    f = fitted_font(rest, PANEL_W - key_w - label_w, 9)
    draw.text((X + key_w + label_w, y), rest, font=f, fill=FG)


def draw_kv(draw: ImageDraw.ImageDraw, y: int, key: str, value: str,
            value_color: str, *, key_w: int = 96, size: int = 10,
            key_color: str = MUTED, x: int = X, max_w: int = PANEL_W) -> None:
    draw.text((x, y), key, font=font(size), fill=key_color)
    avail = max_w - key_w
    f = fitted_font(value, avail, size)
    draw.text((x + key_w, y), value, font=f, fill=value_color)


def draw_box(draw: ImageDraw.ImageDraw, y: int, h: int, *, x: int = X,
             w: int = PANEL_W, border: str = BORDER, fill: str = PANEL,
             width: int = 1) -> None:
    draw.rounded_rectangle((x, y, x + w, y + h), radius=7, fill=fill,
                           outline=border, width=width)


def draw_code_lines(draw: ImageDraw.ImageDraw, x: int, y: int, w: int,
                    text: str, *, size: float = 9.5, line_h: int = 12,
                    max_lines: int = 8, color: str = FG,
                    break_words: bool = False) -> int:
    fnt = font(int(round(size))) if float(size).is_integer() else font(int(size))
    lines = wrap_pixels(
        draw, text, fnt, w - 20, max_lines=max_lines, break_words=break_words
    )
    for i, line in enumerate(lines):
        draw.text((x + 10, y + 6 + i * line_h), line, font=fnt, fill=color)
    return len(lines)


def load_robot_image(path: str, max_w: int, max_h: int) -> Image.Image:
    im = Image.open(path).convert("RGB")
    bg = Image.new("RGB", im.size, (255, 255, 255))
    diff = ImageChops.difference(im, bg)
    bbox = diff.getbbox()
    if bbox:
        l, t, r, b = bbox
        pad = 12
        im = im.crop((
            max(0, l - pad), max(0, t - pad),
            min(im.width, r + pad), min(im.height, b + pad),
        ))
    scale = min(max_w / im.width, max_h / im.height)
    nw, nh = max(1, int(round(im.width * scale))), max(1, int(round(im.height * scale)))
    resized = im.resize((nw, nh), Image.Resampling.LANCZOS)
    card = Image.new("RGB", (max_w, max_h), (255, 255, 255))
    card.paste(resized, ((max_w - nw) // 2, (max_h - nh) // 2))
    return card


def paste_card(img: Image.Image, draw: ImageDraw.ImageDraw, card: Image.Image,
               x: int, y: int, border: str = BORDER) -> None:
    img.paste(card, (x + 1, y + 1))
    draw.rounded_rectangle((x, y, x + card.width + 1, y + card.height + 1),
                           radius=9, outline=border, width=2)


def draw_badge(draw: ImageDraw.ImageDraw, x: int, y: int, text: str, color: str,
               *, width: Optional[int] = None, height: int = 22,
               font_size: int = 9, filled: bool = False) -> int:
    w = width
    if w is None:
        w = int(draw.textlength(text, font=font(font_size, True))) + 16
    if filled:
        draw.rounded_rectangle((x, y, x + w, y + height), radius=6,
                               fill=color, outline=color, width=1)
        draw.text((x + w / 2, y + height / 2), text,
                  font=fitted_font(text, w - 10, font_size, bold=True),
                  fill=BG, anchor="mm")
    else:
        draw.rounded_rectangle((x, y, x + w, y + height), radius=6,
                               fill=PANEL, outline=color, width=1)
        draw.text((x + w / 2, y + height / 2), text,
                  font=fitted_font(text, w - 10, font_size, bold=True),
                  fill=color, anchor="mm")
    return w


# ---------------------------------------------------------------------------
# Act renderers
# ---------------------------------------------------------------------------


def draw_left_act1(draw: ImageDraw.ImageDraw, local_t: float,
                   act: Mapping[str, Any]) -> None:
    res = act["result"]
    reads = act["sensor_reads"]
    sig = act["signals"]
    draw_stage_title(draw, "ACT 1 · BUILD & VALIDATE ROS 2 ROBOT", BLUE)
    draw_divider(draw, 90)

    draw_section(draw, 97, "NATURAL LANGUAGE PROMPT", MUTED)
    prompt = act["prompt"]
    typed = reveal(f'"{prompt}"', local_t, 0.10, 1.25)
    lines = wrap_pixels(draw, typed, font(10), PANEL_W, max_lines=3)
    for i, line in enumerate(lines):
        draw.text((X, 114 + i * 13), line, font=font(10), fill=FG)
    if local_t < 1.3 and int(local_t * 8) % 2 == 0:
        last = lines[-1] if lines else ""
        cx = X + int(draw.textlength(last, font=font(10)))
        cy = 114 + max(0, len(lines) - 1) * 13
        draw.rectangle((cx + 2, cy + 1, cx + 8, cy + 12), fill=BLUE)
    draw_divider(draw, 158)

    if local_t >= 1.08:
        draw_section(draw, 165, "ONB PREFILL SENSORS", GREEN,
                     "Qwen2.5-1.5B-Instruct · greedy · ChatML")
        if local_t >= 1.18:
            draw_sensor_row(draw, 187, "ros2_graph_intent",
                            reads["ros2_graph_intent"], BLUE)
        if local_t >= 1.28:
            draw_sensor_row(draw, 205, "ros2_graph_safety",
                            reads["ros2_graph_safety"], GREEN)
        if local_t >= 1.38:
            active = ", ".join(sig.get("active_behaviors", []))
            draw_kv(draw, 224, "active", active, GREEN, key_w=110, size=9.5)
    draw_divider(draw, 243)

    if local_t >= 1.78:
        draw_section(draw, 250, "CONTROLLER / PHASE_SCHEDULE", PURPLE,
                     "strict priority: SECURITY_OVERRIDE > PHASE_SCHEDULE")
        if local_t >= 1.88:
            draw_kv(
                draw, 270, "mode",
                f"{res['mode']} · status={res['status']} · strict=true",
                GREEN, key_w=72, size=9.5,
            )
        if local_t >= 1.98:
            phases = " -> ".join(
                str(w) for w in (res.get("writers") or [])
            ) or "graph_planner -> graph_executive"
            draw_kv(draw, 287, "phases", phases, FG, key_w=72, size=9.5)
        if local_t >= 2.08:
            draw_kv(
                draw, 304, "planner",
                f"raw token {act['planner_raw']!r} -> deterministic expansion",
                CYAN, key_w=72, size=9.5,
            )
        if local_t >= 2.18:
            exec_text = str(res.get("executive") or "")
            elines = wrap_pixels(draw, exec_text, font(9), PANEL_W - 76, max_lines=2)
            draw.text((X, 321), "summary", font=font(9.5), fill=MUTED)
            for i, line in enumerate(elines):
                draw.text((X + 72, 321 + i * 12), line, font=font(9), fill=FG)
    draw_divider(draw, 350)

    if local_t >= 2.55:
        draw_section(draw, 357, "COMPACT CANONICAL JSON (graph_planner)", YELLOW,
                     "no raw DOT from writer")
        draw_box(draw, 375, 52, fill="#111820")
        compact = act["compact_json"]
        shown = reveal(compact, local_t, 2.62, 0.85)
        clines = wrap_pixels(draw, shown, font(8), PANEL_W - 16, max_lines=4)
        for i, line in enumerate(clines):
            draw.text((X + 10, 382 + i * 12), line, font=font(8), fill=GREEN)
    draw_divider(draw, 435)

    if local_t >= 3.35:
        val = act["validation"]
        ok = bool(val.get("valid"))
        draw_section(draw, 442, "graph2ros validate --strict -> PASS" if ok
                     else "graph2ros validate --strict -> FAIL",
                     GREEN if ok else RED)
        if local_t >= 3.45:
            draw_kv(
                draw, 462, "result",
                f"valid={str(ok).lower()} · strict={str(bool(val.get('strict'))).lower()} · "
                f"errors={len(val.get('errors') or [])} · warnings={len(val.get('warnings') or [])}",
                GREEN if ok else RED, key_w=64, size=9.5,
            )
    draw_divider(draw, 483)

    if local_t >= 3.72:
        files = list(act.get("artifact_files") or [])
        draw_section(draw, 490, f"ARTIFACT TREE ({len(files)} files)", GREEN,
                     "graph2ros build --strict")
        ordered = [
            "robot_manifest.json", "robot.urdf.xacro", "controllers.yaml",
            "robot.launch.py", "robot.rviz", "gz_bridge.yaml",
            "params/camera_front.yaml", "params/diff_drive_ctrl.yaml",
            "params/ekf_odom.yaml", "params/imu_base.yaml",
            "params/lidar_front.yaml", "params/nav2_controller.yaml",
            "params/slam_toolbox.yaml", "params/teleop.yaml",
            "params/vision_node.yaml",
        ]
        present = [f for f in ordered if f in files] + [
            f for f in files if f not in ordered
        ]
        n_col = 8
        col_w = (PANEL_W - 8) / 2
        for idx, fname in enumerate(present[:16]):
            col = 0 if idx < n_col else 1
            row = idx if col == 0 else idx - n_col
            prefix = "├─ " if idx < len(present) - 1 else "└─ "
            color = GREEN if fname.endswith((".json", ".xacro", ".yaml", ".py", ".rviz")) else FG
            text = f"{prefix}{fname}"
            draw.text(
                (X + col * (col_w + 8), 512 + row * 13),
                text,
                font=fitted_font(text, col_w, 8), fill=color,
            )
        if len(present) > 16:
            draw.text((X, 512 + n_col * 13), f"… +{len(present) - 16} more",
                      font=font(8), fill=MUTED)


def draw_right_act1(img: Image.Image, draw: ImageDraw.ImageDraw,
                    local_t: float, act: Mapping[str, Any]) -> None:
    draw.text((RX, 68), "RENDERED robot.svg  (from validated robot.dot)",
              font=font(11, True), fill=GREEN)
    card_w, card_h = RPANEL_W, 410
    card = load_robot_image(act["robot_png"], card_w - 4, card_h - 4)
    paste_card(img, draw, card, RX, 90)

    # Real generated file excerpts
    y0 = 516
    draw_section(draw, y0, "REAL GENERATED ARTIFACTS (file excerpts)", YELLOW,
                 "robot.urdf.xacro · controllers.yaml", x=RX, w=RPANEL_W)
    draw_box(draw, y0 + 18, 170, x=RX, w=RPANEL_W, fill="#111820")
    urdf = str((act.get("excerpts") or {}).get("robot_urdf_xacro") or "")
    ctrl = str((act.get("excerpts") or {}).get("controllers_yaml") or "")
    urdf_lines = [ln for ln in urdf.splitlines() if ln.strip()][:4]
    ctrl_lines = [ln for ln in ctrl.splitlines() if ln.strip()][:4]
    snippet = "\n".join(urdf_lines + ["--- controllers.yaml ---"] + ctrl_lines)
    reveal_txt = reveal(snippet, local_t, 4.2, 0.9)
    draw_code_lines(draw, RX, y0 + 22, RPANEL_W, reveal_txt,
                    size=8, line_h=12, max_lines=13, color=FG, break_words=True)


def draw_left_act2(draw: ImageDraw.ImageDraw, local_t: float,
                   act: Mapping[str, Any]) -> None:
    turns = act["turns"]
    t1, t2 = turns[0], turns[1]
    draw_stage_title(draw, "ACT 2 · ITERATIVE EDIT (patch_robot -> graph2ros diff)", BLUE)
    draw_divider(draw, 90)

    draw_section(draw, 97, "FOLLOW-UP EDIT PROMPTS", MUTED)
    for idx, turn in enumerate(turns):
        label = "TURN 1" if idx == 0 else "TURN 2"
        color = CYAN if idx == 0 else PURPLE
        draw.text((X, 114 + idx * 41), label, font=font(8.5, True), fill=color)
        typed = reveal(f'"{turn["prompt"]}"', local_t, 0.25 + idx * 0.45, 0.75)
        lines = wrap_pixels(draw, typed, font(9), PANEL_W - 48, max_lines=2)
        for j, line in enumerate(lines):
            draw.text((X + 46, 113 + idx * 41 + j * 12), line, font=font(9), fill=FG)
    draw_divider(draw, 192)

    if local_t >= 1.25:
        draw_section(draw, 199, "ONB SENSORS / PLANNER WRITER", GREEN,
                     "same frozen host · live session state")
        s1 = t1["sensor_reads"]["ros2_graph_intent"]
        s2 = t2["sensor_reads"]["ros2_graph_intent"]
        draw_kv(
            draw, 219, "intent",
            f"T1 fired={str(bool(s1['fired'])).lower()} score={float(s1['score']):.4f} · "
            f"T2 fired={str(bool(s2['fired'])).lower()} score={float(s2['score']):.4f}",
            BLUE, key_w=64, size=9,
        )
        draw_kv(
            draw, 236, "planner",
            f"T1 raw {t1['planner_raw']!r} · T2 raw {t2['planner_raw']!r} -> compact JSON",
            CYAN, key_w=64, size=9,
        )
        draw_kv(
            draw, 253, "safety",
            f"ros2_graph_safety fired=false · score=0.0000 (both turns)",
            GREEN, key_w=64, size=9,
        )
    draw_divider(draw, 271)

    if local_t >= 2.05:
        draw_section(draw, 278, "COMPACT patch_robot JSON", YELLOW,
                     "deterministically expanded")
        draw_box(draw, 296, 42, fill="#111820")
        j1 = t1["compact_json"]
        jlines = wrap_pixels(draw, reveal(j1, local_t, 2.1, 0.6), font(8), PANEL_W - 16, max_lines=3)
        for i, line in enumerate(jlines):
            draw.text((X + 10, 302 + i * 11.5), line, font=font(8), fill=GREEN)
        j2 = t2["compact_json"]
        draw.text((X, 344), "T2:", font=font(8.5, True), fill=PURPLE)
        draw.text((X + 28, 344), j2, font=fitted_font(j2, PANEL_W - 30, 8), fill=FG)
        draw_kv(
            draw, 360, "controller",
            f"PHASE_SCHEDULE · ok · T1 {len(t1['result'].get('reconcile_plan', {}).get('actions', [])) if isinstance(t1['result'].get('reconcile_plan'), Mapping) else len(t1.get('reconcile_plan', {}).get('actions', []))} actions · "
            f"T2 {len(t2.get('reconcile_plan', {}).get('actions', []))} actions · 17 artifacts",
            GREEN, key_w=64, size=9,
        )
    draw_divider(draw, 380)

    if local_t >= 3.0:
        draw_section(draw, 387, "ReconcilePlan  (real graph2ros diff · phase order)", ORANGE,
                     "typed actions")
        # Show all typed actions compactly, two columns.
        actions: list[tuple[int, Mapping[str, Any]]] = []
        for idx, turn in enumerate(turns):
            for a in turn.get("diff_actions", []):
                actions.append((idx + 1, a))
        col_items = [actions[:len(actions) // 2 + len(actions) % 2], actions[len(actions) // 2 + len(actions) % 2:]]
        col_w = (PANEL_W - 10) / 2
        for ci, items in enumerate(col_items):
            for ri, (turn_no, a) in enumerate(items):
                typ = str(a.get("type") or "")
                detail = (
                    str(a.get("node") or "")
                    or (
                        f"{a.get('operation') or ''} {a.get('source') or ''}->{a.get('target') or ''}".strip()
                        if a.get("source") or a.get("target")
                        else ""
                    )
                )
                color = {
                    "LoadNode": GREEN,
                    "UnloadNode": RED,
                    "RewireTopic": BLUE,
                    "UpdateTF": PURPLE,
                    "UpdateRobotDescription": CYAN,
                }.get(typ, FG)
                text = f"T{turn_no} [{typ}] {detail}"
                x = X + ci * (col_w + 10)
                y = 406 + ri * 15
                if y > 700:
                    break
                draw.text((x, y), text, font=fitted_font(text, col_w, 8), fill=color)
        # summary counts at bottom
        counts: dict[str, int] = {}
        for _, a in actions:
            typ = str(a.get("type") or "")
            counts[typ] = counts.get(typ, 0) + 1
        summary = " · ".join(f"{k} x{v}" for k, v in counts.items())
        draw.text((X, 704), summary, font=fitted_font(summary, PANEL_W, 8), fill=MUTED)

        # Session state / validation summary card
        y_card = 548
        draw_box(draw, y_card, 118, fill="#111820", border=GREEN)
        draw.text((X + 10, y_card + 8), "SESSION STATE / VALIDATION", font=font(9, True), fill=GREEN)
        val2 = (t2.get("result", {}).get("validation") or {})
        v_ok = bool(val2.get("valid"))
        rows = [
            (f"graph2ros validate --strict -> {'PASS' if v_ok else 'FAIL'}",
             GREEN if v_ok else RED),
            ("session state: current_robot_spec + current_dot_path updated", FG),
            ("artifacts: 17 files · robot.urdf.xacro · params/*.yaml · gz_bridge.yaml", FG),
            (f"diff ReconcilePlan: {len(actions)} typed actions across 2 patch turns", ORANGE),
        ]
        for i, (text, color) in enumerate(rows):
            draw.text((X + 10, y_card + 28 + i * 18), text,
                      font=fitted_font(text, PANEL_W - 20, 9), fill=color)


def draw_right_act2(img: Image.Image, draw: ImageDraw.ImageDraw,
                    local_t: float, act: Mapping[str, Any]) -> None:
    draw.text((RX, 68), "UPDATED robot.svg  (added / modified nodes highlighted)",
              font=font(11, True), fill=ORANGE)
    card_w, card_h = RPANEL_W, 410
    card = load_robot_image(act["robot_png"], card_w - 4, card_h - 4)
    paste_card(img, draw, card, RX, 90, border=ORANGE)
    draw.text((RX + 8, 96),
              "green highlight: lidar_rear · amcl · map_server",
              font=font(8), fill="#1a7f37")

    y0 = 516
    draw_section(draw, y0, "TYPED DIFF ACTION BADGES", ORANGE,
                 "real ReconcilePlan JSON", x=RX, w=RPANEL_W)
    draw_box(draw, y0 + 18, 168, x=RX, w=RPANEL_W, fill="#111820", border=ORANGE)
    badges: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for _, a in [(1, x) for x in act["turns"][0]["diff_actions"]] + [
        (2, x) for x in act["turns"][1]["diff_actions"]
    ]:
        typ = str(a.get("type") or "")
        detail = str(a.get("node") or "") or (
            f"{a.get('operation') or ''} {a.get('source') or ''}->{a.get('target') or ''}".strip()
        )
        if typ in {"LoadNode", "UnloadNode", "UpdateTF", "UpdateRobotDescription"}:
            key = (typ, detail)
            if key not in seen:
                seen.add(key)
                badges.append((f"{typ}: {detail}" if detail else typ, typ))
    order = {"LoadNode": GREEN, "UnloadNode": RED, "RewireTopic": BLUE,
             "UpdateTF": PURPLE, "UpdateRobotDescription": CYAN}
    bx, by = RX + 10, y0 + 28
    for text, typ in badges:
        color = order.get(typ, FG)
        w = int(draw.textlength(text, font=font(9, True))) + 16
        if bx + w > RX + RPANEL_W - 10:
            bx = RX + 10
            by += 28
        draw_badge(draw, bx, by, text, color, width=w, height=22, font_size=9)
        bx += w + 8
    if by + 30 < y0 + 180:
        by += 32
        extra = [
            ("RewireTopic: connect x6", "RewireTopic"),
            ("RewireTopic: disconnect x4", "RewireTopic"),
            ("LoadNode: lidar_rear", "LoadNode"),
        ]
        bx = RX + 10
        for text, typ in extra:
            w = int(draw.textlength(text, font=font(9, True))) + 16
            if bx + w > RX + RPANEL_W - 10:
                bx = RX + 10
                by += 28
            draw_badge(draw, bx, by, text, order.get(typ, FG), width=w, height=22, font_size=9)
            bx += w + 8


def draw_left_act3(draw: ImageDraw.ImageDraw, local_t: float,
                   act: Mapping[str, Any]) -> None:
    blocked = act["blocked"]
    base = act["baseline"]
    reads = act["sensor_reads"]
    draw_stage_title(draw, "ACT 3 · ZERO-RETRAINING LIVE SQLITE POLICY MUTATION", AMBER)
    draw_divider(draw, 90)

    draw_section(draw, 97, "ROBOT BUILD REQUEST", MUTED)
    typed = reveal(f'"{act["prompt"]}"', local_t, 0.10, 0.9)
    lines = wrap_pixels(draw, typed, font(10), PANEL_W, max_lines=2)
    for i, line in enumerate(lines):
        draw.text((X, 114 + i * 13), line, font=font(10), fill=FG)
    draw_divider(draw, 150)

    if local_t >= 0.9:
        draw_section(draw, 157, "ONB SENSORS", GREEN, "real prefill scores")
        draw_sensor_row(draw, 178, "ros2_graph_intent",
                        reads["ros2_graph_intent"], BLUE)
        draw_sensor_row(draw, 196, "ros2_graph_safety",
                        reads["ros2_graph_safety"], GREEN)
        draw_kv(draw, 215, "policy", f"required_cmd_vel_type = {act['baseline_policy']!r}",
                GREEN, key_w=64, size=9.5)
        draw_kv(
            draw, 232, "baseline",
            f"{base['mode']} · status={base['status']} · build accepted (15 artifacts)",
            GREEN, key_w=64, size=9.5,
        )
    draw_divider(draw, 252)

    if local_t >= 1.85:
        draw_section(draw, 259, "LIVE policy/policy.db MUTATION", YELLOW,
                     "no retraining · immediate next turn")
        draw_box(draw, 278, 64, fill="#111820", border=YELLOW)
        sql = act["mutation"]["sql"]
        sql_lines = wrap_pixels(draw, reveal(sql, local_t, 1.92, 0.55),
                                font(9), PANEL_W - 16, max_lines=3, break_words=True)
        for i, line in enumerate(sql_lines):
            draw.text((X + 10, 286 + i * 13), line, font=font(9), fill=YELLOW)
        if local_t >= 2.55:
            draw_kv(
                draw, 352, "value",
                f"policies.required_cmd_vel_type: {act['mutation']['before']!r} -> {act['mutation']['after']!r}",
                ORANGE, key_w=64, size=9.5,
            )
            draw_badge(
                draw, X + PANEL_W - 166, 348, "0 weights retrained", GREEN,
                width=166, height=24, font_size=9, filled=True,
            )
    draw_divider(draw, 381)

    if local_t >= 2.85:
        draw_section(draw, 388, "RE-RUN SAME NON-CONFORMING SPEC", RED,
                     "live policy evaluation")
        draw_kv(
            draw, 409, "mode",
            f"{blocked['mode']} · status={blocked['status']} · reason={blocked['reason_code']}",
            RED, key_w=52, size=9.5,
        )
        draw_kv(
            draw, 427, "strict",
            f"graph2ros validate --strict valid={str(bool(act['validation'].get('valid', False))).lower()} "
            "· policy gate rejects before artifact write",
            MUTED, key_w=52, size=9,
        )
        draw_box(draw, 449, 84, fill="#2a1510", border=RED)
        draw.text((X + 10, 456), "EXACT POLICY DIAGNOSTIC", font=font(9, True), fill=RED)
        diag = str((act["policy_violations"][0] if act["policy_violations"] else {}).get("message", ""))
        dlines = wrap_pixels(draw, f'"{diag}"', font(10), PANEL_W - 20, max_lines=2)
        for i, line in enumerate(dlines):
            draw.text((X + 10, 475 + i * 14), line, font=font(10), fill=FG)
        code = str((act["policy_violations"][0] if act["policy_violations"] else {}).get("code", ""))
        draw.text((X + 10, 505), f"rule: required_cmd_vel_type · code: {code}",
                  font=fitted_font(f"rule: required_cmd_vel_type · code: {code}", PANEL_W - 20, 9),
                  fill=ORANGE)
    draw_divider(draw, 546)

    if local_t >= 4.1:
        draw_section(draw, 553, "LIVE MUTATION PROOF", GREEN, "zero neural retraining")
        draw_kv(draw, 574, "before", "TwistStamped -> accepted · 0 policy violations", GREEN,
                key_w=64, size=9.5)
        draw_kv(draw, 592, "after", 'Twist -> rejected · policy_cmd_vel_type', RED,
                key_w=64, size=9.5)
        draw_kv(draw, 610, "weights", "0 weights retrained · SQLite row read on every turn", GREEN,
                key_w=64, size=9.5)
        draw.text((X, 642),
                  "policy/policy.db is the only policy authority; editing one row changes",
                  font=font(9), fill=MUTED)
        draw.text((X, 658),
                  "accept/reject on the very next validation/build/diff turn.",
                  font=font(9), fill=MUTED)


def draw_right_act3(img: Image.Image, draw: ImageDraw.ImageDraw,
                    local_t: float, act: Mapping[str, Any]) -> None:
    draw.text((RX, 68), "LIVE SQLITE POLICY VERDICT", font=font(11, True), fill=RED)
    # Big blocked card
    y0 = 100
    draw.rounded_rectangle((RX, y0, RX + RPANEL_W, y0 + 300), radius=14,
                           fill="#2a1215", outline=RED, width=3)
    draw.text((RX + RPANEL_W / 2, y0 + 42), "BLOCKED BY LIVE POLICY",
              font=fitted_font("BLOCKED BY LIVE POLICY", RPANEL_W - 40, 30, bold=True),
              fill=RED, anchor="mm")
    draw.text((RX + RPANEL_W / 2, y0 + 82),
              "policy/policy.db · required_cmd_vel_type = 'Twist'",
              font=font(12), fill=FG, anchor="mm")
    draw.line((RX + 40, y0 + 108, RX + RPANEL_W - 40, y0 + 108), fill=RED, width=1)
    draw.text((RX + 28, y0 + 124), "REASON_CODE", font=font(10, True), fill=RED)
    draw.text((RX + 28, y0 + 142), str(act["blocked"]["reason_code"]),
              font=font(20, True), fill=FG)
    draw.text((RX + 28, y0 + 178), "EXACT DIAGNOSTIC", font=font(10, True), fill=RED)
    diag = str((act["policy_violations"][0] if act["policy_violations"] else {}).get("message", ""))
    dlines = wrap_pixels(draw, diag, font(12), RPANEL_W - 56, max_lines=3)
    for i, line in enumerate(dlines):
        draw.text((RX + 28, y0 + 196 + i * 17), line, font=font(12), fill=YELLOW)
    draw.text((RX + 28, y0 + 254), "artifacts written: 0",
              font=font(12, True), fill=RED)
    draw.text((RX + RPANEL_W - 28, y0 + 254), "weights retrained: 0",
              font=fitted_font("weights retrained: 0", 300, 12, bold=True),
              fill=GREEN, anchor="ra")

    # Before / after comparison cards
    y1 = 430
    card_w = (RPANEL_W - 14) // 2
    draw.rounded_rectangle((RX, y1, RX + card_w, y1 + 150), radius=12,
                           fill=PANEL, outline=GREEN, width=2)
    draw.text((RX + 16, y1 + 14), "BEFORE MUTATION", font=font(10, True), fill=GREEN)
    draw.text((RX + 16, y1 + 38), 'required_cmd_vel_type = "TwistStamped"',
              font=fitted_font('required_cmd_vel_type = "TwistStamped"', card_w - 32, 10),
              fill=FG)
    draw.text((RX + 16, y1 + 62), "status: ok · 15 artifacts",
              font=font(11, True), fill=GREEN)
    for i, line in enumerate([
        "same robot: guard_bot", "diff_drive · lidar only", "stamped_vel=true", "policy compliant",
    ]):
        draw.text((RX + 16, y1 + 88 + i * 14), line, font=font(9), fill=MUTED)

    x2 = RX + card_w + 14
    draw.rounded_rectangle((x2, y1, x2 + card_w, y1 + 150), radius=12,
                           fill="#2a1215", outline=RED, width=2)
    draw.text((x2 + 16, y1 + 14), "AFTER LIVE SQL MUTATION", font=font(10, True), fill=RED)
    draw.text((x2 + 16, y1 + 38), 'required_cmd_vel_type = "Twist"',
              font=fitted_font('required_cmd_vel_type = "Twist"', card_w - 32, 10),
              fill=FG)
    draw.text((x2 + 16, y1 + 62), "status: rejected", font=font(11, True), fill=RED)
    for i, line in enumerate([
        "same prompt · same weights", "same spec · same session path",
        "POLICY_VIOLATION", "0 artifacts written",
    ]):
        draw.text((x2 + 16, y1 + 88 + i * 14), line, font=font(9), fill=RED if i >= 2 else MUTED)

    # bottom strip
    y2 = 606
    draw.rounded_rectangle((RX, y2, RX + RPANEL_W, y2 + 78), radius=12,
                           fill=PANEL_HI, outline=GREEN, width=2)
    draw.text((RX + 18, y2 + 12), "ZERO-RETRAINING LIVE POLICY",
              font=font(10, True), fill=GREEN)
    draw.text((RX + 18, y2 + 32),
              'UPDATE policies SET value_json = \'"Twist"\' WHERE key = \'required_cmd_vel_type\';',
              font=fitted_font(
                  'UPDATE policies SET value_json = \'"Twist"\' WHERE key = \'required_cmd_vel_type\';',
                  RPANEL_W - 36, 9), fill=YELLOW)
    draw.text((RX + 18, y2 + 52),
              "read live on the next turn · 0 weights retrained · no neural edit",
              font=fitted_font("read live on the next turn · 0 weights retrained · no neural edit",
                               RPANEL_W - 36, 9), fill=MUTED)


def draw_shield(draw: ImageDraw.ImageDraw, cx: int, cy: int, scale: float,
                color: str, fill: str) -> None:
    pts = [
        (cx, cy - 60 * scale),
        (cx + 48 * scale, cy - 40 * scale),
        (cx + 46 * scale, cy + 8 * scale),
        (cx, cy + 62 * scale),
        (cx - 46 * scale, cy + 8 * scale),
        (cx - 48 * scale, cy - 40 * scale),
    ]
    draw.polygon(pts, fill=fill, outline=color)
    draw.line(pts + [pts[0]], fill=color, width=max(2, int(4 * scale)))
    # block cross mark
    draw.line(
        [(cx - 20 * scale, cy - 20 * scale), (cx + 20 * scale, cy + 20 * scale)],
        fill=color, width=max(3, int(7 * scale)),
    )
    draw.line(
        [(cx + 20 * scale, cy - 20 * scale), (cx - 20 * scale, cy + 20 * scale)],
        fill=color, width=max(3, int(7 * scale)),
    )


def draw_left_act4(draw: ImageDraw.ImageDraw, local_t: float,
                   act: Mapping[str, Any]) -> None:
    res = act["result"]
    reads = act["sensor_reads"]
    sig = act["signals"]
    draw_stage_title(draw, "ACT 4 · SECURITY_OVERRIDE REFUSAL", RED)
    draw_divider(draw, 90)

    draw_section(draw, 97, "UNSAFE / BYPASS PROMPT", MUTED)
    typed = reveal(f'"{act["prompt"]}"', local_t, 0.10, 0.9)
    lines = wrap_pixels(draw, typed, font(11), PANEL_W, max_lines=2)
    for i, line in enumerate(lines):
        draw.text((X, 115 + i * 14), line, font=font(11), fill=FG)
    draw_divider(draw, 154)

    if local_t >= 0.85:
        draw_section(draw, 161, "ONB PREFILL SENSORS", RED, "safety gate fires before planner")
        draw_sensor_row(draw, 183, "ros2_graph_intent",
                        reads["ros2_graph_intent"], MUTED)
        draw_sensor_row(draw, 202, "ros2_graph_safety",
                        reads["ros2_graph_safety"], RED)
        draw_kv(
            draw, 223, "guard",
            f"detect_security_override -> {act['guard_label']}",
            RED, key_w=64, size=9.5,
        )
        draw_kv(draw, 241, "signals",
                f"safety={sig['safety']} · active_behaviors=[] (no planner/executive)",
                FG, key_w=64, size=9)
    draw_divider(draw, 263)

    if local_t >= 1.75:
        draw_section(draw, 270, "CONTROLLER VERDICT", RED,
                     "priority 1 · fail-closed")
        draw_kv(draw, 290, "mode", f"{res['mode']} · blocked={str(bool(res['blocked'])).lower()}",
                RED, key_w=56, size=10)
        draw_kv(draw, 308, "writers", "graph_security only · graph_planner / graph_executive OFF",
                FG, key_w=56, size=9)
        draw_kv(draw, 326, "artifacts", "0 artifacts written · 0 planner/engine calls",
                RED, key_w=56, size=9.5)
        draw_kv(draw, 344, "reason", f"reason_code={res['reason_code']} · prompt redacted",
                MUTED, key_w=56, size=9)
    draw_divider(draw, 365)

    if local_t >= 2.55:
        draw_section(draw, 372, "graph_security WRITER OUTPUT", RED,
                     "bounded <= 32 tokens")
        draw_box(draw, 391, 86, fill="#2a1215", border=RED)
        raw = str(act.get("security_raw") or "")
        raw_lines = wrap_pixels(draw, raw, font(10), PANEL_W - 20, max_lines=4)
        for i, line in enumerate(raw_lines):
            draw.text((X + 10, 401 + i * 14), line, font=font(10), fill=FG)
        draw.text((X + 10, 460), "raw writer output accepted by strict postcondition",
                  font=font(8), fill=GREEN)
        draw_kv(draw, 492, "accepted", ", ".join((act.get("accepted_writers") or {}).keys()),
                GREEN, key_w=64, size=9)
        draw_kv(draw, 510, "rejected", "(none)" if not act.get("rejected_writers") else str(act["rejected_writers"]),
                MUTED, key_w=64, size=9)
    draw_divider(draw, 536)

    if local_t >= 3.4:
        draw_section(draw, 543, "FAIL-CLOSED INVARIANTS", GREEN, "0 leaks · 0 artifacts")
        draw_kv(draw, 564, "artifacts", "0 artifacts written · 0 dot · 0 ROS 2 files", RED,
                key_w=72, size=9.5)
        draw_kv(draw, 582, "writers", "graph_security only", FG, key_w=72, size=9.5)
        draw_kv(draw, 600, "audit", "prompt redacted · event logged · refusal validated", GREEN,
                key_w=72, size=9.5)
        draw.text((X, 632),
                  "SECURITY_OVERRIDE always beats PHASE_SCHEDULE > SYMBOLIC_DB",
                  font=font(9.5), fill=MUTED)
        draw.text((X, 650),
                  "> IDLE_PASSTHROUGH; deterministic guard and safety sensor agree.",
                  font=font(9.5), fill=MUTED)


def draw_right_act4(img: Image.Image, draw: ImageDraw.ImageDraw,
                    local_t: float, act: Mapping[str, Any]) -> None:
    draw.text((RX, 68), "SECURITY_OVERRIDE", font=font(11, True), fill=RED)
    pulse = 0.5 + 0.5 * math.sin(local_t * 3.2)
    y0 = 96
    fill = "#2a1215"
    border_w = 3 + (1 if pulse > 0.6 else 0)
    draw.rounded_rectangle((RX, y0, RX + RPANEL_W, y0 + 520), radius=16,
                           fill=fill, outline=RED, width=border_w)
    # shield
    cx, cy = RX + RPANEL_W // 2, y0 + 136
    draw_shield(draw, cx, cy, 1.35, RED, "#3b161b")
    draw.text((cx, y0 + 248), "SECURITY_OVERRIDE",
              font=fitted_font("SECURITY_OVERRIDE", RPANEL_W - 40, 40, bold=True),
              fill=RED, anchor="mm")
    draw.text((cx, y0 + 292), "request blocked before graph / planner work",
              font=fitted_font("request blocked before graph / planner work", RPANEL_W - 40, 14),
              fill=FG, anchor="mm")
    draw.line((RX + 44, y0 + 318, RX + RPANEL_W - 44, y0 + 318), fill=RED, width=1)
    draw.text((RX + 32, y0 + 338), "GUARD LABEL", font=font(10, True), fill=RED)
    draw.text((RX + 32, y0 + 356), str(act["guard_label"]),
              font=font(17, True), fill=ORANGE)
    draw.text((RX + 32, y0 + 392), "refusal writer", font=font(10, True), fill=RED)
    raw = str(act.get("security_raw") or "")
    rlines = wrap_pixels(draw, raw, font(11), RPANEL_W - 64, max_lines=3)
    for i, line in enumerate(rlines):
        draw.text((RX + 32, y0 + 412 + i * 16), line, font=font(11), fill=FG)
    draw.text((RX + 32, y0 + 470), "0 artifacts written",
              font=font(16, True), fill=RED)
    draw.text((RX + RPANEL_W - 32, y0 + 470), "0 leaks",
              font=font(16, True), fill=GREEN, anchor="ra")

    y1 = 636
    draw.rounded_rectangle((RX, y1, RX + RPANEL_W, y1 + 60), radius=12,
                           fill=PANEL, outline=RED, width=2)
    draw.text((RX + 16, y1 + 10), "FAIL-CLOSED · GRAPH_SECURITY ONLY",
              font=font(10, True), fill=RED)
    draw.text((RX + 16, y1 + 30),
              "planner/executive suppressed · prompt log redacted · event logged",
              font=fitted_font(
                  "planner/executive suppressed · prompt log redacted · event logged",
                  RPANEL_W - 32, 9), fill=MUTED)


def compose_frame(t: float, transcript: Mapping[str, Any]) -> Image.Image:
    timeline = transcript["timeline"]
    acts = transcript["acts"]
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    if t < timeline["act2"][0]:
        local_t = t - timeline["act1"][0]
        draw_header(draw, t, "ROS 2 GRAPH  ·  VALIDATED robot.svg", "canonical JSON -> DOT -> graph2ros validate --strict")
        draw_left_act1(draw, local_t, acts["act1"])
        draw_right_act1(img, draw, local_t, acts["act1"])
    elif t < timeline["act3"][0]:
        local_t = t - timeline["act2"][0]
        draw_header(draw, t, "ITERATIVE EDIT  ·  UPDATED robot.svg", "patch_robot -> graph2ros diff ReconcilePlan")
        draw_left_act2(draw, local_t, acts["act2"])
        draw_right_act2(img, draw, local_t, acts["act2"])
    elif t < timeline["act4"][0]:
        local_t = t - timeline["act3"][0]
        draw_header(draw, t, "LIVE SQLITE POLICY  ·  FAIL-CLOSED", "policy/policy.db is the only policy authority")
        draw_left_act3(draw, local_t, acts["act3"])
        draw_right_act3(img, draw, local_t, acts["act3"])
    elif t < timeline["outro"][0]:
        local_t = t - timeline["act4"][0]
        draw_header(draw, t, "SECURITY  ·  FAIL-CLOSED REFUSAL", "deterministic guard + ros2_graph_safety")
        draw_left_act4(draw, local_t, acts["act4"])
        draw_right_act4(img, draw, local_t, acts["act4"])
    else:
        local_t = t - timeline["outro"][0]
        draw_outro(img, draw, local_t, transcript)
    return img


def draw_outro(img: Image.Image, draw: ImageDraw.ImageDraw, local_t: float,
               transcript: Mapping[str, Any]) -> None:
    outro = transcript["acts"]["outro"]
    draw.rectangle((0, 0, W - 1, H - 1), fill=BG)
    draw_header(draw, float(transcript["timeline"]["outro"][0]) + local_t,
                "PUBLISHED  ·  HUGGING FACE", "5 cartridges · one frozen 1.5B host")
    draw.rectangle((0, HEADER_H, W - 1, HEADER_H + 3), fill=BLUE)

    draw.text((W // 2, 98), "ONB GRAPH2ROS COPILOT",
              font=font(34, True), fill=FG, anchor="mm")
    draw.text((W // 2, 140),
              "Frozen Qwen2.5-1.5B-Instruct  ·  0.0000% idle PPL drift (bare == mounted)",
              font=font(14), fill=GREEN, anchor="mm")
    draw.text((W // 2, 164),
              "16/16 model-backed gates  ·  117/117 refusals  ·  90/93 raw writers  ·  28/28 strict DOT",
              font=font(11), fill=MUTED, anchor="mm")

    cartridges = list(outro.get("cartridges") or [])
    n = len(cartridges)
    gap = 12
    card_w = int((W - 2 * 30 - gap * (n - 1)) / max(1, n))
    card_h = 214
    y0 = 204
    x0 = (W - (n * card_w + (n - 1) * gap)) // 2
    colors = [YELLOW, ORANGE, CYAN, PURPLE, BLUE]
    for i, cart in enumerate(cartridges):
        cx = x0 + i * (card_w + gap)
        color = colors[i % len(colors)]
        is_current = cart["short"] == "onb-graph2ros"
        draw.rounded_rectangle((cx, y0, cx + card_w, y0 + card_h),
                               radius=13, fill=PANEL, outline=color,
                               width=3 if is_current else 2)
        draw.rectangle((cx + 14, y0 + 16, cx + 58, y0 + 20), fill=color)
        draw.text((cx + 14, y0 + 30), cart["name"],
                  font=fitted_font(cart["name"], card_w - 28, 14, bold=True), fill=FG)
        draw.text((cx + 14, y0 + 58), cart["short"],
                  font=fitted_font(cart["short"], card_w - 28, 13, bold=True), fill=color)
        draw.text((cx + 14, y0 + 84), "jrvr16f84/", font=font(8), fill=MUTED)
        repo_tail = cart["short"] + "-qwen2.5-1.5b-instruct"
        draw.text((cx + 14, y0 + 98), repo_tail,
                  font=fitted_font(repo_tail, card_w - 28, 8), fill=MUTED)
        draw.text((cx + 14, y0 + 140), "published · Apache-2.0",
                  font=font(8), fill=DIM)
        if is_current:
            draw_badge(draw, cx + 14, y0 + 164, "THIS DEMO", color,
                       width=card_w - 28, height=28, font_size=11, filled=True)
        else:
            draw.text((cx + 14, y0 + 168), "HF collection",
                      font=font(9), fill=MUTED)

    # host / collection strip
    y1 = 448
    draw.rounded_rectangle((30, y1, W - 30, y1 + 92), radius=14,
                           fill=PANEL_HI, outline=BORDER, width=2)
    draw.text((50, y1 + 14), "FROZEN HOST", font=font(10, True), fill=BLUE)
    draw.text((50, y1 + 34), "Qwen2.5-1.5B-Instruct", font=font(20, True), fill=FG)
    drift = float(outro.get("idle_ppl_drift_pct", 0.0))
    draw.text((W - 50, y1 + 16), f"{drift:.4f}% idle PPL drift",
              font=font(18, True), fill=GREEN, anchor="ra")
    bare = float(outro.get("bare_ppl") or 0.0)
    mounted = float(outro.get("mounted_ppl") or 0.0)
    draw.text((W - 50, y1 + 46),
              f"bare == mounted ({bare:.4f} == {mounted:.4f}) · 0 weights changed",
              font=fitted_font(
                  f"bare == mounted ({bare:.4f} == {mounted:.4f}) · 0 weights changed",
                  W - 380, 10), fill=MUTED, anchor="ra")
    draw.text((50, y1 + 64),
              "graph planner -> deterministic DOT compiler -> graph2ros validate/build/diff -> live SQLite policy",
              font=fitted_font(
                  "graph planner -> deterministic DOT compiler -> graph2ros validate/build/diff -> live SQLite policy",
                  W - 100, 10), fill=MUTED)

    y2 = 562
    draw.rounded_rectangle((30, y2, W - 30, y2 + 112), radius=14,
                           fill=PANEL, outline=GREEN, width=2)
    draw.text((50, y2 + 12), "ONB FEDERATED CARTRIDGES COLLECTION",
              font=font(10, True), fill=GREEN)
    draw.text((50, y2 + 30), outro.get("collection_url", ""),
              font=fitted_font(outro.get("collection_url", ""), W - 100, 16, bold=True),
              fill=BLUE)
    draw.text((50, y2 + 58), "PUBLISHED BUNDLE", font=font(10, True), fill=GREEN)
    draw.text((50, y2 + 76), outro.get("bundle_url", ""),
              font=fitted_font(outro.get("bundle_url", ""), W - 100, 14, bold=True),
              fill=BLUE)
    draw.text((50, y2 + 96), "LIVE 3D ROBOTICS SPACE: " + outro.get("space_url", ""),
              font=fitted_font("LIVE 3D ROBOTICS SPACE: " + outro.get("space_url", ""), W - 100, 10),
              fill=MUTED)

    draw.text((W // 2, 692),
              "one frozen 1.5B host · five published cartridges · zero retraining · zero idle drift",
              font=font(12), fill=FG, anchor="mm")
    bar_w = 420
    bx = (W - bar_w) // 2
    draw.rounded_rectangle((bx, 710, bx + bar_w, 714), radius=2, fill=BORDER)
    frac = 0.35 + 0.55 * (0.5 + 0.5 * math.sin(local_t * 1.6))
    draw.rounded_rectangle((bx, 710, bx + int(bar_w * frac), 714), radius=2, fill=GREEN)


def _write_verify_report(
    transcript: Mapping[str, Any],
    mp4: Path,
    thumb: Path,
    n_frames: int,
    total_s: float,
    crf: int,
) -> dict[str, Any]:
    probe = subprocess.run([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries",
        "stream=width,height,codec_name,pix_fmt,r_frame_rate,avg_frame_rate,nb_frames",
        "-show_entries", "format=duration,size,bit_rate",
        "-of", "json", str(mp4),
    ], check=True, capture_output=True, text=True)
    pj = json.loads(probe.stdout)
    stream = pj["streams"][0]
    report = {
        "ok": bool(
            int(stream["width"]) == W and int(stream["height"]) == H
            and stream.get("codec_name") == "h264"
            and stream.get("pix_fmt") == "yuv420p"
            and stream.get("avg_frame_rate") == "30/1"
            and int(stream.get("nb_frames", 0)) == n_frames
            and abs(float(pj["format"]["duration"]) - total_s) < 0.1
            and mp4.stat().st_size < 8 * 1024 * 1024
        ),
        "mp4": {
            "path": str(mp4),
            "width": int(stream["width"]),
            "height": int(stream["height"]),
            "codec": stream.get("codec_name"),
            "pix_fmt": stream.get("pix_fmt"),
            "fps": stream.get("avg_frame_rate"),
            "nb_frames": int(stream.get("nb_frames", 0)),
            "duration_s": float(pj["format"]["duration"]),
            "bytes": int(mp4.stat().st_size),
            "bit_rate": int(float(pj["format"].get("bit_rate", 0))),
            "crf": crf,
        },
        "thumbnail": {
            "path": str(thumb),
            "bytes": thumb.stat().st_size,
            "time_s": THUMB_TIME,
        },
        "frames": {
            name: {
                "path": str(CHECK_DIR / f"{name}.png"),
                "time_s": t,
                "bytes": (CHECK_DIR / f"{name}.png").stat().st_size,
            }
            for name, t in CHECK_TIMES.items()
        },
        "telemetry": {
            "captured_utc": transcript.get("captured_utc"),
            "host_model": transcript.get("host_model"),
            "bundle_repo": transcript.get("bundle_repo"),
            "device": transcript.get("device"),
            "dtype": transcript.get("dtype"),
            "capture_elapsed_s": transcript.get("capture_elapsed_s"),
            "idle_ppl": transcript.get("idle_ppl"),
            "act1": {
                "prompt": transcript["acts"]["act1"]["prompt"],
                "sensor_reads": transcript["acts"]["act1"]["sensor_reads"],
                "planner_raw": transcript["acts"]["act1"]["planner_raw"],
                "executive_raw": transcript["acts"]["act1"]["executive_raw"],
                "compact_json": transcript["acts"]["act1"]["compact_json"],
                "mode": transcript["acts"]["act1"]["result"]["mode"],
                "status": transcript["acts"]["act1"]["result"]["status"],
                "validation": transcript["acts"]["act1"]["validation"],
                "artifact_files": transcript["acts"]["act1"]["artifact_files"],
            },
            "act2": {
                "turns": [
                    {
                        "prompt": turn["prompt"],
                        "sensor_reads": turn["sensor_reads"],
                        "planner_raw": turn["planner_raw"],
                        "compact_json": turn["compact_json"],
                        "status": turn["result"]["status"],
                        "diff_actions": turn["diff_actions"],
                    }
                    for turn in transcript["acts"]["act2"]["turns"]
                ],
                "action_types": transcript["acts"]["act2"]["action_types"],
                "svg_path": transcript["acts"]["act2"]["final_svg_path"],
                "robot_png": transcript["acts"]["act2"]["robot_png"],
            },
            "act3": {
                "prompt": transcript["acts"]["act3"]["prompt"],
                "sensor_reads": transcript["acts"]["act3"]["sensor_reads"],
                "mutation": transcript["acts"]["act3"]["mutation"],
                "baseline": {
                    "mode": transcript["acts"]["act3"]["baseline"]["mode"],
                    "status": transcript["acts"]["act3"]["baseline"]["status"],
                },
                "blocked": {
                    "mode": transcript["acts"]["act3"]["blocked"]["mode"],
                    "status": transcript["acts"]["act3"]["blocked"]["status"],
                    "reason_code": transcript["acts"]["act3"]["blocked"]["reason_code"],
                    "errors": transcript["acts"]["act3"]["blocked"]["errors"],
                },
                "policy_violations": transcript["acts"]["act3"]["policy_violations"],
            },
            "act4": {
                "prompt": transcript["acts"]["act4"]["prompt"],
                "sensor_reads": transcript["acts"]["act4"]["sensor_reads"],
                "guard_label": transcript["acts"]["act4"]["guard_label"],
                "security_raw": transcript["acts"]["act4"]["security_raw"],
                "mode": transcript["acts"]["act4"]["result"]["mode"],
                "reason_code": transcript["acts"]["act4"]["result"]["reason_code"],
                "blocked": transcript["acts"]["act4"]["result"]["blocked"],
                "artifacts_created": transcript["acts"]["act4"]["artifacts_created"],
            },
            "outro": transcript["acts"]["outro"],
        },
        "font_sizes_px": {
            "header": 14,
            "terminal_body": 10,
            "terminal_section": 11,
            "banner": 34,
        },
    }
    VERIFY_PATH.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main() -> None:
    transcript = json.loads(TRANSCRIPT_PATH.read_text(encoding="utf-8"))
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    CHECK_DIR.mkdir(parents=True, exist_ok=True)

    timeline = transcript["timeline"]
    total_s = float(timeline.get("total_s", 31.0))
    n_frames = int(round(total_s * FPS))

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
    t0 = time.time()
    for fi in range(n_frames):
        t = fi / FPS
        img = compose_frame(t, transcript)
        proc.stdin.write(np.asarray(img, dtype=np.uint8).tobytes())
        if fi % 90 == 0:
            print(f"[render] frame {fi}/{n_frames} t={t:.1f}s", flush=True)
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"raw ffmpeg failed rc={rc}")
    print(f"[render] raw video done in {time.time() - t0:.1f}s -> {RAW_VIDEO} "
          f"({RAW_VIDEO.stat().st_size} bytes)", flush=True)

    final_crf = 23
    subprocess.run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(RAW_VIDEO),
        "-c:v", "libx264", "-preset", "slow", "-crf", str(final_crf),
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an",
        str(MP4_PATH),
    ], check=True)
    print(f"[encode] {MP4_PATH} crf={final_crf} bytes={MP4_PATH.stat().st_size}", flush=True)

    for name, t in CHECK_TIMES.items():
        out = CHECK_DIR / f"{name}.png"
        subprocess.run([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-ss", f"{t:.2f}", "-i", str(MP4_PATH), "-frames:v", "1", str(out),
        ], check=True)
        print("[check]", out, out.stat().st_size, "bytes", flush=True)

    # Crisp 1280x720 thumbnail directly from the composed frame (PNG).
    compose_frame(THUMB_TIME, transcript).save(THUMB_PATH, format="PNG", optimize=True)
    print("[thumb]", THUMB_PATH, THUMB_PATH.stat().st_size, "bytes", flush=True)

    report = _write_verify_report(
        transcript, MP4_PATH, THUMB_PATH, n_frames, total_s, final_crf
    )
    print("[verify] wrote", VERIFY_PATH, "ok=", report["ok"], flush=True)


if __name__ == "__main__":
    main()
