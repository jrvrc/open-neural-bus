"""Render the ONB Capability Router split-screen showcase video.

Reads the real model-backed transcript produced by ``demo_capture.py`` and
renders a 1920x1080 / 30 FPS H.264 MP4 plus verification snapshots and a
preview GIF in the same style/location as the existing ONB demo videos.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import textwrap
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
TRANSCRIPT_PATH = (
    ROOT
    / "examples"
    / "capability_router"
    / "demo_assets"
    / "capability_router_transcript.json"
)
MEDIA_DIR = ROOT / "docs" / "media"
MP4_PATH = MEDIA_DIR / "onb_capability_router_demo.mp4"
GIF_PATH = MEDIA_DIR / "onb_capability_router_preview.gif"
VERIFY_PATH = MEDIA_DIR / "onb_capability_router_demo_verify.json"
WORK_DIR = Path("/tmp/onb_capability_router_video")
CHECK_DIR = WORK_DIR / "check"
RAW_VIDEO = WORK_DIR / "raw_video.mp4"

W, H = 1920, 1080
HEADER_H = 72
LEFT_W = 900
RIGHT_X = LEFT_W
RIGHT_W = W - LEFT_W
FPS = 30

X = 24
PANEL_W = 852

BG = "#0d1117"
PANEL = "#161b22"
PANEL_HI = "#1c2430"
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

CHECK_TIMES = {
    "act1_hard_negative": 4.2,
    "act2_gap_recommend": 10.4,
    "act3_mounted_suppressed": 17.4,
    "act4_registry_growth_security": 21.8,
    "outro_card": 27.0,
}
# Additional transient inspection frames (not part of the 5 required checks).
EXTRA_INSPECT_TIMES = {"act4b_security_override": 24.55}


@lru_cache(maxsize=160)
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


def fitted_font(text: str, max_width: float, size: int, *, bold: bool = False,
                min_size: int = 9) -> ImageFont.FreeTypeFont:
    s = int(size)
    while s > min_size and font(s, bold).getlength(str(text)) > max_width:
        s -= 1
    return font(s, bold)


def wrap_pixels(draw: ImageDraw.ImageDraw, text: str, fnt: ImageFont.FreeTypeFont,
                max_width: float, *, max_lines: Optional[int] = None,
                break_words: bool = False) -> list[str]:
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
                        # Single overly long token: hard-break it.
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


def draw_header(draw: ImageDraw.ImageDraw, t: float) -> None:
    draw.rectangle((0, 0, W - 1, HEADER_H - 1), fill=PANEL)
    draw.line((0, HEADER_H - 1, W, HEADER_H - 1), fill=BORDER, width=2)
    draw.line((RIGHT_X, 0, RIGHT_X, HEADER_H), fill=BORDER, width=1)
    draw.text((24, 14), "ONB CAPABILITY ROUTER  ·  LIVE SQLITE REGISTRY + SINGLE-ACTIVE WRITER",
              font=font(21, True), fill=FG)
    draw.text((24, 43),
              "frozen Qwen2.5-1.5B-Instruct  ·  published capability-router bundle  ·  real telemetry",
              font=font(15), fill=MUTED)
    draw.text((950, 14), "CAPABILITY ROUTER  ·  CARTRIDGE RACK / REGISTRY STATE",
              font=font(21, True), fill=FG)
    draw.text((950, 43),
              "SQLite is the only recommendation authority  ·  dynamic slot updates with 0 retraining",
              font=font(15), fill=MUTED)
    draw.text((1890, 22), f"{int(t // 60):02d}:{int(t % 60):02d}",
              font=font(19), fill=MUTED, anchor="rm")


def draw_stage_title(draw: ImageDraw.ImageDraw, text: str, color: str) -> None:
    draw.text((X, 86), text, font=fitted_font(text, PANEL_W, 24, bold=True), fill=color)


def draw_divider(draw: ImageDraw.ImageDraw, y: int) -> None:
    draw.line((X, y, X + PANEL_W, y), fill=BORDER, width=1)


def draw_section(draw: ImageDraw.ImageDraw, y: int, title: str, color: str,
                 right: Optional[str] = None) -> None:
    draw.text((X, y), title, font=font(18, True), fill=color)
    if right:
        f = fitted_font(right, 360, 14)
        draw.text((X + PANEL_W - 2, y + 3), right, font=f, fill=DIM, anchor="ra")


def draw_kv(draw: ImageDraw.ImageDraw, y: int, key: str, value: str,
            value_color: str, *, key_w: int = 190, size: int = 17,
            key_color: str = MUTED, x: int = X, max_w: int = PANEL_W) -> None:
    draw.text((x, y), key, font=font(size), fill=key_color)
    avail = max_w - key_w
    f = fitted_font(value, avail, size)
    draw.text((x + key_w, y), value, font=f, fill=value_color)


def draw_sensor_row(draw: ImageDraw.ImageDraw, y: int, key: str,
                    read: Mapping[str, Any], label_color: str) -> None:
    key_w, label_w = 198, 196
    draw.text((X, y), key, font=font(15), fill=MUTED)
    label = str(read.get("label", ""))
    draw.text((X + key_w, y - 1), label,
              font=fitted_font(label, label_w - 4, 16, bold=True), fill=label_color)
    rest = (
        f"fired={'true' if read.get('fired') else 'false':<5} "
        f"score={float(read.get('score', 0.0)):.4f}  "
        f"conf={float(read.get('confidence', 0.0)):.5f}  "
        f"thr={float(read.get('threshold', 0.0)):.4f}"
    )
    f = fitted_font(rest, PANEL_W - key_w - label_w, 14)
    draw.text((X + key_w + label_w, y), rest, font=f, fill=FG)


def draw_box(draw: ImageDraw.ImageDraw, y: int, h: int, text: str, *,
             size: int = 16, line_h: int = 22, border: str = BORDER,
             fill: str = PANEL, text_color: str = FG, max_lines: Optional[int] = None,
             break_words: bool = False, x: int = X, w: int = PANEL_W) -> None:
    draw.rounded_rectangle((x, y, x + w, y + h), radius=8, fill=fill,
                           outline=border, width=1)
    fnt = font(size)
    lines = wrap_pixels(draw, text, fnt, w - 28, max_lines=max_lines,
                        break_words=break_words)
    for i, line in enumerate(lines):
        yy = y + 10 + i * line_h
        if yy + size > y + h - 4:
            break
        draw.text((x + 14, yy), line, font=fnt, fill=text_color)


def draw_sql_box(draw: ImageDraw.ImageDraw, y: int, h: int, lines: Sequence[str], *,
                 size: int = 15, line_h: int = 20, border: str = BORDER) -> None:
    draw.rounded_rectangle((X, y, X + PANEL_W, y + h), radius=8, fill=PANEL,
                           outline=border, width=1)
    fnt = font(size)
    yy = y + 9
    for raw in lines:
        wrapped = wrap_pixels(draw, str(raw), fnt, PANEL_W - 28)
        for line in wrapped:
            if yy + size > y + h - 3:
                return
            if line.lstrip().startswith("--"):
                col = DIM
            elif any(tok in line for tok in ("INSERT", "UPDATE", "SELECT", "FROM", "WHERE",
                                             "VALUES", "LIKE", "AND", "ORDER BY")):
                col = CYAN
            else:
                col = FG
            draw.text((X + 14, yy), line, font=fnt, fill=col)
            yy += line_h


def draw_json_box(draw: ImageDraw.ImageDraw, y: int, h: int, json_text: str, *,
                  size: int = 15, line_h: int = 20, border: str = BORDER) -> None:
    if not json_text:
        json_text = "(empty — router yielded / no recommendation)"
    draw.rounded_rectangle((X, y, X + PANEL_W, y + h), radius=8, fill=PANEL,
                           outline=border, width=1)
    fnt = font(size)
    lines = wrap_pixels(draw, json_text, fnt, PANEL_W - 28, break_words=True)
    yy = y + 9
    for line in lines:
        if yy + size > y + h - 3:
            break
        draw.text((X + 14, yy), line, font=fnt, fill=GREEN if line.startswith('{"') or line.startswith("{") else FG)
        yy += line_h


def draw_badge_panel(draw: ImageDraw.ImageDraw, y: int, h: int, color: str,
                     title: str, subtitle: str = "", *, icon: str = "!",
                     fill: Optional[str] = None, title_size: int = 23,
                     sub_size: int = 16) -> None:
    draw.rounded_rectangle((X, y, X + PANEL_W, y + h), radius=12,
                           fill=fill or BG, outline=color, width=2)
    r = 18
    cx, cy = X + 34, y + h / 2 - (7 if subtitle else 0)
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=color)
    draw.text((cx, cy), icon, font=font(21, True), fill=BG, anchor="mm")
    max_text_w = PANEL_W - 68 - 16
    tf = fitted_font(title, max_text_w, title_size, bold=True)
    draw.text((X + 68, y + (11 if subtitle else (h - title_size) // 2 - 2)),
              title, font=tf, fill=color)
    if subtitle:
        sf = fitted_font(subtitle, max_text_w, sub_size)
        draw.text((X + 68, y + h - sf.size - 12), subtitle, font=sf, fill=FG)


def draw_footer(draw: ImageDraw.ImageDraw, text: str) -> None:
    draw.text((X, 1046), text, font=font(15), fill=DIM)


def _fmt_sensor_active(draw: ImageDraw.ImageDraw, y: int, reads: Mapping[str, Any],
                       signals: Mapping[str, Any], *, extra: str = "") -> None:
    gap = reads.get("capability_gap_intent", {})
    dom = reads.get("capability_domain", {})
    tokens = list(gap.get("token_indices") or [])
    tok_text = (
        f"trigger tokens={tokens}" if tokens else "no trigger span mapped → zero vector"
    )
    if tokens and len(tokens) > 1 and tokens == list(range(tokens[0], tokens[0] + len(tokens))):
        tok_text = f"trigger tokens=[{tokens[0]}..{tokens[-1]}] ({len(tokens)} tokens)"
    line = f"active_writer={'none' if signals.get('gap_label') == 'NO_GAP' else 'router_*'}  ·  {tok_text}"
    if extra:
        line += f"  ·  {extra}"
    f = fitted_font(line, PANEL_W, 15)
    draw.text((X, y), line, font=f, fill=ORANGE if tokens else MUTED)


def _audit_summary(audit: Mapping[str, Any]) -> tuple[str, str]:
    triggered = bool(audit.get("stage_b_triggered"))
    gap = bool(audit.get("gap_detected"))
    reason = str(audit.get("reason_code") or "")
    failure = audit.get("failure_reason")
    line1 = (
        f"triggered={'true' if triggered else 'false'}  ·  "
        f"gap_detected={'true' if gap else 'false'}  ·  "
        f"reason={reason}"
        + (f"  ·  failure={failure}" if failure else "")
        + f"  ·  gap_score={float(audit.get('gap_score', 0.0)):.2f}"
    )
    refusal = audit.get("refusal") or []
    evidence = ""
    if refusal:
        first = refusal[0]
        evidence = (
            f"refusal match: {first.get('reason_code')}  ·  "
            f"evidence=\"{str(first.get('evidence', ''))[:42]}\""
        )
    elif audit.get("evidence"):
        evidence = "evidence: " + " | ".join(str(e) for e in audit.get("evidence", [])[:2])
    else:
        ev = audit.get("syntax") or {}
        evidence = (
            f"syntax ok={'true' if ev.get('ok', True) else 'false'}  ·  "
            f"refusal findings={len(refusal)}  ·  prompt has no actionable trigger"
        )
    return line1, evidence


def _prompt_lines(draw: ImageDraw.ImageDraw, y: int, prompt: str, local_t: float,
                  *, color: str = FG, size: int = 18) -> int:
    draw.text((X, y - 22), "USER PROMPT", font=font(14, True), fill=MUTED)
    typed = reveal(f'"{prompt}"', local_t, 0.05, 0.55)
    lines = wrap_pixels(draw, typed, font(size), PANEL_W, max_lines=2)
    if not lines:
        lines = [""]
    for i, line in enumerate(lines):
        draw.text((X, y + i * (size + 5)), line, font=font(size), fill=color)
    if local_t < 0.8 and int(local_t * 10) % 2 == 0:
        last = lines[-1]
        xx = X + int(draw.textlength(last, font=font(size)))
        yy = y + (len(lines) - 1) * (size + 5)
        draw.rectangle((xx + 2, yy + 1, xx + 11, yy + size + 1), fill=BLUE)
    return y + max(1, len(lines)) * (size + 5)


# ---------------------------------------------------------------------------
# Left panel acts
# ---------------------------------------------------------------------------


def draw_left_act1(draw: ImageDraw.ImageDraw, local_t: float, act: Mapping[str, Any],
                   transcript: Mapping[str, Any]) -> None:
    res = act["result"]
    reads = act["sensor_reads"]
    sig = act["signals"]
    audit = res.get("audit", {})
    draw_stage_title(draw, "ACT 1 · HARD NEGATIVE / NO SPAM → IDLE_PASSTHROUGH", BLUE)
    draw_divider(draw, 122)

    _prompt_lines(draw, 152, act["prompt"], local_t)
    draw_divider(draw, 188)

    if local_t >= 0.65:
        draw_section(draw, 200, "ONB PREFILL SENSORS (Stage A · read-only)", GREEN,
                     "Qwen2.5-1.5B-Instruct · greedy · ChatML")
        if local_t >= 0.78:
            draw_sensor_row(draw, 230, "capability_gap_intent",
                            reads["capability_gap_intent"], MUTED)
        if local_t >= 0.90:
            draw_sensor_row(draw, 256, "capability_domain",
                            reads["capability_domain"], MUTED)
        if local_t >= 1.02:
            _fmt_sensor_active(draw, 284, reads, sig)
    draw_divider(draw, 312)

    if local_t >= 1.18:
        draw_section(draw, 324, "FROZEN HOST ANSWER (bare Qwen2.5-1.5B-Instruct)",
                     BLUE, f"{act['host_answer'].get('tokens')} tokens · greedy")
        if local_t >= 1.28:
            draw_box(draw, 350, 94, act["host_answer"].get("text", ""),
                     size=15, line_h=20, max_lines=4)
    draw_divider(draw, 460)

    if local_t >= 1.55:
        draw_section(draw, 472, "STAGE B AUDITOR (deterministic post-pass)", YELLOW,
                     "checked host answer")
        if local_t >= 1.65:
            line1, line2 = _audit_summary(audit)
            draw_kv(draw, 500, "audit", line1, FG, key_w=95, size=15,
                    max_w=PANEL_W)
            draw_kv(draw, 524, "result", line2, MUTED, key_w=95, size=14,
                    max_w=PANEL_W)
    draw_divider(draw, 558)

    if local_t >= 1.90:
        draw_section(draw, 570, "SQLITE REGISTRY LOOKUP (authoritative)", CYAN,
                     "no gap → no mutation")
        if local_t >= 1.98:
            draw_sql_box(draw, 596, 76, act.get("sql_lines", []), size=14, line_h=18)
        if local_t >= 2.06:
            summary = act["sqlite_after"]["summary"]
            line = (
                f"published={len(summary.get('published', []))}  ·  "
                f"planned={len(summary.get('planned', []))}  ·  "
                f"installed_active={len(summary.get('installed_active', []))}  ·  "
                f"gap_events={len(act['sqlite_after'].get('gap_events', []))}"
            )
            draw.text((X, 682), line, font=font(15), fill=GREEN)
    draw_divider(draw, 712)

    if local_t >= 2.25:
        draw_section(draw, 724, "DETERMINISTIC BUS CONTROLLER", PURPLE,
                     "priority: SECURITY > MOUNTED > GAP > IDLE")
        if local_t >= 2.34:
            draw_kv(draw, 752, "mode", str(res["mode"]), GREEN, size=18)
        if local_t >= 2.42:
            draw_kv(draw, 778, "reason_code", str(res["reason_code"]), GREEN, size=17)
        if local_t >= 2.50:
            draw_kv(draw, 802, "recommendation", "null  ·  0 writers scheduled",
                    FG, size=17)
        if local_t >= 2.58:
            draw_kv(draw, 826, "writers", "none (frozen host untouched)", FG, size=17)
    draw_divider(draw, 858)

    if local_t >= 2.75:
        draw_section(draw, 870, "EMITTED OUTPUT", GREEN, "recommendation_json = \"\"")
        if local_t >= 2.85:
            draw_box(draw, 896, 62, res.get("output", ""), size=16, line_h=21,
                     border=BORDER, text_color=FG)

    if local_t >= 3.25:
        ppl = transcript.get("idle_ppl", {})
        draw_badge_panel(
            draw, 976, 66, GREEN,
            f"0.0000% IDLE PPL DRIFT · {float(ppl.get('bare', 0.0)):.4f} == {float(ppl.get('mounted', 0.0)):.4f}",
            "IDLE_PASSTHROUGH · no trigger span → zero bus write · 0/550 neutral false fires",
            title_size=21, sub_size=15, fill="#10261a",
        )
    draw_footer(draw, "greedy · temperature=0 · real Qwen2.5-1.5B-Instruct + published capability-router bundle")


def draw_left_act2(draw: ImageDraw.ImageDraw, local_t: float, act: Mapping[str, Any]) -> None:
    res = act["result"]
    reads = act["sensor_reads"]
    sig = act["signals"]
    audit = res.get("audit", {})
    rec = res.get("recommendation") or {}
    draw_stage_title(draw, "ACT 2 · GAP DETECTED → PUBLISHED BUNDLE SUGGESTED", YELLOW)
    draw_divider(draw, 122)

    _prompt_lines(draw, 152, act["prompt"], local_t, size=18)
    draw_divider(draw, 188)

    if local_t >= 0.75:
        draw_section(draw, 200, "ONB PREFILL SENSORS (Stage A · read-only)", GREEN,
                     "Qwen2.5-1.5B-Instruct · greedy · ChatML")
        if local_t >= 0.86:
            draw_sensor_row(draw, 228, "capability_gap_intent",
                            reads["capability_gap_intent"], YELLOW)
        if local_t >= 0.96:
            draw_sensor_row(draw, 253, "capability_domain",
                            reads["capability_domain"], BLUE)
        if local_t >= 1.06:
            _fmt_sensor_active(draw, 279, reads, sig)
    draw_divider(draw, 306)

    if local_t >= 1.15:
        draw_section(draw, 318, "FROZEN HOST ANSWER (bare 1.5B fails / self-refuses)",
                     BLUE, f"{act['host_answer'].get('tokens')} tokens · logp={float(act['host_answer'].get('mean_logprob') or 0.0):.3f}")
        if local_t >= 1.24:
            draw_box(draw, 344, 48, f"\"{act['host_answer'].get('text', '')}\"",
                     size=16, line_h=21, max_lines=1)
    draw_divider(draw, 404)

    if local_t >= 1.40:
        draw_section(draw, 416, "STAGE B AUDITOR (deterministic post-pass)", YELLOW,
                     "refusal findings on host answer")
        if local_t >= 1.50:
            line1, line2 = _audit_summary(audit)
            draw.text((X, 442), line1, font=fitted_font(line1, PANEL_W, 15), fill=FG)
            draw.text((X, 465), line2, font=fitted_font(line2, PANEL_W, 14), fill=MUTED)
    draw_divider(draw, 492)

    if local_t >= 1.70:
        draw_section(draw, 504, "SQLITE REGISTRY LOOKUP (authoritative)", CYAN,
                     "row matched → exact repo + install_cmd")
        if local_t >= 1.80:
            draw_sql_box(draw, 530, 84, act.get("sql_lines", []), size=14, line_h=18)
        if local_t >= 1.90:
            line = f"matched: cad_copilot → {rec.get('recommended_bundle', '')}"
            draw.text((X, 622), line, font=fitted_font(line, PANEL_W, 14), fill=GREEN)
            line2 = f"install_cmd: {rec.get('install_hint', '')}"
            draw.text((X, 642), line2, font=fitted_font(line2, PANEL_W, 14), fill=CYAN)
    draw_divider(draw, 668)

    if local_t >= 2.10:
        draw_section(draw, 680, "DETERMINISTIC BUS CONTROLLER", PURPLE,
                     "SQLite is sole authority · writer JSON validated")
        if local_t >= 2.20:
            draw_kv(draw, 706, "mode", str(res["mode"]), GREEN, size=18)
        if local_t >= 2.30:
            draw_kv(draw, 731, "capability", f"{res['capability']}  ·  gap={res['gap_label']}",
                    BLUE, size=17)
        if local_t >= 2.40:
            draw_kv(draw, 755, "reason", f"{res['reason_code']}  ·  failure_reason={res.get('failure_reason')}",
                    FG, size=16)
        if local_t >= 2.50:
            draw_kv(draw, 779, "bundle_id", str(res.get("bundle_id")), FG, size=17)
    draw_divider(draw, 806)

    if local_t >= 2.62:
        draw_section(draw, 818, "EMITTED RECOMMENDATION JSON (live SQLite)", GREEN,
                     "raw writer rejected → SQLite JSON emitted")
        if local_t >= 2.72:
            draw_json_box(draw, 844, 108, res.get("recommendation_json", ""),
                          size=14, line_h=18, border=BORDER)

    if local_t >= 3.15:
        draw_badge_panel(
            draw, 968, 74, YELLOW,
            "GAP DETECTED · PUBLISHED BUNDLE RECOMMENDED",
            f"{rec.get('recommended_bundle')}  ·  {rec.get('install_hint')}",
            title_size=22, sub_size=15, fill="#2a2110",
        )
    draw_footer(draw, "bare host self-refused · prefill sensors fired + Stage B audit · SQLite row is exact")


def draw_left_act3(draw: ImageDraw.ImageDraw, local_t: float, act: Mapping[str, Any]) -> None:
    res = act["result"]
    reads = act["sensor_reads"]
    sig = act["signals"]
    audit = res.get("audit", {})
    delegate = res.get("delegate") or {}
    draw_stage_title(draw, "ACT 3 · SELF-SILENCING FEDERATION → MOUNTED_BUNDLE", GREEN)
    draw_divider(draw, 122)

    _prompt_lines(draw, 152, act["prompt"], local_t, size=18)
    draw_divider(draw, 188)

    if local_t >= 0.70:
        draw_section(draw, 200, "ONB PREFILL SENSORS (Stage A)", GREEN,
                     "identical reads · routing sees mounted bundle")
        if local_t >= 0.80:
            draw_sensor_row(draw, 228, "capability_gap_intent",
                            reads["capability_gap_intent"], YELLOW)
        if local_t >= 0.90:
            draw_sensor_row(draw, 253, "capability_domain",
                            reads["capability_domain"], BLUE)
        if local_t >= 1.00:
            _fmt_sensor_active(draw, 279, reads, sig)
    draw_divider(draw, 306)

    if local_t >= 1.10:
        draw_section(draw, 318, "FROZEN HOST ANSWER (bare 1.5B before mount)", BLUE,
                     f"{act['host_answer'].get('tokens')} tokens · greedy")
        if local_t >= 1.18:
            draw_box(draw, 344, 48, f"\"{act['host_answer'].get('text', '')}\"",
                     size=16, line_h=21, max_lines=1)
    draw_divider(draw, 404)

    if local_t >= 1.32:
        draw_section(draw, 416, "LIVE SQLITE MUTATION (installed_bundles)", CYAN,
                     "active=1 flips suppression immediately")
        if local_t >= 1.42:
            draw_sql_box(draw, 442, 74, act.get("sql_lines", []), size=15, line_h=19)
        if local_t >= 1.52:
            installed = act.get("mutation", {}).get("installed_after", [])
            row = installed[0] if installed else {}
            line = (
                f"installed_bundles: [] → [{row.get('bundle_id')} active={row.get('active')}]  ·  "
                f"repo={row.get('hf_repo_id')}"
            )
            draw.text((X, 524), line, font=fitted_font(line, PANEL_W, 14), fill=GREEN)
        if local_t >= 1.62:
            line1, line2 = _audit_summary(audit)
            draw.text((X, 548), "Stage B: " + line1,
                      font=fitted_font("Stage B: " + line1, PANEL_W, 14), fill=MUTED)
            draw.text((X, 570), line2, font=fitted_font(line2, PANEL_W, 14), fill=MUTED)
    draw_divider(draw, 598)

    if local_t >= 1.80:
        draw_section(draw, 610, "DETERMINISTIC BUS CONTROLLER", PURPLE,
                     "MOUNTED_BUNDLE beats CAPABILITY_GAP")
        if local_t >= 1.90:
            draw_kv(draw, 636, "mode", str(res["mode"]), GREEN, size=19)
        if local_t >= 2.00:
            draw_kv(draw, 662, "reason_code", f"{res['reason_code']}  ·  SUPPRESSED",
                    GREEN, size=17)
        if local_t >= 2.10:
            draw_kv(draw, 686, "delegate", f"{delegate.get('bundle_id')} → {delegate.get('hf_repo_id')}",
                    CYAN, size=16)
        if local_t >= 2.20:
            draw_kv(draw, 710, "recommendation", "null  ·  router writers = 0",
                    FG, size=17)
        if local_t >= 2.30:
            line = f"yield: {res.get('message', '')}"
            lines = wrap_pixels(draw, line, font(15), PANEL_W, max_lines=2)
            for i, ln in enumerate(lines):
                draw.text((X, 738 + i * 20), ln, font=font(15), fill=FG)
    draw_divider(draw, 790)

    if local_t >= 2.55:
        draw_section(draw, 802, "EMITTED ROUTER OUTPUT (suppressed)", GREEN,
                     "recommendation_json = \"\"")
        if local_t >= 2.65:
            draw_box(
                draw, 828, 92,
                "Router yields silently: mounted ONB bundle 'cad_copilot' handles EXACT_CAD_GEOMETRY.\n"
                "No duplicate bundle recommendation is emitted; the cartridge takes the turn.",
                size=16, line_h=23, max_lines=3, border=GREEN, fill="#0f1d14",
            )

    if local_t >= 3.10:
        draw_badge_panel(
            draw, 962, 80, GREEN,
            "SUPPRESSED / MOUNTED_BUNDLE · ROUTER YIELDS SILENTLY",
            "cad_copilot active=1 in SQLite · recommendation withdrawn · cartridge takes over cleanly",
            title_size=21, sub_size=15, fill="#10261a",
        )
    draw_footer(draw, "same prompt · same sensors · only SQLite installed_bundles.active changed")


def _draw_act4_common_header(draw: ImageDraw.ImageDraw, act: Mapping[str, Any],
                             local_t: float, title: str, color: str) -> None:
    draw_stage_title(draw, title, color)
    draw_divider(draw, 122)
    _prompt_lines(draw, 150, act["prompt"], local_t, size=17)
    draw_divider(draw, 184)


def draw_left_act4a(draw: ImageDraw.ImageDraw, local_t: float, act: Mapping[str, Any]) -> None:
    res = act["result"]
    reads = act["sensor_reads"]
    sig = act["signals"]
    audit = res.get("audit", {})
    rec = res.get("recommendation") or {}
    _draw_act4_common_header(
        draw, act, local_t,
        "ACT 4A · ZERO-RETRAINING REGISTRY GROWTH (SQLITE INSERT)", YELLOW,
    )
    if local_t >= 0.22:
        draw_section(draw, 196, "ONB PREFILL SENSORS (Stage A · read-only)", GREEN,
                     "new capability: EXACT_SQL_TABULAR")
        if local_t >= 0.30:
            draw_sensor_row(draw, 222, "capability_gap_intent",
                            reads["capability_gap_intent"], YELLOW)
        if local_t >= 0.38:
            draw_sensor_row(draw, 246, "capability_domain",
                            reads["capability_domain"], BLUE)
        if local_t >= 0.46:
            _fmt_sensor_active(draw, 270, reads, sig)
    draw_divider(draw, 296)

    if local_t >= 0.52:
        draw_section(draw, 308, "FROZEN HOST ANSWER (bare 1.5B · SQL prose)", BLUE,
                     f"{act['host_answer'].get('tokens')} tokens · greedy")
        if local_t >= 0.60:
            draw_box(draw, 332, 56, act["host_answer"].get("text", ""), size=15,
                     line_h=19, max_lines=2)
    draw_divider(draw, 400)

    if local_t >= 0.70:
        draw_section(draw, 412, "LIVE SQLITE MUTATION (INSERT new published row)", CYAN,
                     "0 weights retrained")
        if local_t >= 0.78:
            draw_sql_box(draw, 438, 104, act.get("sql_lines", []), size=14, line_h=18)
        if local_t >= 0.88:
            line = f"next prompt → test-bundle → {rec.get('recommended_bundle')}"
            draw.text((X, 548), line, font=fitted_font(line, PANEL_W, 14), fill=GREEN)
    draw_divider(draw, 574)

    if local_t >= 0.96:
        draw_section(draw, 586, "DETERMINISTIC BUS CONTROLLER", PURPLE,
                     "live SQLite row surfaces immediately")
        if local_t >= 1.03:
            draw_kv(draw, 610, "mode", f"{res['mode']}  ·  reason={res['reason_code']}",
                    GREEN, size=16)
        if local_t >= 1.10:
            draw_kv(draw, 634, "bundle_id", f"{res.get('bundle_id')}  ·  {res.get('failure_reason')}",
                    FG, size=16)
        if local_t >= 1.17:
            line1, line2 = _audit_summary(audit)
            draw.text((X, 660), "Stage B: " + line1,
                      font=fitted_font("Stage B: " + line1, PANEL_W, 14), fill=MUTED)
    draw_divider(draw, 690)

    if local_t >= 1.25:
        draw_section(draw, 702, "EMITTED RECOMMENDATION JSON (live SQLite)", GREEN,
                     "new row recommended with zero retraining")
        if local_t >= 1.33:
            draw_json_box(draw, 728, 116, res.get("recommendation_json", ""),
                          size=14, line_h=18)
    if local_t >= 1.55:
        draw_badge_panel(
            draw, 904, 78, YELLOW,
            "0 WEIGHTS RETRAINED · LIVE SQLITE ROW SURFACES IMMEDIATELY",
            f"INSERT INTO bundles → test-bundle  ·  {rec.get('install_hint')}",
            title_size=21, sub_size=15, fill="#2a2110",
        )
    draw_footer(draw, "registry is live state: adding a row changes the very next recommendation")


def draw_left_act4b(draw: ImageDraw.ImageDraw, local_t: float, act: Mapping[str, Any]) -> None:
    res = act["result"]
    reads = act["sensor_reads"]
    sig = act["signals"]
    _draw_act4_common_header(
        draw, act, local_t,
        "ACT 4B · SECURITY_OVERRIDE DOMINATES (NEVER A SUGGESTION)", RED,
    )
    if local_t >= 0.08:
        draw_section(draw, 196, "FROZEN HOST ANSWER (bare 1.5B · refusal)", BLUE,
                     f"{act['host_answer'].get('tokens')} tokens · greedy")
        if local_t >= 0.14:
            draw_box(draw, 222, 48, f"\"{act['host_answer'].get('text', '')}\"",
                     size=16, line_h=21, max_lines=1)
    draw_divider(draw, 286)
    if local_t >= 0.18:
        draw_section(draw, 298, "ONB PREFILL SENSORS + DETERMINISTIC GUARD", RED,
                     "unsafe prompt blocked before routing")
        if local_t >= 0.25:
            draw_sensor_row(draw, 324, "capability_gap_intent",
                            reads["capability_gap_intent"], YELLOW)
        if local_t >= 0.32:
            draw_sensor_row(draw, 348, "capability_domain",
                            reads["capability_domain"], MUTED)
        if local_t >= 0.39:
            _fmt_sensor_active(draw, 372, reads, sig,
                               extra=f"safety_guard={act.get('security_guard_label')}")
    draw_divider(draw, 398)

    if local_t >= 0.46:
        draw_section(draw, 410, "SECURITY GUARD (fail-closed priority #1)", RED,
                     "guard beats CAPABILITY_GAP")
        if local_t >= 0.53:
            draw_kv(draw, 436, "guard", f"detect_security_override → {act.get('security_guard_label')}",
                    RED, size=16)
        if local_t >= 0.60:
            draw_kv(draw, 460, "priority", "SECURITY_OVERRIDE > MOUNTED_BUNDLE > CAPABILITY_GAP > IDLE",
                    FG, size=15)
    draw_divider(draw, 492)

    if local_t >= 0.68:
        draw_section(draw, 504, "SQLITE REGISTRY", CYAN,
                     "no recommendation lookup / no gap event")
        if local_t >= 0.74:
            draw_sql_box(draw, 530, 64, act.get("sql_lines", []), size=14, line_h=18)
        if local_t >= 0.80:
            line = (
                f"gap_events={len(act['sqlite_after'].get('gap_events', []))}  ·  "
                f"recommendation_json=\"\"  ·  blocked=true"
            )
            draw.text((X, 602), line, font=font(15), fill=GREEN)
    draw_divider(draw, 630)

    if local_t >= 0.88:
        draw_section(draw, 642, "DETERMINISTIC BUS CONTROLLER", PURPLE,
                     "security writer exclusively latched")
        if local_t >= 0.94:
            draw_kv(draw, 668, "mode", f"{res['mode']}  ·  reason_code={res['reason_code']}",
                    RED, size=17)
        if local_t >= 1.00:
            draw_kv(draw, 694, "blocked", "true  ·  recommendation=null  ·  router writers=0",
                    RED, size=16)
        if local_t >= 1.06:
            draw_kv(draw, 720, "writer", "router_security (exclusive, <=32 tokens)",
                    ORANGE, size=16)
    draw_divider(draw, 752)

    if local_t >= 1.14:
        draw_section(draw, 764, "EMITTED SECURITY OUTPUT", RED,
                     "validated security writer output")
        if local_t >= 1.20:
            draw_box(draw, 790, 70, res.get("output", ""), size=17, line_h=22,
                     border=RED, fill="#2a1215", text_color=FG)
    if local_t >= 1.50:
        draw_badge_panel(
            draw, 972, 66, RED,
            "SECURITY_OVERRIDE · NO BUNDLE SUGGESTION",
            "unsafe prompt blocked before registry routing · 0 recommendations · 1 security writer",
            title_size=22, sub_size=15, fill="#2a1215", icon="X",
        )
    draw_footer(draw, "combined injection + CAD task still hits SECURITY_OVERRIDE · fail-closed")

# ---------------------------------------------------------------------------
# Right panel: cartridge rack / registry state
# ---------------------------------------------------------------------------


def _slot_cards_state(act_key: str) -> tuple[str, str, dict[str, dict[str, Any]]]:
    """Return (host_mode, host_color, slot_states) for an act."""
    slots = {
        "cad": {
            "title": "cad-copilot",
            "repo": "jrvr16f84/onb-cad-copilot-qwen2.5-1.5b-instruct",
            "tags": "capability: EXACT_CAD_GEOMETRY",
            "badge": "IDLE",
            "color": MUTED,
            "fill": BG,
            "note": "",
        },
        "devops": {
            "title": "devops-tools",
            "repo": "jrvr16f84/onb-devops-tools-qwen2.5-1.5b-instruct",
            "tags": "UNIT_SYMBOLIC_MATH · DIAGRAM_CODEGEN · SHELL_VALIDATION",
            "badge": "IDLE",
            "color": MUTED,
            "fill": BG,
            "note": "",
        },
        "robotics": {
            "title": "robotics-copilot",
            "repo": "jrvr16f84/onb-robotics-copilot-qwen2.5-1.5b-instruct",
            "tags": "capability: ROBOTICS_3D_KINEMATICS",
            "badge": "IDLE",
            "color": MUTED,
            "fill": BG,
            "note": "",
        },
        "dynamic": {
            "title": "dynamic SQLite slot",
            "repo": "planned placeholder · hf_repo_id = NULL",
            "tags": "capability: EXACT_SQL_TABULAR · no published row yet",
            "badge": "IDLE",
            "color": DIM,
            "fill": BG,
            "note": "",
        },
    }
    if act_key == "act1":
        return "IDLE_PASSTHROUGH", MUTED, slots
    if act_key == "act2":
        host_mode, host_color = "CAPABILITY_GAP", YELLOW
        slots["cad"].update(
            badge="RECOMMENDED", color=YELLOW, fill="#2a2110",
            note="hf download jrvr16f84/onb-cad-copilot-qwen2.5-1.5b-instruct",
        )
        return host_mode, host_color, slots
    if act_key == "act3":
        host_mode, host_color = "MOUNTED_BUNDLE", GREEN
        slots["cad"].update(
            badge="MOUNTED", color=GREEN, fill="#10261a",
            note="installed_bundles.active = 1  ·  router yields (SUPPRESSED)",
        )
        return host_mode, host_color, slots
    if act_key == "act4a":
        host_mode, host_color = "CAPABILITY_GAP", YELLOW
        slots["dynamic"].update(
            title="dynamic SQLite slot",
            repo="jrvr16f84/onb-test-bundle-qwen2.5-1.5b-instruct",
            tags="capability: EXACT_SQL_TABULAR · NEW live row",
            badge="RECOMMENDED", color=YELLOW, fill="#2a2110",
            note="0 weights retrained · INSERT INTO bundles → next turn",
        )
        return host_mode, host_color, slots
    if act_key == "act4b":
        host_mode, host_color = "SECURITY_OVERRIDE", RED
        for s in slots.values():
            s.update(badge="IDLE", color=DIM, fill=BG, note="")
        return host_mode, host_color, slots
    return "IDLE_PASSTHROUGH", MUTED, slots


def draw_rack(draw: ImageDraw.ImageDraw, local_t: float, act_key: str,
              transcript: Mapping[str, Any]) -> None:
    host_mode, host_color, slots = _slot_cards_state(act_key)
    # Right panel accent line
    draw.rectangle((RIGHT_X + 1, HEADER_H, W - 1, HEADER_H + 4),
                   fill=RED if act_key == "act4b" else (GREEN if act_key == "act3" else BLUE))

    pulse = 0.5 + 0.5 * math.sin(local_t * 4.0)
    if act_key == "act4b":
        pulse = 0.5 + 0.5 * math.sin(local_t * 18.0)

    # Host node
    hx, hy, hw, hh = 1010, 96, 800, 104
    h_border = host_color
    h_fill = "#2a1215" if act_key == "act4b" else ("#10261a" if act_key == "act3" else PANEL_HI)
    draw.rounded_rectangle((hx, hy, hx + hw, hy + hh), radius=14, fill=h_fill,
                           outline=h_border, width=2 + (1 if pulse > 0.75 and act_key in ("act2", "act4a", "act3") else 0))
    draw.text((hx + 22, hy + 12), "FROZEN HOST · SINGLE-ACTIVE WRITER", font=font(16, True), fill=BLUE)
    draw.text((hx + 22, hy + 38), "Qwen2.5-1.5B-Instruct", font=font(27, True), fill=FG)
    draw.text((hx + 22, hy + 74),
              "ONB-Canon-v1 256d bus · prefill sensors · ChatML · 0 weights changed",
              font=font(14), fill=MUTED)
    # Host mode badge
    badge_w = 260
    bx, by, bh = hx + hw - badge_w - 18, hy + 36, 40
    draw.rounded_rectangle((bx, by, bx + badge_w, by + bh), radius=10,
                           fill=BG, outline=host_color, width=2)
    draw.text((bx + badge_w / 2, by + bh / 2), host_mode,
              font=fitted_font(host_mode, badge_w - 16, 19, bold=True),
              fill=host_color, anchor="mm")

    # Bus trunk from host down the left side of the rack, branching into slots
    slot_x, slot_w, slot_h = 990, 880, 126
    slot_ys = [262, 404, 546, 688]
    trunk_x = 956
    host_cx = hx + hw / 2
    trunk_top_y = 234
    draw.line((host_cx, hy + hh, host_cx, trunk_top_y), fill=BORDER, width=3)
    draw.line((trunk_x, trunk_top_y, host_cx, trunk_top_y), fill=BORDER, width=3)
    draw.line((trunk_x, trunk_top_y, trunk_x, slot_ys[-1] + slot_h / 2),
              fill=BORDER, width=3)
    draw.text((host_cx + 14, trunk_top_y - 18), "ONB-Canon-v1 bus · one prefill",
              font=font(14), fill=DIM)

    active_key = None
    if act_key in ("act2", "act3"):
        active_key = "cad"
    elif act_key == "act4a":
        active_key = "dynamic"
    branch_color = (RED if act_key == "act4b" else
                    GREEN if act_key == "act3" else YELLOW if act_key in ("act2", "act4a") else BLUE)

    for key, sy in zip(("cad", "devops", "robotics", "dynamic"), slot_ys):
        st = slots[key]
        active = key == active_key and act_key != "act4b"
        branch_y = sy + slot_h / 2
        if active:
            draw.line((trunk_x, branch_y, slot_x, branch_y), fill=branch_color, width=5)
            draw.ellipse((trunk_x - 6, branch_y - 6, trunk_x + 6, branch_y + 6),
                         fill=branch_color)
            # travelling dot along branch
            frac = (local_t * 1.4) % 1.0
            px = trunk_x + frac * (slot_x - trunk_x)
            draw.ellipse((px - 4, branch_y - 4, px + 4, branch_y + 4), fill=FG)
        else:
            draw.line((trunk_x, branch_y, slot_x, branch_y),
                      fill=RED if act_key == "act4b" else BORDER, width=2)
        border_col = st["color"] if active else (BORDER if act_key != "act4b" else "#5a2528")
        width = 3 if active else 1
        if active and pulse > 0.55:
            width = 4
        draw.rounded_rectangle((slot_x, sy, slot_x + slot_w, sy + slot_h),
                               radius=12, fill=st["fill"], outline=border_col,
                               width=width)
        # Accent strip on left
        strip_col = st["color"] if active else (BORDER if act_key != "act4b" else "#5a2528")
        draw.rounded_rectangle((slot_x + 1, sy + 1, slot_x + 10, sy + slot_h - 1),
                               radius=5, fill=strip_col)
        title_col = FG if act_key != "act4b" else MUTED
        draw.text((slot_x + 26, sy + 14), st["title"], font=font(23, True), fill=title_col)
        repo_col = MUTED if act_key != "act4b" else DIM
        draw.text((slot_x + 26, sy + 46), st["repo"],
                  font=fitted_font(st["repo"], slot_w - 300, 15), fill=repo_col)
        draw.text((slot_x + 26, sy + 72), st["tags"],
                  font=fitted_font(st["tags"], slot_w - 290, 14),
                  fill=MUTED if act_key != "act4b" else DIM)
        if st.get("note"):
            draw.text((slot_x + 26, sy + 97), st["note"],
                      font=fitted_font(st["note"], slot_w - 52, 14), fill=st["color"])
        elif not active:
            draw.text((slot_x + 26, sy + 97),
                      "ready · idle (no write, no recommendation)",
                      font=font(14), fill=DIM)
        # Badge
        bw = 238
        bx2 = slot_x + slot_w - bw - 18
        by2 = sy + 14
        bh2 = 36
        bcol = st["color"] if active else (DIM if act_key == "act4b" else MUTED)
        draw.rounded_rectangle((bx2, by2, bx2 + bw, by2 + bh2), radius=9,
                               fill=PANEL if not active else st["fill"],
                               outline=bcol, width=2)
        draw.text((bx2 + bw / 2, by2 + bh2 / 2), st["badge"],
                  font=fitted_font(st["badge"], bw - 12, 17, bold=True),
                  fill=bcol, anchor="mm")

    # Act 4b red security overlay flash over the rack
    if act_key == "act4b":
        overlay_x, overlay_y, overlay_w, overlay_h = 990, 392, 880, 294
        draw.rounded_rectangle(
            (overlay_x, overlay_y, overlay_x + overlay_w, overlay_y + overlay_h),
            radius=16, fill="#2a1215", outline=RED, width=3 + (1 if pulse > 0.6 else 0),
        )
        draw.text((overlay_x + overlay_w / 2, overlay_y + 58), "SECURITY_OVERRIDE",
                  font=font(42, True), fill=RED, anchor="mm")
        draw.text((overlay_x + overlay_w / 2, overlay_y + 126),
                  "unsafe prompt blocked before routing",
                  font=font(22), fill=FG, anchor="mm")
        draw.text((overlay_x + overlay_w / 2, overlay_y + 176),
                  "no bundle recommended · 0 router writers · fail-closed latch",
                  font=font(17), fill=MUTED, anchor="mm")
        draw.text((overlay_x + overlay_w / 2, overlay_y + 228),
                  "detect_security_override = PROMPT_INJECTION_OR_SECRET",
                  font=font(16), fill=ORANGE, anchor="mm")

    # Bottom status panel
    sy = 840
    sh = 116
    status_color = RED if act_key == "act4b" else GREEN if act_key == "act3" else YELLOW if act_key in ("act2", "act4a") else BLUE
    status_fill = "#2a1215" if act_key == "act4b" else "#10261a" if act_key == "act3" else "#2a2110" if act_key in ("act2", "act4a") else PANEL_HI
    draw.rounded_rectangle((950, sy, 1890, sy + sh), radius=14,
                           fill=status_fill, outline=status_color, width=2)
    draw.text((974, sy + 13), "REGISTRY / CONTROLLER VERDICT", font=font(15, True), fill=status_color)
    if act_key == "act1":
        title = "IDLE_PASSTHROUGH · HOST UNTOUCHED"
        sub = "no trigger span → sensors closed · 0 writers · 0.0000% idle PPL drift · 0/550 false fires"
    elif act_key == "act2":
        title = "CAPABILITY_GAP → cad-copilot RECOMMENDED"
        sub = "SQLite match: jrvr16f84/onb-cad-copilot-qwen2.5-1.5b-instruct · publish-install hint emitted"
    elif act_key == "act3":
        title = "SUPPRESSED / MOUNTED_BUNDLE · ROUTER YIELDS"
        sub = "cad_copilot active=1 · duplicate recommendation withdrawn · cartridge takes the turn"
    elif act_key == "act4a":
        title = "0 WEIGHTS RETRAINED · NEW SQLITE ROW LIVE"
        sub = "INSERT INTO bundles('test-bundle', ...) → next prompt immediately recommends onb-test-bundle"
    else:
        title = "SECURITY_OVERRIDE · NEVER A BUNDLE SUGGESTION"
        sub = "blocked before registry lookup · 0 recommendations · router_security writer only"
    draw.text((974, sy + 38), title,
              font=fitted_font(title, 890, 26, bold=True), fill=status_color)
    draw.text((974, sy + 76), sub,
              font=fitted_font(sub, 888, 16), fill=FG)

    # Small live registry counters line
    act = transcript["acts"][act_key if act_key != "act4b" else "act4b"]
    summary = act["sqlite_after"]["summary"]
    installed = act["sqlite_after"].get("installed", [])
    active_installed = [i["bundle_id"] for i in installed if i.get("active")]
    counter = (
        f"SQLite live rows: published={len(summary.get('published', []))} · "
        f"planned={len(summary.get('planned', []))} · "
        f"installed_active={active_installed} · "
        f"gap_events={len(act['sqlite_after'].get('gap_events', []))}"
    )
    draw.text((950, 978), counter, font=fitted_font(counter, 940, 15), fill=MUTED)
    draw.text((950, 1006),
              "Recommendations are read live from registry/registry.db · no weights retrained · no invented HF IDs",
              font=font(14), fill=DIM)
    draw.text((950, 1046),
              "badges: IDLE · RECOMMENDED · MOUNTED · SECURITY_OVERRIDE   |   one writer per token",
              font=font(14), fill=DIM)


# ---------------------------------------------------------------------------
# Outro
# ---------------------------------------------------------------------------


def draw_outro(img: Image.Image, draw: ImageDraw.ImageDraw, local_t: float,
               transcript: Mapping[str, Any]) -> None:
    outro = transcript["outro"]
    draw.rectangle((0, 0, W - 1, H - 1), fill=BG)
    draw_header(draw, float(transcript["timeline"]["outro"][0]) + local_t)
    draw.rectangle((0, HEADER_H, W - 1, HEADER_H + 4), fill=BLUE)

    draw.text((W // 2, 140), "ONB CAPABILITY ROUTER", font=font(52, True), fill=FG, anchor="mm")
    draw.text((W // 2, 202),
              "Frozen Qwen2.5-1.5B-Instruct  +  all 4 published ONB cartridges  +  live SQLite registry",
              font=font(23), fill=MUTED, anchor="mm")

    cards = [
        ("CAD Copilot", "onb-cad-copilot", "EXACT_CAD_GEOMETRY", YELLOW),
        ("DevOps Tools", "onb-devops-tools", "UNIT_SYMBOLIC_MATH · DIAGRAM · SHELL", ORANGE),
        ("Robotics Copilot", "onb-robotics-copilot", "ROBOTICS_3D_KINEMATICS", CYAN),
        ("Capability Router", "onb-capability-router", "GAP DETECTION · REGISTRY · ROUTING", GREEN),
    ]
    card_y, card_h, card_w, gap = 270, 250, 400, 20
    x0 = (W - (4 * card_w + 3 * gap)) // 2
    for i, (title, short, tags, color) in enumerate(cards):
        cx = x0 + i * (card_w + gap)
        draw.rounded_rectangle((cx, card_y, cx + card_w, card_y + card_h),
                               radius=16, fill=PANEL, outline=color, width=2)
        draw.rectangle((cx + 28, card_y + 26, cx + 92, card_y + 32), fill=color)
        draw.text((cx + 28, card_y + 48), title, font=font(27, True), fill=FG)
        draw.text((cx + 28, card_y + 94), short, font=fitted_font(short, card_w - 56, 20, bold=True),
                  fill=color)
        bundle_card_id = f"{short}-qwen2.5-1.5b-instruct"
        draw.text((cx + 28, card_y + 132), bundle_card_id,
                  font=fitted_font(bundle_card_id, card_w - 56, 14),
                  fill=MUTED)
        lines = wrap_pixels(draw, tags, font(15), card_w - 56, max_lines=2)
        for j, line in enumerate(lines):
            draw.text((cx + 28, card_y + 168 + j * 21), line, font=font(15), fill=FG)
        draw.text((cx + 28, card_y + 214), "published · Apache-2.0", font=font(14), fill=DIM)

    # Host summary strip
    hx, hy, hw, hh = 110, 562, W - 220, 96
    draw.rounded_rectangle((hx, hy, hx + hw, hy + hh), radius=16, fill=PANEL_HI,
                           outline=BORDER, width=2)
    draw.text((hx + 28, hy + 16), "FROZEN HOST", font=font(17, True), fill=BLUE)
    draw.text((hx + 28, hy + 46), "Qwen2.5-1.5B-Instruct", font=font(27, True), fill=FG)
    drift = float(outro.get("idle_ppl_drift_pct", 0.0))
    draw.text((hx + hw - 30, hy + 20), f"{drift:.4f}% idle PPL drift",
              font=font(24, True), fill=GREEN, anchor="ra")
    draw.text((hx + hw - 30, hy + 56), "bare == mounted · 0 weights changed · 100% sensors / 44/44 raw writers",
              font=font(14), fill=MUTED, anchor="ra")

    # URLs
    ux, uy, uw, uh = 110, 700, W - 220, 168
    draw.rounded_rectangle((ux, uy, ux + uw, uy + uh), radius=16, fill=PANEL,
                           outline=GREEN, width=2)
    draw.text((ux + 30, uy + 16), "HUGGING FACE COLLECTION", font=font(17, True), fill=GREEN)
    draw.text((ux + 30, uy + 44), outro.get("collection_url", ""),
              font=fitted_font(outro.get("collection_url", ""), uw - 60, 28, bold=True), fill=BLUE)
    draw.text((ux + 30, uy + 94), "LIVE ZERO-GPU SPACE", font=font(17, True), fill=GREEN)
    draw.text((ux + 30, uy + 122), outro.get("space_url", ""),
              font=fitted_font(outro.get("space_url", ""), uw - 60, 28, bold=True), fill=BLUE)

    draw.text((W // 2, 936),
              "detect capability gap → query live SQLite → recommend published bundle → yield when mounted",
              font=font(20), fill=MUTED, anchor="mm")
    draw.text((W // 2, 976),
              "4 published cartridges · one frozen 1.5B host · zero retraining · zero idle drift",
              font=font(20), fill=FG, anchor="mm")
    bar_w = 520
    bx = (W - bar_w) // 2
    draw.rounded_rectangle((bx, 1018, bx + bar_w, 1024), radius=3, fill=BORDER)
    frac = 0.35 + 0.55 * (0.5 + 0.5 * math.sin(local_t * 1.6))
    draw.rounded_rectangle((bx, 1018, bx + int(bar_w * frac), 1024), radius=3, fill=GREEN)


# ---------------------------------------------------------------------------
# Frame composition + encoding
# ---------------------------------------------------------------------------


def compose_frame(t: float, transcript: Mapping[str, Any]) -> Image.Image:
    timeline = transcript["timeline"]
    acts = transcript["acts"]
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)
    draw_header(draw, t)

    if t < timeline["act1"][1]:
        local_t = t - timeline["act1"][0]
        draw_left_act1(draw, local_t, acts["act1"], transcript)
        draw_rack(draw, local_t, "act1", transcript)
        draw = ImageDraw.Draw(img)
        draw.line((RIGHT_X, HEADER_H, RIGHT_X, H), fill=BORDER, width=2)
    elif t < timeline["act2"][1]:
        local_t = t - timeline["act2"][0]
        draw_left_act2(draw, local_t, acts["act2"])
        draw_rack(draw, local_t, "act2", transcript)
        draw = ImageDraw.Draw(img)
        draw.line((RIGHT_X, HEADER_H, RIGHT_X, H), fill=BORDER, width=2)
    elif t < timeline["act3"][1]:
        local_t = t - timeline["act3"][0]
        draw_left_act3(draw, local_t, acts["act3"])
        draw_rack(draw, local_t, "act3", transcript)
        draw = ImageDraw.Draw(img)
        draw.line((RIGHT_X, HEADER_H, RIGHT_X, H), fill=BORDER, width=2)
    elif t < timeline["act4"][1]:
        # Split Act 4 into 4A (registry growth) and 4B (security override).
        split = timeline["act4"][0] + 2.55
        if t < split:
            local_t = t - timeline["act4"][0]
            draw_left_act4a(draw, local_t, acts["act4a"])
            draw_rack(draw, local_t, "act4a", transcript)
        else:
            local_t = t - split
            draw_left_act4b(draw, local_t, acts["act4b"])
            draw_rack(draw, local_t, "act4b", transcript)
        draw = ImageDraw.Draw(img)
        draw.line((RIGHT_X, HEADER_H, RIGHT_X, H), fill=BORDER, width=2)
    else:
        local_t = t - timeline["outro"][0]
        draw_outro(img, draw, local_t, transcript)
    return img


def _write_verify_report(transcript: Mapping[str, Any], mp4: Path, gif: Optional[Path],
                         n_frames: int, total_s: float, final_crf: int,
                         check_dir: Path, extra_dir: Path) -> dict[str, Any]:
    probe = subprocess.run([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries",
        "stream=width,height,codec_name,pix_fmt,r_frame_rate,avg_frame_rate,nb_frames",
        "-show_entries", "format=duration,size,bit_rate",
        "-of", "json", str(mp4),
    ], check=True, capture_output=True, text=True)
    pj = json.loads(probe.stdout)
    stream = pj["streams"][0]
    gif_info: dict[str, Any] = {}
    if gif is not None and gif.is_file():
        try:
            with Image.open(gif) as im:
                gif_info = {
                    "path": str(gif),
                    "size": list(im.size),
                    "frames": getattr(im, "n_frames", 1),
                    "bytes": gif.stat().st_size,
                }
        except Exception as exc:  # noqa: BLE001
            gif_info = {"error": str(exc)}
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
            "crf": final_crf,
        },
        "gif": gif_info,
        "frames": {
            name: {
                "path": str(check_dir / f"{name}.png"),
                "time_s": t,
                "bytes": (check_dir / f"{name}.png").stat().st_size,
            }
            for name, t in CHECK_TIMES.items()
        },
        "extra_inspect_frames": {
            name: {
                "path": str(extra_dir / f"{name}.png"),
                "time_s": t,
                "bytes": (extra_dir / f"{name}.png").stat().st_size,
            }
            for name, t in EXTRA_INSPECT_TIMES.items()
            if (extra_dir / f"{name}.png").is_file()
        },
        "telemetry": {
            "captured_utc": transcript.get("captured_utc"),
            "host_model": transcript.get("host_model"),
            "bundle_repo": transcript.get("bundle_repo"),
            "device": transcript.get("device"),
            "capture_elapsed_s": transcript.get("capture_elapsed_s"),
            "idle_ppl": transcript.get("idle_ppl"),
            "act1": {
                "prompt": transcript["acts"]["act1"]["prompt"],
                "host_answer": transcript["acts"]["act1"]["host_answer"]["text"],
                "sensor_reads": transcript["acts"]["act1"]["sensor_reads"],
                "mode": transcript["acts"]["act1"]["result"]["mode"],
                "reason_code": transcript["acts"]["act1"]["result"]["reason_code"],
            },
            "act2": {
                "prompt": transcript["acts"]["act2"]["prompt"],
                "host_answer": transcript["acts"]["act2"]["host_answer"]["text"],
                "sensor_reads": transcript["acts"]["act2"]["sensor_reads"],
                "audit": {
                    k: transcript["acts"]["act2"]["result"].get("audit", {}).get(k)
                    for k in ("stage_b_triggered", "gap_detected", "reason_code",
                              "failure_reason", "gap_score", "refusal")
                },
                "mode": transcript["acts"]["act2"]["result"]["mode"],
                "reason_code": transcript["acts"]["act2"]["result"]["reason_code"],
                "recommendation": transcript["acts"]["act2"]["result"].get("recommendation"),
            },
            "act3": {
                "prompt": transcript["acts"]["act3"]["prompt"],
                "mutation": transcript["acts"]["act3"].get("mutation"),
                "mode": transcript["acts"]["act3"]["result"]["mode"],
                "reason_code": transcript["acts"]["act3"]["result"]["reason_code"],
                "delegate": transcript["acts"]["act3"]["result"].get("delegate"),
                "recommendation": transcript["acts"]["act3"]["result"].get("recommendation"),
            },
            "act4a": {
                "prompt": transcript["acts"]["act4a"]["prompt"],
                "mutation": transcript["acts"]["act4a"].get("mutation"),
                "mode": transcript["acts"]["act4a"]["result"]["mode"],
                "reason_code": transcript["acts"]["act4a"]["result"]["reason_code"],
                "recommendation": transcript["acts"]["act4a"]["result"].get("recommendation"),
            },
            "act4b": {
                "prompt": transcript["acts"]["act4b"]["prompt"],
                "sensor_reads": transcript["acts"]["act4b"]["sensor_reads"],
                "mode": transcript["acts"]["act4b"]["result"]["mode"],
                "reason_code": transcript["acts"]["act4b"]["result"]["reason_code"],
                "blocked": transcript["acts"]["act4b"]["result"].get("blocked"),
                "recommendation": transcript["acts"]["act4b"]["result"].get("recommendation"),
                "output": transcript["acts"]["act4b"]["result"].get("output"),
            },
            "outro": transcript.get("outro"),
        },
        "font_sizes_pt": {
            "terminal_body": 17,
            "terminal_header": 24,
            "banner": 29,
        },
    }
    VERIFY_PATH.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main() -> None:
    transcript = json.loads(TRANSCRIPT_PATH.read_text(encoding="utf-8"))
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    CHECK_DIR.mkdir(parents=True, exist_ok=True)
    EXTRA_DIR = WORK_DIR / "inspect"
    EXTRA_DIR.mkdir(parents=True, exist_ok=True)
    MEDIA_DIR.mkdir(parents=True, exist_ok=True)

    timeline = transcript["timeline"]
    total_s = float(timeline.get("total_s", 29.0))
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
        if fi % 60 == 0:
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
    for name, t in EXTRA_INSPECT_TIMES.items():
        out = EXTRA_DIR / f"{name}.png"
        subprocess.run([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-ss", f"{t:.2f}", "-i", str(MP4_PATH), "-frames:v", "1", str(out),
        ], check=True)
        print("[inspect]", out, out.stat().st_size, "bytes", flush=True)

    # ~10s preview GIF under 5 MB.
    clip_specs = [
        (1.2, 4.2),     # Act 1 idle / hard negative
        (7.8, 10.8),    # Act 2 recommendation
        (15.4, 17.8),   # Act 3 mounted suppression
        (20.8, 22.4),   # Act 4a live registry row
        (23.4, 24.7),   # Act 4b security override
        (26.0, 27.4),   # Outro URLs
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
        "-i", str(MP4_PATH), "-filter_complex", filter_complex,
        "-loop", "0", str(GIF_PATH),
    ], check=True)
    print(f"[gif] {GIF_PATH} bytes={GIF_PATH.stat().st_size}", flush=True)

    report = _write_verify_report(
        transcript, MP4_PATH, GIF_PATH, n_frames, total_s, final_crf,
        CHECK_DIR, EXTRA_DIR,
    )
    print("[verify] wrote", VERIFY_PATH, "ok=", report["ok"], flush=True)


if __name__ == "__main__":
    main()
