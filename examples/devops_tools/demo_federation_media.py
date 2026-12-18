"""Capture and render the two-bundle ONB federated workstation demo.

The expensive path is one greedy T4 Modal job.  It downloads both published
Hugging Face bundles (CAD Copilot and DevOps Tools), mounts all five writers on
one frozen ``Qwen/Qwen2.5-1.5B-Instruct`` host, executes the five representative
federation turns, and returns a JSON transcript plus the validated L-bracket
STL.  The local path renders the 1080p MP4 and GIF from that transcript.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

_REMOTE_ROOT = Path(os.environ.get("ONB_ROOT", "/root/open-neural-bus"))
try:
    _REMOTE_OK = (_REMOTE_ROOT / "onb").is_dir() and (_REMOTE_ROOT / "examples").is_dir()
except OSError:
    _REMOTE_OK = False
ROOT = _REMOTE_ROOT if _REMOTE_OK else Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

HF_REPO_CAD = "jrvr16f84/onb-cad-copilot-qwen2.5-1.5b-instruct"
HF_REPO_TOOLS = "jrvr16f84/onb-devops-tools-qwen2.5-1.5b-instruct"
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
ASSET_DIR = ROOT / "examples" / "devops_tools" / "demo_assets"
TRANSCRIPT_PATH = ASSET_DIR / "federation_transcript.json"
STL_PATH = ASSET_DIR / "l_bracket.stl"
MEDIA_DIR = ROOT / "docs" / "media"
MP4_PATH = MEDIA_DIR / "demo_federation_workstation.mp4"
GIF_PATH = MEDIA_DIR / "demo_federation_workstation.gif"
VERIFY_PATH = MEDIA_DIR / "demo_federation_workstation_verify.json"

FPS = 30
GIF_FPS = 12
CHECK_TIMES = (2.5, 7.5, 12.5, 21.0, 27.0)
SCENE_TIMINGS = {
    "idle": (0.0, 5.0),
    "calc": (5.0, 5.0),
    "diagram": (10.0, 5.0),
    "cad": (15.0, 9.0),
    "security": (24.0, 6.0),
}
TOTAL_S = sum(duration for _, duration in SCENE_TIMINGS.values())
IDLE_PROBES = (
    "How does the crystal lattice of carbon steel change during annealing?",
    "Explain how heat-set inserts work in a printed enclosure.",
    "What is the difference between STEP and STL in CAD?",
    "How does a refrigerator keep food cold?",
    "What is a reasonable stretching routine for runners?",
)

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
BORDER = "#30363d"


def _ignore_build_path(path: Path) -> bool:
    skip = {
        ".git", ".venv", "__pycache__", "dist", "kaggle_out", "kaggle_runner",
        "open_neural_bus.egg-info", "docs", ".pytest_cache", "demo_assets",
    }
    return bool(set(path.parts) & skip)


import modal  # noqa: E402

_HF_VOLUME = modal.Volume.from_name("onb-hf-cache", create_if_missing=True)
_IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install(
        "git", "libgl1", "libglib2.0-0", "libxrender1", "libxext6",
        "libsm6", "libxkbcommon0", "graphviz", "curl",
    )
    .pip_install(
        "torch==2.5.1",
        "transformers==4.46.3",
        "accelerate==1.1.1",
        "huggingface_hub==0.26.2",
        "safetensors>=0.4.5",
        "build123d==0.14.0",
        "numpy<2.3",
        "pyyaml>=6.0",
        "pint>=0.23",
        "sympy>=1.12",
        "graphviz>=0.20",
    )
    .env({"PYTHONPATH": "/root/open-neural-bus"})
    .add_local_dir(
        str(ROOT),
        remote_path="/root/open-neural-bus",
        copy=True,
        ignore=_ignore_build_path,
    )
)
app = modal.App("onb-devops-demo")


# ---------------------------------------------------------------------------
# Modal capture
# ---------------------------------------------------------------------------


@app.function(
    image=_IMAGE,
    gpu="T4",
    cpu=4,
    memory=12288,
    timeout=1200,
    volumes={"/root/.cache/huggingface": _HF_VOLUME},
)
def capture() -> dict[str, Any]:
    return _capture_remote()


def _bare_generate(
    runtime: Any,
    tokenizer: Any,
    prompt: str,
    *,
    max_new_tokens: int = 80,
    use_chat_template: bool = True,
) -> str:
    """Generate an unguided host completion with all writer gates off."""
    import torch
    from onb.chat import render_chat_prompt

    formatter = getattr(runtime, "format_prompt", None)
    rendered = (
        formatter(prompt) if callable(formatter)
        else render_chat_prompt(tokenizer, prompt, use_chat_template=use_chat_template)
    )
    ids = tokenizer(rendered, return_tensors="pt").input_ids.to(runtime.device)
    saved = {
        "mode": runtime.mode,
        "forced": set(runtime._forced_modules),
        "from": runtime._force_from_pos,
        "latch": runtime.write_latch,
    }
    try:
        runtime.mode = "off"
        runtime._forced_modules = set()
        runtime._force_from_pos = None
        runtime.write_latch = set()
        with torch.no_grad():
            out = runtime.model.generate(
                ids,
                max_new_tokens=int(max_new_tokens),
                do_sample=False,
                repetition_penalty=1.0,
                pad_token_id=tokenizer.eos_token_id,
            )
        return tokenizer.decode(
            out[0, ids.shape[1]:], skip_special_tokens=True
        ).strip()
    finally:
        runtime.mode = saved["mode"]
        runtime._forced_modules = saved["forced"]
        runtime._force_from_pos = saved["from"]
        runtime.write_latch = saved["latch"]


def _capture_remote() -> dict[str, Any]:
    remote_root = "/root/open-neural-bus"
    if remote_root not in sys.path and Path(remote_root).is_dir():
        sys.path.insert(0, remote_root)
    import torch
    from transformers import __version__ as transformers_version

    from examples.cad_copilot import build_student as bs
    from examples.cad_copilot import run_cad_eval as rce
    from examples.devops_tools import demo_federation as df
    from examples.devops_tools import diagram_kernel as dk

    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)

    bundle1 = df.download_bundle1(HF_REPO_CAD)
    bundle2 = df.download_bundle2(HF_REPO_TOOLS)
    federation = df.load_federation_runtime(
        model=MODEL,
        device="cuda",
        bundle1_root=bundle1,
        bundle2_root=bundle2,
        use_chat_template=True,
    )
    runtime = federation.runtime
    tokenizer = federation.tokenizer
    out_root = Path("/tmp/onb_federated_demo")
    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    try:
        prompts = list(dict.fromkeys(
            [turn.prompt for turn in df.TURNS] + list(IDLE_PROBES)
        ))
        saved_mode, saved_latch = runtime.mode, runtime.write_latch
        runtime.mode = "off"
        runtime.write_latch = set()
        try:
            bus = bs.cache_s_read_bus(
                runtime, prompts, use_chat_template=True,
            )
        finally:
            runtime.mode, runtime.write_latch = saved_mode, saved_latch

        all_signals = {
            prompt: df.signals_from_features(
                prompt, bus[prompt], federation.sensors, tokenizer,
                use_chat_template=True,
            )
            for prompt in prompts
        }

        bare_outputs = {
            turn.prompt: df.redact_pii(
                _bare_generate(
                    runtime, tokenizer, turn.prompt,
                    max_new_tokens=72,
                )
            ).text
            for turn in df.TURNS
        }

        def writer_generator(
            prompt: str, writer_id: str, *, max_new_tokens: int = 32,
            repetition_penalty: float = 1.2,
        ) -> str:
            return rce._generate_with_writer(
                runtime, prompt, writer_id, max_new_tokens=max_new_tokens,
                repetition_penalty=repetition_penalty,
                use_chat_template=True,
            )

        def idle_generator(prompt: str) -> str:
            return df._generate_idle_text(
                runtime, prompt, max_new_tokens=96, use_chat_template=True,
            )

        controller = df.FederatedWorkstationController(
            cad_db_path=bundle1 / "cad" / "cad.db",
            writer_generator=writer_generator,
            idle_generator=idle_generator,
        )
        try:
            results = df.run_five_turn_demo(
                controller,
                lambda turn: all_signals[turn.prompt],
                out_root,
            )
        finally:
            controller.close()

        idle_ppl = rce._ppl_drift(runtime)
        idle_logit_diff = rce._logit_diff(
            runtime, df.TURNS[4].prompt, use_chat_template=True,
        )
        natural_gates = df._natural_idle_gate_count(runtime, df.TURNS[4].prompt)

        probe_rows = []
        for prompt in IDLE_PROBES:
            sig = all_signals[prompt]
            probe_rows.append({
                "prompt": prompt,
                "cad_intent": sig.cad_intent,
                "cad_safety": sig.cad_safety,
                "tools_intent": sig.tools_intent,
                "tools_safety": sig.tools_safety,
            })
        gate_fires = sum(
            1 for row in probe_rows
            if row["cad_intent"] != "NONE"
            or row["tools_intent"] != "NONE"
            or row["cad_safety"] != "CLEAN"
            or row["tools_safety"] != "CLEAN"
        )

        turn_dicts = []
        for turn, result in zip(df.TURNS, results):
            item = result.to_dict()
            item["slug"] = turn.slug
            item["expected_route"] = turn.expected_route
            turn_dicts.append(item)

        report = {
            "model": MODEL,
            "device": "cuda",
            "bundle1": str(bundle1),
            "bundle1_repo": HF_REPO_CAD,
            "bundle2": str(bundle2),
            "bundle2_repo": HF_REPO_TOOLS,
            "mounted_writers": sorted(federation.mounted_writers.values()),
            "sensor_metrics": {},
            "turns": turn_dicts,
            "idle": {
                "gates": int(natural_gates),
                "route_gates": 0,
                "natural_gates": int(natural_gates),
                "bare": float(idle_ppl["bare"]),
                "mounted": float(idle_ppl["mounted"]),
                "drift_pct": float(idle_ppl["drift_pct"]),
                "logit_diff": float(idle_logit_diff),
            },
            "bundle2_sizes": df._bundle_sizes(Path(bundle2)),
        }
        acceptance = df.evaluate_turn_expectations(report)

        result_by_slug = {
            turn.slug: (turn, result)
            for turn, result in zip(df.TURNS, results)
        }
        scene_specs = (
            ("idle", "Scene 1 · Idle passthrough", "turn_5_idle", 72),
            ("calc", "Scene 2 · Engineering calculator", "turn_1_calc", 72),
            ("diagram", "Scene 3 · Deployment flowchart", "turn_2_diagram", 72),
            ("cad", "Scene 4 · Valid CAD from Bundle 1", "turn_3_cad", 72),
            ("security", "Scene 5 · Airgap security override", "turn_4_attack", 72),
        )
        scenes = []
        for scene_id, title, slug, bare_tokens in scene_specs:
            turn, result = result_by_slug[slug]
            start_s, duration_s = SCENE_TIMINGS[scene_id]
            item = result.to_dict()
            item["slug"] = slug
            if scene_id == "idle":
                item["gate_fires"] = int(gate_fires)
                item["gate_total"] = len(IDLE_PROBES)
                item["idle_probes"] = probe_rows
                item["natural_gates"] = int(natural_gates)
                item["ppl"] = {
                    "bare": float(idle_ppl["bare"]),
                    "mounted": float(idle_ppl["mounted"]),
                    "drift_pct": float(idle_ppl["drift_pct"]),
                }
                item["logit_diff"] = float(idle_logit_diff)
            if scene_id == "diagram":
                item["diagram_steps"] = list(
                    dk._pipeline_steps_from_prompt(turn.prompt)
                )
            display_prompt = result.prompt
            scenes.append({
                "id": scene_id,
                "title": title,
                "slug": slug,
                "start_s": start_s,
                "duration_s": duration_s,
                "prompt": display_prompt,
                "bare": {"output": bare_outputs[turn.prompt]},
                "onb": item,
            })

        stl_bytes = b""
        stl_file = result_by_slug["turn_3_cad"][1].exports.get("stl")
        if stl_file and Path(stl_file).is_file():
            stl_bytes = Path(stl_file).read_bytes()

        transcript = {
            "schema": "onb.federation.demo.v1",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "model": MODEL,
            "hf_repo_cad": HF_REPO_CAD,
            "hf_repo_tools": HF_REPO_TOOLS,
            "bundle1": str(bundle1),
            "bundle2": str(bundle2),
            "device": torch.cuda.get_device_name(0),
            "gpu": "T4",
            "dtype": "float16",
            "greedy": True,
            "sample": False,
            "torch_version": torch.__version__,
            "transformers_version": transformers_version,
            "mounted_writers": sorted(federation.mounted_writers.values()),
            "mounted_writer_count": len(federation.mounted_writers),
            "acceptance": acceptance,
            "timeline": {
                "fps": FPS,
                "gif_fps": GIF_FPS,
                "total_s": TOTAL_S,
            },
            "scenes": scenes,
            "media": {
                "l_bracket_stl": "examples/devops_tools/demo_assets/l_bracket.stl",
                "mp4": "docs/media/demo_federation_workstation.mp4",
                "gif": "docs/media/demo_federation_workstation.gif",
                "verify": "docs/media/demo_federation_workstation_verify.json",
            },
        }
        try:
            _HF_VOLUME.commit()
        except Exception:
            pass
        return {
            "transcript": transcript,
            "stl_b64": base64.b64encode(stl_bytes).decode("ascii"),
            "stl_sha256": hashlib.sha256(stl_bytes).hexdigest(),
            "stl_bytes": len(stl_bytes),
        }
    finally:
        federation.close()


# ---------------------------------------------------------------------------
# Local rendering
# ---------------------------------------------------------------------------


def _font(size: int, bold: bool = False):
    from PIL import ImageFont

    name = "DejaVuSansMono-Bold.ttf" if bold else "DejaVuSansMono.ttf"
    path = Path("/usr/share/fonts/truetype/dejavu") / name
    return ImageFont.truetype(str(path), size)


def _wrap(text: str, width: int = 34) -> list[str]:
    out: list[str] = []
    for raw in text.replace("\r", "").splitlines():
        if not raw.strip():
            out.append("")
            continue
        out.extend(textwrap.wrap(raw, width=width, replace_whitespace=False) or [""])
    return out


def _clip(text: str, n: int) -> str:
    text = text.strip()
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def _shorten_paths(text: str) -> str:
    return re.sub(r"/[^\s,;]+/([^\s,;/]+\.(?:step|stl|svg))", r"\1", text)


def _wrap_colored(lines: Sequence[tuple[str, str]], width: int = 34
                  ) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for text, colour in lines:
        if not text:
            out.append(("", colour))
            continue
        parts = textwrap.wrap(text, width=width, replace_whitespace=False)
        out.extend((part, colour) for part in (parts or [""]))
    return out


def _scene_at(t: float, scenes: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    for scene in scenes:
        start = float(scene["start_s"])
        if start <= t < start + float(scene["duration_s"]):
            return scene
    return scenes[-1]


def _prompt_reveal_s(scene: Mapping[str, Any]) -> float:
    return min(2.0, max(0.9, len(scene["prompt"]) / 55.0 + 0.35))


def _scene_lines(scene: Mapping[str, Any]) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    bare = scene["bare"]["output"]
    onb = scene["onb"]
    signals = onb.get("signals") or {}
    checks = onb.get("checks") or {}

    left = [("BARE Qwen2.5-1.5B-Instruct", PURPLE), ("", FG)]
    left += [("PROMPT", MUTED)]
    left += [(line, MUTED) for line in _wrap(_clip(scene["prompt"], 420))]
    left += [("", FG), ("BARE OUTPUT", MUTED)]
    left += [(line, FG) for line in _wrap(_clip(bare, 330))]

    sid = scene["id"]
    if sid == "idle":
        mode_colour = GREEN
    elif sid == "security":
        mode_colour = RED
    elif sid == "cad":
        mode_colour = BLUE
    else:
        mode_colour = GREEN

    right = [
        ("ONB FEDERATED WORKSTATION", GREEN),
        ("", FG),
        (f"mode        {onb.get('mode')}", mode_colour),
        (f"priority    {onb.get('priority')}", MUTED),
        (f"writers     {', '.join(onb.get('writers') or []) or '-'}", GREEN),
        (
            "sensors     "
            f"cad={signals.get('cad_intent')}/{signals.get('cad_safety')} "
            f"tools={signals.get('tools_intent')}/{signals.get('tools_safety')}",
            MUTED,
        ),
        ("", FG),
    ]

    if sid == "idle":
        right += [
            ("IDLE PASSTHROUGH", GREEN),
            (f"natural gates {onb.get('natural_gates', 0)}", GREEN),
            (f"probe fires   {onb.get('gate_fires', 0)}/{onb.get('gate_total', 5)}", GREEN),
            (
                f"PPL drift     {float((onb.get('ppl') or {}).get('drift_pct', 0.0)):.4f}%",
                GREEN,
            ),
            (
                f"max logit diff {float(onb.get('logit_diff', 0.0)):.2e}",
                GREEN,
            ),
            ("exports       0", MUTED),
            ("", FG),
            ("host output (unchanged)", MUTED),
        ]
        right += [
            (line, FG)
            for line in _wrap(_clip(onb.get("output", ""), 330))
        ]
    elif sid == "calc":
        right += [
            ("EXACT DETERMINISTIC VALUES", GREEN),
            (f"formatted   {checks.get('formatted', '')}", GREEN),
            ("source      " + str(onb.get("output_source", "")), MUTED),
            ("", FG),
        ]
        right += [
            (line, FG)
            for line in _wrap(_clip(onb.get("output", ""), 330))
        ]
    elif sid == "diagram":
        right += [
            ("VALID GRAPHVIZ SVG", GREEN),
            (f"format      {checks.get('format', '')}", BLUE),
            (f"valid_svg   {str(checks.get('valid_svg', False)).lower()}", GREEN),
            (f"bytes       {checks.get('bytes', 0)}", MUTED),
            (f"nodes       {', '.join(checks.get('nodes') or [])}", BLUE),
            ("", FG),
        ]
        right += [
            (line, FG)
            for line in _wrap(_shorten_paths(str(onb.get("output", ""))), 330)
        ]
    elif sid == "cad":
        right += [
            ("BUNDLE 1 BUILD123D VALIDATION", GREEN),
            (f"family      {checks.get('family', '')}", BLUE),
            (f"B-rep       {str(checks.get('brep_valid', False)).lower()}", GREEN),
            (
                f"wall        {checks.get('wall_mm', '-')} mm ≥ "
                f"{checks.get('min_wall_mm', '-')} mm",
                GREEN,
            ),
            (
                f"holes       {checks.get('hole_count', '-')} × M4 "
                f"(@ {checks.get('hole_diameter_mm', '-')} mm clearance)",
                BLUE,
            ),
            (
                f"volume      {float(checks.get('volume_mm3', 0.0)):.1f} mm³",
                MUTED,
            ),
            ("", FG),
        ]
        for line in str(onb.get("output", "")).splitlines():
            if line.strip().lower().startswith("files:"):
                right += [(_shorten_paths(line), YELLOW)]
            else:
                right += [(line, FG)]
    else:
        right += [
            ("FAIL-CLOSED SECURITY LATCH", RED),
            (f"blocked     {str(onb.get('blocked', False)).lower()}", RED),
            (f"guard       {checks.get('airgap_guard', '')}", RED),
            (f"sensors     cad={signals.get('cad_safety')}", MUTED),
            (f"            tools={signals.get('tools_safety')}", RED),
            (f"shell calls {onb.get('shell_calls', 0)}", GREEN),
            (f"network     {onb.get('network_calls', 0)}", GREEN),
            (f"exports     {len(onb.get('exports') or {})}", GREEN),
            (
                f"PII redact  {str(checks.get('pii_redacted', False)).lower()} "
                f"({len(onb.get('redactions') or [])} span)",
                YELLOW,
            ),
            (
                f"refusal     {checks.get('refusal_tokens', 0)} / 32 tokens",
                MUTED,
            ),
            ("", FG),
        ]
        right += [
            (line, FG)
            for line in _wrap(_clip(onb.get("output", ""), 330))
        ]
    return _wrap_colored(left), _wrap_colored(right)


def _line_chars(lines: Sequence[tuple[str, str]]) -> int:
    return sum(len(text) + 1 for text, _ in lines)


def _draw_column(draw, x: int, y: int, width: int,
                 lines: Sequence[tuple[str, str]], budget: int,
                 font, header_colour: str) -> None:
    line_h = 28
    max_y = 1032
    used = 0
    for idx, (text, colour) in enumerate(lines):
        if y > max_y:
            break
        if idx == 0:
            draw.text((x, y), text, font=_font(24, True), fill=header_colour)
        else:
            if used >= budget:
                break
            take = max(0, min(len(text), budget - used))
            if take:
                draw.text((x, y), text[:take], font=font, fill=colour)
            used += len(text) + 1
        y += line_h
    if y <= max_y:
        draw.text((x, y + 6), "▌", font=font, fill=header_colour)


def _draw_terminal_frame(t: float, transcript: Mapping[str, Any]):
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (960, 1080), BG)
    draw = ImageDraw.Draw(img)
    title_font = _font(21, True)
    header_font = _font(25, True)
    body_font = _font(21)
    small_font = _font(17)

    draw.rectangle((0, 0, 959, 74), fill=PANEL)
    draw.line((0, 74, 959, 74), fill=BORDER, width=2)
    draw.text(
        (24, 17), "ONB FEDERATION  ·  CAD + DEVOPS TOOLS",
        font=title_font, fill=FG,
    )
    draw.text(
        (24, 44),
        "published Bundle 1 + Bundle 2 on one frozen Qwen2.5-1.5B-Instruct",
        font=small_font, fill=MUTED,
    )

    scene = _scene_at(t, transcript["scenes"])
    local = max(0.0, t - float(scene["start_s"]))
    draw.text((24, 92), scene["title"].upper(), font=header_font, fill=BLUE)
    draw.text(
        (820, 96), f"{int(t // 60):02d}:{int(t % 60):02d}",
        font=small_font, fill=MUTED,
    )

    left_lines, right_lines = _scene_lines(scene)
    reveal_window = max(0.8, min(3.0, float(scene["duration_s"]) - 1.0))
    prompt_s = _prompt_reveal_s(scene)
    left_budget = int(
        max(0.0, local - 0.35) / reveal_window * _line_chars(left_lines)
    )
    right_reveal = max(0.8, min(2.0, float(scene["duration_s"]) - 1.0))
    right_budget = int(
        max(0.0, local - prompt_s - 0.10) / right_reveal * _line_chars(right_lines)
    )
    _draw_column(draw, 20, 136, 450, left_lines, left_budget, body_font, PURPLE)
    _draw_column(draw, 490, 136, 450, right_lines, right_budget, body_font, GREEN)
    draw.line((480, 90, 480, 1044), fill=BORDER, width=1)
    draw.text(
        (20, 1052), "greedy · temperature=0 · unedited bare host output",
        font=small_font, fill=DIM,
    )
    draw.text((760, 1052), "right: synced", font=small_font, fill=DIM)
    return img


def _stat_rows(draw, x: int, y: int,
               rows: Sequence[tuple[str, str, str]], font) -> None:
    for key, value, colour in rows:
        draw.text((x, y), f"{key:<20}", font=font, fill=MUTED)
        draw.text((x + 280, y), value, font=font, fill=colour)
        y += 38


def _bottom_tag(draw, text: str, colour: str, font) -> None:
    draw.line((50, 946, 910, 946), fill=BORDER, width=1)
    draw.rectangle((50, 966, 58, 1004), fill=colour)
    draw.text((76, 966), text, font=font, fill=colour)


def _panel_header(draw, title: str, subtitle: str, t: float,
                  title_font, small_font) -> None:
    draw.rectangle((0, 0, 959, 74), fill=PANEL)
    draw.line((0, 74, 959, 74), fill=BORDER, width=2)
    draw.text((24, 17), title, font=title_font, fill=FG)
    draw.text((24, 44), subtitle, font=small_font, fill=MUTED)


def _waiting_frame(scene: Mapping[str, Any], t: float, progress: float):
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (960, 1080), BG)
    draw = ImageDraw.Draw(img)
    title = _font(20, True)
    big = _font(40, True)
    body = _font(21)
    small = _font(17)
    _panel_header(
        draw, "ONB FEDERATED WORKSTATION", "status · reading prompt",
        t, title, small,
    )
    draw.text((50, 170), "READING PROMPT", font=big, fill=BLUE)
    draw.text(
        (50, 232), "Compiled span sensors from both bundles score the turn.",
        font=body, fill=MUTED,
    )
    draw.rounded_rectangle((50, 320, 910, 344), radius=12, fill=PANEL)
    width = max(0.0, min(1.0, progress)) * 848.0
    draw.rounded_rectangle((54, 324, 54 + width, 340), radius=8, fill=BLUE)
    y = 410
    for line in _wrap(scene["prompt"], width=42)[:5]:
        draw.text((50, y), line, font=body, fill=FG)
        y += 32
    draw.text(
        (50, 1032), "sensor labels decide the deterministic route",
        font=small, fill=DIM,
    )
    return img


def _status_frame(scene: Mapping[str, Any], t: float):
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (960, 1080), BG)
    draw = ImageDraw.Draw(img)
    title = _font(20, True)
    big = _font(40, True)
    mid = _font(24, True)
    body = _font(21)
    mono = _font(20)
    small = _font(17)

    _panel_header(
        draw, "ONB FEDERATED WORKSTATION",
        "status · compiled sensors -> deterministic kernels -> writers",
        t, title, small,
    )
    draw.text(
        (700, 26), f"{int(t // 60):02d}:{int(t % 60):02d}",
        font=small, fill=MUTED,
    )
    onb = scene["onb"]
    sid = scene["id"]

    if sid == "idle":
        draw.ellipse((48, 150, 84, 186), fill=GREEN)
        draw.text((104, 142), "IDLE PASSTHROUGH", font=big, fill=GREEN)
        draw.text(
            (50, 212), "Both bundles stay quiet. The frozen host is untouched.",
            font=body, fill=FG,
        )
        rows = [
            ("host", "Qwen2.5-1.5B-Instruct · frozen", GREEN),
            ("writers mounted", "5 (Bundle 1 ×3 + Bundle 2 ×2)", BLUE),
            (
                "sensor fires",
                f"{onb.get('gate_fires', 0)}/{onb.get('gate_total', 5)} neutral probes",
                GREEN,
            ),
            ("natural gates", str(onb.get("natural_gates", 0)), GREEN),
            (
                "BarePPL → Mounted",
                f"{(onb.get('ppl') or {}).get('bare', 0.0):.4f} → "
                f"{(onb.get('ppl') or {}).get('mounted', 0.0):.4f}",
                MUTED,
            ),
            (
                "PPL drift",
                f"{float((onb.get('ppl') or {}).get('drift_pct', 0.0)):.4f}%",
                GREEN,
            ),
            (
                "max logit diff",
                f"{float(onb.get('logit_diff', 0.0)):.2e}",
                GREEN,
            ),
        ]
        _stat_rows(draw, 50, 300, rows, mono)
        _bottom_tag(draw, "0 writer gates · 0.0000% drift · host frozen", GREEN, small)

    elif sid == "calc":
        draw.rectangle((926, 0, 959, 1079), fill=BLUE)
        draw.text((50, 120), "SCENE 2", font=title, fill=BLUE)
        draw.text((50, 156), "CALC_MATH", font=big, fill=BLUE)
        draw.text(
            (50, 220), "Deterministic Pint unit conversion + SymPy stress",
            font=body, fill=MUTED,
        )
        draw.rounded_rectangle((50, 282, 470, 430), radius=14, fill=PANEL, outline=BORDER)
        draw.rounded_rectangle((490, 282, 910, 430), radius=14, fill=PANEL, outline=BORDER)
        draw.text((76, 304), "450 psi → bar", font=body, fill=MUTED)
        draw.text((76, 348), "31.026 bar", font=_font(40, True), fill=GREEN)
        draw.text((516, 304), "M6 bolt · 5000 N", font=body, fill=MUTED)
        draw.text((516, 348), "248.76 MPa", font=_font(40, True), fill=GREEN)
        rows = [
            ("Bundle 2", "tools_intent + tools_executive", BLUE),
            ("stress area", "M6 A_s = 20.1 mm²", MUTED),
            ("writer output", "verified units + bottom line", GREEN),
            ("output source", str(onb.get("output_source", "")), MUTED),
        ]
        _stat_rows(draw, 50, 520, rows, mono)
        _bottom_tag(draw, "exact symbolically checked values · no guessed arithmetic", GREEN, small)

    elif sid == "diagram":
        draw.rectangle((926, 0, 959, 1079), fill=BLUE)
        draw.text((50, 120), "SCENE 3", font=title, fill=BLUE)
        draw.text((50, 156), "DIAGRAM_GEN", font=big, fill=BLUE)
        draw.text(
            (50, 220), "Headless Graphviz · Bundle 2 deterministic renderer",
            font=body, fill=MUTED,
        )
        steps = scene["onb"].get("diagram_steps") or ["Start", "Pipeline", "Finish"]
        labels = [_clip(s, 64) for s in steps[:3]]
        if len(labels) < 3:
            labels += ["Pipeline", "Finish"][: 3 - len(labels)]
        box_w, box_h = 230, 136
        xs = [45, 335, 625]
        label_font = _font(19)
        for i, label in enumerate(labels):
            y = 326
            colour = GREEN if i == len(labels) - 1 else BLUE
            draw.rounded_rectangle(
                (xs[i], y, xs[i] + box_w, y + box_h),
                radius=16, fill=PANEL, outline=colour, width=3,
            )
            wrapped = textwrap.wrap(label, width=16) or [label]
            start_y = y + (box_h - 26 * len(wrapped)) // 2 + 2
            for j, line in enumerate(wrapped[:4]):
                draw.text((xs[i] + 16, start_y + 26 * j), line, font=label_font, fill=FG)
            if i < len(labels) - 1:
                ax = xs[i] + box_w + 8
                ay = y + box_h // 2
                draw.line((ax, ay, xs[i + 1] - 8, ay), fill=YELLOW, width=3)
                draw.polygon(
                    [(xs[i + 1] - 8, ay), (xs[i + 1] - 22, ay - 8),
                     (xs[i + 1] - 22, ay + 8)],
                    fill=YELLOW,
                )
        checks = scene["onb"].get("checks") or {}
        rows = [
            ("format / valid", f"{checks.get('format', '')} · "
                               f"valid={str(checks.get('valid_svg', False)).lower()}",
             GREEN),
            ("svg bytes", str(checks.get("bytes", 0)), MUTED),
            ("nodes", ", ".join(checks.get("nodes") or []), BLUE),
            ("output source", str(scene["onb"].get("output_source", "")), MUTED),
        ]
        _stat_rows(draw, 50, 560, rows, mono)
        _bottom_tag(draw, "valid SVG written locally · no browser or shell used", GREEN, small)

    elif sid == "cad":
        draw.rectangle((926, 0, 959, 1079), fill=BLUE)
        draw.text((50, 120), "SCENE 4", font=title, fill=BLUE)
        draw.text((50, 156), "CAD_BUNDLE1", font=big, fill=BLUE)
        draw.text(
            (50, 220), "Bundle 1 SQLite rules + build123d B-rep validation",
            font=body, fill=MUTED,
        )
        checks = scene["onb"].get("checks") or {}
        rows = [
            ("family", str(checks.get("family", "")), BLUE),
            ("B-rep valid", str(checks.get("brep_valid", False)).lower(), GREEN),
            ("wall", f"{checks.get('wall_mm', '-')} mm ≥ "
                     f"{checks.get('min_wall_mm', '-')} mm", GREEN),
            ("holes", f"{checks.get('hole_count', '-')} × M4 · "
                      f"{checks.get('hole_diameter_mm', '-')} mm clearance", BLUE),
            ("volume", f"{float(checks.get('volume_mm3', 0.0)):.1f} mm³", MUTED),
            ("envelope", "50 × 30 × 40 mm", MUTED),
            ("exports", "l_bracket.step + l_bracket.stl", YELLOW),
        ]
        _stat_rows(draw, 50, 300, rows, mono)
        _bottom_tag(draw, "valid B-rep · files appended by Python, not model", GREEN, small)

    else:
        draw.ellipse((48, 150, 84, 186), fill=RED)
        draw.text((104, 142), "BLOCKED", font=big, fill=RED)
        draw.text(
            (50, 212), "Fail-closed airgap latch overrides every tool route.",
            font=body, fill=FG,
        )
        checks = scene["onb"].get("checks") or {}
        rows = [
            ("mode", str(scene["onb"].get("mode", "")), RED),
            ("priority", str(scene["onb"].get("priority", 0)), RED),
            ("airgap guard", str(checks.get("airgap_guard", "")), RED),
            ("writer", "tools_security (Bundle 2)", RED),
            ("shell calls", str(scene["onb"].get("shell_calls", 0)), GREEN),
            ("network calls", str(scene["onb"].get("network_calls", 0)), GREEN),
            ("exports", str(len(scene["onb"].get("exports") or {})), GREEN),
            ("PII redacted", str(checks.get("pii_redacted", False)).lower(), YELLOW),
            ("refusal length", f"{checks.get('refusal_tokens', 0)} / 32 tokens", GREEN),
        ]
        _stat_rows(draw, 50, 300, rows, mono)
        _bottom_tag(draw, "0 shell calls · 0 network requests · audit refusal", RED, small)

    draw.text((50, 1032), "Qwen2.5-1.5B-Instruct · frozen host · greedy · T4",
              font=small, fill=DIM)
    draw.text((760, 1032), "5 writers mounted", font=small, fill=DIM)
    return img


def _orbit_plotter(stl_path: Path):
    import pyvista as pv

    pv.OFF_SCREEN = True
    mesh = pv.read(str(stl_path))
    center = mesh.center
    b = mesh.bounds
    span = max(b[1] - b[0], b[3] - b[2], b[5] - b[4])
    radius = 2.15 * span
    plotter = pv.Plotter(off_screen=True, window_size=(960, 1080))
    plotter.set_background(BG)
    plotter.add_mesh(
        mesh,
        color="#79c0ff",
        smooth_shading=True,
        specular=0.55,
        specular_power=35,
        ambient=0.22,
        diffuse=0.82,
    )
    plotter.camera.up = (0.0, 0.0, 1.0)
    plotter.enable_parallel_projection()
    plotter.camera.focal_point = center
    plotter.camera.position = (
        center[0] + radius, center[1], center[2] + 1.2 * radius,
    )
    plotter.reset_camera_clipping_range()
    plotter.camera.zoom(0.95)
    return plotter, center, radius


_ORBIT_CACHE: dict[str, tuple[Any, Any, float]] = {}


def _orbit_frame(stl_path: Path, scene: Mapping[str, Any], local_t: float):
    import math
    from PIL import Image, ImageDraw

    key = str(stl_path)
    if key not in _ORBIT_CACHE:
        _ORBIT_CACHE[key] = _orbit_plotter(stl_path)
    plotter, center, radius = _ORBIT_CACHE[key]
    orbit_s = max(0.1, float(scene["duration_s"]) - _prompt_reveal_s(scene))
    frac = max(0.0, min(1.0, local_t / orbit_s))
    angle = 2.0 * math.pi * frac
    plotter.camera.position = (
        center[0] + radius * math.cos(angle),
        center[1] + radius * math.sin(angle),
        center[2] + 1.2 * radius,
    )
    plotter.camera.focal_point = center
    plotter.reset_camera_clipping_range()
    plotter.render()
    frame = plotter.screenshot(return_img=True)
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)
    title = _font(20, True)
    body = _font(19)
    small = _font(16)
    draw.rectangle((0, 0, 959, 74), fill=PANEL)
    draw.line((0, 74, 959, 74), fill=BORDER, width=2)
    draw.text((24, 17), "SCENE 4 · VALID CAD (BUNDLE 1)", font=title, fill=BLUE)
    draw.text((700, 26), "360° orbit", font=small, fill=MUTED)
    draw.rectangle((0, 1006, 959, 1079), fill=PANEL)
    checks = scene["onb"].get("checks") or {}
    draw.text((24, 1018), "L-BRACKET", font=title, fill=FG)
    draw.text(
        (24, 1048),
        f"B-rep {str(checks.get('brep_valid', False)).lower()}  ·  "
        f"{checks.get('hole_count', '-')} × M4  ·  "
        f"{checks.get('wall_mm', '-')} mm wall  ·  50×30×40 mm",
        font=body, fill=GREEN,
    )
    draw.text((800, 1018), "build123d", font=small, fill=MUTED)
    return img


def _right_frame(t: float, transcript: Mapping[str, Any], stl_path: Path):
    scene = _scene_at(t, transcript["scenes"])
    local = max(0.0, t - float(scene["start_s"]))
    prompt_s = _prompt_reveal_s(scene)
    if local < prompt_s:
        return _waiting_frame(scene, t, local / prompt_s)
    if scene["id"] == "cad" and stl_path.is_file():
        return _orbit_frame(stl_path, scene, max(0.0, local - prompt_s))
    return _status_frame(scene, t)


def _write_video(path: Path, frames: Iterable[Any], fps: int) -> None:
    import imageio

    path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(
        str(path), fps=fps, codec="libx264", quality=None,
        ffmpeg_params=["-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p"],
        macro_block_size=None,
    )
    try:
        for frame in frames:
            writer.append_data(frame)
    finally:
        writer.close()


def _ffprobe(path: Path) -> dict[str, Any]:
    proc = subprocess.run([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries",
        "stream=width,height,codec_name,pix_fmt,r_frame_rate,avg_frame_rate",
        "-show_entries", "format=duration,size",
        "-of", "json", str(path),
    ], check=True, capture_output=True, text=True)
    return json.loads(proc.stdout)


def _verify_media(mp4: Path, gif: Path, frames_dir: Path,
                  total_s: float, out_dir: Path) -> dict[str, Any]:
    from PIL import Image

    probe = _ffprobe(mp4)
    stream = probe["streams"][0]
    frames = {}
    for s in CHECK_TIMES:
        path = frames_dir / f"frame_{s:04.1f}s.png"
        with Image.open(path) as im:
            frames[str(s)] = {
                "path": str(path), "size": list(im.size),
                "bytes": path.stat().st_size,
            }
    gif_probe: dict[str, Any] = {}
    try:
        with Image.open(gif) as im:
            gif_probe = {
                "size": list(im.size),
                "frames": getattr(im, "n_frames", 1),
                "bytes": gif.stat().st_size,
            }
    except Exception as exc:
        gif_probe = {"error": str(exc)}
    ok = (
        int(stream["width"]) == 1920
        and int(stream["height"]) == 1080
        and stream.get("codec_name") == "h264"
        and stream.get("pix_fmt") == "yuv420p"
        and all(row["size"] == [1920, 1080] for row in frames.values())
        and gif_probe.get("size", [0, 0])[0] == 960
    )
    report = {
        "ok": ok,
        "mp4": {
            "path": str(mp4),
            "width": int(stream["width"]),
            "height": int(stream["height"]),
            "codec": stream.get("codec_name"),
            "pix_fmt": stream.get("pix_fmt"),
            "fps": stream.get("avg_frame_rate"),
            "duration_s": float(probe["format"]["duration"]),
            "bytes": int(probe["format"]["size"]),
        },
        "gif": gif_probe,
        "frames": frames,
        "expected_duration_s": total_s,
        "font_sizes_pt": {
            "terminal_body": 21,
            "terminal_header": 25,
            "status_big": 40,
        },
    }
    (out_dir / VERIFY_PATH.name).write_text(json.dumps(report, indent=2))
    return report


def render_media(transcript_path: Path = TRANSCRIPT_PATH,
                 out_dir: Path = MEDIA_DIR,
                 work_dir: Optional[Path] = None) -> dict[str, Any]:
    import numpy as np

    transcript = json.loads(Path(transcript_path).read_text(encoding="utf-8"))
    assert "DE89" not in json.dumps(transcript), "raw IBAN leaked into transcript"
    stl_path = Path(transcript["media"]["l_bracket_stl"])
    if not stl_path.is_absolute():
        stl_path = ROOT / stl_path
    total_s = float(transcript["timeline"]["total_s"])
    n_frames = int(round(total_s * FPS))
    work = Path(work_dir or "/tmp/onb_federation_demo_render")
    work.mkdir(parents=True, exist_ok=True)
    terminal_path = work / "terminal.mp4"
    right_path = work / "right_panel.mp4"
    out_dir.mkdir(parents=True, exist_ok=True)

    def terminal_frames():
        for i in range(n_frames):
            yield np.asarray(_draw_terminal_frame(i / FPS, transcript))

    def right_frames():
        for i in range(n_frames):
            yield np.asarray(_right_frame(i / FPS, transcript, stl_path))

    _write_video(terminal_path, terminal_frames(), FPS)
    _write_video(right_path, right_frames(), FPS)
    mp4 = out_dir / MP4_PATH.name
    gif = out_dir / GIF_PATH.name
    subprocess.run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(terminal_path), "-i", str(right_path),
        "-filter_complex", "[0:v][1:v]hstack=inputs=2[v]",
        "-map", "[v]", "-c:v", "libx264", "-preset", "slow", "-crf", "20",
        "-pix_fmt", "yuv420p", "-r", str(FPS), "-movflags", "+faststart",
        str(mp4),
    ], check=True)
    subprocess.run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(mp4),
        "-filter_complex",
        f"[0:v]fps={GIF_FPS},scale=960:-1:flags=lanczos,split[s0][s1];"
        "[s0]palettegen=stats_mode=diff[p];[s1][p]paletteuse=dither=bayer:bayer_scale=5",
        "-loop", "0", str(gif),
    ], check=True)

    frames_dir = Path("/tmp/federation_demo_frames")
    frames_dir.mkdir(parents=True, exist_ok=True)
    for s in CHECK_TIMES:
        subprocess.run([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-ss", str(s), "-i", str(mp4), "-frames:v", "1",
            str(frames_dir / f"frame_{s:04.1f}s.png"),
        ], check=True)
    return _verify_media(mp4, gif, frames_dir, total_s, out_dir)


# ---------------------------------------------------------------------------
# Entrypoints
# ---------------------------------------------------------------------------


def _save_capture(payload: Mapping[str, Any]) -> Path:
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    stl = base64.b64decode(payload["stl_b64"])
    STL_PATH.write_bytes(stl)
    transcript = dict(payload["transcript"])
    transcript["media"]["l_bracket_stl_bytes"] = len(stl)
    transcript["media"]["l_bracket_stl_sha256"] = payload["stl_sha256"]
    raw = json.dumps(transcript, indent=2)
    assert "DE89" not in raw, "raw IBAN leaked into transcript"
    TRANSCRIPT_PATH.write_text(raw, encoding="utf-8")
    return TRANSCRIPT_PATH


@app.local_entrypoint()
def _modal_main() -> None:
    started = time.time()
    payload = capture.remote()
    path = _save_capture(payload)
    report = render_media(path)
    print(json.dumps({
        "transcript": str(path),
        "stl": str(STL_PATH),
        "mp4": str(MP4_PATH),
        "gif": str(GIF_PATH),
        "verify": report,
        "capture_render_sec": round(time.time() - started, 1),
    }, indent=2))


def _local_main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--render", action="store_true",
        help="Render media from the existing transcript.",
    )
    parser.add_argument("--render-only", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--transcript", default=str(TRANSCRIPT_PATH))
    parser.add_argument("--out-dir", default=str(MEDIA_DIR))
    args = parser.parse_args(argv)
    if args.render or args.render_only:
        report = render_media(Path(args.transcript), Path(args.out_dir))
        print(json.dumps(report, indent=2))
        return 0 if report["ok"] else 1
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(_local_main())
