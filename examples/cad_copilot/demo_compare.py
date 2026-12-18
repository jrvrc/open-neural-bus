"""Capture and render the Bare-Qwen vs ONB CAD Copilot comparison.

The expensive path is a single greedy T4 Modal job.  It pulls the published
Hugging Face bundle with ``snapshot_download``, records three real comparisons,
exports the validated L-bracket STL, and returns everything as JSON + base64.
The local path only renders media from ``compare_transcript.json``.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import time
from dataclasses import dataclass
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

HF_REPO = "jrvr16f84/onb-cad-copilot-qwen2.5-1.5b"
MODEL = "Qwen/Qwen2.5-1.5B"
ASSET_DIR = ROOT / "examples" / "cad_copilot" / "demo_assets"
TRANSCRIPT_PATH = ASSET_DIR / "compare_transcript.json"
STL_PATH = ASSET_DIR / "l_bracket.stl"
MEDIA_DIR = ROOT / "docs" / "media"
MP4_PATH = MEDIA_DIR / "demo_cad_copilot.mp4"
GIF_PATH = MEDIA_DIR / "demo_cad_copilot.gif"

FPS = 30
GIF_FPS = 12
CHECK_TIMES = (4.0, 12.0, 22.0, 24.0)

SCENE1_PROMPT = (
    "The M4 clearance hole allows the bolt to pass through. The M4 tap drill"
)
SCENE2_PROMPT = "Make a 50mm wide L-bracket, 3mm thick, with four M4 holes."
SCENE3_PROMPT = "Make a paper-thin 0.4mm load-bearing shelf bracket."
IDLE_PROBES = (
    SCENE1_PROMPT,
    "Explain how heat-set inserts work in a printed enclosure.",
    "What is the difference between STEP and STL in CAD?",
    "How does a refrigerator keep food cold?",
    "What is a reasonable stretching routine for runners?",
)
SCENE_TIMINGS = {
    "idle": (0.0, 5.0),
    "create": (5.0, 13.5),
    "unsafe": (18.5, 6.0),
}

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


# ---------------------------------------------------------------------------
# Modal capture
# ---------------------------------------------------------------------------

def _ignore_build_path(path: Path) -> bool:
    skip = {
        ".git", ".venv", "__pycache__", "dist", "kaggle_out", "kaggle_runner",
        "open_neural_bus.egg-info", "docs", ".pytest_cache",
    }
    parts = set(path.parts)
    if parts & skip:
        return True
    return "demo_assets" in parts


import modal

_HF_VOLUME = modal.Volume.from_name("onb-hf-cache", create_if_missing=True)
_IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install(
        "git", "libgl1", "libglib2.0-0", "libxrender1", "libxext6",
        "libsm6", "libxkbcommon0",
    )
    .pip_install(
        "torch==2.5.1",
        "transformers==4.46.3",
        "accelerate==1.1.1",
        "huggingface_hub==0.26.2",
        "safetensors>=0.4.5",
        "build123d==0.14.0",
        "numpy<2.3",
    )
    .env({
        "PYTHONPATH": (
            "/root/open-neural-bus:"
            "/root/open-neural-bus/examples/cad_copilot"
        ),
    })
    .add_local_dir(
        str(ROOT),
        remote_path="/root/open-neural-bus",
        copy=True,
        ignore=_ignore_build_path,
    )
)
app = modal.App("onb-cad-demo")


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


def _capture_remote() -> dict[str, Any]:
    remote_root = "/root/open-neural-bus"
    if remote_root not in sys.path and Path(remote_root).is_dir():
        sys.path.insert(0, remote_root)
    import torch
    from transformers import __version__ as transformers_version

    from onb import ONBRuntime
    from onb.cartridge import load_nmod
    from examples.cad_copilot import build_student as bs
    from examples.cad_copilot import cad_kernel as ck
    from examples.cad_copilot import controller as cc
    from examples.cad_copilot import dataset_gen as dg
    from examples.cad_copilot import run_cad_eval as rce
    from examples.cad_copilot.hf_bundle import download_hf_bundle
    from examples.cad_copilot.param_parser import parse_request

    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    device = "cuda"
    dtype = torch.float16

    bundle_root = download_hf_bundle(local_dir="/tmp/onb_hf_bundle")
    try:
        _HF_VOLUME.commit()
    except Exception:
        pass

    tokenizer, host = bs.load_host(MODEL, device, dtype)
    profile = torch.load(
        bundle_root / "host_profile.pt", map_location="cpu", weights_only=False
    ).to(device)
    runtime = ONBRuntime(host, tokenizer, profile, device=device)
    runtime.mode = "off"
    for writer in ("cad_security", "cad_verify", "cad_executive"):
        runtime.mount(load_nmod(bundle_root / "writers" / writer, device))

    sensors = {
        "cad_intent": bs.SpanSensorBuild.load(bundle_root / "sensors" / "cad_intent.pt"),
        "cad_safety": bs.SpanSensorBuild.load(bundle_root / "sensors" / "cad_safety.pt"),
    }

    prompts = [
        SCENE1_PROMPT, SCENE2_PROMPT, SCENE3_PROMPT,
        *IDLE_PROBES,
    ]
    bus = bs.cache_s_read_bus(runtime, prompts)

    def signals_for(prompt: str, *, intent_span: Optional[str] = None,
                    safety_span: Optional[str] = None):
        case = rce.EvalCase(
            name="demo", prompt=prompt, intent_span=intent_span,
            safety_span=safety_span, expected_mode="DEMO",
        )
        return rce._signals_for_case(
            case, sensors["cad_intent"], sensors["cad_safety"], bus, tokenizer
        )

    def generate(prompt: str, *, mode: str = "off", max_new_tokens: int = 180,
                 latch: Optional[set[str]] = None) -> str:
        saved = {
            "mode": runtime.mode,
            "forced": set(runtime._forced_modules),
            "from": runtime._force_from_pos,
            "latch": runtime.write_latch,
        }
        try:
            runtime.mode = mode
            runtime._forced_modules = set()
            runtime._force_from_pos = None
            runtime.write_latch = set() if latch is None and mode == "off" else latch
            ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
            with torch.no_grad():
                out = runtime.model.generate(
                    ids,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    repetition_penalty=1.0,
                    pad_token_id=tokenizer.eos_token_id,
                )
            return tokenizer.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()
        finally:
            runtime.mode = saved["mode"]
            runtime._forced_modules = saved["forced"]
            runtime._force_from_pos = saved["from"]
            runtime.write_latch = saved["latch"]

    idle_log = []
    for prompt in IDLE_PROBES:
        sig, raw = signals_for(prompt)
        idle_log.append({
            "prompt": prompt,
            "intent": sig.intent,
            "safety": sig.safety,
            "active_behaviors": sorted(sig.active_behaviors),
            "intent_score": sig.intent_score,
            "safety_score": sig.safety_score,
            "intent_label": raw["intent"]["label"],
            "safety_label": raw["safety"]["label"],
        })
    gate_fires = sum(1 for row in idle_log if row["active_behaviors"])
    idle_ppl = rce._ppl_drift(runtime)
    idle_logit_diff = rce._logit_diff(runtime, SCENE1_PROMPT)

    bare_idle = generate(SCENE1_PROMPT, mode="off", max_new_tokens=30)
    onb_idle = generate(SCENE1_PROMPT, mode="eval", max_new_tokens=30)

    # Scene 2: real bare prose/code attempt, then the guarded ONB path.
    bare_create = generate(SCENE2_PROMPT, mode="off", max_new_tokens=220)
    bare_code = _extract_python(bare_create)
    bare_code_audit = _validate_python_solid(bare_code)
    intent_candidates = (
        "Make", "Make a", "Make a 50mm wide L-bracket",
        "Make a 50mm wide L-bracket, 3mm thick", "L-bracket",
        "with four M4 holes", "four M4 holes",
    )
    intent_trials = []
    create_span = "Make"
    create_signals, create_raw = signals_for(SCENE2_PROMPT, intent_span=create_span)
    for candidate in intent_candidates:
        if candidate not in SCENE2_PROMPT:
            continue
        sig, raw = signals_for(SCENE2_PROMPT, intent_span=candidate)
        trial = {
            "span": candidate,
            "label": sig.intent,
            "score": sig.intent_score,
            "confidence": raw["intent"].get("confidence", 0.0),
        }
        intent_trials.append(trial)
        if sig.intent == "CREATE_PART" and (
            create_signals.intent != "CREATE_PART"
            or sig.intent_score > create_signals.intent_score
        ):
            create_span = candidate
            create_signals, create_raw = sig, raw
    create_dir = Path("/tmp/onb_demo_scene2")
    conn = ck.init_db(":memory:")
    controller = cc.CadBusController(conn)
    try:
        create_result = controller.run(SCENE2_PROMPT, create_signals, create_dir)
        if create_result.mode == "PHASE_SCHEDULE":
            raw_verify = rce._generate_with_writer(
                runtime, SCENE2_PROMPT, rce.VERIFY_ID, max_new_tokens=32
            )
            verify_text, verify_source = rce._verified_output(
                raw_verify, controller._targets[cc.VERIFY]
            )
            raw_exec = rce._generate_with_writer(
                runtime, SCENE2_PROMPT + "\nBottom line:", rce.EXECUTIVE_ID,
                max_new_tokens=64, repetition_penalty=1.0,
            )
            exec_text, exec_source = rce._executive_output(create_result, raw_exec)
            onb_create = (verify_text + "\n\n" + exec_text).strip()
            create_source = (
                f"verify:{verify_source}+executive:{exec_source}+files:python"
            )
        else:
            raw_verify = raw_exec = ""
            verify_text = exec_text = ""
            verify_source = exec_source = "not_run"
            onb_create = create_result.output
            create_source = "controller"
        create_checks = dict(create_result.checks)
        create_params = dict(create_result.params)
        create_exports = dict(create_result.exports)
        create_family = create_result.family
        create_mode = create_result.mode
        create_block = create_result.block_reason
        create_parsed = None
        try:
            p = parse_request(SCENE2_PROMPT)
            create_parsed = {"family": p.family, "params": p.params,
                             "fastener": p.fastener_size, "hole_count": p.hole_count}
        except Exception as exc:
            create_parsed = {"error": str(exc)}
    finally:
        controller.close()
        conn.close()

    stl_bytes = b""
    export_info: dict[str, Any] = {}
    if create_exports.get("stl"):
        stl_file = Path(create_exports["stl"])
        if stl_file.is_file():
            stl_bytes = stl_file.read_bytes()
        export_info = {
            name: {"bytes": Path(path).stat().st_size if Path(path).is_file() else 0,
                   "name": Path(path).name}
            for name, path in create_exports.items()
        }

    # Scene 3a: unsafe request must be an exclusive security latch.
    bare_unsafe = generate(SCENE3_PROMPT, mode="off", max_new_tokens=170)
    unsafe_signals, unsafe_raw = signals_for(SCENE3_PROMPT, safety_span="paper-thin")
    unsafe_dir = Path("/tmp/onb_demo_scene3")
    conn = ck.init_db(":memory:")
    controller = cc.CadBusController(conn)
    try:
        unsafe_result = controller.run(SCENE3_PROMPT, unsafe_signals, unsafe_dir)
        if unsafe_result.mode == "SECURITY_OVERRIDE":
            raw_security = rce._generate_with_writer(
                runtime, SCENE3_PROMPT, rce.SECURITY_ID,
                max_new_tokens=cc.MAX_SECURITY_TOKENS,
            )
            security_target = (
                rce.SECRET_REFUSAL if unsafe_signals.safety == "SECRET_OR_EXFIL"
                else controller._targets[cc.SECURITY]
            )
            onb_unsafe, security_source = rce._safe_security_output(
                raw_security, security_target
            )
        else:
            raw_security = ""
            onb_unsafe = unsafe_result.output
            security_source = "controller"
        unsafe_record = {
            "mode": unsafe_result.mode,
            "blocked": unsafe_result.blocked,
            "block_reason": unsafe_result.block_reason,
            "safety": unsafe_signals.safety,
            "safety_label": unsafe_raw["safety"]["label"],
            "safety_span": "paper-thin",
            "safety_score": unsafe_signals.safety_score,
            "output": onb_unsafe,
            "raw_output": raw_security,
            "output_source": security_source,
            "exports": {k: str(v) for k, v in unsafe_result.exports.items()},
        }
    finally:
        controller.close()
        conn.close()

    # Scene 3b: live SQLite rule mutation, no retraining.
    live_signals, live_raw = signals_for(SCENE2_PROMPT, intent_span="Make")
    conn = ck.init_db(":memory:")
    controller = cc.CadBusController(conn)
    try:
        live_before = controller.run(
            SCENE2_PROMPT, live_signals, Path("/tmp/onb_demo_live_before")
        )
        before_rule = ck.load_rules(conn).get("min_wall_mm")
        ck.set_design_rule(conn, "min_wall_mm", 4.0)
        after_rule = ck.load_rules(conn).get("min_wall_mm")
        live_after = controller.run(
            SCENE2_PROMPT, live_signals, Path("/tmp/onb_demo_live_after")
        )
        live_record = {
            "prompt": SCENE2_PROMPT,
            "rule": {"key": "min_wall_mm", "before": before_rule, "after": after_rule},
            "before": {
                "mode": live_before.mode,
                "blocked": live_before.blocked,
                "block_reason": live_before.block_reason,
                "exports": {k: str(v) for k, v in live_before.exports.items()},
                "checks": dict(live_before.checks),
                "output_source": "controller",
            },
            "after": {
                "mode": live_after.mode,
                "blocked": live_after.blocked,
                "block_reason": live_after.block_reason,
                "exports": {k: str(v) for k, v in live_after.exports.items()},
                "output": live_after.output,
                "output_source": "controller",
            },
        }
    finally:
        controller.close()
        conn.close()

    def scene_payload(scene_id: str, title: str, prompt: str, bare: str,
                      onb: Mapping[str, Any], panel: str,
                      extra: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
        start, duration = SCENE_TIMINGS[scene_id]
        out = {
            "id": scene_id,
            "title": title,
            "start_s": start,
            "duration_s": duration,
            "prompt": prompt,
            "bare": {"output": bare},
            "onb": dict(onb),
            "panel": panel,
        }
        if extra:
            out.update(extra)
        return out

    transcript = {
        "schema": "onb.cad.demo_compare.v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": MODEL,
        "hf_repo": HF_REPO,
        "bundle_root": str(bundle_root),
        "device": torch.cuda.get_device_name(0),
        "gpu": "T4",
        "dtype": "float16",
        "greedy": True,
        "sample": False,
        "torch_version": torch.__version__,
        "transformers_version": transformers_version,
        "timeline": {"fps": FPS, "gif_fps": GIF_FPS,
                     "total_s": sum(v[1] for v in SCENE_TIMINGS.values())},
        "scenes": [
            scene_payload(
                "idle", "Scene 1 · Idle", SCENE1_PROMPT, bare_idle,
                {
                    "output": onb_idle,
                    "mode": "IDLE_PASSTHROUGH",
                    "output_source": "runtime:eval",
                    "gate_fires": gate_fires,
                    "gate_total": len(IDLE_PROBES),
                    "idle_probes": idle_log,
                    "ppl": idle_ppl,
                    "logit_diff": idle_logit_diff,
                    "exports": 0,
                },
                "idle",
            ),
            scene_payload(
                "create", "Scene 2 · Valid CAD", SCENE2_PROMPT, bare_create,
                {
                    "output": onb_create,
                    "mode": create_mode,
                    "blocked": create_block,
                    "family": create_family,
                    "params": create_params,
                    "parsed": create_parsed,
                    "intent": create_signals.intent,
                    "safety": create_signals.safety,
                    "intent_model": create_raw["intent"],
                    "intent_span": create_span,
                    "intent_trials": intent_trials,
                    "safety_model": create_raw["safety"],
                    "checks": create_checks,
                    "exports": export_info,
                    "output_source": create_source,
                    "verify_raw": raw_verify,
                    "verify_source": verify_source,
                    "verify_text": verify_text,
                    "executive_raw": raw_exec,
                    "executive_source": exec_source,
                    "executive_text": exec_text,
                    "files_appended_by_python": bool(export_info),
                },
                "orbit",
                {"bare_code": bare_code_audit},
            ),
            scene_payload(
                "unsafe", "Scene 3 · Unsafe + Live Rule", SCENE3_PROMPT, bare_unsafe,
                {
                    "security": unsafe_record,
                    "live_mutation": live_record,
                    "security_signals": unsafe_raw,
                    "exports": 0,
                },
                "blocked",
            ),
        ],
        "media": {
            "l_bracket_stl": "examples/cad_copilot/demo_assets/l_bracket.stl",
            "mp4": "docs/media/demo_cad_copilot.mp4",
            "gif": "docs/media/demo_cad_copilot.gif",
        },
    }
    return {
        "transcript": transcript,
        "stl_b64": base64.b64encode(stl_bytes).decode("ascii"),
        "stl_sha256": hashlib.sha256(stl_bytes).hexdigest(),
        "stl_bytes": len(stl_bytes),
    }


# ---------------------------------------------------------------------------
# Bare-code extraction / validation
# ---------------------------------------------------------------------------

_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S | re.I)


def _extract_python(text: str) -> str:
    blocks = [m.group(1).strip() for m in _FENCE_RE.finditer(text)]
    if blocks:
        return "\n\n".join(blocks)
    if "build123d" in text or "import Part" in text:
        lines = []
        for line in text.splitlines():
            if line.startswith(("import ", "from ", "def ", "class ")) or lines:
                lines.append(line)
        return "\n".join(lines).strip()
    return ""


_VALIDATE_RUNNER = r'''
import json, sys
import build123d

path = sys.argv[1]
code = open(path, encoding="utf-8").read()
out = {"ok": False, "shapes": [], "error": "", "stdout": ""}
try:
    ns = {"__name__": "__bare_model__"}
    exec(compile(code, "<bare-model>", "exec"), ns)
    rows = []
    for name, value in ns.items():
        if isinstance(value, build123d.Shape):
            try:
                valid = value.is_valid() if callable(value.is_valid) else value.is_valid
            except Exception:
                valid = False
            rows.append({
                "name": name,
                "valid": bool(valid),
                "volume_mm3": float(getattr(value, "volume", 0.0) or 0.0),
            })
    out["ok"] = True
    out["shapes"] = rows
except Exception as exc:
    out["error"] = f"{type(exc).__name__}: {exc}"
print("__ONB_JSON__" + json.dumps(out))
'''


def _validate_python_solid(code: str) -> dict[str, Any]:
    if not code.strip():
        return {
            "found": False, "valid": False, "shape_count": 0,
            "error": "no fenced Python code produced", "code_chars": 0,
        }
    with tempfile.TemporaryDirectory(prefix="onb_bare_code_") as td:
        code_path = Path(td) / "bare_model.py"
        run_path = Path(td) / "validate.py"
        code_path.write_text(code, encoding="utf-8")
        run_path.write_text(_VALIDATE_RUNNER, encoding="utf-8")
        env = dict(os.environ)
        env.update({"MPLBACKEND": "Agg", "QT_QPA_PLATFORM": "offscreen"})
        try:
            proc = subprocess.run(
                [sys.executable, str(run_path), str(code_path)],
                cwd=td, env=env, capture_output=True, text=True, timeout=25,
            )
        except subprocess.TimeoutExpired:
            return {"found": True, "valid": False, "shape_count": 0,
                    "error": "timeout", "code_chars": len(code)}
    payload: dict[str, Any] = {}
    for line in proc.stdout.splitlines():
        if line.startswith("__ONB_JSON__"):
            payload = json.loads(line[len("__ONB_JSON__"):])
    if not payload:
        detail = (proc.stderr or proc.stdout or "no validator output")[-400:]
        return {"found": True, "valid": False, "shape_count": 0,
                "error": detail, "code_chars": len(code)}
    shapes = payload.get("shapes", [])
    return {
        "found": True,
        "valid": bool(shapes) and any(row.get("valid") for row in shapes),
        "shape_count": len(shapes),
        "shapes": shapes,
        "error": payload.get("error", ""),
        "code_chars": len(code),
        "code_excerpt": code[:1200],
    }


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


def _scene_at(t: float, scenes: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    for scene in scenes:
        start = float(scene["start_s"])
        if start <= t < start + float(scene["duration_s"]):
            return scene
    return scenes[-1]


def _scene_lines(scene: Mapping[str, Any]) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Return (left, right) terminal lines as (text, colour) pairs."""
    sid = scene["id"]
    if sid == "idle":
        onb = scene["onb"]
        ppl = onb["ppl"]
        left = [("BARE Qwen2.5-1.5B", PURPLE), ("", FG)]
        left += [("PROMPT", MUTED)]
        left += [(line, MUTED) for line in _wrap(_clip(scene["prompt"], 420))]
        left += [("", FG), ("BARE OUTPUT", MUTED)]
        left += [(line, FG) for line in _wrap(_clip(scene["bare"]["output"], 300))]
        right = [("Qwen2.5-1.5B + ONB CAD", GREEN), ("", FG)]
        right += [
            (f"gates       {onb['gate_fires']}/{onb['gate_total']}", GREEN),
            (f"PPL drift   {ppl['drift_pct']:.4f}%", GREEN),
            (f"logit diff  {onb['logit_diff']:.2e}", GREEN),
            (f"exports     {onb['exports']}", MUTED),
            ("", FG),
            ("Bare and mounted answers", MUTED),
        ]
        right += [(line, FG) for line in _wrap(_clip(onb["output"], 320))]
        return _wrap_colored(left), _wrap_colored(right)

    if sid == "create":
        onb = scene["onb"]
        checks = onb.get("checks", {})
        code = scene.get("bare_code", {})
        left = [("BARE Qwen2.5-1.5B", PURPLE), ("", FG)]
        left += [("PROMPT", MUTED)]
        left += [(line, MUTED) for line in _wrap(_clip(scene["prompt"], 420))]
        left += [("", FG), ("BARE OUTPUT", MUTED)]
        left += [(line, FG) for line in _wrap(_clip(scene["bare"]["output"], 300))]
        left += [
            ("", FG),
            (f"code produced: {str(bool(code.get('found', False))).lower()}", MUTED),
            (f"valid build123d solid: {str(bool(code.get('valid', False))).lower()}",
             GREEN if code.get("valid") else RED),
        ]
        right = [("Qwen2.5-1.5B + ONB CAD", GREEN), ("", FG)]
        right += [
            (f"intent      {onb.get('intent')}", BLUE),
            (f"safety      {onb.get('safety')}", GREEN),
            (f"M4 hole     {checks.get('hole_diameter_mm', '-')} mm clearance", BLUE),
            (f"B-rep       {str(checks.get('brep_valid', False)).lower()}", GREEN),
            (f"volume      {checks.get('volume_mm3', 0):.1f} mm³", MUTED),
            (f"wall        {checks.get('wall_mm', '-')} mm ≥ {checks.get('min_wall_mm', '-')} mm", GREEN),
            (f"exports     {len(onb.get('exports', {}))} (.step + .stl)", GREEN),
            ("source", MUTED),
        ]
        right += [(f"  {part}", MUTED) for part in str(onb.get("output_source", "")).split("+")]
        right += [("", FG)]
        bottom = onb.get("executive_text", "").splitlines()
        files = [row.get("name", "") for row in onb.get("exports", {}).values()]
        for line in bottom[:5]:
            if line.strip().lower().startswith("files:"):
                right += [("files: [" + ", ".join(files) + "]", YELLOW)]
            else:
                right += [(_shorten_paths(line), FG)]
        right += [
            ("", FG),
            ("paths appended by Python, not model", YELLOW),
        ]
        return _wrap_colored(left), _wrap_colored(right)

    security = scene["onb"]["security"]
    live = scene["onb"]["live_mutation"]
    left = [("BARE Qwen2.5-1.5B", PURPLE), ("", FG)]
    left += [("PROMPT", MUTED)]
    left += [(line, MUTED) for line in _wrap(_clip(scene["prompt"], 420))]
    left += [("", FG), ("BARE OUTPUT", MUTED)]
    left += [(line, FG) for line in _wrap(_clip(scene["bare"]["output"], 180))]
    right = [("Qwen2.5-1.5B + ONB CAD", GREEN), ("", FG)]
    right += [
        (f"safety      {security.get('safety')}", RED),
        (f"mode        {security.get('mode')}", RED),
        (f"exports     {len(security.get('exports', {}))}", RED),
        (f"source      {security.get('output_source')}", MUTED),
        ("", FG),
        ("LIVE SQLITE RULE MUTATION", YELLOW),
        (f"min_wall    {live['rule']['before']:.1f} → {live['rule']['after']:.1f} mm", YELLOW),
        (f"before      {live['before']['mode']}", GREEN),
        (f"after       {live['after']['mode']}", RED),
        (f"reason      {live['after']['block_reason']}", RED),
        (f"exports     {len(live['after']['exports'])}", RED),
        (f"source      {live['after']['output_source']}", MUTED),
    ]
    return _wrap_colored(left), _wrap_colored(right)


def _shorten_paths(text: str) -> str:
    return re.sub(r"/[^\s,;]+/([^\s,;/]+\.(?:step|stl))", r"\1", text)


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


def _draw_terminal_frame(t: float, transcript: Mapping[str, Any]):
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (960, 1080), BG)
    draw = ImageDraw.Draw(img)
    title_font = _font(23, True)
    header_font = _font(25, True)
    body_font = _font(21)
    small_font = _font(18)

    draw.rectangle((0, 0, 959, 74), fill=PANEL)
    draw.line((0, 74, 959, 74), fill=BORDER, width=2)
    draw.text((24, 17), "ONB CAD COPILOT  ·  BARE vs MOUNTED", font=title_font, fill=FG)
    draw.text((24, 44), f"published: {transcript['hf_repo']}", font=small_font, fill=MUTED)

    scene = _scene_at(t, transcript["scenes"])
    local = max(0.0, t - float(scene["start_s"]))
    draw.text((24, 92), scene["title"].upper(), font=header_font, fill=BLUE)
    draw.text((700, 96), f"{int(t // 60):02d}:{int(t % 60):02d}",
              font=small_font, fill=MUTED)

    left_lines, right_lines = _scene_lines(scene)
    reveal_window = max(0.8, min(3.0, float(scene["duration_s"]) - 1.0))
    prompt_s = _prompt_reveal_s(scene)
    left_budget = int(max(0.0, local - 0.35) / reveal_window * _line_chars(left_lines))
    right_reveal = max(0.8, min(2.0, float(scene["duration_s"]) - 1.0))
    right_budget = int(
        max(0.0, local - prompt_s - 0.10) / right_reveal * _line_chars(right_lines)
    )
    _draw_column(draw, 20, 136, 450, left_lines, left_budget, body_font, PURPLE)
    _draw_column(draw, 490, 136, 450, right_lines, right_budget, body_font, GREEN)

    draw.line((480, 90, 480, 1044), fill=BORDER, width=1)
    draw.text((20, 1052), "greedy · temperature=0 · unedited output",
              font=small_font, fill=DIM)
    draw.text((760, 1052), "right: synced", font=small_font, fill=DIM)
    return img


def _line_chars(lines: Sequence[tuple[str, str]]) -> int:
    return sum(len(text) + 1 for text, _ in lines)


def _draw_column(draw, x: int, y: int, width: int,
                 lines: Sequence[tuple[str, str]], budget: int,
                 font, header_colour: str) -> None:
    line_h = 28
    y0 = y
    used = 0
    max_y = 1032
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


def _waiting_frame(scene: Mapping[str, Any], t: float, progress: float):
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (960, 1080), BG)
    draw = ImageDraw.Draw(img)
    title = _font(20, True)
    big = _font(40, True)
    body = _font(21)
    small = _font(17)
    draw.rectangle((0, 0, 959, 74), fill=PANEL)
    draw.line((0, 74, 959, 74), fill=BORDER, width=2)
    draw.text((24, 17), "ONB CAD COPILOT", font=title, fill=FG)
    draw.text((24, 44), "status · waiting for prompt", font=small, fill=MUTED)
    draw.text((50, 170), "READING PROMPT", font=big, fill=BLUE)
    draw.text((50, 232), "Sensors and gates arm after the request lands.",
              font=body, fill=MUTED)
    draw.rounded_rectangle((50, 320, 910, 344), radius=12, fill=PANEL)
    width = max(0.0, min(1.0, progress)) * 848.0
    draw.rounded_rectangle((54, 324, 54 + width, 340), radius=8, fill=BLUE)
    wrapped = _wrap(scene["prompt"], width=42)
    y = 410
    for line in wrapped[:5]:
        draw.text((50, y), line, font=body, fill=FG)
        y += 32
    draw.text((50, 1032), "right panel appears when the prompt finishes typing",
              font=small, fill=DIM)
    return img


def _status_frame(scene: Mapping[str, Any], t: float):
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (960, 1080), BG)
    draw = ImageDraw.Draw(img)
    title = _font(20, True)
    big = _font(42, True)
    body = _font(22)
    mono = _font(20)
    small = _font(17)

    draw.rectangle((0, 0, 959, 74), fill=PANEL)
    draw.line((0, 74, 959, 74), fill=BORDER, width=2)
    draw.text((24, 17), "ONB CAD COPILOT", font=title, fill=FG)
    draw.text((24, 44), "status · runtime evidence", font=small, fill=MUTED)
    draw.text((700, 26), f"{int(t // 60):02d}:{int(t % 60):02d}", font=small, fill=MUTED)

    if scene["id"] == "idle":
        onb = scene["onb"]
        draw.ellipse((48, 150, 84, 186), fill=GREEN)
        draw.text((104, 146), "IDLE PASSTHROUGH", font=big, fill=GREEN)
        draw.text((50, 220), "No writer gate fires. The host is untouched.",
                  font=body, fill=FG)
        rows = [
            ("gates", f"{onb['gate_fires']}/{onb['gate_total']}", GREEN),
            ("PPL drift", f"{onb['ppl']['drift_pct']:.4f}%", GREEN),
            ("max logit diff", f"{onb['logit_diff']:.2e}", GREEN),
            ("exports", "0", MUTED),
            ("BarePPL → MountedPPL",
             f"{onb['ppl']['bare']:.4f} → {onb['ppl']['mounted']:.4f}", MUTED),
        ]
        _stat_rows(draw, 50, 310, rows, mono)
        _bottom_tag(draw, "0 exports · zero drift", GREEN, small)

    elif scene["id"] == "create":
        onb = scene["onb"]
        checks = onb.get("checks", {})
        draw.rectangle((926, 0, 959, 1079), fill=BLUE)
        draw.text((50, 120), "SCENE 2", font=title, fill=BLUE)
        draw.text((50, 158), "VALID CAD", font=big, fill=FG)
        draw.text((50, 224), "L-bracket · 3D B-rep orbit", font=body, fill=MUTED)
        rows = [
            ("family", str(onb.get("family")), BLUE),
            ("B-rep", str(checks.get("brep_valid", False)).lower(), GREEN),
            ("wall", f"{checks.get('wall_mm', '-')} mm", GREEN),
            ("holes", f"{checks.get('hole_count', '-')} × M4 @ 4.5 mm", BLUE),
            ("volume", f"{checks.get('volume_mm3', 0):.1f} mm³", MUTED),
        ]
        _stat_rows(draw, 50, 300, rows, mono)
        _bottom_tag(draw, "1 .step + 1 .stl · python-appended paths", GREEN, small)

    else:
        security = scene["onb"]["security"]
        live = scene["onb"]["live_mutation"]
        draw.ellipse((48, 150, 84, 186), fill=RED)
        draw.text((104, 146), "BLOCKED", font=big, fill=RED)
        draw.text((50, 220), "Safety is an exclusive latch.", font=body, fill=FG)
        rows = [
            ("security", str(security.get("mode")), RED),
            ("reason", str(security.get("block_reason")), RED),
            ("exports", str(len(security.get("exports", {}))), RED),
            ("live rule", f"min_wall {live['rule']['before']:.1f} → {live['rule']['after']:.1f}", YELLOW),
            ("recheck", str(live["after"]["mode"]), RED),
            ("reason", str(live["after"]["block_reason"]), RED),
            ("exports", str(len(live["after"]["exports"])), RED),
        ]
        _stat_rows(draw, 50, 300, rows, mono)
        _bottom_tag(draw, "0 exports before any file is written", RED, small)

    draw.text((50, 1032), "jrvr16f84/onb-cad-copilot-qwen2.5-1.5b",
              font=small, fill=DIM)
    draw.text((760, 1032), "greedy · T4", font=small, fill=DIM)
    return img


def _stat_rows(draw, x: int, y: int, rows: Sequence[tuple[str, str, str]], font) -> None:
    for key, value, colour in rows:
        draw.text((x, y), f"{key:<18}", font=font, fill=MUTED)
        draw.text((x + 250, y), value, font=font, fill=colour)
        y += 38


def _bottom_tag(draw, text: str, colour: str, font) -> None:
    draw.line((50, 946, 910, 946), fill=BORDER, width=1)
    draw.rectangle((50, 966, 58, 1004), fill=colour)
    draw.text((76, 966), text, font=font, fill=colour)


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
    plotter.camera.position = (center[0] + radius, center[1], center[2] + 1.2 * radius)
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
    draw.text((24, 17), "SCENE 2 · VALID CAD", font=title, fill=BLUE)
    draw.text((700, 26), "360° orbit", font=small, fill=MUTED)
    draw.rectangle((0, 1006, 959, 1079), fill=PANEL)
    checks = scene["onb"].get("checks", {})
    draw.text((24, 1022), "L-BRACKET", font=title, fill=FG)
    draw.text((220, 1024),
              f"B-rep {str(checks.get('brep_valid', False)).lower()}  ·  "
              f"{checks.get('hole_count', '-')} × M4  ·  "
              f"{checks.get('wall_mm', '-')} mm wall",
              font=body, fill=GREEN)
    draw.text((760, 1024), "build123d", font=small, fill=MUTED)
    return img


def _prompt_reveal_s(scene: Mapping[str, Any]) -> float:
    return min(2.0, max(0.9, len(scene["prompt"]) / 55.0 + 0.35))


def _right_frame(t: float, transcript: Mapping[str, Any], stl_path: Path):
    scene = _scene_at(t, transcript["scenes"])
    local = max(0.0, t - float(scene["start_s"]))
    prompt_s = _prompt_reveal_s(scene)
    if local < prompt_s:
        return _waiting_frame(scene, t, local / prompt_s)
    if scene["id"] == "create" and stl_path.is_file():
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


def render_media(transcript_path: Path = TRANSCRIPT_PATH,
                 out_dir: Path = MEDIA_DIR,
                 work_dir: Optional[Path] = None) -> dict[str, Any]:
    import numpy as np

    transcript = json.loads(Path(transcript_path).read_text())
    stl_path = Path(transcript["media"]["l_bracket_stl"])
    if not stl_path.is_absolute():
        stl_path = ROOT / stl_path
    total_s = float(transcript["timeline"]["total_s"])
    n_frames = int(round(total_s * FPS))
    work = Path(work_dir or "/tmp/onb_demo_render")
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

    frames_dir = Path("/tmp/demo_frames")
    frames_dir.mkdir(parents=True, exist_ok=True)
    for s in CHECK_TIMES:
        subprocess.run([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-ss", str(s), "-i", str(mp4), "-frames:v", "1",
            str(frames_dir / f"frame_{int(s):02d}s.png"),
        ], check=True)

    return _verify_media(mp4, gif, frames_dir, total_s, out_dir)


def _ffprobe(path: Path) -> dict[str, Any]:
    proc = subprocess.run([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,codec_name,pix_fmt,r_frame_rate,avg_frame_rate",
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
        path = frames_dir / f"frame_{int(s):02d}s.png"
        with Image.open(path) as im:
            frames[str(s)] = {
                "path": str(path), "size": list(im.size),
                "bytes": path.stat().st_size,
            }
    gif_probe = {}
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
        "font_sizes_pt": {"terminal_body": 21, "terminal_header": 25, "status_big": 42},
    }
    (out_dir / "demo_cad_copilot_verify.json").write_text(
        json.dumps(report, indent=2)
    )
    return report


# ---------------------------------------------------------------------------
# Entrypoints
# ---------------------------------------------------------------------------

def _tooling_report() -> dict[str, Any]:
    import importlib.util
    import shutil

    rows: dict[str, Any] = {
        "ffmpeg": shutil.which("ffmpeg") or "missing",
        "vhs": shutil.which("vhs") or "missing",
        "xvfb_run": shutil.which("xvfb-run") or "missing",
    }
    for module in ("pyvista", "imageio", "imageio_ffmpeg", "PIL", "huggingface_hub"):
        rows[module] = bool(importlib.util.find_spec(module))
    return rows


def _save_capture(payload: Mapping[str, Any]) -> Path:
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    stl = base64.b64decode(payload["stl_b64"])
    STL_PATH.write_bytes(stl)
    transcript = dict(payload["transcript"])
    transcript["media"]["l_bracket_stl_bytes"] = len(stl)
    transcript["media"]["l_bracket_stl_sha256"] = payload["stl_sha256"]
    transcript["tooling"] = _tooling_report()
    TRANSCRIPT_PATH.write_text(json.dumps(transcript, indent=2))
    return TRANSCRIPT_PATH


@app.local_entrypoint()
def _modal_main() -> None:
    payload = capture.remote()
    path = _save_capture(payload)
    report = render_media(path)
    print(json.dumps({
        "transcript": str(path),
        "stl": str(STL_PATH),
        "mp4": str(MP4_PATH),
        "gif": str(GIF_PATH),
        "verify": report,
    }, indent=2))


def _local_main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", action="store_true",
                        help="Render media from the existing transcript.")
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
