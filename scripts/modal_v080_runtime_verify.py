#!/usr/bin/env python3
"""Consolidated budgeted Modal T4 runtime verification for v0.8.0.

Loads ``Qwen/Qwen2.5-1.5B-Instruct`` once on one T4 and runs
``scripts/verify_v080_runtime.py`` (batched sensors, shared prefill KV,
constrained JSON, unmerged LoRA smoke adapter, fp16 cold/warm-prefix fairness).
The optional ``xgrammar`` (or ``outlines`` fallback) package is installed only
in this Modal image, never as a base dependency.

Usage:
    .venv/bin/python -m modal run scripts/modal_v080_runtime_verify.py
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
PINNED_LOCAL = Path("/tmp/opencode/pinned_v071")
OUT_DIR = Path("/out/v080_runtime_verify")
REPORT_LOCAL = (
    REPO_ROOT / "examples" / "semantic_audit" / "v080_t4_runtime_verify.json"
)

_HF_VOLUME = modal.Volume.from_name("onb-hf-cache", create_if_missing=True)
_OUT_VOLUME = modal.Volume.from_name("onb-moe-out", create_if_missing=True)


def _ignore_build_path(path: Path) -> bool:
    skip = {
        ".git", ".venv", "__pycache__", "dist", "kaggle_out", "kaggle_runner",
        "open_neural_bus.egg-info", ".pytest_cache", "demo_assets", "spaces",
    }
    return bool(set(path.parts) & skip)


_IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install(
        "torch==2.5.1",
        "transformers==4.46.3",
        "accelerate==1.1.1",
        "huggingface_hub==0.26.2",
        "safetensors>=0.4.5",
        "numpy<2.3",
        "pyyaml>=6.0",
    )
    .env({"PYTHONPATH": "/root/open-neural-bus"})
    .add_local_dir(
        str(REPO_ROOT),
        remote_path="/root/open-neural-bus",
        copy=True,
        ignore=_ignore_build_path,
    )
    .add_local_dir(
        str(PINNED_LOCAL),
        remote_path="/root/pinned_v071",
        copy=True,
    )
    .run_commands("pip install --no-deps -e /root/open-neural-bus")
    .run_commands(
        "python -m pip install --no-cache-dir 'xgrammar>=0.1.10' "
        "|| python -m pip install --no-cache-dir 'outlines>=0.1.11'"
    )
)

app = modal.App("onb-v080-runtime-verify")


@app.function(
    image=_IMAGE,
    gpu="T4",
    cpu=4,
    memory=12288,
    timeout=1200,
    volumes={
        "/root/.cache/huggingface": _HF_VOLUME,
        "/out": _OUT_VOLUME,
    },
)
def run_verify() -> dict:
    started = time.time()
    out = Path("/tmp/v080_t4_runtime_verify.json")
    proc = subprocess.run(
        [
            "python",
            "scripts/verify_v080_runtime.py",
            "--model", MODEL,
            "--device", "cuda",
            "--pinned-root", "/root/pinned_v071",
            "--tool-report",
            "/root/open-neural-bus/examples/semantic_audit/tool_prompt_scaling_v080.json",
            "--out", str(out),
        ],
        check=False,
        cwd="/root/open-neural-bus",
    )
    if not out.is_file():
        raise RuntimeError(
            f"verification script failed with returncode {proc.returncode} and wrote no report"
        )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(out, OUT_DIR / "v080_t4_runtime_verify.json")
    try:
        _OUT_VOLUME.commit()
    except Exception:
        pass
    report = json.loads(out.read_text(encoding="utf-8"))
    return {
        "elapsed_sec": round(time.time() - started, 2),
        "subprocess_returncode": int(proc.returncode),
        "report": report,
    }


@app.local_entrypoint()
def main() -> None:
    result = run_verify.remote()
    REPORT_LOCAL.parent.mkdir(parents=True, exist_ok=True)
    REPORT_LOCAL.write_text(
        json.dumps(result["report"], indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "elapsed_sec": result["elapsed_sec"],
        "report": str(REPORT_LOCAL),
        "pass": result["report"].get("pass"),
        "sections": {
            name: sec.get("pass")
            for name, sec in result["report"].get("sections", {}).items()
        },
    }, indent=2))
