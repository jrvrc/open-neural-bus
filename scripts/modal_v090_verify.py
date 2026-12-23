#!/usr/bin/env python3
"""Consolidated budgeted Modal T4 verification for v0.9.0 phases 1/2/4/5.

One T4 container loads Qwen2.5-1.5B-Instruct once for: serve cold/warm
xgrammar latency + trace + signed permissions; real 10-sensor red-team suite;
and synthetic hierarchical scaling.  It then frees Qwen and loads
SmolLM2-1.7B-Instruct once for ``onb port`` + Constrained JSON schema check.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
PINNED_LOCAL = Path("/tmp/opencode/pinned_v071")
REPORT_LOCAL = REPO_ROOT / "examples" / "semantic_audit" / "v090_t4_runtime_verify.json"
OUT_DIR = Path("/out/v090_runtime_verify")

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
        "cryptography>=42.0",
        "xgrammar>=0.1.10",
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
)

app = modal.App("onb-v090-runtime-verify")


@app.function(
    image=_IMAGE,
    gpu="T4",
    cpu=4,
    memory=12288,
    timeout=1800,
    volumes={
        "/root/.cache/huggingface": _HF_VOLUME,
        "/out": _OUT_VOLUME,
    },
)
def run_verify() -> dict:
    started = time.time()
    out = Path("/tmp/v090_t4_runtime_verify.json")
    proc = subprocess.run(
        [
            "python",
            "scripts/verify_v090_runtime.py",
            "--device", "cuda",
            "--pinned-root", "/root/pinned_v071",
            "--schema", "/root/open-neural-bus/examples/semantic_audit/graph2ros_build_robot_schema.json",
            "--out", str(out),
        ],
        check=False,
        cwd="/root/open-neural-bus",
    )
    if not out.is_file():
        raise RuntimeError(f"verify_v090_runtime failed rc={proc.returncode} with no report")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(out, OUT_DIR / "v090_t4_runtime_verify.json")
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
        "subprocess_returncode": result["subprocess_returncode"],
        "report": str(REPORT_LOCAL),
        "pass": result["report"].get("pass"),
    }, indent=2))
