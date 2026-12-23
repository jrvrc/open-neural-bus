#!/usr/bin/env python3
"""Budgeted Modal T4 verification for v0.8.0 Phase 5.

Runs two checks in one short-lived T4 container:

1. ``scripts/benchmark_tool_prompt_scaling.py`` on the frozen
   ``Qwen/Qwen2.5-1.5B-Instruct`` host with the 10 pinned v0.7.1 sensors
   (context-token savings vs. N-tool prompts and same-host latency).
2. ``scripts/verify_semantic_rollout_ppl.py`` over all 5 pinned v0.7.1
   snapshots (10 sensors + 14 writers) to re-confirm zero idle PPL drift.

The local entrypoint writes ``examples/semantic_audit/tool_prompt_scaling_v080.json``
and ``examples/semantic_audit/ppl_verify_v080.json``.  Usage:

    .venv/bin/python -m modal run scripts/modal_v080_benchmark.py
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
OUT_DIR = Path("/out/v080_benchmark")
PINNED_LOCAL = Path("/tmp/opencode/pinned_v071")
TOOL_REPORT_LOCAL = (
    REPO_ROOT / "examples" / "semantic_audit" / "tool_prompt_scaling_v080.json"
)
PPL_REPORT_LOCAL = (
    REPO_ROOT / "examples" / "semantic_audit" / "ppl_verify_v080.json"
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
)

app = modal.App("onb-v080-benchmark")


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
def run_benchmark() -> dict:
    started = time.time()
    tool_out = Path("/tmp/tool_prompt_scaling_v080.json")
    ppl_out = Path("/tmp/ppl_verify_v080.json")
    subprocess.run(
        [
            "python",
            "scripts/benchmark_tool_prompt_scaling.py",
            "--model", MODEL,
            "--device", "cuda",
            "--dtype", "float32",
            "--measure-latency",
            "--pinned-root", "/root/pinned_v071",
            "--out", str(tool_out),
        ],
        check=True,
        cwd="/root/open-neural-bus",
    )
    subprocess.run(
        [
            "python",
            "scripts/verify_semantic_rollout_ppl.py",
            "--model", MODEL,
            "--device", "cuda",
            "--bundles-root", "/root/pinned_v071",
            "--profile", "/root/pinned_v071/cad_copilot/host_profile.pt",
            "--out", str(ppl_out),
        ],
        check=True,
        cwd="/root/open-neural-bus",
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(tool_out, OUT_DIR / "tool_prompt_scaling_v080.json")
    shutil.copy2(ppl_out, OUT_DIR / "ppl_verify_v080.json")
    try:
        _OUT_VOLUME.commit()
    except Exception:
        pass
    tool_report = json.loads(tool_out.read_text(encoding="utf-8"))
    ppl_report = json.loads(ppl_out.read_text(encoding="utf-8"))
    return {
        "elapsed_sec": round(time.time() - started, 2),
        "tool_prompt_scaling": tool_report,
        "ppl_verify": ppl_report,
    }


@app.local_entrypoint()
def main() -> None:
    result = run_benchmark.remote()
    TOOL_REPORT_LOCAL.parent.mkdir(parents=True, exist_ok=True)
    TOOL_REPORT_LOCAL.write_text(
        json.dumps(result["tool_prompt_scaling"], indent=2) + "\n",
        encoding="utf-8",
    )
    PPL_REPORT_LOCAL.write_text(
        json.dumps(result["ppl_verify"], indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "elapsed_sec": result["elapsed_sec"],
        "tool_report": str(TOOL_REPORT_LOCAL),
        "ppl_report": str(PPL_REPORT_LOCAL),
        "tool_context_savings": result["tool_prompt_scaling"]["context_tokens"]["savings"],
        "latency_ms": {
            "onb": result["tool_prompt_scaling"]["latency_ms"]["onb_decision"],
            "tool_calling": {
                k: v for k, v in result["tool_prompt_scaling"]["latency_ms"]["tool_calling"].items()
            },
        },
        "idle_ppl": result["ppl_verify"]["idle_ppl"],
    }, indent=2))
