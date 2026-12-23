#!/usr/bin/env python3
"""Budgeted Modal T4 job for v1.0.0 Phase 5 expanded red-team/hierarchical/H2H."""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
PINNED_LOCAL = Path("/tmp/opencode/pinned_v071")
REPORT_LOCAL = REPO_ROOT / "examples" / "semantic_audit" / "v100_eval_matrix.json"
OUT_DIR = Path("/out/v100_eval_matrix")
ESTIMATED_USD = 0.16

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

app = modal.App("onb-v100-eval-matrix")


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
def run_eval_matrix() -> dict:
    started = time.time()
    out = Path("/tmp/v100_eval_matrix.json")
    proc = subprocess.run(
        [
            "python",
            "scripts/verify_v100_eval_matrix.py",
            "--model", "Qwen/Qwen2.5-1.5B-Instruct",
            "--device", "cuda",
            "--pinned-root", "/root/pinned_v071",
            "--out", str(out),
        ],
        check=False,
        cwd="/root/open-neural-bus",
    )
    if not out.is_file():
        raise RuntimeError(
            f"verify_v100_eval_matrix failed rc={proc.returncode} with no report"
        )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(out, OUT_DIR / "v100_eval_matrix.json")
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
    budget = json.loads((REPO_ROOT / ".modal_budget.json").read_text(encoding="utf-8"))
    used = float(budget.get("used_usd", 0.0))
    limit = float(budget.get("limit_usd", 30.0))
    remaining = round(limit - used, 2)
    print(json.dumps({
        "budget_before": {
            "used_usd": used, "limit_usd": limit,
            "remaining_usd": remaining, "estimated_run_usd": ESTIMATED_USD,
        }
    }), flush=True)
    if used + ESTIMATED_USD >= limit:
        raise SystemExit(
            f"refusing to launch: used {used} + estimated {ESTIMATED_USD} >= hard cap {limit}"
        )
    result = run_eval_matrix.remote()
    REPORT_LOCAL.parent.mkdir(parents=True, exist_ok=True)
    REPORT_LOCAL.write_text(
        json.dumps(result["report"], indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "elapsed_sec": result["elapsed_sec"],
        "subprocess_returncode": result["subprocess_returncode"],
        "report": str(REPORT_LOCAL),
        "pass": result["report"].get("pass"),
    }, indent=2), flush=True)
