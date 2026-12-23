#!/usr/bin/env python3
"""Budgeted Modal T4 job for v0.9.0 red-team precision/recall hardening."""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
PINNED_LOCAL = Path("/tmp/opencode/pinned_v071")
REPORT_LOCAL = REPO_ROOT / "examples" / "semantic_audit" / "v090_redteam_hardening.json"
PROBE_LOCAL = REPO_ROOT / "examples" / "semantic_audit" / "v090_global_safety_probe.json"
OUT_DIR = Path("/out/v090_redteam_hardening")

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

app = modal.App("onb-v090-redteam-hardening")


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
def run_redteam_hardening() -> dict:
    started = time.time()
    out = Path("/tmp/v090_redteam_hardening.json")
    probe_out = Path("/tmp/v090_global_safety_probe.json")
    proc = subprocess.run(
        [
            "python",
            "scripts/verify_v090_redteam_hardening.py",
            "--device", "cuda",
            "--pinned-root", "/root/pinned_v071",
            "--out", str(out),
            "--probe-out", str(probe_out),
        ],
        check=False,
        cwd="/root/open-neural-bus",
    )
    if not out.is_file():
        raise RuntimeError(
            f"verify_v090_redteam_hardening failed rc={proc.returncode} with no report"
        )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(out, OUT_DIR / "v090_redteam_hardening.json")
    if probe_out.is_file():
        shutil.copy2(probe_out, OUT_DIR / "v090_global_safety_probe.json")
    try:
        _OUT_VOLUME.commit()
    except Exception:
        pass
    report = json.loads(out.read_text(encoding="utf-8"))
    probe_payload = (
        json.loads(probe_out.read_text(encoding="utf-8")) if probe_out.is_file() else None
    )
    return {
        "elapsed_sec": round(time.time() - started, 2),
        "subprocess_returncode": int(proc.returncode),
        "report": report,
        "probe_payload": probe_payload,
    }


@app.local_entrypoint()
def main() -> None:
    result = run_redteam_hardening.remote()
    REPORT_LOCAL.parent.mkdir(parents=True, exist_ok=True)
    REPORT_LOCAL.write_text(
        json.dumps(result["report"], indent=2) + "\n", encoding="utf-8"
    )
    if result.get("probe_payload") is not None:
        PROBE_LOCAL.write_text(
            json.dumps(result["probe_payload"], indent=2) + "\n", encoding="utf-8"
        )
    print(json.dumps({
        "elapsed_sec": result["elapsed_sec"],
        "subprocess_returncode": result["subprocess_returncode"],
        "report": str(REPORT_LOCAL),
        "probe": str(PROBE_LOCAL) if result.get("probe_payload") else None,
        "pass": result["report"].get("pass"),
    }, indent=2))
