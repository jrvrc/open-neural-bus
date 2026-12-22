#!/usr/bin/env python3
"""Modal T4 runner for rollout-v2 feature extraction and federation PPL check."""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
OUT_DIR = Path("/out/onb-extract")
PROFILE_LOCAL = Path("/tmp/opencode/onb_host_profile.pt")

_HF_VOLUME = modal.Volume.from_name("onb-hf-cache", create_if_missing=True)
_OUT_VOLUME = modal.Volume.from_name("onb-moe-out", create_if_missing=True)


def _ignore_build_path(path: Path) -> bool:
    skip = {
        ".git", ".venv", "__pycache__", "dist", "kaggle_out", "kaggle_runner",
        "open_neural_bus.egg-info", ".pytest_cache", "demo_assets",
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
    .add_local_file(
        str(PROFILE_LOCAL),
        remote_path="/root/host_profile.pt",
        copy=True,
    )
    .add_local_file(
        "/home/vm/.cache/onb/semantic_rollout_features_v15.pt",
        remote_path="/root/existing_rollout_features.pt",
        copy=True,
    )
    .run_commands("pip install --no-deps -e /root/open-neural-bus")
)

app = modal.App("onb-semantic-rollout")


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
def extract_features() -> dict:
    started = time.time()
    local_out = Path("/tmp/semantic_rollout_delta.pt")
    subprocess.run(
        [
            "python", "scripts/extract_semantic_rollout_features.py",
            "--device", "cuda", "--batch-size", "32",
            "--profile", "/root/host_profile.pt",
            "--existing-features", "/root/existing_rollout_features.pt",
            "--out", str(local_out),
        ],
        check=True,
        cwd="/root/open-neural-bus",
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    remote = OUT_DIR / "semantic_rollout_delta.pt"
    shutil.copy2(local_out, remote)
    try:
        _OUT_VOLUME.commit()
    except Exception:
        pass
    return {
        "elapsed_sec": round(time.time() - started, 2),
        "remote_path": str(remote),
        "size_bytes": remote.stat().st_size,
    }


# PPL verification image adds the staged candidate bundle artifacts.
_VERIFY_STAGE = Path("/tmp/opencode/rollout_verify_bundles")
if _VERIFY_STAGE.is_dir():
    _IMAGE = _IMAGE.add_local_dir(
        str(_VERIFY_STAGE), remote_path="/root/rollout_bundles", copy=True
    )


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
def verify_ppl(bundles_json: str = "") -> dict:
    started = time.time()
    out = Path("/tmp/semantic_rollout_ppl_verify.json")
    subprocess.run(
        [
            "python", "scripts/verify_semantic_rollout_ppl.py",
            "--device", "cuda",
            "--bundles-root", "/root/rollout_bundles",
            "--out", str(out),
        ],
        check=True,
        cwd="/root/open-neural-bus",
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    remote = OUT_DIR / "semantic_rollout_ppl_verify.json"
    shutil.copy2(out, remote)
    try:
        _OUT_VOLUME.commit()
    except Exception:
        pass
    return {
        "elapsed_sec": round(time.time() - started, 2),
        "remote_path": str(remote),
        "result": json.loads(out.read_text(encoding="utf-8")),
    }


@app.local_entrypoint()
def main(mode: str = "extract") -> None:
    if mode == "extract":
        result = extract_features.remote()
    elif mode == "verify_ppl":
        result = verify_ppl.remote()
    else:
        raise SystemExit(f"unknown mode: {mode}")
    print(json.dumps(result, indent=2))
