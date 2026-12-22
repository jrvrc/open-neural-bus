#!/usr/bin/env python3
"""Run local CPU-heavy feature extraction scripts on a Modal T4 (fp32).

Optional accelerator for the cad_intent in-domain sweep and devops_tools
pilot. All artifacts are written under the existing ``onb-moe-out`` volume
(``/out/onb-extract/...``) and can be pulled with ``modal volume get``.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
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
        str(REPO_ROOT / "dist" / "onb-devops-tools-candidate-v1" / "sensors" / "tools_intent.pt"),
        remote_path="/root/candidate_sensors/tools_intent.pt",
        copy=True,
    )
    .add_local_file(
        str(REPO_ROOT / "dist" / "onb-devops-tools-candidate-v1" / "sensors" / "tools_safety.pt"),
        remote_path="/root/candidate_sensors/tools_safety.pt",
        copy=True,
    )
    .add_local_file(
        str(REPO_ROOT / "dist" / "onb-devops-tools-candidate-v2" / "sensors" / "tools_intent.pt"),
        remote_path="/root/candidate_sensors_v2/tools_intent.pt",
        copy=True,
    )
    .add_local_file(
        str(REPO_ROOT / "dist" / "onb-devops-tools-candidate-v2" / "sensors" / "tools_safety.pt"),
        remote_path="/root/candidate_sensors_v2/tools_safety.pt",
        copy=True,
    )
    .add_local_file(
        str(REPO_ROOT / "examples" / "semantic_audit" / "compass_intent_candidate_L16_slot0.pt"),
        remote_path="/root/compass_sensor/compass_intent.pt",
        copy=True,
    )
    .run_commands("pip install --no-deps -e /root/open-neural-bus")
)
app = modal.App("onb-feature-extract")


def _run(cmd: list[str], out_local: Path, out_remote: Path) -> dict:
    started = time.time()
    subprocess.run(cmd, check=True, cwd="/root/open-neural-bus")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(out_local, out_remote)
    try:
        _OUT_VOLUME.commit()
    except Exception:
        pass
    return {
        "elapsed_sec": round(time.time() - started, 2),
        "remote_path": str(out_remote),
        "size_bytes": out_remote.stat().st_size,
    }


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
def extract_cad() -> dict:
    return _run(
        [
            "python", "scripts/extract_cad_indomain_features.py",
            "--device", "cuda", "--batch-size", "16",
            "--profile", "/root/host_profile.pt",
            "--out", "/tmp/cad_indomain_scores.pt",
        ],
        Path("/tmp/cad_indomain_scores.pt"),
        OUT_DIR / "cad_indomain_scores.pt",
    )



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
def extract_cad_vectors() -> dict:
    return _run(
        [
            "python", "scripts/extract_cad_pooled_vectors.py",
            "--device", "cuda", "--batch-size", "16",
            "--profile", "/root/host_profile.pt",
            "--out", "/tmp/cad_pooled_vectors.pt",
        ],
        Path("/tmp/cad_pooled_vectors.pt"),
        OUT_DIR / "cad_pooled_vectors.pt",
    )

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
def extract_devops(layer: int = 16, space: str = "bus", slot_index: int = -1) -> dict:
    out_name = f"devops_features_L{layer}_{space}_s{slot_index if slot_index >= 0 else 'auto'}.pt"
    cmd = [
        "python", "scripts/extract_devops_features.py",
        "--device", "cuda", "--batch-size", "16",
        "--profile", "/root/host_profile.pt",
        "--layer", str(layer),
        "--space", space,
        "--out", "/tmp/devops_features.pt",
    ]
    if slot_index >= 0:
        cmd += ["--slot-index", str(slot_index)]
    return _run(cmd, Path("/tmp/devops_features.pt"), OUT_DIR / out_name)



@app.function(
    image=_IMAGE,
    gpu="T4",
    cpu=4,
    memory=12288,
    timeout=900,
    volumes={"/root/.cache/huggingface": _HF_VOLUME},
)
def verify_devops_ppl() -> dict:
    import json as _json
    out = Path("/tmp/ppl_verify.json")
    subprocess.run(
        [
            "python", "scripts/verify_devops_candidate_ppl.py",
            "--device", "cuda", "--sensor-dir", "/root/candidate_sensors",
            "--out", str(out),
        ],
        check=True,
        cwd="/root/open-neural-bus",
    )
    return _json.loads(out.read_text(encoding="utf-8"))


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
def extract_followup() -> dict:
    return _run(
        [
            "python", "scripts/extract_followup_features.py",
            "--device", "cuda", "--batch-size", "16",
            "--profile", "/root/host_profile.pt",
            "--out", "/tmp/followup_features.pt",
        ],
        Path("/tmp/followup_features.pt"),
        OUT_DIR / "followup_features.pt",
    )


@app.function(
    image=_IMAGE,
    gpu="T4",
    cpu=4,
    memory=12288,
    timeout=900,
    volumes={"/root/.cache/huggingface": _HF_VOLUME},
)
def verify_final_ppl() -> dict:
    import json as _json
    out = Path("/tmp/final_ppl_verify.json")
    subprocess.run(
        [
            "python", "scripts/verify_final_sensors_ppl.py",
            "--device", "cuda",
            "--tools-intent", "/root/candidate_sensors_v2/tools_intent.pt",
            "--tools-safety", "/root/candidate_sensors_v2/tools_safety.pt",
            "--compass", "/root/compass_sensor/compass_intent.pt",
            "--out", str(out),
        ],
        check=True,
        cwd="/root/open-neural-bus",
    )
    return _json.loads(out.read_text(encoding="utf-8"))

@app.local_entrypoint()
def main(mode: str = "cad", layer: int = 16, space: str = "bus", slot_index: int = -1) -> None:
    if mode == "cad":
        result = extract_cad.remote()
    elif mode == "cad_vectors":
        result = extract_cad_vectors.remote()
    elif mode == "devops":
        result = extract_devops.remote(layer=layer, space=space, slot_index=slot_index)
    elif mode == "verify_devops_ppl":
        result = verify_devops_ppl.remote()
    elif mode == "followup":
        result = extract_followup.remote()
    elif mode == "verify_final_ppl":
        result = verify_final_ppl.remote()
    else:
        raise SystemExit(f"unknown mode: {mode}")
    print(json.dumps(result, indent=2))
