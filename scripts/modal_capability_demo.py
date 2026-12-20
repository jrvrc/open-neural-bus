"""Minimal Modal T4 capture for the capability-router demo telemetry.

Loads the published ``jrvr16f84/onb-capability-router-qwen2.5-1.5b-instruct``
bundle on the cached frozen ``Qwen/Qwen2.5-1.5B-Instruct`` checkpoint and runs
the real demo acts from ``examples/capability_router/demo_capture.py``.  The
captured JSON transcript is returned to the local entrypoint at
``examples/capability_router/demo_assets/capability_router_transcript.json``.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import modal

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
BUNDLE_REPO = "jrvr16f84/onb-capability-router-qwen2.5-1.5b-instruct"
OUT_ROOT = Path("/out/capability_router_demo")
LOCAL_TRANSCRIPT = Path(
    "examples/capability_router/demo_assets/capability_router_transcript.json"
)


def _ignore_build_path(path: Path) -> bool:
    skip = {
        ".git", ".venv", "__pycache__", "dist", "kaggle_out", "kaggle_runner",
        "open_neural_bus.egg-info", "docs", ".pytest_cache", "demo_assets",
        "artifacts", ".modal_budget.json", ".kaggle_budget.json",
    }
    return bool(set(path.parts) & skip)


_HF_VOLUME = modal.Volume.from_name("onb-hf-cache", create_if_missing=True)
_OUT_VOLUME = modal.Volume.from_name("onb-moe-out", create_if_missing=True)

_IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install(
        "git", "libgl1", "libglib2.0-0", "libxrender1", "libxext6",
        "libsm6", "libxkbcommon0", "curl",
    )
    .pip_install(
        "torch==2.5.1",
        "transformers==4.46.3",
        "accelerate==1.1.1",
        "huggingface_hub==0.26.2",
        "safetensors>=0.4.5",
        "build123d==0.14.0",
        "numpy<2.3",
        "fastapi>=0.110.0",
        "uvicorn>=0.27.0",
        "httpx>=0.27.0",
    )
    .pip_install("pyyaml>=6.0")
    .env({
        "PYTHONPATH": "/root/open-neural-bus",
        "HF_HUB_DISABLE_TELEMETRY": "1",
    })
    .add_local_dir(
        str(Path(__file__).resolve().parents[1]),
        remote_path="/root/open-neural-bus",
        copy=True,
        ignore=_ignore_build_path,
    )
    .run_commands("pip install --no-deps -e /root/open-neural-bus")
)
app = modal.App("onb-capability-router-demo")


@app.function(
    image=_IMAGE,
    gpu="T4",
    cpu=4,
    memory=12288,
    timeout=900,
    volumes={
        "/root/.cache/huggingface": _HF_VOLUME,
        "/out": _OUT_VOLUME,
    },
)
def run_capture() -> dict[str, Any]:
    sys.path.insert(0, "/root/open-neural-bus")
    os.chdir("/root/open-neural-bus")
    started = time.time()

    from huggingface_hub import snapshot_download

    snapshot_download(MODEL)

    from examples.capability_router import demo_capture
    from examples.capability_router.onb_cartridge import hf_bundle

    bundle_dir = hf_bundle.download_hf_bundle(
        repo_id=BUNDLE_REPO,
        local_dir="/tmp/onb_capability_router_bundle_demo",
    )
    transcript = demo_capture.capture_transcript(
        bundle_dir,
        model=MODEL,
        device="cuda",
        out_path=None,
        include_alt_act2=True,
    )
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    path = OUT_ROOT / "capability_router_transcript.json"
    path.write_text(
        json.dumps(transcript, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    try:
        _HF_VOLUME.commit()
    except Exception:
        pass
    try:
        _OUT_VOLUME.commit()
    except Exception:
        pass
    return {
        "transcript": transcript,
        "remote_path": str(path),
        "elapsed_s": round(time.time() - started, 1),
    }


@app.local_entrypoint()
def main() -> None:
    started = time.time()
    payload = run_capture.remote()
    LOCAL_TRANSCRIPT.parent.mkdir(parents=True, exist_ok=True)
    LOCAL_TRANSCRIPT.write_text(
        json.dumps(payload["transcript"], indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "local_transcript": str(LOCAL_TRANSCRIPT),
                "local_elapsed_s": round(time.time() - started, 1),
                "remote_elapsed_s": payload.get("elapsed_s"),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
