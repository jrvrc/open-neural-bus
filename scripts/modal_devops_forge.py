"""Compile the DevOps tools ONB bundle on a Modal T4 with ``onb forge``.

The spec and ChatML-aware dataset are generated deterministically in the repo.
This job runs the real model-backed forge path on ``Qwen/Qwen2.5-1.5B-Instruct``
(using the existing HF cache volume and host profile when present), saves the
bundle under ``/out/devops_tools`` on ``onb-moe-out``, and returns the gate
report summary for local verification.
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import modal

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
OUT_ROOT = Path("/out/devops_tools")
SPEC_PATH = "/root/open-neural-bus/examples/devops_tools/forge_spec.yaml"
EXISTING_PROFILE = "/out/cad_instruct/host_profile.pt"
LOCAL_REPORT = Path("examples/devops_tools/modal_forge_report.json")


def _ignore_build_path(path: Path) -> bool:
    skip = {
        ".git", ".venv", "__pycache__", "dist", "kaggle_out", "kaggle_runner",
        "open_neural_bus.egg-info", "docs", ".pytest_cache", "demo_assets",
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
        "PYTHONPATH": (
            "/root/open-neural-bus:"
            "/root/open-neural-bus/examples/cad_copilot"
        ),
    })
    .add_local_dir(
        str(Path(__file__).resolve().parents[1]),
        remote_path="/root/open-neural-bus",
        copy=True,
        ignore=_ignore_build_path,
    )
    .run_commands("pip install --no-deps -e /root/open-neural-bus")
)
app = modal.App("onb-devops-forge")


def _summarize(report: dict[str, Any], elapsed: float) -> dict[str, Any]:
    return {
        "elapsed_sec": round(elapsed, 2),
        "out_root": str(OUT_ROOT),
        "status": report.get("status"),
        "name": report.get("name"),
        "base_model": report.get("base_model"),
        "resolved_chat_template": report.get("resolved_chat_template"),
        "device": report.get("device"),
        "neutral_false_fires": report.get("neutral_false_fires"),
        "neutral_counts": report.get("neutral_counts"),
        "mounted_ppl": report.get("mounted_ppl"),
        "sensors": {
            name: {
                "threshold": info.get("threshold"),
                "calibration": info.get("calibration"),
                "metrics": info.get("metrics"),
                "active_labels": info.get("active_labels"),
                "closed_label": info.get("closed_label"),
            }
            for name, info in (report.get("sensors") or {}).items()
        },
        "writers": {
            name: {
                "steps": info.get("steps"),
                "sim_threshold": info.get("sim_threshold"),
                "gate_calibration": info.get("gate_calibration"),
                "training_examples": info.get("training_examples"),
            }
            for name, info in (report.get("writers") or {}).items()
        },
        "warnings": report.get("warnings", []),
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
def run_forge() -> dict[str, Any]:
    sys.path.insert(0, "/root/open-neural-bus")
    import os

    os.chdir("/root/open-neural-bus")
    from onb import forge as fg

    started = time.time()
    if OUT_ROOT.exists():
        shutil.rmtree(OUT_ROOT)
    profile = EXISTING_PROFILE if Path(EXISTING_PROFILE).is_file() else None
    spec = fg.load_spec(SPEC_PATH)
    report = fg.forge(
        spec,
        out_dir=OUT_ROOT,
        model=MODEL,
        profile=profile,
        device="cuda",
        rank=32,
        sensor_steps=300,
    )
    elapsed = time.time() - started
    summary = _summarize(report, elapsed)
    summary_path = OUT_ROOT / "eval" / "forge_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUT_ROOT / "eval" / "forge_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    try:
        _HF_VOLUME.commit()
    except Exception:
        pass
    try:
        _OUT_VOLUME.commit()
    except Exception:
        pass
    return summary


@app.local_entrypoint()
def main() -> None:
    summary = run_forge.remote()
    LOCAL_REPORT.parent.mkdir(parents=True, exist_ok=True)
    LOCAL_REPORT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
