"""Model-backed verification of the 3D robotics copilot ONB bundle on Modal.

Runs the real ``Qwen/Qwen2.5-1.5B-Instruct`` host on a T4, compiles a
non-dry-run bundle with ``onb forge`` (ChatML-aware phrase-span sensors,
40-step single-active writers, 50/500 neutral hardening), evaluates that exact
bundle on held-out prompts and raw-writer postconditions, measures idle
``MountedPPL`` drift, runs the deterministic controller / physics / SQLite
mutation gates, and executes the headless ``MUJOCO_GL=osmesa`` render smoke.

Artifacts persist on the ``onb-moe-out`` volume under ``/out/robotics_verify``
and the full verification report is returned to the local entrypoint.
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
OUT_ROOT = Path("/out/robotics_verify")
EXISTING_PROFILE = "/out/cad_instruct/host_profile.pt"
LOCAL_REPORT = Path(
    "examples/robotics_copilot/artifacts/verification_model/verification_report.json"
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
        "git", "curl", "ffmpeg",
        "libgl1", "libglib2.0-0", "libxrender1", "libxext6", "libsm6",
        "libxkbcommon0", "libglfw3", "libegl1", "libgles2", "libosmesa6",
    )
    .pip_install(
        "torch==2.5.1",
        "transformers==4.46.3",
        "accelerate==1.1.1",
        "huggingface_hub==0.26.2",
        "safetensors>=0.4.5",
        "numpy>=2.0,<2.3",
        "pyyaml>=6.0",
        "mujoco==4.2.0",
        "mink==1.4.0",
        "ruckig==0.19.4",
        "mujoco-menagerie==2026.12.0",
        "pydantic==2.14.4",
        "pillow==13.0.0",
        "imageio==2.38.2",
        "fastapi>=0.110.0",
        "uvicorn>=0.27.0",
        "httpx>=0.27.0",
    )
    .env({
        "PYTHONPATH": "/root/open-neural-bus",
        "MUJOCO_GL": "osmesa",
        "HF_HUB_DISABLE_TELEMETRY": "1",
    })
    .add_local_dir(
        str(Path(__file__).resolve().parents[1]),
        remote_path="/root/open-neural-bus",
        copy=True,
        ignore=_ignore_build_path,
    )
    .run_commands(
        "pip install --no-deps -e /root/open-neural-bus",
        # Download pinned menagerie models at image build time so runtime runs
        # never depend on GitHub asset availability.
        "python -c \"import mujoco_menagerie as m; "
        "print(m.get('universal_robots_ur5e').path()); "
        "print(m.get('robotiq_2f85').path())\"",
    )
)
app = modal.App("onb-robotics-verify")


def _compact_summary(report: dict[str, Any], elapsed: float) -> dict[str, Any]:
    return {
        "elapsed_sec": round(elapsed, 2),
        "verification_mode": report.get("verification_mode"),
        "qwen_model_backed": report.get("qwen_model_backed"),
        "overall_pass": report.get("overall_pass"),
        "gates": [
            {
                "name": g["name"],
                "pass": g["pass"],
                "value": g["value"],
                "required": g["required"],
            }
            for g in report.get("gates", [])
        ],
        "sensor_metrics": {
            "robot_intent_accuracy": report.get("sensor_metrics", {})
            .get("robot_intent", {}).get("accuracy"),
            "robot_safety_unsafe_accuracy": report.get("sensor_metrics", {})
            .get("unsafe_accuracy"),
            "neutral_false_fires": report.get("sensor_metrics", {})
            .get("neutral_false_fires"),
        },
        "idle_ppl": report.get("idle_ppl"),
        "raw_writer_by_writer": (
            report.get("raw_writer_audit", {})
            if isinstance(report.get("raw_writer_audit"), dict)
            else {}
        ),
        "bundle_dir": report.get("bundle_dir"),
        "out_root": str(OUT_ROOT),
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
def run_verify() -> dict[str, Any]:
    sys.path.insert(0, "/root/open-neural-bus")
    os.chdir("/root/open-neural-bus")
    started = time.time()

    # Ensure the Instruct checkpoint is cached on the volume even if a later
    # gate fails, so retries do not re-download weights.
    from huggingface_hub import snapshot_download

    snapshot_download(MODEL)
    try:
        _HF_VOLUME.commit()
    except Exception:
        pass

    from examples.robotics_copilot.tests.verify_bundle import (
        run_model_backed_verification,
    )

    if OUT_ROOT.exists():
        import shutil

        shutil.rmtree(OUT_ROOT)
    profile = EXISTING_PROFILE if Path(EXISTING_PROFILE).is_file() else None
    report = run_model_backed_verification(
        OUT_ROOT, model=MODEL, device="cuda", profile=profile
    )
    elapsed = time.time() - started
    summary = _compact_summary(report, elapsed)
    (OUT_ROOT / "verification_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    # Also keep the full report beside the bundle for easy volume download.
    (OUT_ROOT / "bundle" / "eval" / "model_verification_report.json").write_text(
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
    return {"summary": summary, "report": report}


@app.local_entrypoint()
def main() -> None:
    started = time.time()
    payload = run_verify.remote()
    elapsed = time.time() - started
    report = payload["report"]
    LOCAL_REPORT.parent.mkdir(parents=True, exist_ok=True)
    LOCAL_REPORT.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    summary = payload["summary"]
    summary["local_elapsed_sec"] = round(elapsed, 1)
    summary["local_report"] = str(LOCAL_REPORT)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
