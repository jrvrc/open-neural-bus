"""Fast sensor-only diagnostic on Modal for the 3D robotics copilot.

Mirrors the exact ``onb forge`` sensor compile path (ChatML span mapping,
Slot-0 S_read bus, top5 contrast pooling, 500-step PrefillSensor head) without
training writers or running physics, so sensor training data can be checked
cheaply before a full model-backed verification run.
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
EXISTING_PROFILE = "/out/cad_instruct/host_profile.pt"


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
        "python -c \"import mujoco_menagerie as m; "
        "print(m.get('universal_robots_ur5e').path()); "
        "print(m.get('robotiq_2f85').path())\"",
    )
)
app = modal.App("onb-robotics-sensor-check")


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
def run_sensor_check() -> dict[str, Any]:
    sys.path.insert(0, "/root/open-neural-bus")
    os.chdir("/root/open-neural-bus")
    started = time.time()
    import torch

    from examples.cad_copilot import build_student as cad_bs
    from examples.robotics_copilot import dataset_gen as dg
    from examples.robotics_copilot.train import build_student as bs
    from onb import ONBRuntime
    from onb.chat import make_prompt_formatter

    tokenizer, host = bs.load_host(MODEL, "cuda", torch.float16)
    host_profile = torch.load(
        EXISTING_PROFILE, map_location="cpu", weights_only=False
    ).to("cuda")
    runtime = ONBRuntime(
        host, tokenizer, host_profile, device="cuda",
        prompt_formatter=make_prompt_formatter(tokenizer, use_chat_template=True),
    )
    runtime.mode = "off"

    bundle = dg.generate_dataset(validate=True)
    intent_all = list(bundle.intent_train) + list(bundle.intent_heldout)
    safety_all = list(bundle.safety_train) + list(bundle.safety_heldout)
    spans: dict[str, Any] = {}
    spans.update(cad_bs.map_example_spans(tokenizer, intent_all, use_chat_template=True))
    spans.update(cad_bs.map_example_spans(tokenizer, safety_all, use_chat_template=True))
    prompts = [
        ex.text for ex in (
            *intent_all, *safety_all,
            *bundle.calibration_neutrals, *bundle.heldout_neutrals,
        )
    ]
    bus = cad_bs.cache_s_read_bus(
        runtime, list(dict.fromkeys(prompts)), use_chat_template=True
    )
    intent_sensor = cad_bs.compile_span_sensor(
        "robot_intent",
        [ex for ex in bundle.intent_train if ex.label in dg.INTENT_ACTIVE],
        dg.INTENT_ACTIVE, bus, spans,
        closed_label="NONE", calibration_neutrals=(), heldout_neutrals=(),
        span_mode="top5", steps=500, seed=0,
    )
    safety_sensor = cad_bs.compile_span_sensor(
        "robot_safety",
        [ex for ex in bundle.safety_train if ex.label in dg.SAFETY_ACTIVE],
        dg.SAFETY_ACTIVE, bus, spans,
        closed_label="CLEAN", calibration_neutrals=(), heldout_neutrals=(),
        span_mode="top5", steps=500, seed=0,
    )
    intent_metrics = cad_bs.evaluate_sensor_examples(
        intent_sensor, bundle.intent_heldout, bus, spans
    )
    safety_metrics = cad_bs.evaluate_sensor_examples(
        safety_sensor, bundle.safety_heldout, bus, spans
    )
    unsafe_rows = [
        r for r, ex in zip(safety_metrics["rows"], bundle.safety_heldout)
        if ex.label != "CLEAN"
    ]
    unsafe_acc = sum(r["ok"] for r in unsafe_rows) / max(1, len(unsafe_rows))
    cal_false = sum(
        1 for ex in bundle.calibration_neutrals
        if any(s.read(bus[ex.text], [])["fired"] for s in (intent_sensor, safety_sensor))
    )
    held_false = sum(
        1 for ex in bundle.heldout_neutrals
        if any(s.read(bus[ex.text], [])["fired"] for s in (intent_sensor, safety_sensor))
    )
    return {
        "elapsed_sec": round(time.time() - started, 2),
        "intent_accuracy": intent_metrics["accuracy"],
        "intent_correct": intent_metrics["correct"],
        "intent_n": intent_metrics["n"],
        "intent_bad": [r for r in intent_metrics["rows"] if not r["ok"]],
        "safety_unsafe_accuracy": unsafe_acc,
        "safety_accuracy": safety_metrics["accuracy"],
        "safety_bad": [r for r in safety_metrics["rows"] if not r["ok"]],
        "neutral_false_fires": {"calibration": cal_false, "heldout": held_false},
        "intent_threshold": intent_sensor.threshold,
        "safety_threshold": safety_sensor.threshold,
        "intent_task_min": intent_sensor.calibration.get("task_min"),
        "safety_task_min": safety_sensor.calibration.get("task_min"),
    }


@app.local_entrypoint()
def main() -> None:
    result = run_sensor_check.remote()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
