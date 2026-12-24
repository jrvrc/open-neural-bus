#!/usr/bin/env python3
"""Budgeted Modal L4 v6 LoRA continuation from the saved 92.5% checkpoint.

Continues the existing PEFT adapter on the Modal volume with untruncated
``--max-seq-len 1024`` prompts (the first 768-token run truncated the longest
6x6 prompts and stopped at 92.5% exact validation).  Requires >= 96% synthetic
validation exact match before the local signed adapter is updated.

Continuation cap <= $0.35; combined v6 task cap remains <= $1.20.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
EVAL = REPO_ROOT / "examples" / "logic_copilot" / "eval"
ADAPTER_LOCAL_DIR = REPO_ROOT / "examples" / "logic_copilot" / "adapters" / "logic_lora"
TRAIN_MANIFEST = EVAL / "logic_lora_training_manifest.json"
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
TASK_RUN_CAP_USD = 0.35
ESTIMATED_GPU_USD = 0.32
GPU_RATE_PER_MIN = 0.05
MAX_TRAIN_SECONDS = 220.0
INIT_VOLUME_DIR = "/out/logic_copilot_v6/logic_lora"
INIT_ADAPTER_MODEL_SHA256 = "1c8f8885d12cd3c3c964396a96a3ee473b11a7bf24ee92ecad95a71a6c700a23"
OUT_NAME = "logic_copilot_v6_cont"
OUT_DIR = Path("/out") / OUT_NAME
EXPECTED_FILE_HASHES = {
    "examples/logic_copilot/logic/translation.py": "d95dbded293eaa7e8669f7d092c2e7497240eac18225d241ebc27c2fdf417fbd",
    "examples/logic_copilot/logic/synth_dataset.py": "c6f43d0103b0e5a81128507c6668362a530d3e89610bc0328ded0fcf41c0a3b8",
    "examples/logic_copilot/train/train_lora.py": "8d32940146c02521ac63bf13b1df7cd8b85b4a1ba45755ab61e21c0e3c7cbe91",
}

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
        "transformers>=4.57.0,<5",
        "accelerate==1.1.1",
        "peft>=0.13",
        "huggingface_hub>=0.34.0,<1",
        "safetensors>=0.4.5",
        "numpy<2.3",
        "pyyaml>=6.0",
        "cryptography>=42.0",
        "xgrammar>=0.1.10",
        "z3-solver>=4.12",
    )
    .env({"PYTHONPATH": "/root/open-neural-bus"})
    .add_local_dir(
        str(REPO_ROOT),
        remote_path="/root/open-neural-bus",
        copy=True,
        ignore=_ignore_build_path,
    )
    .run_commands("pip install --no-deps -e /root/open-neural-bus")
)

app = modal.App("onb-logic-copilot-v6-train-cont")


def _verify_pinned_sources() -> dict:
    root = Path("/root/open-neural-bus")
    seen = {}
    for rel, expected in EXPECTED_FILE_HASHES.items():
        path = root / rel
        if not path.is_file():
            raise FileNotFoundError(f"pinned source missing in image: {rel}")
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(
                f"pinned source hash mismatch for {rel}: {actual} != {expected}"
            )
        seen[rel] = actual
    init_file = Path(INIT_VOLUME_DIR) / "adapter_model.safetensors"
    if not init_file.is_file():
        raise FileNotFoundError(f"init adapter missing: {init_file}")
    init_sha = hashlib.sha256(init_file.read_bytes()).hexdigest()
    if init_sha != INIT_ADAPTER_MODEL_SHA256:
        raise ValueError(
            f"init adapter hash mismatch: {init_sha} != {INIT_ADAPTER_MODEL_SHA256}"
        )
    seen["init_adapter_model.safetensors"] = init_sha
    return {"all_hashes_match": True, "files": seen}


@app.function(
    image=_IMAGE,
    gpu="L4",
    cpu=4,
    memory=24576,
    timeout=600,
    volumes={
        "/root/.cache/huggingface": _HF_VOLUME,
        "/out": _OUT_VOLUME,
    },
)
def run_train_cont() -> dict:
    started = time.time()
    pinned = _verify_pinned_sources()
    out_logs = Path("/tmp/v6_cont_train_logs")
    out_logs.mkdir(parents=True, exist_ok=True)
    adapter_dir = Path("/tmp/logic_lora_cont")
    if adapter_dir.exists():
        shutil.rmtree(adapter_dir)
    train_cmd = [
        "python",
        "examples/logic_copilot/train/train_lora.py",
        "--model", MODEL,
        "--out-dir", str(adapter_dir),
        "--init-adapter-dir", INIT_VOLUME_DIR,
        "--device", "cuda",
        "--dtype", "bfloat16",
        "--seed", "20261227",
        "--rank", "16",
        "--alpha", "32",
        "--epochs", "1",
        "--batch-size", "16",
        "--lr", "3e-4",
        "--max-train-seconds", str(MAX_TRAIN_SECONDS),
        "--max-seq-len", "1024",
        "--val-threshold", "0.96",
        "--val-gen-sample-per-op", "2",
    ]
    t_train0 = time.time()
    train_log_path = out_logs / "train_lora.log"
    with train_log_path.open("w", encoding="utf-8") as fh:
        proc = subprocess.run(
            train_cmd, check=False, cwd="/root/open-neural-bus",
            stdout=fh, stderr=subprocess.STDOUT,
        )
    train_elapsed = round(time.time() - t_train0, 2)
    manifest = None
    manifest_path = adapter_dir / "training_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    adapter_files = sorted(
        p.name for p in adapter_dir.iterdir() if p.is_file()
    ) if adapter_dir.is_dir() else []
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if adapter_dir.is_dir():
        dst = OUT_DIR / "logic_lora"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(adapter_dir, dst)
    if train_log_path.is_file():
        shutil.copy2(train_log_path, OUT_DIR / "train_lora.log")
    try:
        _OUT_VOLUME.commit()
    except Exception as exc:
        print(f"[warn] volume commit failed: {exc}", flush=True)
    elapsed = round(time.time() - started, 2)
    return {
        "elapsed_sec": elapsed,
        "train_elapsed_sec": train_elapsed,
        "returncode": int(proc.returncode),
        "adapter_files": adapter_files,
        "train_manifest": manifest,
        "pinned": pinned,
        "train_log_tail": (
            train_log_path.read_text(encoding="utf-8")[-6000:]
            if train_log_path.is_file() else ""
        ),
    }


def _spend_usd(elapsed_sec: float) -> float:
    mins = float(elapsed_sec) / 60.0
    return round(max(0.02, mins * GPU_RATE_PER_MIN), 2)


def _download_volume_artifacts() -> Path:
    tmp = Path("/tmp/opencode/modal_v6_train_cont_out")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["modal", "volume", "get", "onb-moe-out", OUT_NAME, str(tmp)],
        check=False,
    )
    base = tmp / OUT_NAME
    if not base.is_dir():
        base = tmp
    return base


@app.local_entrypoint()
def main() -> None:
    budget_path = REPO_ROOT / ".modal_budget.json"
    budget = json.loads(budget_path.read_text(encoding="utf-8"))
    used = float(budget.get("used_usd", 0.0))
    limit = float(budget.get("limit_usd", 30.0))
    extra = float(budget.get("additional_budget_usd", 0.0))
    effective_limit = limit + extra
    remaining = round(effective_limit - used, 2)
    print(json.dumps({
        "budget_before": {
            "used_usd": used,
            "effective_limit_usd": effective_limit,
            "remaining_usd": remaining,
            "estimated_gpu_usd": ESTIMATED_GPU_USD,
            "task_run_cap_usd": TASK_RUN_CAP_USD,
        }
    }), flush=True)
    if used + ESTIMATED_GPU_USD >= effective_limit:
        raise SystemExit("refusing to launch: budget exhausted")
    if ESTIMATED_GPU_USD > TASK_RUN_CAP_USD:
        raise SystemExit("refusing to launch: estimated run exceeds cont cap")

    result = run_train_cont.remote()
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    elapsed = float(result.get("elapsed_sec", 0.0))
    gpu_usd = _spend_usd(elapsed)
    manifest = result.get("train_manifest") or {}
    val_tf = manifest.get("val_teacher_forced") or {}
    val_gen = manifest.get("val_constrained_sample") or {}
    summary = {
        "val_teacher_forced_exact": val_tf.get("exact_accuracy"),
        "val_teacher_forced_correct": val_tf.get("exact_correct"),
        "val_teacher_forced_n": val_tf.get("n"),
        "val_constrained_exact": val_gen.get("exact_accuracy"),
        "val_threshold_met": manifest.get("val_threshold_met"),
        "epochs_completed": manifest.get("epochs_completed"),
        "steps_done": manifest.get("steps_done"),
        "merged": manifest.get("merged"),
        "layers_to_transform": manifest.get("layers_to_transform"),
        "train_examples": manifest.get("train_examples"),
        "val_examples_single": manifest.get("val_examples_single"),
        "encode_stats_train": manifest.get("encode_stats_train"),
        "encode_stats_val": manifest.get("encode_stats_val"),
        "init_adapter_dir": manifest.get("init_adapter_dir"),
    }
    entry = {
        "utc": now,
        "app": "onb-logic-copilot-v6-train-cont",
        "app_id": None,
        "gpu": "L4",
        "mins": round(elapsed / 60.0, 2),
        "elapsed_sec": elapsed,
        "estimated_usd": gpu_usd,
        "usd": gpu_usd,
        "model": MODEL,
        "result": json.dumps(summary, sort_keys=True),
    }
    budget["runs"] = list(budget.get("runs", [])) + [entry]
    budget["used_usd"] = round(used + gpu_usd, 2)
    budget["logic_copilot_used_usd"] = round(
        float(budget.get("logic_copilot_used_usd", 0.0)) + gpu_usd, 2
    )
    budget_path.write_text(json.dumps(budget, indent=2) + "\n", encoding="utf-8")

    base = _download_volume_artifacts()
    adapter_src = base / "logic_lora"
    accepted = bool(
        result.get("returncode") == 0
        and manifest.get("val_threshold_met")
        and float(val_tf.get("exact_accuracy", 0.0)) >= 0.96
        and adapter_src.is_dir()
    )
    if accepted:
        if ADAPTER_LOCAL_DIR.exists():
            shutil.rmtree(ADAPTER_LOCAL_DIR)
        shutil.copytree(adapter_src, ADAPTER_LOCAL_DIR)
        lm = ADAPTER_LOCAL_DIR / "training_manifest.json"
        if lm.is_file():
            TRAIN_MANIFEST.write_text(lm.read_text(encoding="utf-8"), encoding="utf-8")
    Path("/tmp/opencode/modal_v6_train_cont_result.json").write_text(
        json.dumps({
            "elapsed_sec": elapsed,
            "gpu_usd": gpu_usd,
            "accepted": accepted,
            "summary": summary,
            "ledger": {
                "used_usd": budget["used_usd"],
                "logic_copilot_used_usd": budget.get("logic_copilot_used_usd"),
                "remaining_usd": round(effective_limit - budget["used_usd"], 2),
            },
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "elapsed_sec": elapsed,
        "logged_run_usd": gpu_usd,
        "accepted": accepted,
        "ledger": {
            "used_usd": budget["used_usd"],
            "logic_copilot_used_usd": budget.get("logic_copilot_used_usd"),
            "remaining_usd": round(effective_limit - budget["used_usd"], 2),
        },
        "summary": summary,
    }, indent=2), flush=True)
    if result.get("train_log_tail"):
        print("[train log tail]\n" + str(result["train_log_tail"]), flush=True)
    if not accepted:
        raise SystemExit(
            "continuation failed val threshold (>=0.96) or returncode; adapter not updated"
        )


if __name__ == "__main__":
    main()
