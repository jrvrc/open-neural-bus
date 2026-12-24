#!/usr/bin/env python3
"""Budgeted Modal L4 resume for the Inverse Verifier LoRA only.

The first joint training run trained Parser B to gate (0.97 teacher-forced /
1.00 constrained on held-out synthetic validation) and saved its unmerged
adapter to the explicit Volume path ``/out/logic_copilot_swarm_train/adapters``.
Its verifier stopped mid-epoch on the 190 s time budget (181 steps, 87.2%
raw accuracy) and missed the >=92% hard-negative rejection gate at <=5% false
alarm.

This wrapper continues ONLY the verifier adapter from that exact checkpoint
with:

* cached, locally pre-tokenized synthetic train/val data on the same Volume
  (zero dataset-generation / tokenization time);
* length-bucketed batches and a layer-16 detach hook that skips useless
  backward compute through frozen layers 0..16 (mathematically identical LoRA
  gradients for layers 17..27);
* periodic held-out synthetic validation gate checks (no test data, no Arm 1
  failure labels) and early stop on gate pass.

It stays inside the remaining swarm training allocation (``<= $0.65`` total)
and the overall task cap (``<= $1.65`` total).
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
ADAPTER_ROOT = REPO_ROOT / "examples" / "logic_copilot" / "adapters"
VERIFIER_LOCAL_DIR = ADAPTER_ROOT / "swarm_verifier_lora"
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
SWARM_TASK_CAP_USD = 1.65
TRAIN_CAP_USD = 0.65
GPU_RATE_PER_MIN = 0.05
ESTIMATED_GPU_USD = 0.15
MAX_TRAIN_SECONDS = 160.0
OUT_NAME = "logic_copilot_swarm_train"
OUT_DIR = Path("/out") / OUT_NAME
CACHE_PATH = OUT_DIR / "data" / "verifier_encoded_cache.pt"
INIT_ADAPTER_DIR = OUT_DIR / "adapters" / "verifier"
OUT_ADAPTER_DIR = OUT_DIR / "adapters" / "verifier_resumed"
EXPECTED_FILE_HASHES = {
    "examples/logic_copilot/logic/swarm_synth.py": "c0ceed41c16610fb5ba0359268c67a76b4ddd0af9167a86410ed3f10180a322f",
    "examples/logic_copilot/swarm.py": "61bebdf6916361afc2806b6b210d4b5177993e1a521e115a4f5ac1457ea3a67b",
    "examples/logic_copilot/train/train_swarm_adapters.py": "a7756ce9307a7ffeade6f4bba0157471faaafc635509593ed5d9a18ea1cb6efe",
    "examples/logic_copilot/train/train_lora.py": "8d32940146c02521ac63bf13b1df7cd8b85b4a1ba45755ab61e21c0e3c7cbe91",
    "examples/logic_copilot/logic/synth_dataset.py": "b153fca1bbdef6498673666977127d992cf62a660304a916955117bfe7e29c8b",
    "examples/logic_copilot/logic/translation.py": "db701e4f0ac1f49e38635d467ea0788c6b0f01abf207b6c824abb907ed7c5f11",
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

app = modal.App("onb-logic-copilot-swarm-verifier-resume")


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
    return {"all_hashes_match": True, "files": seen}


@app.function(
    image=_IMAGE,
    gpu="L4",
    cpu=4,
    memory=24576,
    timeout=900,
    volumes={
        "/root/.cache/huggingface": _HF_VOLUME,
        "/out": _OUT_VOLUME,
    },
)
def run_resume_verifier() -> dict:
    started = time.time()
    pinned = _verify_pinned_sources()
    if not CACHE_PATH.is_file():
        raise FileNotFoundError(f"encoded verifier cache missing on Volume: {CACHE_PATH}")
    if not (INIT_ADAPTER_DIR / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(
            f"initial verifier adapter missing on Volume: {INIT_ADAPTER_DIR}"
        )
    import torch

    cache = torch.load(str(CACHE_PATH), map_location="cpu", weights_only=False)
    leak = (cache.get("dataset_stats") or {}).get("zero_leakage") or {}
    if not leak.get("ok"):
        raise ValueError("synthetic verifier cache zero-leakage report is not ok")
    for key in (
        "clue_overlap_1000",
        "entity_set_overlap_1000",
        "prompt_overlap_1000",
        "clue_overlap_count",
        "entity_set_overlap_count",
        "prompt_overlap_count",
    ):
        if int(leak.get(key, -1)) != 0:
            raise ValueError(f"verifier cache zero-leakage gate failed: {key}={leak.get(key)}")
    del cache

    OUT_ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    log_path = OUT_DIR / "train_swarm_verifier_resume.log"
    cmd = [
        "python",
        "examples/logic_copilot/train/train_swarm_adapters.py",
        "--model", MODEL,
        "--out-root", str(OUT_ADAPTER_DIR),
        "--only", "verifier",
        "--device", "cuda",
        "--dtype", "bfloat16",
        "--seed", "20261230",
        "--rank", "8",
        "--alpha", "16",
        "--epochs", "3",
        "--verifier-lr", "8e-4",
        "--batch-size", "32",
        "--max-seq-len", "768",
        "--val-batch-size", "32",
        "--gate-check-every-steps", "100",
        "--init-adapter-dir", str(INIT_ADAPTER_DIR),
        "--encoded-cache", str(CACHE_PATH),
        "--max-train-seconds-verifier", str(float(MAX_TRAIN_SECONDS)),
    ]
    with log_path.open("w", encoding="utf-8") as log_fh:
        proc = subprocess.run(
            cmd,
            check=False,
            cwd="/root/open-neural-bus",
            stdout=log_fh,
            stderr=subprocess.STDOUT,
        )
    try:
        _OUT_VOLUME.commit()
    except Exception as exc:
        print(f"[warn] volume commit failed: {exc}", flush=True)
    manifest_path = OUT_ADAPTER_DIR / "training_manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.is_file()
        else None
    )
    tail = ""
    if log_path.is_file():
        tail = log_path.read_text(encoding="utf-8")[-10000:]
    return {
        "elapsed_sec": round(time.time() - started, 2),
        "returncode": int(proc.returncode),
        "pinned": pinned,
        "manifest": manifest,
        "artifact_dir": str(OUT_ADAPTER_DIR),
        "log_tail": tail,
    }


def _spend_usd(elapsed_sec: float) -> float:
    mins = float(elapsed_sec) / 60.0
    return round(max(0.02, mins * GPU_RATE_PER_MIN), 2)


def _download_volume_artifacts() -> Path:
    tmp = Path("/tmp/opencode/modal_swarm_verifier_resume_out")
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
    swarm_cap = float(budget.get("swarm_task_cap_usd", SWARM_TASK_CAP_USD))
    train_cap = float(budget.get("swarm_train_cap_usd", TRAIN_CAP_USD))
    swarm_used = float(budget.get("swarm_used_usd", 0.0))
    swarm_train_used = float(budget.get("swarm_train_used_usd", 0.0))
    available = float(budget.get("swarm_available_usd", 3.91))
    print(json.dumps({
        "budget_before": {
            "used_usd": used,
            "effective_limit_usd": effective_limit,
            "swarm_available_usd": available,
            "swarm_used_usd": swarm_used,
            "swarm_task_cap_usd": swarm_cap,
            "swarm_train_used_usd": swarm_train_used,
            "swarm_train_cap_usd": train_cap,
            "swarm_train_remaining_usd": round(train_cap - swarm_train_used, 2),
            "estimated_gpu_usd": ESTIMATED_GPU_USD,
            "max_train_seconds": MAX_TRAIN_SECONDS,
        }
    }), flush=True)
    if swarm_used + ESTIMATED_GPU_USD > swarm_cap + 1e-9:
        raise SystemExit("refusing to launch: swarm task cap would be exceeded")
    if swarm_train_used + ESTIMATED_GPU_USD > train_cap + 1e-9:
        raise SystemExit("refusing to launch: swarm train cap would be exceeded")
    if swarm_used + ESTIMATED_GPU_USD > available + 1e-9:
        raise SystemExit("refusing to launch: available Modal balance would be exceeded")

    result = run_resume_verifier.remote()
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    elapsed = float(result.get("elapsed_sec", 0.0))
    gpu_usd = _spend_usd(elapsed)
    manifest = result.get("manifest") or {}
    validation = manifest.get("validation") or {}
    compact = {
        "adapter": "verifier",
        "gate_met": manifest.get("gate_met"),
        "merged": manifest.get("merged"),
        "tau_flag": manifest.get("tau_flag"),
        "hard_negative_rejection": validation.get("hard_negative_rejection"),
        "false_alarm_rate": validation.get("false_alarm_rate"),
        "raw_accuracy_at_0_5": validation.get("raw_accuracy_at_0_5"),
        "steps_done": manifest.get("steps_done"),
        "epochs_completed": manifest.get("epochs_completed"),
        "stop_reason": manifest.get("stop_reason"),
        "elapsed_sec": manifest.get("elapsed_sec"),
        "resumed_from": manifest.get("resumed_from"),
        "learning_rate": manifest.get("learning_rate"),
        "batch_size_manifest": manifest.get("encoded_cache_used"),
        "lower_layer_detach_hook": manifest.get("lower_layer_detach_hook"),
        "base_layers_0_16_unchanged": manifest.get("base_layers_0_16_unchanged"),
        "val_examples": manifest.get("val_examples"),
    }
    entry = {
        "utc": now,
        "app": "onb-logic-copilot-swarm-verifier-resume",
        "app_id": None,
        "gpu": "L4",
        "mins": round(elapsed / 60.0, 2),
        "elapsed_sec": elapsed,
        "estimated_usd": gpu_usd,
        "usd": gpu_usd,
        "model": MODEL,
        "train_run_cap_usd": round(train_cap - swarm_train_used, 2),
        "result": json.dumps(compact, sort_keys=True),
    }
    budget["runs"] = list(budget.get("runs", [])) + [entry]
    budget["swarm_runs"] = list(budget.get("swarm_runs", [])) + [entry]
    budget["swarm_train_runs"] = list(budget.get("swarm_train_runs", [])) + [entry]
    budget["used_usd"] = round(used + gpu_usd, 2)
    budget["logic_copilot_used_usd"] = round(
        float(budget.get("logic_copilot_used_usd", 0.0)) + gpu_usd, 2
    )
    budget["swarm_available_usd"] = available
    budget["swarm_task_cap_usd"] = swarm_cap
    budget["swarm_train_cap_usd"] = train_cap
    budget["swarm_used_usd"] = round(swarm_used + gpu_usd, 2)
    budget["swarm_train_used_usd"] = round(swarm_train_used + gpu_usd, 2)
    budget["swarm_remaining_usd"] = round(available - budget["swarm_used_usd"], 2)
    budget["swarm_task_remaining_usd"] = round(swarm_cap - budget["swarm_used_usd"], 2)
    budget["v110_smoke_remaining_usd"] = round(available - budget["swarm_used_usd"], 2)
    budget_path.write_text(json.dumps(budget, indent=2) + "\n", encoding="utf-8")

    base = _download_volume_artifacts()
    resumed_dir = base / "adapters" / "verifier_resumed"
    accepted = bool(
        manifest.get("gate_met")
        and manifest.get("merged") is False
        and float(validation.get("hard_negative_rejection", 0.0)) >= 0.92
        and float(validation.get("false_alarm_rate", 1.0)) <= 0.05
        and (resumed_dir / "adapter_model.safetensors").is_file()
    )
    if accepted:
        dst = VERIFIER_LOCAL_DIR
        if dst.exists():
            shutil.rmtree(dst)
        dst.mkdir(parents=True, exist_ok=True)
        for fname in (
            "README.md",
            "adapter_config.json",
            "adapter_model.safetensors",
            "training_manifest.json",
        ):
            src = resumed_dir / fname
            if src.is_file():
                shutil.copy2(src, dst / fname)
        # Make manifest adapter_dir local-relative for reproducibility.
        mpath = dst / "training_manifest.json"
        m = json.loads(mpath.read_text(encoding="utf-8"))
        m["adapter_dir"] = "examples/logic_copilot/adapters/swarm_verifier_lora"
        mpath.write_text(json.dumps(m, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        # Write a combined summary with the already-downloaded Parser B manifest.
        parser_b_manifest_path = ADAPTER_ROOT / "swarm_parser_b_lora" / "training_manifest.json"
        parser_b_manifest = (
            json.loads(parser_b_manifest_path.read_text(encoding="utf-8"))
            if parser_b_manifest_path.is_file()
            else {}
        )
        summary = {
            "schema": "onb.logic_swarm_adapters_summary.v1",
            "model": MODEL,
            "merged": False,
            "rank": 8,
            "alpha": 16.0,
            "layers_to_transform": list(range(17, 28)),
            "verifier": m,
            "parser_b": parser_b_manifest,
            "all_gates_met": bool(m.get("gate_met") and parser_b_manifest.get("gate_met")),
            "note": "verifier continued from first-run checkpoint; Parser B from first joint run; both unmerged r=8 layers 17..27",
        }
        (EVAL / "swarm_adapters_training_summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    result_path = Path("/tmp/opencode/modal_swarm_verifier_resume_result.json")
    result_path.write_text(
        json.dumps({
            "elapsed_sec": elapsed,
            "gpu_usd": gpu_usd,
            "accepted": accepted,
            "returncode": result.get("returncode"),
            "summary": compact,
            "ledger": {
                "used_usd": budget["used_usd"],
                "logic_copilot_used_usd": budget.get("logic_copilot_used_usd"),
                "swarm_used_usd": budget["swarm_used_usd"],
                "swarm_train_used_usd": budget["swarm_train_used_usd"],
                "swarm_remaining_usd": budget["swarm_remaining_usd"],
                "swarm_task_remaining_usd": budget["swarm_task_remaining_usd"],
                "remaining_usd": round(effective_limit - budget["used_usd"], 2),
            },
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "elapsed_sec": elapsed,
        "logged_run_usd": gpu_usd,
        "accepted": accepted,
        "returncode": result.get("returncode"),
        "ledger": {
            "used_usd": budget["used_usd"],
            "logic_copilot_used_usd": budget.get("logic_copilot_used_usd"),
            "swarm_used_usd": budget["swarm_used_usd"],
            "swarm_train_used_usd": budget["swarm_train_used_usd"],
            "swarm_remaining_usd": budget["swarm_remaining_usd"],
            "swarm_task_remaining_usd": budget["swarm_task_remaining_usd"],
        },
        "summary": compact,
    }, indent=2), flush=True)
    if result.get("log_tail"):
        print("[verifier resume log tail]\n" + str(result["log_tail"]), flush=True)
    if not accepted:
        raise SystemExit("verifier resume gate not met; adapter not updated")


if __name__ == "__main__":
    main()
