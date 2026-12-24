#!/usr/bin/env python3
"""Budgeted Modal L4 train for the two unmerged ZebraLogic swarm adapters.

Trains the tiny ``r=8`` Layer-L LoRAs (layers ``17..27``, ``q_proj``/``v_proj``,
never merged) for:

* Inverse Verifier (single-token YES/NO; gate: >=92% hard-negative rejection at
  <=5% false alarm on held-out synthetic val);
* Parser B (diverse single-clue translator; gate: >=95% synthetic-val exact).

Artifacts are written to explicit Volume paths under ``/out`` (never ``/tmp``);
the local wrapper downloads them into
``examples/logic_copilot/adapters/swarm_{verifier,parser_b}_lora`` and updates
the budget ledger.  Task train cap ``<= $0.65``; swarm task total cap ``<= $1.65``.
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
PARSER_B_LOCAL_DIR = ADAPTER_ROOT / "swarm_parser_b_lora"
TRAIN_SUMMARY_LOCAL = EVAL / "swarm_adapters_training_summary.json"
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
SWARM_TASK_CAP_USD = 1.65
TRAIN_CAP_USD = 0.65
ESTIMATED_GPU_USD = 0.45
GPU_RATE_PER_MIN = 0.05
OUT_NAME = "logic_copilot_swarm_train"
OUT_DIR = Path("/out") / OUT_NAME
EXPECTED_FILE_HASHES = {
    "examples/logic_copilot/logic/swarm_synth.py": "c0ceed41c16610fb5ba0359268c67a76b4ddd0af9167a86410ed3f10180a322f",
    "examples/logic_copilot/swarm.py": "61bebdf6916361afc2806b6b210d4b5177993e1a521e115a4f5ac1457ea3a67b",
    "examples/logic_copilot/train/train_swarm_adapters.py": "ce1d78232a545a31368665e30887662f6d6ef566fb11b639e603511e4afe31b0",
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

app = modal.App("onb-logic-copilot-swarm-train")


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
    train_src = (root / "examples/logic_copilot/train/train_swarm_adapters.py").read_text(
        encoding="utf-8"
    )
    if "hard_negative_rejection" not in train_src or "0.92" not in train_src:
        raise ValueError("verifier gate missing from training script")
    if "0.95" not in train_src:
        raise ValueError("Parser B gate missing from training script")
    return {"all_hashes_match": True, "files": seen}


@app.function(
    image=_IMAGE,
    gpu="L4",
    cpu=4,
    memory=24576,
    timeout=1200,
    volumes={
        "/root/.cache/huggingface": _HF_VOLUME,
        "/out": _OUT_VOLUME,
    },
)
def run_train_swarm() -> dict:
    started = time.time()
    pinned = _verify_pinned_sources()
    adapters_dir = OUT_DIR / "adapters"
    adapters_dir.mkdir(parents=True, exist_ok=True)
    log_path = OUT_DIR / "train_swarm_adapters.log"
    cmd = [
        "python",
        "examples/logic_copilot/train/train_swarm_adapters.py",
        "--model", MODEL,
        "--out-root", str(adapters_dir),
        "--only", "both",
        "--device", "cuda",
        "--dtype", "bfloat16",
        "--seed", "20261230",
        "--rank", "8",
        "--alpha", "16",
        "--epochs", "2",
        "--batch-size", "16",
        "--max-seq-len", "768",
        "--max-train-seconds-verifier", "190",
        "--max-train-seconds-parser-b", "250",
        "--val-gen-sample-per-op", "4",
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
    summary_path = adapters_dir / "summary.json"
    summary = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if summary_path.is_file()
        else None
    )
    artifact_files = {}
    for role in ("verifier", "parser_b"):
        d = adapters_dir / role
        artifact_files[role] = (
            sorted(p.name for p in d.iterdir() if p.is_file()) if d.is_dir() else []
        )
    tail = ""
    if log_path.is_file():
        tail = log_path.read_text(encoding="utf-8")[-8000:]
    return {
        "elapsed_sec": round(time.time() - started, 2),
        "returncode": int(proc.returncode),
        "pinned": pinned,
        "summary": summary,
        "artifact_files": artifact_files,
        "artifact_dir": str(adapters_dir),
        "log_tail": tail,
    }


def _spend_usd(elapsed_sec: float) -> float:
    mins = float(elapsed_sec) / 60.0
    return round(max(0.02, mins * GPU_RATE_PER_MIN), 2)


def _download_volume_artifacts() -> Path:
    tmp = Path("/tmp/opencode/modal_swarm_train_out")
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
            "estimated_gpu_usd": ESTIMATED_GPU_USD,
        }
    }), flush=True)
    if swarm_used + ESTIMATED_GPU_USD > swarm_cap:
        raise SystemExit("refusing to launch: swarm task cap would be exceeded")
    if swarm_train_used + ESTIMATED_GPU_USD > train_cap:
        raise SystemExit("refusing to launch: swarm train cap would be exceeded")
    if swarm_used + ESTIMATED_GPU_USD > available:
        raise SystemExit("refusing to launch: available Modal balance would be exceeded")

    result = run_train_swarm.remote()
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    elapsed = float(result.get("elapsed_sec", 0.0))
    gpu_usd = _spend_usd(elapsed)
    summary = result.get("summary") or {}
    manifests = summary.get("manifests") or {}
    verifier_m = manifests.get("verifier") or {}
    parser_b_m = manifests.get("parser_b") or {}
    verifier_val = verifier_m.get("validation") or {}
    parser_b_tf = parser_b_m.get("val_teacher_forced") or {}
    parser_b_gen = parser_b_m.get("val_constrained_sample") or {}
    compact_summary = {
        "all_gates_met": summary.get("all_gates_met"),
        "merged": summary.get("merged"),
        "rank": summary.get("rank"),
        "alpha": summary.get("alpha"),
        "layers_to_transform": summary.get("layers_to_transform"),
        "elapsed_sec": summary.get("elapsed_sec"),
        "verifier": {
            "gate_met": verifier_m.get("gate_met"),
            "merged": verifier_m.get("merged"),
            "tau_flag": verifier_m.get("tau_flag"),
            "hard_negative_rejection": verifier_val.get("hard_negative_rejection"),
            "false_alarm_rate": verifier_val.get("false_alarm_rate"),
            "raw_accuracy_at_0_5": verifier_val.get("raw_accuracy_at_0_5"),
            "epochs_completed": verifier_m.get("epochs_completed"),
            "train_examples": verifier_m.get("train_examples"),
            "val_examples": verifier_m.get("val_examples"),
            "base_layers_0_16_unchanged": verifier_m.get("base_layers_0_16_unchanged"),
            "zero_leakage": (verifier_m.get("synthetic_dataset") or {}).get("zero_leakage"),
        },
        "parser_b": {
            "gate_met": parser_b_m.get("gate_met"),
            "merged": parser_b_m.get("merged"),
            "val_teacher_forced_exact": parser_b_tf.get("exact_accuracy"),
            "val_teacher_forced_correct": parser_b_tf.get("exact_correct"),
            "val_teacher_forced_n": parser_b_tf.get("n"),
            "val_constrained_exact": parser_b_gen.get("exact_accuracy"),
            "val_constrained_correct": parser_b_gen.get("exact_correct"),
            "val_constrained_n": parser_b_gen.get("n"),
            "epochs_completed": parser_b_m.get("epochs_completed"),
            "train_examples": parser_b_m.get("train_examples"),
            "val_examples": parser_b_m.get("val_examples"),
            "base_layers_0_16_unchanged": parser_b_m.get("base_layers_0_16_unchanged"),
            "zero_leakage": (parser_b_m.get("synthetic_dataset") or {}).get("zero_leakage"),
        },
    }
    entry = {
        "utc": now,
        "app": "onb-logic-copilot-swarm-train",
        "app_id": None,
        "gpu": "L4",
        "mins": round(elapsed / 60.0, 2),
        "elapsed_sec": elapsed,
        "estimated_usd": gpu_usd,
        "usd": gpu_usd,
        "model": MODEL,
        "train_run_cap_usd": round(train_cap - swarm_train_used, 2),
        "result": json.dumps(compact_summary, sort_keys=True),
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
    adapters_src = base / "adapters"
    accepted = bool(
        result.get("returncode") == 0
        and summary.get("all_gates_met")
        and verifier_m.get("gate_met")
        and parser_b_m.get("gate_met")
        and verifier_m.get("merged") is False
        and parser_b_m.get("merged") is False
        and float(verifier_val.get("hard_negative_rejection", 0.0)) >= 0.92
        and float(verifier_val.get("false_alarm_rate", 1.0)) <= 0.05
        and float(parser_b_tf.get("exact_accuracy", 0.0)) >= 0.95
        and float(parser_b_gen.get("exact_accuracy", 0.0)) >= 0.95
    )
    if accepted:
        for role, dst in (
            ("verifier", VERIFIER_LOCAL_DIR),
            ("parser_b", PARSER_B_LOCAL_DIR),
        ):
            src = adapters_src / role
            if not (src / "adapter_model.safetensors").is_file():
                raise SystemExit(f"missing trained adapter artifact: {role}")
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
        summary_src = adapters_src / "summary.json"
        if summary_src.is_file():
            TRAIN_SUMMARY_LOCAL.write_text(
                summary_src.read_text(encoding="utf-8"), encoding="utf-8"
            )
    Path("/tmp/opencode/modal_swarm_train_result.json").write_text(
        json.dumps({
            "elapsed_sec": elapsed,
            "gpu_usd": gpu_usd,
            "accepted": accepted,
            "returncode": result.get("returncode"),
            "summary": compact_summary,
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
        "summary": compact_summary,
    }, indent=2), flush=True)
    if result.get("log_tail"):
        print("[train log tail]\n" + str(result["log_tail"]), flush=True)
    if not accepted:
        raise SystemExit(
            "swarm adapter training gates not met or returncode != 0; adapters not updated"
        )


if __name__ == "__main__":
    main()
