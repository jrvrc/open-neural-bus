#!/usr/bin/env python3
"""Budgeted Modal L4 rerun: 5-puzzle verification with ``sort_keys=False`` fix.

No training: evaluates the saved, signed-cartridge unmerged Layer-L LoRA adapter
and the property-order XGrammar fix (code from commit ``0a453e6``) on the exact
same 5 held-out puzzles (3x3, 4x4, 5x5, 5x6, 6x6).  Task spend cap: $0.15.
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
REPORT_JSON = EVAL / "benchmark_v4_qwen2.5_1.5b_lora_modal_rerun.json"
REPORT_MD = EVAL / "benchmark_v4_qwen2.5_1.5b_lora_modal_rerun.md"
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
TASK_RUN_CAP_USD = 0.15
ESTIMATED_GPU_USD = 0.15
GPU_RATE_PER_MIN = 0.05  # conservative L4 ledger convention
SOURCE_COMMIT = "0a453e6d6adc50e3738846e5a5dbcd41a864e0e3"
EXPECTED_FILE_HASHES = {
    "onb/backends/constrained_json.py": "6ebd0786d9189e26859ae129b5f5df528b2924f88706f227fad2a8c73ca7a915",
    "examples/logic_copilot/benchmark.py": "b5b9ed0c4776bac6c99888c052c832f12f4edba9ae5a8c4a15fa2c2c2b01b4f2",
    "examples/logic_copilot/logic/translation.py": "0b2af5c1d29b5951aa2a1540f6e56887f382ed8aa20cc1340e3bf3ed603b4c14",
    "examples/logic_copilot/logic/controller.py": "121ea262e5e272a7acf83d00ba2f06e2f326516cda5c50c3b082851bda31d910",
    "examples/logic_copilot/cartridge.yaml": "d179327adc5879273f2f791cad2cdb289a5d9a6898fdfbf338467c444b333bd0",
    "examples/logic_copilot/adapters/logic_lora/adapter_config.json": "b1ab026a39ea5e3db83e322eb97c12e614c554a9c6082673c612660d209aa605",
    "examples/logic_copilot/adapters/logic_lora/adapter_model.safetensors": "98e34ac0b043884002b71e6e2add09d3a21b455caf6c901dbd67c2f1edae3d86",
}

_HF_VOLUME = modal.Volume.from_name("onb-hf-cache", create_if_missing=True)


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

app = modal.App("onb-logic-copilot-v4-rerun")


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
    fix_text = (root / "onb/backends/constrained_json.py").read_text(encoding="utf-8")
    if "sort_keys=False" not in fix_text:
        raise ValueError("XGrammar property-order fix (sort_keys=False) not present")
    return {"source_commit": SOURCE_COMMIT, "all_hashes_match": True, "files": seen}


@app.function(
    image=_IMAGE,
    gpu="L4",
    cpu=4,
    memory=24576,
    timeout=210,
    volumes={"/root/.cache/huggingface": _HF_VOLUME},
)
def run_eval_only() -> dict:
    started = time.time()
    pinned = _verify_pinned_sources()
    report_json_path = Path("/tmp/bench_v4_rerun.json")
    report_md_path = Path("/tmp/bench_v4_rerun.md")
    log_path = Path("/tmp/bench_v4_rerun.log")
    cmd = [
        "python",
        "examples/logic_copilot/benchmark.py",
        "--model", MODEL,
        "--device", "cuda",
        "--dtype", "bfloat16",
        "--translator", "model",
        "--translation-mode", "per_clue",
        "--lora-adapter", "cartridge",
        "--baseline", "direct,cot",
        "--sizes", "3x3,4x4,5x5,5x6,6x6",
        "--per-size", "1",
        "--out-json", str(report_json_path),
        "--out-md", str(report_md_path),
    ]
    t0 = time.time()
    with log_path.open("w", encoding="utf-8") as fh:
        proc = subprocess.run(
            cmd, check=False, cwd="/root/open-neural-bus",
            stdout=fh, stderr=subprocess.STDOUT,
        )
    elapsed = round(time.time() - started, 2)
    report = (
        json.loads(report_json_path.read_text(encoding="utf-8"))
        if report_json_path.is_file()
        else None
    )
    md = (
        report_md_path.read_text(encoding="utf-8")
        if report_md_path.is_file()
        else ""
    )
    log_tail = log_path.read_text(encoding="utf-8")[-6000:] if log_path.is_file() else ""
    return {
        "elapsed_sec": elapsed,
        "bench_elapsed_sec": round(time.time() - t0, 2),
        "returncode": int(proc.returncode),
        "cmd": cmd,
        "pinned": pinned,
        "report": report,
        "report_md": md,
        "log_tail": log_tail,
    }


def _spend_usd(elapsed_sec: float) -> float:
    mins = float(elapsed_sec) / 60.0
    return round(max(0.02, mins * GPU_RATE_PER_MIN), 2)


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
            "limit_usd": limit,
            "additional_budget_usd": extra,
            "effective_limit_usd": effective_limit,
            "remaining_usd": remaining,
            "estimated_gpu_usd": ESTIMATED_GPU_USD,
            "task_run_cap_usd": TASK_RUN_CAP_USD,
        }
    }), flush=True)
    if used + ESTIMATED_GPU_USD >= effective_limit:
        raise SystemExit(
            f"refusing to launch: used {used} + estimated {ESTIMATED_GPU_USD} "
            f">= effective cap {effective_limit}"
        )
    if ESTIMATED_GPU_USD > TASK_RUN_CAP_USD:
        raise SystemExit("refusing to launch: estimated run exceeds task cap $0.15")

    result = run_eval_only.remote()
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    elapsed = float(result.get("elapsed_sec", 0.0))
    gpu_usd = _spend_usd(elapsed)
    report = result.get("report")
    if report is None:
        # Log even a failed GPU attempt honestly.
        entry = {
            "utc": now,
            "app": "onb-logic-copilot-v4-rerun",
            "app_id": None,
            "gpu": "L4",
            "mins": round(elapsed / 60.0, 2),
            "elapsed_sec": elapsed,
            "estimated_usd": gpu_usd,
            "usd": gpu_usd,
            "model": MODEL,
            "source_commit": SOURCE_COMMIT,
            "result": (
                f"FAIL returncode={result.get('returncode')} after {elapsed}s; "
                "no report produced"
            ),
        }
        budget["runs"] = list(budget.get("runs", [])) + [entry]
        budget["used_usd"] = round(used + gpu_usd, 2)
        budget["logic_copilot_used_usd"] = round(
            float(budget.get("logic_copilot_used_usd", 0.0)) + gpu_usd, 2
        )
        budget_path.write_text(json.dumps(budget, indent=2) + "\n", encoding="utf-8")
        print(result.get("log_tail", ""), flush=True)
        raise SystemExit(
            f"no benchmark report produced; rc={result.get('returncode')}; "
            f"logged ${gpu_usd:.2f}"
        )

    cop = report.get("copilot") or {}
    pc = cop.get("per_clue_accuracy") or {}
    pc_init = pc.get("initial") or {}
    pc_final = pc.get("final") or {}
    div = cop.get("repair_diversity") or {}
    idle_fpr = report.get("idle_fpr") or {}
    drift = report.get("idle_drift") or {}
    summary = (
        f"logic_copilot v4 rerun (source {SOURCE_COMMIT[:7]}, XGrammar "
        f"property-order fix): copilot={cop.get('correct')}/{cop.get('n')} "
        f"({100.0 * float(cop.get('accuracy', 0.0)):.1f}%), "
        f"taxonomy={cop.get('failure_taxonomy')}, "
        f"initial={cop.get('initial_statuses')}, "
        f"per_clue_initial={pc_init.get('correct')}/{pc_init.get('total')}, "
        f"per_clue_final={pc_final.get('correct')}/{pc_final.get('total')}, "
        f"repair_hops={(cop.get('repair_hops') or {}).get('total')}, "
        f"repeated_rejections={div.get('repeated_patch_rejections')}, "
        f"idle_fpr={(idle_fpr.get('false_fires'))}/{idle_fpr.get('n')}, "
        f"idle_drift={drift.get('max_loss_diff')}"
    )
    entry = {
        "utc": now,
        "app": "onb-logic-copilot-v4-rerun",
        "app_id": None,
        "gpu": "L4",
        "mins": round(elapsed / 60.0, 2),
        "elapsed_sec": elapsed,
        "bench_elapsed_sec": result.get("bench_elapsed_sec"),
        "estimated_usd": gpu_usd,
        "usd": gpu_usd,
        "model": MODEL,
        "source_commit": SOURCE_COMMIT,
        "fix": "onb/backends/constrained_json.py sort_keys=False",
        "result": summary,
    }
    budget["runs"] = list(budget.get("runs", [])) + [entry]
    budget["used_usd"] = round(used + gpu_usd, 2)
    budget["logic_copilot_used_usd"] = round(
        float(budget.get("logic_copilot_used_usd", 0.0)) + gpu_usd, 2
    )
    budget_path.write_text(json.dumps(budget, indent=2) + "\n", encoding="utf-8")

    EVAL.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if result.get("report_md"):
        REPORT_MD.write_text(result["report_md"], encoding="utf-8")
    Path("/tmp/opencode/modal_v4_rerun_result.json").write_text(
        json.dumps({
            "elapsed_sec": elapsed,
            "bench_elapsed_sec": result.get("bench_elapsed_sec"),
            "returncode": result.get("returncode"),
            "pinned": result.get("pinned"),
            "log_tail": result.get("log_tail"),
            "gpu_usd": gpu_usd,
            "summary": summary,
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    if result.get("log_tail"):
        print("[bench log tail]\n" + result["log_tail"], flush=True)
    print(json.dumps({
        "returncode": result.get("returncode"),
        "pinned": result.get("pinned"),
        "elapsed_sec": elapsed,
        "bench_elapsed_sec": result.get("bench_elapsed_sec"),
        "logged_run_usd": gpu_usd,
        "used_usd": budget["used_usd"],
        "logic_copilot_used_usd": budget.get("logic_copilot_used_usd"),
        "remaining_usd": round(effective_limit - budget["used_usd"], 2),
    }, indent=2), flush=True)
    print(f"[LOGIC_COPILOT_V4_RERUN] {summary}", flush=True)


if __name__ == "__main__":
    main()
