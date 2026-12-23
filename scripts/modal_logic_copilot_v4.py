#!/usr/bin/env python3
"""Budgeted Modal L4 v4 run: synthetic LoRA training + 5-puzzle verification.

One GPU container:
1. Trains a compact unmerged PEFT-format LoRA (rank 16, layers 17..27 on
   Qwen2.5-1.5B-Instruct) from the deterministic zero-leakage synthetic
   per-clue dataset, checking a held-out synthetic validation split.
2. Evaluates the exact same 5-puzzle held-out ZebraLogic matrix
   (3x3, 4x4, 5x5, 5x6, 6x6) with per-clue micro-translation + unmerged LoRA +
   dynamic XGrammar via ONB ``ComposedBackend``.

Total task spend target <= $0.45; refuses to launch beyond the task cap.
"""

from __future__ import annotations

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
REPORT_JSON = EVAL / "benchmark_v4_qwen2.5_1.5b_lora_modal.json"
REPORT_MD = EVAL / "benchmark_v4_qwen2.5_1.5b_lora_modal.md"
TRAIN_MANIFEST = EVAL / "logic_lora_training_manifest.json"
ADAPTER_LOCAL_DIR = REPO_ROOT / "examples" / "logic_copilot" / "adapters" / "logic_lora"
OUT_DIR = Path("/out/logic_copilot_v4")
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
TASK_RUN_CAP_USD = 0.45
ESTIMATED_GPU_USD = 0.34
GPU_RATE_PER_MIN = 0.05  # conservative L4 ledger convention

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

app = modal.App("onb-logic-copilot-v4")


@app.function(
    image=_IMAGE,
    cpu=2,
    memory=8192,
    timeout=600,
    volumes={"/root/.cache/huggingface": _HF_VOLUME},
)
def prefetch_model() -> dict:
    from huggingface_hub import snapshot_download

    t0 = time.time()
    path = snapshot_download(MODEL)
    try:
        _HF_VOLUME.commit()
    except Exception:
        pass
    return {"model": MODEL, "path": str(path), "elapsed_sec": round(time.time() - t0, 2)}


@app.function(
    image=_IMAGE,
    gpu="L4",
    cpu=4,
    memory=24576,
    timeout=1100,
    volumes={
        "/root/.cache/huggingface": _HF_VOLUME,
        "/out": _OUT_VOLUME,
    },
)
def run_train_and_eval() -> dict:
    started = time.time()
    out_logs = Path("/tmp/v4_logs")
    out_logs.mkdir(parents=True, exist_ok=True)
    adapter_dir = Path("/tmp/logic_lora")
    if adapter_dir.exists():
        shutil.rmtree(adapter_dir)

    train_cmd = [
        "python",
        "examples/logic_copilot/train/train_lora.py",
        "--model", MODEL,
        "--out-dir", str(adapter_dir),
        "--device", "cuda",
        "--dtype", "bfloat16",
        "--seed", "20261227",
        "--rank", "16",
        "--alpha", "32",
        "--epochs", "2",
        "--batch-size", "16",
        "--lr", "3e-4",
        "--max-train-seconds", "270",
        "--max-seq-len", "640",
        "--val-threshold", "0.95",
        "--val-gen-sample-per-op", "5",
    ]
    t_train0 = time.time()
    train_log_path = out_logs / "train_lora.log"
    with train_log_path.open("w", encoding="utf-8") as fh:
        proc_train = subprocess.run(
            train_cmd, check=False, cwd="/root/open-neural-bus",
            stdout=fh, stderr=subprocess.STDOUT,
        )
    train_elapsed = round(time.time() - t_train0, 2)
    train_manifest_path = adapter_dir / "training_manifest.json"
    train_manifest = (
        json.loads(train_manifest_path.read_text(encoding="utf-8"))
        if train_manifest_path.is_file()
        else None
    )
    adapter_files = sorted(
        p.name for p in adapter_dir.iterdir() if p.is_file()
    ) if adapter_dir.is_dir() else []

    report = None
    report_json_path = Path("/tmp/bench_v4_qwen2.5_1.5b_lora.json")
    report_md_path = Path("/tmp/bench_v4_qwen2.5_1.5b_lora.md")
    bench_cmd = [
        "python",
        "examples/logic_copilot/benchmark.py",
        "--model", MODEL,
        "--device", "cuda",
        "--dtype", "bfloat16",
        "--translator", "model",
        "--translation-mode", "per_clue",
        "--lora-adapter", str(adapter_dir),
        "--lora-adapter-name", "logic_lora",
        "--freeze-through", "16",
        "--baseline", "direct,cot",
        "--sizes", "3x3,4x4,5x5,5x6,6x6",
        "--per-size", "1",
        "--max-new-tokens", "256",
        "--baseline-max-new-tokens", "384",
        "--out-json", str(report_json_path),
        "--out-md", str(report_md_path),
    ]
    t_bench0 = time.time()
    bench_log_path = out_logs / "benchmark.log"
    with bench_log_path.open("w", encoding="utf-8") as fh:
        proc_bench = subprocess.run(
            bench_cmd, check=False, cwd="/root/open-neural-bus",
            stdout=fh, stderr=subprocess.STDOUT,
        )
    bench_elapsed = round(time.time() - t_bench0, 2)
    if report_json_path.is_file():
        report = json.loads(report_json_path.read_text(encoding="utf-8"))

    # Persist everything on the output volume.
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if adapter_dir.is_dir():
        dst_adapter = OUT_DIR / "logic_lora"
        if dst_adapter.exists():
            shutil.rmtree(dst_adapter)
        shutil.copytree(adapter_dir, dst_adapter)
    for src, name in (
        (report_json_path, "bench_v4_qwen2.5_1.5b_lora.json"),
        (report_md_path, "bench_v4_qwen2.5_1.5b_lora.md"),
        (train_log_path, "train_lora.log"),
        (bench_log_path, "benchmark.log"),
    ):
        if src.is_file():
            shutil.copy2(src, OUT_DIR / name)
    try:
        _OUT_VOLUME.commit()
    except Exception:
        pass
    return {
        "elapsed_sec": round(time.time() - started, 2),
        "train_elapsed_sec": train_elapsed,
        "bench_elapsed_sec": bench_elapsed,
        "train_returncode": int(proc_train.returncode),
        "bench_returncode": int(proc_bench.returncode),
        "adapter_files": adapter_files,
        "train_manifest": train_manifest,
        "report": report,
        "train_log_tail": train_log_path.read_text(encoding="utf-8")[-4000:] if train_log_path.is_file() else "",
        "bench_log_tail": bench_log_path.read_text(encoding="utf-8")[-4000:] if bench_log_path.is_file() else "",
    }


def _spend_usd(elapsed_sec: float) -> float:
    mins = float(elapsed_sec) / 60.0
    return round(max(0.02, mins * GPU_RATE_PER_MIN), 2)


def _download_volume_artifacts() -> None:
    try:
        import modal as _modal  # noqa: F401
        tmp = Path("/tmp/opencode/modal_v4_out")
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["modal", "volume", "get", "onb-moe-out", "logic_copilot_v4", str(tmp)],
            check=False,
        )
        base = tmp / "logic_copilot_v4"
        if not base.is_dir():
            # Some CLI versions nest under target root without dir name.
            base = tmp
        ev = base / "bench_v4_qwen2.5_1.5b_lora.json"
        if ev.is_file():
            REPORT_JSON.write_text(ev.read_text(encoding="utf-8"), encoding="utf-8")
        md = base / "bench_v4_qwen2.5_1.5b_lora.md"
        if md.is_file():
            REPORT_MD.write_text(md.read_text(encoding="utf-8"), encoding="utf-8")
        adapter_src = base / "logic_lora"
        if adapter_src.is_dir():
            if ADAPTER_LOCAL_DIR.exists():
                shutil.rmtree(ADAPTER_LOCAL_DIR)
            shutil.copytree(adapter_src, ADAPTER_LOCAL_DIR)
            manifest = ADAPTER_LOCAL_DIR / "training_manifest.json"
            if manifest.is_file():
                TRAIN_MANIFEST.write_text(
                    manifest.read_text(encoding="utf-8"), encoding="utf-8"
                )
    except Exception as exc:
        print(f"[warn] volume artifact download failed: {exc}", flush=True)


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
        raise SystemExit("refusing to launch: estimated run exceeds task cap $0.45")

    t_prefetch0 = time.time()
    prefetch = prefetch_model.remote()
    prefetch_elapsed = round(time.time() - t_prefetch0, 2)
    result = run_train_and_eval.remote()

    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    entries = []
    total_usd = 0.0
    prefetch_usd = 0.01
    total_usd += prefetch_usd
    entries.append({
        "utc": now,
        "app": "onb-logic-copilot-v4",
        "app_id": None,
        "gpu": "none (CPU HF cache prefetch)",
        "mins": round(prefetch_elapsed / 60.0, 2),
        "elapsed_sec": prefetch_elapsed,
        "estimated_usd": prefetch_usd,
        "usd": prefetch_usd,
        "result": f"prefetched {prefetch.get('model')}",
    })
    gpu_elapsed = float(result.get("elapsed_sec", 0.0))
    gpu_usd = _spend_usd(gpu_elapsed)
    total_usd += gpu_usd
    train_manifest = result.get("train_manifest") or {}
    report = result.get("report") or {}
    cop = (report.get("copilot") or {})
    summary = (
        f"logic_copilot v4 Qwen2.5-1.5B per-clue + unmerged LoRA + XGrammar: "
        f"copilot={cop.get('correct')}/{cop.get('n')} "
        f"({100.0 * float(cop.get('accuracy', 0.0)):.1f}%), "
        f"taxonomy={cop.get('failure_taxonomy')}, "
        f"initial={cop.get('initial_statuses')}, "
        f"per_clue={((cop.get('per_clue_accuracy') or {}).get('final'))}, "
        f"tokens_per_clue={((cop.get('tokens_per_clue') or {}).get('initial_mean_per_clue'))}, "
        f"val_synthetic={((train_manifest.get('val_teacher_forced') or {}).get('exact_accuracy'))}, "
        f"val_constrained={((train_manifest.get('val_constrained_sample') or {}).get('exact_accuracy'))}, "
        f"idle_fpr={((report.get('idle_fpr') or {}).get('false_fire_rate'))}, "
        f"idle_drift={((report.get('idle_drift') or {}).get('max_loss_diff'))}"
    )
    entries.append({
        "utc": now,
        "app": "onb-logic-copilot-v4",
        "app_id": None,
        "gpu": "L4",
        "mins": round(gpu_elapsed / 60.0, 2),
        "elapsed_sec": gpu_elapsed,
        "train_elapsed_sec": result.get("train_elapsed_sec"),
        "bench_elapsed_sec": result.get("bench_elapsed_sec"),
        "estimated_usd": round(gpu_usd, 2),
        "usd": gpu_usd,
        "model": MODEL,
        "result": summary,
    })
    budget["runs"] = list(budget.get("runs", [])) + entries
    budget["used_usd"] = round(used + total_usd, 2)
    budget["logic_copilot_used_usd"] = round(
        float(budget.get("logic_copilot_used_usd", 0.0)) + total_usd, 2
    )
    budget_path.write_text(json.dumps(budget, indent=2) + "\n", encoding="utf-8")

    if report:
        REPORT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if result.get("train_manifest"):
        TRAIN_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
        TRAIN_MANIFEST.write_text(
            json.dumps(result["train_manifest"], indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    _download_volume_artifacts()
    if result.get("bench_log_tail"):
        print("[bench log tail]\n" + result["bench_log_tail"], flush=True)
    if result.get("train_log_tail"):
        print("[train log tail]\n" + result["train_log_tail"], flush=True)
    print(json.dumps({
        "train_returncode": result.get("train_returncode"),
        "bench_returncode": result.get("bench_returncode"),
        "adapter_files": result.get("adapter_files"),
        "val_threshold_met": train_manifest.get("val_threshold_met"),
        "gpu_elapsed_sec": gpu_elapsed,
        "train_elapsed_sec": result.get("train_elapsed_sec"),
        "bench_elapsed_sec": result.get("bench_elapsed_sec"),
        "prefetch_elapsed_sec": prefetch_elapsed,
        "logged_task_usd": round(total_usd, 2),
        "used_usd": budget["used_usd"],
        "remaining_usd": round(effective_limit - budget["used_usd"], 2),
    }, indent=2), flush=True)
    print(f"[LOGIC_COPILOT_V4_MODAL] {summary}", flush=True)
    if not report:
        raise SystemExit(f"no benchmark report produced; rc train={result.get('train_returncode')} bench={result.get('bench_returncode')}")


if __name__ == "__main__":
    main()
