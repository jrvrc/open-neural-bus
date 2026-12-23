#!/usr/bin/env python3
"""Budgeted Modal T4 benchmark for ``onb-logic-copilot`` on frozen Qwen2.5-1.5B.

Runs the honest held-out ZebraLogic subset (3x3..6x6, 5 puzzles) with:
- Baseline A direct and CoT generation
- Baseline B frozen host + logic_intent + Constrained JSON AST + deterministic Z3

Writes ``examples/logic_copilot/eval/benchmark_qwen2.5_1.5b_modal.json`` and
updates ``.modal_budget.json``.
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
REPORT_LOCAL = REPO_ROOT / "examples" / "logic_copilot" / "eval" / "benchmark_qwen2.5_1.5b_modal.json"
OUT_DIR = Path("/out/logic_copilot_benchmark")
ESTIMATED_USD = 0.25
TASK_RUN_CAP_USD = 0.25

_HF_VOLUME = modal.Volume.from_name("onb-hf-cache", create_if_missing=True)
_OUT_VOLUME = modal.Volume.from_name("onb-moe-out", create_if_missing=True)


def _ignore_build_path(path: Path) -> bool:
    skip = {
        ".git", ".venv", "__pycache__", "dist", "kaggle_out", "kaggle_runner",
        "open_neural_bus.egg-info", ".pytest_cache", "demo_assets", "spaces",
        "examples/logic_copilot/host_profile.pt" if False else "__never__",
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

app = modal.App("onb-logic-copilot-benchmark")


@app.function(
    image=_IMAGE,
    gpu="T4",
    cpu=4,
    memory=16384,
    timeout=1800,
    volumes={
        "/root/.cache/huggingface": _HF_VOLUME,
        "/out": _OUT_VOLUME,
    },
)
def run_logic_benchmark() -> dict:
    started = time.time()
    out_json = Path("/tmp/logic_copilot_benchmark.json")
    out_md = Path("/tmp/logic_copilot_benchmark.md")
    proc = subprocess.run(
        [
            "python",
            "examples/logic_copilot/benchmark.py",
            "--model", "Qwen/Qwen2.5-1.5B-Instruct",
            "--device", "cuda",
            "--dtype", "float16",
            "--translator", "model",
            "--baseline", "direct,cot",
            "--sizes", "3x3,4x4,5x5,5x6,6x6",
            "--per-size", "1",
            "--max-new-tokens", "1024",
            "--baseline-max-new-tokens", "384",
            "--out-json", str(out_json),
            "--out-md", str(out_md),
        ],
        check=False,
        cwd="/root/open-neural-bus",
    )
    if not out_json.is_file():
        raise RuntimeError(
            f"logic_copilot benchmark failed rc={proc.returncode} with no report"
        )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(out_json, OUT_DIR / "logic_copilot_benchmark.json")
    if out_md.is_file():
        shutil.copy2(out_md, OUT_DIR / "logic_copilot_benchmark.md")
    try:
        _OUT_VOLUME.commit()
    except Exception:
        pass
    report = json.loads(out_json.read_text(encoding="utf-8"))
    return {
        "elapsed_sec": round(time.time() - started, 2),
        "subprocess_returncode": int(proc.returncode),
        "report": report,
    }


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
            "estimated_run_usd": ESTIMATED_USD,
        }
    }), flush=True)
    if used + ESTIMATED_USD >= effective_limit:
        raise SystemExit(
            f"refusing to launch: used {used} + estimated {ESTIMATED_USD} "
            f">= effective cap {effective_limit}"
        )
    if ESTIMATED_USD > TASK_RUN_CAP_USD:
        raise SystemExit("refusing to launch: estimated run exceeds task cap $0.25")
    result = run_logic_benchmark.remote()
    REPORT_LOCAL.parent.mkdir(parents=True, exist_ok=True)
    REPORT_LOCAL.write_text(
        json.dumps(result["report"], indent=2) + "\n", encoding="utf-8"
    )
    elapsed_sec = float(result.get("elapsed_sec") or 0.0)
    mins = round(elapsed_sec / 60.0, 2)
    # T4 on Modal billed ~$0.04/min based on prior logged runs; include a small
    # minimum for image/build startup.
    usd = round(max(0.02, mins * 0.04), 2)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    report = result["report"]
    repair = report['copilot'].get('repair_hops', {})
    tokens = report['copilot'].get('generated_tokens', {})
    summary = (
        f"logic_copilot compact-v2 benchmark: copilot={report['copilot']['correct']}/"
        f"{report['copilot']['n']} ({100.0 * report['copilot']['accuracy']:.1f}%), "
        f"taxonomy={report['copilot']['failure_taxonomy']}, "
        f"initial={report['copilot'].get('initial_statuses')}, "
        f"repair_hops={repair.get('total')}, "
        f"tokens_mean={round(float(tokens.get('mean', 0.0)), 1)}, "
        f"baselines={ {k: round(v['accuracy'], 3) for k, v in report.get('baselines', {}).items()} }, "
        f"idle_fpr={report.get('idle_fpr', {}).get('false_fire_rate') if report.get('idle_fpr') else None}"
    )
    entry = {
        "utc": now,
        "app": "onb-logic-copilot-benchmark",
        "app_id": None,
        "gpu": "T4",
        "mins": mins,
        "elapsed_sec": elapsed_sec,
        "estimated_usd": ESTIMATED_USD,
        "usd": usd,
        "result": summary,
    }
    budget["runs"] = list(budget.get("runs", [])) + [entry]
    budget["used_usd"] = round(used + usd, 2)
    budget["logic_copilot_used_usd"] = round(
        float(budget.get("logic_copilot_used_usd", 0.0)) + usd, 2
    )
    budget_path.write_text(json.dumps(budget, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "elapsed_sec": elapsed_sec,
        "logged_usd": usd,
        "used_usd": budget["used_usd"],
        "remaining_usd": round(effective_limit - budget["used_usd"], 2),
        "report": str(REPORT_LOCAL),
        "copilot_accuracy": report["copilot"]["accuracy"],
        "failure_taxonomy": report["copilot"]["failure_taxonomy"],
        "baselines": {k: v["accuracy"] for k, v in report.get("baselines", {}).items()},
        "idle_fpr": report.get("idle_fpr", {}).get("false_fire_rate") if report.get("idle_fpr") else None,
    }, indent=2), flush=True)
    print(f"[LOGIC_COPILOT_MODAL] {summary}", flush=True)


if __name__ == "__main__":
    main()
