#!/usr/bin/env python3
"""Budgeted Modal T4 dev-pass v3 benchmark for ``onb-logic-copilot``.

Runs the same 5-puzzle held-out ZebraLogic matrix (3x3, 4x4, 5x5, 5x6, 6x6)
for two frozen hosts in ONE GPU container to stay within the ``$0.25`` task
cap:

1. ``Qwen/Qwen2.5-1.5B-Instruct`` (same command/baselines as v2, measuring the
   isolated impact of symmetric operator prompting, exact clue coverage, and
   anti-amnesia repair);
2. ``Qwen/Qwen3-1.7B`` with ``/no_think`` mode (template ``enable_thinking=False``)
   to test whether a stronger 1.7B host resolves zero-shot operator confusion.

A cheap CPU-only prefetch warms the HF cache volume first so GPU billing does
not include model downloads.  Writes:
- ``examples/logic_copilot/eval/benchmark_qwen2.5_1.5b_modal.json``
- ``examples/logic_copilot/eval/benchmark_qwen3_1.7b_modal.json``
and appends to ``.modal_budget.json``.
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
REPORT_15B = EVAL / "benchmark_qwen2.5_1.5b_modal.json"
REPORT_17B = EVAL / "benchmark_qwen3_1.7b_modal.json"
OUT_DIR = Path("/out/logic_copilot_benchmark_v3")
TASK_RUN_CAP_USD = 0.25
ESTIMATED_GPU_USD = 0.20

MODEL_RUNS = (
    {
        "key": "qwen2.5_1.5b",
        "model": "Qwen/Qwen2.5-1.5B-Instruct",
        "out_json": "/tmp/bench_v3_qwen2.5_1.5b.json",
        "out_md": "/tmp/bench_v3_qwen2.5_1.5b.md",
        "no_think": False,
    },
    {
        "key": "qwen3_1.7b",
        "model": "Qwen/Qwen3-1.7B",
        "out_json": "/tmp/bench_v3_qwen3_1.7b.json",
        "out_md": "/tmp/bench_v3_qwen3_1.7b.md",
        "no_think": True,
    },
)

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

app = modal.App("onb-logic-copilot-v3")


@app.function(
    image=_IMAGE,
    cpu=2,
    memory=8192,
    timeout=900,
    volumes={"/root/.cache/huggingface": _HF_VOLUME},
)
def prefetch_models() -> dict:
    from huggingface_hub import snapshot_download

    started = time.time()
    out = {}
    for entry in MODEL_RUNS:
        model = entry["model"]
        t0 = time.time()
        path = snapshot_download(model)
        out[model] = {"path": str(path), "sec": round(time.time() - t0, 2)}
    try:
        _HF_VOLUME.commit()
    except Exception:
        pass
    return {"elapsed_sec": round(time.time() - started, 2), "models": out}


@app.function(
    image=_IMAGE,
    gpu="T4",
    cpu=4,
    memory=16384,
    timeout=900,
    volumes={
        "/root/.cache/huggingface": _HF_VOLUME,
        "/out": _OUT_VOLUME,
    },
)
def run_logic_pair() -> dict:
    started = time.time()
    runs = {}
    for entry in MODEL_RUNS:
        t0 = time.time()
        cmd = [
            "python",
            "examples/logic_copilot/benchmark.py",
            "--model", entry["model"],
            "--device", "cuda",
            "--dtype", "float16",
            "--translator", "model",
            "--baseline", "direct,cot",
            "--sizes", "3x3,4x4,5x5,5x6,6x6",
            "--per-size", "1",
            "--max-new-tokens", "1024",
            "--baseline-max-new-tokens", "384",
            "--out-json", entry["out_json"],
            "--out-md", entry["out_md"],
        ]
        if entry["no_think"]:
            cmd.append("--no-think")
        proc = subprocess.run(cmd, check=False, cwd="/root/open-neural-bus")
        out_json = Path(entry["out_json"])
        if not out_json.is_file():
            raise RuntimeError(
                f"benchmark failed for {entry['model']} rc={proc.returncode} with no report"
            )
        report = json.loads(out_json.read_text(encoding="utf-8"))
        runs[entry["key"]] = {
            "model": entry["model"],
            "no_think": bool(entry["no_think"]),
            "elapsed_sec": round(time.time() - t0, 2),
            "subprocess_returncode": int(proc.returncode),
            "report": report,
        }
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_json, OUT_DIR / Path(entry["out_json"]).name)
        out_md = Path(entry["out_md"])
        if out_md.is_file():
            shutil.copy2(out_md, OUT_DIR / Path(entry["out_md"]).name)
        try:
            _OUT_VOLUME.commit()
        except Exception:
            pass
    return {
        "elapsed_sec": round(time.time() - started, 2),
        "runs": runs,
    }


def _spend_usd(elapsed_sec: float) -> float:
    mins = float(elapsed_sec) / 60.0
    # T4 billing ~$0.04/min based on prior logged runs; minimum $0.02.
    return round(max(0.02, mins * 0.04), 2)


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
        raise SystemExit("refusing to launch: estimated run exceeds task cap $0.25")
    if not REPORT_15B.is_file():
        raise SystemExit(f"expected prior report at {REPORT_15B}")
    # Preserve the v2 Modal artifact before overwriting it with v3.
    v2_archive = EVAL / "diagnosed_modal_v2_0of5.json"
    v2_data = json.loads(REPORT_15B.read_text(encoding="utf-8"))
    if not str(v2_data.get("translator", "")).startswith(
        "qwen_constrained_json_xgrammar_compact_cid_enum_symmetric"
    ):
        if not v2_archive.is_file():
            shutil.copy2(REPORT_15B, v2_archive)
    t_prefetch0 = time.time()
    prefetch = prefetch_models.remote()
    prefetch_elapsed = round(time.time() - t_prefetch0, 2)
    result = run_logic_pair.remote()
    REPORT_15B.write_text(
        json.dumps(result["runs"]["qwen2.5_1.5b"]["report"], indent=2) + "\n",
        encoding="utf-8",
    )
    REPORT_17B.write_text(
        json.dumps(result["runs"]["qwen3_1.7b"]["report"], indent=2) + "\n",
        encoding="utf-8",
    )
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    entries = []
    total_usd = 0.0
    if prefetch_elapsed > 0:
        prefetch_usd = 0.01
        total_usd += prefetch_usd
        entries.append({
            "utc": now,
            "app": "onb-logic-copilot-v3",
            "app_id": None,
            "gpu": "none (CPU HF prefetch)",
            "mins": round(prefetch_elapsed / 60.0, 2),
            "elapsed_sec": prefetch_elapsed,
            "estimated_usd": 0.01,
            "usd": prefetch_usd,
            "result": f"prefetched {sorted(prefetch.get('models', {}).keys())}",
        })
    summaries = []
    for entry in MODEL_RUNS:
        key = entry["key"]
        run = result["runs"][key]
        rep = run["report"]
        usd = _spend_usd(run["elapsed_sec"])
        total_usd += usd
        repair = rep["copilot"].get("repair_hops", {})
        tokens = rep["copilot"].get("generated_tokens", {})
        summary = (
            f"logic_copilot v3 {entry['model']}"
            f"{' /no_think' if entry['no_think'] else ''}: "
            f"copilot={rep['copilot']['correct']}/{rep['copilot']['n']} "
            f"({100.0 * rep['copilot']['accuracy']:.1f}%), "
            f"taxonomy={rep['copilot']['failure_taxonomy']}, "
            f"initial={rep['copilot'].get('initial_statuses')}, "
            f"repair_hops={repair.get('total')}, "
            f"repair_diversity={rep['copilot'].get('repair_diversity')}, "
            f"tokens_mean={round(float(tokens.get('mean', 0.0)), 1)}, "
            f"baselines={ {k: round(v['accuracy'], 3) for k, v in rep.get('baselines', {}).items()} }, "
            f"idle_fpr={rep.get('idle_fpr', {}).get('false_fire_rate') if rep.get('idle_fpr') else None}"
        )
        summaries.append(summary)
        entries.append({
            "utc": now,
            "app": "onb-logic-copilot-v3",
            "app_id": None,
            "gpu": "T4",
            "mins": round(float(run["elapsed_sec"]) / 60.0, 2),
            "elapsed_sec": float(run["elapsed_sec"]),
            "estimated_usd": round(float(run["elapsed_sec"]) / 60.0 * 0.04, 2),
            "usd": usd,
            "model": entry["model"],
            "no_think": bool(entry["no_think"]),
            "result": summary,
        })
    budget["runs"] = list(budget.get("runs", [])) + entries
    budget["used_usd"] = round(used + total_usd, 2)
    budget["logic_copilot_used_usd"] = round(
        float(budget.get("logic_copilot_used_usd", 0.0)) + total_usd, 2
    )
    budget_path.write_text(json.dumps(budget, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "gpu_elapsed_sec": result["elapsed_sec"],
        "prefetch_elapsed_sec": prefetch_elapsed,
        "per_model_elapsed_sec": {
            k: v["elapsed_sec"] for k, v in result["runs"].items()
        },
        "logged_task_usd": round(total_usd, 2),
        "used_usd": budget["used_usd"],
        "remaining_usd": round(effective_limit - budget["used_usd"], 2),
        "reports": [str(REPORT_15B), str(REPORT_17B)],
    }, indent=2), flush=True)
    for summary in summaries:
        print(f"[LOGIC_COPILOT_V3_MODAL] {summary}", flush=True)


if __name__ == "__main__":
    main()
