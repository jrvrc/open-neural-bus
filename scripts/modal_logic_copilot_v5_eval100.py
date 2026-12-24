#!/usr/bin/env python3
"""Budgeted Modal L4 v5 Copilot-only rerun on the frozen ZebraLogicBench-100.

Reuses the exact inference path (frozen Qwen2.5-1.5B bfloat16 host, signed
cartridge unmerged Layer-L LoRA layers 17..27, per-clue micro-translation with
matched-candidate hint, sort_keys=False dynamic XGrammar, Z3 + SQLite policy,
non-destructive grounding-prioritized repair <= 2 hops) on all 100 unseen
puzzles of ``examples/logic_copilot/eval/zebralogic100_split.json``.

Copilot only (Direct 0/100 and CoT 0/25 on this exact split were already
recorded in v4 and are referenced rather than re-run).  Timeout 3600 s,
incremental JSONL checkpointing on the Modal volume, task cap <= $1.10.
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
SPLIT_PATH = EVAL / "zebralogic100_split.json"
V4_REPORT = EVAL / "benchmark_zebralogic100_qwen2.5_1.5b_lora_modal.json"
REPORT_JSON = EVAL / "benchmark_zebralogic100_v5_qwen2.5_1.5b_lora_modal.json"
REPORT_JSONL = EVAL / "benchmark_zebralogic100_v5_qwen2.5_1.5b_lora_modal.cases.jsonl"
REPORT_MD = EVAL / "benchmark_zebralogic100_v5_qwen2.5_1.5b_lora_modal.md"
CHECKPOINT_LOCAL = EVAL / "benchmark_zebralogic100_v5_qwen2.5_1.5b_lora_modal.checkpoint.jsonl"
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
TASK_RUN_CAP_USD = 1.10
ESTIMATED_GPU_USD = 1.05
GPU_RATE_PER_MIN = 0.05  # conservative L4 ledger convention
MAX_LOOP_SECONDS = 1320.0
OUT_NAME = "logic_copilot_zebralogic100_v5"
OUT_DIR = Path("/out") / OUT_NAME
EXPECTED_FILE_HASHES = {
    "onb/backends/constrained_json.py": "6ebd0786d9189e26859ae129b5f5df528b2924f88706f227fad2a8c73ca7a915",
    "examples/logic_copilot/benchmark.py": "b5b9ed0c4776bac6c99888c052c832f12f4edba9ae5a8c4a15fa2c2c2b01b4f2",
    "examples/logic_copilot/logic/translation.py": "225487d7fc06982a2e042c72a7fa1591a3557fda2b92b4102a95bc8857b4dea7",
    "examples/logic_copilot/logic/controller.py": "4e25b5a928f7e47102bd5e953431bd4095d677d285aaf954f4f03ee9449b94e2",
    "examples/logic_copilot/cartridge.yaml": "bb8b6be627a3ea0f7cd725279975317c8cb60eba1050f2e59c7c2a4ae711f064",
    "examples/logic_copilot/eval/zebralogic100_split.json": "6f52eedf7bde5c5bebac8501d5c5b7301fffc878622468fd741f1c9b1bc35c03",
    "examples/logic_copilot/logic/zebralogic_bench.py": "7e0052a42704d15bf141551e904022fb10fb9ab23b3ea496c68cf542bbfdb85a",
    "examples/logic_copilot/logic/synth_dataset.py": "f735315d7da46b1a64be253f5e5441d469b853fc62a5af93293d7cdbc96b0195",
    "examples/logic_copilot/zebralogic100_eval.py": "62e3e34e1d2ea3276c6ca164c7912d22910f22803500b253d562911305885bed",
    "examples/logic_copilot/adapters/logic_lora/adapter_config.json": "b1ab026a39ea5e3db83e322eb97c12e614c554a9c6082673c612660d209aa605",
    "examples/logic_copilot/adapters/logic_lora/adapter_model.safetensors": "75edce19354b4c9581da662f1269f80bd0721056032e62d5bbc46bb07f3b10ef",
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

app = modal.App("onb-logic-copilot-v5-eval100")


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
    split = json.loads((root / "examples/logic_copilot/eval/zebralogic100_split.json").read_text(encoding="utf-8"))
    if len(split.get("puzzles", [])) != 100:
        raise ValueError(f"expected 100 split puzzles, got {len(split.get('puzzles', []))}")
    if not split.get("leakage", {}).get("ok"):
        raise ValueError("split leakage report is not ok")
    return {
        "all_hashes_match": True,
        "split_puzzles": len(split["puzzles"]),
        "files": seen,
    }


@app.function(
    image=_IMAGE,
    gpu="L4",
    cpu=4,
    memory=24576,
    timeout=3600,
    volumes={
        "/root/.cache/huggingface": _HF_VOLUME,
        "/out": _OUT_VOLUME,
    },
)
def run_eval_only() -> dict:
    started = time.time()
    pinned = _verify_pinned_sources()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint_path = OUT_DIR / "checkpoint.jsonl"
    log_path = Path("/tmp/zebralogic100_v5_run.log")

    def log(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def commit() -> None:
        try:
            _OUT_VOLUME.commit()
        except Exception as exc:
            print(f"[warn] volume commit failed: {exc}", flush=True)

    from examples.logic_copilot import benchmark as bm
    from examples.logic_copilot.zebralogic100_eval import run_eval

    log(
        f"starting v5 Copilot-only 100-puzzle rerun: model={MODEL} lora=cartridge "
        f"checkpoint={checkpoint_path} max_loop={MAX_LOOP_SECONDS}s"
    )
    report = run_eval(
        split_path="/root/open-neural-bus/examples/logic_copilot/eval/zebralogic100_split.json",
        model_name=MODEL,
        device="cuda",
        dtype="bfloat16",
        translator="model",
        lora_adapter="cartridge",
        adapter_name="logic_lora",
        freeze_through=16,
        baseline_modes=(),
        checkpoint_path=checkpoint_path,
        resume=True,
        max_new_tokens=512,
        baseline_max_new_tokens=384,
        no_think=False,
        idle_checks=True,
        max_loop_seconds=MAX_LOOP_SECONDS,
        commit_fn=commit,
        log_fn=log,
    )
    elapsed = round(time.time() - started, 2)
    report["run_info"]["function_elapsed_sec"] = elapsed
    report["run_info"]["pinned_sources"] = pinned
    report_json_path = OUT_DIR / "benchmark_zebralogic100_v5_qwen2.5_1.5b_lora_modal.json"
    report_jsonl_path = OUT_DIR / "benchmark_zebralogic100_v5_qwen2.5_1.5b_lora_modal.cases.jsonl"
    report_md_path = OUT_DIR / "benchmark_zebralogic100_v5_qwen2.5_1.5b_lora_modal.md"
    report_json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with report_jsonl_path.open("w", encoding="utf-8") as fh:
        for case in report["copilot"]["cases"]:
            fh.write(json.dumps(case, separators=(",", ":")) + "\n")
    report_md_path.write_text(bm.render_markdown(report) + "\n", encoding="utf-8")
    if log_path.is_file():
        shutil.copy2(log_path, OUT_DIR / "run.log")
    commit()
    cop = report["copilot"]
    return {
        "elapsed_sec": elapsed,
        "pinned": pinned,
        "report": report,
        "summary": {
            "copilot_correct": cop["correct"],
            "copilot_n": cop["n"],
            "accuracy": cop["accuracy"],
            "failure_taxonomy": cop["failure_taxonomy"],
            "initial_statuses": cop["initial_statuses"],
            "by_entity_mode": cop.get("by_entity_mode"),
            "per_clue_initial": cop["per_clue_accuracy"]["initial"],
            "per_clue_final": cop["per_clue_accuracy"]["final"],
            "clue_outcome_taxonomy": cop["per_clue_accuracy"]["clue_outcome_taxonomy"],
            "repair_clue_outcomes": cop.get("repair_clue_outcomes"),
            "repair_hops": cop["repair_hops"],
            "idle_fpr": (report.get("idle_fpr") or {}).get("false_fire_rate"),
            "idle_drift": (report.get("idle_drift") or {}).get("max_loss_diff"),
            "unmerged_lora": report.get("unmerged_lora"),
        },
    }


def _spend_usd(elapsed_sec: float) -> float:
    mins = float(elapsed_sec) / 60.0
    return round(max(0.02, mins * GPU_RATE_PER_MIN), 2)


def _download_volume_artifacts() -> None:
    try:
        tmp = Path("/tmp/opencode/modal_zl100_v5_out")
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
        cp = base / "checkpoint.jsonl"
        if cp.is_file():
            CHECKPOINT_LOCAL.write_text(cp.read_text(encoding="utf-8"), encoding="utf-8")
        for src, dst in (
            (base / "benchmark_zebralogic100_v5_qwen2.5_1.5b_lora_modal.json", REPORT_JSON),
            (base / "benchmark_zebralogic100_v5_qwen2.5_1.5b_lora_modal.cases.jsonl", REPORT_JSONL),
            (base / "benchmark_zebralogic100_v5_qwen2.5_1.5b_lora_modal.md", REPORT_MD),
        ):
            if src.is_file():
                dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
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
            "effective_limit_usd": effective_limit,
            "remaining_usd": remaining,
            "estimated_gpu_usd": ESTIMATED_GPU_USD,
            "task_run_cap_usd": TASK_RUN_CAP_USD,
        }
    }), flush=True)
    if used + ESTIMATED_GPU_USD >= effective_limit:
        raise SystemExit("refusing to launch: budget exhausted")
    if ESTIMATED_GPU_USD > TASK_RUN_CAP_USD:
        raise SystemExit("refusing to launch: estimated run exceeds task cap $1.10")
    if not SPLIT_PATH.is_file():
        raise SystemExit(f"split file missing: {SPLIT_PATH}")

    result = run_eval_only.remote()
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    elapsed = float(result.get("elapsed_sec", 0.0))
    gpu_usd = _spend_usd(elapsed)
    report = result.get("report")
    summary = result.get("summary") or {}
    source_commit = None
    try:
        source_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True
        ).strip()
    except Exception:
        pass
    prior_reference = None
    if V4_REPORT.is_file():
        v4 = json.loads(V4_REPORT.read_text(encoding="utf-8"))
        prior_reference = {
            "source_report": V4_REPORT.name,
            "baselines": {
                k: {
                    "n": v["n"],
                    "correct": v["correct"],
                    "accuracy": v["accuracy"],
                    "note": (
                        "stratified 1-per-size subset" if k == "cot" else "all 100"
                    ),
                }
                for k, v in (v4.get("baselines") or {}).items()
            },
            "copilot_v4": {
                "correct": (v4.get("copilot") or {}).get("correct"),
                "n": (v4.get("copilot") or {}).get("n"),
                "accuracy": (v4.get("copilot") or {}).get("accuracy"),
                "per_clue_initial": (
                    ((v4.get("copilot") or {}).get("per_clue_accuracy") or {}).get("initial")
                ),
                "per_clue_final": (
                    ((v4.get("copilot") or {}).get("per_clue_accuracy") or {}).get("final")
                ),
            },
        }
    entry = {
        "utc": now,
        "app": "onb-logic-copilot-v5-eval100",
        "app_id": None,
        "gpu": "L4",
        "mins": round(elapsed / 60.0, 2),
        "elapsed_sec": elapsed,
        "estimated_usd": gpu_usd,
        "usd": gpu_usd,
        "model": MODEL,
        "dataset": "allenai/ZebraLogicBench grid_mode 100 frozen unseen split (4 per size 2x2..6x6)",
        "task_cap_usd": TASK_RUN_CAP_USD,
        "result": json.dumps(summary, sort_keys=True),
    }
    budget["runs"] = list(budget.get("runs", [])) + [entry]
    budget["used_usd"] = round(used + gpu_usd, 2)
    budget["logic_copilot_used_usd"] = round(
        float(budget.get("logic_copilot_used_usd", 0.0)) + gpu_usd, 2
    )
    budget_path.write_text(json.dumps(budget, indent=2) + "\n", encoding="utf-8")

    if report:
        from examples.logic_copilot import benchmark as bm

        report.setdefault("run_info", {})["function_elapsed_sec"] = elapsed
        report["run_info"]["pinned_sources"] = result.get("pinned")
        report["run_info"]["logged_spend_usd"] = gpu_usd
        report["run_info"]["task_run_cap_usd"] = TASK_RUN_CAP_USD
        report["run_info"]["source_commit"] = source_commit
        report["run_info"]["modal_app"] = "onb-logic-copilot-v5-eval100"
        if prior_reference is not None:
            report["prior_reference_baselines"] = prior_reference
        REPORT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        with REPORT_JSONL.open("w", encoding="utf-8") as fh:
            for case in report["copilot"]["cases"]:
                fh.write(json.dumps(case, separators=(",", ":")) + "\n")
        REPORT_MD.write_text(bm.render_markdown(report) + "\n", encoding="utf-8")
    _download_volume_artifacts()
    Path("/tmp/opencode/modal_zl100_v5_result.json").write_text(
        json.dumps({
            "elapsed_sec": elapsed,
            "gpu_usd": gpu_usd,
            "pinned": result.get("pinned"),
            "summary": summary,
            "prior_reference_baselines": prior_reference,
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
        "ledger": {
            "used_usd": budget["used_usd"],
            "logic_copilot_used_usd": budget.get("logic_copilot_used_usd"),
            "remaining_usd": round(effective_limit - budget["used_usd"], 2),
        },
        "summary": summary,
    }, indent=2), flush=True)
    print(f"[LOGIC_COPILOT_ZEBRALOGIC100_V5] {json.dumps(summary, sort_keys=True)}", flush=True)
    if not report:
        raise SystemExit("no benchmark report produced")


if __name__ == "__main__":
    main()
