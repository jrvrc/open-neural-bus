#!/usr/bin/env python3
"""Budgeted Modal L4 v7 certification check: batched repair 100-puzzle rerun.

Reuses the exact verified v6 adapter/cartridge (no retraining) and the same
frozen unseen ZebraLogicBench-100 split.  Changes under test:

* Scatter [M] batched per-clue repair through the same
  ``_decode_constrained_ast_batch`` path as initial translation;
* blind ``multi_sat`` repair capped to one batched hop (no temperature
  fallback on blind all-clue re-translation) with non-destructive rollback;
* volume checkpoint commits every 20 puzzles (instead of every 5) to remove
  the commit-spike overhead measured in v6.

Success gates: accuracy >= 92/100 (0 regressions vs v6), eval wall target
~2.8-3.5 min, idle drift 0.0, idle FPR 0/500, sensor recall 1.000,
merged_seen=false, prefill_disabled=true.  L4 function timeout 900 s;
budget cap for this run <= $0.35 and certification task total <= $1.85.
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
REPORT_JSON = EVAL / "benchmark_zebralogic100_v7_qwen2.5_1.5b_lora_modal.json"
REPORT_JSONL = EVAL / "benchmark_zebralogic100_v7_qwen2.5_1.5b_lora_modal.cases.jsonl"
REPORT_MD = EVAL / "benchmark_zebralogic100_v7_qwen2.5_1.5b_lora_modal.md"
CHECKPOINT_LOCAL = EVAL / "benchmark_zebralogic100_v7_qwen2.5_1.5b_lora_modal.checkpoint.jsonl"
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
TASK_RUN_EST_USD = 0.18
TASK_TOTAL_CAP_USD = 1.85
GPU_RATE_PER_MIN = 0.05
MAX_LOOP_SECONDS = 780.0
COMMIT_EVERY = 20
OUT_NAME = "logic_copilot_zebralogic100_v7"
OUT_DIR = Path("/out") / OUT_NAME
EXPECTED_FILE_HASHES = {
    "onb/backends/constrained_json.py": "8e80ce3d6e8a05c346a52f5ac6904b3d2c7071a92183b05dc9c678253e99d5db",
    "onb/backends/composition.py": "e5ae5ad9a24c1b26661907df3e616171203a92f31295d40d2609cd673e62388c",
    "examples/logic_copilot/benchmark.py": "8a1f0509e3d366088234f08f50ee3327b7918f71a8a072dae3f86aad4eb0ec13",
    "examples/logic_copilot/logic/translation.py": "974b4877c799f23b7f0897633e485b39b280824161813e3e7b2457ae734a8611",
    "examples/logic_copilot/logic/controller.py": "70c2fcce7524fc4f6bafb297dfa3c86df88f32a7e95a3490d5161476e7362de6",
    "examples/logic_copilot/zebralogic100_eval.py": "2d5ce27e04448e73977ee00efd6e1c43fd1ccde3f42ab5195c446df7da74af91",
    "examples/logic_copilot/cartridge.yaml": "fc394d5c41cba4d5a2a9c1bf5b11a7515dd127e81adfc02ac40004353d81fe09",
    "examples/logic_copilot/eval/zebralogic100_split.json": "6f52eedf7bde5c5bebac8501d5c5b7301fffc878622468fd741f1c9b1bc35c03",
    "examples/logic_copilot/eval/zebralogic1000_split.json": "9080d92f52cfc838d7bcab1cbeba90c03c1d7a142c80c556b1016299fccadb93",
    "examples/logic_copilot/logic/zebralogic_bench.py": "7e0052a42704d15bf141551e904022fb10fb9ab23b3ea496c68cf542bbfdb85a",
    "examples/logic_copilot/adapters/logic_lora/adapter_config.json": "b1ab026a39ea5e3db83e322eb97c12e614c554a9c6082673c612660d209aa605",
    "examples/logic_copilot/adapters/logic_lora/adapter_model.safetensors": "d009c0ae309ff0bc2431846ebccd9f9d025ad06911c090b5341383968c7bce7d",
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

app = modal.App("onb-logic-copilot-v7-eval100")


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
    if "def mask_logits_batch" not in fix_text:
        raise ValueError("batched per-sequence XGrammar mask missing")
    ctrl = (root / "examples/logic_copilot/logic/controller.py").read_text(encoding="utf-8")
    if "def _run_repair_call_batch" not in ctrl:
        raise ValueError("batched repair helper missing from controller")
    if "blind_multi_sat_hop" not in ctrl:
        raise ValueError("multi_sat blind-repair cap missing from controller")
    split = json.loads(
        (root / "examples/logic_copilot/eval/zebralogic100_split.json").read_text(
            encoding="utf-8"
        )
    )
    if len(split.get("puzzles", [])) != 100:
        raise ValueError(
            f"expected 100 split puzzles, got {len(split.get('puzzles', []))}"
        )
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
    timeout=900,
    volumes={
        "/root/.cache/huggingface": _HF_VOLUME,
        "/out": _OUT_VOLUME,
    },
)
def run_eval_v7_100() -> dict:
    started = time.time()
    pinned = _verify_pinned_sources()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = Path("/tmp/zebralogic100_v7_run.log")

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

    t_load0 = time.time()
    log(f"loading frozen host + unmerged LoRA/XGrammar backend once: model={MODEL}")
    tokenizer, model = bm.load_model(MODEL, "cuda", dtype="bfloat16")
    model_load_ms = (time.time() - t_load0) * 1000.0
    backend, lora_info = bm._build_logic_backend(
        model,
        tokenizer,
        lora_adapter="cartridge",
        adapter_name="logic_lora",
        freeze_through=16,
    )
    log(f"model/backend loaded in {model_load_ms / 1000.0:.1f}s")

    eval_started = time.time()
    checkpoint_path = OUT_DIR / "checkpoint.jsonl"
    log(
        f"starting v7 batched-repair Copilot-only 100-puzzle rerun: model={MODEL} "
        f"lora=cartridge batch_per_clue=True commit_every={COMMIT_EVERY} "
        f"checkpoint={checkpoint_path} max_loop={MAX_LOOP_SECONDS}s"
    )
    report = run_eval(
        split_path="/root/open-neural-bus/examples/logic_copilot/eval/zebralogic100_split.json",
        checkpoint_path=checkpoint_path,
        model_name=MODEL,
        device="cuda",
        dtype="bfloat16",
        translator="model",
        lora_adapter="cartridge",
        adapter_name="logic_lora",
        freeze_through=16,
        baseline_modes=(),
        resume=False,
        max_new_tokens=512,
        baseline_max_new_tokens=384,
        no_think=False,
        max_loop_seconds=MAX_LOOP_SECONDS,
        log_fn=log,
        preloaded_model=model,
        preloaded_tokenizer=tokenizer,
        preloaded_backend=backend,
        preloaded_lora_info=lora_info,
        preloaded_model_load_ms=model_load_ms,
        idle_checks=True,
        batch_per_clue=True,
        commit_fn=commit,
        commit_every=COMMIT_EVERY,
    )
    eval_elapsed = round(time.time() - eval_started, 2)
    function_elapsed = round(time.time() - started, 2)
    report["run_info"]["function_elapsed_sec"] = function_elapsed
    report["run_info"]["eval_phase_sec"] = eval_elapsed
    report["run_info"]["pinned_sources"] = pinned
    report["run_info"]["commit_every"] = COMMIT_EVERY
    report_json_path = OUT_DIR / "benchmark_zebralogic100_v7_qwen2.5_1.5b_lora_modal.json"
    report_jsonl_path = OUT_DIR / "benchmark_zebralogic100_v7_qwen2.5_1.5b_lora_modal.cases.jsonl"
    report_md_path = OUT_DIR / "benchmark_zebralogic100_v7_qwen2.5_1.5b_lora_modal.md"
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
        "elapsed_sec": function_elapsed,
        "eval_phase_sec": eval_elapsed,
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
            "per_clue_batching": report.get("per_clue_batching"),
            "repair_batching": report.get("repair_batching"),
            "latency_ms": cop.get("latency_ms"),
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
        tmp = Path("/tmp/opencode/modal_zl100_v7_out")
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
            (base / "benchmark_zebralogic100_v7_qwen2.5_1.5b_lora_modal.json", REPORT_JSON),
            (base / "benchmark_zebralogic100_v7_qwen2.5_1.5b_lora_modal.cases.jsonl", REPORT_JSONL),
            (base / "benchmark_zebralogic100_v7_qwen2.5_1.5b_lora_modal.md", REPORT_MD),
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
    v7_used = float(budget.get("v7_used_usd", 0.0))
    v7_cap = float(budget.get("v7_task_cap_usd", TASK_TOTAL_CAP_USD))
    v7_available = float(budget.get("v7_available_usd", 4.99))
    print(json.dumps({
        "budget_before": {
            "used_usd": used,
            "effective_limit_usd": effective_limit,
            "v7_used_usd": v7_used,
            "v7_task_cap_usd": v7_cap,
            "v7_available_usd": v7_available,
            "estimated_run_usd": TASK_RUN_EST_USD,
        }
    }), flush=True)
    if v7_used + TASK_RUN_EST_USD > v7_cap:
        raise SystemExit("refusing to launch: certification task cap would be exceeded")
    if v7_used + TASK_RUN_EST_USD > v7_available:
        raise SystemExit("refusing to launch: available Modal budget would be exceeded")
    if not SPLIT_PATH.is_file():
        raise SystemExit(f"split file missing: {SPLIT_PATH}")

    result = run_eval_v7_100.remote()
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
    entry = {
        "utc": now,
        "app": "onb-logic-copilot-v7-eval100",
        "app_id": result.get("app_id"),
        "gpu": "L4",
        "mins": round(elapsed / 60.0, 2),
        "elapsed_sec": elapsed,
        "eval_phase_sec": result.get("eval_phase_sec"),
        "estimated_usd": gpu_usd,
        "usd": gpu_usd,
        "model": MODEL,
        "dataset": "allenai/ZebraLogicBench grid_mode 100 frozen unseen split (v7 batched repair)",
        "task_cap_usd": TASK_RUN_EST_USD,
        "result": json.dumps(summary, sort_keys=True),
    }
    budget["runs"] = list(budget.get("runs", [])) + [entry]
    budget["v7_runs"] = list(budget.get("v7_runs", [])) + [entry]
    budget["used_usd"] = round(used + gpu_usd, 2)
    budget["logic_copilot_used_usd"] = round(
        float(budget.get("logic_copilot_used_usd", 0.0)) + gpu_usd, 2
    )
    budget["v7_used_usd"] = round(v7_used + gpu_usd, 2)
    budget["v7_task_cap_usd"] = v7_cap
    budget["v7_available_usd"] = v7_available
    budget_path.write_text(json.dumps(budget, indent=2) + "\n", encoding="utf-8")

    _download_volume_artifacts()
    if REPORT_JSON.is_file():
        report = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
    if report:
        from examples.logic_copilot import benchmark as bm

        report.setdefault("run_info", {})["logged_spend_usd"] = gpu_usd
        report["run_info"]["task_run_cap_usd"] = TASK_RUN_EST_USD
        report["run_info"]["source_commit"] = source_commit
        report["run_info"]["modal_app"] = "onb-logic-copilot-v7-eval100"
        REPORT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        with REPORT_JSONL.open("w", encoding="utf-8") as fh:
            for case in report["copilot"]["cases"]:
                fh.write(json.dumps(case, separators=(",", ":")) + "\n")
        REPORT_MD.write_text(bm.render_markdown(report) + "\n", encoding="utf-8")
    Path("/tmp/opencode/modal_zl100_v7_result.json").write_text(
        json.dumps({
            "elapsed_sec": elapsed,
            "eval_phase_sec": result.get("eval_phase_sec"),
            "gpu_usd": gpu_usd,
            "pinned": result.get("pinned"),
            "summary": summary,
            "ledger": {
                "used_usd": budget["used_usd"],
                "logic_copilot_used_usd": budget.get("logic_copilot_used_usd"),
                "v7_used_usd": budget["v7_used_usd"],
                "v7_remaining_usd": round(v7_cap - budget["v7_used_usd"], 2),
                "remaining_usd": round(effective_limit - budget["used_usd"], 2),
            },
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "elapsed_sec": elapsed,
        "eval_phase_sec": result.get("eval_phase_sec"),
        "logged_run_usd": gpu_usd,
        "ledger": {
            "used_usd": budget["used_usd"],
            "logic_copilot_used_usd": budget.get("logic_copilot_used_usd"),
            "v7_used_usd": budget["v7_used_usd"],
            "v7_remaining_usd": round(v7_cap - budget["v7_used_usd"], 2),
        },
        "summary": summary,
    }, indent=2), flush=True)
    print(
        f"[LOGIC_COPILOT_ZEBRALOGIC100_V7] {json.dumps(summary, sort_keys=True)}",
        flush=True,
    )
    if not report:
        raise SystemExit("no benchmark report produced")


if __name__ == "__main__":
    main()
