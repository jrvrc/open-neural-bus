#!/usr/bin/env python3
"""Budgeted Modal L4 v6 verification: 5-puzzle batch parity + batched 100 eval.

Phase 1 (same container/model reloads): run the exact frozen 5-puzzle prefix
with ``batch_per_clue=False`` and with ``batch_per_clue=True`` (Scatter [M]):
left-padded prompts, per-sequence XGrammar bitmasks, shared active unmerged
Layer-L LoRA; assert bit-identical per-clue raw records, constraints, token
counts, solutions and 5/5 correctness.

Phase 2: rerun the exact frozen 100-puzzle split with ``batch_per_clue=True``,
checkpointing on the Modal volume, ``timeout=3600s``-class guard, idle
invariants, and full report aggregation.

Combined function timeout 840 s; eval task run cap <= $0.70; task total cap
train ($0.45) + eval ($0.70) <= $1.15 < $1.20. All Modal apps stopped after.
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
V5_REPORT = EVAL / "benchmark_zebralogic100_v5_qwen2.5_1.5b_lora_modal.json"
V4_REPORT = EVAL / "benchmark_zebralogic100_qwen2.5_1.5b_lora_modal.json"
REPORT_JSON = EVAL / "benchmark_zebralogic100_v6_qwen2.5_1.5b_lora_modal.json"
REPORT_JSONL = EVAL / "benchmark_zebralogic100_v6_qwen2.5_1.5b_lora_modal.cases.jsonl"
REPORT_MD = EVAL / "benchmark_zebralogic100_v6_qwen2.5_1.5b_lora_modal.md"
PARITY_JSON = EVAL / "benchmark_parity5_v6_qwen2.5_1.5b_lora_modal.json"
CHECKPOINT_LOCAL = EVAL / "benchmark_zebralogic100_v6_qwen2.5_1.5b_lora_modal.checkpoint.jsonl"
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
TASK_RUN_CAP_USD = 0.36
ESTIMATED_GPU_USD = 0.33
GPU_RATE_PER_MIN = 0.05  # conservative L4 ledger convention
MAX_LOOP_SECONDS = 780.0
PARITY_PUZZLES = 5
OUT_NAME = "logic_copilot_zebralogic100_v6"
OUT_DIR = Path("/out") / OUT_NAME
EXPECTED_FILE_HASHES = {
    "onb/backends/constrained_json.py": "8e80ce3d6e8a05c346a52f5ac6904b3d2c7071a92183b05dc9c678253e99d5db",
    "onb/backends/composition.py": "e5ae5ad9a24c1b26661907df3e616171203a92f31295d40d2609cd673e62388c",
    "examples/logic_copilot/benchmark.py": "669c94106f8cac71e5b7a855b864789271808996962d1919c6f071632e049767",
    "examples/logic_copilot/logic/translation.py": "974b4877c799f23b7f0897633e485b39b280824161813e3e7b2457ae734a8611",
    "examples/logic_copilot/logic/controller.py": "7f18a12254757300414166cbcf7e38b66c513fd5c8315ca0c547b73f6fd90722",
    "examples/logic_copilot/zebralogic100_eval.py": "68445134d9968314ecefa5ee826c684e0b20122bbc53940d1d210be71c3f28c3",
    "examples/logic_copilot/cartridge.yaml": "fc394d5c41cba4d5a2a9c1bf5b11a7515dd127e81adfc02ac40004353d81fe09",
    "examples/logic_copilot/eval/zebralogic100_split.json": "6f52eedf7bde5c5bebac8501d5c5b7301fffc878622468fd741f1c9b1bc35c03",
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

app = modal.App("onb-logic-copilot-v6-eval")


def _verify_pinned_sources() -> dict:
    root = Path("/root/open-neural-bus")
    seen = {}
    for rel, expected in EXPECTED_FILE_HASHES.items():
        if expected == "PENDING_POST_TRAIN":
            raise ValueError(f"pinned source hash not set for {rel}")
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


def _case_signature(case: dict) -> dict:
    meta = case.get("translation_meta") or {}
    return {
        "puzzle_id": case.get("puzzle_id"),
        "size": case.get("size"),
        "correct": bool(case.get("correct")),
        "status": case.get("status"),
        "initial_status": case.get("initial_status"),
        "failure_type": case.get("failure_type"),
        "repair_hops": int(case.get("repair_hops", 0)),
        "solution_table": case.get("solution_table"),
        "generated_tokens": int(case.get("generated_tokens", 0)),
        "repair_generated_tokens": int(case.get("repair_generated_tokens", 0)),
        "translator_raw": case.get("translator_raw"),
        "initial_compact_constraints": meta.get("initial_compact_constraints"),
        "final_compact_constraints": meta.get("final_compact_constraints"),
        "per_clue_records": meta.get("per_clue_records"),
        "clue_outcomes": case.get("clue_outcomes"),
    }


def _parity_summary(single_report: dict, batch_report: dict) -> dict:
    s_cases = single_report["copilot"]["cases"]
    b_cases = batch_report["copilot"]["cases"]
    pairs = list(zip(s_cases, b_cases))
    case_equal = [
        _case_signature(a) == _case_signature(b) for a, b in pairs
    ]
    per_clue_equal = [
        (a.get("translation_meta") or {}).get("per_clue_records")
        == (b.get("translation_meta") or {}).get("per_clue_records")
        for a, b in pairs
    ]
    sp = single_report["copilot"]["per_clue_accuracy"]
    bp = batch_report["copilot"]["per_clue_accuracy"]
    s_wall = sum(
        float((c.get("latencies_ms") or {}).get("case_wall", 0.0))
        for c in s_cases
    )
    b_wall = sum(
        float((c.get("latencies_ms") or {}).get("case_wall", 0.0))
        for c in b_cases
    )
    n = min(len(s_cases), len(b_cases))
    same_ids = [a.get("puzzle_id") for a in s_cases] == [
        b.get("puzzle_id") for b in b_cases
    ]
    return {
        "puzzles": n,
        "puzzle_ids": [a.get("puzzle_id") for a in s_cases],
        "same_puzzle_order": same_ids,
        "single_correct": int(single_report["copilot"]["correct"]),
        "batch_correct": int(batch_report["copilot"]["correct"]),
        "single_n": int(single_report["copilot"]["n"]),
        "batch_n": int(batch_report["copilot"]["n"]),
        "all_puzzles_correct": bool(
            single_report["copilot"]["correct"] == n
            and batch_report["copilot"]["correct"] == n
        ),
        "case_signatures_equal": bool(all(case_equal)),
        "per_puzzle_case_equal": case_equal,
        "per_clue_records_identical": bool(all(per_clue_equal)),
        "single_clue_initial": sp["initial"],
        "batch_clue_initial": bp["initial"],
        "single_clue_final": sp["final"],
        "batch_clue_final": bp["final"],
        "clue_initial_equal": sp["initial"] == bp["initial"],
        "clue_final_equal": sp["final"] == bp["final"],
        "case_wall_sec_single": round(s_wall / 1000.0, 3),
        "case_wall_sec_batch": round(b_wall / 1000.0, 3),
        "case_wall_speedup": round(
            (s_wall / max(1e-9, b_wall)), 3
        ),
        "single_report_elapsed_sec": float(
            (single_report.get("run_info") or {}).get("elapsed_sec", 0.0)
        ),
        "batch_report_elapsed_sec": float(
            (batch_report.get("run_info") or {}).get("elapsed_sec", 0.0)
        ),
        "single_batching": single_report.get("per_clue_batching"),
        "batch_batching": batch_report.get("per_clue_batching"),
    }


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
def run_eval_v6() -> dict:
    started = time.time()
    pinned = _verify_pinned_sources()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = Path("/tmp/zebralogic100_v6_run.log")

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

    common = dict(
        split_path="/root/open-neural-bus/examples/logic_copilot/eval/zebralogic100_split.json",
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
    )

    parity_started = time.time()
    log(
        f"starting v6 5-puzzle batch parity: batch=1 then batched "
        f"max_puzzles={PARITY_PUZZLES}"
    )
    single_report = run_eval(
        checkpoint_path="/tmp/parity5_single_checkpoint.jsonl",
        max_puzzles=PARITY_PUZZLES,
        idle_checks=False,
        batch_per_clue=False,
        commit_fn=None,
        **common,
    )
    log(
        f"batch=1 parity run done correct={single_report['copilot']['correct']}/"
        f"{single_report['copilot']['n']} elapsed="
        f"{single_report['run_info']['elapsed_sec']}s"
    )
    batch_report = run_eval(
        checkpoint_path="/tmp/parity5_batch_checkpoint.jsonl",
        max_puzzles=PARITY_PUZZLES,
        idle_checks=False,
        batch_per_clue=True,
        commit_fn=None,
        **common,
    )
    log(
        f"batched parity run done correct={batch_report['copilot']['correct']}/"
        f"{batch_report['copilot']['n']} elapsed="
        f"{batch_report['run_info']['elapsed_sec']}s"
    )
    parity = _parity_summary(single_report, batch_report)
    parity["parity_phase_sec"] = round(time.time() - parity_started, 2)
    parity["passed"] = bool(
        parity["same_puzzle_order"]
        and parity["case_signatures_equal"]
        and parity["per_clue_records_identical"]
        and parity["clue_initial_equal"]
        and parity["clue_final_equal"]
        and parity["all_puzzles_correct"]
    )
    parity_path = OUT_DIR / "benchmark_parity5_v6_qwen2.5_1.5b_lora_modal.json"
    parity_path.write_text(json.dumps(parity, indent=2) + "\n", encoding="utf-8")
    log(
        f"parity passed={parity['passed']} case_equal="
        f"{parity['case_signatures_equal']} per_clue_equal="
        f"{parity['per_clue_records_identical']} correct="
        f"{single_report['copilot']['correct']}/"
        f"{batch_report['copilot']['correct']}/"
        f"{parity['puzzles']} case_wall={parity['case_wall_sec_single']}s->"
        f"{parity['case_wall_sec_batch']}s "
        f"speedup={parity['case_wall_speedup']}x"
    )
    if not parity["passed"]:
        if log_path.is_file():
            shutil.copy2(log_path, OUT_DIR / "run.log")
        try:
            _OUT_VOLUME.commit()
        except Exception:
            pass
        return {
            "elapsed_sec": round(time.time() - started, 2),
            "parity_phase_sec": parity["parity_phase_sec"],
            "eval_phase_sec": 0.0,
            "pinned": pinned,
            "parity": parity,
            "report": None,
            "summary": {"parity_failed": True, "parity": parity},
        }

    eval_started = time.time()
    checkpoint_path = OUT_DIR / "checkpoint.jsonl"
    log(
        f"starting v6 batched Copilot-only 100-puzzle rerun: model={MODEL} "
        f"lora=cartridge batch_per_clue=True checkpoint={checkpoint_path} "
        f"max_loop={MAX_LOOP_SECONDS}s"
    )
    report = run_eval(
        checkpoint_path=checkpoint_path,
        max_puzzles=None,
        idle_checks=True,
        batch_per_clue=True,
        commit_fn=commit,
        **common,
    )
    eval_elapsed = round(time.time() - eval_started, 2)
    report["run_info"]["function_elapsed_sec"] = round(time.time() - started, 2)
    report["run_info"]["eval_phase_sec"] = eval_elapsed
    report["run_info"]["parity_phase_sec"] = parity["parity_phase_sec"]
    report["run_info"]["pinned_sources"] = pinned
    report["prior_parity5_v6"] = parity
    report_json_path = OUT_DIR / "benchmark_zebralogic100_v6_qwen2.5_1.5b_lora_modal.json"
    report_jsonl_path = OUT_DIR / "benchmark_zebralogic100_v6_qwen2.5_1.5b_lora_modal.cases.jsonl"
    report_md_path = OUT_DIR / "benchmark_zebralogic100_v6_qwen2.5_1.5b_lora_modal.md"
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
        "elapsed_sec": round(time.time() - started, 2),
        "parity_phase_sec": parity["parity_phase_sec"],
        "eval_phase_sec": eval_elapsed,
        "pinned": pinned,
        "parity": parity,
        "report": report,
        "summary": {
            "parity_passed": parity["passed"],
            "parity_correct_single": parity["single_correct"],
            "parity_correct_batch": parity["batch_correct"],
            "parity_puzzles": parity["puzzles"],
            "parity_clue_final_single": parity["single_clue_final"],
            "parity_clue_final_batch": parity["batch_clue_final"],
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
        tmp = Path("/tmp/opencode/modal_zl100_v6_out")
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
        parity_src = base / "benchmark_parity5_v6_qwen2.5_1.5b_lora_modal.json"
        if parity_src.is_file():
            PARITY_JSON.write_text(parity_src.read_text(encoding="utf-8"), encoding="utf-8")
        for src, dst in (
            (base / "benchmark_zebralogic100_v6_qwen2.5_1.5b_lora_modal.json", REPORT_JSON),
            (base / "benchmark_zebralogic100_v6_qwen2.5_1.5b_lora_modal.cases.jsonl", REPORT_JSONL),
            (base / "benchmark_zebralogic100_v6_qwen2.5_1.5b_lora_modal.md", REPORT_MD),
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
        raise SystemExit("refusing to launch: estimated run exceeds task eval cap")
    if not SPLIT_PATH.is_file():
        raise SystemExit(f"split file missing: {SPLIT_PATH}")

    result = run_eval_v6.remote()
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    elapsed = float(result.get("elapsed_sec", 0.0))
    gpu_usd = _spend_usd(elapsed)
    report = result.get("report")
    summary = result.get("summary") or {}
    parity = result.get("parity") or {}
    source_commit = None
    try:
        source_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True
        ).strip()
    except Exception:
        pass
    prior_reference = None
    if V5_REPORT.is_file():
        v5 = json.loads(V5_REPORT.read_text(encoding="utf-8"))
        prior_reference = {
            "source_report": V5_REPORT.name,
            "copilot_v5": {
                "correct": (v5.get("copilot") or {}).get("correct"),
                "n": (v5.get("copilot") or {}).get("n"),
                "accuracy": (v5.get("copilot") or {}).get("accuracy"),
                "per_clue_initial": (
                    ((v5.get("copilot") or {}).get("per_clue_accuracy") or {}).get("initial")
                ),
                "per_clue_final": (
                    ((v5.get("copilot") or {}).get("per_clue_accuracy") or {}).get("final")
                ),
                "by_operator": (
                    ((v5.get("copilot") or {}).get("per_clue_accuracy") or {}).get("by_operator")
                ),
                "by_entity_mode": (v5.get("copilot") or {}).get("by_entity_mode"),
            },
            "baselines": {
                k: {
                    "n": v["n"],
                    "correct": v["correct"],
                    "accuracy": v["accuracy"],
                    "note": (
                        "stratified 1-per-size subset" if k == "cot" else "all 100"
                    ),
                }
                for k, v in (v5.get("baselines") or {}).items()
            },
        }
    elif V4_REPORT.is_file():
        v4 = json.loads(V4_REPORT.read_text(encoding="utf-8"))
        prior_reference = {
            "source_report": V4_REPORT.name,
            "baselines": {
                k: {"n": v["n"], "correct": v["correct"], "accuracy": v["accuracy"]}
                for k, v in (v4.get("baselines") or {}).items()
            },
        }
    entry = {
        "utc": now,
        "app": "onb-logic-copilot-v6-eval",
        "app_id": None,
        "gpu": "L4",
        "mins": round(elapsed / 60.0, 2),
        "elapsed_sec": elapsed,
        "parity_phase_sec": result.get("parity_phase_sec"),
        "eval_phase_sec": result.get("eval_phase_sec"),
        "estimated_usd": gpu_usd,
        "usd": gpu_usd,
        "model": MODEL,
        "dataset": "allenai/ZebraLogicBench grid_mode 100 frozen unseen split (batch parity 5 + batched 100)",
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

        report.setdefault("run_info", {})["logged_spend_usd"] = gpu_usd
        report["run_info"]["task_run_cap_usd"] = TASK_RUN_CAP_USD
        report["run_info"]["source_commit"] = source_commit
        report["run_info"]["modal_app"] = "onb-logic-copilot-v6-eval"
        if prior_reference is not None:
            report["prior_reference_baselines"] = prior_reference
        REPORT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        with REPORT_JSONL.open("w", encoding="utf-8") as fh:
            for case in report["copilot"]["cases"]:
                fh.write(json.dumps(case, separators=(",", ":")) + "\n")
        REPORT_MD.write_text(bm.render_markdown(report) + "\n", encoding="utf-8")
    if parity:
        PARITY_JSON.write_text(json.dumps(parity, indent=2) + "\n", encoding="utf-8")
    _download_volume_artifacts()
    Path("/tmp/opencode/modal_zl100_v6_result.json").write_text(
        json.dumps({
            "elapsed_sec": elapsed,
            "parity_phase_sec": result.get("parity_phase_sec"),
            "eval_phase_sec": result.get("eval_phase_sec"),
            "gpu_usd": gpu_usd,
            "pinned": result.get("pinned"),
            "summary": summary,
            "parity": parity,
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
        "parity_phase_sec": result.get("parity_phase_sec"),
        "eval_phase_sec": result.get("eval_phase_sec"),
        "logged_run_usd": gpu_usd,
        "ledger": {
            "used_usd": budget["used_usd"],
            "logic_copilot_used_usd": budget.get("logic_copilot_used_usd"),
            "remaining_usd": round(effective_limit - budget["used_usd"], 2),
        },
        "parity_passed": summary.get("parity_passed"),
        "summary": summary,
    }, indent=2), flush=True)
    print(
        f"[LOGIC_COPILOT_ZEBRALOGIC100_V6] {json.dumps(summary, sort_keys=True)}",
        flush=True,
    )
    if not report:
        raise SystemExit("no benchmark report produced (parity failed or no report)")


if __name__ == "__main__":
    main()
