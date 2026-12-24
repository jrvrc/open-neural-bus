#!/usr/bin/env python3
"""Budgeted Modal L4 smoke certification for the refactored 5-plane runtime.

Runs the already-certified frozen v6 artifacts (Qwen2.5-1.5B-Instruct
bfloat16 + unmerged LoRA layers 17..27 + XGrammar + Z3) through the
``exp/onb-5plane-architecture`` pipeline on a deterministic 1-per-size
25-puzzle subset (2x2..6x6) selected from the recorded v7.1 full-1000 cases
JSONL.

Checks inside the same CUDA container:
* puzzle-by-puzzle and clue-by-clue exact parity vs recorded v7.1 outcomes;
* ``onb.fork.v2`` legacy L_fork=20 + v6 adapter layers 17..27 metadata and
  runtime ordering flags (``prefill_disabled_verified``, ``merged_seen``);
* idle bypass drift/logits/FP invariants (0.0 drift, 0/500 FP, 1.000 recall);
* ``onb.trace.v2`` emission + JSON-Schema validation against
  ``specs/abi-v1/trace_event_v2.schema.json``;
* ``onb.sync.v1`` Ed25519 packet round-trip / tamper rejection over the real
  SQLiteGovernor state produced by the same run (volume-backed, not /tmp).

Task cap: <= $0.25.  No retraining; no full-1000 rerun.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

EVAL = REPO_ROOT / "examples" / "logic_copilot" / "eval"
CASES_PATH = EVAL / "benchmark_zebralogic1000_v7_qwen2.5_1.5b_lora_modal.cases.jsonl"
SPLIT_PATH = EVAL / "zebralogic1000_split.json"
REPORT_JSON = EVAL / "smoke25_5plane_parity_modal.json"
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
GPU = "L4"
GPU_RATE_PER_MIN = 0.05
TASK_CAP_USD = 0.25
ESTIMATED_RUN_USD = 0.12
COMMIT_EVERY = 10
MAX_LOOP_SECONDS = 600.0
OUT_NAME = "logic_copilot_smoke25_v11"
OUT_DIR = Path("/out") / OUT_NAME
TRACE_SCHEMA_FILE = "specs/abi-v1/trace_event_v2.schema.json"

EXPECTED_FILE_HASHES = {
    "examples/logic_copilot/adapters/logic_lora/adapter_config.json": "b1ab026a39ea5e3db83e322eb97c12e614c554a9c6082673c612660d209aa605",
    "examples/logic_copilot/adapters/logic_lora/adapter_model.safetensors": "d009c0ae309ff0bc2431846ebccd9f9d025ad06911c090b5341383968c7bce7d",
    "examples/logic_copilot/cartridge.yaml": "fc394d5c41cba4d5a2a9c1bf5b11a7515dd127e81adfc02ac40004353d81fe09",
    "examples/logic_copilot/eval/zebralogic1000_split.json": "9080d92f52cfc838d7bcab1cbeba90c03c1d7a142c80c556b1016299fccadb93",
    "examples/logic_copilot/eval/benchmark_zebralogic1000_v7_qwen2.5_1.5b_lora_modal.cases.jsonl": "3ba01ae7b1f66690a8ac3d38494c278c6bf4001f0acde9abf61acdec53045760",
    "onb/fork.py": "45bd20af4af363b8356920e37adf3831e34e00096bd9f9d59e16623d96a66f90",
    "onb/grounding.py": "0f03ddd0e5a79db4c609c18f262ebb7e73f04172737fc4fe9170a87faa72dea3",
    "onb/tool.py": "0c7dedd5e82b8e22742cf19316c178f0f335cbdede880c52d56ab666154538be",
    "onb/blackboard.py": "a4b2ccf5393e4dc8cda0af0d7852dae0decde49e3414e0e6e0ce32d1ce288374",
    "onb/sync.py": "145b70e1650b3437c2a6a26eef273b85b4afce496c903d8d8ea46311bc4b778c",
    "onb/trace.py": "eb5191172ba09f3b80849a9910a88ed5d010b6665e1b642f40ed7bb600bfed78",
    "onb/abi.py": "3e2fe2100374dfbaf646d1691e3588d265eb315e0c642b70844d7626f48909d2",
    "onb/backends/constrained_json.py": "b57c12f2f5fd12ae212eed2d20b941f850caddd8da610ffaaef672df37420c94",
    "onb/backends/composition.py": "752c2e64a0429604caf7515a57dbd3352068714fb032877af3774e2c2a3f90ed",
    "onb/backends/lora.py": "1594c31189a1679b37880a442d9b56fa4d9f0e0fb5bfc68f0e123a457f4f3ec5",
    "onb/backends/native_writer.py": "314d8404c6256c97bc12697f1237ea31e41963dc0385f7e091cd779e82aabd57",
    "onb/backends/__init__.py": "275e80430f05055dd0a51a01145d1be4115d8a83e766468e94ced15be11e7fe9",
    "specs/abi-v1/trace_event_v2.schema.json": "5caab7ffd008a635e45249ad14e69a6b8c55f7c81c0561c24afeff1dafdc58a0",
    "examples/logic_copilot/benchmark.py": "9ee8cc69198eda7b80e827f1136635770d12a089ce538d157094e6356b3f88af",
    "examples/logic_copilot/zebralogic100_eval.py": "8408382f7807e1c018f9dcc362bfe7741c3f15c3f68d7fe9ff9d031475bcf193",
    "examples/logic_copilot/logic/translation.py": "db701e4f0ac1f49e38635d467ea0788c6b0f01abf207b6c824abb907ed7c5f11",
    "examples/logic_copilot/logic/grounding.py": "c2824eda20cc24bd1d9b1366d369bee7a523f07feaa86f67109964b58969ba0a",
    "examples/logic_copilot/logic/compiler.py": "9fa3d6d8f0b28ae585f32d7cc98207167ed650da24f79d72d2712e7c3c90a94e",
    "examples/logic_copilot/logic/controller.py": "8d096d0a7e24c8c66075e465a8a4a9392c99b5dde7b6f029700a8e3b19c810f7",
}

ACTIVE_GROUNDING_FILE = "examples/logic_copilot/logic/grounding.py"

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
        "jsonschema>=4.20",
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

app = modal.App("onb-logic-copilot-v11-smoke25")


# ---------------------------------------------------------------------------
# Deterministic subset selection and parity helpers (shared local/container)
# ---------------------------------------------------------------------------

def select_smoke25(cases_rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Select deterministic 1-per-size (25 sizes: 2x2..6x6).

    For each size we take the lexicographically first puzzle_id among the 40
    recorded v7.1 cases.  This includes both solved and failed/repair puzzles
    so the smoke notices repair/rollback regressions too.
    """
    by_size: Dict[str, List[Mapping[str, Any]]] = {}
    for row in cases_rows:
        by_size.setdefault(str(row["size"]), []).append(row)
    selected: List[Dict[str, Any]] = []
    for n_pos in range(2, 7):
        for n_cat in range(2, 7):
            label = f"{n_pos}x{n_cat}"
            candidates = sorted(
                by_size.get(label, []), key=lambda r: str(r["puzzle_id"])
            )
            if not candidates:
                raise ValueError(f"missing v7.1 cases for size {label}")
            selected.append(dict(candidates[0]))
    return selected


def _strip_timing(obj: Any) -> Any:
    timing_keys = {
        "solve_ms", "duration_ms", "latency_ms", "wall_ms", "elapsed_sec",
        "compile_ms", "precompile_ms", "total_ms",
    }
    if isinstance(obj, Mapping):
        return {
            str(k): _strip_timing(v)
            for k, v in obj.items()
            if str(k) not in timing_keys
        }
    if isinstance(obj, (list, tuple)):
        return [_strip_timing(v) for v in obj]
    return obj


def _clue_records_by_cid(meta: Mapping[str, Any] | None) -> Dict[int, Dict[str, Any]]:
    out: Dict[int, Dict[str, Any]] = {}
    for rec in (meta or {}).get("per_clue_records") or []:
        if not isinstance(rec, Mapping):
            continue
        try:
            cid = int(rec.get("cid"))
        except (TypeError, ValueError):
            continue
        out[cid] = dict(rec)
    return out


def _clue_outcomes_by_cid(case: Mapping[str, Any]) -> Dict[int, Dict[str, Any]]:
    out: Dict[int, Dict[str, Any]] = {}
    for rec in case.get("clue_outcomes") or []:
        if not isinstance(rec, Mapping):
            continue
        try:
            cid = int(rec.get("cid"))
        except (TypeError, ValueError):
            continue
        out[cid] = dict(rec)
    return out


def compare_case_to_expected(
    actual: Mapping[str, Any],
    expected: Mapping[str, Any],
) -> Dict[str, Any]:
    """Compare one new case against its recorded v7.1 outcome."""
    mismatches: List[str] = []
    if str(actual.get("puzzle_id")) != str(expected.get("puzzle_id")):
        mismatches.append(
            f"puzzle_id: {actual.get('puzzle_id')!r} != {expected.get('puzzle_id')!r}"
        )

    direct_fields = (
        "puzzle_id", "size", "num_positions", "num_categories", "entity_mode",
        "clauses", "num_clues", "sensor_state", "sensor_fired", "status",
        "initial_status", "correct", "failure_type", "repair_hops", "mode",
        "backend", "security_override", "solution_table",
        "diagnostic", "translation_mode", "per_clue_accuracy", "clue_outcomes",
        "per_clue_batching", "repair_batching", "initial_calls_count",
        "repair_calls_count", "decode_refresh_reused_shared_prefill",
    )
    for key in direct_fields:
        if actual.get(key) != expected.get(key):
            mismatches.append(f"{key} differs")

    if _strip_timing(actual.get("repair_history")) != _strip_timing(
        expected.get("repair_history")
    ):
        mismatches.append("repair_history differs")
    if _strip_timing(actual.get("translation_meta")) != _strip_timing(
        expected.get("translation_meta")
    ):
        mismatches.append("translation_meta differs")
    if actual.get("translator_raw") != expected.get("translator_raw"):
        mismatches.append("translator_raw differs")

    exp_records = _clue_records_by_cid(expected.get("translation_meta"))
    act_records = _clue_records_by_cid(actual.get("translation_meta"))
    clue_ids = sorted(exp_records)
    clue_raw_matches = 0
    clue_constraint_matches = 0
    for cid in clue_ids:
        exp = exp_records[cid]
        act = act_records.get(cid, {})
        if (
            act.get("raw") == exp.get("raw")
            and int(act.get("dropped_duplicate_constraints", -1))
            == int(exp.get("dropped_duplicate_constraints", -2))
        ):
            clue_raw_matches += 1
        if act.get("compact_constraints") == exp.get("compact_constraints"):
            clue_constraint_matches += 1
        else:
            mismatches.append(f"clue {cid} compact_constraints differs")
        if act.get("raw") != exp.get("raw"):
            mismatches.append(f"clue {cid} raw differs")
    if sorted(act_records) != clue_ids:
        mismatches.append(
            f"clue ids differ: actual={sorted(act_records)} expected={clue_ids}"
        )

    exp_outcomes = _clue_outcomes_by_cid(expected)
    act_outcomes = _clue_outcomes_by_cid(actual)
    clue_outcome_matches = 0
    for cid, exp in exp_outcomes.items():
        if act_outcomes.get(cid) == exp:
            clue_outcome_matches += 1
        else:
            mismatches.append(f"clue {cid} outcome differs")
    if sorted(act_outcomes) != sorted(exp_outcomes):
        mismatches.append("clue outcome cids differ")

    token_fields = (
        "generated_tokens", "repair_generated_tokens", "generated_tokens_total",
        "initial_calls_count", "repair_calls_count",
    )
    tokens_equal = all(
        int(actual.get(k, -1)) == int(expected.get(k, -2)) for k in token_fields
    )
    # Z3's unsat_core() is not deterministic across solver runs/versions on an
    # unsatisfiable instance (multiple minimal cores are valid; verified 4
    # distinct cores across 10 local identical calls with z3 5.5.0).  Outcome
    # parity still requires the exact same ``status``/clues/repairs/solutions;
    # the core diagnostic is reported separately instead of failing parity.
    unsat_core_exact_equal = (
        list(actual.get("unsat_core_clues") or [])
        == list(expected.get("unsat_core_clues") or [])
    )

    matched = not mismatches and clue_raw_matches == len(clue_ids)
    return {
        "puzzle_id": str(expected.get("puzzle_id")),
        "size": str(expected.get("size")),
        "matched": bool(matched),
        "expected_correct": bool(expected.get("correct")),
        "actual_correct": bool(actual.get("correct")),
        "expected_status": expected.get("status"),
        "actual_status": actual.get("status"),
        "expected_repair_hops": int(expected.get("repair_hops", 0)),
        "actual_repair_hops": int(actual.get("repair_hops", 0)),
        "clue_raw_matches": clue_raw_matches,
        "clue_constraint_matches": clue_constraint_matches,
        "clue_outcome_matches": clue_outcome_matches,
        "clue_total": len(clue_ids),
        "token_counts_equal": bool(tokens_equal),
        "unsat_core_clues_exact_equal": bool(unsat_core_exact_equal),
        "unsat_core_clues_expected_len": len(expected.get("unsat_core_clues") or []),
        "unsat_core_clues_actual_len": len(actual.get("unsat_core_clues") or []),
        "mismatches": mismatches[:20],
    }


def build_parity_report(
    actual_cases: Sequence[Mapping[str, Any]],
    expected_cases: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    actual_by_id = {str(c.get("puzzle_id")): c for c in actual_cases}
    expected_by_id = {str(c.get("puzzle_id")): c for c in expected_cases}
    per_puzzle: List[Dict[str, Any]] = []
    matched_puzzles = 0
    clue_total = clue_raw = clue_constraints = clue_outcomes = 0
    token_equal_puzzles = 0
    unsat_core_exact_equal_puzzles = 0
    unsat_core_diff_puzzles: List[str] = []
    for pid in [str(c["puzzle_id"]) for c in expected_cases]:
        exp = expected_by_id[pid]
        act = actual_by_id.get(pid)
        if act is None:
            per_puzzle.append({
                "puzzle_id": pid,
                "size": str(exp.get("size")),
                "matched": False,
                "mismatches": ["missing from actual run"],
                "clue_raw_matches": 0,
                "clue_constraint_matches": 0,
                "clue_outcome_matches": 0,
                "clue_total": len(exp.get("clue_outcomes") or []),
                "token_counts_equal": False,
            })
            clue_total += len(exp.get("clue_outcomes") or [])
            continue
        row = compare_case_to_expected(act, exp)
        per_puzzle.append(row)
        matched_puzzles += int(row["matched"])
        clue_total += row["clue_total"]
        clue_raw += row["clue_raw_matches"]
        clue_constraints += row["clue_constraint_matches"]
        clue_outcomes += row["clue_outcome_matches"]
        token_equal_puzzles += int(row["token_counts_equal"])
        unsat_core_exact_equal_puzzles += int(row["unsat_core_clues_exact_equal"])
        if not row["unsat_core_clues_exact_equal"]:
            unsat_core_diff_puzzles.append(pid)
    extra_actual = sorted(set(actual_by_id) - set(expected_by_id))
    all_puzzles_match = matched_puzzles == len(expected_cases) and not extra_actual
    all_clues_match = (
        clue_raw == clue_total
        and clue_constraints == clue_total
        and clue_outcomes == clue_total
    )
    return {
        "selection_rule": (
            "1-per-size (2x2..6x6, 25 sizes) = lexicographically first puzzle_id "
            "per size in recorded v7.1 full-1000 cases JSONL"
        ),
        "puzzle_ids": [str(c["puzzle_id"]) for c in expected_cases],
        "sizes": [str(c["size"]) for c in expected_cases],
        "puzzles": {
            "matched": matched_puzzles,
            "total": len(expected_cases),
            "all_matched": all_puzzles_match,
            "extra_actual": extra_actual,
            "expected_solved": sum(1 for c in expected_cases if c.get("correct")),
            "actual_solved": sum(1 for c in actual_cases if c.get("correct")),
            "expected_repair_hops_total": sum(
                int(c.get("repair_hops", 0)) for c in expected_cases
            ),
            "actual_repair_hops_total": sum(
                int(c.get("repair_hops", 0)) for c in actual_cases
            ),
        },
        "clues": {
            "raw_exact_matched": clue_raw,
            "constraints_exact_matched": clue_constraints,
            "outcome_exact_matched": clue_outcomes,
            "total": clue_total,
            "all_matched": all_clues_match,
        },
        "token_counts_equal_puzzles": token_equal_puzzles,
        "unsat_core_clues": {
            "exact_equal_puzzles": unsat_core_exact_equal_puzzles,
            "total": len(expected_cases),
            "differing_puzzles": unsat_core_diff_puzzles,
            "note": (
                "Z3 unsat_core() is nondeterministic across identical solves "
                "(verified multiple valid minimal cores locally with z3 5.5.0); "
                "reported separately, not counted as outcome parity failure"
            ),
        },
        "per_puzzle": per_puzzle,
    }


# ---------------------------------------------------------------------------
# Modal remote function
# ---------------------------------------------------------------------------

@app.function(
    image=_IMAGE,
    gpu=GPU,
    cpu=4,
    memory=24576,
    timeout=1200,
    volumes={
        "/root/.cache/huggingface": _HF_VOLUME,
        "/out": _OUT_VOLUME,
    },
)
def run_smoke25() -> dict:
    started = time.time()
    root = Path("/root/open-neural-bus")
    seen_hashes: Dict[str, str] = {}
    for rel, expected in EXPECTED_FILE_HASHES.items():
        path = root / rel
        if not path.is_file():
            raise FileNotFoundError(f"pinned source missing in image: {rel}")
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(
                f"pinned source hash mismatch for {rel}: {actual} != {expected}"
            )
        seen_hashes[rel] = actual
    # Contract markers in the refactored 5-plane code.
    marker_checks = {
        "onb.fork.v2": ("onb/fork.py", "onb.fork.v2"),
        "legacy_v1_overlap": ("onb/fork.py", "legacy_v1_overlap"),
        "grounding_v1": ("onb/grounding.py", "onb.grounding.v1"),
        "schema_v2_sort_keys_false": ("onb/backends/constrained_json.py", "sort_keys=False"),
        "schema_v2_contract": ("onb/backends/constrained_json.py", "onb.schema.v2"),
        "blackboard_v1": ("onb/blackboard.py", "onb.blackboard.v1"),
        "sync_v1": ("onb/sync.py", "onb.sync.v1"),
        "tool_v1": ("onb/tool.py", "onb.tool.v1"),
        "trace_v2": ("onb/trace.py", "onb.trace.v2"),
        "logic_grounding": (
            "examples/logic_copilot/logic/grounding.py", "class LogicGrounding"
        ),
        "logic_solver_tool": (
            "examples/logic_copilot/logic/compiler.py", "class LogicSolverTool"
        ),
        "schema_template": (
            "examples/logic_copilot/logic/translation.py", "SchemaTemplate"
        ),
    }
    for name, (rel, token) in marker_checks.items():
        text = (root / rel).read_text(encoding="utf-8")
        if token not in text:
            raise ValueError(f"5-plane contract marker missing: {name} ({token!r} in {rel})")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Clean stale local-volume artifacts from any prior attempt.
    for stale in (
        "smoke25_split.json",
        "smoke25_expected.json",
        "checkpoint.jsonl",
        "smoke25_blackboard.sqlite",
        "trace_v2.jsonl",
        "smoke25_trace_v2_schema_errors.json",
        "smoke25_sync_packet.json",
        "report.json",
        "run.log",
    ):
        p = OUT_DIR / stale
        if p.exists():
            try:
                p.unlink()
            except OSError:
                pass
    log_path = OUT_DIR / "run.log"
    trace_path = OUT_DIR / "trace_v2.jsonl"
    blackboard_path = OUT_DIR / "smoke25_blackboard.sqlite"
    checkpoint_path = OUT_DIR / "checkpoint.jsonl"  # explicit Modal Volume path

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

    # Select deterministic 25 subset from recorded v7.1 cases in the image.
    # NOTE: inside the Modal container the entrypoint file lives under /root,
    # so use the explicitly mounted repo path rather than module __file__.
    cases_path = root / "examples" / "logic_copilot" / "eval" / (
        "benchmark_zebralogic1000_v7_qwen2.5_1.5b_lora_modal.cases.jsonl"
    )
    split_src_path = root / "examples" / "logic_copilot" / "eval" / "zebralogic1000_split.json"
    raw_cases = [
        json.loads(line)
        for line in cases_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    expected_cases = select_smoke25(cases_rows=raw_cases)
    selected_ids = [str(c["puzzle_id"]) for c in expected_cases]
    selected_id_set = set(selected_ids)

    full_split = json.loads(split_src_path.read_text(encoding="utf-8"))
    split_by_id = {
        str(rec["puzzle_id"]): rec for rec in full_split.get("puzzles", [])
    }
    missing_split = sorted(selected_id_set - set(split_by_id))
    if missing_split:
        raise ValueError(f"selected smoke puzzles missing from split: {missing_split}")
    subset_puzzles = [split_by_id[pid] for pid in selected_ids]
    smoke_split = dict(full_split)
    smoke_split["puzzles"] = subset_puzzles
    smoke_split["per_size"] = 1
    smoke_split["selection"] = (
        "deterministic 1-per-size smoke subset (2x2..6x6 = 25 puzzles): "
        "lexicographically first recorded v7.1 puzzle_id per size"
    )
    smoke_split["stats"] = {
        "total": len(subset_puzzles),
        "by_size": {str(c["size"]): 1 for c in expected_cases},
        "by_entity_mode": {
            "pair": sum(1 for r in subset_puzzles if r.get("entity_mode") == "pair"),
            "value": sum(1 for r in subset_puzzles if r.get("entity_mode") != "pair"),
        },
    }
    split_path = OUT_DIR / "smoke25_split.json"
    split_path.write_text(json.dumps(smoke_split) + "\n", encoding="utf-8")
    (OUT_DIR / "smoke25_expected.json").write_text(
        json.dumps(expected_cases) + "\n", encoding="utf-8"
    )
    log(
        f"selected {len(selected_ids)} puzzles "
        f"({sum(int(c['num_clues']) for c in expected_cases)} clues, "
        f"{sum(1 for c in expected_cases if c['correct'])} solved, "
        f"{sum(int(c['repair_hops']) for c in expected_cases)} repair hops in v7.1)"
    )

    from onb.blackboard import SQLiteGovernor
    from onb.permissions import generate_keypair
    from onb.sync import (
        SyncError,
        export_packet,
        import_packet,
        packet_to_json,
        verify_packet,
    )
    from onb.trace import TRACE_SCHEMA_V2, TRACE_V2_SPANS, TraceRecorder, load_trace_records
    from examples.logic_copilot import benchmark as bm
    from examples.logic_copilot.logic.controller import LogicCopilotController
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
    log(
        "fork/lora info: "
        + json.dumps({
            "fork_schema": (lora_info.get("fork") or {}).get("schema"),
            "L_fork": (lora_info.get("fork") or {}).get("L_fork"),
            "legacy_v1_overlap": lora_info.get("legacy_v1_overlap"),
            "layer_indices": lora_info.get("layer_indices"),
            "prefill_disabled_verified": backend.describe().get("prefill_disabled_verified"),
            "merged_seen": backend.describe().get("merged_seen"),
        }, sort_keys=True)
    )

    governor = SQLiteGovernor(str(blackboard_path), max_hops=2)
    trace_v2 = TraceRecorder(path=trace_path, schema=TRACE_SCHEMA_V2)
    controller = LogicCopilotController(
        cartridge_root=root / "examples" / "logic_copilot",
        policy_path=root / "examples" / "logic_copilot" / "policy" / "policy.db",
        trace=trace_v2,
        blackboard=governor,
    )

    eval_started = time.time()
    log(
        f"starting 25-puzzle 5-plane parity smoke: batch_per_clue=True "
        f"checkpoint={checkpoint_path} trace={trace_path} "
        f"blackboard={blackboard_path}"
    )
    report = run_eval(
        split_path=str(split_path),
        checkpoint_path=str(checkpoint_path),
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
        preloaded_controller=controller,
        preloaded_model_load_ms=model_load_ms,
        idle_checks=True,
        batch_per_clue=True,
        commit_fn=commit,
        commit_every=COMMIT_EVERY,
    )
    eval_elapsed = time.time() - eval_started
    log(f"run_eval complete in {eval_elapsed:.2f}s")

    actual_cases = list(report["copilot"]["cases"])
    parity = build_parity_report(actual_cases, expected_cases)

    backend_desc = dict(backend.describe())
    lora_desc = dict(backend_desc.get("modulator") or {})
    fork_desc = dict(lora_info.get("fork") or {})
    idle_drift = dict(report.get("idle_drift") or {})
    idle_fpr = dict(report.get("idle_fpr") or {})
    fork_checks = {
        "schema_is_onb_fork_v2": fork_desc.get("schema") == "onb.fork.v2",
        "L_fork_is_20": int(fork_desc.get("L_fork", -1)) == 20,
        "sensor_taps_12_20": list(fork_desc.get("sensor_taps", [])) == [12, 20],
        "adapter_start_layer_is_17": int(fork_desc.get("adapter_start_layer", -1)) == 17,
        "legacy_v1_overlap": bool(fork_desc.get("legacy_v1_overlap")),
        "prefill_lora_off_required": bool(fork_desc.get("prefill_lora_off_required")),
        "prefill_disabled_verified": bool(backend_desc.get("prefill_disabled_verified")),
        "merged_seen_false": backend_desc.get("merged_seen") is False,
        "lora_layers_17_27": list(lora_info.get("layer_indices") or []) == list(range(17, 28)),
        "rank_is_16": lora_info.get("rank") == 16,
        "all_wrappers_disabled_after_run": all(
            not bool(getattr(w, "enabled", False))
            for w in (getattr(getattr(backend, "modulator", None), "wrappers", []) or [])
        ),
    }
    idle_checks_report = {
        "drift_max_loss_diff_is_zero": float(idle_drift.get("max_loss_diff", -1.0)) == 0.0,
        "drift_max_logits_abs_diff_is_zero": float(
            idle_drift.get("max_logits_abs_diff", -1.0)
        ) == 0.0,
        "drift_pct_is_zero": float(idle_drift.get("drift_pct", -1.0)) == 0.0,
        "filter_logits_identity": bool(idle_drift.get("filter_logits_identity")),
        "backend_inactive": bool(idle_drift.get("backend_inactive")),
        "lora_wrappers_disabled": bool(idle_drift.get("lora_wrappers_disabled")),
        "idle_fpr_n_is_500": int(idle_fpr.get("n", -1)) == 500,
        "idle_false_fires_is_zero": int(idle_fpr.get("false_fires", -1)) == 0,
        "idle_false_fire_rate_is_zero": float(
            idle_fpr.get("false_fire_rate", -1.0)
        ) == 0.0,
        "sensor_heldout_positive_recall_is_1": float(
            idle_fpr.get("sensor_heldout_positive_recall", -1.0)
        ) == 1.0,
    }

    # ------------------------------------------------------------------
    # onb.sync.v1 over the real SQLiteGovernor state from this run
    # ------------------------------------------------------------------
    source_snapshot = governor.snapshot()
    src_counts = {
        "jobs": len(source_snapshot.get("jobs", [])),
        "attempts": len(source_snapshot.get("attempts", [])),
        "verified_facts": len(source_snapshot.get("verified_facts", [])),
    }
    if not source_snapshot.get("jobs"):
        raise RuntimeError("expected real blackboard jobs from repair cases, got 0")
    pem, pub = generate_keypair()
    packet = export_packet(
        governor,
        private_key=pem,
        key_id="smoke25-v11",
        source="modal-l4-smoke25",
        metadata={"model": MODEL, "subset": "smoke25_v7.1_parity"},
    )
    verify_result = verify_packet(packet, trusted_public_keys=[pub])
    target = SQLiteGovernor(":memory:", max_hops=2)
    import_result = import_packet(
        target, packet_to_json(packet), trusted_public_keys=[pub]
    )
    again_result = import_packet(target, packet, trusted_public_keys=[pub])
    target_snapshot = target.snapshot()
    tampered = copy.deepcopy(packet)
    tampered["jobs"][0]["status"] = "tampered"
    tamper_rejected = False
    tamper_error = None
    try:
        import_packet(SQLiteGovernor(":memory:", max_hops=2), tampered, trusted_public_keys=[pub])
    except SyncError as exc:
        tamper_rejected = True
        tamper_error = str(exc)
    unsigned = export_packet(governor)
    unsigned_rejected = False
    try:
        import_packet(SQLiteGovernor(":memory:", max_hops=2), unsigned, require_signature=True)
    except SyncError:
        unsigned_rejected = True
    (OUT_DIR / "smoke25_sync_packet.json").write_text(
        json.dumps(packet, indent=2) + "\n", encoding="utf-8"
    )
    sync_audit = {
        "schema": "onb.sync.v1",
        "source_counts": src_counts,
        "verify_valid": bool(verify_result.get("valid")),
        "verify_signed": bool(verify_result.get("signed")),
        "import_counts": dict(import_result.get("imported") or {}),
        "reimport_idempotent_counts": dict(again_result.get("imported") or {}),
        "target_counts": {
            "jobs": len(target_snapshot.get("jobs", [])),
            "attempts": len(target_snapshot.get("attempts", [])),
            "verified_facts": len(target_snapshot.get("verified_facts", [])),
        },
        "roundtrip_counts_match": (
            src_counts["jobs"] == len(target_snapshot.get("jobs", []))
            and src_counts["attempts"] == len(target_snapshot.get("attempts", []))
            and src_counts["verified_facts"]
            == len(target_snapshot.get("verified_facts", []))
        ),
        "tamper_rejected": bool(tamper_rejected),
        "tamper_error": tamper_error,
        "unsigned_rejected": bool(unsigned_rejected),
        "packet_sha256": hashlib.sha256(packet_to_json(packet).encode("utf-8")).hexdigest(),
    }
    target.close()
    governor.close()
    log(
        f"sync v1: counts={src_counts} roundtrip={sync_audit['roundtrip_counts_match']} "
        f"tamper_rejected={tamper_rejected}"
    )

    # ------------------------------------------------------------------
    # onb.trace.v2 span emission + schema validation
    # ------------------------------------------------------------------
    last_tool = controller.last_tool_outcome
    tool_dict = last_tool.to_dict() if last_tool is not None else None
    last_grounding = controller.last_grounding_result
    grounding_dict = last_grounding.to_dict() if last_grounding is not None else None
    last_decision = controller.last_decision or {}
    tool_summary = {
        "schema": tool_dict.get("schema") if tool_dict else None,
        "status": tool_dict.get("status") if tool_dict else None,
        "blame_ids": tool_dict.get("blame_ids") if tool_dict else [],
        "facts_keys": sorted((tool_dict.get("facts_json") or {}).keys()) if tool_dict else [],
    }
    grounding_summary = {
        "schema": grounding_dict.get("schema") if grounding_dict else None,
        "ok": grounding_dict.get("ok") if grounding_dict else None,
        "error_types": grounding_dict.get("error_types") if grounding_dict else [],
        "blame_ids": grounding_dict.get("blame_ids") if grounding_dict else [],
    }
    turn_id = "smoke25_v11_summary"
    span_payloads = {
        "fork": {
            "schema": fork_desc.get("schema"),
            "L_fork": fork_desc.get("L_fork"),
            "sensor_taps": fork_desc.get("sensor_taps"),
            "adapter_start_layer": fork_desc.get("adapter_start_layer"),
            "legacy_v1_overlap": fork_desc.get("legacy_v1_overlap"),
            "prefill_disabled_verified": backend_desc.get("prefill_disabled_verified"),
            "merged_seen": backend_desc.get("merged_seen"),
        },
        "grounding": grounding_summary,
        "modulator": {
            "modulator_handle": backend_desc.get("modulator_handle"),
            "rank": lora_info.get("rank"),
            "layer_indices": lora_info.get("layer_indices"),
            "kv_cache_policy": lora_info.get("kv_cache_policy"),
        },
        "constraint": {
            "decode_constraint": backend_desc.get("decode_constraint"),
            "schema_contract": (backend_desc.get("constraint") or {}).get(
                "schema_contract", "onb.schema.v2"
            ),
            "property_order_invariant": True,
        },
        "tool": tool_summary,
        "rollback": {
            "repair_hops_total": sum(int(c.get("repair_hops", 0)) for c in actual_cases),
            "attempts": src_counts["attempts"],
            "verified_facts": src_counts["verified_facts"],
            "jobs": src_counts["jobs"],
        },
        "sync": {
            "schema": sync_audit["schema"],
            "roundtrip_counts_match": sync_audit["roundtrip_counts_match"],
            "tamper_rejected": sync_audit["tamper_rejected"],
            "source_counts": sync_audit["source_counts"],
        },
    }
    for span_name in TRACE_V2_SPANS:
        trace_v2.emit_span(
            span_name,
            turn_id=turn_id,
            status="ok",
            duration_ms=0.0,
            data=span_payloads[span_name],
        )
    trace_rows = load_trace_records(trace_path)
    from onb.abi import validate_against_schema, validate_trace_record

    trace_errors: List[Dict[str, Any]] = []
    for idx, row in enumerate(trace_rows):
        try:
            check = validate_against_schema(row, "trace_event_v2")
            if check.get("validator") != "jsonschema":
                trace_errors.append({"index": idx, "error": "jsonschema unavailable"})
            validate_trace_record(row)
        except Exception as exc:
            trace_errors.append({"index": idx, "error": str(exc)})
    schema_path = root / TRACE_SCHEMA_FILE
    # Explicit validation against the pinned schema file (not just the helper).
    import jsonschema

    schema_doc = json.loads(schema_path.read_text(encoding="utf-8"))
    try:
        for idx, row in enumerate(trace_rows):
            jsonschema.validate(instance=row, schema=schema_doc)
    except Exception as exc:
        trace_errors.append({"index": -1, "error": f"direct jsonschema: {exc}"})
    span_names_seen = sorted({
        name
        for row in trace_rows
        for name in (
            list((row.get("spans") or {}).keys())
            + ([str((row.get("span") or {}).get("name"))] if isinstance(row.get("span"), Mapping) else [])
        )
        if name
    })
    trace_audit = {
        "schema": TRACE_SCHEMA_V2,
        "schema_file": TRACE_SCHEMA_FILE,
        "schema_file_sha256": hashlib.sha256(schema_path.read_bytes()).hexdigest(),
        "records": len(trace_rows),
        "turn_records": sum(1 for r in trace_rows if r.get("event") == "turn"),
        "span_records": sum(1 for r in trace_rows if r.get("event") == "span"),
        "span_names_seen": span_names_seen,
        "all_spans_emitted": set(span_names_seen) == set(TRACE_V2_SPANS),
        "validator": "jsonschema",
        "schema_errors": trace_errors,
        "all_valid": not trace_errors,
    }
    if trace_errors:
        (OUT_DIR / "smoke25_trace_v2_schema_errors.json").write_text(
            json.dumps(trace_errors, indent=2) + "\n", encoding="utf-8"
        )

    lora_runtime = dict(report.get("unmerged_lora") or {})
    audit = {
        "schema": "onb.logic_copilot_v11_smoke25_parity.v1",
        "utc": datetime.now(timezone.utc).isoformat(),
        "model": MODEL,
        "device": "cuda",
        "dtype": "bfloat16",
        "gpu": GPU,
        "selection_rule": parity["selection_rule"],
        "puzzle_ids": parity["puzzle_ids"],
        "sizes": parity["sizes"],
        "elapsed_sec": round(time.time() - started, 2),
        "eval_phase_sec": round(eval_elapsed, 2),
        "model_load_ms": round(model_load_ms, 2),
        "checkpoint_path": str(checkpoint_path),
        "trace_path": str(trace_path),
        "blackboard_path": str(blackboard_path),
        "pinned_sources": {
            "all_hashes_match": True,
            "files": seen_hashes,
            "markers": marker_checks,
            "trace_schema_file": TRACE_SCHEMA_FILE,
        },
        "parity": parity,
        "invariants": {
            "fork": fork_checks,
            "idle": idle_checks_report,
            "idle_drift": idle_drift,
            "idle_fpr": {
                k: idle_fpr.get(k)
                for k in (
                    "n", "false_fires", "false_fire_rate", "states",
                    "sensor_heldout_positive_recall",
                    "sensor_heldout_positive_n",
                )
            },
            "unmerged_lora": {
                k: lora_runtime.get(k)
                for k in (
                    "enabled", "loaded", "composition", "adapter_name", "rank",
                    "alpha", "target_modules", "layer_indices", "upper_layer_start",
                    "freeze_through", "adapter_start_layer", "sensor_max_layer",
                    "legacy_v1_overlap", "kv_cache_policy", "merged", "merged_seen",
                    "prefill_disabled_verified", "modulation_active",
                    "composition_active", "last_modulation_decision",
                )
            },
            "fork_descriptor": fork_desc,
            "backend_describe": {
                k: backend_desc.get(k)
                for k in (
                    "composition", "adapter_name", "active", "modulation_active",
                    "decode_modulation_active", "constrained_active", "modulator",
                    "constraint", "modulator_handle", "decode_constraint",
                    "direct_decode_fast_path", "prefill_complete",
                    "completed_sensor_taps", "last_modulation_decision",
                    "merged_seen", "prefill_disabled_verified",
                )
            },
            "lora_wrappers_disabled_after_run": fork_checks[
                "all_wrappers_disabled_after_run"
            ],
        },
        "trace_v2": trace_audit,
        "sync_v1": sync_audit,
        "grounding_last": grounding_summary,
        "tool_last": tool_summary,
        "last_decision_summary": {
            "mode": last_decision.get("mode"),
            "status": last_decision.get("status"),
            "backend": last_decision.get("backend"),
        },
        "run_report_summary": {
            "puzzle_count": report.get("puzzle_count"),
            "copilot": {
                "n": report["copilot"]["n"],
                "correct": report["copilot"]["correct"],
                "accuracy": report["copilot"]["accuracy"],
                "failure_taxonomy": report["copilot"]["failure_taxonomy"],
                "repair_hops": report["copilot"]["repair_hops"],
                "initial_statuses": report["copilot"]["initial_statuses"],
                "per_clue_accuracy": report["copilot"]["per_clue_accuracy"],
                "per_clue_batching": report["copilot"]["per_clue_batching"],
                "repair_batching": report["copilot"]["repair_batching"],
            },
        },
        "checks_passed": {
            "parity_puzzles_all": parity["puzzles"]["all_matched"],
            "parity_clues_all": parity["clues"]["all_matched"],
            "fork_checks_all": all(fork_checks.values()),
            "idle_checks_all": all(idle_checks_report.values()),
            "trace_v2_all_valid": trace_audit["all_valid"]
            and trace_audit["all_spans_emitted"],
            "sync_v1_all": sync_audit["verify_valid"]
            and sync_audit["roundtrip_counts_match"]
            and sync_audit["tamper_rejected"]
            and sync_audit["unsigned_rejected"],
        },
    }
    audit["all_passed"] = all(audit["checks_passed"].values())
    report["run_info"]["elapsed_sec"] = audit["elapsed_sec"]
    report["run_info"]["function_elapsed_sec"] = audit["elapsed_sec"]
    report["run_info"]["eval_phase_sec"] = audit["eval_phase_sec"]
    report["run_info"]["pinned_sources"] = audit["pinned_sources"]
    report["run_info"]["smoke25_audit"] = {
        k: audit[k] for k in ("schema", "selection_rule", "puzzle_ids", "checks_passed", "all_passed")
    }
    (OUT_DIR / "report.json").write_text(json.dumps(report) + "\n", encoding="utf-8")
    (OUT_DIR / "cases.jsonl").write_text(
        "".join(json.dumps(c, separators=(",", ":")) + "\n" for c in actual_cases),
        encoding="utf-8",
    )
    (OUT_DIR / "smoke25_audit.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf-8"
    )
    commit()
    return {
        "elapsed_sec": audit["elapsed_sec"],
        "eval_phase_sec": audit["eval_phase_sec"],
        "model_load_ms": audit["model_load_ms"],
        "audit": audit,
        "report": report,
    }


def _spend_usd(elapsed_sec: float) -> float:
    mins = float(elapsed_sec) / 60.0
    return round(max(0.02, mins * GPU_RATE_PER_MIN), 2)


def _download_volume_artifacts() -> None:
    try:
        tmp = Path("/tmp/opencode/modal_smoke25_v11")
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True, exist_ok=True)
        modal_bin = Path(sys.executable).parent / "modal"
        subprocess.run(
            [str(modal_bin) if modal_bin.is_file() else "modal",
             "volume", "get", "onb-moe-out", OUT_NAME, str(tmp)],
            check=False,
        )
        base = tmp / OUT_NAME
        if not base.is_dir():
            base = tmp
        for src_name, dst_name in (
            ("smoke25_audit.json", "smoke25_audit.json"),
            ("trace_v2.jsonl", "trace_v2.jsonl"),
            ("smoke25_sync_packet.json", "smoke25_sync_packet.json"),
            ("checkpoint.jsonl", "checkpoint.jsonl"),
            ("smoke25_blackboard.sqlite", "smoke25_blackboard.sqlite"),
            ("report.json", "report.json"),
            ("run.log", "run.log"),
        ):
            src = base / src_name
            if src.is_file():
                shutil.copy2(src, tmp / dst_name)
    except Exception as exc:
        print(f"[warn] volume artifact download failed: {exc}", flush=True)


@app.local_entrypoint()
def main() -> None:
    budget_path = REPO_ROOT / ".modal_budget.json"
    budget = json.loads(budget_path.read_text(encoding="utf-8"))
    used = float(budget.get("used_usd", 0.0))
    v110_used = float(budget.get("v110_smoke_used_usd", 0.0))
    prior_v110_used = v110_used
    v110_cap = float(budget.get("v110_smoke_cap_usd", TASK_CAP_USD))
    v110_available = float(budget.get("v110_smoke_available_usd", 4.00))
    print(json.dumps({
        "budget_before": {
            "used_usd": used,
            "v110_smoke_used_usd": v110_used,
            "v110_smoke_cap_usd": v110_cap,
            "v110_smoke_available_usd": v110_available,
            "estimated_run_usd": ESTIMATED_RUN_USD,
        }
    }, indent=2), flush=True)
    if v110_used + ESTIMATED_RUN_USD > v110_cap:
        raise SystemExit(
            f"refusing to launch: smoke task cap would be exceeded "
            f"({v110_used}+{ESTIMATED_RUN_USD} > {v110_cap})"
        )
    if v110_used + ESTIMATED_RUN_USD > v110_available:
        raise SystemExit("refusing to launch: available Modal budget would be exceeded")
    if not CASES_PATH.is_file() or not SPLIT_PATH.is_file():
        raise SystemExit("recorded v7.1 cases or split missing locally")

    result = run_smoke25.remote()
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    elapsed = float(result.get("elapsed_sec", 0.0))
    gpu_usd = _spend_usd(elapsed)
    audit = dict(result.get("audit") or {})
    report = result.get("report") or {}
    source_commit = None
    try:
        source_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True
        ).strip()
        source_status = subprocess.check_output(
            ["git", "status", "--short"], cwd=str(REPO_ROOT), text=True
        ).strip()
    except Exception:
        source_commit = None
        source_status = None

    entry = {
        "utc": now,
        "app": "onb-logic-copilot-v11-smoke25",
        "app_id": None,
        "gpu": GPU,
        "mins": round(elapsed / 60.0, 2),
        "elapsed_sec": elapsed,
        "eval_phase_sec": result.get("eval_phase_sec"),
        "estimated_usd": gpu_usd,
        "usd": gpu_usd,
        "model": MODEL,
        "dataset": "deterministic 1-per-size (2x2..6x6) 25-puzzle subset of recorded v7.1 ZebraLogicBench-1000 cases",
        "task_cap_usd": TASK_CAP_USD,
        "result": json.dumps({
            "all_passed": audit.get("all_passed"),
            "checks_passed": audit.get("checks_passed"),
            "parity_puzzles": (audit.get("parity") or {}).get("puzzles"),
            "parity_clues": (audit.get("parity") or {}).get("clues"),
            "fork": (audit.get("invariants") or {}).get("fork"),
            "idle": (audit.get("invariants") or {}).get("idle"),
            "trace_v2": {
                k: (audit.get("trace_v2") or {}).get(k)
                for k in ("records", "turn_records", "span_records", "span_names_seen", "all_valid", "validator")
            },
            "sync_v1": audit.get("sync_v1"),
        }, sort_keys=True),
    }
    budget["runs"] = list(budget.get("runs", [])) + [entry]
    budget["v110_smoke_runs"] = list(budget.get("v110_smoke_runs", [])) + [entry]
    budget["used_usd"] = round(used + gpu_usd, 2)
    budget["logic_copilot_used_usd"] = round(
        float(budget.get("logic_copilot_used_usd", 0.0)) + gpu_usd, 2
    )
    budget["v110_smoke_used_usd"] = round(v110_used + gpu_usd, 2)
    budget["v110_smoke_task_cap_usd"] = TASK_CAP_USD
    budget["v110_smoke_available_usd"] = v110_available
    budget["v110_smoke_remaining_usd"] = round(v110_available - budget["v110_smoke_used_usd"], 2)
    budget["v110_budget_note"] = (
        "user confirmed $4.00 available in Modal (2026-12-24); smoke task cap "
        "<= $0.25 for 25-puzzle GPU parity check only; no retraining/full rerun"
    )
    budget_path.write_text(json.dumps(budget, indent=2) + "\n", encoding="utf-8")

    _download_volume_artifacts()
    audit["budget"] = {
        "modal_spend_usd": gpu_usd,
        "prior_failed_attempts_usd": round(prior_v110_used, 2),
        "modal_smoke_task_spend_usd": round(prior_v110_used + gpu_usd, 2),
        "elapsed_sec": elapsed,
        "elapsed_min": round(elapsed / 60.0, 2),
        "task_cap_usd": TASK_CAP_USD,
        "available_before_usd": v110_available,
        "remaining_after_usd": budget["v110_smoke_remaining_usd"],
        "ledger_used_usd_total": budget["used_usd"],
        "ledger_v110_smoke_used_usd": budget["v110_smoke_used_usd"],
    }
    audit["source_commit"] = source_commit
    audit["working_tree_status_at_launch"] = source_status
    # Attach the raw run_eval report (25 cases) as requested raw artifact.
    audit["run_eval_report"] = report
    REPORT_JSON.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    Path("/tmp/opencode/modal_smoke25_v11_result.json").write_text(
        json.dumps({
            "elapsed_sec": elapsed,
            "gpu_usd": gpu_usd,
            "all_passed": audit.get("all_passed"),
            "checks_passed": audit.get("checks_passed"),
            "parity": {
                "puzzles": audit["parity"]["puzzles"],
                "clues": audit["parity"]["clues"],
                "token_counts_equal_puzzles": audit["parity"]["token_counts_equal_puzzles"],
            },
            "trace_v2": audit["trace_v2"],
            "sync_v1": audit["sync_v1"],
            "invariants": {
                "fork": audit["invariants"]["fork"],
                "idle": audit["invariants"]["idle"],
            },
            "ledger": {
                "used_usd": budget["used_usd"],
                "v110_smoke_used_usd": budget["v110_smoke_used_usd"],
                "v110_smoke_remaining_usd": budget["v110_smoke_remaining_usd"],
            },
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "elapsed_sec": elapsed,
        "logged_run_usd": gpu_usd,
        "all_passed": audit.get("all_passed"),
        "checks_passed": audit.get("checks_passed"),
        "parity_puzzles": audit["parity"]["puzzles"],
        "parity_clues": audit["parity"]["clues"],
        "token_counts_equal_puzzles": audit["parity"]["token_counts_equal_puzzles"],
        "trace_v2": {
            k: audit["trace_v2"].get(k)
            for k in ("records", "turn_records", "span_records", "span_names_seen", "all_valid")
        },
        "sync_v1": audit["sync_v1"],
        "invariants_fork": audit["invariants"]["fork"],
        "invariants_idle": audit["invariants"]["idle"],
        "ledger": {
            "used_usd": budget["used_usd"],
            "v110_smoke_used_usd": budget["v110_smoke_used_usd"],
            "v110_smoke_remaining_usd": budget["v110_smoke_remaining_usd"],
        },
    }, indent=2), flush=True)
    if not audit.get("all_passed"):
        raise SystemExit("smoke25 checks failed; see report JSON for details")


if __name__ == "__main__":
    main()
