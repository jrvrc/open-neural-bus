#!/usr/bin/env python3
"""1,000-puzzle ZebraLogic four-role stigmergic swarm evaluation.

Three arms on one frozen ``Qwen/Qwen2.5-1.5B-Instruct`` host:

* **Arm 1** — single cartridge baseline ``v7.1`` (reused, never re-spent on
  GPU): ``886/1,000`` puzzles, per-clue final ``10,209/10,388``.
* **Arm 2** — matched-compute ``best-of-N`` Parser A clones at ``T=0.4`` with
  Z3 ``unique_sat`` / strict-majority vote, hard-capped at Arm 3's total extra
  decode tokens; no verifier, rewriter, Parser B or pheromone.
* **Arm 3** — four-role heterogeneous stigmergic swarm over
  ``onb.blackboard.v1`` (SQLite pheromone + verified facts + attempts) with
  ``R <= 3`` rounds, ``rho`` evaporation, frozen-host canonical rewriter and
  rollback-on-regress.

Evaluation is round-synchronized globally across the corpus so GPU roles batch
across puzzles while each puzzle keeps an independent SQLite blackboard job.
"""

from __future__ import annotations

import argparse
import collections
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import hashlib

from . import benchmark as bm
from . import swarm
from . import zebralogic100_eval as z100
from .logic import compiler, translation, zebralogic_bench
from .logic import swarm_synth

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEFAULT_SPLIT = HERE / "eval" / "zebralogic1000_split.json"
DEFAULT_CASES = (
    HERE
    / "eval"
    / "benchmark_zebralogic1000_v7_qwen2.5_1.5b_lora_modal.cases.jsonl"
)
DEFAULT_V71_REPORT = (
    HERE
    / "eval"
    / "benchmark_zebralogic1000_v7_qwen2.5_1.5b_lora_modal.json"
)
DEFAULT_VERIFIER_ADAPTER = HERE / "adapters" / "swarm_verifier_lora"
DEFAULT_PARSER_B_ADAPTER = HERE / "adapters" / "swarm_parser_b_lora"
DEFAULT_PARSER_A_ADAPTER = HERE / "adapters" / "logic_lora"

SWARM_EVAL_SCHEMA = "onb.logic_swarm_eval.v1"
COMPLEXITY_SIZES = {
    "Small": {"2x2", "2x3", "2x4", "2x5", "2x6", "3x2", "3x3", "4x2"},
    "Medium": {"3x4", "3x5", "3x6", "4x3", "4x4", "5x2", "6x2"},
    "Large": {"4x5", "5x3", "4x6", "5x4", "6x3"},
    "X-Large": {"5x5", "6x4", "5x6", "6x5", "6x6"},
}
SIZE_TO_COMPLEXITY = {
    size: name for name, sizes in COMPLEXITY_SIZES.items() for size in sizes
}


def _failure_for(status: str, correct: bool, coverage_complete: bool = True) -> Optional[str]:
    if status == "unique_sat":
        if not coverage_complete:
            return "incomplete_coverage"
        return None if correct else "wrong_solution"
    if status == "multi_sat":
        return "under_constrained"
    if status == "unsat":
        return "unsat"
    if status == "timeout":
        return "timeout"
    return status or "unknown"


def _parse_header(puzzle: Any) -> Any:
    try:
        return translation.parse_puzzle_header(puzzle.prompt)
    except translation.HeaderParseError:
        return translation.parse_puzzle_header(
            puzzle.prompt,
            fallback_num_positions=puzzle.num_positions,
            fallback_categories=puzzle.categories,
        )


def _clean_constraint_node(node: Mapping[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key in ("op", "a", "b", "k"):
        if key in node:
            out[key] = node[key]
    return out


def extract_parser_a_initial(case: Mapping[str, Any]) -> Dict[int, List[Dict[str, Any]]]:
    """Recover saved v7.1 Parser A per-clue initial constraints (pre-repair)."""
    meta = case.get("translation_meta") or {}
    by_cid: Dict[int, List[Dict[str, Any]]] = {}
    records = meta.get("per_clue_records") or []
    if records:
        for rec in records:
            cid = int(rec["cid"])
            for node in rec.get("compact_constraints") or []:
                by_cid.setdefault(cid, []).append(_clean_constraint_node(node))
    if not by_cid:
        for node in meta.get("initial_compact_constraints") or []:
            cid = int(node["cid"])
            by_cid.setdefault(cid, []).append(_clean_constraint_node(node))
    return by_cid


def nodes_with_cid(
    by_cid: Mapping[int, Sequence[Mapping[str, Any]]],
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for cid in sorted(int(c) for c in by_cid):
        for node in by_cid[int(cid)]:
            item = _clean_constraint_node(node)
            item["cid"] = int(cid)
            out.append(item)
    return out


def load_eval_inputs(
    split_path: str | Path = DEFAULT_SPLIT,
    cases_path: str | Path = DEFAULT_CASES,
    *,
    verifier_manifest_path: str | Path | None = None,
    parser_b_manifest_path: str | Path | None = None,
) -> Dict[str, Any]:
    split_data, puzzles = zebralogic_bench.load_split_puzzles(split_path)
    cases: Dict[str, Dict[str, Any]] = {}
    with Path(cases_path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            cases[str(rec["puzzle_id"])] = rec
    if len(puzzles) != 1000:
        raise ValueError(f"expected 1000 split puzzles, got {len(puzzles)}")
    if len(cases) != 1000:
        raise ValueError(f"expected 1000 saved v7.1 cases, got {len(cases)}")
    pids: List[str] = []
    headers: Dict[str, Any] = {}
    initial_by_cid: Dict[str, Dict[int, List[Dict[str, Any]]]] = {}
    for puzzle in puzzles:
        pid = str(puzzle.puzzle_id)
        if pid not in cases:
            raise ValueError(f"saved v7.1 case missing for puzzle {pid}")
        header = _parse_header(puzzle)
        pids.append(pid)
        headers[pid] = header
        by_cid = extract_parser_a_initial(cases[pid])
        cids = set(range(1, len(header.clues) + 1))
        if set(by_cid) != cids:
            raise ValueError(
                f"puzzle {pid}: saved Parser A cids {sorted(by_cid)} != {sorted(cids)}"
            )
        if any(not by_cid[cid] for cid in cids):
            raise ValueError(f"puzzle {pid}: empty saved Parser A constraint")
        initial_by_cid[pid] = {cid: list(by_cid[cid]) for cid in sorted(cids)}
    tau_flag = None
    verifier_manifest = None
    if verifier_manifest_path is not None:
        verifier_manifest = json.loads(
            Path(verifier_manifest_path).read_text(encoding="utf-8")
        )
        tau_flag = float(verifier_manifest["tau_flag"])
        if verifier_manifest.get("merged") is not False:
            raise ValueError("verifier adapter manifest must say merged=false")
        if not bool(verifier_manifest.get("gate_met")):
            raise ValueError("verifier adapter gate not met")
        val = verifier_manifest.get("validation") or {}
        if float(val.get("hard_negative_rejection", 0.0)) < 0.92:
            raise ValueError("verifier hard-negative rejection gate < 0.92")
        if float(val.get("false_alarm_rate", 1.0)) > 0.05 + 1e-12:
            raise ValueError("verifier false-alarm gate > 0.05")
    parser_b_manifest = None
    if parser_b_manifest_path is not None:
        parser_b_manifest = json.loads(
            Path(parser_b_manifest_path).read_text(encoding="utf-8")
        )
        if parser_b_manifest.get("merged") is not False:
            raise ValueError("Parser B adapter manifest must say merged=false")
        if not bool(parser_b_manifest.get("gate_met")):
            raise ValueError("Parser B adapter gate not met")
        tf = parser_b_manifest.get("val_teacher_forced") or {}
        cg = parser_b_manifest.get("val_constrained_sample") or {}
        if float(tf.get("exact_accuracy", 0.0)) < 0.95:
            raise ValueError("Parser B teacher-forced gate < 0.95")
        if float(cg.get("exact_accuracy", 0.0)) < 0.95:
            raise ValueError("Parser B constrained gate < 0.95")
    return {
        "split_data": split_data,
        "puzzles": puzzles,
        "puzzle_by_id": {str(p.puzzle_id): p for p in puzzles},
        "pids": pids,
        "headers": headers,
        "initial_by_cid": initial_by_cid,
        "saved_cases": cases,
        "tau_flag": tau_flag,
        "verifier_manifest": verifier_manifest,
        "parser_b_manifest": parser_b_manifest,
    }


# ---------------------------------------------------------------------------
# Arm 3 — heterogeneous stigmergic swarm (globally batched rounds)
# ---------------------------------------------------------------------------


def _schema_cache_key(header: Any) -> tuple:
    return (
        int(header.num_positions),
        tuple(
            (cat.name, cat.display_name, tuple(cat.values))
            for cat in header.categories
        ),
    )


_PARSER_B_GENERIC_SCHEMA_CACHE: Dict[int, Dict[str, Any]] = {}


def parser_b_generic_schema(num_positions: int) -> Dict[str, Any]:
    """Position-generic constrained JSON schema for globally batched Parser B.

    Parser B prompts already contain the complete entity table and matched
    candidate line, and every decoded constraint is still validated against
    the puzzle's strict entity enum by ``normalize_single_clue_constraints``.
    Keeping the schema independent of puzzle-specific entity values lets the
    SAME schema (and batch) cover all puzzles with the same grid width, while
    still hard-constraining JSON structure, operator choice, and ``k`` range.
    """
    n = int(num_positions)
    if n in _PARSER_B_GENERIC_SCHEMA_CACHE:
        return _PARSER_B_GENERIC_SCHEMA_CACHE[n]
    variants: List[Dict[str, Any]] = []
    for op in translation.TRANSLATION_OPS:
        props: Dict[str, Any] = {
            "op": {"const": op},
            "a": {"type": "string"},
        }
        required = ["op", "a"]
        if (
            op in translation.BINARY_TRANSLATION_OPS
            or op in translation.DISTANCE_TRANSLATION_OPS
        ):
            props["b"] = {"type": "string"}
            required.append("b")
        if op in translation.POSITION_TRANSLATION_OPS:
            props["k"] = {
                "type": "integer",
                "enum": list(range(1, n + 1)),
            }
            required.append("k")
        elif op in translation.DISTANCE_TRANSLATION_OPS:
            props["k"] = {
                "type": "integer",
                "enum": list(range(1, max(2, n))),
            }
            required.append("k")
        variants.append({
            "type": "object",
            "additionalProperties": False,
            "required": required,
            "properties": props,
        })
    schema = translation.build_single_clue_schema_template(
        max_constraints=2
    ).bind({"variants": variants})
    _PARSER_B_GENERIC_SCHEMA_CACHE[n] = schema
    return schema


def run_arm3_swarm(
    *,
    inputs: Mapping[str, Any],
    tau_flag: float,
    model: Any,
    tokenizer: Any,
    frozen_backend: Any,
    constrained_backend: Any,
    device: str,
    yes_id: int,
    no_id: int,
    verifier_batch_size: int = 64,
    rewriter_batch_size: int = 32,
    parser_b_batch_size: int = 8,
    parser_b_max_new_tokens: int = 96,
    rewriter_max_new_tokens: int = 40,
    max_rounds: int = 3,
    rho: float = swarm.DEFAULT_RHO,
    tau_pheromone: float = swarm.DEFAULT_TAU_PHEROMONE,
    trace: Any = None,
    log_fn: Callable[[str], None] = print,
) -> Dict[str, Any]:
    pids: List[str] = list(inputs["pids"])
    headers = inputs["headers"]
    initial_by_cid = inputs["initial_by_cid"]
    t0 = time.time()

    # Initial inverse-verifier scoring on ALL 10,388 clues (including
    # unique_sat) in one globally length-sorted batched pass.
    all_items: List[Tuple[str, int]] = []
    all_prompts: List[str] = []
    for pid in pids:
        header = headers[pid]
        for cid in range(1, len(header.clues) + 1):
            nodes = initial_by_cid[pid][cid]
            all_items.append((pid, cid))
            all_prompts.append(swarm.verifier_prompt(header, cid, nodes))
    log_fn(
        f"[arm3] initial verifier scoring on {len(all_prompts)} clues "
        f"(batch_size={verifier_batch_size})"
    )
    t_v0 = time.time()
    initial_score_list = swarm.score_verifier_batch(
        model,
        tokenizer,
        frozen_backend,
        all_prompts,
        yes_id=int(yes_id),
        no_id=int(no_id),
        device=device,
        adapter_name="inverse_verifier",
        batch_size=int(verifier_batch_size),
    )
    verifier_initial_sec = time.time() - t_v0
    if len(initial_score_list) != len(all_items):
        raise RuntimeError("initial verifier scoring returned wrong length")
    initial_scores: Dict[str, Dict[int, Dict[str, Any]]] = {pid: {} for pid in pids}
    verifier_prompt_tokens_by_pid: Dict[str, int] = {pid: 0 for pid in pids}
    for (pid, cid), score in zip(all_items, initial_score_list):
        initial_scores[pid][cid] = score
        verifier_prompt_tokens_by_pid[pid] += int(score.get("prompt_tokens", 0))
    def _empty_cuda_cache() -> None:
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    _empty_cuda_cache()
    log_fn(
        f"[arm3] initial verifier done in {verifier_initial_sec:.1f}s; "
        f"flagged={sum(1 for s in initial_score_list if float(s['p_yes']) < float(tau_flag))}"
    )

    schema_cache: Dict[tuple, Dict[str, Any]] = {}
    parser_b_schema_cache: Dict[int, Dict[str, Any]] = {}
    verifier_forward_calls = {"count": len(initial_score_list)}
    verifier_candidate_prompt_tokens = {"count": 0}
    rewriter_prompt_tokens_by_pid: Dict[str, int] = {pid: 0 for pid in pids}
    parser_b_prompt_tokens_by_pid: Dict[str, int] = {pid: 0 for pid in pids}
    phase_timing = {
        "initial_verifier_sec": verifier_initial_sec,
        "rewriter_decode_sec": 0.0,
        "parser_b_decode_sec": 0.0,
        "candidate_verifier_sec": 0.0,
        "corpus_rounds_other_sec": 0.0,
    }

    def _get_schema(header: Any) -> Dict[str, Any]:
        key = _schema_cache_key(header)
        schema = schema_cache.get(key)
        if schema is None:
            schema = translation.build_single_clue_schema(header)
            schema_cache[key] = schema
        return schema

    def global_verifier(items: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
        if not items:
            return []
        prompts = [
            swarm.verifier_prompt(it["header"], int(it["cid"]), it["constraints"])
            for it in items
        ]
        t = time.time()
        scores = swarm.score_verifier_batch(
            model,
            tokenizer,
            frozen_backend,
            prompts,
            yes_id=int(yes_id),
            no_id=int(no_id),
            device=device,
            adapter_name="inverse_verifier",
            batch_size=int(verifier_batch_size),
        )
        phase_timing["candidate_verifier_sec"] += time.time() - t
        if len(scores) != len(items):
            raise RuntimeError("candidate verifier returned wrong length")
        verifier_forward_calls["count"] += len(scores)
        for it, score in zip(items, scores):
            pid = str(it["puzzle_id"])
            verifier_prompt_tokens_by_pid[pid] = (
                verifier_prompt_tokens_by_pid.get(pid, 0)
                + int(score.get("prompt_tokens", 0))
            )
            verifier_candidate_prompt_tokens["count"] += int(
                score.get("prompt_tokens", 0)
            )
        _empty_cuda_cache()
        return scores

    def global_rewriter(items: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
        if not items:
            return []
        prompts = [str(it["prompt"]) for it in items]
        t = time.time()
        results = swarm.decode_rewriter_batch(
            model,
            tokenizer,
            frozen_backend,
            prompts,
            device=device,
            max_new_tokens=int(rewriter_max_new_tokens),
            batch_size=int(rewriter_batch_size),
        )
        phase_timing["rewriter_decode_sec"] += time.time() - t
        if len(results) != len(items):
            raise RuntimeError("rewriter returned wrong length")
        for it, res in zip(items, results):
            pid = str(it["puzzle_id"])
            rewriter_prompt_tokens_by_pid[pid] = (
                rewriter_prompt_tokens_by_pid.get(pid, 0)
                + int(res.get("prompt_tokens", 0))
            )
            res["used"] = bool(str(res.get("text", "")).strip())
        _empty_cuda_cache()
        return results

    def global_parser_b(items: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
        if not items:
            return []
        out: List[Optional[Dict[str, Any]]] = [None] * len(items)
        # Group by grid width using the position-generic schema so Parser B
        # batches across all puzzles (per-puzzle entity enums are validated in
        # Python after decode), avoiding hundreds of batch-size-1 decodes.
        group_indices: Dict[int, List[int]] = collections.OrderedDict()
        for idx, it in enumerate(items):
            group_indices.setdefault(int(it["header"].num_positions), []).append(idx)
        t = time.time()
        for key, idxs in group_indices.items():
            schema = parser_b_schema_cache.get(int(key))
            if schema is None:
                schema = parser_b_generic_schema(int(key))
                parser_b_schema_cache[int(key)] = schema
            prompts = [str(items[i]["prompt"]) for i in idxs]
            results = swarm.decode_constrained_batch(
                model,
                tokenizer,
                constrained_backend,
                prompts,
                schema=schema,
                adapter_name="parser_b",
                device=device,
                max_new_tokens=int(parser_b_max_new_tokens),
                temperature=0.0,
                batch_size=int(parser_b_batch_size),
                seed_base=7000,
            )
            if len(results) != len(idxs):
                raise RuntimeError("parser_b returned wrong length")
            for i, res in zip(idxs, results):
                out[i] = res
                pid = str(items[i]["puzzle_id"])
                parser_b_prompt_tokens_by_pid[pid] = (
                    parser_b_prompt_tokens_by_pid.get(pid, 0)
                    + int(res.get("prompt_tokens", 0))
                )
        phase_timing["parser_b_decode_sec"] += time.time() - t
        _empty_cuda_cache()
        return [r for r in out if r is not None]

    corpus_puzzles = [
        {
            "puzzle_id": pid,
            "header": headers[pid],
            "initial_by_cid": initial_by_cid[pid],
            "initial_verifier_scores": initial_scores[pid],
        }
        for pid in pids
    ]
    board = swarm.CluePheromoneBoard(
        ":memory:",
        max_hops=int(max_rounds),
        rollback_on_regress=True,
        rho=float(rho),
        tau_pheromone=float(tau_pheromone),
    )
    t_c0 = time.time()
    corpus = swarm.run_swarm_corpus(
        corpus_puzzles,
        verifier_batch_fn=global_verifier,
        rewriter_batch_fn=global_rewriter,
        parser_b_batch_fn=global_parser_b,
        board=board,
        tau_flag=float(tau_flag),
        rho=float(rho),
        tau_pheromone=float(tau_pheromone),
        max_rounds=int(max_rounds),
        trace=trace,
    )
    phase_timing["corpus_rounds_sec"] = time.time() - t_c0
    elapsed = time.time() - t0
    role_tokens = {
        "verifier_initial_prompt_tokens": int(
            sum(verifier_prompt_tokens_by_pid.values())
        ),
        "verifier_candidate_prompt_tokens": int(
            verifier_candidate_prompt_tokens["count"]
        ),
        "verifier_forward_calls": int(verifier_forward_calls["count"]),
        "rewriter_prompt_tokens": int(
            sum(rewriter_prompt_tokens_by_pid.values())
        ),
        "parser_b_prompt_tokens": int(
            sum(parser_b_prompt_tokens_by_pid.values())
        ),
        "rewriter_generated_tokens": int(
            corpus["totals"]["rewriter_generated_tokens"]
        ),
        "parser_b_generated_tokens": int(
            corpus["totals"]["parser_b_generated_tokens"]
        ),
        "extra_decode_tokens": int(corpus["totals"]["extra_decode_tokens"]),
        "verifier_prompt_tokens_by_pid": verifier_prompt_tokens_by_pid,
        "rewriter_prompt_tokens_by_pid": rewriter_prompt_tokens_by_pid,
        "parser_b_prompt_tokens_by_pid": parser_b_prompt_tokens_by_pid,
    }
    log_fn(
        f"[arm3] corpus done in {elapsed:.1f}s: "
        f"rewriter_tokens={role_tokens['rewriter_generated_tokens']} "
        f"parser_b_tokens={role_tokens['parser_b_generated_tokens']} "
        f"extra_tokens={role_tokens['extra_decode_tokens']} "
        f"rounds_hist={corpus['totals']['rounds_histogram']}"
    )
    return {
        "corpus": corpus,
        "initial_verifier_scores": initial_scores,
        "initial_score_list": initial_score_list,
        "all_items": all_items,
        "elapsed_sec": elapsed,
        "phase_timing": phase_timing,
        "role_tokens": role_tokens,
        "tau_flag": float(tau_flag),
        "rho": float(rho),
        "tau_pheromone": float(tau_pheromone),
        "max_rounds": int(max_rounds),
        "board": board,
    }


# ---------------------------------------------------------------------------
# Arm 2 — matched-compute best-of-N Parser A at T=0.4
# ---------------------------------------------------------------------------


def run_arm2_parser_a(
    *,
    inputs: Mapping[str, Any],
    initial_statuses: Mapping[str, str],
    token_budget: int,
    model: Any,
    tokenizer: Any,
    constrained_backend: Any,
    device: str,
    parser_a_adapter: str = "parser_a",
    temperature: float = swarm.DEFAULT_ARM2_TEMPERATURE,
    max_new_tokens: int = swarm.DEFAULT_ARM2_MAX_TOKENS,
    min_tokens: int = 8,
    max_passes: int = 6,
    max_single_clue_cycles: int = 4,
    deadline: Optional[float] = None,
    log_fn: Callable[[str], None] = print,
) -> Dict[str, Any]:
    pids: List[str] = list(inputs["pids"])
    headers = inputs["headers"]
    initial_by_cid = inputs["initial_by_cid"]
    nonunique = [pid for pid in pids if str(initial_statuses[pid]) != "unique_sat"]
    remaining = int(max(0, token_budget))
    total_generated = 0
    schema_cache: Dict[tuple, Dict[str, Any]] = {}
    state: Dict[str, Dict[str, Any]] = {
        pid: {
            "spent": 0,
            "full_passes": 0,
            "single_clue_draws": 0,
            "unique_sat_candidates": 0,
            "tables": [],
            "constraints": [],
            "candidate_kinds": [],
            "decode_calls": 0,
            "elapsed_sec": 0.0,
            "last_by_cid": None,
        }
        for pid in nonunique
    }
    t0 = time.time()
    prompt_tokens_total = 0

    def pid_seed(pid: str) -> int:
        return int.from_bytes(
            hashlib.sha256(str(pid).encode("utf-8")).digest()[:4], "big"
        ) % 997

    def get_schema(header: Any) -> Dict[str, Any]:
        key = _schema_cache_key(header)
        schema = schema_cache.get(key)
        if schema is None:
            schema = translation.build_single_clue_schema(header)
            schema_cache[key] = schema
        return schema

    def _try_candidate(pid: str, by_cid: Dict[int, List[Dict[str, Any]]], kind: str) -> None:
        header = headers[pid]
        st = state[pid]
        try:
            cand_result, _meta = swarm.solve_constraints(header, by_cid)
        except Exception:
            return
        if str(cand_result.get("status")) == compiler.STATUS_UNIQUE_SAT:
            table = cand_result.get("solution_table")
            if table is not None:
                st["unique_sat_candidates"] += 1
                st["tables"].append(table)
                st["constraints"].append(
                    {int(c): [dict(n) for n in nodes] for c, nodes in by_cid.items()}
                )
                st["candidate_kinds"].append(str(kind))

    def _deadline_ok() -> bool:
        return deadline is None or time.time() < float(deadline)

    # Phase A: full-clue Parser A draws, fair-share round-robin by pass.
    pass_count = 0
    for pass_index in range(1, int(max_passes) + 1):
        if remaining < int(min_tokens) * 1 or not nonunique or not _deadline_ok():
            break
        pass_count += 1
        puzzles_left = len(nonunique)
        any_run = False
        for pid in nonunique:
            header = headers[pid]
            cids = list(range(1, len(header.clues) + 1))
            allocation = remaining // max(1, puzzles_left)
            puzzles_left -= 1
            cap = swarm.arm2_capped_max_new_tokens(
                allocation,
                len(cids),
                default_max_tokens=int(max_new_tokens),
                min_tokens=int(min_tokens),
            )
            # Avoid spending residual tokens on full-puzzle passes whose
            # per-clue cap is too small to finish a valid JSON object.
            if cap < max(16, int(min_tokens)) or not _deadline_ok():
                continue
            prompts = [
                translation.build_single_clue_prompt(header, int(cid))
                for cid in cids
            ]
            t_call = time.time()
            results = swarm.decode_constrained_batch(
                model,
                tokenizer,
                constrained_backend,
                prompts,
                schema=get_schema(header),
                adapter_name=str(parser_a_adapter),
                device=device,
                max_new_tokens=int(cap),
                temperature=float(temperature),
                batch_size=len(prompts),
                seed_base=100000 * pass_index + pid_seed(pid) * 31,
            )
            state[pid]["elapsed_sec"] += time.time() - t_call
            state[pid]["decode_calls"] += 1
            used = sum(int(r.get("generated_tokens", 0) or 0) for r in results)
            if used > allocation:
                raise RuntimeError(
                    f"Arm 2 per-call token cap violated for {pid}: {used} > {allocation}"
                )
            remaining -= used
            total_generated += used
            state[pid]["spent"] += used
            state[pid]["full_passes"] += 1
            prompt_tokens_total += sum(
                int(r.get("prompt_tokens", 0) or 0) for r in results
            )
            any_run = True
            by_cid: Dict[int, List[Dict[str, Any]]] = {}
            parse_ok = True
            for cid, res in zip(cids, results):
                nodes = swarm.parse_single_clue_json(
                    res.get("text", ""), header, int(cid)
                )
                if not nodes:
                    parse_ok = False
                    break
                by_cid[int(cid)] = nodes
            if parse_ok and set(by_cid) == set(cids):
                state[pid]["last_by_cid"] = by_cid
                _try_candidate(pid, by_cid, f"full_pass_{pass_index}")
        if not any_run:
            break

    # Phase B: spend residual token budget on rotated Parser A clue-subset
    # perturbation draws assembled against the saved Parser A baseline
    # constraints.  Each puzzle receives a fair-share residual allocation and
    # decodes only as many clues as fit a usable (~>=16 token) per-clue cap.
    single_cycles = 0
    for cycle in range(1, int(max_single_clue_cycles) + 1):
        if remaining < int(min_tokens) or not nonunique or not _deadline_ok():
            break
        single_cycles = cycle
        any_run = False
        puzzles_left = len(nonunique)
        for pid in nonunique:
            puzzles_left -= 1
            if remaining < int(min_tokens) or not _deadline_ok():
                break
            header = headers[pid]
            cids = list(range(1, len(header.clues) + 1))
            allocation = remaining // max(1, puzzles_left + 1)
            # Choose how many clues to perturb per call based on allocation.
            k = max(1, min(len(cids), int(allocation // 32)))
            offset = (int(cycle) - 1) * k
            sub_cids = [
                int(cids[(int(offset) + j) % len(cids)]) for j in range(int(k))
            ]
            cap = swarm.arm2_capped_max_new_tokens(
                allocation,
                len(sub_cids),
                default_max_tokens=int(max_new_tokens),
                min_tokens=int(min_tokens),
            )
            if cap < max(12, int(min_tokens)):
                # Not enough headroom for valid JSON; try a single clue with
                # the full remaining budget instead of truncating every clue.
                cid_choice = cids[(int(cycle) - 1) % len(cids)]
                sub_cids = [int(cid_choice)]
                cap = swarm.arm2_capped_max_new_tokens(
                    remaining,
                    1,
                    default_max_tokens=int(max_new_tokens),
                    min_tokens=int(min_tokens),
                )
                if cap < max(12, int(min_tokens)):
                    continue
            prompts = [
                translation.build_single_clue_prompt(header, int(cid))
                for cid in sub_cids
            ]
            t_call = time.time()
            results = swarm.decode_constrained_batch(
                model,
                tokenizer,
                constrained_backend,
                prompts,
                schema=get_schema(header),
                adapter_name=str(parser_a_adapter),
                device=device,
                max_new_tokens=int(cap),
                temperature=float(temperature),
                batch_size=len(prompts),
                seed_base=100000 * (int(max_passes) + cycle) + pid_seed(pid) * 31,
            )
            state[pid]["elapsed_sec"] += time.time() - t_call
            state[pid]["decode_calls"] += 1
            used = sum(int(r.get("generated_tokens", 0) or 0) for r in results)
            if used > remaining:
                raise RuntimeError(
                    f"Arm 2 token budget violated: {used} > {remaining}"
                )
            remaining -= used
            total_generated += used
            state[pid]["spent"] += used
            state[pid]["single_clue_draws"] += len(sub_cids)
            prompt_tokens_total += sum(
                int(r.get("prompt_tokens", 0) or 0) for r in results
            )
            any_run = True
            sampled: Dict[int, List[Dict[str, Any]]] = {}
            for cid, res in zip(sub_cids, results):
                nodes = swarm.parse_single_clue_json(
                    res.get("text", ""), header, int(cid)
                )
                if nodes:
                    sampled[int(cid)] = nodes
            if not sampled:
                continue
            base = {
                int(cid): [dict(n) for n in initial_by_cid[pid][int(cid)]]
                for cid in cids
            }
            by_cid = {
                int(cid): (sampled[int(cid)] if int(cid) in sampled else base[int(cid)])
                for cid in cids
            }
            _try_candidate(pid, by_cid, f"single_clue_{cycle}")
        if not any_run:
            break

    preds: Dict[str, Dict[str, Any]] = {}
    for pid in pids:
        header = headers[pid]
        cids = list(range(1, len(header.clues) + 1))
        if pid not in state:  # initial unique_sat: untouched
            preds[pid] = {
                "status": "unique_sat",
                "by_cid": {
                    int(cid): [dict(n) for n in initial_by_cid[pid][int(cid)]]
                    for cid in cids
                },
                "solution_table": None,
                "unchanged_unique_sat": True,
                "spent_tokens": 0,
                "full_passes": 0,
                "single_clue_draws": 0,
                "unique_sat_candidates": 0,
                "majority_solution": None,
                "majority_count": 0,
                "majority_total": 0,
                "candidate_kinds": [],
                "decode_calls": 0,
                "elapsed_sec": 0.0,
                "decision": "initial_unique_sat_untouched",
            }
            continue
        st = state[pid]
        table, count, total = swarm.majority_solution(st["tables"])
        chosen_by_cid = None
        chosen_table = None
        chosen_kind = None
        decision = None
        if table is not None:
            key = json.dumps(table, sort_keys=True, separators=(",", ":"))
            for cand_table, cand_by_cid, cand_kind in zip(
                st["tables"], st["constraints"], st["candidate_kinds"]
            ):
                if (
                    json.dumps(cand_table, sort_keys=True, separators=(",", ":"))
                    == key
                ):
                    chosen_by_cid = cand_by_cid
                    chosen_table = table
                    chosen_kind = cand_kind
                    break
            decision = "majority_unique_sat"
            status = "unique_sat"
        else:
            chosen_by_cid = {
                int(cid): [dict(n) for n in initial_by_cid[pid][int(cid)]]
                for cid in cids
            }
            chosen_table = None
            status = str(initial_statuses[pid])
            decision = (
                "no_unique_sat_candidate"
                if not st["tables"]
                else "no_strict_majority"
            )
        preds[pid] = {
            "status": status,
            "by_cid": chosen_by_cid,
            "solution_table": chosen_table,
            "unchanged_unique_sat": False,
            "spent_tokens": int(st["spent"]),
            "full_passes": int(st["full_passes"]),
            "single_clue_draws": int(st["single_clue_draws"]),
            "unique_sat_candidates": int(st["unique_sat_candidates"]),
            "majority_solution": chosen_table is not None,
            "majority_count": int(count),
            "majority_total": int(total),
            "candidate_kinds": list(st["candidate_kinds"]),
            "decision": decision,
            "chosen_kind": chosen_kind,
            "decode_calls": int(st["decode_calls"]),
            "elapsed_sec": float(st["elapsed_sec"]),
        }
    elapsed = time.time() - t0
    summary = {
        "token_budget_cap": int(token_budget),
        "generated_tokens": int(total_generated),
        "remaining_tokens_unused": int(remaining),
        "within_cap": bool(total_generated <= int(token_budget)),
        "nonunique_puzzles": len(nonunique),
        "puzzles_with_full_pass": sum(
            1 for st in state.values() if st["full_passes"] > 0
        ),
        "puzzles_with_single_clue_draw": sum(
            1 for st in state.values() if st["single_clue_draws"] > 0
        ),
        "passes": int(pass_count),
        "single_clue_cycles": int(single_cycles),
        "puzzles_with_unique_sat_candidate": sum(
            1 for st in state.values() if st["unique_sat_candidates"] > 0
        ),
        "unique_sat_candidates_total": sum(
            int(st["unique_sat_candidates"]) for st in state.values()
        ),
        "prompt_tokens": int(prompt_tokens_total),
        "temperature": float(temperature),
        "max_new_tokens": int(max_new_tokens),
        "elapsed_sec": elapsed,
        "deadline_hit": bool(deadline is not None and time.time() >= float(deadline)),
    }
    log_fn(
        f"[arm2] done in {elapsed:.1f}s: tokens={total_generated}/"
        f"{token_budget} passes={pass_count} single_cycles={single_cycles} "
        f"unique_candidates={summary['unique_sat_candidates_total']}"
    )
    return {"predictions": preds, "summary": summary}


# ---------------------------------------------------------------------------
# Aggregation / report / markdown
# ---------------------------------------------------------------------------


def _summary_stats(vals: Sequence[float]) -> Dict[str, Any]:
    xs = [float(v) for v in vals]
    if not xs:
        return {"n": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
    s = sorted(xs)
    p50 = s[min(len(s) - 1, int(round(0.5 * (len(s) - 1))))]
    p95 = s[min(len(s) - 1, int(round(0.95 * (len(s) - 1))))]
    return {
        "n": len(xs),
        "mean": sum(xs) / len(xs),
        "p50": p50,
        "p95": p95,
        "max": max(xs),
    }


def _aggregate_rows(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    n = len(rows)

    def bucket(field_fn, key: str) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for row in rows:
            k = str(field_fn(row))
            b = out.setdefault(k, {"n": 0, "correct": 0, "failure_taxonomy": {}})
            b["n"] += 1
            b["correct"] += int(bool(row.get("correct")))
            ft = str(row.get("failure_type") or "correct")
            b["failure_taxonomy"][ft] = b["failure_taxonomy"].get(ft, 0) + 1
        for b in out.values():
            b["accuracy"] = b["correct"] / max(1, b["n"])
            b["failure_taxonomy"] = dict(sorted(b["failure_taxonomy"].items()))
        return dict(sorted(out.items()))

    by_size = bucket(lambda r: r["size"], "size")
    by_entity = bucket(lambda r: r.get("entity_mode", "unknown"), "entity_mode")
    by_complexity: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        name = SIZE_TO_COMPLEXITY.get(str(row["size"]), "Other")
        b = by_complexity.setdefault(
            name,
            {
                "n": 0,
                "correct": 0,
                "failure_taxonomy": {},
                "initial_clue_correct": 0,
                "final_clue_correct": 0,
                "clue_total": 0,
                "extra_decode_tokens": 0,
                "rounds": 0,
                "skipped": 0,
            },
        )
        b["n"] += 1
        b["correct"] += int(bool(row.get("correct")))
        ft = str(row.get("failure_type") or "correct")
        b["failure_taxonomy"][ft] = b["failure_taxonomy"].get(ft, 0) + 1
        pca = row.get("per_clue_accuracy") or {}
        b["initial_clue_correct"] += int(pca.get("initial_correct", 0))
        b["final_clue_correct"] += int(pca.get("final_correct", 0))
        b["clue_total"] += int(pca.get("initial_total", 0))
        b["extra_decode_tokens"] += int(row.get("extra_decode_tokens", 0))
        b["rounds"] += int(row.get("rounds", 0))
        b["skipped"] += int(bool(row.get("skipped", False)))
    for name, b in by_complexity.items():
        b["accuracy"] = b["correct"] / max(1, b["n"])
        b["initial_clue_accuracy"] = b["initial_clue_correct"] / max(
            1, b["clue_total"]
        )
        b["final_clue_accuracy"] = b["final_clue_correct"] / max(1, b["clue_total"])
        b["failure_taxonomy"] = dict(sorted(b["failure_taxonomy"].items()))

    failure_taxonomy: Dict[str, int] = {}
    initial_statuses: Dict[str, int] = {}
    final_statuses: Dict[str, int] = {}
    clue_outcomes: Dict[str, int] = {}
    missed_by_op: Dict[str, int] = {}
    missed_outcomes: Dict[str, int] = {}
    by_op: Dict[str, Dict[str, int]] = {}
    init_correct = init_total = fin_correct = fin_total = 0
    for row in rows:
        ft = str(row.get("failure_type") or "correct")
        failure_taxonomy[ft] = failure_taxonomy.get(ft, 0) + 1
        ist = str(row.get("initial_status") or "unknown")
        initial_statuses[ist] = initial_statuses.get(ist, 0) + 1
        fst = str(row.get("status") or "unknown")
        final_statuses[fst] = final_statuses.get(fst, 0) + 1
        pca = row.get("per_clue_accuracy") or {}
        init_correct += int(pca.get("initial_correct", 0))
        init_total += int(pca.get("initial_total", 0))
        fin_correct += int(pca.get("final_correct", 0))
        fin_total += int(pca.get("final_total", 0))
        for op, vals in (pca.get("by_operator") or {}).items():
            b = by_op.setdefault(
                op,
                {"initial_correct": 0, "final_correct": 0, "total": 0},
            )
            b["initial_correct"] += int(vals.get("initial_correct", 0))
            b["final_correct"] += int(vals.get("final_correct", 0))
            b["total"] += int(vals.get("total", 0))
        for name, count in (pca.get("clue_outcome_taxonomy") or {}).items():
            clue_outcomes[name] = clue_outcomes.get(name, 0) + int(count)
        for name, count in (pca.get("missed_final_by_operator") or {}).items():
            missed_by_op[name] = missed_by_op.get(name, 0) + int(count)
        for name, count in (pca.get("missed_clue_taxonomy") or {}).items():
            missed_outcomes[name] = missed_outcomes.get(name, 0) + int(count)

    return {
        "n": n,
        "correct": sum(1 for r in rows if r.get("correct")),
        "accuracy": sum(1 for r in rows if r.get("correct")) / max(1, n),
        "failure_taxonomy": dict(sorted(failure_taxonomy.items())),
        "initial_statuses": dict(sorted(initial_statuses.items())),
        "final_statuses": dict(sorted(final_statuses.items())),
        "by_size": by_size,
        "by_entity_mode": by_entity,
        "by_complexity_bucket": {
            k: by_complexity[k]
            for k in ("Small", "Medium", "Large", "X-Large", "Other")
            if k in by_complexity
        },
        "per_clue_accuracy": {
            "initial": {
                "correct": int(init_correct),
                "total": int(init_total),
                "accuracy": init_correct / max(1, init_total),
            },
            "final": {
                "correct": int(fin_correct),
                "total": int(fin_total),
                "accuracy": fin_correct / max(1, fin_total),
            },
            "by_operator": dict(sorted(by_op.items())),
            "clue_outcome_taxonomy": dict(sorted(clue_outcomes.items())),
            "missed_final_by_operator": dict(sorted(missed_by_op.items())),
            "missed_clue_taxonomy": dict(sorted(missed_outcomes.items())),
        },
        "extra_decode_tokens": {
            "total": int(sum(int(r.get("extra_decode_tokens", 0)) for r in rows)),
            "rewriter": int(
                sum(int(r.get("rewriter_generated_tokens", 0)) for r in rows)
            ),
            "parser_b": int(
                sum(int(r.get("parser_b_generated_tokens", 0)) for r in rows)
            ),
            "summary": _summary_stats(
                [float(r.get("extra_decode_tokens", 0)) for r in rows]
            ),
        },
        "rewriter_generated_tokens": int(
            sum(int(r.get("rewriter_generated_tokens", 0)) for r in rows)
        ),
        "parser_b_generated_tokens": int(
            sum(int(r.get("parser_b_generated_tokens", 0)) for r in rows)
        ),
    }


def build_cases_and_report(
    *,
    inputs: Mapping[str, Any],
    arm3: Mapping[str, Any],
    arm2: Mapping[str, Any],
    v71_report: Optional[Mapping[str, Any]],
    arm3_meta: Mapping[str, Any],
    arm2_meta: Mapping[str, Any],
    idle_checks: Optional[Mapping[str, Any]],
    safety: Mapping[str, Any],
    wall_time_sec: float,
    phase_times: Mapping[str, float],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    pids: List[str] = list(inputs["pids"])
    puzzles = inputs["puzzle_by_id"]
    headers = inputs["headers"]
    initial_by_cid = inputs["initial_by_cid"]
    saved_cases = inputs["saved_cases"]
    corpus = arm3["corpus"]
    by_pid = corpus["by_puzzle_id"]
    arm2_preds = arm2["predictions"]
    role_tokens = arm3["role_tokens"]

    arm3_rows: List[Dict[str, Any]] = []
    arm2_rows: List[Dict[str, Any]] = []
    cases: List[Dict[str, Any]] = []
    wrong_solution_caught = 0
    solved_regressions = 0
    wrong_solution_caught_details: List[Dict[str, Any]] = []
    regression_details: List[Dict[str, Any]] = []
    fixed_by_arm3 = 0
    fixed_by_arm2 = 0
    role_attribution = {
        "unique_sat_skipped_untouched": 0,
        "unique_sat_flagged_rollback_preserved": 0,
        "unique_sat_flagged_accepted": 0,
        "nonunique_solved_with_rewritten_parser_b": 0,
        "nonunique_solved_with_original_parser_b": 0,
        "nonunique_unsolved_rounds_exhausted": 0,
        "nonunique_no_changed_candidate": 0,
        "duplicate_patch_rejections": 0,
        "rollback_regress": 0,
    }

    for pid in pids:
        puzzle = puzzles[pid]
        header = headers[pid]
        res = by_pid[pid]
        gold_nodes = bm._gold_compact_nodes(puzzle, header)
        init_by = initial_by_cid[pid]
        final_by = {int(cid): list(nodes) for cid, nodes in res["final_constraints"].items()}
        init_nodes = nodes_with_cid(init_by)
        final_nodes = nodes_with_cid(final_by)
        init_c, init_t, init_ops = bm._per_clue_exact_match(init_nodes, gold_nodes)
        fin_c, fin_t, fin_ops = bm._per_clue_exact_match(final_nodes, gold_nodes)
        status = str(res["status"])
        initial_status = str(res["initial_status"])
        solution_table = res.get("solution_table")
        initial_solution = res.get("initial_solution_table")
        correct = bool(
            status == compiler.STATUS_UNIQUE_SAT
            and bm._solution_tables_equal(solution_table, puzzle.solution_table)
        )
        initial_correct = bool(
            initial_status == compiler.STATUS_UNIQUE_SAT
            and bm._solution_tables_equal(initial_solution, puzzle.solution_table)
        )
        failure = _failure_for(status, correct)
        initial_failure = _failure_for(initial_status, initial_correct)
        meta_for_outcomes = {
            "initial_compact_constraints": init_nodes,
            "final_compact_constraints": final_nodes,
        }
        clue_outcomes = z100._clue_outcomes(puzzle, header, meta_for_outcomes)
        clue_outcome_tax: Dict[str, int] = {}
        for co in clue_outcomes:
            cat = str(co.get("category") or "unknown")
            clue_outcome_tax[cat] = clue_outcome_tax.get(cat, 0) + 1
        missed_by_op = {
            op: int(vals["total"] - vals["correct"])
            for op, vals in sorted(fin_ops.items())
            if int(vals["total"] - vals["correct"]) > 0
        }
        missed_tax = {
            k: int(v)
            for k, v in clue_outcome_tax.items()
            if k not in ("correct",)
        }
        per_clue_accuracy = {
            "initial_correct": int(init_c),
            "initial_total": int(init_t),
            "final_correct": int(fin_c),
            "final_total": int(fin_t),
            "by_operator": {
                op: {
                    "initial_correct": int(init_ops.get(op, {}).get("correct", 0)),
                    "final_correct": int(fin_ops.get(op, {}).get("correct", 0)),
                    "total": int(fin_ops.get(op, {}).get("total", init_ops.get(op, {}).get("total", 0))),
                }
                for op in sorted(set(init_ops) | set(fin_ops))
            },
            "clue_outcome_taxonomy": dict(sorted(clue_outcome_tax.items())),
            "missed_final_by_operator": missed_by_op,
            "missed_clue_taxonomy": dict(sorted(missed_tax.items())),
        }
        role_events = dict(res.get("role_events") or {})
        history = list(res.get("history") or [])
        attempts = list(res.get("attempts") or [])
        # Role attribution counters.
        if res.get("skipped"):
            role_attribution["unique_sat_skipped_untouched"] += 1
        if initial_status == compiler.STATUS_UNIQUE_SAT and not res.get("skipped"):
            if status == compiler.STATUS_UNIQUE_SAT and not correct:
                pass
            if any(h.get("accepted") for h in history):
                role_attribution["unique_sat_flagged_accepted"] += 1
            elif any(h.get("rollback") for h in history):
                role_attribution["unique_sat_flagged_rollback_preserved"] += 1
        if initial_status != compiler.STATUS_UNIQUE_SAT:
            if correct:
                rewritten_used = any(
                    item.get("rewritten")
                    for h in history
                    if h.get("accepted")
                    for item in (h.get("parser_meta") or [])
                    if item.get("changed")
                )
                if rewritten_used:
                    role_attribution["nonunique_solved_with_rewritten_parser_b"] += 1
                else:
                    role_attribution["nonunique_solved_with_original_parser_b"] += 1
            elif any(h.get("reason") == "no_changed_candidate" for h in history):
                role_attribution["nonunique_no_changed_candidate"] += 1
            elif int(res.get("rounds", 0)) >= int(arm3_meta.get("max_rounds", 3)):
                role_attribution["nonunique_unsolved_rounds_exhausted"] += 1
        role_attribution["duplicate_patch_rejections"] += sum(
            1 for h in history if h.get("reason") == "duplicate_patch"
        )
        role_attribution["rollback_regress"] += sum(
            1 for h in history if h.get("rollback") and h.get("reason") not in (None, "duplicate_patch")
        )
        if initial_status == compiler.STATUS_UNIQUE_SAT and not initial_correct and correct:
            wrong_solution_caught += 1
            wrong_solution_caught_details.append({
                "puzzle_id": pid,
                "initial_failure_type": initial_failure,
                "final_failure_type": failure,
            })
        if initial_correct and not correct:
            solved_regressions += 1
            regression_details.append({
                "puzzle_id": pid,
                "initial_failure_type": initial_failure,
                "final_failure_type": failure,
            })
        if not initial_correct and correct:
            fixed_by_arm3 += 1

        # Arm 3 row
        arm3_row = {
            "puzzle_id": pid,
            "size": puzzle.size_label,
            "complexity_bucket": SIZE_TO_COMPLEXITY.get(str(puzzle.size_label), "Other"),
            "num_positions": int(puzzle.num_positions),
            "num_categories": int(puzzle.num_categories),
            "num_clues": len(header.clues),
            "entity_mode": header.entity_mode(),
            "correct": correct,
            "status": status,
            "initial_status": initial_status,
            "initial_correct": initial_correct,
            "failure_type": failure,
            "initial_failure_type": initial_failure,
            "solution_table": solution_table,
            "initial_solution_table": initial_solution,
            "skipped": bool(res.get("skipped")),
            "skip_reason": res.get("skip_reason"),
            "rounds": int(res.get("rounds", 0)),
            "rewriter_generated_tokens": int(res.get("rewriter_generated_tokens", 0)),
            "parser_b_generated_tokens": int(res.get("parser_b_generated_tokens", 0)),
            "extra_decode_tokens": int(res.get("extra_decode_tokens", 0)),
            "verifier_prompt_tokens": int(
                role_tokens.get("verifier_prompt_tokens_by_pid", {}).get(pid, 0)
            ),
            "rewriter_prompt_tokens": int(
                role_tokens.get("rewriter_prompt_tokens_by_pid", {}).get(pid, 0)
            ),
            "parser_b_prompt_tokens": int(
                role_tokens.get("parser_b_prompt_tokens_by_pid", {}).get(pid, 0)
            ),
            "role_events": role_events,
            "history": history,
            "attempts": attempts,
            "attempt_count": len(attempts),
            "pheromone_final": {
                str(k): float(v)
                for k, v in sorted((res.get("pheromone_final") or {}).items())
            },
            "trace_schema": "onb.trace.v2",
            "trace_span_count": int(res.get("trace_record_count", 0)),
            "trace_spans": list(res.get("trace_spans") or []),
            "per_clue_accuracy": per_clue_accuracy,
            "clue_outcomes": clue_outcomes,
            "final_constraints": {
                str(cid): final_by[cid] for cid in sorted(final_by)
            },
        }
        arm3_rows.append(arm3_row)

        # Arm 2 row
        pred = arm2_preds[pid]
        a2_by = {int(cid): list(nodes) for cid, nodes in pred["by_cid"].items()}
        a2_nodes = nodes_with_cid(a2_by)
        a2_c, a2_t, a2_ops = bm._per_clue_exact_match(a2_nodes, gold_nodes)
        a2_status = str(pred["status"])
        if pred.get("unchanged_unique_sat"):
            # untouched unique_sat: use saved initial solution table
            a2_solution = initial_solution
        else:
            a2_solution = pred.get("solution_table")
        a2_correct = bool(
            a2_status == compiler.STATUS_UNIQUE_SAT
            and bm._solution_tables_equal(a2_solution, puzzle.solution_table)
        )
        a2_failure = _failure_for(a2_status, a2_correct)
        a2_meta_for_outcomes = {
            "initial_compact_constraints": init_nodes,
            "final_compact_constraints": a2_nodes,
        }
        a2_clue_outcomes = z100._clue_outcomes(puzzle, header, a2_meta_for_outcomes)
        a2_out_tax: Dict[str, int] = {}
        for co in a2_clue_outcomes:
            cat = str(co.get("category") or "unknown")
            a2_out_tax[cat] = a2_out_tax.get(cat, 0) + 1
        a2_missed_by_op = {
            op: int(vals["total"] - vals["correct"])
            for op, vals in sorted(a2_ops.items())
            if int(vals["total"] - vals["correct"]) > 0
        }
        a2_per_clue = {
            "initial_correct": int(init_c),
            "initial_total": int(init_t),
            "final_correct": int(a2_c),
            "final_total": int(a2_t),
            "by_operator": {
                op: {
                    "initial_correct": int(init_ops.get(op, {}).get("correct", 0)),
                    "final_correct": int(a2_ops.get(op, {}).get("correct", 0)),
                    "total": int(a2_ops.get(op, {}).get("total", 0)),
                }
                for op in sorted(set(init_ops) | set(a2_ops))
            },
            "clue_outcome_taxonomy": dict(sorted(a2_out_tax.items())),
            "missed_final_by_operator": a2_missed_by_op,
            "missed_clue_taxonomy": {
                k: int(v) for k, v in a2_out_tax.items() if k != "correct"
            },
        }
        a2_row = {
            "puzzle_id": pid,
            "size": puzzle.size_label,
            "complexity_bucket": SIZE_TO_COMPLEXITY.get(str(puzzle.size_label), "Other"),
            "entity_mode": header.entity_mode(),
            "correct": a2_correct,
            "status": a2_status,
            "initial_status": initial_status,
            "initial_correct": initial_correct,
            "failure_type": a2_failure,
            "initial_failure_type": initial_failure,
            "solution_table": a2_solution,
            "unchanged_unique_sat": bool(pred.get("unchanged_unique_sat")),
            "decision": pred.get("decision"),
            "chosen_kind": pred.get("chosen_kind"),
            "spent_tokens": int(pred.get("spent_tokens", 0)),
            "full_passes": int(pred.get("full_passes", 0)),
            "single_clue_draws": int(pred.get("single_clue_draws", 0)),
            "unique_sat_candidates": int(pred.get("unique_sat_candidates", 0)),
            "majority_count": int(pred.get("majority_count", 0)),
            "majority_total": int(pred.get("majority_total", 0)),
            "candidate_kinds": list(pred.get("candidate_kinds", [])),
            "decode_calls": int(pred.get("decode_calls", 0)),
            "elapsed_sec": float(pred.get("elapsed_sec", 0.0)),
            "rewriter_generated_tokens": 0,
            "parser_b_generated_tokens": 0,
            "extra_decode_tokens": int(pred.get("spent_tokens", 0)),
            "per_clue_accuracy": a2_per_clue,
            "clue_outcomes": a2_clue_outcomes,
            "final_constraints": {
                str(cid): a2_by[cid] for cid in sorted(a2_by)
            },
        }
        arm2_rows.append(a2_row)
        if pid in [p for p in ()]:
            pass
        if not initial_correct and a2_correct:
            fixed_by_arm2 += 1

        saved = saved_cases[pid]
        cases.append({
            "puzzle_id": pid,
            "size": puzzle.size_label,
            "complexity_bucket": SIZE_TO_COMPLEXITY.get(str(puzzle.size_label), "Other"),
            "num_positions": int(puzzle.num_positions),
            "num_categories": int(puzzle.num_categories),
            "num_clues": len(header.clues),
            "entity_mode": header.entity_mode(),
            "arm1_v7_1_baseline": {
                "correct": bool(saved.get("correct")),
                "status": saved.get("status"),
                "initial_status": saved.get("initial_status"),
                "failure_type": saved.get("failure_type"),
                "generated_tokens_total": int(saved.get("generated_tokens_total", 0) or 0),
            },
            "arm2_matched_parser_a_best_of_n": a2_row,
            "arm3_stigmergic_swarm": arm3_row,
            "arm3": {
                "correct": correct,
                "status": status,
                "failure_type": failure,
                "initial_status": initial_status,
                "initial_correct": initial_correct,
                "skipped": bool(res.get("skipped")),
                "rounds": int(res.get("rounds", 0)),
                "extra_decode_tokens": int(res.get("extra_decode_tokens", 0)),
            },
            "arm2": {
                "correct": a2_correct,
                "status": a2_status,
                "failure_type": a2_failure,
                "spent_tokens": int(pred.get("spent_tokens", 0)),
                "decision": pred.get("decision"),
            },
            "arm1": {
                "correct": bool(saved.get("correct")),
                "status": saved.get("status"),
                "failure_type": saved.get("failure_type"),
            },
        })

    arm3_agg = _aggregate_rows(arm3_rows)
    arm2_agg = _aggregate_rows(arm2_rows)

    # Arm 1 summary from saved v7.1 report / cases (not re-spent).
    arm1_cases_rows = []
    for pid in pids:
        saved = saved_cases[pid]
        arm1_cases_rows.append({
            "puzzle_id": pid,
            "size": saved.get("size"),
            "entity_mode": saved.get("entity_mode"),
            "correct": bool(saved.get("correct")),
            "status": saved.get("status"),
            "initial_status": saved.get("initial_status"),
            "failure_type": saved.get("failure_type"),
            "combine_ok": True,
        })
    arm1_agg = _aggregate_rows(arm1_cases_rows)
    if v71_report:
        cop = v71_report.get("copilot") or {}
        # v7.1 stores by_complexity_bucket under ``copilot_correct`` /
        # ``copilot_accuracy``; normalise to the same ``correct`` /
        # ``accuracy`` keys used by Arm 2/3 aggregates.
        raw_complexity = cop.get("by_complexity_bucket") or {}
        norm_complexity: Dict[str, Any] = {}
        for name, bucket in raw_complexity.items():
            entry = dict(bucket)
            entry.setdefault(
                "correct", int(bucket.get("copilot_correct", bucket.get("correct", 0)))
            )
            entry.setdefault(
                "accuracy",
                float(
                    bucket.get(
                        "copilot_accuracy",
                        bucket.get("accuracy", 0.0),
                    )
                ),
            )
            norm_complexity[name] = entry
        saved_tokens_total = sum(
            int(saved_cases[pid].get("generated_tokens_total", 0) or 0)
            for pid in pids
        )
        saved_repair_tokens = sum(
            int(saved_cases[pid].get("repair_generated_tokens", 0) or 0)
            for pid in pids
        )
        arm1_summary = {
            "source": "saved v7.1 1000-puzzle Parser A cartridge run (reused, zero GPU)",
            "n": int(cop.get("n", 1000)),
            "correct": int(cop.get("correct", arm1_agg["correct"])),
            "accuracy": float(cop.get("accuracy", arm1_agg["accuracy"])),
            "failure_taxonomy": cop.get("failure_taxonomy"),
            "initial_statuses": cop.get("initial_statuses"),
            "by_entity_mode": cop.get("by_entity_mode"),
            "by_complexity_bucket": norm_complexity,
            "per_clue_accuracy": {
                "final": cop.get("per_clue_accuracy", {}).get("final"),
                "initial": cop.get("per_clue_accuracy", {}).get("initial"),
                "clue_outcome_taxonomy": cop.get("per_clue_accuracy", {}).get("clue_outcome_taxonomy"),
            },
            "generated_tokens": cop.get("generated_tokens"),
            "saved_generated_tokens_total": int(saved_tokens_total),
            "saved_repair_generated_tokens": int(saved_repair_tokens),
            "saved_elapsed_sec": float(
                (v71_report.get("run_info") or {}).get("elapsed_sec", 0.0)
            ),
        }
    else:
        arm1_summary = {
            "source": "saved v7.1 cases JSONL (reused, zero GPU)",
            **{k: arm1_agg[k] for k in ("n", "correct", "accuracy", "failure_taxonomy", "initial_statuses", "by_entity_mode", "per_clue_accuracy")},
        }

    arm3_tokens = dict(role_tokens)
    arm3_tokens.pop("verifier_prompt_tokens_by_pid", None)
    arm3_tokens.pop("rewriter_prompt_tokens_by_pid", None)
    arm3_tokens.pop("parser_b_prompt_tokens_by_pid", None)
    arm2_summary = dict(arm2["summary"])
    parity = {
        "arm3_extra_decode_tokens": int(role_tokens["extra_decode_tokens"]),
        "arm2_generated_tokens": int(arm2_summary["generated_tokens"]),
        "arm2_cap_tokens": int(arm2_summary["token_budget_cap"]),
        "arm2_within_cap": bool(
            int(arm2_summary["generated_tokens"])
            <= int(arm2_summary["token_budget_cap"])
            and int(arm2_summary["generated_tokens"])
            <= int(role_tokens["extra_decode_tokens"])
        ),
        "arm2_minus_arm3_tokens": int(
            arm2_summary["generated_tokens"]
            - int(role_tokens["extra_decode_tokens"])
        ),
        "arm2_budget_utilization": (
            float(arm2_summary["generated_tokens"])
            / max(1, int(role_tokens["extra_decode_tokens"]))
        ),
        "arm2_remaining_unused": int(arm2_summary["remaining_tokens_unused"]),
    }

    report = {
        "schema": SWARM_EVAL_SCHEMA,
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": arm3_meta.get("model"),
        "device": arm3_meta.get("device"),
        "puzzle_count": len(pids),
        "dataset": {
            "name": "allenai/ZebraLogicBench",
            "config": "grid_mode",
            "split_schema": (inputs.get("split_data") or {}).get("schema"),
            "leakage": (inputs.get("split_data") or {}).get("leakage"),
            "stats": (inputs.get("split_data") or {}).get("stats"),
        },
        "arms": {
            "arm1_single_cartridge_v7_1": arm1_summary,
            "arm2_matched_parser_a_best_of_n": {
                "aggregate": arm2_agg,
                **arm2_summary,
            },
            "arm3_heterogeneous_stigmergic_swarm": {
                "aggregate": arm3_agg,
                "totals": corpus["totals"],
                "tau_flag": float(arm3.get("tau_flag", 0.0)),
                "rho": float(arm3.get("rho", swarm.DEFAULT_RHO)),
                "tau_pheromone": float(
                    arm3.get("tau_pheromone", swarm.DEFAULT_TAU_PHEROMONE)
                ),
                "max_rounds": int(arm3.get("max_rounds", 3)),
                "role_tokens": arm3_tokens,
                "phase_timing": dict(arm3.get("phase_timing") or {}),
                "role_attribution": role_attribution,
                "wrong_solution_caught": wrong_solution_caught,
                "solved_regressions": solved_regressions,
                "wrong_solution_caught_details": wrong_solution_caught_details,
                "solved_regression_details": regression_details,
                "fixed_from_initial_failure": fixed_by_arm3,
                "elapsed_sec": float(arm3.get("elapsed_sec", 0.0)),
            },
        },
        "arm2": {
            "aggregate": arm2_agg,
            **arm2_summary,
            "fixed_from_initial_failure": fixed_by_arm2,
        },
        "swarm": arm3_agg,
        "role_attribution": role_attribution,
        "wrong_solution_caught": wrong_solution_caught,
        "solved_regressions": solved_regressions,
        "wrong_solution_caught_details": wrong_solution_caught_details,
        "solved_regression_details": regression_details,
        "swarm_trace_schema": "onb.trace.v2",
        "token_parity": parity,
        "role_ablation": {
            "verifier_initial_scored_clues": int(len(arm3.get("initial_score_list") or [])),
            "verifier_flagged_clues": int(
                sum(
                    1
                    for s in (arm3.get("initial_score_list") or [])
                    if float(s.get("p_yes", 1.0)) < float(arm3.get("tau_flag", 0.0))
                )
            ),
            "verifier_forward_calls": int(
                arm3_tokens.get("verifier_forward_calls", 0)
            ),
            "rewriter_calls": int(corpus["totals"]["role_events_total"]["rewriter_calls"]),
            "parser_b_calls": int(corpus["totals"]["role_events_total"]["parser_b_calls"]),
            "accepted_rounds": int(corpus["totals"]["role_events_total"]["accepted_rounds"]),
            "rollback_rounds": int(corpus["totals"]["role_events_total"]["rollback_rounds"]),
            "candidate_cids": int(corpus["totals"]["role_events_total"]["candidate_cids"]),
            "accepted_cids": int(corpus["totals"]["role_events_total"]["accepted_cids"]),
            "role_attribution": role_attribution,
        },
        "safety": dict(safety),
        "idle_checks": dict(idle_checks or {}),
        "idle_fpr": (idle_checks or {}).get("idle_fpr"),
        "idle_drift": (idle_checks or {}).get("idle_drift"),
        "wall_time_sec": float(wall_time_sec),
        "phase_times": dict(phase_times),
        "run_info": {
            "schema": SWARM_EVAL_SCHEMA,
            "arm3_meta": {k: v for k, v in arm3_meta.items() if k != "board"},
            "arm2_meta": dict(arm2_meta),
            "function_elapsed_sec": float(wall_time_sec),
            "source_commit": safety.get("source_commit"),
        },
        "puzzles": pids,
        "cases": cases,
    }
    return report, cases


def render_markdown(report: Mapping[str, Any]) -> str:
    arm1 = (report.get("arms") or {}).get("arm1_single_cartridge_v7_1") or {}
    arm2 = (report.get("arms") or {}).get("arm2_matched_parser_a_best_of_n") or {}
    arm3 = (report.get("arms") or {}).get("arm3_heterogeneous_stigmergic_swarm") or {}
    a3 = arm3.get("aggregate") or report.get("swarm") or {}
    a2 = arm2.get("aggregate") or report.get("arm2") or {}
    parity = report.get("token_parity") or {}

    def pct(x: Any) -> str:
        try:
            return f"{100.0 * float(x):.1f}%"
        except Exception:
            return "n/a"

    lines: List[str] = []
    lines.append("# ZebraLogic 1,000-puzzle four-role stigmergic swarm benchmark")
    lines.append("")
    lines.append(f"- schema: `{report.get('schema')}`")
    lines.append(f"- model: `{report.get('model')}` on 1,000 `grid_mode` puzzles")
    lines.append(f"- utc: {report.get('utc')}")
    lines.append(f"- GPU wall time: {float(report.get('wall_time_sec', 0.0)):.1f}s")
    lines.append("")
    lines.append("## Main table")
    lines.append("")
    lines.append("| Arm | Correct | Accuracy | Small | Medium | Large | X-Large | Pair | Value | Per-clue final | Extra decode tokens | GPU wall |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")

    def comp_cell(agg: Mapping[str, Any], name: str) -> str:
        b = (agg.get("by_complexity_bucket") or {}).get(name) or {}
        if not b:
            return "n/a"
        return f"{b.get('correct', 0)}/{b.get('n', 0)} ({pct(b.get('accuracy', 0.0))})"

    def mode_cell(agg: Mapping[str, Any], mode: str) -> str:
        b = (agg.get("by_entity_mode") or {}).get(mode) or {}
        if not b:
            return "n/a"
        return f"{b.get('correct', 0)}/{b.get('n', 0)} ({pct(b.get('accuracy', 0.0))})"

    def clue_cell(agg: Mapping[str, Any]) -> str:
        pc = ((agg.get("per_clue_accuracy") or {}) if "per_clue_accuracy" in agg else {})
        if "final" in pc:
            f = pc["final"]
            return f"{f.get('correct', 0)}/{f.get('total', 0)} ({pct(f.get('accuracy', 0.0))})"
        return "n/a"

    # Arm 1 baseline from saved report (best-effort size/entity lookup from cases)
    arm1_sizes = arm1.get("by_complexity_bucket") or {}
    if not arm1_sizes:
        baseline_b = {
            "Small": (311, 320),
            "Medium": (265, 280),
            "Large": (172, 200),
            "X-Large": (138, 200),
        }
        arm1_sizes = {
            k: {"correct": c, "n": n, "accuracy": c / n}
            for k, (c, n) in baseline_b.items()
        }
    arm1_pair = arm1.get("by_entity_mode") or {}
    arm1_pc = ((arm1.get("per_clue_accuracy") or {}).get("final") or {})
    lines.append(
        "| Arm 1 v7.1 single cartridge (saved) | "
        f"{arm1.get('correct', 886)}/{arm1.get('n', 1000)} | "
        f"{pct(arm1.get('accuracy', 0.886))} | "
        f"{comp_cell({'by_complexity_bucket': arm1_sizes}, 'Small')} | "
        f"{comp_cell({'by_complexity_bucket': arm1_sizes}, 'Medium')} | "
        f"{comp_cell({'by_complexity_bucket': arm1_sizes}, 'Large')} | "
        f"{comp_cell({'by_complexity_bucket': arm1_sizes}, 'X-Large')} | "
        f"{mode_cell({'by_entity_mode': arm1_pair}, 'pair')} | "
        f"{mode_cell({'by_entity_mode': arm1_pair}, 'value')} | "
        f"{arm1_pc.get('correct', 10209)}/{arm1_pc.get('total', 10388)} ({pct(arm1_pc.get('accuracy', 0.98277))}) | "
        f"{int(arm1.get('saved_generated_tokens_total', 221408))} (saved) | "
        f"{float(arm1.get('saved_elapsed_sec', 0.0)):.1f}s (saved) |"
    )
    lines.append(
        "| Arm 2 matched best-of-N Parser A (T=0.4) | "
        f"{a2.get('correct', 0)}/{a2.get('n', 1000)} | {pct(a2.get('accuracy', 0.0))} | "
        f"{comp_cell(a2, 'Small')} | {comp_cell(a2, 'Medium')} | {comp_cell(a2, 'Large')} | {comp_cell(a2, 'X-Large')} | "
        f"{mode_cell(a2, 'pair')} | {mode_cell(a2, 'value')} | {clue_cell(a2)} | "
        f"{arm2.get('generated_tokens', 0)} | {float(arm2.get('elapsed_sec', 0.0)):.1f}s |"
    )
    lines.append(
        "| Arm 3 4-role pheromone swarm | "
        f"{a3.get('correct', 0)}/{a3.get('n', 1000)} | {pct(a3.get('accuracy', 0.0))} | "
        f"{comp_cell(a3, 'Small')} | {comp_cell(a3, 'Medium')} | {comp_cell(a3, 'Large')} | {comp_cell(a3, 'X-Large')} | "
        f"{mode_cell(a3, 'pair')} | {mode_cell(a3, 'value')} | {clue_cell(a3)} | "
        f"{arm3.get('role_tokens', {}).get('extra_decode_tokens', 0)} | {float(arm3.get('elapsed_sec', 0.0)):.1f}s |"
    )
    lines.append("")
    lines.append("## Wrong-solution detection and regressions")
    lines.append("")
    lines.append(
        f"- Arm 3 wrong_solution caught: **{arm3.get('wrong_solution_caught', 0)}**; "
        f"solved regressions: **{arm3.get('solved_regressions', 0)}**"
    )
    lines.append(
        f"- Arm 3 fixed from initial failure: **{arm3.get('fixed_from_initial_failure', 0)}**"
    )
    lines.append("")
    lines.append("## Role attribution / ablation")
    lines.append("")
    for k, v in (report.get("role_attribution") or {}).items():
        lines.append(f"- `{k}`: {v}")
    ra = report.get("role_ablation") or {}
    for k in (
        "verifier_initial_scored_clues",
        "verifier_flagged_clues",
        "verifier_forward_calls",
        "rewriter_calls",
        "parser_b_calls",
        "accepted_rounds",
        "rollback_rounds",
        "candidate_cids",
        "accepted_cids",
    ):
        lines.append(f"- `{k}`: {ra.get(k)}")
    lines.append("")
    lines.append("## Swarm trace")
    lines.append("")
    lines.append(f"- trace schema: `{report.get('swarm_trace_schema', 'onb.trace.v2')}`")
    trace_span_total = sum(
        int(c.get('arm3_stigmergic_swarm', {}).get('trace_span_count', 0))
        for c in (report.get('cases') or [])
    )
    lines.append(
        "- spans emitted: "
        f"{trace_span_total} across {len(report.get('cases') or [])} puzzles; "
        "each span carries `role`, `round`, `pheromone_delta`, `rollback`."
    )
    lines.append("")
    lines.append("## Token parity")
    lines.append("")
    for k, v in parity.items():
        lines.append(f"- `{k}`: {v}")
    lines.append("")
    lines.append("## Safety")
    lines.append("")
    for k, v in (report.get("safety") or {}).items():
        lines.append(f"- `{k}`: {v}")
    idle_fpr = report.get("idle_fpr") or {}
    idle_drift = report.get("idle_drift") or {}
    lines.append(
        f"- idle_fpr: {idle_fpr.get('false_fires')}/{idle_fpr.get('n')} "
        f"(rate={idle_fpr.get('false_fire_rate')}), sensor_recall={idle_fpr.get('sensor_heldout_positive_recall')}"
    )
    lines.append(
        f"- idle_drift: max_loss_diff={idle_drift.get('max_loss_diff')}, "
        f"drift_pct={idle_drift.get('drift_pct')}, "
        f"prefill_disabled_verified={((report.get('safety') or {}).get('prefill_disabled_verified'))}"
    )
    lines.append("")
    lines.append("## Failure taxonomy (Arm 3)")
    lines.append("")
    for k, v in (a3.get("failure_taxonomy") or {}).items():
        lines.append(f"- {k}: {v}")
    lines.append("")
    return "\n".join(lines)


__all__ = [
    "SWARM_EVAL_SCHEMA",
    "COMPLEXITY_SIZES",
    "SIZE_TO_COMPLEXITY",
    "extract_parser_a_initial",
    "load_eval_inputs",
    "run_arm3_swarm",
    "run_arm2_parser_a",
    "parser_b_generic_schema",
    "build_cases_and_report",
    "render_markdown",
]
