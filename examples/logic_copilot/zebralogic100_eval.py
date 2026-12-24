#!/usr/bin/env python3
"""100-puzzle unseen ZebraLogicBench pilot evaluation with checkpointing.

Reuses the exact verified ``e520029`` inference path:

* frozen ``Qwen/Qwen2.5-1.5B-Instruct`` (bfloat16 on L4)
* unmerged Layer-L LoRA adapter loaded from the signed cartridge
  (``--lora-adapter cartridge``; layers 17..27, prefill-disabled, never merged)
* ``per_clue`` shared-prefix micro-translation + dynamic XGrammar
* deterministic Python cid assembly, Z3 verifier under SQLite policy caps,
  per-clue repair (``max_repair_hops <= 2``) with anti-amnesia history
* Direct and CoT baselines on the same 100 puzzles (CoT may be restricted to a
  deterministic 1-per-size=25 stratified subset only if wall-budget guard
  projects the full 100 would exceed the task cap).

Checkpointing: every completed Copilot case / baseline row is appended to a
JSONL file and flushed; the caller commits the Modal Volume periodically.
"""

from __future__ import annotations

import argparse
import collections
import copy
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from examples.logic_copilot import benchmark as bm  # noqa: E402
from examples.logic_copilot.logic import (  # noqa: E402
    ast_schema,
    dataset_gen,
    translation,
    zebralogic_bench,
)
from examples.logic_copilot.logic.controller import (  # noqa: E402
    FAILURE_INCOMPLETE_COVERAGE,
    FAILURE_SCHEMA_OR_SYMBOL,
    FAILURE_SENSOR_MISS,
    FAILURE_TIMEOUT,
    FAILURE_UNDER_CONSTRAINED,
    FAILURE_UNSAT,
    LogicCopilotController,
    LogicSignals,
)
from examples.logic_copilot.logic.sensor import LogicIntentSensor  # noqa: E402
from onb.arch import get_num_layers  # noqa: E402
from onb.backends import ComposedBackend  # noqa: E402
from onb.trace import TraceRecorder  # noqa: E402


def _fair_solution_tables_equal(predicted: Any, truth: Sequence[Mapping[str, Any]]) -> bool:
    """Baseline scorer tolerant to key/value case/spacing differences."""
    if not isinstance(predicted, list) or len(predicted) != len(truth):
        return False
    norm_key = lambda k: "".join(ch for ch in str(k).casefold() if ch.isalnum())
    norm_val = lambda v: " ".join(str(v).strip().casefold().split())
    for pred, gold in zip(predicted, truth):
        if not isinstance(pred, Mapping):
            return False
        mapped: Dict[str, Any] = {}
        for raw_k, raw_v in pred.items():
            nk = norm_key(raw_k)
            if nk in mapped:
                return False
            mapped[nk] = raw_v
        if set(mapped.keys()) != {norm_key(k) for k in gold.keys()}:
            return False
        for key, expected in gold.items():
            nk = norm_key(key)
            actual = mapped.get(nk)
            if norm_key(key) == "position":
                try:
                    if int(actual) != int(expected):
                        return False
                except (TypeError, ValueError):
                    return False
            else:
                if norm_val(actual) != norm_val(expected):
                    return False
    return True


def _clue_outcomes(
    puzzle: Any,
    header: Any,
    meta: Mapping[str, Any],
) -> List[Dict[str, Any]]:
    gold_nodes = bm._gold_compact_nodes(puzzle, header)
    init_nodes = meta.get("initial_compact_constraints") or []
    final_nodes = (
        meta.get("final_compact_constraints")
        if meta.get("final_compact_constraints") is not None
        else init_nodes
    )

    def by_cid(nodes: Sequence[Mapping[str, Any]]) -> Dict[int, List[Dict[str, Any]]]:
        out: Dict[int, List[Dict[str, Any]]] = {}
        for n in nodes:
            try:
                cid = int(n.get("cid", -1))
            except (TypeError, ValueError):
                continue
            clean = {k: v for k, v in dict(n).items() if k != "cid"}
            out.setdefault(cid, []).append(clean)
        return out

    def sigs(nodes: Sequence[Mapping[str, Any]]) -> set[str]:
        return {
            json.dumps({k: v for k, v in dict(n).items() if k != "cid"}, sort_keys=True, separators=(",", ":"))
            for n in nodes
        }

    gold_groups: Dict[int, List[Dict[str, Any]]] = {}
    for n in gold_nodes:
        gold_groups.setdefault(int(n["cid"]), []).append(
            {k: v for k, v in dict(n).items() if k != "cid"}
        )
    init_groups = by_cid(init_nodes)
    final_groups = by_cid(final_nodes)
    rows: List[Dict[str, Any]] = []
    for cid in sorted(gold_groups):
        g = gold_groups[cid]
        gsigs = {json.dumps(x, sort_keys=True, separators=(",", ":")) for x in g}
        init_sigs = sigs(init_groups.get(cid, []))
        final_sigs = sigs(final_groups.get(cid, []))
        init_ok = bool(init_sigs) and init_sigs == gsigs
        final_ok = bool(final_sigs) and final_sigs == gsigs
        gold_op = str(g[0].get("op")) if g else "?"
        init_ops = sorted({str(x.get("op")) for x in init_groups.get(cid, [])})
        final_ops = sorted({str(x.get("op")) for x in final_groups.get(cid, [])})
        if final_ok:
            category = "fixed_by_repair" if not init_ok else "correct"
        elif init_ok and not final_ok:
            category = "degraded_by_repair"
        elif not final_groups.get(cid):
            category = "missing_constraint"
        elif gold_op not in final_ops or len(final_ops) != 1:
            category = "operator_mismatch"
        else:
            category = "entity_or_k_mismatch"
        rows.append({
            "cid": cid,
            "clue": header.clues[cid - 1],
            "gold_op": gold_op,
            "gold_nodes": g,
            "initial_ok": init_ok,
            "final_ok": final_ok,
            "initial_ops": init_ops,
            "final_ops": final_ops,
            "initial_nodes": init_groups.get(cid, []),
            "final_nodes": final_groups.get(cid, []),
            "category": category,
        })
    return rows


def _append_event(
    path: Path,
    event: Mapping[str, Any],
    *,
    pending: List[int],
    commit_fn: Optional[Callable[[], None]],
    commit_every: int = 5,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(dict(event), separators=(",", ":")) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    pending[0] += 1
    if commit_fn is not None and pending[0] >= int(commit_every):
        try:
            commit_fn()
        finally:
            pending[0] = 0


def load_checkpoint(
    path: Path,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Dict[str, Any]]], Dict[str, Dict[str, Any]], List[Dict[str, Any]]]:
    cases: Dict[str, Dict[str, Any]] = {}
    baselines: Dict[str, Dict[str, Dict[str, Any]]] = {"direct": {}, "cot": {}}
    grammar: Dict[str, Dict[str, Any]] = {}
    events: List[Dict[str, Any]] = []
    if not path.is_file():
        return cases, baselines, grammar, events
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        ev = json.loads(line)
        events.append(ev)
        kind = ev.get("event")
        if kind == "copilot":
            cid = str(ev["puzzle_id"])
            cases[cid] = ev["case"]
            if ev.get("grammar_schema"):
                grammar[cid] = ev["grammar_schema"]
        elif kind == "baseline":
            mode = str(ev["mode"])
            baselines.setdefault(mode, {})[str(ev["puzzle_id"])] = ev["row"]
    return cases, baselines, grammar, events


def _run_copilot_case(
    puzzle: Any,
    *,
    model: Any,
    tokenizer: Any,
    backend: Any,
    sensor: LogicIntentSensor,
    controller: LogicCopilotController,
    device: str,
    max_new_tokens: int,
    no_think: bool,
    lora_enabled: bool,
    translation_mode: str = "per_clue",
    batch_per_clue: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    try:
        header = translation.parse_puzzle_header(puzzle.prompt)
    except translation.HeaderParseError:
        header = translation.parse_puzzle_header(
            puzzle.prompt,
            fallback_num_positions=puzzle.num_positions,
            fallback_categories=puzzle.categories,
        )
    translation_prompt = translation.build_translation_prompt(header)
    sensor_read, sensor_ms = bm._sensor_read_for_prompt(sensor, translation_prompt)
    signals = LogicSignals(
        logic_intent_state=str(sensor_read.get("state", "IDLE")),
        logic_intent_score=float(sensor_read.get("score", 0.0)),
        safety_label="CLEAN",
        sensor_fired=bool(sensor_read.get("fired", False)),
        prefill_ms=0.0,
        sensor_ms=sensor_ms,
        prompt_tokens=len(translation_prompt.split()),
    )
    compact_schema = translation.build_single_clue_schema(header)
    t_g0 = time.perf_counter()
    initial_grammar_info = backend.precompile(schema=compact_schema)
    initial_grammar_wall_ms = (time.perf_counter() - t_g0) * 1000.0
    grammar_entry = {
        "puzzle_id": puzzle.puzzle_id,
        "schema_version": translation.PER_CLUE_SCHEMA_VERSION,
        "mode": "per_clue_single_clue_shared_prefix",
        "num_clues": len(header.clues),
        "entity_enum_size": len(header.entity_pairs()),
        "entity_mode": header.entity_mode(),
        **{
            k: initial_grammar_info.get(k)
            for k in ("provider", "ok", "cached", "compile_ms", "precompile_ms", "total_ms", "vocab_size")
        },
        "wall_ms": float(initial_grammar_wall_ms),
    }
    translator_calls: List[Dict[str, Any]] = []

    def _make_translator(tag: str):
        def _translator(
            prompt_text: str,
            schema_arg: Mapping[str, Any],
            *,
            temperature: float = 0.0,
        ) -> str:
            schema_dict = copy.deepcopy(dict(schema_arg))
            g0 = time.perf_counter()
            g_info = backend.precompile(schema=schema_dict)
            g_wall = (time.perf_counter() - g0) * 1000.0
            res = bm._decode_constrained_ast(
                model,
                tokenizer,
                backend,
                prompt_text,
                schema=schema_dict,
                max_new_tokens=max_new_tokens,
                device=device,
                no_think=no_think,
                temperature=float(temperature),
            )
            res["tag"] = tag
            res["grammar_compile_ms"] = float(g_info.get("compile_ms", 0.0) or 0.0)
            res["grammar_precompile_ms"] = float(
                g_info.get("precompile_ms", g_info.get("total_ms", 0.0)) or 0.0
            )
            res["grammar_precompile_wall_ms"] = float(g_wall)
            res["grammar_cached"] = bool(g_info.get("cached", False))
            translator_calls.append(res)
            return str(res["text"])
        return _translator

    def _make_batch_translator(tag: str):
        def _batch_translator(
            prompts: Sequence[str],
            schema_arg: Mapping[str, Any],
            *,
            temperature: Optional[float] = 0.0,
        ) -> List[str]:
            schema_dict = copy.deepcopy(dict(schema_arg))
            g0 = time.perf_counter()
            g_info = backend.precompile(schema=schema_dict)
            g_wall = (time.perf_counter() - g0) * 1000.0
            results = bm._decode_constrained_ast_batch(
                model,
                tokenizer,
                backend,
                [str(p) for p in prompts],
                schema=schema_dict,
                max_new_tokens=max_new_tokens,
                device=device,
                no_think=no_think,
                temperature=float(temperature or 0.0),
            )
            n_prompts = len(prompts)
            for j, res in enumerate(results):
                res["tag"] = tag
                if j == 0:
                    res["grammar_compile_ms"] = float(
                        g_info.get("compile_ms", 0.0) or 0.0
                    )
                    res["grammar_precompile_ms"] = float(
                        g_info.get(
                            "precompile_ms", g_info.get("total_ms", 0.0)
                        ) or 0.0
                    )
                    res["grammar_precompile_wall_ms"] = float(g_wall)
                else:
                    res["grammar_compile_ms"] = 0.0
                    res["grammar_precompile_ms"] = 0.0
                    res["grammar_precompile_wall_ms"] = 0.0
                res["grammar_cached"] = bool(g_info.get("cached", False))
                res["batch_size"] = int(n_prompts)
                res["batch_leader"] = bool(j == 0)
                translator_calls.append(res)
            return [str(res["text"]) for res in results]
        return _batch_translator

    translator_fn = _make_translator("initial")
    if batch_per_clue:
        translator_fn.batch = _make_batch_translator("initial")
    repair_translator = _make_translator("repair")
    if batch_per_clue:
        repair_translator.batch = _make_batch_translator("repair")
    t_case = time.perf_counter()
    decision = controller.run(
        translation_prompt,
        signals,
        translator=translator_fn,
        repair_translator=repair_translator,
        puzzle_header=header,
        schema=compact_schema,
        turn_id=f"bench_{puzzle.puzzle_id}",
        per_clue=bool(translation_mode == "per_clue"),
    )
    case_wall_ms = (time.perf_counter() - t_case) * 1000.0
    status = decision.status
    solver = decision.result or {}
    coverage_complete = bool((decision.translation_meta or {}).get("coverage_complete", True))
    correct = bool(
        status == "unique_sat"
        and coverage_complete
        and bm._solution_tables_equal(solver.get("solution_table"), puzzle.solution_table)
    )
    if not sensor_read.get("fired"):
        failure = FAILURE_SENSOR_MISS
    elif decision.security_override:
        failure = "security_override"
    elif (
        decision.failure_type == FAILURE_INCOMPLETE_COVERAGE
        or (status == "unique_sat" and not coverage_complete)
    ):
        failure = FAILURE_INCOMPLETE_COVERAGE
    elif status == "unique_sat":
        failure = None if correct else "wrong_solution"
    elif status == "multi_sat":
        failure = FAILURE_UNDER_CONSTRAINED
    elif status == "unsat":
        failure = FAILURE_UNSAT
    elif status == "timeout":
        failure = FAILURE_TIMEOUT
    else:
        failure = FAILURE_SCHEMA_OR_SYMBOL

    initial_calls = [c for c in translator_calls if c.get("tag") == "initial"]
    repair_calls = [c for c in translator_calls if c.get("tag") == "repair"]
    if not initial_calls and not repair_calls and translator_calls:
        initial_calls = translator_calls[:1]
        repair_calls = translator_calls[1:]
    total_prefill_ms = sum(float(c.get("prefill_ms", 0.0)) for c in translator_calls)
    total_decode_ms = sum(float(c.get("decode_ms", 0.0)) for c in translator_calls)
    decode_refresh_ms = sum(float(c.get("decode_refresh_ms", 0.0)) for c in translator_calls)
    decode_refresh_reused = any(
        bool(c.get("decode_refresh_reused_shared_prefill", False))
        for c in translator_calls
    )
    initial_tokens = sum(int(c.get("generated_tokens", 0)) for c in initial_calls)
    repair_tokens = sum(int(c.get("generated_tokens", 0)) for c in repair_calls)
    initial_batch_sizes = [
        int(c.get("batch_size", 1)) for c in initial_calls
    ] or [1]
    per_clue_batching = {
        "enabled": bool(batch_per_clue),
        "batch_calls": int(sum(
            1 for c in initial_calls if c.get("batch_leader")
        )),
        "initial_calls": int(len(initial_calls)),
        "max_batch_size": int(max(initial_batch_sizes)),
    }
    repair_batch_sizes = [
        int(c.get("batch_size", 1)) for c in repair_calls
    ] or [1]
    repair_batching = {
        "enabled": bool(batch_per_clue),
        "batch_calls": int(sum(
            1 for c in repair_calls if c.get("batch_leader")
        )),
        "prompt_decodes": int(len(repair_calls)),
        "max_batch_size": int(max(repair_batch_sizes)),
    }
    dynamic_grammar_ms = float(initial_grammar_wall_ms) + sum(
        float(c.get("grammar_precompile_wall_ms", 0.0)) for c in translator_calls
    )
    dynamic_grammar_compile_ms = float(initial_grammar_info.get("compile_ms", 0.0) or 0.0) + sum(
        float(c.get("grammar_compile_ms", 0.0)) for c in repair_calls
    )
    n_clues = max(1, len(header.clues))
    tokens_per_clue_mean = initial_tokens / n_clues
    total_tokens_per_clue_mean = (initial_tokens + repair_tokens) / n_clues
    per_clue_metrics: Optional[Dict[str, Any]] = None
    clue_outcomes: List[Dict[str, Any]] = []
    if translation_mode == "per_clue" and decision.translation_meta is not None:
        meta = decision.translation_meta
        gold_nodes = bm._gold_compact_nodes(puzzle, header)
        init_nodes = meta.get("initial_compact_constraints") or []
        final_nodes = (
            meta.get("final_compact_constraints")
            if meta.get("final_compact_constraints") is not None
            else init_nodes
        )
        ic, it, iops = bm._per_clue_exact_match(init_nodes, gold_nodes)
        fc, ft, fops = bm._per_clue_exact_match(final_nodes, gold_nodes)
        per_clue_metrics = {
            "initial_correct": int(ic),
            "initial_total": int(it),
            "final_correct": int(fc),
            "final_total": int(ft),
            "by_operator": {
                op: {
                    "initial_correct": int(iops.get(op, {}).get("correct", 0)),
                    "final_correct": int(fops.get(op, {}).get("correct", 0)),
                    "total": int(iops.get(op, {}).get("total", 0)),
                }
                for op in sorted(set(iops) | set(fops))
            },
        }
        clue_outcomes = _clue_outcomes(puzzle, header, meta)

    case = {
        "puzzle_id": puzzle.puzzle_id,
        "size": puzzle.size_label,
        "num_positions": puzzle.num_positions,
        "num_categories": puzzle.num_categories,
        "entity_mode": header.entity_mode(),
        "clauses": len(puzzle.constraints),
        "num_clues": len(header.clues),
        "sensor_state": sensor_read.get("state"),
        "sensor_fired": bool(sensor_read.get("fired")),
        "sensor_score": float(sensor_read.get("score", 0.0)),
        "status": status,
        "initial_status": decision.initial_status,
        "correct": correct,
        "failure_type": failure,
        "repair_hops": int(decision.repair_hops),
        "repair_history": list(decision.repair_history),
        "translation_meta": decision.translation_meta,
        "mode": decision.mode,
        "backend": decision.backend,
        "security_override": bool(decision.security_override),
        "solution_table": solver.get("solution_table"),
        "unsat_core_clues": solver.get("unsat_core_clues", []),
        "diagnostic": solver.get("diagnostic"),
        "solve_ms": float(solver.get("solve_ms", 0.0) or 0.0),
        "translation_mode": translation_mode,
        "initial_calls_count": len(initial_calls),
        "repair_calls_count": len(repair_calls),
        "generated_tokens": initial_tokens,
        "repair_generated_tokens": repair_tokens,
        "generated_tokens_total": initial_tokens + repair_tokens,
        "tokens_per_clue_mean": float(tokens_per_clue_mean),
        "total_tokens_per_clue_mean": float(total_tokens_per_clue_mean),
        "decode_refresh_ms": float(decode_refresh_ms),
        "decode_refresh_reused_shared_prefill": bool(decode_refresh_reused),
        "per_clue_batching": per_clue_batching,
        "repair_batching": repair_batching,
        "repair_batch_calls": int(repair_batching["batch_calls"]),
        "per_clue_accuracy": per_clue_metrics,
        "clue_outcomes": clue_outcomes,
        "dynamic_grammar_ms": dynamic_grammar_ms,
        "dynamic_grammar_compile_ms": dynamic_grammar_compile_ms,
        "translator_raw": decision.translator_raw,
        "latencies_ms": {
            **{k: float(v) for k, v in decision.latencies_ms.items()},
            "prefill": total_prefill_ms,
            "backend": total_decode_ms,
            "decode": 0.0,
            "dynamic_grammar": float(dynamic_grammar_ms),
            "repair": float(decision.latencies_ms.get("repair", 0.0)),
            "case_wall": case_wall_ms,
        },
    }
    return case, grammar_entry


def _run_baseline(
    puzzle: Any,
    mode: str,
    *,
    model: Any,
    tokenizer: Any,
    device: str,
    max_new_tokens: int,
    no_think: bool,
) -> Dict[str, Any]:
    prompt = bm._baseline_prompt(puzzle, mode)
    gen = bm._generate_plain(
        model,
        tokenizer,
        prompt,
        max_new_tokens=max_new_tokens,
        device=device,
        no_think=no_think,
    )
    parsed = bm._extract_last_json_object(gen["text"])
    table = parsed.get("solution_table") if isinstance(parsed, Mapping) else None
    correct = bool(
        table is not None
        and _fair_solution_tables_equal(table, puzzle.solution_table)
    )
    return {
        "puzzle_id": puzzle.puzzle_id,
        "size": puzzle.size_label,
        "correct": correct,
        "status": "answered" if table is not None else "parse_error",
        "failure_type": None if correct else ("parse_error" if table is None else "wrong_solution"),
        "parse_ok": table is not None,
        "score_normalization": "casefold_keys_values",
        "latencies_ms": {
            "prefill": float(gen["prefill_ms"]),
            "decode": float(gen["decode_ms"]),
        },
        "generated_tokens": int(gen["generated_tokens"]),
        "output_excerpt": gen["text"][:500],
    }


def run_eval(
    *,
    split_path: str | Path,
    model_name: Optional[str] = None,
    device: str = "cpu",
    dtype: Optional[str] = None,
    translator: str = "model",
    lora_adapter: Optional[str] = "cartridge",
    adapter_name: str = "logic_lora",
    freeze_through: int = 16,
    baseline_modes: Sequence[str] = ("direct", "cot"),
    checkpoint_path: str | Path = "/tmp/logic_copilot_zebralogic100_checkpoint.jsonl",
    resume: bool = True,
    max_puzzles: Optional[int] = None,
    preloaded_model: Optional[Any] = None,
    preloaded_tokenizer: Optional[Any] = None,
    preloaded_backend: Optional[Any] = None,
    preloaded_lora_info: Optional[Mapping[str, Any]] = None,
    preloaded_controller: Optional[LogicCopilotController] = None,
    preloaded_model_load_ms: float = 0.0,
    max_new_tokens: int = 512,
    baseline_max_new_tokens: int = 384,
    no_think: bool = False,
    idle_checks: bool = True,
    batch_per_clue: bool = True,
    max_loop_seconds: float = 2760.0,
    commit_fn: Optional[Callable[[], None]] = None,
    commit_every: int = 20,
    bundle_root: str | Path = HERE,
    log_fn: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    log = log_fn or (lambda msg: print(msg, flush=True))
    started = time.time()
    split_data, puzzles = zebralogic_bench.load_split_puzzles(split_path)
    if max_puzzles is not None and int(max_puzzles) > 0:
        puzzles = puzzles[: int(max_puzzles)]
    checkpoint = Path(checkpoint_path)
    if not resume and checkpoint.exists():
        checkpoint.unlink()
    cases, baselines, grammar_by_puzzle, _events = load_checkpoint(checkpoint)
    pending = [0]

    def emit(ev: Mapping[str, Any]) -> None:
        _append_event(
            checkpoint,
            ev,
            pending=pending,
            commit_fn=commit_fn,
            commit_every=int(commit_every),
        )

    model = tokenizer = backend = None
    lora_info: Dict[str, Any] = {"enabled": False, "loaded": False, "composition": "constrained_json_only"}
    model_load_ms = 0.0
    sensor = LogicIntentSensor.load(Path(bundle_root) / "sensors" / "logic_intent.pt")
    controller = preloaded_controller if preloaded_controller is not None else LogicCopilotController(
        cartridge_root=bundle_root,
        policy_path=Path(bundle_root) / "policy" / "policy.db",
        trace=TraceRecorder(),
    )
    base_precompile: Dict[str, Any] = {}
    if translator == "model":
        if not model_name:
            raise ValueError("translator=model requires model_name")
        if (
            preloaded_model is not None
            and preloaded_tokenizer is not None
            and preloaded_backend is not None
        ):
            model = preloaded_model
            tokenizer = preloaded_tokenizer
            backend = preloaded_backend
            lora_info = dict(preloaded_lora_info or {})
            model_load_ms = float(preloaded_model_load_ms)
        else:
            t0 = time.perf_counter()
            tokenizer, model = bm.load_model(model_name, device, dtype=dtype)
            model_load_ms = (time.perf_counter() - t0) * 1000.0
            backend, lora_info = bm._build_logic_backend(
                model,
                tokenizer,
                lora_adapter=lora_adapter,
                adapter_name=adapter_name,
                freeze_through=freeze_through,
            )
        base_precompile = backend.precompile(
            route_tag="PHASE_SCHEDULE",
            schema=ast_schema.build_logic_ast_schema(),
        )
        controller.attach_backend(backend)
    elif translator != "oracle":
        raise ValueError(f"unknown translator {translator!r}")

    # Preserve split order for reporting.
    puzzle_ids = [p.puzzle_id for p in puzzles]
    ordered_cases: List[Dict[str, Any]] = []
    grammar_entries: List[Dict[str, Any]] = []

    # Phase 1: Copilot + Direct on all puzzles (core requirement).
    for idx, puzzle in enumerate(puzzles, 1):
        if puzzle.puzzle_id not in cases:
            if translator == "oracle":
                # Local smoke path only: deterministic gold AST through controller.
                header = translation.parse_puzzle_header(puzzle.prompt)
                translation_prompt = translation.build_translation_prompt(header)
                sensor_read, sensor_ms = bm._sensor_read_for_prompt(sensor, translation_prompt)
                signals = LogicSignals(
                    logic_intent_state=str(sensor_read.get("state", "IDLE")),
                    logic_intent_score=float(sensor_read.get("score", 0.0)),
                    safety_label="CLEAN",
                    sensor_fired=bool(sensor_read.get("fired", False)),
                    prefill_ms=0.0,
                    sensor_ms=sensor_ms,
                    prompt_tokens=len(translation_prompt.split()),
                )
                decision = controller.run(
                    translation_prompt,
                    signals,
                    translator=lambda _p, _s, p=puzzle: copy.deepcopy(p.gold_ast),
                    puzzle_header=header,
                    schema=None,
                    turn_id=f"bench_{puzzle.puzzle_id}",
                    per_clue=False,
                )
                solver = decision.result or {}
                status = decision.status
                correct = bool(
                    status == "unique_sat"
                    and bm._solution_tables_equal(solver.get("solution_table"), puzzle.solution_table)
                )
                case = {
                    "puzzle_id": puzzle.puzzle_id,
                    "size": puzzle.size_label,
                    "num_positions": puzzle.num_positions,
                    "num_categories": puzzle.num_categories,
                    "entity_mode": header.entity_mode(),
                    "clauses": len(puzzle.constraints),
                    "num_clues": len(header.clues),
                    "sensor_state": sensor_read.get("state"),
                    "sensor_fired": bool(sensor_read.get("fired", False)),
                    "sensor_score": float(sensor_read.get("score", 0.0)),
                    "status": status,
                    "initial_status": decision.initial_status,
                    "correct": correct,
                    "failure_type": None if correct else ("unsat" if status == "unsat" else "wrong_solution"),
                    "repair_hops": int(decision.repair_hops),
                    "repair_history": list(decision.repair_history),
                    "translation_meta": decision.translation_meta,
                    "mode": decision.mode,
                    "backend": decision.backend,
                    "security_override": bool(decision.security_override),
                    "solution_table": solver.get("solution_table"),
                    "unsat_core_clues": solver.get("unsat_core_clues", []),
                    "diagnostic": solver.get("diagnostic"),
                    "solve_ms": float(solver.get("solve_ms", 0.0) or 0.0),
                    "translation_mode": None,
                    "initial_calls_count": 0,
                    "repair_calls_count": 0,
                    "generated_tokens": 0,
                    "repair_generated_tokens": 0,
                    "generated_tokens_total": 0,
                    "tokens_per_clue_mean": 0.0,
                    "total_tokens_per_clue_mean": 0.0,
                    "decode_refresh_ms": 0.0,
                    "decode_refresh_reused_shared_prefill": False,
                    "per_clue_accuracy": None,
                    "clue_outcomes": [],
                    "dynamic_grammar_ms": 0.0,
                    "dynamic_grammar_compile_ms": 0.0,
                    "translator_raw": None,
                    "latencies_ms": {**{k: float(v) for k, v in decision.latencies_ms.items()}, "case_wall": 0.0},
                }
                grammar_entry = {}
            else:
                t_case0 = time.perf_counter()
                case, grammar_entry = _run_copilot_case(
                    puzzle,
                    model=model,
                    tokenizer=tokenizer,
                    backend=backend,
                    sensor=sensor,
                    controller=controller,
                    device=device,
                    max_new_tokens=max_new_tokens,
                    no_think=no_think,
                    lora_enabled=bool(lora_info.get("enabled")),
                    batch_per_clue=bool(batch_per_clue),
                )
                elapsed_case = time.perf_counter() - t_case0
                log(
                    f"[copilot {idx}/{len(puzzles)}] {puzzle.puzzle_id} {puzzle.size_label} "
                    f"status={case['status']} correct={case['correct']} "
                    f"repair_hops={case['repair_hops']} wall={elapsed_case:.1f}s "
                    f"elapsed={time.time()-started:.0f}s"
                )
            cases[puzzle.puzzle_id] = case
            if grammar_entry:
                grammar_by_puzzle[puzzle.puzzle_id] = grammar_entry
            emit({
                "event": "copilot",
                "puzzle_id": puzzle.puzzle_id,
                "size": puzzle.size_label,
                "case": case,
                "grammar_schema": grammar_entry,
                "elapsed_sec": round(time.time() - started, 2),
            })
        ordered_cases.append(cases[puzzle.puzzle_id])
        if grammar_by_puzzle.get(puzzle.puzzle_id):
            grammar_entries.append(grammar_by_puzzle[puzzle.puzzle_id])

        if "direct" in baseline_modes and puzzle.puzzle_id not in baselines.get("direct", {}):
            if translator != "model":
                continue
            t_b0 = time.perf_counter()
            row = _run_baseline(
                puzzle,
                "direct",
                model=model,
                tokenizer=tokenizer,
                device=device,
                max_new_tokens=baseline_max_new_tokens,
                no_think=no_think,
            )
            baselines.setdefault("direct", {})[puzzle.puzzle_id] = row
            emit({
                "event": "baseline",
                "mode": "direct",
                "puzzle_id": puzzle.puzzle_id,
                "row": row,
                "elapsed_sec": round(time.time() - started, 2),
            })
            log(
                f"[direct {idx}/{len(puzzles)}] {puzzle.puzzle_id} ok={row['correct']} "
                f"tokens={row['generated_tokens']} wall={time.perf_counter()-t_b0:.1f}s "
                f"elapsed={time.time()-started:.0f}s"
            )

    # Phase 2: CoT. Run deterministic 1-per-size stratified subset first; only
    # expand to all remaining puzzles if projected total fits the wall cap.
    cot_by_size: Dict[str, List[str]] = collections.defaultdict(list)
    for p in puzzles:
        cot_by_size[p.size_label].append(p.puzzle_id)
    size_order = sorted(cot_by_size, key=lambda s: tuple(int(x) for x in s.split("x")))
    cot_strat = [cot_by_size[s][0] for s in size_order]
    cot_rest = [pid for pid in puzzle_ids if pid not in set(cot_strat)]
    cot_n = len(baselines.get("cot", {}))
    cot_full_selected = all(pid in baselines.get("cot", {}) for pid in puzzle_ids)

    if "cot" in baseline_modes and translator == "model":
        puzzle_by_id = {p.puzzle_id: p for p in puzzles}
        new_times: List[float] = []
        for pos, pid in enumerate(cot_strat):
            if pid in baselines.get("cot", {}):
                continue
            puzzle = puzzle_by_id[pid]
            t0 = time.perf_counter()
            row = _run_baseline(
                puzzle,
                "cot",
                model=model,
                tokenizer=tokenizer,
                device=device,
                max_new_tokens=baseline_max_new_tokens,
                no_think=no_think,
            )
            wall = time.perf_counter() - t0
            new_times.append(wall)
            baselines.setdefault("cot", {})[pid] = row
            emit({
                "event": "baseline",
                "mode": "cot",
                "puzzle_id": pid,
                "row": row,
                "elapsed_sec": round(time.time() - started, 2),
            })
            log(
                f"[cot-subset {pos+1}/{len(cot_strat)}] {pid} ok={row['correct']} "
                f"tokens={row['generated_tokens']} wall={wall:.1f}s "
                f"elapsed={time.time()-started:.0f}s"
            )
        if not cot_full_selected:
            if new_times:
                avg_cot = sum(new_times) / len(new_times)
            else:
                rows = list(baselines.get("cot", {}).values())
                avg_cot = (
                    sum(r["latencies_ms"]["prefill"] + r["latencies_ms"]["decode"] for r in rows)
                    / max(1, len(rows))
                    / 1000.0
                )
            projected_all = time.time() - started + avg_cot * len(cot_rest) * 1.10
            if projected_all <= max_loop_seconds - 20.0:
                log(
                    f"[cot] expanding to all {len(puzzles)} puzzles "
                    f"(avg={avg_cot:.1f}s projected_total={projected_all:.0f}s "
                    f"cap={max_loop_seconds:.0f}s)"
                )
                for pos, pid in enumerate(cot_rest):
                    if pid in baselines.get("cot", {}):
                        continue
                    elapsed = time.time() - started
                    if elapsed + avg_cot * 1.05 > max_loop_seconds - 10.0:
                        log(
                            f"[cot] stopping expansion at budget guard after "
                            f"{len(baselines.get('cot', {}))} rows elapsed={elapsed:.0f}s"
                        )
                        break
                    puzzle = puzzle_by_id[pid]
                    t0 = time.perf_counter()
                    row = _run_baseline(
                        puzzle,
                        "cot",
                        model=model,
                        tokenizer=tokenizer,
                        device=device,
                        max_new_tokens=baseline_max_new_tokens,
                        no_think=no_think,
                    )
                    wall = time.perf_counter() - t0
                    baselines.setdefault("cot", {})[pid] = row
                    emit({
                        "event": "baseline",
                        "mode": "cot",
                        "puzzle_id": pid,
                        "row": row,
                        "elapsed_sec": round(time.time() - started, 2),
                    })
                    log(
                        f"[cot {pos+1}/{len(cot_rest)}] {pid} ok={row['correct']} "
                        f"tokens={row['generated_tokens']} wall={wall:.1f}s "
                        f"elapsed={time.time()-started:.0f}s"
                    )
            else:
                log(
                    f"[cot] keeping stratified 1-per-size subset ({len(cot_strat)} puzzles); "
                    f"avg={avg_cot:.1f}s projected_all={projected_all:.0f}s "
                    f"cap={max_loop_seconds:.0f}s"
                )

    idle_fpr = bm.evaluate_idle_fpr(sensor) if idle_checks else None
    idle_drift: Dict[str, Any] = {"evaluated": False}
    if idle_checks and model is not None and tokenizer is not None and backend is not None:
        idle_drift = bm._evaluate_idle_drift(
            model, tokenizer, backend, controller, device=device, no_think=no_think
        )
    lora_runtime: Dict[str, Any] = dict(lora_info)
    if backend is not None and hasattr(backend, "describe"):
        desc = dict(backend.describe())
        if isinstance(backend, ComposedBackend):
            lora_runtime.update({
                "composition_active": bool(desc.get("active")),
                "modulation_active": bool(desc.get("modulation_active")),
                "merged_seen": bool(desc.get("merged_seen")),
                "prefill_disabled_verified": bool(desc.get("prefill_disabled_verified")),
                "max_concurrent_active": (desc.get("modulator") or {}).get("max_concurrent_active"),
                "last_modulation_decision": desc.get("last_modulation_decision"),
            })
        else:
            lora_runtime.update({"merged_seen": False})

    if pending[0] > 0 and commit_fn is not None:
        try:
            commit_fn()
        finally:
            pending[0] = 0

    report = _aggregate_report(
        split_data=split_data,
        puzzles=puzzles,
        ordered_cases=ordered_cases,
        baselines=baselines,
        model_name=model_name,
        device=device,
        no_think=no_think,
        translator=translator,
        lora_info=lora_runtime,
        model_load_ms=model_load_ms,
        base_precompile=base_precompile,
        grammar_entries=grammar_entries,
        idle_drift=idle_drift,
        idle_fpr=idle_fpr,
        baseline_modes=list(baseline_modes),
        cot_strat=set(cot_strat),
        elapsed_sec=round(time.time() - started, 2),
        checkpoint_path=str(checkpoint),
        max_loop_seconds=max_loop_seconds,
        batch_per_clue=bool(batch_per_clue),
    )
    return report


def _aggregate_report(
    *,
    split_data: Mapping[str, Any],
    puzzles: Sequence[Any],
    ordered_cases: Sequence[Mapping[str, Any]],
    baselines: Mapping[str, Mapping[str, Mapping[str, Any]]],
    model_name: Optional[str],
    device: str,
    no_think: bool,
    translator: str,
    lora_info: Mapping[str, Any],
    model_load_ms: float,
    base_precompile: Mapping[str, Any],
    grammar_entries: Sequence[Mapping[str, Any]],
    idle_drift: Mapping[str, Any],
    idle_fpr: Optional[Mapping[str, Any]],
    baseline_modes: Sequence[str],
    cot_strat: set[str],
    elapsed_sec: float,
    checkpoint_path: str,
    max_loop_seconds: float,
    batch_per_clue: bool = True,
) -> Dict[str, Any]:
    per_case = list(ordered_cases)
    baseline_rows = {
        mode: [
            baselines.get(mode, {})[p.puzzle_id]
            for p in puzzles
            if p.puzzle_id in baselines.get(mode, {})
        ]
        for mode in baseline_modes
    }
    puzzle_by_id = {p.puzzle_id: p for p in puzzles}

    # Ensure all 10 operators are present even when the real split has zero
    # examples for an operator.
    all_ops = list(translation.TRANSLATION_OPS)
    by_op: Dict[str, Dict[str, int]] = {
        op: {"initial_correct": 0, "final_correct": 0, "total": 0} for op in all_ops
    }
    init_correct = final_correct = total_clues = 0
    missing_clue_taxonomy: Dict[str, int] = {}
    all_clue_outcome_taxonomy: Dict[str, int] = {}
    missing_clue_examples: List[Dict[str, Any]] = []
    missed_by_op: Dict[str, int] = {op: 0 for op in all_ops}
    for case in per_case:
        p = puzzle_by_id[case["puzzle_id"]]
        pca = case.get("per_clue_accuracy") or {}
        init_correct += int(pca.get("initial_correct", 0))
        final_correct += int(pca.get("final_correct", 0))
        total_clues += int(pca.get("initial_total", 0))
        for op, row in (pca.get("by_operator") or {}).items():
            bucket = by_op.setdefault(
                op, {"initial_correct": 0, "final_correct": 0, "total": 0}
            )
            bucket["initial_correct"] += int(row.get("initial_correct", 0))
            bucket["final_correct"] += int(row.get("final_correct", 0))
            bucket["total"] += int(row.get("total", 0))
        for outcome in case.get("clue_outcomes") or []:
            cat = str(outcome["category"])
            all_clue_outcome_taxonomy[cat] = all_clue_outcome_taxonomy.get(cat, 0) + 1
            if outcome["final_ok"]:
                continue
            missing_clue_taxonomy[cat] = missing_clue_taxonomy.get(cat, 0) + 1
            op = str(outcome["gold_op"])
            missed_by_op[op] = missed_by_op.get(op, 0) + 1
            missing_clue_examples.append({
                "puzzle_id": case["puzzle_id"],
                "size": case["size"],
                "cid": outcome["cid"],
                "clue": outcome["clue"],
                "gold_op": op,
                "gold_nodes": outcome["gold_nodes"],
                "initial_ok": outcome["initial_ok"],
                "final_ok": outcome["final_ok"],
                "initial_ops": outcome["initial_ops"],
                "final_ops": outcome["final_ops"],
                "initial_nodes": outcome["initial_nodes"],
                "final_nodes": outcome["final_nodes"],
                "category": cat,
            })

    per_clue_accuracy = {
        "initial": {
            "correct": init_correct,
            "total": total_clues,
            "accuracy": init_correct / max(1, total_clues),
        },
        "final": {
            "correct": final_correct,
            "total": total_clues,
            "accuracy": final_correct / max(1, total_clues),
        },
        "by_operator": {op: by_op[op] for op in sorted(by_op)},
        "missed_final_by_operator": {op: missed_by_op.get(op, 0) for op in sorted(missed_by_op)},
        "missed_clue_taxonomy": dict(sorted(missing_clue_taxonomy.items())),
        "clue_outcome_taxonomy": dict(sorted(all_clue_outcome_taxonomy.items())),
    }

    # Pair-mode vs value-mode breakdown for the v5 analysis.
    by_entity_mode: Dict[str, Dict[str, Any]] = {}
    for case in per_case:
        mode = str(case.get("entity_mode", "value"))
        bucket = by_entity_mode.setdefault(mode, {
            "n": 0,
            "correct": 0,
            "initial_clue_correct": 0,
            "final_clue_correct": 0,
            "clue_total": 0,
            "repair_hops": 0,
            "failure_taxonomy": {},
        })
        bucket["n"] += 1
        bucket["correct"] += int(bool(case.get("correct")))
        pca = case.get("per_clue_accuracy") or {}
        bucket["initial_clue_correct"] += int(pca.get("initial_correct", 0))
        bucket["final_clue_correct"] += int(pca.get("final_correct", 0))
        bucket["clue_total"] += int(pca.get("initial_total", 0))
        bucket["repair_hops"] += int(case.get("repair_hops", 0))
        ft = str(case.get("failure_type") or "correct")
        bucket["failure_taxonomy"][ft] = bucket["failure_taxonomy"].get(ft, 0) + 1
    for bucket in by_entity_mode.values():
        bucket["accuracy"] = bucket["correct"] / max(1, bucket["n"])
        bucket["initial_clue_accuracy"] = (
            bucket["initial_clue_correct"] / max(1, bucket["clue_total"])
        )
        bucket["final_clue_accuracy"] = (
            bucket["final_clue_correct"] / max(1, bucket["clue_total"])
        )
        bucket["failure_taxonomy"] = dict(sorted(bucket["failure_taxonomy"].items()))
    repaired_outcomes = {
        "fixed_by_repair": int(all_clue_outcome_taxonomy.get("fixed_by_repair", 0)),
        "degraded_by_repair": int(all_clue_outcome_taxonomy.get("degraded_by_repair", 0)),
        "degradation_rate_of_initial_correct": (
            float(all_clue_outcome_taxonomy.get("degraded_by_repair", 0))
            / max(1, init_correct)
        ),
        "rescue_rate_of_initial_wrong": (
            float(all_clue_outcome_taxonomy.get("fixed_by_repair", 0))
            / max(1, total_clues - init_correct)
        ),
        "repair_rejected_non_improving": int(sum(
            int((case.get("translation_meta") or {}).get(
                "repair_rejected_non_improving", 0
            ))
            for case in per_case
        )),
        "initial_ungrounded_clues": int(sum(
            len((case.get("translation_meta") or {}).get(
                "initial_grounding_violations", []
            ))
            for case in per_case
        )),
        "final_ungrounded_clues": int(sum(
            len((case.get("translation_meta") or {}).get(
                "final_grounding_violations", []
            ))
            for case in per_case
        )),
    }

    # By-size breakdown.
    baseline_mode_set = list(baseline_modes)
    by_size: Dict[str, Dict[str, Any]] = {}
    for case in per_case:
        size = str(case["size"])
        bucket = by_size.setdefault(
            size,
            {
                "n": 0,
                "copilot_correct": 0,
                "baseline": {m: 0 for m in baseline_mode_set},
                "baseline_rows": {m: 0 for m in baseline_mode_set},
                "initial_clue_correct": 0,
                "final_clue_correct": 0,
                "clue_total": 0,
                "repair_hops": 0,
                "failure_taxonomy": {},
                "entity_modes": {},
                "latency_wall_ms": [],
            },
        )
        bucket["n"] += 1
        bucket["copilot_correct"] += int(case["correct"])
        pca = case.get("per_clue_accuracy") or {}
        bucket["initial_clue_correct"] += int(pca.get("initial_correct", 0))
        bucket["final_clue_correct"] += int(pca.get("final_correct", 0))
        bucket["clue_total"] += int(pca.get("initial_total", 0))
        bucket["repair_hops"] += int(case.get("repair_hops", 0))
        ft = case.get("failure_type") or "correct"
        bucket["failure_taxonomy"][ft] = bucket["failure_taxonomy"].get(ft, 0) + 1
        em = str(case.get("entity_mode", "value"))
        bucket["entity_modes"][em] = bucket["entity_modes"].get(em, 0) + 1
        bucket["latency_wall_ms"].append(float((case.get("latencies_ms") or {}).get("case_wall", 0.0)))
    for mode, rows in baseline_rows.items():
        for row in rows:
            size = str(row["size"])
            bucket = by_size.setdefault(
                size,
                {
                    "n": 0, "copilot_correct": 0, "baseline": {m: 0 for m in baseline_mode_set},
                    "baseline_rows": {m: 0 for m in baseline_mode_set},
                    "initial_clue_correct": 0, "final_clue_correct": 0, "clue_total": 0,
                    "repair_hops": 0, "failure_taxonomy": {}, "entity_modes": {},
                    "latency_wall_ms": [],
                },
            )
            bucket["baseline"][mode] = bucket["baseline"].get(mode, 0) + int(row["correct"])
            bucket["baseline_rows"][mode] = bucket["baseline_rows"].get(mode, 0) + 1
    for bucket in by_size.values():
        bucket["copilot_accuracy"] = bucket["copilot_correct"] / max(1, bucket["n"])
        bucket["baseline_accuracy"] = {
            m: (
                bucket["baseline"].get(m, 0) / bucket["baseline_rows"][m]
                if bucket["baseline_rows"].get(m, 0) else None
            )
            for m in baseline_mode_set
        }
        bucket["initial_clue_accuracy"] = bucket["initial_clue_correct"] / max(1, bucket["clue_total"])
        bucket["final_clue_accuracy"] = bucket["final_clue_correct"] / max(1, bucket["clue_total"])
        bucket["mean_wall_ms"] = (
            sum(bucket["latency_wall_ms"]) / max(1, len(bucket["latency_wall_ms"]))
            if bucket["latency_wall_ms"] else 0.0
        )
        bucket.pop("latency_wall_ms", None)
        bucket["failure_taxonomy"] = dict(sorted(bucket["failure_taxonomy"].items()))

    # Official ZebraLogic complexity buckets by search-space size (N!)^M.
    complexity_sizes = {
        "Small": {"2x2", "2x3", "2x4", "2x5", "2x6", "3x2", "3x3", "4x2"},
        "Medium": {"3x4", "3x5", "3x6", "4x3", "4x4", "5x2", "6x2"},
        "Large": {"4x5", "5x3", "4x6", "5x4", "6x3"},
        "X-Large": {"5x5", "6x4", "5x6", "6x5", "6x6"},
    }
    size_to_complexity = {
        size: name
        for name, sizes in complexity_sizes.items()
        for size in sizes
    }
    by_complexity: Dict[str, Dict[str, Any]] = {}
    for case in per_case:
        name = size_to_complexity.get(str(case["size"]), "Other")
        bucket = by_complexity.setdefault(name, {
            "n": 0,
            "copilot_correct": 0,
            "initial_clue_correct": 0,
            "final_clue_correct": 0,
            "clue_total": 0,
            "repair_hops": 0,
            "failure_taxonomy": {},
            "latency_wall_ms": [],
        })
        bucket["n"] += 1
        bucket["copilot_correct"] += int(bool(case.get("correct")))
        pca = case.get("per_clue_accuracy") or {}
        bucket["initial_clue_correct"] += int(pca.get("initial_correct", 0))
        bucket["final_clue_correct"] += int(pca.get("final_correct", 0))
        bucket["clue_total"] += int(pca.get("initial_total", 0))
        bucket["repair_hops"] += int(case.get("repair_hops", 0))
        ft = str(case.get("failure_type") or "correct")
        bucket["failure_taxonomy"][ft] = bucket["failure_taxonomy"].get(ft, 0) + 1
        bucket["latency_wall_ms"].append(
            float((case.get("latencies_ms") or {}).get("case_wall", 0.0))
        )
    for name in ("Small", "Medium", "Large", "X-Large"):
        bucket = by_complexity.get(name)
        if bucket is None:
            continue
        bucket["copilot_accuracy"] = bucket["copilot_correct"] / max(1, bucket["n"])
        bucket["initial_clue_accuracy"] = (
            bucket["initial_clue_correct"] / max(1, bucket["clue_total"])
        )
        bucket["final_clue_accuracy"] = (
            bucket["final_clue_correct"] / max(1, bucket["clue_total"])
        )
        bucket["mean_wall_ms"] = (
            sum(bucket["latency_wall_ms"]) / max(1, len(bucket["latency_wall_ms"]))
        )
        bucket.pop("latency_wall_ms", None)
        bucket["failure_taxonomy"] = dict(sorted(bucket["failure_taxonomy"].items()))

    failure_counts: Dict[str, int] = {}
    non_solved: List[Dict[str, Any]] = []
    for case in per_case:
        key = case.get("failure_type") or "correct"
        failure_counts[key] = failure_counts.get(key, 0) + 1
        if not case.get("correct"):
            non_solved.append({
                "puzzle_id": case["puzzle_id"],
                "size": case["size"],
                "entity_mode": case.get("entity_mode"),
                "status": case.get("status"),
                "initial_status": case.get("initial_status"),
                "failure_type": case.get("failure_type"),
                "repair_hops": case.get("repair_hops", 0),
                "num_clues": case.get("num_clues"),
                "clues": int((case.get("per_clue_accuracy") or {}).get("final_correct", 0)),
                "clues_total": int((case.get("per_clue_accuracy") or {}).get("initial_total", 0)),
                "unsat_core_clues": case.get("unsat_core_clues", []),
                "diagnostic": case.get("diagnostic"),
            })

    latency_keys = (
        "prefill", "sensors", "arbitration", "backend", "tool", "decode",
        "dynamic_grammar", "repair", "case_wall",
    )
    latency_summary = {
        key: bm._summary([
            float((case.get("latencies_ms") or {}).get(key, 0.0)) for case in per_case
        ])
        for key in latency_keys
    }
    z3_summary = bm._summary([float(case.get("solve_ms", 0.0)) for case in per_case])
    z3_total_summary = bm._summary([
        float((case.get("latencies_ms") or {}).get("tool", 0.0)) for case in per_case
    ])

    # Repair outcomes / diversity.
    applied = 0
    unique_sigs = set()
    repeated_rejections = 0
    consecutive_dupes = 0
    temp_fallbacks = 0
    coverage_incomplete = 0
    repair_status_counts: Dict[str, int] = collections.Counter()
    initial_status_counts: Dict[str, int] = collections.Counter()
    final_status_counts: Dict[str, int] = collections.Counter()
    repair_hops_hist: Dict[str, int] = collections.Counter()
    for case in per_case:
        meta = case.get("translation_meta") or {}
        if meta.get("final_missing_cids") or meta.get("final_duplicate_cids"):
            coverage_incomplete += 1
        initial_status_counts[str(case.get("initial_status") or case.get("status"))] += 1
        final_status_counts[str(case.get("status"))] += 1
        hops = int(case.get("repair_hops", 0))
        repair_hops_hist[str(hops)] += 1
        last_sig: Optional[str] = None
        for entry in case.get("repair_history") or []:
            status = str(entry.get("status", "?"))
            repair_status_counts[status] += 1
            details = entry.get("per_clue_details") or []
            if details:
                n_rej = sum(1 for d in details if d.get("status") == "repeated_patch_rejected")
                repeated_rejections += n_rej
                if n_rej and not (entry.get("patch_constraints") or []):
                    last_sig = None
            elif status == "repeated_patch_rejected":
                repeated_rejections += 1
                last_sig = None
                continue
            if entry.get("fallback_temperature"):
                temp_fallbacks += 1
            patch = entry.get("patch_constraints") or []
            if not patch:
                continue
            sig = json.dumps(patch, sort_keys=True, separators=(",", ":"))
            applied += 1
            unique_sigs.add(sig)
            if last_sig == sig:
                consecutive_dupes += 1
            last_sig = sig
    repair_diversity = {
        "applied_patch_hops": applied,
        "unique_patch_signatures": len(unique_sigs),
        "repeated_patch_rejections": repeated_rejections,
        "consecutive_identical_applied_patches": consecutive_dupes,
        "temperature_fallbacks": temp_fallbacks,
        "coverage_incomplete_cases": coverage_incomplete,
    }
    repair_outcomes = {
        "initial_status_counts": dict(sorted(initial_status_counts.items())),
        "final_status_counts": dict(sorted(final_status_counts.items())),
        "repair_hop_histogram": dict(sorted(repair_hops_hist.items(), key=lambda kv: int(kv[0]))),
        "repair_history_status_counts": dict(sorted(repair_status_counts.items())),
        "cases_with_repair": sum(1 for c in per_case if int(c.get("repair_hops", 0)) > 0),
        "rescued_to_unique_sat": sum(
            1 for c in per_case
            if str(c.get("initial_status")) != "unique_sat" and str(c.get("status")) == "unique_sat"
        ),
        "solved_correct_after_repair": sum(
            1 for c in per_case
            if int(c.get("repair_hops", 0)) > 0 and bool(c.get("correct"))
        ),
    }

    tokens_per_clue = {
        "initial_mean_per_clue": sum(int(c.get("generated_tokens", 0)) for c in per_case) / max(1, total_clues),
        "total_mean_per_clue": sum(int(c.get("generated_tokens_total", 0)) for c in per_case) / max(1, total_clues),
        "per_puzzle_initial_mean": bm._summary([float(c.get("tokens_per_clue_mean", 0.0)) for c in per_case]),
        "per_puzzle_total_mean": bm._summary([float(c.get("total_tokens_per_clue_mean", 0.0)) for c in per_case]),
    }

    baseline_summary = {}
    for mode, rows in baseline_rows.items():
        correct_n = sum(1 for r in rows if r["correct"])
        baseline_summary[mode] = {
            "n": len(rows),
            "expected_n": len(puzzles),
            "coverage_fraction": len(rows) / max(1, len(puzzles)),
            "correct": correct_n,
            "accuracy": correct_n / max(1, len(rows)),
            "parse_failures": sum(1 for r in rows if not r["parse_ok"]),
            "score_normalization": "casefold_keys_values",
            "failure_counts": {
                k: sum(1 for r in rows if (r["failure_type"] or "correct") == k)
                for k in sorted({r["failure_type"] or "correct" for r in rows})
            },
            "latency_ms": {
                "prefill": bm._summary([r["latencies_ms"]["prefill"] for r in rows]),
                "decode": bm._summary([r["latencies_ms"]["decode"] for r in rows]),
            },
            "is_stratified_subset": (
                mode == "cot" and len(rows) < len(puzzles)
            ),
            "subset_rule": (
                "one deterministic puzzle per grid size (25)" if mode == "cot" and len(rows) == len(cot_strat) and len(rows) < len(puzzles)
                else ("all 100" if len(rows) == len(puzzles) else f"{len(rows)} puzzles")
            ),
            "cases": rows,
        }

    batch_calls_total = int(sum(
        int((case.get("per_clue_batching") or {}).get("batch_calls", 0))
        for case in per_case
    ))
    initial_calls_total = int(sum(
        int((case.get("per_clue_batching") or {}).get("initial_calls", 0))
        for case in per_case
    ))
    max_batch_total = int(max(
        [
            int((case.get("per_clue_batching") or {}).get("max_batch_size", 1))
            for case in per_case
        ]
        or [1]
    ))
    batched_puzzles = int(sum(
        1
        for case in per_case
        if int((case.get("per_clue_batching") or {}).get("batch_calls", 0)) > 0
    ))
    per_clue_batching = {
        "enabled": bool(batch_per_clue),
        "batched_puzzles": batched_puzzles,
        "batch_calls": batch_calls_total,
        "initial_clue_calls": initial_calls_total,
        "mean_batch_size": (
            initial_calls_total / max(1, batch_calls_total)
        ),
        "max_batch_size": max_batch_total,
    }
    repair_prompt_total = int(sum(
        int((case.get("repair_batching") or {}).get("prompt_decodes", 0))
        for case in per_case
    ))
    repair_batch_calls_total = int(sum(
        int((case.get("repair_batching") or {}).get("batch_calls", 0))
        for case in per_case
    ))
    repair_max_batch_total = int(max(
        [
            int((case.get("repair_batching") or {}).get("max_batch_size", 1))
            for case in per_case
        ]
        or [1]
    ))
    repair_batched_puzzles = int(sum(
        1
        for case in per_case
        if int((case.get("repair_batching") or {}).get("batch_calls", 0)) > 0
    ))
    repair_batching = {
        "enabled": bool(batch_per_clue),
        "batched_puzzles": repair_batched_puzzles,
        "cases_with_repair": int(sum(
            1 for case in per_case if int(case.get("repair_hops", 0)) > 0
        )),
        "prompt_decodes": repair_prompt_total,
        "batch_calls": repair_batch_calls_total,
        "mean_batch_size": (
            repair_prompt_total / max(1, repair_batch_calls_total)
        ),
        "max_batch_size": repair_max_batch_total,
    }
    translator_label = (
        "qwen_constrained_json_xgrammar_per_clue_unmerged_lora"
        if translator == "model" and lora_info.get("enabled")
        else ("qwen_constrained_json_xgrammar_per_clue_micro" if translator == "model" else "oracle_template_gold_ast")
    )
    if translator == "model" and batch_per_clue:
        translator_label += "_scatter_batch"
    grammar_precompile = {
        "precompiled": bool(base_precompile.get("ok", False)),
        "mode": "per_clue_dynamic_enum",
        "schema_version": translation.PER_CLUE_SCHEMA_VERSION,
        "base_schema": {
            k: base_precompile.get(k)
            for k in ("provider", "ok", "cached", "compile_ms", "precompile_ms", "total_ms", "vocab_size")
        },
        "schemas": list(grammar_entries),
    }
    report = {
        "schema": "onb.logic_copilot_benchmark.v1",
        "utc": datetime.now(timezone.utc).isoformat(),
        "model": model_name,
        "device": device,
        "no_think": bool(no_think),
        "translator": translator_label,
        "translation_mode": "per_clue" if translator == "model" else None,
        "per_clue_batching": per_clue_batching,
        "repair_batching": repair_batching,
        "model_translation": translator == "model",
        "unmerged_lora": dict(lora_info),
        "idle_drift": dict(idle_drift),
        "offline_surrogate_sensor": True,
        "qwen_model_backed": bool(model_name is not None),
        "sizes": [f"{n}x{c}" for n, c in zebralogic_bench.ALL_SIZES],
        "per_size": split_data.get("per_size", zebralogic_bench.PER_SIZE),
        "puzzle_count": len(puzzles),
        "eval_stats": split_data.get("stats", {}),
        "dataset": {
            "name": split_data.get("source_dataset"),
            "config": split_data.get("source_config"),
            "split": split_data.get("source_split"),
            "split_schema": split_data.get("schema"),
            "seed": split_data.get("seed"),
            "per_size": split_data.get("per_size"),
            "selection": split_data.get("selection"),
            "leakage": split_data.get("leakage"),
            "entity_modes": split_data.get("stats", {}).get("by_entity_mode", {}),
        },
        "model_load_ms": model_load_ms,
        "grammar_precompile": grammar_precompile,
        "copilot": {
            "n": len(per_case),
            "correct": sum(1 for c in per_case if c["correct"]),
            "accuracy": sum(1 for c in per_case if c["correct"]) / max(1, len(per_case)),
            "failure_taxonomy": dict(sorted(failure_counts.items())),
            "non_solved_puzzles": non_solved,
            "latency_ms": latency_summary,
            "z3_solve_ms": z3_summary,
            "z3_total_ms": z3_total_summary,
            "generated_tokens": bm._summary([float(c.get("generated_tokens_total", 0)) for c in per_case]),
            "initial_statuses": dict(sorted(initial_status_counts.items())),
            "repair_hops": {
                "total": sum(int(c.get("repair_hops", 0)) for c in per_case),
                "mean": sum(int(c.get("repair_hops", 0)) for c in per_case) / max(1, len(per_case)),
                "max": max([int(c.get("repair_hops", 0)) for c in per_case] or [0]),
                "cases_with_repair": sum(1 for c in per_case if int(c.get("repair_hops", 0)) > 0),
            },
            "repair_diversity": repair_diversity,
            "repair_outcomes": repair_outcomes,
            "per_clue_batching": per_clue_batching,
            "repair_batching": repair_batching,
            "per_clue_accuracy": per_clue_accuracy,
            "by_entity_mode": {k: by_entity_mode[k] for k in sorted(by_entity_mode)},
            "repair_clue_outcomes": repaired_outcomes,
            "missed_clue_examples": missing_clue_examples,
            "tokens_per_clue": tokens_per_clue,
            "translation_schema": translation.PER_CLUE_SCHEMA_VERSION if translator == "model" else None,
            "by_size": {k: by_size[k] for k in sorted(by_size)},
            "by_complexity_bucket": {
                k: by_complexity[k]
                for k in ("Small", "Medium", "Large", "X-Large")
                if k in by_complexity
            },
            "cases": per_case,
        },
        "baselines": baseline_summary,
        "idle_fpr": dict(idle_fpr) if idle_fpr else None,
        "run_info": {
            "elapsed_sec": elapsed_sec,
            "checkpoint_path": checkpoint_path,
            "wall_budget_seconds": float(max_loop_seconds),
            "batch_per_clue": bool(batch_per_clue),
            "cot_stratified_ids": sorted(cot_strat),
        },
    }
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split",
        default=str(HERE / "eval" / "zebralogic100_split.json"),
    )
    parser.add_argument("--model", default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", default=None)
    parser.add_argument("--translator", choices=["model", "oracle"], default="model")
    parser.add_argument("--lora-adapter", default="cartridge")
    parser.add_argument("--lora-adapter-name", default="logic_lora")
    parser.add_argument("--freeze-through", type=int, default=16)
    parser.add_argument("--baseline", default="direct,cot")
    parser.add_argument("--checkpoint", default="/tmp/logic_copilot_zebralogic100_checkpoint.jsonl")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--max-puzzles", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--baseline-max-new-tokens", type=int, default=384)
    parser.add_argument("--no-think", action="store_true")
    parser.add_argument("--batch-per-clue", dest="batch_per_clue", action="store_true", default=True)
    parser.add_argument("--no-batch-per-clue", dest="batch_per_clue", action="store_false")
    parser.add_argument("--max-loop-seconds", type=float, default=2760.0)
    parser.add_argument("--out-json", default=str(HERE / "eval" / "benchmark_zebralogic100_qwen2.5_1.5b_lora_modal.json"))
    parser.add_argument("--out-jsonl", default=str(HERE / "eval" / "benchmark_zebralogic100_qwen2.5_1.5b_lora_modal.cases.jsonl"))
    parser.add_argument("--out-md", default=None)
    args = parser.parse_args(argv)
    baseline_modes = [
        m.strip().lower() for m in str(args.baseline).split(",")
        if m.strip().lower() in ("direct", "cot")
    ]
    report = run_eval(
        split_path=args.split,
        model_name=args.model,
        device=args.device,
        dtype=args.dtype,
        translator=args.translator,
        lora_adapter=args.lora_adapter,
        adapter_name=args.lora_adapter_name,
        freeze_through=int(args.freeze_through),
        baseline_modes=baseline_modes,
        checkpoint_path=args.checkpoint,
        resume=not args.no_resume,
        max_puzzles=args.max_puzzles,
        max_new_tokens=args.max_new_tokens,
        baseline_max_new_tokens=args.baseline_max_new_tokens,
        no_think=bool(args.no_think),
        idle_checks=args.translator == "model",
        batch_per_clue=bool(args.batch_per_clue),
        max_loop_seconds=float(args.max_loop_seconds),
    )
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    out_jsonl = Path(args.out_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for case in report["copilot"]["cases"]:
            fh.write(json.dumps(case, separators=(",", ":")) + "\n")
    if args.out_md:
        Path(args.out_md).write_text(bm.render_markdown(report) + "\n", encoding="utf-8")
    cop = report["copilot"]
    print(json.dumps({
        "out_json": str(out_json),
        "out_jsonl": str(out_jsonl),
        "copilot_accuracy": cop["accuracy"],
        "correct": cop["correct"],
        "n": cop["n"],
        "failure_taxonomy": cop["failure_taxonomy"],
        "per_clue_initial": cop["per_clue_accuracy"]["initial"],
        "per_clue_final": cop["per_clue_accuracy"]["final"],
        "baselines": {k: {"n": v["n"], "accuracy": v["accuracy"]} for k, v in report["baselines"].items()},
        "idle_fpr": (report["idle_fpr"] or {}).get("false_fire_rate"),
        "idle_drift": (report["idle_drift"] or {}).get("max_loss_diff"),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
