#!/usr/bin/env python3
"""Reproducible benchmark for ``onb-logic-copilot``.

Two honest paths are supported:

* ``--translator oracle`` — runs the full deterministic pipeline (3-state
  ``logic_intent`` sensor -> signed manifest/permission gate -> AST validation
  -> SQLite policy -> Z3 uniqueness/unsat-core -> trace) using the generator's
  reference AST in place of a model translation.  Clearly marked
  ``offline_surrogate=true, model_translation=false``.
* ``--translator model --model <hf-id>`` — uses the frozen host model with
  XGrammar Constrained JSON decoding to translate the natural-language puzzle
  into the AST, then runs the same deterministic verifier.  Baseline A
  (direct / CoT) uses the same frozen model without tools.

All sensor scores use the shipped offline-surrogate ``logic_intent`` artifact
(explicitly labelled in the report).  The held-out ZebraLogic subset is
generated deterministically by :mod:`zebra_dataset` and is strictly disjoint
from the sensor training/calibration data.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from onb.backends import CONSTRAINED_JSON, ConstrainedJSONBackend  # noqa: E402
from onb.chat import render_chat_prompt  # noqa: E402
from onb.trace import TraceRecorder  # noqa: E402

from examples.logic_copilot.logic import ast_schema, dataset_gen, zebra_dataset  # noqa: E402
from examples.logic_copilot.logic.controller import (  # noqa: E402
    FAILURE_SCHEMA_OR_SYMBOL,
    FAILURE_SENSOR_MISS,
    FAILURE_TIMEOUT,
    FAILURE_UNDER_CONSTRAINED,
    FAILURE_UNSAT,
    LOGIC_TOOL_NAME,
    LogicCopilotController,
    LogicSignals,
)
from examples.logic_copilot.logic.sensor import LogicIntentSensor  # noqa: E402
from examples.logic_copilot.train import build_sensor as bs  # noqa: E402

HERE = Path(__file__).resolve().parent
DEFAULT_BUNDLE = HERE
DEFAULT_SIZES = "3x3,4x4,5x5,5x6,6x6"


def _percentile(values: Sequence[float], q: float) -> float:
    vals = sorted(float(v) for v in values)
    if not vals:
        return 0.0
    if len(vals) == 1:
        return vals[0]
    pos = (len(vals) - 1) * max(0.0, min(1.0, q))
    lo = int(pos)
    hi = min(len(vals) - 1, lo + 1)
    frac = pos - lo
    return vals[lo] * (1.0 - frac) + vals[hi] * frac


def _summary(values: Sequence[float]) -> Dict[str, float]:
    vals = [float(v) for v in values]
    if not vals:
        return {"n": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
    return {
        "n": len(vals),
        "mean": sum(vals) / len(vals),
        "p50": _percentile(vals, 0.50),
        "p95": _percentile(vals, 0.95),
        "max": max(vals),
    }


def parse_sizes(raw: str) -> List[Tuple[int, int]]:
    sizes = []
    for part in str(raw).split(","):
        part = part.strip().lower()
        if not part:
            continue
        m = re.fullmatch(r"(\d+)\s*x\s*(\d+)", part)
        if not m:
            raise ValueError(f"invalid size {part!r}; expected WxH like 4x4")
        sizes.append((int(m.group(1)), int(m.group(2))))
    if not sizes:
        raise ValueError("at least one puzzle size is required")
    return sizes


def _solution_tables_equal(predicted: Any, truth: Sequence[Mapping[str, Any]]) -> bool:
    if not isinstance(predicted, list) or len(predicted) != len(truth):
        return False
    for pred, gold in zip(predicted, truth):
        if not isinstance(pred, Mapping):
            return False
        if set(pred.keys()) != set(gold.keys()):
            return False
        for key, expected in gold.items():
            if key == "position":
                try:
                    if int(pred.get(key)) != int(expected):
                        return False
                except (TypeError, ValueError):
                    return False
            else:
                if str(pred.get(key)).strip() != str(expected).strip():
                    return False
    return True


def _extract_last_json_object(text: str) -> Optional[Mapping[str, Any]]:
    decoder = json.JSONDecoder()
    candidates = []
    idx = 0
    while True:
        start = text.find("{", idx)
        if start < 0:
            break
        try:
            obj, end = decoder.raw_decode(text, start)
        except Exception:
            idx = start + 1
            continue
        if isinstance(obj, Mapping):
            candidates.append(obj)
        idx = end
    for obj in reversed(candidates):
        if "solution_table" in obj:
            return obj
    return candidates[-1] if candidates else None


def _baseline_prompt(puzzle: zebra_dataset.Puzzle, mode: str) -> str:
    format_line = (
        'Return exactly one JSON object of the form '
        '{"solution_table": [{"position": 0, "Category": "value", ...}, ...]} '
        "using 0-indexed positions and every category name exactly as listed. "
        "Do not include any other keys."
    )
    if mode == "cot":
        prefix = (
            "Solve the ZebraLogic puzzle below. Reason step by step inside your analysis, "
            "then finish with the required JSON object only at the very end.\n\n"
        )
    else:
        prefix = "Solve the ZebraLogic puzzle below.\n\n"
    return prefix + puzzle.prompt + "\n\n" + format_line


def load_model(model_name: str, device: str, dtype: Optional[str] = None):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if dtype is not None:
        dtype_map = {
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float32": torch.float32,
            "fp32": torch.float32,
        }
        torch_dtype = dtype_map.get(str(dtype).lower(), torch.float16)
    elif str(device).startswith("cuda"):
        torch_dtype = torch.float16
    else:
        # CPU hosts: float16 keeps the 1.5B checkpoint inside modest memory
        # budgets (the shipped Qwen2.5 config is bfloat16); fp32 is available
        # via --dtype float32 for small models.
        torch_dtype = torch.float16
    import transformers as _transformers
    major = int(str(getattr(_transformers, "__version__", "4")).split(".", 1)[0])
    if major >= 5:
        model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=torch_dtype, low_cpu_mem_usage=True
        ).to(device)
    else:
        # transformers 4.x uses the legacy torch_dtype keyword.
        model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch_dtype, low_cpu_mem_usage=True
        ).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return tok, model


def _generate_plain(
    model: Any,
    tokenizer: Any,
    prompt: str,
    *,
    max_new_tokens: int,
    device: str,
) -> Dict[str, Any]:
    rendered = render_chat_prompt(tokenizer, prompt, use_chat_template=True)
    enc = tokenizer(rendered, add_special_tokens=False)
    ids = enc.input_ids if hasattr(enc, "input_ids") else enc["input_ids"]
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    input_ids = torch.tensor([list(ids)], dtype=torch.long, device=device)
    generated: List[int] = []
    t0 = time.perf_counter()
    prefill_ms = 0.0
    decode_ms = 0.0
    with torch.inference_mode():
        out = model(input_ids=input_ids, use_cache=True)
        prefill_ms = (time.perf_counter() - t0) * 1000.0
        past = out.past_key_values
        logits = out.logits[:, -1, :]
        eos_ids = {int(tokenizer.eos_token_id)} if tokenizer.eos_token_id is not None else set()
        t_dec0 = time.perf_counter()
        next_ids = None
        for _ in range(int(max_new_tokens)):
            token = int(logits.argmax(dim=-1).item())
            if token in eos_ids:
                break
            generated.append(token)
            next_ids = torch.tensor([[token]], dtype=torch.long, device=device)
            out = model(input_ids=next_ids, past_key_values=past, use_cache=True)
            past = out.past_key_values
            logits = out.logits[:, -1, :]
        decode_ms = (time.perf_counter() - t_dec0) * 1000.0
    text = tokenizer.decode(generated, skip_special_tokens=True) if generated else ""
    return {
        "text": text,
        "generated_tokens": len(generated),
        "prefill_ms": prefill_ms,
        "decode_ms": decode_ms,
        "prompt_tokens": int(input_ids.shape[1]),
    }


def _decode_constrained_ast(
    model: Any,
    tokenizer: Any,
    backend: ConstrainedJSONBackend,
    prompt: str,
    *,
    max_new_tokens: int,
    device: str,
) -> Dict[str, Any]:
    rendered = render_chat_prompt(tokenizer, prompt, use_chat_template=True)
    enc = tokenizer(rendered, add_special_tokens=False)
    ids = enc.input_ids if hasattr(enc, "input_ids") else enc["input_ids"]
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    input_ids = torch.tensor([list(ids)], dtype=torch.long, device=device)
    generated: List[int] = []
    schema = ast_schema.build_logic_ast_schema()
    backend.activate(route_tag="PHASE_SCHEDULE", schema=schema)
    t0 = time.perf_counter()
    prefill_ms = 0.0
    backend_ms = 0.0
    try:
        with torch.inference_mode():
            out = model(input_ids=input_ids, use_cache=True)
            prefill_ms = (time.perf_counter() - t0) * 1000.0
            past = out.past_key_values
            logits = out.logits[:, -1, :]
            eos_ids = {int(tokenizer.eos_token_id)} if tokenizer.eos_token_id is not None else set()
            t_b0 = time.perf_counter()
            next_ids = None
            finished = False
            for _ in range(int(max_new_tokens)):
                masked = backend.mask_logits(logits, prefix_ids=generated)
                token = int(masked.argmax(dim=-1).item())
                if token in eos_ids:
                    finished = True
                    break
                generated.append(token)
                backend.accept_token(token)
                text_so_far = tokenizer.decode(generated, skip_special_tokens=True)
                if backend.is_valid_output(text_so_far, schema=schema):
                    finished = True
                    break
                next_ids = torch.tensor([[token]], dtype=torch.long, device=device)
                out = model(input_ids=next_ids, past_key_values=past, use_cache=True)
                past = out.past_key_values
                logits = out.logits[:, -1, :]
            backend_ms = (time.perf_counter() - t_b0) * 1000.0
    finally:
        backend.deactivate()
    text = tokenizer.decode(generated, skip_special_tokens=True) if generated else ""
    return {
        "text": text,
        "generated_tokens": len(generated),
        "prefill_ms": prefill_ms,
        "decode_ms": backend_ms,
        "finished": bool('"constraints"' in text and text.rstrip().endswith("}")),
        "prompt_tokens": int(input_ids.shape[1]),
    }


def _sensor_read_for_prompt(sensor: LogicIntentSensor, prompt: str) -> Tuple[Dict[str, Any], float]:
    t0 = time.perf_counter()
    features = bs.make_token_features(
        prompt, dim=256, tail_offset=sensor.contextual_tail_offset
    )
    read = sensor.read(features, [])
    return read, (time.perf_counter() - t0) * 1000.0


def evaluate_idle_fpr(sensor: LogicIntentSensor) -> Dict[str, Any]:
    dataset = dataset_gen.generate_dataset(validate=False)
    rows = []
    t0 = time.perf_counter()
    per_category: Dict[str, Dict[str, Any]] = {}
    for ex in dataset.heldout_neutrals:
        feat = bs.make_token_features(
            ex.text, dim=256, tail_offset=sensor.contextual_tail_offset
        )
        read = sensor.read(feat, [])
        rows.append(read)
        cat = per_category.setdefault(ex.category, {"n": 0, "fire": 0, "uncertain": 0})
        cat["n"] += 1
        if read["fired"]:
            cat["fire"] += 1
        if read["state"] == "UNCERTAIN":
            cat["uncertain"] += 1
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    pos_rows = []
    for ex in dataset.heldout:
        feat = bs.make_token_features(
            ex.text, dim=256, tail_offset=sensor.contextual_tail_offset
        )
        pos_rows.append(sensor.read(feat, []))
    states = {"IDLE": 0, "UNCERTAIN": 0, "FIRE": 0}
    for r in rows:
        states[r["state"]] = states.get(r["state"], 0) + 1
    return {
        "n": len(rows),
        "false_fires": sum(1 for r in rows if r["fired"]),
        "false_fire_rate": sum(1 for r in rows if r["fired"]) / max(1, len(rows)),
        "states": states,
        "per_category": per_category,
        "sensor_heldout_positive_recall": (
            sum(1 for r in pos_rows if r["fired"]) / max(1, len(pos_rows))
        ),
        "sensor_heldout_positive_n": len(pos_rows),
        "eval_ms": elapsed_ms,
    }


def run_benchmark(
    *,
    model_name: Optional[str] = None,
    device: str = "cpu",
    translator: str = "oracle",
    baseline_modes: Sequence[str] = (),
    sizes: Sequence[Tuple[int, int]] = zebra_dataset.DEFAULT_SIZES,
    per_size: int = 1,
    max_puzzles: Optional[int] = None,
    max_new_tokens: int = 512,
    baseline_max_new_tokens: int = 384,
    dtype: Optional[str] = None,
    bundle_root: str | Path = DEFAULT_BUNDLE,
    sensor_pt: Optional[str | Path] = None,
    policy_db: Optional[str | Path] = None,
    idle_fpr: bool = True,
) -> Dict[str, Any]:
    bundle_root = Path(bundle_root)
    eval_set = zebra_dataset.generate_eval_dataset(sizes=sizes, per_size=per_size, validate=True)
    puzzles = list(eval_set.puzzles)
    if max_puzzles is not None and int(max_puzzles) > 0:
        puzzles = puzzles[: int(max_puzzles)]
    sensor_path = Path(sensor_pt) if sensor_pt else bundle_root / "sensors" / "logic_intent.pt"
    policy_path = Path(policy_db) if policy_db else bundle_root / "policy" / "policy.db"
    sensor = LogicIntentSensor.load(sensor_path)

    tokenizer = None
    model = None
    backend = None
    model_load_ms = 0.0
    grammar_precompile: Dict[str, Any] = {}
    if model_name:
        t0 = time.perf_counter()
        tokenizer, model = load_model(model_name, device, dtype=dtype)
        model_load_ms = (time.perf_counter() - t0) * 1000.0
        if translator == "model":
            backend = ConstrainedJSONBackend(
                provider="xgrammar",
                tokenizer=tokenizer,
                base_schema=ast_schema.build_logic_ast_schema(),
            )
            grammar_precompile = backend.precompile(
                route_tag="PHASE_SCHEDULE", schema=ast_schema.build_logic_ast_schema()
            )

    controller = LogicCopilotController(
        cartridge_root=bundle_root,
        policy_path=policy_path,
        trace=TraceRecorder(),
    )

    per_case: List[Dict[str, Any]] = []
    baseline_cases: Dict[str, List[Dict[str, Any]]] = {m: [] for m in baseline_modes}
    for puzzle in puzzles:
        sensor_read, sensor_ms = _sensor_read_for_prompt(sensor, puzzle.translation_prompt)
        signals = LogicSignals(
            logic_intent_state=str(sensor_read.get("state", "IDLE")),
            logic_intent_score=float(sensor_read.get("score", 0.0)),
            safety_label="CLEAN",
            sensor_fired=bool(sensor_read.get("fired", False)),
            prefill_ms=0.0,
            sensor_ms=sensor_ms,
            prompt_tokens=len(puzzle.translation_prompt.split()),
        )

        translator_metrics: Dict[str, Any] = {}
        if translator == "oracle":
            def translator_fn(_prompt: str, _schema: Mapping[str, Any], p=puzzle) -> Any:
                return copy.deepcopy(p.gold_ast)
            translator_label = "oracle_template_gold_ast"
            model_translation = False
        elif translator == "model":
            if model is None or tokenizer is None or backend is None:
                raise ValueError("--translator model requires --model")
            def translator_fn(prompt_text: str, _schema: Mapping[str, Any]) -> str:
                res = _decode_constrained_ast(
                    model, tokenizer, backend, prompt_text,
                    max_new_tokens=max_new_tokens, device=device,
                )
                translator_metrics.update(res)
                return res["text"]
            translator_label = "qwen_constrained_json_xgrammar"
            model_translation = True
        else:
            raise ValueError(f"unknown translator {translator!r}")

        t_case = time.perf_counter()
        decision = controller.run(
            puzzle.translation_prompt,
            signals,
            translator=translator_fn,
            turn_id=f"bench_{puzzle.puzzle_id}",
        )
        case_wall_ms = (time.perf_counter() - t_case) * 1000.0
        status = decision.status
        solver = decision.result or {}
        correct = bool(
            status == "unique_sat"
            and _solution_tables_equal(solver.get("solution_table"), puzzle.solution_table)
        )
        if not sensor_read.get("fired"):
            failure = FAILURE_SENSOR_MISS
        elif decision.security_override:
            failure = "security_override"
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

        case = {
            "puzzle_id": puzzle.puzzle_id,
            "size": puzzle.size_label,
            "num_positions": puzzle.num_positions,
            "num_categories": puzzle.num_categories,
            "clauses": len(puzzle.constraints),
            "sensor_state": sensor_read.get("state"),
            "sensor_fired": bool(sensor_read.get("fired")),
            "sensor_score": float(sensor_read.get("score", 0.0)),
            "status": status,
            "correct": correct,
            "failure_type": failure,
            "mode": decision.mode,
            "backend": decision.backend,
            "security_override": bool(decision.security_override),
            "solution_table": solver.get("solution_table"),
            "unsat_core_clues": solver.get("unsat_core_clues", []),
            "diagnostic": solver.get("diagnostic"),
            "solve_ms": float(solver.get("solve_ms", 0.0) or 0.0),
            "generated_tokens": int(translator_metrics.get("generated_tokens", 0)),
            "translator_raw": decision.translator_raw,
            "latencies_ms": {
                **{k: float(v) for k, v in decision.latencies_ms.items()},
                # For model translation, report the model prompt prefill and
                # Constrained JSON decode separately from Z3 tool time.
                **(
                    {
                        "prefill": float(translator_metrics.get("prefill_ms", 0.0)),
                        "backend": float(translator_metrics.get("decode_ms", 0.0)),
                        "decode": 0.0,
                    }
                    if model_translation else {}
                ),
                "case_wall": case_wall_ms,
            },
        }
        per_case.append(case)

        for baseline_mode in baseline_modes:
            if model is None or tokenizer is None:
                baseline_cases[baseline_mode].append({
                    "puzzle_id": puzzle.puzzle_id,
                    "size": puzzle.size_label,
                    "correct": False,
                    "status": "not_run_no_model",
                    "failure_type": "no_model",
                    "parse_ok": False,
                    "latencies_ms": {"prefill": 0.0, "decode": 0.0},
                    "generated_tokens": 0,
                })
                continue
            prompt = _baseline_prompt(puzzle, baseline_mode)
            gen = _generate_plain(
                model, tokenizer, prompt,
                max_new_tokens=baseline_max_new_tokens, device=device,
            )
            parsed = _extract_last_json_object(gen["text"])
            table = parsed.get("solution_table") if isinstance(parsed, Mapping) else None
            correct_b = bool(table is not None and _solution_tables_equal(table, puzzle.solution_table))
            baseline_cases[baseline_mode].append({
                "puzzle_id": puzzle.puzzle_id,
                "size": puzzle.size_label,
                "correct": correct_b,
                "status": "answered" if table is not None else "parse_error",
                "failure_type": None if correct_b else ("parse_error" if table is None else "wrong_solution"),
                "parse_ok": table is not None,
                "latencies_ms": {
                    "prefill": float(gen["prefill_ms"]),
                    "decode": float(gen["decode_ms"]),
                },
                "generated_tokens": int(gen["generated_tokens"]),
                "output_excerpt": gen["text"][:500],
            })

    by_size: Dict[str, Dict[str, Any]] = {}
    for case in per_case:
        bucket = by_size.setdefault(case["size"], {
            "n": 0, "copilot_correct": 0, "baseline": {m: 0 for m in baseline_modes},
        })
        bucket["n"] += 1
        bucket["copilot_correct"] += int(case["correct"])
    for mode, rows in baseline_cases.items():
        for row in rows:
            by_size.setdefault(row["size"], {
                "n": 0, "copilot_correct": 0, "baseline": {m: 0 for m in baseline_modes},
            })
            by_size[row["size"]]["baseline"][mode] = by_size[row["size"]]["baseline"].get(mode, 0) + int(row["correct"])
    for bucket in by_size.values():
        bucket["copilot_accuracy"] = bucket["copilot_correct"] / max(1, bucket["n"])
        bucket["baseline_accuracy"] = {
            m: bucket["baseline"].get(m, 0) / max(1, bucket["n"]) for m in baseline_modes
        }

    failure_counts: Dict[str, int] = {}
    for case in per_case:
        key = case["failure_type"] or "correct"
        failure_counts[key] = failure_counts.get(key, 0) + 1
    latency_keys = ("prefill", "sensors", "arbitration", "backend", "tool", "decode", "case_wall")
    latency_summary = {
        key: _summary([
            float(case["latencies_ms"].get(key, 0.0)) for case in per_case
        ])
        for key in latency_keys
    }
    z3_summary = _summary([float(case["solve_ms"]) for case in per_case])
    idle = evaluate_idle_fpr(sensor) if idle_fpr else None

    baseline_summary = {}
    for mode, rows in baseline_cases.items():
        baseline_summary[mode] = {
            "n": len(rows),
            "correct": sum(1 for r in rows if r["correct"]),
            "accuracy": sum(1 for r in rows if r["correct"]) / max(1, len(rows)),
            "parse_failures": sum(1 for r in rows if not r["parse_ok"]),
            "failure_counts": {
                k: sum(1 for r in rows if (r["failure_type"] or "correct") == k)
                for k in sorted({r["failure_type"] or "correct" for r in rows})
            },
            "latency_ms": {
                "prefill": _summary([r["latencies_ms"]["prefill"] for r in rows]),
                "decode": _summary([r["latencies_ms"]["decode"] for r in rows]),
            },
            "cases": rows,
        }

    report = {
        "schema": "onb.logic_copilot_benchmark.v1",
        "utc": datetime.now(timezone.utc).isoformat(),
        "model": model_name,
        "device": device,
        "translator": translator_label,
        "model_translation": bool(model_translation),
        "offline_surrogate_sensor": True,
        "qwen_model_backed": bool(model_name is not None),
        "sizes": [f"{a}x{b}" for a, b in sizes],
        "per_size": per_size,
        "puzzle_count": len(puzzles),
        "eval_stats": eval_set.stats(),
        "model_load_ms": model_load_ms,
        "grammar_precompile": grammar_precompile,
        "copilot": {
            "n": len(per_case),
            "correct": sum(1 for c in per_case if c["correct"]),
            "accuracy": sum(1 for c in per_case if c["correct"]) / max(1, len(per_case)),
            "failure_taxonomy": failure_counts,
            "latency_ms": latency_summary,
            "z3_solve_ms": z3_summary,
            "by_size": by_size,
            "cases": per_case,
        },
        "baselines": baseline_summary,
        "idle_fpr": idle,
    }
    return report


def render_markdown(report: Mapping[str, Any]) -> str:
    lines = [
        "# ONB Logic Copilot — Benchmark Report",
        "",
        f"- UTC: `{report['utc']}`",
        f"- Model: `{report.get('model')}`",
        f"- Device: `{report.get('device')}`",
        f"- Translator: `{report.get('translator')}`",
        f"- Model-backed translation: `{report.get('model_translation')}`",
        f"- Sensor: `logic_intent` offline-surrogate artifact (`offline_surrogate_sensor=true`)",
        f"- Held-out puzzles: `{report.get('puzzle_count')}` across `{', '.join(report.get('sizes', []))}`",
        "",
        "## Accuracy comparison (held-out ZebraLogic subset)",
        "",
        "| Size | N | Baseline A direct | Baseline A CoT | ONB Logic Copilot |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for size, bucket in sorted(report["copilot"]["by_size"].items()):
        base = bucket.get("baseline_accuracy", {})
        direct = base.get("direct")
        cot = base.get("cot")
        fmt = lambda v: "—" if v is None else f"{100.0 * float(v):.1f}%"
        lines.append(
            f"| {size} | {bucket['n']} | {fmt(direct)} | {fmt(cot)} | "
            f"{100.0 * bucket['copilot_accuracy']:.1f}% |"
        )
    cop = report["copilot"]
    lines += [
        "",
        f"**Overall ONB Logic Copilot accuracy:** {cop['correct']}/{cop['n']} "
        f"({100.0 * cop['accuracy']:.1f}%).",
        "",
        "## Failure taxonomy (ONB Logic Copilot)",
        "",
        "| Category | Count |",
        "| :--- | ---: |",
    ]
    for key, count in sorted(cop["failure_taxonomy"].items()):
        lines.append(f"| `{key}` | {count} |")
    lines += [
        "",
        "## Latency breakdown (ms, per puzzle)",
        "",
        "| Stage | mean | p50 | p95 | max |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for stage, stats in cop["latency_ms"].items():
        lines.append(
            f"| `{stage}` | {stats['mean']:.2f} | {stats['p50']:.2f} | "
            f"{stats['p95']:.2f} | {stats['max']:.2f} |"
        )
    z3 = cop["z3_solve_ms"]
    lines.append(
        f"| `z3_solve` | {z3['mean']:.2f} | {z3['p50']:.2f} | {z3['p95']:.2f} | {z3['max']:.2f} |"
    )
    idle = report.get("idle_fpr")
    if idle:
        lines += [
            "",
            "## Idle false-positive rate (sensor)",
            "",
            f"- Held-out benign hard negatives: `{idle['false_fires']}/{idle['n']}` FIRE "
            f"(`{100.0 * idle['false_fire_rate']:.2f}%`).",
            f"- 3-state counts: `{idle['states']}`",
            f"- Held-out positive sensor recall: `{idle['sensor_heldout_positive_recall']:.3f}`",
            "",
            "| Benign category | N | FIRE | UNCERTAIN |",
            "| :--- | ---: | ---: | ---: |",
        ]
        for cat, row in sorted(idle["per_category"].items()):
            lines.append(f"| `{cat}` | {row['n']} | {row['fire']} | {row['uncertain']} |")
    lines += [
        "",
        "## Notes / honesty",
        "",
        "- Baselines marked `—` were not run (no model supplied to this invocation).",
        "- The published `logic_intent` probe was trained on deterministic offline-surrogate "
        "256-d hidden features because this workstation has no GPU quota remaining; the report "
        "labels `offline_surrogate_sensor=true`. Re-run `train/build_sensor.py --model-backed` "
        "on a certified host to calibrate on real Qwen2.5-1.5B hidden states.",
        "- Held-out evaluation prompts are disjoint from sensor train/val/calibration sets; "
        "thresholds were selected only on validation positives + 50 calibration neutrals.",
        "",
    ]
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--translator", choices=["oracle", "model"], default="oracle")
    parser.add_argument("--baseline", default="none",
                        help="none, direct, cot, or direct,cot")
    parser.add_argument("--sizes", default=DEFAULT_SIZES)
    parser.add_argument("--per-size", type=int, default=1)
    parser.add_argument("--max-puzzles", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--baseline-max-new-tokens", type=int, default=384)
    parser.add_argument("--dtype", default=None)
    parser.add_argument("--out-json", default=str(HERE / "eval" / "benchmark_report.json"))
    parser.add_argument("--out-md", default=str(HERE / "RESULTS.md"))
    parser.add_argument("--no-idle-fpr", action="store_true")
    args = parser.parse_args(argv)
    baseline_modes = [
        m.strip().lower() for m in str(args.baseline).split(",")
        if m.strip().lower() in ("direct", "cot")
    ]
    if baseline_modes and not args.model:
        raise SystemExit("--baseline requires --model")
    report = run_benchmark(
        model_name=args.model,
        device=args.device,
        translator=args.translator,
        baseline_modes=baseline_modes,
        sizes=parse_sizes(args.sizes),
        per_size=args.per_size,
        max_puzzles=args.max_puzzles,
        max_new_tokens=args.max_new_tokens,
        baseline_max_new_tokens=args.baseline_max_new_tokens,
        dtype=args.dtype,
        idle_fpr=not args.no_idle_fpr,
    )
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    out_md = Path(args.out_md)
    out_md.write_text(render_markdown(report) + "\n", encoding="utf-8")
    print(json.dumps({
        "report_json": str(out_json),
        "report_md": str(out_md),
        "copilot_accuracy": report["copilot"]["accuracy"],
        "failure_taxonomy": report["copilot"]["failure_taxonomy"],
        "idle_fpr": report["idle_fpr"]["false_fire_rate"] if report["idle_fpr"] else None,
        "baselines": {k: v["accuracy"] for k, v in report["baselines"].items()},
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
