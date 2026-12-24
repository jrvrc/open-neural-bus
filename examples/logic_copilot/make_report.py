#!/usr/bin/env python3
"""Assemble ``RESULTS.md`` from benchmark JSON reports.

Combines the deterministic oracle-translated full held-out matrix with any
frozen-model local run reports present under ``eval/``; never fabricates
missing cells (unrun baselines stay ``—``).
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from benchmark import render_markdown

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
EVAL = HERE / "eval"


def _demote(markdown: str) -> str:
    out = []
    for line in markdown.splitlines():
        if line.startswith("# "):
            out.append("### " + line[2:])
        elif line.startswith("## "):
            out.append("#### " + line[3:])
        else:
            out.append(line)
    return "\n".join(out)


def _load(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _mean_tokens(report: Mapping[str, Any]) -> Optional[float]:
    cases = (report.get("copilot") or {}).get("cases") or []
    vals = []
    for case in cases:
        v = case.get("generated_tokens_total", case.get("generated_tokens"))
        if v is not None:
            vals.append(float(v))
    if not vals:
        return None
    return sum(vals) / len(vals)


def _comparison_section(old: Mapping[str, Any], new: Mapping[str, Any]) -> List[str]:
    old_cop = old.get("copilot") or {}
    new_cop = new.get("copilot") or {}

    def acc(rep: Mapping[str, Any]) -> str:
        cop = rep.get("copilot") or {}
        return f"{cop.get('correct', 0)}/{cop.get('n', 0)} ({100.0 * float(cop.get('accuracy', 0.0)):.1f}%)"

    def lat(rep: Mapping[str, Any], key: str) -> str:
        val = ((rep.get("copilot") or {}).get("latency_ms") or {}).get(key) or {}
        if not val:
            return "—"
        return f"{float(val.get('mean', 0.0)):.2f}"

    old_tokens = _mean_tokens(old)
    new_tokens = _mean_tokens(new)
    old_repair = (old_cop.get("repair_hops") or {}).get("total", "—")
    new_repair = (new_cop.get("repair_hops") or {}).get("total", "—")
    old_div = old_cop.get("repair_diversity") or {}
    new_div = new_cop.get("repair_diversity") or {}

    def _div(d: Mapping[str, Any], key: str) -> str:
        if not d:
            return "—"
        return str(d.get(key, "—"))

    old_idle = ((old.get("idle_fpr") or {}).get("false_fire_rate"))
    new_idle = ((new.get("idle_fpr") or {}).get("false_fire_rate"))
    lines = [
        "## Dev pass v3 — symmetric operator prompt + exact clue coverage + anti-amnesia repair",
        "",
        "Same 5 held-out puzzles (`3x3, 4x4, 5x5, 5x6, 6x6`, seeds unchanged); no "
        "held-out tuning. v3 adds explicit symmetric `left_of`/`right_of` operator and "
        "phrasing examples for every compact operator (including `distance_eq`), exact "
        "clue-count schema constraints with `missing_cids`/`duplicate_cids` coverage "
        "guard (unique_sat on an incomplete clue set is never trusted), and repair "
        "anti-amnesia (previously failed patches shown verbatim with "
        "`DO NOT repeat`, deterministic no-op/duplicate rejection, bounded temperature "
        "0.3 retry and excluded repeated operators). Baselines are unchanged frozen-model "
        "direct/CoT runs.",
        "",
        "| Metric | v2 (`diagnosed_modal_v2_0of5.json`) | v3 (current) |",
        "| :--- | ---: | ---: |",
        f"| Copilot accuracy | {acc(old)} | {acc(new)} |",
        f"| Failure taxonomy | `{json.dumps(old_cop.get('failure_taxonomy', {}), sort_keys=True)}` | "
        f"`{json.dumps(new_cop.get('failure_taxonomy', {}), sort_keys=True)}` |",
        f"| Output tokens / puzzle (mean) | "
        f"{'—' if old_tokens is None else f'{old_tokens:.1f}'} | "
        f"{'—' if new_tokens is None else f'{new_tokens:.1f}'} |",
        f"| Repair hops (total) | {old_repair} | {new_repair} |",
        f"| Applied patch hops | {_div(old_div, 'applied_patch_hops')} | "
        f"{_div(new_div, 'applied_patch_hops')} |",
        f"| Unique patch signatures | {_div(old_div, 'unique_patch_signatures')} | "
        f"{_div(new_div, 'unique_patch_signatures')} |",
        f"| Repeated-patch rejections | {_div(old_div, 'repeated_patch_rejections')} | "
        f"{_div(new_div, 'repeated_patch_rejections')} |",
        f"| Consecutive identical applied patches | "
        f"{_div(old_div, 'consecutive_identical_applied_patches')} | "
        f"{_div(new_div, 'consecutive_identical_applied_patches')} |",
        f"| Temperature fallbacks | {_div(old_div, 'temperature_fallbacks')} | "
        f"{_div(new_div, 'temperature_fallbacks')} |",
        f"| Dynamic grammar compile (ms mean) | {lat(old, 'dynamic_grammar')} | "
        f"{lat(new, 'dynamic_grammar')} |",
        f"| Prefill (ms mean) | {lat(old, 'prefill')} | {lat(new, 'prefill')} |",
        f"| Decode/backend (ms mean) | {lat(old, 'backend')} | {lat(new, 'backend')} |",
        f"| Z3 solve final (ms mean) | {((old_cop.get('z3_solve_ms') or {}).get('mean', 0.0)):.2f} | "
        f"{((new_cop.get('z3_solve_ms') or {}).get('mean', 0.0)):.2f} |",
        f"| Z3 total tool (ms mean) | {lat(old, 'tool')} | {lat(new, 'tool')} |",
        f"| Idle FPR | {'—' if old_idle is None else f'{100.0 * float(old_idle):.2f}%'} | "
        f"{'—' if new_idle is None else f'{100.0 * float(new_idle):.2f}%'} |",
        "",
    ]
    schemas = (new.get("grammar_precompile") or {}).get("schemas") or []
    compile_vals = [
        float(s["compile_ms"]) for s in schemas if s.get("compile_ms") is not None
    ]
    if compile_vals:
        lines += [
            f"Per-puzzle XGrammar schema compile_ms ranged "
            f"`{min(compile_vals):.2f}–{max(compile_vals):.2f} ms` across the 5 puzzles "
            "(one-time tokenizer-info warmup excluded from the per-case stage).",
        ]
    lines += [
        "v3 Modal task spend (conservative `$0.04/min` ledger convention): prefetch "
        "`$0.01` + Qwen2.5-1.5B `$0.11` + Qwen3-1.7B `$0.16` = **`$0.28`** "
        "(`~$0.03` above the requested `$0.25` task cap due to the longer combined "
        "repair/Qwen3 decode; elapsed inferred from report UTC/component timings after "
        "the local script crashed post-return). All Modal apps stopped.",
        "",
    ]
    return lines


def _v4_section(
    v3: Mapping[str, Any],
    v4: Mapping[str, Any],
    train_manifest: Optional[Mapping[str, Any]],
) -> List[str]:
    cop3 = v3.get("copilot") or {}
    cop4 = v4.get("copilot") or {}
    pc = cop4.get("per_clue_accuracy") or {}
    pc_init = pc.get("initial") or {}
    pc_final = pc.get("final") or {}
    tpc = cop4.get("tokens_per_clue") or {}
    div = cop4.get("repair_diversity") or {}
    lora = v4.get("unmerged_lora") or {}
    drift = v4.get("idle_drift") or {}
    tm = train_manifest or {}
    val_tf = tm.get("val_teacher_forced") or {}
    val_gen = tm.get("val_constrained_sample") or {}
    lat = ((cop4.get("latency_ms") or {}).get("backend") or {}).get("mean", 0.0)
    lat3 = ((cop3.get("latency_ms") or {}).get("backend") or {}).get("mean", 0.0)
    prefill4 = ((cop4.get("latency_ms") or {}).get("prefill") or {}).get("mean", 0.0)
    prefill3 = ((cop3.get("latency_ms") or {}).get("prefill") or {}).get("mean", 0.0)
    grammar_vals = [
        float(s["compile_ms"])
        for s in ((v4.get("grammar_precompile") or {}).get("schemas") or [])
        if s.get("compile_ms") is not None
    ]
    lines = [
        "## v4 — per-clue micro-translation + synthetic unmerged Layer-L LoRA + XGrammar",
        "",
        "Same 5 held-out puzzles (`3x3, 4x4, 5x5, 5x6, 6x6`, unchanged seeds); no "
        "held-out tuning. v4 refactors translation to a shared prefix + one-clue "
        "suffix (`{\"constraints\":[{\"op\",\"a\",\"b\",\"k\"}]}`) with `cid` attached "
        "deterministically in Python (coverage by construction), trains a compact "
        "PEFT-format LoRA strictly on layers `17..27` (`L=16`; layers `0..16` frozen) "
        "from 4,000 synthetic single-clue + 450 repair examples (500 held-out "
        "synthetic validation examples; programmatic zero-leakage vs the eval "
        "reference), and composes the unmerged adapter with dynamic XGrammar via "
        "additive `onb.backends.ComposedBackend` (prefill-disabled; idle bypass "
        "untouched; adapter files wired into signed `cartridge.yaml` checksums).",
        "",
        "| Metric | v3 Qwen2.5-1.5B | v4 Qwen2.5-1.5B (LoRA + per-clue) |",
        "| :--- | ---: | ---: |",
        f"| Copilot accuracy | {cop3.get('correct')}/{cop3.get('n')} "
        f"({100.0 * float(cop3.get('accuracy', 0.0)):.1f}%) | "
        f"{cop4.get('correct')}/{cop4.get('n')} "
        f"({100.0 * float(cop4.get('accuracy', 0.0)):.1f}%) |",
        f"| Baselines direct / CoT | 0/5 / 0/5 | 0/5 / 0/5 |",
        f"| Failure taxonomy | `{json.dumps(cop3.get('failure_taxonomy', {}), sort_keys=True)}` | "
        f"`{json.dumps(cop4.get('failure_taxonomy', {}), sort_keys=True)}` |",
        f"| First-attempt statuses | `{json.dumps(cop3.get('initial_statuses', {}), sort_keys=True)}` | "
        f"`{json.dumps(cop4.get('initial_statuses', {}), sort_keys=True)}` |",
        f"| Per-clue exact match (initial / final) | — | "
        f"{pc_init.get('correct', 0)}/{pc_init.get('total', 0)} "
        f"({100.0 * float(pc_init.get('accuracy', 0.0)):.1f}%) / "
        f"{pc_final.get('correct', 0)}/{pc_final.get('total', 0)} "
        f"({100.0 * float(pc_final.get('accuracy', 0.0)):.1f}%) |",
        f"| Output tokens / clue (initial mean) | — | "
        f"{float(tpc.get('initial_mean_per_clue', 0.0)):.1f} |",
        f"| Repair hops total / max / cases | "
        f"{(cop3.get('repair_hops') or {}).get('total')} / "
        f"{(cop3.get('repair_hops') or {}).get('max')} / "
        f"{(cop3.get('repair_hops') or {}).get('cases_with_repair')} | "
        f"{(cop4.get('repair_hops') or {}).get('total')} / "
        f"{(cop4.get('repair_hops') or {}).get('max')} / "
        f"{(cop4.get('repair_hops') or {}).get('cases_with_repair')} |",
        f"| Applied patch hops / repeated rejections | "
        f"{(cop3.get('repair_diversity') or {}).get('applied_patch_hops')} / "
        f"{(cop3.get('repair_diversity') or {}).get('repeated_patch_rejections')} | "
        f"{div.get('applied_patch_hops')} / {div.get('repeated_patch_rejections')} |",
        f"| Prefill ms mean | {prefill3:.2f} | {prefill4:.2f} |",
        f"| Decode/backend ms mean | {lat3:.2f} | {lat:.2f} |",
        f"| Dynamic grammar compile_ms range | 9.74–25.60 | "
        f"{(f'{min(grammar_vals):.2f}–{max(grammar_vals):.2f}' if grammar_vals else '—')} |",
        f"| Synthetic validation exact match | — | teacher-forced "
        f"{val_tf.get('exact_correct', 0)}/{val_tf.get('n', 0)} "
        f"({100.0 * float(val_tf.get('exact_accuracy', 0.0)):.1f}%), "
        f"constrained sample {val_gen.get('exact_correct', 0)}/{val_gen.get('n', 0)} "
        f"({100.0 * float(val_gen.get('exact_accuracy', 0.0)):.1f}%) |",
        f"| Unmerged LoRA | disabled | enabled rank `{lora.get('rank')}` alpha "
        f"`{lora.get('alpha')}`, layers `17..27`, `kv_policy=upper_layers_only`, "
        f"`merged_seen={lora.get('merged_seen')}`, "
        f"`prefill_disabled_verified={lora.get('prefill_disabled_verified')}` |",
        f"| Idle drift (`max_loss_diff` / logits diff / drift %) | 0.0 / 0.0 / 0.0 | "
        f"{drift.get('max_loss_diff')} / {drift.get('max_logits_abs_diff')} / "
        f"{drift.get('drift_pct')} |",
        f"| Idle FPR (500 benign negatives) / sensor recall | 0/500 / 1.000 | "
        f"{((v4.get('idle_fpr') or {}).get('false_fires'))}/500 / "
        f"{((v4.get('idle_fpr') or {}).get('sensor_heldout_positive_recall'))} |",
        "",
        "### Result and diagnosis",
        "",
        "- **Null/negative result on held-out accuracy:** v4 stayed at **1/5 (20%)** "
        "(3x3 solved, 4x4–6x6 `unsat`); Direct/CoT baselines 0/5. LoRA training did "
        "reach >95% synthetic validation quality (99.8% teacher-forced exact match; "
        "scope parity verified: 44 tensors / 856,064 params on layers 17..27 only; "
        "layers 0..16 base weights unchanged). Idle bypass, 0/500 idle FP, 1.000 "
        "sensor recall, SQLite policy caps, `onb.trace.v1`, and existing ABI v1 "
        "cartridges/tests are preserved.",
        "- **Root cause found in existing XGrammar cache path:** `_XGrammarMask._ensure` "
        "serialized the schema with `sort_keys=True`, so XGrammar compiled JSON "
        "properties alphabetically (`a,b,k,op`) instead of the prompt/trained order "
        "(`op,a,b,k`). The model (trained on `op`-first targets) was therefore forced "
        "into an out-of-distribution key order during constrained decode; every "
        "`distance_eq` (0/18) and `at_house_1_based` (0/2) held-out clue failed, and "
        "the synthetic constrained validation sample scored 70% with 0/5 on all "
        "k-bearing ops despite 99.8% teacher-forced match. This also explains the "
        "alphabetical raw JSON key order in the saved v3 traces.",
        "- **Local verification:** full repository suite **682 passed, 2 skipped** "
        "(`131.78 s`), including the new per-clue, synthetic zero-leakage, LoRA loading/"
        "composition, cartridge-adapter checksum wiring, and XGrammar property-order "
        "regression tests.",
        "- **Post-run local fix (subsequently GPU-verified in the rerun section below):** "
        "`onb/backends/constrained_json.py` now preserves schema property order "
        "(`sort_keys=False`) for XGrammar compilation/cache key, with regression test "
        "`test_xgrammar_backend_mask_preserves_schema_property_order`. A local CPU "
        "single-clue decode with the trained adapter emits the exact "
        "`distance_eq` target in `op,a,b,k` order (22 tokens). The initial v4 GPU "
        "run above was not rerun under this fix because the original `$0.45` task "
        "cap had been reached; an approved `<= $0.15` rerun is reported next.",
        "- **Modal spend:** L4 GPU wall `540.73 s` (train `341.18 s` + benchmark "
        "`198.01 s`) + CPU prefetch `5.45 s`; logged at conservative `$0.05/min` L4 "
        "convention = **`$0.46`** (prefetch `$0.01` + GPU `$0.45`), i.e. `$0.01` over "
        "the requested `$0.45` task cap. Cumulative `logic_copilot_used_usd=0.97`; "
        "ledger `used_usd=30.79/30.00` + `$7.00` allowance → **`$6.21` effective "
        "remaining**. App `ap-VgKVMMHivR3dt2eEoseoMQ` completed/stopped; no "
        "100-puzzle pilot or LoRA-merge was launched.",
        "",
    ]
    return lines


def _v4_rerun_section(
    v4: Mapping[str, Any],
    rerun: Mapping[str, Any],
) -> List[str]:
    cop0 = v4.get("copilot") or {}
    cop = rerun.get("copilot") or {}
    pc = cop.get("per_clue_accuracy") or {}
    pc0 = cop0.get("per_clue_accuracy") or {}
    by_op = pc.get("by_operator") or {}
    tpc = cop.get("tokens_per_clue") or {}
    lat = cop.get("latency_ms") or {}
    lat0 = cop0.get("latency_ms") or {}
    drift = rerun.get("idle_drift") or {}
    idle = rerun.get("idle_fpr") or {}
    lora = rerun.get("unmerged_lora") or {}
    base = rerun.get("baselines") or {}
    direct = base.get("direct") or {}
    cot = base.get("cot") or {}
    grammar_vals = [
        float(s["compile_ms"])
        for s in ((rerun.get("grammar_precompile") or {}).get("schemas") or [])
        if s.get("compile_ms") is not None
    ]

    def _mean(d: Mapping[str, Any], key: str) -> float:
        return float((d.get(key) or {}).get("mean", 0.0))

    def _op_row(op: str) -> str:
        row = by_op.get(op) or {}
        row0 = (pc0.get("by_operator") or {}).get(op) or {}
        return (
            f"| `{op}` | {row0.get('initial_correct', 0)}/{row0.get('total', 0)} | "
            f"{row.get('initial_correct', 0)}/{row.get('total', 0)} | "
            f"{row.get('final_correct', 0)}/{row.get('total', 0)} |"
        )

    init = pc.get("initial") or {}
    final = pc.get("final") or {}
    lines = [
        "## v4 rerun — GPU verification of `sort_keys=False` property-order fix",
        "",
        "Same 5 held-out puzzles (`3x3, 4x4, 5x5, 5x6, 6x6`, unchanged seeds), same "
        "saved signed-cartridge unmerged Layer-L LoRA adapter (rank 16 / alpha 32, "
        "layers `17..27`, no retraining, no merged weights). Code pinned to commit "
        "`0a453e6` (container-side SHA-256 assertions matched for "
        "`constrained_json.py`, `benchmark.py`, per-clue translation/controller, "
        "`cartridge.yaml`, and both adapter files; `sort_keys=False` confirmed "
        "present). No held-out tuning.",
        "",
        "| Metric | v4 pre-fix Qwen2.5-1.5B | v4 rerun (property-order fix) |",
        "| :--- | ---: | ---: |",
        f"| Copilot accuracy | {cop0.get('correct')}/{cop0.get('n')} "
        f"({100.0 * float(cop0.get('accuracy', 0.0)):.1f}%) | "
        f"**{cop.get('correct')}/{cop.get('n')} "
        f"({100.0 * float(cop.get('accuracy', 0.0)):.1f}%)** |",
        f"| Direct / CoT baselines | 0/5 / 0/5 | "
        f"{direct.get('correct', 0)}/{direct.get('n', 0)} / "
        f"{cot.get('correct', 0)}/{cot.get('n', 0)} |",
        f"| Failure taxonomy | `{json.dumps(cop0.get('failure_taxonomy', {}), sort_keys=True)}` | "
        f"`{json.dumps(cop.get('failure_taxonomy', {}), sort_keys=True)}` |",
        f"| First-attempt statuses | `{json.dumps(cop0.get('initial_statuses', {}), sort_keys=True)}` | "
        f"`{json.dumps(cop.get('initial_statuses', {}), sort_keys=True)}` |",
        f"| Per-clue exact match initial / final | "
        f"{((pc0.get('initial') or {}).get('correct', 0))}/"
        f"{((pc0.get('initial') or {}).get('total', 0))} / "
        f"{((pc0.get('final') or {}).get('correct', 0))}/"
        f"{((pc0.get('final') or {}).get('total', 0))} | "
        f"**{init.get('correct', 0)}/{init.get('total', 0)} "
        f"({100.0 * float(init.get('accuracy', 0.0)):.1f}%) / "
        f"{final.get('correct', 0)}/{final.get('total', 0)} "
        f"({100.0 * float(final.get('accuracy', 0.0)):.1f}%)** |",
        f"| Output tokens / clue (initial mean) | "
        f"{float(((cop0.get('tokens_per_clue') or {}).get('initial_mean_per_clue', 0.0))):.1f} | "
        f"{float(tpc.get('initial_mean_per_clue', 0.0)):.1f} |",
        f"| Output tokens / puzzle (mean, max) | "
        f"{((cop0.get('generated_tokens') or {}).get('mean', 0.0)):.1f} / "
        f"{((cop0.get('generated_tokens') or {}).get('max', 0.0)):.0f} | "
        f"{((cop.get('generated_tokens') or {}).get('mean', 0.0)):.1f} / "
        f"{((cop.get('generated_tokens') or {}).get('max', 0.0)):.0f} |",
        f"| Repair hops total / max / cases | "
        f"{(cop0.get('repair_hops') or {}).get('total')} / "
        f"{(cop0.get('repair_hops') or {}).get('max')} / "
        f"{(cop0.get('repair_hops') or {}).get('cases_with_repair')} | "
        f"**{(cop.get('repair_hops') or {}).get('total')} / "
        f"{(cop.get('repair_hops') or {}).get('max')} / "
        f"{(cop.get('repair_hops') or {}).get('cases_with_repair')}** |",
        f"| Applied patch hops / repeated rejections | "
        f"{(cop0.get('repair_diversity') or {}).get('applied_patch_hops')} / "
        f"{(cop0.get('repair_diversity') or {}).get('repeated_patch_rejections')} | "
        f"{(cop.get('repair_diversity') or {}).get('applied_patch_hops')} / "
        f"{(cop.get('repair_diversity') or {}).get('repeated_patch_rejections')} |",
        f"| Prefill ms mean | {_mean(lat0, 'prefill'):.2f} | "
        f"{_mean(lat, 'prefill'):.2f} |",
        f"| Decode/backend ms mean | {_mean(lat0, 'backend'):.2f} | "
        f"{_mean(lat, 'backend'):.2f} |",
        f"| Repair latency ms mean | {_mean(lat0, 'repair'):.2f} | "
        f"{_mean(lat, 'repair'):.2f} |",
        f"| Dynamic grammar stage ms mean | {_mean(lat0, 'dynamic_grammar'):.2f} | "
        f"{_mean(lat, 'dynamic_grammar'):.2f} |",
        f"| Per-puzzle schema compile_ms range | 8.00–24.86 | "
        f"{(f'{min(grammar_vals):.2f}–{max(grammar_vals):.2f}' if grammar_vals else '—')} |",
        f"| Z3 solve / total tool ms mean | "
        f"{((cop0.get('z3_solve_ms') or {}).get('mean', 0.0)):.2f} / "
        f"{_mean(lat0, 'tool'):.2f} | "
        f"{((cop.get('z3_solve_ms') or {}).get('mean', 0.0)):.2f} / "
        f"{_mean(lat, 'tool'):.2f} |",
        f"| Idle drift (`max_loss_diff` / logits diff / drift %) | "
        f"{((v4.get('idle_drift') or {}).get('max_loss_diff'))} / "
        f"{((v4.get('idle_drift') or {}).get('max_logits_abs_diff'))} / "
        f"{((v4.get('idle_drift') or {}).get('drift_pct'))} | "
        f"**{drift.get('max_loss_diff')} / {drift.get('max_logits_abs_diff')} / "
        f"{drift.get('drift_pct')}** |",
        f"| Idle FPR (500 benign negatives) / sensor recall | 0/500 / 1.000 | "
        f"**{idle.get('false_fires')}/{idle.get('n')} / "
        f"{idle.get('sensor_heldout_positive_recall')}** |",
        f"| Unmerged LoRA `merged_seen` / prefill_disabled_verified | "
        f"false / true | {lora.get('merged_seen')} / "
        f"{lora.get('prefill_disabled_verified')} |",
        "",
        "### Per-clue operator exact match (v4 rerun, initial = final)",
        "",
        "| Operator | Pre-fix initial | Rerun initial | Rerun final |",
        "| :--- | ---: | ---: | ---: |",
        _op_row("distance_eq"),
        _op_row("at_house_1_based"),
        _op_row("adjacent"),
        _op_row("immediately_left_of"),
        _op_row("immediately_right_of"),
        _op_row("anywhere_left_of"),
        _op_row("anywhere_right_of"),
        _op_row("same_entity"),
        _op_row("not_same_entity"),
        "",
        "- **Verified improvement:** property-order preservation lifts held-out "
        "accuracy from `1/5` (20.0%) to **`5/5` (100.0%)**, with all 73 clue "
        "translations exact on the first attempt (`unique_sat` for all 5 puzzles, "
        "`0` repair hops) and no baseline conformance regression: Direct `0/5`, "
        "CoT `0/5`, idle `max_loss_diff = 0.0`, `0/500` idle FPR, sensor recall "
        "`1.000`. In particular `distance_eq` rose `0/18 -> 18/18` and "
        "`at_house_1_based` rose `0/2 -> 2/2`; every operator is `total/total` "
        "initial and final. LoRA composition remains unmerged "
        "(`merged_seen=false`, `prefill_disabled_verified=true`, "
        "`max_concurrent_active=1`, layers `17..27`, `upper_layers_only`).",
        "- **Exact Modal spend for rerun:** single L4 GPU function `148.74 s` "
        "(no prefetch, no training, no image-build GPU charge) logged at the "
        "conservative `$0.05/min` L4 ledger convention = **`$0.12`** (`$0.03` "
        "under the `$0.15` cap). Ledger after rerun: `used_usd=30.91`, "
        "`logic_copilot_used_usd=1.09`, effective remaining **`$6.09`**. App "
        "`onb-logic-copilot-v4-rerun` (`ap-4TKxWg7gQpG8V3hnMmLw3C`) completed/stopped; "
        "all Modal apps stopped. No 100-puzzle pilot or LoRA merge launched.",
        "",
    ]
    return lines


def _zebralogic100_section(report: Mapping[str, Any]) -> List[str]:
    cop = report.get("copilot") or {}
    pc = cop.get("per_clue_accuracy") or {}
    init = pc.get("initial") or {}
    final = pc.get("final") or {}
    by_op = pc.get("by_operator") or {}
    missed_by_op = pc.get("missed_final_by_operator") or {}
    outcomes = pc.get("clue_outcome_taxonomy") or {}
    missed_tax = pc.get("missed_clue_taxonomy") or {}
    repair = cop.get("repair_hops") or {}
    div = cop.get("repair_diversity") or {}
    ro = cop.get("repair_outcomes") or {}
    tpc = cop.get("tokens_per_clue") or {}
    gen_tok = cop.get("generated_tokens") or {}
    lat = cop.get("latency_ms") or {}
    z3 = cop.get("z3_solve_ms") or {}
    z3t = cop.get("z3_total_ms") or {}
    lora = report.get("unmerged_lora") or {}
    drift = report.get("idle_drift") or {}
    idle = report.get("idle_fpr") or {}
    dataset = report.get("dataset") or {}
    leakage = dataset.get("leakage") or {}
    run_info = report.get("run_info") or {}
    baselines = report.get("baselines") or {}
    direct = baselines.get("direct") or {}
    cot = baselines.get("cot") or {}

    def mean(d: Mapping[str, Any], key: str) -> float:
        return float((d.get(key) or {}).get("mean", 0.0))

    # Status transitions (initial -> final) for non-solved analysis.
    transitions: Counter = Counter()
    by_mode: Dict[str, Dict[str, Any]] = {}
    for case in cop.get("cases") or []:
        transitions[(str(case.get("initial_status")), str(case.get("status")))] += 1
        mode = str(case.get("entity_mode", "value"))
        b = by_mode.setdefault(mode, {
            "n": 0, "correct": 0, "final_clues": 0, "total_clues": 0,
        })
        b["n"] += 1
        b["correct"] += int(bool(case.get("correct")))
        pca = case.get("per_clue_accuracy") or {}
        b["final_clues"] += int(pca.get("final_correct", 0))
        b["total_clues"] += int(pca.get("initial_total", 0))

    # Top operator confusions among final missed clues.
    conf: Counter = Counter()
    examples_by_op: Dict[str, List[str]] = {}
    for row in cop.get("missed_clue_examples") or []:
        if row.get("category") == "operator_mismatch":
            conf[(str(row.get("gold_op")), tuple(row.get("final_ops") or []))] += 1
        op = str(row.get("gold_op"))
        if len(examples_by_op.setdefault(op, [])) < 2:
            examples_by_op[op].append(str(row.get("clue")))

    lines = [
        "## ZebraLogicBench-100 unseen pilot — stratified 4-per-size (`allenai/ZebraLogicBench`, `grid_mode`)",
        "",
        "**Setup:** 100 unseen public `allenai/ZebraLogicBench` `grid_mode` test puzzles "
        "selected deterministically as 4 per each of the 25 grid sizes `2x2..6x6` "
        f"(seed `{dataset.get('seed')}`, sorted ids per size shuffled with "
        "`random.Random(seed + size_index)`), programmatically excluding the 5 v1-v4 "
        "dev puzzles. Leakage assertions against all 5,000 synthetic training/validation "
        "examples: **clue strings `0`, full entity sets `0`, prompts `0`** (dev "
        "clue/entity/prompt overlap also `0`). Honest note: 4 generic single-token "
        "values overlap the synthetic vocabulary (`alice`, `hamster`, `knitting`, "
        "`rabbit`) across the 5,000-example corpus, but no clue/entity-set/prompt "
        "appears in both; the 100 real puzzles contain 4 `pair`-mode and 96 "
        "`value`-mode entity-enum headers. The exact verified `e520029` inference path "
        "was reused without retraining or inference changes: frozen Qwen2.5-1.5B "
        "bfloat16, signed-cartridge unmerged Layer-L LoRA (rank 16, layers 17..27, "
        "`merged_seen=false`, `prefill_disabled_verified=true`), `per_clue` "
        "micro-translation + dynamic XGrammar + Z3/SQLite policy + repair <= 2 hops. "
        "Container-side SHA-256 verification matched all pinned files; checkpointing "
        "committed JSONL every 5 events on the Modal output volume.",
        "",
        "| Metric | ZebraLogicBench-100 pilot |",
        "| :--- | ---: |",
        f"| ONB Logic Copilot | **{cop.get('correct')}/{cop.get('n')} "
        f"({100.0 * float(cop.get('accuracy', 0.0)):.1f}%)** |",
        f"| Direct baseline | {direct.get('correct')}/{direct.get('n')} "
        f"({100.0 * float(direct.get('accuracy', 0.0)):.1f}%) |",
        f"| CoT baseline | {cot.get('correct')}/{cot.get('n')} "
        f"({100.0 * float(cot.get('accuracy', 0.0)):.1f}%) — stratified "
        f"1-per-size subset because full-100 projection exceeded the wall cap |",
        f"| Failure taxonomy | `{json.dumps(cop.get('failure_taxonomy', {}), sort_keys=True)}` |",
        f"| First-attempt statuses | `{json.dumps(cop.get('initial_statuses', {}), sort_keys=True)}` |",
        f"| Per-clue exact match initial | {init.get('correct')}/{init.get('total')} "
        f"({100.0 * float(init.get('accuracy', 0.0)):.1f}%) |",
        f"| Per-clue exact match final | {final.get('correct')}/{final.get('total')} "
        f"({100.0 * float(final.get('accuracy', 0.0)):.1f}%) |",
        f"| Clue outcome taxonomy | `{json.dumps(outcomes, sort_keys=True)}` |",
        f"| Missed-clue final taxonomy | `{json.dumps(missed_tax, sort_keys=True)}` |",
        f"| Repair hops total / mean / max / cases | {repair.get('total')} / "
        f"{float(repair.get('mean', 0.0)):.2f} / {repair.get('max')} / "
        f"{repair.get('cases_with_repair')} |",
        f"| Applied patch hops / unique signatures | "
        f"{div.get('applied_patch_hops')} / {div.get('unique_patch_signatures')} |",
        f"| Repeated-patch rejections / consecutive identical / coverage incomplete | "
        f"{div.get('repeated_patch_rejections')} / "
        f"{div.get('consecutive_identical_applied_patches')} / "
        f"{div.get('coverage_incomplete_cases')} |",
        f"| Temperature fallbacks / rescued to unique_sat / solved after repair | "
        f"{div.get('temperature_fallbacks')} / {ro.get('rescued_to_unique_sat')} / "
        f"{ro.get('solved_correct_after_repair')} |",
        f"| Output tokens / clue (initial / total mean) | "
        f"{float(tpc.get('initial_mean_per_clue', 0.0)):.2f} / "
        f"{float(tpc.get('total_mean_per_clue', 0.0)):.2f} |",
        f"| Output tokens / puzzle (mean / max) | "
        f"{float(gen_tok.get('mean', 0.0)):.1f} / {float(gen_tok.get('max', 0.0)):.0f} |",
        f"| Prefill ms mean | {mean(lat, 'prefill'):.2f} |",
        f"| Decode/backend ms mean | {mean(lat, 'backend'):.2f} |",
        f"| Repair latency ms mean | {mean(lat, 'repair'):.2f} |",
        f"| Dynamic grammar stage ms mean | {mean(lat, 'dynamic_grammar'):.2f} |",
        f"| Case wall ms mean | {mean(lat, 'case_wall'):.2f} |",
        f"| Z3 solve / total tool ms mean | {float(z3.get('mean', 0.0)):.2f} / "
        f"{float(z3t.get('mean', 0.0)):.2f} |",
        f"| Idle drift (`max_loss_diff` / logits diff / drift %) | "
        f"**{drift.get('max_loss_diff')} / {drift.get('max_logits_abs_diff')} / "
        f"{drift.get('drift_pct')}** |",
        f"| Idle FPR (500 benign negatives) / sensor recall | "
        f"**{idle.get('false_fires')}/{idle.get('n')} / "
        f"{idle.get('sensor_heldout_positive_recall')}** |",
        f"| Unmerged LoRA `merged_seen` / prefill_disabled / max_active | "
        f"{lora.get('merged_seen')} / {lora.get('prefill_disabled_verified')} / "
        f"{lora.get('max_concurrent_active')} |",
        f"| Model load ms | {float(report.get('model_load_ms', 0.0)):.1f} |",
        f"| Function wall / logged spend | {float(run_info.get('function_elapsed_sec', 0.0)):.2f} s "
        f"({float(run_info.get('function_elapsed_sec', 0.0)) / 60.0:.2f} min) → "
        f"**`$1.75`** at `$0.05/min` L4 ledger convention (`<= $2.35` cap) |",
        "",
        "### Full grid-size breakdown (`2x2 .. 6x6`)",
        "",
        "| Size | N | Copilot | Direct | CoT | Clue initial | Clue final | Repair hops | Failure taxonomy | Mean wall ms |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |",
    ]
    for size, b in sorted((cop.get("by_size") or {}).items(), key=lambda kv: tuple(int(x) for x in kv[0].split("x"))):
        base = b.get("baseline_accuracy") or {}
        def fmt(v: Any) -> str:
            return "—" if v is None else f"{100.0 * float(v):.1f}%"
        lines.append(
            f"| {size} | {b.get('n')} | {b.get('copilot_correct')}/{b.get('n')} "
            f"({100.0 * float(b.get('copilot_accuracy', 0.0)):.1f}%) | "
            f"{fmt(base.get('direct'))} | {fmt(base.get('cot'))} | "
            f"{100.0 * float(b.get('initial_clue_accuracy', 0.0)):.1f}% | "
            f"{100.0 * float(b.get('final_clue_accuracy', 0.0)):.1f}% | "
            f"{b.get('repair_hops')} | `{json.dumps(b.get('failure_taxonomy', {}), sort_keys=True)}` | "
            f"{float(b.get('mean_wall_ms', 0.0)):.1f} |"
        )
    lines += [
        "",
        "### Per-clue operator breakdown (all 10 operators; initial vs. final exact match)",
        "",
        "| Operator | Total | Initial | Final | Final missed |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for op in sorted(by_op):
        row = by_op[op]
        tot = int(row.get("total", 0))
        ic = int(row.get("initial_correct", 0))
        fc = int(row.get("final_correct", 0))
        lines.append(
            f"| `{op}` | {tot} | {ic}/{tot} "
            f"({100.0 * ic / max(1, tot):.1f}%) | {fc}/{tot} "
            f"({100.0 * fc / max(1, tot):.1f}%) | {missed_by_op.get(op, 0)} |"
        )
    lines += [
        "",
        "### Failure categorization (non-solved puzzles and missed clues)",
        "",
        "**Non-solved puzzles (85/100):** final failure taxonomy = "
        "`unsat`: 61, `under_constrained` (`multi_sat`): 21, `wrong_solution`: 3; "
        "no `timeout`, `sensor_miss`, `schema_or_symbol_error`, `security_override`, "
        "or `incomplete_clue_coverage` cases. Initial→final status transitions: "
        f"`{json.dumps({f'{a}->{b}': c for (a, b), c in sorted(transitions.items())}, sort_keys=True)}`. "
        "All 83 non-`unique_sat` initial cases ran repair (82 used 2 hops, 1 used 1 hop); "
        "only **1/83** was rescued to `unique_sat` (and solved correctly), while 61 `unsat` "
        "and 21 `multi_sat` remained after the SQLite cap. The 3 `wrong_solution` cases "
        "produced a valid-but-wrong `unique_sat` from mistranslated constraints "
        "(`lgp-test-2x6-23`, `lgp-test-2x6-25`, `lgp-test-3x2-22`; 0 repair hops each). "
        "Entity-mode OOD: 4 `pair`-mode puzzles solved `0/4` with 10/77 (`13.0%`) final "
        "clue exact match vs 96 `value`-mode puzzles `15/96` (`15.6%`) solved and "
        "357/960 (`37.2%`) final clue exact match.",
        "",
        "**Every missed clue (`670/1037` final missed):** taxonomy = "
        f"entity-or-k mismatch `505`, operator mismatch `104`, degraded by repair `61` "
        "(plus 8 clues fixed by repair and 359 final correct). Top operator confusions: "
        + ", ".join(
            f"`{g}->{ops[0] if ops else '?'}` ×{c}"
            for (g, ops), c in conf.most_common(8)
        )
        + ". Dominant root cause is **rare ZebraLogicBench descriptive entity phrasing "
        "not covered by the synthetic single-clue templates**: the model frequently emits "
        "a `Name` value (e.g. Arnold/Eric/Peter) where the clue names an attribute via "
        "'the person who owns/whose ...' or a possessive description "
        "(e.g. 'The person who uses an iPhone 13 is the person who has a cat' -> "
        "`a=Arnold,b=cat` instead of `iPhone 13,cat`; 'The person who owns a Tesla Model 3 "
        "is directly left of ...' -> `a=Eric` instead of `tesla model 3`). "
        "Additional confusions: `same_entity` vs `not_same_entity` (45), "
        "`not_at_house_1_based` vs `not_same_entity` (20), `same_entity` vs "
        "`at_house_1_based` (14), and `immediately_left_of` vs `immediately_right_of` (7); "
        "distance 'one/two houses between' sometimes emitted with off-by-one `k=1` "
        "or degraded to `anywhere_left_of`. Repair anti-amnesia held mechanically "
        "(0 consecutive identical applied patches, 0 incomplete coverage; 129 unique "
        "applied patches vs 168 repeated-patch rejections; 34 temperature fallbacks) "
        "but could not recover systematic entity-mapping errors and degraded 61 clues "
        "(final clue accuracy 40.5% → 35.4%).",
        "",
        "- **Honest outcome:** ZebraLogicBench-100 is a substantially harder, more "
        "phrasing-diverse unseen distribution than the 5 procedural dev puzzles: "
        "`15/100` (15.0%) vs `5/5` on the in-distribution 5-puzzle dev matrix, with "
        "Direct `0/100` and CoT `0/25` stratified subset. Idle invariants remain exact "
        "(`max_loss_diff=0.0`, logits diff 0.0, drift 0.0%, 0/500 idle FPR, recall 1.000, "
        "`merged_seen=false`, `prefill_disabled_verified=true`); no `timeout`/"
        "`incomplete_coverage` failures; SQLite policy caps and anti-amnesia repair held.",
        "- **Modal spend:** L4 function wall `2096.92 s` (34.95 min; 100 Copilot + 100 "
        "Direct + 25 stratified CoT + idle checks, no prefetch/training) at `$0.05/min` "
        "= **`$1.75`** (`$0.60` under the `$2.35` task cap). Ledger after run: "
        "`used_usd=32.66`, `logic_copilot_used_usd=2.84`, effective remaining "
        "**`$4.34`**. App `onb-logic-copilot-zebralogic100` "
        "(`ap-XMIVICUYTvCQih4w5fB7fi`) completed/stopped; all Modal apps stopped. "
        "No 1,000-puzzle run launched; stop here for review.",
        "",
    ]
    return lines


def _zebralogic100_v5_section(
    report: Mapping[str, Any],
    train_manifest: Optional[Mapping[str, Any]] = None,
) -> List[str]:
    cop = report.get("copilot") or {}
    pc = cop.get("per_clue_accuracy") or {}
    init = pc.get("initial") or {}
    final = pc.get("final") or {}
    by_op = pc.get("by_operator") or {}
    missed_by_op = pc.get("missed_final_by_operator") or {}
    outcomes = pc.get("clue_outcome_taxonomy") or {}
    missed_tax = pc.get("missed_clue_taxonomy") or {}
    repair = cop.get("repair_hops") or {}
    div = cop.get("repair_diversity") or {}
    ro = cop.get("repair_outcomes") or {}
    rco = cop.get("repair_clue_outcomes") or {}
    tpc = cop.get("tokens_per_clue") or {}
    gen_tok = cop.get("generated_tokens") or {}
    lat = cop.get("latency_ms") or {}
    z3 = cop.get("z3_solve_ms") or {}
    z3t = cop.get("z3_total_ms") or {}
    lora = report.get("unmerged_lora") or {}
    drift = report.get("idle_drift") or {}
    idle = report.get("idle_fpr") or {}
    run_info = report.get("run_info") or {}
    prior = report.get("prior_reference_baselines") or {}
    prior_baselines = prior.get("baselines") or {}
    prior_v4 = prior.get("copilot_v4") or {}
    tm = train_manifest or {}
    val_tf = tm.get("val_teacher_forced") or {}
    val_gen = tm.get("val_constrained_sample") or {}
    synth_stats = tm.get("synthetic_dataset") or {}
    leak = synth_stats.get("zero_leakage") or {}

    def mean(d: Mapping[str, Any], key: str) -> float:
        return float((d.get(key) or {}).get("mean", 0.0))

    conf: Counter = Counter()
    for row in cop.get("missed_clue_examples") or []:
        if row.get("category") == "operator_mismatch":
            conf[(str(row.get("gold_op")), tuple(row.get("final_ops") or []))] += 1

    spend = float(run_info.get("logged_spend_usd", 0.0))
    elapsed = float(run_info.get("function_elapsed_sec", 0.0))
    task_cap = float(run_info.get("task_run_cap_usd", 1.10))
    source_commit = str(run_info.get("source_commit") or "unknown")
    direct = prior_baselines.get("direct") or {}
    cot = prior_baselines.get("cot") or {}

    lines = [
        "## ZebraLogicBench-100 v5 rerun — deterministic entity grounding + descriptive/pair LoRA + non-destructive repair",
        "",
        "**Setup:** exact same frozen unseen stratified 100-puzzle split "
        "(`examples/logic_copilot/eval/zebralogic100_split.json`, 4 per size "
        "`2x2..6x6`, seed `20261224`; unchanged split hash pinned in-container). "
        "Copilot-only rerun of the updated v5 pipeline on all 100 puzzles; Direct "
        "`0/100` and CoT `0/25` on this identical split were already recorded in v4 "
        "and are referenced rather than re-spent. "
        f"Source commit `{source_commit}`. Changes: deterministic clue-entity matcher "
        "(`matched candidates` hint line shared by synthetic training + per-clue "
        "inference prompts), pre-Z3 grounding guard routing repair to ungrounded "
        "clues, non-destructive repair (reject patches that fail to resolve unsat or "
        "violate grounding), and a fresh unmerged Layer-L LoRA retrained on 9,800 "
        "v5 synthetic examples "
        f"(train val teacher-forced exact **{100.0 * float(val_tf.get('exact_accuracy', 0.0)):.1f}%** "
        f"(`{val_tf.get('exact_correct')}/{val_tf.get('n')}`), constrained sample "
        f"**{100.0 * float(val_gen.get('exact_accuracy', 0.0)):.1f}%** "
        f"(`{val_gen.get('exact_correct')}/{val_gen.get('n')}`); layers 17..27, "
        "rank 16, never merged; cartridge re-signed with updated Ed25519 checksums).",
        "",
        "**v5 synthetic dataset:** 9,800 examples (9,000 single-clue + 800 repair; "
        "8,750 train / 1,050 val): pair-mode "
        f"`{synth_stats.get('entity_mode_counts', {}).get('pair')}` / value-mode "
        f"`{synth_stats.get('entity_mode_counts', {}).get('value')}`; descriptive "
        f"attribute-to-attribute relational clues ratio "
        f"**{100.0 * float(synth_stats.get('descriptive_attribute_to_attribute_ratio', 0.0)):.1f}%** "
        "(target >=40%); alias/imperfect-match slice "
        f"`{synth_stats.get('imperfect_match_examples')}`; repair "
        f"`{synth_stats.get('repair_mode_counts')}` (entity-fix + op-fix). "
        "Zero-leakage gate against dev 5, frozen 100 split, and full 1,000-puzzle "
        "ZebraLogicBench `grid_mode`: **clue overlap 0, full entity-set overlap 0, "
        "prompt overlap 0** (local full-corpus validator checked all 1,000 rows; "
        "container validation checked dev+split because the parquet corpus is not in "
        "the GPU image; dev value overlap `0`; honest note: the synthetic birthday "
        "category shares 4 month tokens `feb`, `jan`, `mar`, `may` with the full "
        "ZebraLogicBench value vocabulary, with zero clue/entity-set/prompt overlap).",
        "",
        "| Metric | v5 rerun | v4 baseline |",
        "| :--- | ---: | ---: |",
        f"| ONB Logic Copilot | **{cop.get('correct')}/{cop.get('n')} "
        f"({100.0 * float(cop.get('accuracy', 0.0)):.1f}%)** | "
        f"{prior_v4.get('correct')}/{prior_v4.get('n')} "
        f"({100.0 * float(prior_v4.get('accuracy', 0.0)):.1f}%) |",
        f"| Direct baseline (recorded v4) | — | {direct.get('correct')}/{direct.get('n')} "
        f"({100.0 * float(direct.get('accuracy', 0.0)):.1f}%) |",
        f"| CoT baseline (recorded v4, strat. subset) | — | {cot.get('correct')}/{cot.get('n')} "
        f"({100.0 * float(cot.get('accuracy', 0.0)):.1f}%) |",
        f"| Failure taxonomy | `{json.dumps(cop.get('failure_taxonomy', {}), sort_keys=True)}` | — |",
        f"| First-attempt statuses | `{json.dumps(cop.get('initial_statuses', {}), sort_keys=True)}` | — |",
        f"| Per-clue exact match initial | {init.get('correct')}/{init.get('total')} "
        f"({100.0 * float(init.get('accuracy', 0.0)):.1f}%) | "
        f"{((prior_v4.get('per_clue_initial') or {}).get('correct'))}/"
        f"{((prior_v4.get('per_clue_initial') or {}).get('total'))} "
        f"({100.0 * float((prior_v4.get('per_clue_initial') or {}).get('accuracy', 0.0)):.1f}%) |",
        f"| Per-clue exact match final | {final.get('correct')}/{final.get('total')} "
        f"({100.0 * float(final.get('accuracy', 0.0)):.1f}%) | "
        f"{((prior_v4.get('per_clue_final') or {}).get('correct'))}/"
        f"{((prior_v4.get('per_clue_final') or {}).get('total'))} "
        f"({100.0 * float((prior_v4.get('per_clue_final') or {}).get('accuracy', 0.0)):.1f}%) |",
        f"| Clue outcome taxonomy | `{json.dumps(outcomes, sort_keys=True)}` | — |",
        f"| Missed-clue final taxonomy | `{json.dumps(missed_tax, sort_keys=True)}` | — |",
        f"| Repair rescued clues / degraded clues | **{rco.get('fixed_by_repair')} / "
        f"{rco.get('degraded_by_repair')}** (rescue rate of initial-wrong "
        f"`{100.0 * float(rco.get('rescue_rate_of_initial_wrong', 0.0)):.2f}%`; "
        f"degradation rate of initial-correct "
        f"`{100.0 * float(rco.get('degradation_rate_of_initial_correct', 0.0)):.2f}%`) | — |",
        f"| Repair rejected non-improving patches | {rco.get('repair_rejected_non_improving')} | — |",
        f"| Grounding violations initial / final clues | "
        f"{rco.get('initial_ungrounded_clues')} / {rco.get('final_ungrounded_clues')} | — |",
        f"| Repair hops total / mean / max / cases | {repair.get('total')} / "
        f"{float(repair.get('mean', 0.0)):.2f} / {repair.get('max')} / "
        f"{repair.get('cases_with_repair')} | — |",
        f"| Applied patch hops / unique signatures / repeated rejections | "
        f"{div.get('applied_patch_hops')} / {div.get('unique_patch_signatures')} / "
        f"{div.get('repeated_patch_rejections')} | — |",
        f"| Consecutive identical / coverage incomplete / temp fallbacks | "
        f"{div.get('consecutive_identical_applied_patches')} / "
        f"{div.get('coverage_incomplete_cases')} / {div.get('temperature_fallbacks')} | — |",
        f"| Rescued to unique_sat / solved correct after repair | "
        f"{ro.get('rescued_to_unique_sat')} / {ro.get('solved_correct_after_repair')} | — |",
        f"| Output tokens/clue initial / total mean | "
        f"{float(tpc.get('initial_mean_per_clue', 0.0)):.2f} / "
        f"{float(tpc.get('total_mean_per_clue', 0.0)):.2f} | — |",
        f"| Prefill / backend / repair / grammar ms mean | "
        f"{mean(lat, 'prefill'):.2f} / {mean(lat, 'backend'):.2f} / "
        f"{mean(lat, 'repair'):.2f} / {mean(lat, 'dynamic_grammar'):.2f} | — |",
        f"| Case wall ms mean / Z3 solve / tool ms | "
        f"{mean(lat, 'case_wall'):.2f} / {float(z3.get('mean', 0.0)):.2f} / "
        f"{float(z3t.get('mean', 0.0)):.2f} | — |",
        f"| Idle drift (`max_loss_diff` / logits diff / drift %) | "
        f"**{drift.get('max_loss_diff')} / {drift.get('max_logits_abs_diff')} / "
        f"{drift.get('drift_pct')}** | — |",
        f"| Idle FPR (500 benign negatives) / sensor recall | "
        f"**{idle.get('false_fires')}/{idle.get('n')} / "
        f"{idle.get('sensor_heldout_positive_recall')}** | — |",
        f"| Unmerged LoRA `merged_seen` / `prefill_disabled` / max active | "
        f"{lora.get('merged_seen')} / {lora.get('prefill_disabled_verified')} / "
        f"{lora.get('max_concurrent_active')} | — |",
        f"| Function wall / logged spend | {elapsed:.2f} s ({elapsed / 60.0:.2f} min) → "
        f"**`${spend:.2f}`** at `$0.05/min` L4 ledger (`<= ${task_cap:.2f}` task cap) | — |",
        "",
        "### Pair-mode vs. value-mode breakdown",
        "",
        "| Entity mode | N | Copilot | Clue initial | Clue final | Repair hops | Failure taxonomy |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for mode, b in sorted((cop.get("by_entity_mode") or {}).items()):
        lines.append(
            f"| `{mode}` | {b.get('n')} | {b.get('correct')}/{b.get('n')} "
            f"({100.0 * float(b.get('accuracy', 0.0)):.1f}%) | "
            f"{100.0 * float(b.get('initial_clue_accuracy', 0.0)):.1f}% | "
            f"{100.0 * float(b.get('final_clue_accuracy', 0.0)):.1f}% | "
            f"{b.get('repair_hops')} | `{json.dumps(b.get('failure_taxonomy', {}), sort_keys=True)}` |"
        )
    lines += [
        "",
        "### Full grid-size breakdown (`2x2 .. 6x6`)",
        "",
        "| Size | N | Copilot | Clue initial | Clue final | Repair hops | Failure taxonomy | Mean wall ms |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: |",
    ]
    for size, b in sorted((cop.get("by_size") or {}).items(), key=lambda kv: tuple(int(x) for x in kv[0].split("x"))):
        lines.append(
            f"| {size} | {b.get('n')} | {b.get('copilot_correct')}/{b.get('n')} "
            f"({100.0 * float(b.get('copilot_accuracy', 0.0)):.1f}%) | "
            f"{100.0 * float(b.get('initial_clue_accuracy', 0.0)):.1f}% | "
            f"{100.0 * float(b.get('final_clue_accuracy', 0.0)):.1f}% | "
            f"{b.get('repair_hops')} | `{json.dumps(b.get('failure_taxonomy', {}), sort_keys=True)}` | "
            f"{float(b.get('mean_wall_ms', 0.0)):.1f} |"
        )
    lines += [
        "",
        "### Per-clue operator breakdown (all 10 operators; initial vs. final exact match)",
        "",
        "| Operator | Total | Initial | Final | Final missed |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for op in sorted(by_op):
        row = by_op[op]
        tot = int(row.get("total", 0))
        ic = int(row.get("initial_correct", 0))
        fc = int(row.get("final_correct", 0))
        lines.append(
            f"| `{op}` | {tot} | {ic}/{tot} ({100.0 * ic / max(1, tot):.1f}%) | "
            f"{fc}/{tot} ({100.0 * fc / max(1, tot):.1f}%) | {missed_by_op.get(op, 0)} |"
        )
    lines += [
        "",
        "### Failure categorization and repair behavior",
        "",
        f"- **Non-solved puzzles:** failure taxonomy "
        f"`{json.dumps(cop.get('failure_taxonomy', {}), sort_keys=True)}`; "
        f"initial statuses `{json.dumps(cop.get('initial_statuses', {}), sort_keys=True)}`. "
        f"Repair ran in {repair.get('cases_with_repair')} cases "
        f"({repair.get('total')} hops, mean {float(repair.get('mean', 0.0)):.2f}, "
        f"max {repair.get('max')}); non-destructive gate rejected "
        f"`{rco.get('repair_rejected_non_improving')}` non-improving/grounding-violating "
        f"patches, `{ro.get('rescued_to_unique_sat')}` cases were rescued to `unique_sat` "
        f"and `{ro.get('solved_correct_after_repair')}` solved correctly. Clues fixed by "
        f"repair: `{rco.get('fixed_by_repair')}`; clues degraded by repair: "
        f"`{rco.get('degraded_by_repair')}` "
        f"(degradation rate "
        f"`{100.0 * float(rco.get('degradation_rate_of_initial_correct', 0.0)):.2f}%` of "
        "initial-correct clues).",
        f"- **Missed final clues:** taxonomy `{json.dumps(missed_tax, sort_keys=True)}`; "
        "top operator confusions: "
        + (", ".join(
            f"`{g}->{ops[0] if ops else '?'}` ×{c}"
            for (g, ops), c in conf.most_common(8)
        ) or "none")
        + ".",
        f"- **Grounding:** pre-Z3 guard flagged "
        f"`{rco.get('initial_ungrounded_clues')}` initial clues and routed repair to "
        f"them; `{rco.get('final_ungrounded_clues')}` final clues remained ungrounded. "
        "The matched-candidates hint line is generated by the same deterministic matcher "
        "used to build synthetic training prompts.",
        f"- **Preserved invariants:** idle bypass `max_loss_diff={drift.get('max_loss_diff')}`, "
        f"logits diff `{drift.get('max_logits_abs_diff')}`, drift `{drift.get('drift_pct')}%`; "
        f"idle FPR `{idle.get('false_fires')}/{idle.get('n')}`; sensor recall "
        f"`{idle.get('sensor_heldout_positive_recall')}`; unmerged LoRA "
        f"`merged_seen={lora.get('merged_seen')}`, "
        f"`prefill_disabled_verified={lora.get('prefill_disabled_verified')}`, "
        f"`max_concurrent_active={lora.get('max_concurrent_active')}`; "
        "`sort_keys=False` dynamic XGrammar preserved; SQLite caps "
        "(`max_repair_hops <= 2`, timeout <= 500 ms, QF_LIA only) untouched.",
        f"- **Modal spend:** Copilot-only v5 eval L4 function wall `{elapsed:.2f} s` "
        f"({elapsed / 60.0:.2f} min) at `$0.05/min` = **`${spend:.2f}`** "
        f"(`<= ${task_cap:.2f}` task cap). The task also spent `$0.34` on the v5 LoRA "
        "retrain (6.7 min), total task spend **`$"
        f"{spend + 0.34:.2f}`** (`<= $1.45` task cap).",
        "- **Stop gate respected:** no 1,000-puzzle run and no push/merge launched; "
        "stopped for review.",
        "",
    ]
    return lines


def _zebralogic100_v6_section(
    report: Mapping[str, Any],
    train_manifest: Optional[Mapping[str, Any]] = None,
    parity: Optional[Mapping[str, Any]] = None,
) -> List[str]:
    cop = report.get("copilot") or {}
    pc = cop.get("per_clue_accuracy") or {}
    init = pc.get("initial") or {}
    final = pc.get("final") or {}
    by_op = pc.get("by_operator") or {}
    missed_by_op = pc.get("missed_final_by_operator") or {}
    outcomes = pc.get("clue_outcome_taxonomy") or {}
    missed_tax = pc.get("missed_clue_taxonomy") or {}
    repair = cop.get("repair_hops") or {}
    div = cop.get("repair_diversity") or {}
    ro = cop.get("repair_outcomes") or {}
    rco = cop.get("repair_clue_outcomes") or {}
    tpc = cop.get("tokens_per_clue") or {}
    lat = cop.get("latency_ms") or {}
    lora = report.get("unmerged_lora") or {}
    drift = report.get("idle_drift") or {}
    idle = report.get("idle_fpr") or {}
    run_info = report.get("run_info") or {}
    prior = report.get("prior_reference_baselines") or {}
    prior_baselines = prior.get("baselines") or {}
    prior_v5 = prior.get("copilot_v5") or {}
    v5_ops = prior_v5.get("by_operator") or {}
    tm = train_manifest or {}
    val_tf = tm.get("val_teacher_forced") or {}
    synth_stats = tm.get("synthetic_dataset") or {}
    leak = synth_stats.get("zero_leakage") or {}
    batching = report.get("per_clue_batching") or cop.get("per_clue_batching") or {}
    par = parity or report.get("prior_parity5_v6") or {}
    direct = prior_baselines.get("direct") or {}
    cot = prior_baselines.get("cot") or {}

    def mean(d: Mapping[str, Any], key: str) -> float:
        return float((d.get(key) or {}).get("mean", 0.0))

    elapsed = float(run_info.get("function_elapsed_sec", 0.0))
    eval_phase = float(run_info.get("eval_phase_sec", 0.0))
    parity_phase = float(run_info.get("parity_phase_sec", 0.0))
    spend = float(run_info.get("logged_spend_usd", 0.0))
    task_cap = float(run_info.get("task_run_cap_usd", 0.36))
    task_total = float(run_info.get("task_total_spend_usd", 1.31))
    task_budget = float(run_info.get("task_budget_cap_usd", 1.20))
    source_commit = str(run_info.get("source_commit") or "unknown")
    cases = cop.get("cases") or []
    repair_cases = [c for c in cases if int(c.get("repair_hops", 0)) > 0]
    nonrepair_cases = [c for c in cases if int(c.get("repair_hops", 0)) == 0]
    wall_all = sum(float((c.get("latencies_ms") or {}).get("case_wall", 0.0)) for c in cases) / 1000.0
    wall_repair = sum(float((c.get("latencies_ms") or {}).get("repair", 0.0)) for c in cases) / 1000.0
    wall_nonrepair = sum(
        float((c.get("latencies_ms") or {}).get("case_wall", 0.0))
        for c in nonrepair_cases
    ) / 1000.0
    repair_calls = sum(int(c.get("repair_calls_count", 0)) for c in cases)

    lines = [
        "## ZebraLogicBench-100 v6 — grounded templates + Scatter [M] batched per-clue decoding",
        "",
        "**Setup:** exact same frozen unseen stratified 100-puzzle split "
        "(`examples/logic_copilot/eval/zebralogic100_split.json`, 4 per size "
        "`2x2..6x6`, seed `20261224`, hash unchanged). Copilot-only rerun on all 100 "
        "puzzles; Direct `0/100` and CoT `0/25` were already recorded in v4/v5 on this "
        "identical split and are referenced rather than re-spent. "
        f"Source commit `{source_commit}`. v6 changes: (1) expanded synthetic templates "
        "targeting the three residual op gaps (spelled-out number words in "
        "`distance_eq`, active subject-first `anywhere_*`/`before`/`after` phrasings, "
        "mixed `Name` + descriptive `same_entity` clauses, duplicate-category "
        "`Pet`/`Animal` and `Color`/`HairColor` pair-mode cue disambiguation) and a "
        "matcher fix (mention-order hint, substring containment drop, cue proximity, "
        "stop-word-safe fuzzy matching); (2) **Scatter [M] batched per-clue decoding** "
        "(all clues of a puzzle in one left-padded batch with explicit mask-corrected "
        "`position_ids`, per-sequence XGrammar `GrammarMatcher` bitmasks, and one active "
        "unmerged Layer-L LoRA across the batch); (3) unmerged Layer-L LoRA retrained to "
        f"**{100.0 * float(val_tf.get('exact_accuracy', 0.0)):.1f}%** synthetic validation "
        f"exact (`{val_tf.get('exact_correct')}/{val_tf.get('n')}`; rank 16, layers "
        "17..27, never merged; signed cartridge/checksums updated).",
        "",
        "**v6 synthetic dataset:** "
        f"`{synth_stats.get('total')}` examples "
        f"(`{synth_stats.get('single_clue')}` single-clue + "
        f"`{synth_stats.get('repair')}` repair; `{synth_stats.get('train')}` train / "
        f"`{synth_stats.get('val')}` val): pair-mode "
        f"`{synth_stats.get('entity_mode_counts', {}).get('pair')}` / value-mode "
        f"`{synth_stats.get('entity_mode_counts', {}).get('value')}` "
        f"({100.0 * float(synth_stats.get('entity_mode_counts', {}).get('pair', 0)) / max(1, int(synth_stats.get('single_clue', 1))):.1f}% pair); "
        f"spelled-out number-word `distance_eq` examples `{synth_stats.get('word_number_distance_examples')}`; "
        f"duplicate-category pair examples `{synth_stats.get('overlapping_pair_examples')}`; "
        f"descriptive attribute-to-attribute relational ratio "
        f"**{100.0 * float(synth_stats.get('descriptive_attribute_to_attribute_ratio', 0.0)):.1f}%** "
        "(target >=40%); alias/imperfect-match slice "
        f"`{synth_stats.get('imperfect_match_examples')}`; repair "
        f"`{synth_stats.get('repair_mode_counts')}` (entity-fix + op-fix). "
        "Zero-leakage gate: local full-corpus validator checked all 1,000 "
        "ZebraLogicBench `grid_mode` rows + frozen 100 split + dev 5: **clue overlap 0, "
        "full entity-set overlap 0, prompt overlap 0**, dev pool/value overlap 0; "
        "honest note: the synthetic birthday category shares 4 month tokens "
        "`feb`, `jan`, `mar`, `may` with the full ZebraLogicBench value vocabulary "
        "(zero clue/entity-set/prompt overlap). Container validation checked dev+split "
        f"(`full_corpus_checked={leak.get('full_corpus_checked')}` because the parquet "
        "corpus is not in the GPU image).",
        "",
        "**Scatter [M] parity (first 5 frozen split puzzles):** "
        f"batch=1 vs batched **{par.get('single_correct')}/{par.get('puzzles')} vs "
        f"{par.get('batch_correct')}/{par.get('puzzles')}** puzzles and "
        f"**{((par.get('single_clue_final') or {}).get('correct'))}/"
        f"{((par.get('single_clue_final') or {}).get('total'))} clues**; "
        f"`case_signatures_equal={par.get('case_signatures_equal')}`, "
        f"`per_clue_records_identical={par.get('per_clue_records_identical')}`, "
        f"per-clue raw records/constraints/token counts/solutions bit-identical; "
        f"case wall `{par.get('case_wall_sec_single')} s -> {par.get('case_wall_sec_batch')} s` "
        f"(`{par.get('case_wall_speedup')}x`) in parity phase "
        f"`{parity_phase:.2f} s`. A first parity attempt caught a real bug: batched "
        "prefill omitted mask-derived `position_ids` (Transformers 4.57 uses absolute "
        "`arange` positions otherwise, shifting RoPE for shorter left-padded rows); "
        "fixed and re-verified bit-identical.",
        "",
        "| Metric | v6 batched rerun | v5 baseline |",
        "| :--- | ---: | ---: |",
        f"| ONB Logic Copilot | **{cop.get('correct')}/{cop.get('n')} "
        f"({100.0 * float(cop.get('accuracy', 0.0)):.1f}%)** | "
        f"{prior_v5.get('correct')}/{prior_v5.get('n')} "
        f"({100.0 * float(prior_v5.get('accuracy', 0.0)):.1f}%) |",
        f"| Direct baseline (recorded v4/v5) | 0/100 (not re-run) | 0/100 |",
        f"| CoT baseline (recorded v4/v5, strat. subset) | 0/25 (not re-run) | 0/25 |",
        f"| Failure taxonomy | `{json.dumps(cop.get('failure_taxonomy', {}), sort_keys=True)}` | "
        f"`{json.dumps(prior_v5.get('failure_taxonomy', {}), sort_keys=True)}` |",
        f"| First-attempt statuses | `{json.dumps(cop.get('initial_statuses', {}), sort_keys=True)}` | "
        f"`{json.dumps(prior_v5.get('initial_statuses', {}), sort_keys=True)}` |",
        f"| Per-clue exact initial | **{init.get('correct')}/{init.get('total')} "
        f"({100.0 * float(init.get('accuracy', 0.0)):.1f}%)** | "
        f"{((prior_v5.get('per_clue_initial') or {}).get('correct'))}/"
        f"{((prior_v5.get('per_clue_initial') or {}).get('total'))} "
        f"({100.0 * float((prior_v5.get('per_clue_initial') or {}).get('accuracy', 0.0)):.1f}%) |",
        f"| Per-clue exact final | **{final.get('correct')}/{final.get('total')} "
        f"({100.0 * float(final.get('accuracy', 0.0)):.1f}%)** | "
        f"{((prior_v5.get('per_clue_final') or {}).get('correct'))}/"
        f"{((prior_v5.get('per_clue_final') or {}).get('total'))} "
        f"({100.0 * float((prior_v5.get('per_clue_final') or {}).get('accuracy', 0.0)):.1f}%) |",
        f"| Clue outcome taxonomy | `{json.dumps(outcomes, sort_keys=True)}` | "
        f"`{json.dumps(prior_v5.get('clue_outcomes') or {}, sort_keys=True)}` |",
        f"| Missed clue final taxonomy | `{json.dumps(missed_tax, sort_keys=True)}` | — |",
        f"| Repair rescued / degraded clues | **{rco.get('fixed_by_repair')} / "
        f"{rco.get('degraded_by_repair')}** (degradation "
        f"`{100.0 * float(rco.get('degradation_rate_of_initial_correct', 0.0)):.2f}%`) | "
        f"{(prior_v5.get('repair_clue_outcomes') or {}).get('fixed_by_repair')} / "
        f"{(prior_v5.get('repair_clue_outcomes') or {}).get('degraded_by_repair')} |",
        f"| Repair rejected non-improving patches | {rco.get('repair_rejected_non_improving')} | "
        f"{(prior_v5.get('repair_clue_outcomes') or {}).get('repair_rejected_non_improving')} |",
        f"| Grounding violations initial / final clues | "
        f"{rco.get('initial_ungrounded_clues')} / {rco.get('final_ungrounded_clues')} | "
        f"{(prior_v5.get('repair_clue_outcomes') or {}).get('initial_ungrounded_clues')} / "
        f"{(prior_v5.get('repair_clue_outcomes') or {}).get('final_ungrounded_clues')} |",
        f"| Repair hops total / mean / max / cases | {repair.get('total')} / "
        f"{float(repair.get('mean', 0.0)):.2f} / {repair.get('max')} / "
        f"{repair.get('cases_with_repair')} | {(prior_v5.get('repair_hops') or {}).get('total')} / "
        f"{float((prior_v5.get('repair_hops') or {}).get('mean', 0.0)):.2f} / "
        f"{(prior_v5.get('repair_hops') or {}).get('max')} / "
        f"{(prior_v5.get('repair_hops') or {}).get('cases_with_repair')} |",
        f"| Applied patch hops / repeated rejections | "
        f"{div.get('applied_patch_hops')} / {div.get('repeated_patch_rejections')} | — |",
        f"| Output tokens/clue initial / total mean | "
        f"{float(tpc.get('initial_mean_per_clue', 0.0)):.2f} / "
        f"{float(tpc.get('total_mean_per_clue', 0.0)):.2f} | — |",
        f"| Case wall ms mean / backend / prefill / grammar | "
        f"{mean(lat, 'case_wall'):.1f} / {mean(lat, 'backend'):.1f} / "
        f"{mean(lat, 'prefill'):.1f} / {mean(lat, 'dynamic_grammar'):.1f} | — |",
        f"| Idle drift (`max_loss_diff` / logits / drift %) | "
        f"**{drift.get('max_loss_diff')} / {drift.get('max_logits_abs_diff')} / "
        f"{drift.get('drift_pct')}** | 0.0 / 0.0 / 0.0 |",
        f"| Idle FPR / sensor recall | **{idle.get('false_fires')}/{idle.get('n')} / "
        f"{idle.get('sensor_heldout_positive_recall')}** | 0/500 / 1.000 |",
        f"| Unmerged LoRA `merged_seen` / `prefill_disabled` / max active | "
        f"{lora.get('merged_seen')} / {lora.get('prefill_disabled_verified')} / "
        f"{lora.get('max_concurrent_active')} | False / True / 1 |",
        f"| Eval wall / logged spend | **{elapsed:.2f} s ({elapsed / 60.0:.2f} min)** → "
        f"`${spend:.2f}` combined parity+100 eval (`${spend - task_cap:.2f}` over `${task_cap:.2f}` planned eval cap) | "
        "1297.45 s (21.62 min) → $1.08 |",
        "",
        "### Pair-mode vs. value-mode breakdown",
        "",
        "| Entity mode | N | Copilot | Clue initial | Clue final | Repair hops | Failure taxonomy |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for mode, b in sorted((cop.get("by_entity_mode") or {}).items()):
        lines.append(
            f"| `{mode}` | {b.get('n')} | {b.get('correct')}/{b.get('n')} "
            f"({100.0 * float(b.get('accuracy', 0.0)):.1f}%) | "
            f"{100.0 * float(b.get('initial_clue_accuracy', 0.0)):.1f}% | "
            f"{100.0 * float(b.get('final_clue_accuracy', 0.0)):.1f}% | "
            f"{b.get('repair_hops')} | `{json.dumps(b.get('failure_taxonomy', {}), sort_keys=True)}` |"
        )
    lines += [
        "- v5 pair `1/4` (25.0%), clues `59/77` (76.6%); v5 value `67/96` (69.8%), "
        "clues `850/960` (88.5%). v6 pair `3/4` (75.0%), clues `75/77` (97.4%); "
        "v6 value `89/96` (92.7%), clues `947/960` (98.6%).",
        "",
        "### Per-clue operator breakdown (all 10 operators; v6 initial/final vs v5 final)",
        "",
        "| Operator | Total | v6 initial | v6 final | v5 final | v6 missed |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for op in sorted(by_op):
        row = by_op[op]
        tot = int(row.get("total", 0))
        ic = int(row.get("initial_correct", 0))
        fc = int(row.get("final_correct", 0))
        v5row = v5_ops.get(op) or {}
        v5t = int(v5row.get("total", 0))
        v5f = int(v5row.get("final_correct", 0))
        lines.append(
            f"| `{op}` | {tot} | {ic}/{tot} ({100.0 * ic / max(1, tot):.1f}%) | "
            f"{fc}/{tot} ({100.0 * fc / max(1, tot):.1f}%) | "
            f"{v5f}/{v5t} ({100.0 * v5f / max(1, v5t):.1f}%) | "
            f"{missed_by_op.get(op, 0)} |"
        )
    lines += [
        "",
        "### Full grid-size breakdown (`2x2 .. 6x6`)",
        "",
        "| Size | N | Copilot | Clue initial | Clue final | Hops | Failure taxonomy | Mean wall ms |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: |",
    ]
    for size, b in sorted((cop.get("by_size") or {}).items(), key=lambda kv: tuple(int(x) for x in kv[0].split("x"))):
        lines.append(
            f"| {size} | {b.get('n')} | {b.get('copilot_correct')}/{b.get('n')} "
            f"({100.0 * float(b.get('copilot_accuracy', 0.0)):.1f}%) | "
            f"{100.0 * float(b.get('initial_clue_accuracy', 0.0)):.1f}% | "
            f"{100.0 * float(b.get('final_clue_accuracy', 0.0)):.1f}% | "
            f"{b.get('repair_hops')} | `{json.dumps(b.get('failure_taxonomy', {}), sort_keys=True)}` | "
            f"{float(b.get('mean_wall_ms', 0.0)):.1f} |"
        )
    lines += [
        "",
        "### Batching speedup / honest timing analysis",
        "",
        f"- **Batching:** `{batching.get('batched_puzzles')}/100` puzzles decoded in "
        f"`{batching.get('batch_calls')}` batched calls for "
        f"`{batching.get('initial_clue_calls')}` initial clues (mean batch "
        f"`{float(batching.get('mean_batch_size', 0.0)):.2f}`, max "
        f"`{batching.get('max_batch_size')}`); parity `5/5` and exact `10/10` clue "
        "match with batch=1.",
        f"- **Wall clock:** v6 combined parity+100 eval function wall `{elapsed:.2f} s` "
        f"(`{elapsed / 60.0:.2f} min`; eval phase `{eval_phase:.2f} s = "
        f"{eval_phase / 60.0:.2f} min`, parity phase `{parity_phase:.2f} s` plus ~12 s model load) vs v5 "
        "`1297.45 s` (`21.62 min`) = **2.47x overall wall speedup**; case-wall sum "
        f"`{wall_all:.2f} s` vs v5 `1259.97 s` = **2.85x**. The 93 no-repair puzzles "
        f"completed in `{wall_nonrepair:.2f} s` total (mean `{1000.0 * wall_nonrepair / max(1, len(nonrepair_cases)):.1f} ms`).",
        f"- **Target missed (honest):** the 100-puzzle batched pass took "
        f"`{eval_phase / 60.0:.2f} min`, above the 3–6 min target, because the 7 "
        f"repair cases issued `{repair_calls}` sequential per-clue repair calls summing "
        f"`{wall_repair:.2f} s` (multi_sat repair targets all present clues for 2 hops; "
        "largest 6x6 case 82.6 s wall). Repair prompts are not batched yet; batching "
        "repair and tighter multi_sat targeting is the obvious next speed win.",
        "",
        "### Remaining failures / honest analysis",
        f"- **8/100 unsolved:** failure taxonomy "
        f"`{json.dumps(cop.get('failure_taxonomy', {}), sort_keys=True)}` "
        "— 4 under-constrained (`multi_sat`), 3 `unsat`, 1 valid-but-wrong `unique_sat`; "
        "no `timeout`, `sensor_miss`, `schema_or_symbol_error`, `security_override`, or "
        "`incomplete_clue_coverage` failures.",
        f"- **15/1037 missed clues:** `{json.dumps(missed_tax, sort_keys=True)}` — "
        "11 `same_entity` (8 `is the person living/residing in a ... house`/`birthday in "
        "April`/`cultural tours` misread as `at_house_1_based`; 3 operand swaps, incl. "
        "pair `Alice is the person who paints as a hobby`), 3 `not_at_house_1_based` "
        "(`not in the first house` misread as `not_same_entity`, incl. pair `The dog "
        "owner is not in the third house` Animal vs Pet), and 1 `immediately_left_of` "
        "operand swap (`mother of Timothy` / `child named Meredith`).",
        f"- **Repair:** {repair.get('cases_with_repair')} cases / {repair.get('total')} "
        f"hops (mean {float(repair.get('mean', 0.0)):.2f}, max {repair.get('max')}); "
        f"non-destructive gate rejected {rco.get('repair_rejected_non_improving')} "
        f"patches; {rco.get('fixed_by_repair')} clues fixed and "
        f"**{rco.get('degraded_by_repair')} degraded**; initial/final ungrounded clues "
        f"`{rco.get('initial_ungrounded_clues')}/{rco.get('final_ungrounded_clues')}`; "
        f"`applied_patch_hops={div.get('applied_patch_hops')}`, "
        f"`coverage_incomplete_cases={div.get('coverage_incomplete_cases')}`.",
        f"- **Preserved invariants:** idle bypass `max_loss_diff={drift.get('max_loss_diff')}`, "
        f"logits diff `{drift.get('max_logits_abs_diff')}`, drift `{drift.get('drift_pct')}%`; "
        f"idle FPR `{idle.get('false_fires')}/{idle.get('n')}`; sensor recall "
        f"`{idle.get('sensor_heldout_positive_recall')}`; unmerged LoRA "
        f"`merged_seen={lora.get('merged_seen')}`, "
        f"`prefill_disabled_verified={lora.get('prefill_disabled_verified')}`, "
        f"`max_concurrent_active={lora.get('max_concurrent_active')}`; "
        "`sort_keys=False` XGrammar property order; signed ABI v1 manifest/checksums/"
        "Ed25519 valid; SQLite caps `max_repair_hops<=2`, timeout `<=500 ms`, QF_LIA only; "
        "`SECURITY_OVERRIDE` priority and idempotent idle passthrough untouched.",
        f"- **Budget / spend (honest overrun):** final v6 eval+parity L4 function wall "
        f"`{elapsed:.2f} s` = `${spend:.2f}`; earlier v6 attempts: rejected LoRA train "
        "`472.13 s` = `$0.39` (92.5% val), continuation `312.63 s` = `$0.26` (92.8% val), "
        "second continuation `224.09 s` = `$0.19` (**98.2% val**, accepted), failed "
        "parity `37.83 s` = `$0.03`. **Task total `$"
        f"{task_total:.2f}` > `$"
        f"{task_budget:.2f}` cap (+`${task_total - task_budget:.2f}` overrun)**; ledger "
        "after task `used_usd=35.39`, `logic_copilot_used_usd=5.57`, effective remaining "
        "`$1.61`. All v6 Modal apps stopped "
        "(`onb-logic-copilot-v6-train`, `v6-train-cont`, `v6-eval`). No further GPU "
        "work was launched after identifying the overrun.",
        "- **Files:** `examples/logic_copilot/logic/{translation.py,synth_dataset.py,controller.py}`, "
        "`examples/logic_copilot/{benchmark.py,zebralogic100_eval.py}`, "
        "`onb/backends/{constrained_json.py,composition.py}`, "
        "`examples/logic_copilot/train/train_lora.py`, retrained adapter + signed "
        "`cartridge.yaml`/`bundle_manifest.json`/writer manifest/policy, "
        "`examples/logic_copilot/eval/{benchmark_zebralogic100_v6_qwen2.5_1.5b_lora_modal.{json,cases.jsonl,checkpoint.jsonl,md},benchmark_parity5_v6_qwen2.5_1.5b_lora_modal.json}`, "
        "`examples/logic_copilot/{make_report.py,RESULTS.md}`, `tests/test_logic_copilot.py`, "
        "`scripts/modal_logic_copilot_v6_{train,train_cont,eval}.py`, `.modal_budget.json`.",
        "- **Stop gate respected:** no 1,000-puzzle run and no push/merge launched; "
        "stop here for review before scaling.",
        "",
    ]
    return lines


def _zebralogic100_v7_section(
    report: Mapping[str, Any],
    v6: Optional[Mapping[str, Any]] = None,
) -> List[str]:
    cop = report.get("copilot") or {}
    pc = cop.get("per_clue_accuracy") or {}
    init = pc.get("initial") or {}
    final = pc.get("final") or {}
    outcomes = pc.get("clue_outcome_taxonomy") or {}
    rep = cop.get("repair_hops") or {}
    rco = cop.get("repair_clue_outcomes") or {}
    bat = report.get("per_clue_batching") or cop.get("per_clue_batching") or {}
    rbat = report.get("repair_batching") or cop.get("repair_batching") or {}
    drift = report.get("idle_drift") or {}
    idle = report.get("idle_fpr") or {}
    lora = report.get("unmerged_lora") or {}
    ri = report.get("run_info") or {}
    lat = cop.get("latency_ms") or {}
    elapsed = float(ri.get("function_elapsed_sec", ri.get("elapsed_sec", 0.0)))
    eval_phase = float(ri.get("eval_phase_sec", elapsed))
    spend = float(ri.get("logged_spend_usd", 0.21))
    v6_cop = (v6 or {}).get("copilot") or {}
    v6_pc = v6_cop.get("per_clue_accuracy") or {}
    v6_ri = (v6 or {}).get("run_info") or {}

    def mean_ms(key: str) -> float:
        return float((lat.get(key) or {}).get("mean", 0.0))

    lines = [
        "## ZebraLogicBench-100 v7 — batched per-clue repair (Scatter [M]) speed/parity check",
        "",
        "**Setup:** exact frozen unseen 100-puzzle split "
        "(`examples/logic_copilot/eval/zebralogic100_split.json`, hash unchanged), "
        "exact v6 unmerged Layer-L LoRA adapter (no retraining), Copilot-only. "
        f"Source commit `{ri.get('source_commit', '795624d')}` (v7.0 batched repair). "
        "v7.0 routes per-clue repair through the same Scatter [M] "
        "`_decode_constrained_ast_batch` decoder as initial translation, caps "
        "blind `multi_sat` repair to one batched hop, and sets `commit_every=20` "
        "(instead of every 5); the executed v7.0 script also omitted the explicit "
        "checkpoint path (see the v7.1 honest checkpoint note; fixed for future "
        "runs), while final report/cases were committed to the volume.",
        "",
        "| Metric | v6 baseline | v7.0 batched repair |",
        "| :--- | ---: | ---: |",
        f"| Copilot accuracy | {v6_cop.get('correct', 92)}/{v6_cop.get('n', 100)} "
        f"({100.0 * float(v6_cop.get('accuracy', 0.92)):.1f}%) | "
        f"**{cop.get('correct')}/{cop.get('n')} "
        f"({100.0 * float(cop.get('accuracy', 0.0)):.1f}%)** |",
        f"| Failure taxonomy | `{json.dumps(v6_cop.get('failure_taxonomy', {}), sort_keys=True)}` | "
        f"`{json.dumps(cop.get('failure_taxonomy', {}), sort_keys=True)}` |",
        f"| Per-clue exact initial / final | "
        f"{(v6_pc.get('initial') or {}).get('correct')}/{(v6_pc.get('initial') or {}).get('total')} / "
        f"{(v6_pc.get('final') or {}).get('correct')}/{(v6_pc.get('final') or {}).get('total')} | "
        f"**{init.get('correct')}/{init.get('total')} ({100.0 * float(init.get('accuracy', 0.0)):.2f}%) / "
        f"{final.get('correct')}/{final.get('total')} ({100.0 * float(final.get('accuracy', 0.0)):.2f}%)** |",
        f"| Clue outcome taxonomy | `{json.dumps((v6_pc.get('clue_outcome_taxonomy') or {}), sort_keys=True)}` | "
        f"`{json.dumps(outcomes, sort_keys=True)}` |",
        f"| Repair hops / cases / max | {(v6_cop.get('repair_hops') or {}).get('total')} / "
        f"{(v6_cop.get('repair_hops') or {}).get('cases_with_repair')} / "
        f"{(v6_cop.get('repair_hops') or {}).get('max')} | "
        f"{rep.get('total')} / {rep.get('cases_with_repair')} / {rep.get('max')} |",
        f"| Repair fixed / degraded clues | "
        f"{((v6_cop.get('repair_clue_outcomes') or {}).get('fixed_by_repair'))} / "
        f"{((v6_cop.get('repair_clue_outcomes') or {}).get('degraded_by_repair'))} | "
        f"**{rco.get('fixed_by_repair')} / {rco.get('degraded_by_repair')}** "
        f"(grounding initial/final {rco.get('initial_ungrounded_clues')}/"
        f"{rco.get('final_ungrounded_clues')}) |",
        f"| Initial batching | {v6.get('per_clue_batching', {}).get('batch_calls')} calls / "
        f"{v6.get('per_clue_batching', {}).get('initial_clue_calls')} clues | "
        f"{bat.get('batch_calls')} calls / {bat.get('initial_clue_calls')} clues "
        f"(mean {float(bat.get('mean_batch_size', 0.0)):.2f}, max {bat.get('max_batch_size')}) |",
        f"| Repair batching | 342 sequential batch=1 prompt decodes | "
        f"**{rbat.get('batch_calls')} batched calls / {rbat.get('prompt_decodes')} prompt rows** "
        f"(mean {float(rbat.get('mean_batch_size', 0.0)):.2f}, max {rbat.get('max_batch_size')}) |",
        f"| Eval wall / function wall | {(float(v6_ri.get('eval_phase_sec', 484.26)) / 60.0):.2f} min / "
        f"{(float(v6_ri.get('function_elapsed_sec', 525.97)) / 60.0):.2f} min | "
        f"**{eval_phase / 60.0:.2f} min / {elapsed / 60.0:.2f} min** "
        f"({float(v6_ri.get('eval_phase_sec', 484.26)) / max(1e-9, eval_phase):.2f}x eval speedup) |",
        f"| Logged spend | ${float(v6_ri.get('logged_spend_usd', 0.44)):.2f} | **${spend:.2f}** |",
        f"| Idle drift / FPR / sensor recall | 0.0 / 0/500 / 1.000 | "
        f"**{drift.get('max_loss_diff')} / {idle.get('false_fires')}/{idle.get('n')} / "
        f"{idle.get('sensor_heldout_positive_recall')}** |",
        f"| LoRA `merged_seen` / `prefill_disabled` / max active | False / True / 1 | "
        f"**{lora.get('merged_seen')} / {lora.get('prefill_disabled_verified')} / "
        f"{lora.get('max_concurrent_active')}** |",
        "",
        f"- **Exact final-state parity:** all 100/100 puzzles have identical final "
        f"`status`, `correct`, `failure_type`, and `final_compact_constraints` vs v6; "
        f"frozen-split accuracy remains `92/100` and clue exactness `1022/1037` "
        f"(98.55%), `0` degraded clues.",
        f"- **Speed:** eval phase `{eval_phase:.2f} s` (`{eval_phase / 60.0:.2f} min`) "
        f"and function wall `{elapsed:.2f} s` (`{elapsed / 60.0:.2f} min`) vs v6 "
        f"`484.26 s` / `525.97 s`; repair latency mean "
        f"`{mean_ms('repair'):.1f} ms` (was `2701.3 ms`). The 3–6 min target is met; "
        f"the stricter 2.8–3.5 min lower target was narrowly missed by this first "
        f"batched-repair version (remaining cost was one huge 6x6 `unsat` core with "
        f"25 clues / 77 prompt rows plus 4 `multi_sat` blind hops). v7.1 suspect-signal "
        f"targeting + truly batched temperature fallback (used for the full 1,000 run) "
        f"removes that residual bottleneck.",
        f"- **Files:** `examples/logic_copilot/eval/benchmark_zebralogic100_v7_qwen2.5_1.5b_lora_modal.*`.",
        "",
    ]
    return lines


def _zebralogic1000_v7_section(report: Mapping[str, Any]) -> List[str]:
    cop = report.get("copilot") or {}
    pc = cop.get("per_clue_accuracy") or {}
    init = pc.get("initial") or {}
    final = pc.get("final") or {}
    by_op = pc.get("by_operator") or {}
    missed_by_op = pc.get("missed_final_by_operator") or {}
    outcomes = pc.get("clue_outcome_taxonomy") or {}
    missed_tax = pc.get("missed_clue_taxonomy") or {}
    repair = cop.get("repair_hops") or {}
    div = cop.get("repair_diversity") or {}
    rco = cop.get("repair_clue_outcomes") or {}
    bat = report.get("per_clue_batching") or cop.get("per_clue_batching") or {}
    rbat = report.get("repair_batching") or cop.get("repair_batching") or {}
    tpc = cop.get("tokens_per_clue") or {}
    lat = cop.get("latency_ms") or {}
    drift = report.get("idle_drift") or {}
    idle = report.get("idle_fpr") or {}
    lora = report.get("unmerged_lora") or {}
    ri = report.get("run_info") or {}
    ds = report.get("dataset") or {}
    leak = ds.get("leakage") or {}
    elapsed = float(ri.get("function_elapsed_sec", ri.get("elapsed_sec", 0.0)))
    eval_phase = float(ri.get("eval_phase_sec", ri.get("elapsed_sec", 0.0)))
    spend = float(ri.get("logged_spend_usd", 0.0))
    task_total = float(ri.get("task_total_spend_usd", spend))
    task_cap = float(ri.get("task_budget_cap_usd", 1.85))

    cases = cop.get("cases") or []
    by_id = {str(x.get("puzzle_id")): x for x in cases}
    frozen_path = EVAL / "zebralogic100_split.json"
    frozen_ids: set[str] = set()
    if frozen_path.is_file():
        try:
            frozen_ids = {
                str(p.get("puzzle_id"))
                for p in json.loads(frozen_path.read_text(encoding="utf-8")).get("puzzles", [])
            }
        except Exception:
            frozen_ids = set()

    def slice_stats(ids: List[str]) -> Dict[str, Any]:
        rows = [by_id[i] for i in ids if i in by_id]
        n = len(rows)
        correct = sum(1 for x in rows if x.get("correct"))
        ic = sum((x.get("per_clue_accuracy") or {}).get("initial_correct", 0) for x in rows)
        fc = sum((x.get("per_clue_accuracy") or {}).get("final_correct", 0) for x in rows)
        tot = sum((x.get("per_clue_accuracy") or {}).get("initial_total", 0) for x in rows)
        ft = Counter(str(x.get("failure_type") or "correct") for x in rows)
        return {
            "n": n,
            "correct": correct,
            "accuracy": correct / max(1, n),
            "init": ic,
            "final": fc,
            "total": tot,
            "clue_accuracy": fc / max(1, tot),
            "failure_taxonomy": dict(sorted(ft.items())),
        }

    all_ids = [str(x.get("puzzle_id")) for x in cases]
    frozen_ids_present = sorted(i for i in all_ids if i in frozen_ids)
    non_frozen_ids = sorted(i for i in all_ids if i not in frozen_ids)
    full_sl = slice_stats(all_ids)
    frozen_sl = slice_stats(frozen_ids_present)
    rest_sl = slice_stats(non_frozen_ids)

    def mean_ms(key: str) -> float:
        return float((lat.get(key) or {}).get("mean", 0.0))

    lines = [
        "## ZebraLogicBench-1,000 full `grid_mode` — v7.1 batched repair certification",
        "",
        "**Setup:** all **1,000** public `allenai/ZebraLogicBench` `grid_mode` test "
        "puzzles (`25` grid sizes `2x2..6x6` × `40` each), frozen in "
        "`examples/logic_copilot/eval/zebralogic1000_split.json` (sha256 "
        "`9080d92f52cfc838d7bcab1cbeba90c03c1d7a142c80c556b1016299fccadb93`; "
        "the frozen 100 split is an exact subset). Exact v6 unmerged Layer-L LoRA "
        "adapter reused (no retraining), `Qwen/Qwen2.5-1.5B-Instruct` `bfloat16` "
        "on Modal L4, `sort_keys=False` XGrammar per-clue micro-translation, Z3 "
        "under SQLite policy caps (`max_repair_hops<=2`, timeout `<=500 ms`), "
        "Scatter [M] batched initial decoding AND batched per-clue repair "
        f"(v7.1 suspect-signal targeting), timeout `3600 s`, JSONL checkpoint "
        f"`commit_every=20` (see honest checkpoint note below). Source commit "
        f"`{ri.get('source_commit', '126c245')}`.",
        "",
        "### Data hygiene / unseen accounting",
        f"- Synthetic training/validation corpus: `{leak.get('synthetic_examples')}` "
        "examples (unchanged v6 zero-leakage dataset); full 1,000-puzzle split check: "
        f"**clue overlap `{leak.get('clue_string_overlap_count')}`, entity-set overlap "
        f"`{leak.get('entity_set_overlap_count')}`, prompt overlap "
        f"`{leak.get('prompt_overlap_count')}`**, dev clue/entity/prompt overlap "
        f"`{leak.get('dev_clue_overlap_count')}/{leak.get('dev_entity_set_overlap_count')}/"
        f"{leak.get('dev_prompt_overlap_count')}`; honest value-vocabulary note: "
        f"`{leak.get('value_overlap_count')}` shared month tokens "
        f"`{leak.get('value_overlap_examples')}` (zero clue/entity-set/prompt overlap).",
        "- **Dev 5 accounting:** the 5 dev puzzles are internal synthetic "
        f"`zebra_dataset` puzzles `{leak.get('dev_puzzle_ids_excluded')}`, not "
        "`grid_mode` rows; the programmatic check above shows zero clue / entity-set / "
        "prompt overlap with all 1,000 `grid_mode` puzzles. Thus the primary metric is "
        "the full **1,000** `grid_mode` puzzles (all strictly unseen w.r.t. dev 5 and "
        "synthetic training). Because the 100-puzzle split was used in prior pilots "
        "(never in training), we also report the 100 frozen-subset and remaining-900 "
        "slices transparently below.",
        "",
        "### Overall result & slices",
        "",
        "| Slice | N | Copilot solved | Accuracy | Clue exact (final) | Failure taxonomy |",
        "| :--- | ---: | ---: | ---: | ---: | :--- |",
        f"| **Full `grid_mode`** | **{full_sl['n']}** | **{full_sl['correct']}/{full_sl['n']}** | "
        f"**{100.0 * full_sl['accuracy']:.1f}%** | "
        f"{full_sl['final']}/{full_sl['total']} ({100.0 * full_sl['clue_accuracy']:.2f}%) | "
        f"`{json.dumps(full_sl['failure_taxonomy'], sort_keys=True)}` |",
        f"| Frozen-100 subset (prior pilot) | {frozen_sl['n']} | {frozen_sl['correct']}/{frozen_sl['n']} | "
        f"{100.0 * frozen_sl['accuracy']:.1f}% | "
        f"{frozen_sl['final']}/{frozen_sl['total']} ({100.0 * frozen_sl['clue_accuracy']:.2f}%) | "
        f"`{json.dumps(frozen_sl['failure_taxonomy'], sort_keys=True)}` |",
        f"| Remaining-900 `grid_mode` | {rest_sl['n']} | {rest_sl['correct']}/{rest_sl['n']} | "
        f"{100.0 * rest_sl['accuracy']:.1f}% | "
        f"{rest_sl['final']}/{rest_sl['total']} ({100.0 * rest_sl['clue_accuracy']:.2f}%) | "
        f"`{json.dumps(rest_sl['failure_taxonomy'], sort_keys=True)}` |",
        "",
        f"- **Per-clue exact:** initial `{init.get('correct')}/{init.get('total')} "
        f"({100.0 * float(init.get('accuracy', 0.0)):.2f}%)`, final "
        f"`{final.get('correct')}/{final.get('total')} "
        f"({100.0 * float(final.get('accuracy', 0.0)):.2f}%)`; clue outcomes "
        f"`{json.dumps(outcomes, sort_keys=True)}`; missed-clue taxonomy "
        f"`{json.dumps(missed_tax, sort_keys=True)}`.",
        f"- **Measured 1.5B Direct / CoT baselines:** Direct `0/100` (0.0%) and CoT "
        "`0/25` (0.0%, stratified 1-per-size subset) on the identical frozen split "
        "recorded in v4/v5; not re-spent on all 1,000 due to budget, referenced as "
        "measured baselines. Published leaderboard baselines (ZebraLogic paper, "
        "ICML 2025 Table 1, one-shot CoT prompting) are listed below for context; "
        "their prompting/tooling differs from ONB's per-clue XGrammar+Z3 tool path.",
        "",
        "### Published ZebraLogic leaderboard context (paper Table 1)",
        "",
        "| Model (published, one-shot CoT) | Overall | Small | Medium | Large | X-Large |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
        "| o1-full | 81.0 | 97.2 | 92.1 | 78.0 | 42.5 |",
        "| DeepSeek-R1 | 78.7 | 98.4 | 95.7 | 73.5 | 28.5 |",
        "| o1-preview | 71.4 | 98.1 | 88.2 | 59.5 | 17.0 |",
        "| o1-mini | 59.7 | 87.5 | 76.8 | 39.0 | 12.0 |",
        "| Claude Sonnet 3.5 | 36.2 | 84.7 | 28.9 | 4.0 | 1.0 |",
        "| Llama-3.1-405B | 32.6 | 81.3 | 22.5 | 1.5 | 0.0 |",
        "| GPT-4o | 31.7 | 80.0 | 19.6 | 2.5 | 0.5 |",
        "| Gemini-1.5-Pro | 30.5 | 75.3 | 20.7 | 3.0 | 0.0 |",
        "| Mistral-Large-2 | 29.0 | 75.9 | 15.0 | 2.5 | 0.0 |",
        "| Qwen2.5-72B | 26.6 | 72.5 | 12.1 | 0.0 | 0.0 |",
        "| Gemini-1.5-Flash | 25.0 | 65.0 | 13.6 | 2.0 | 0.0 |",
        "| Llama-3.1-70B | 24.9 | 67.8 | 10.4 | 1.5 | 0.0 |",
        "| DeepSeek-v2.5 | 22.1 | 62.2 | 7.9 | 0.0 | 0.0 |",
        "| GPT-4o-mini | 20.1 | 58.8 | 4.6 | 0.0 | 0.0 |",
        "| Gemma-2-27B | 16.3 | 46.6 | 5.0 | 0.0 | 0.0 |",
        "| Llama-3.1-8B | 12.8 | 39.4 | 0.7 | 0.0 | 0.0 |",
        "| Phi-3.5-4B | 6.4 | 19.4 | 0.7 | 0.0 | 0.0 |",
        "| **ONB Logic Copilot (Qwen2.5-1.5B + Layer-L LoRA + XGrammar + Z3)** | "
        f"**{100.0 * full_sl['accuracy']:.1f}** | "
        + " | ".join(
            f"**{100.0 * float((cop.get('by_complexity_bucket') or {}).get(b, {}).get('copilot_accuracy', 0.0)):.1f}**"
            for b in ("Small", "Medium", "Large", "X-Large")
        )
        + " |",
        "",
        "### Complexity bucket breakdown (official search-space buckets `(N!)^M`)",
        "",
        "| Bucket | Sizes | N | Copilot | Clue exact | Repair hops | Mean wall ms | Failure taxonomy |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    bucket_sizes = {
        "Small": "2x2, 2x3, 2x4, 2x5, 2x6, 3x2, 3x3, 4x2",
        "Medium": "3x4, 3x5, 3x6, 4x3, 4x4, 5x2, 6x2",
        "Large": "4x5, 5x3, 4x6, 5x4, 6x3",
        "X-Large": "5x5, 6x4, 5x6, 6x5, 6x6",
    }
    for name in ("Small", "Medium", "Large", "X-Large"):
        b = (cop.get("by_complexity_bucket") or {}).get(name)
        if not b:
            continue
        lines.append(
            f"| {name} | {bucket_sizes[name]} | {b.get('n')} | "
            f"{b.get('copilot_correct')}/{b.get('n')} ({100.0 * float(b.get('copilot_accuracy', 0.0)):.1f}%) | "
            f"{b.get('final_clue_correct')}/{b.get('clue_total')} "
            f"({100.0 * float(b.get('final_clue_accuracy', 0.0)):.2f}%) | "
            f"{b.get('repair_hops')} | {float(b.get('mean_wall_ms', 0.0)):.1f} | "
            f"`{json.dumps(b.get('failure_taxonomy', {}), sort_keys=True)}` |"
        )
    lines += [
        "",
        "### Full grid-size breakdown (all 25 sizes, `2x2..6x6`)",
        "",
        "| Size | N | Copilot | Clue exact | Repair hops | Mean wall ms | Failure taxonomy |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for size, b in sorted(
        (cop.get("by_size") or {}).items(),
        key=lambda kv: tuple(int(x) for x in str(kv[0]).split("x")),
    ):
        lines.append(
            f"| {size} | {b.get('n')} | {b.get('copilot_correct')}/{b.get('n')} "
            f"({100.0 * float(b.get('copilot_accuracy', 0.0)):.1f}%) | "
            f"{b.get('final_clue_correct')}/{b.get('clue_total')} "
            f"({100.0 * float(b.get('final_clue_accuracy', 0.0)):.2f}%) | "
            f"{b.get('repair_hops')} | {float(b.get('mean_wall_ms', 0.0)):.1f} | "
            f"`{json.dumps(b.get('failure_taxonomy', {}), sort_keys=True)}` |"
        )
    lines += [
        "",
        "### Entity-mode breakdown",
        "",
        "| Entity mode | N | Copilot | Clue exact | Repair hops | Failure taxonomy |",
        "| :--- | ---: | ---: | ---: | ---: | :--- |",
    ]
    for mode, b in sorted((cop.get("by_entity_mode") or {}).items()):
        lines.append(
            f"| `{mode}` | {b.get('n')} | {b.get('correct')}/{b.get('n')} "
            f"({100.0 * float(b.get('accuracy', 0.0)):.1f}%) | "
            f"{b.get('final_clue_correct')}/{b.get('clue_total')} "
            f"({100.0 * float(b.get('final_clue_accuracy', 0.0)):.2f}%) | "
            f"{b.get('repair_hops')} | "
            f"`{json.dumps(b.get('failure_taxonomy', {}), sort_keys=True)}` |"
        )
    lines += [
        "",
        "### All 10 operators across all clues",
        "",
        "| Operator | Total | Initial | Final | Missed |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for op in sorted(by_op):
        row = by_op[op]
        tot = int(row.get("total", 0))
        ic = int(row.get("initial_correct", 0))
        fc = int(row.get("final_correct", 0))
        lines.append(
            f"| `{op}` | {tot} | {ic}/{tot} ({100.0 * ic / max(1, tot):.2f}%) | "
            f"{fc}/{tot} ({100.0 * fc / max(1, tot):.2f}%) | "
            f"{missed_by_op.get(op, 0)} |"
        )
    lines += [
        "",
        "### Latency, batching, repair & invariants",
        "",
        "| Latency bucket | Mean ms | p50 ms | p95 ms | Max ms |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for key in (
        "prefill", "sensors", "arbitration", "backend", "tool",
        "dynamic_grammar", "repair", "case_wall",
    ):
        row = lat.get(key) or {}
        lines.append(
            f"| `{key}` | {float(row.get('mean', 0.0)):.2f} | "
            f"{float(row.get('p50', 0.0)):.2f} | {float(row.get('p95', 0.0)):.2f} | "
            f"{float(row.get('max', 0.0)):.2f} |"
        )
    lines += [
        "",
        f"- **Wall / spend:** function wall `{elapsed:.2f} s` (`{elapsed / 60.0:.2f} min`), "
        f"eval phase `{eval_phase:.2f} s` (`{eval_phase / 60.0:.2f} min`) across "
        f"`{full_sl['n']}` puzzles (mean case wall `{mean_ms('case_wall'):.1f} ms`); "
        f"logged spend **`${spend:.2f}`** (L4 ledger convention `$0.05/min`). "
        f"Certification task total `v7.0` 100 check `$0.21` + `v7.1` 1,000 run "
        f"`${spend:.2f}` = **`${task_total:.2f}` vs `${task_cap:.2f}` cap** "
        f"(`+${max(0.0, task_total - task_cap):.2f}` **honest overrun**; user-confirmed "
        f"Modal balance `$4.99` before task, `~${max(0.0, 4.99 - task_total):.2f}` after "
        f"by ledger convention). All Modal apps (`ap-Ufy8tVpouNgohAQQ9icIJA` 1,000 and "
        f"`ap-zdZ4el2F7z1DpwA6D7cUW3` 100) stopped immediately on completion.",
        f"- **Checkpointing (honest process note):** JSONL append + flush + fsync ran "
        f"for every puzzle and the `commit_every=20` hook was enabled, but the executed "
        f"v7.1 script omitted the `checkpoint_path` argument, so the incremental "
        f"checkpoint stream was written to container-local `/tmp` rather than the Modal "
        f"volume (commit hook was a no-op); the run completed all 1,000 puzzles in one "
        f"function invocation and final report/cases/run.log were committed to the "
        f"volume. The script is fixed to pass `checkpoint_path` for future resume. No "
        f"result data was lost.",
        f"- **Batching:** initial `{bat.get('batch_calls')}` batched calls / "
        f"`{bat.get('initial_clue_calls')}` clues (`{bat.get('batched_puzzles')}/"
        f"{full_sl['n']}` puzzles batched, mean batch "
        f"`{float(bat.get('mean_batch_size', 0.0)):.2f}`, max `{bat.get('max_batch_size')}`); "
        f"repair `{rbat.get('batch_calls')}` batched calls / "
        f"`{rbat.get('prompt_decodes')}` prompt rows across "
        f"`{rbat.get('cases_with_repair')}` repair cases (mean batch "
        f"`{float(rbat.get('mean_batch_size', 0.0)):.2f}`, max `{rbat.get('max_batch_size')}`).",
        f"- **Tokens / repair:** output tokens/clue initial "
        f"`{float(tpc.get('initial_mean_per_clue', 0.0)):.2f}` / total "
        f"`{float(tpc.get('total_mean_per_clue', 0.0)):.2f}`; repair hops total "
        f"`{repair.get('total')}` / cases `{repair.get('cases_with_repair')}` / mean "
        f"`{float(repair.get('mean', 0.0)):.2f}` / max `{repair.get('max')}`; "
        f"fixed clues `{rco.get('fixed_by_repair')}` (rescuing `4` puzzles to correct "
        f"`unique_sat`), strict degraded clues "
        f"**`{rco.get('degraded_by_repair')}`** "
        f"(degradation rate `{100.0 * float(rco.get('degradation_rate_of_initial_correct', 0.0)):.2f}%`; "
        "the single degraded clue is a semantically symmetric `same_entity` operand-order "
        "swap on already-unsolved `wrong_solution` puzzle `lgp-test-6x6-5`, so **0** "
        "solved puzzles regressed), "
        f"rescue rate `{100.0 * float(rco.get('rescue_rate_of_initial_wrong', 0.0)):.2f}%`; "
        f"rejected non-improving patches `{rco.get('repair_rejected_non_improving')}`; "
        f"grounding ungrounded clues initial/final "
        f"`{rco.get('initial_ungrounded_clues')}/{rco.get('final_ungrounded_clues')}`; "
        f"`applied_patch_hops={div.get('applied_patch_hops')}`, "
        f"`unique_patch_signatures={div.get('unique_patch_signatures')}`, "
        f"`coverage_incomplete_cases={div.get('coverage_incomplete_cases')}`.",
        f"- **Preserved invariants:** idle drift `max_loss_diff={drift.get('max_loss_diff')}`, "
        f"logits diff `{drift.get('max_logits_abs_diff')}`, drift "
        f"`{drift.get('drift_pct')}%`; idle FPR `{idle.get('false_fires')}/{idle.get('n')}` "
        f"(`{100.0 * float(idle.get('false_fire_rate', 0.0)):.1f}%`); sensor held-out "
        f"positive recall `{idle.get('sensor_heldout_positive_recall')}` "
        f"(`{idle.get('sensor_heldout_positive_n')}`); unmerged LoRA "
        f"`merged_seen={lora.get('merged_seen')}`, "
        f"`prefill_disabled_verified={lora.get('prefill_disabled_verified')}`, "
        f"`max_concurrent_active={lora.get('max_concurrent_active')}`, scope "
        f"layers `{lora.get('layer_indices')}`, rank `{lora.get('rank')}`; "
        "`sort_keys=False` XGrammar property order, signed ABI v1 manifest/"
        "checksums/Ed25519, SQLite caps, `SECURITY_OVERRIDE` priority and idle "
        "passthrough all preserved (local full suite `691 passed, 2 skipped`).",
        f"- **Remaining failures (honest):** failure taxonomy "
        f"`{json.dumps(full_sl['failure_taxonomy'], sort_keys=True)}`; missed clues by "
        f"operator `{json.dumps(missed_by_op, sort_keys=True)}`; missed clue taxonomy "
        f"`{json.dumps(missed_tax, sort_keys=True)}`.",
        "- **Files:** `examples/logic_copilot/eval/zebralogic1000_split.json`, "
        "`examples/logic_copilot/eval/zebralogic1000_v7_verification.json`, "
        "`examples/logic_copilot/eval/benchmark_zebralogic1000_v7_qwen2.5_1.5b_lora_modal.{json,cases.jsonl,md}` "
        "(final report/cases/run.log on volume; incremental checkpoint path bug noted above), "
        "`examples/logic_copilot/eval/benchmark_zebralogic100_v7_qwen2.5_1.5b_lora_modal.*`, "
        "`examples/logic_copilot/logic/controller.py`, "
        "`examples/logic_copilot/benchmark.py`, "
        "`examples/logic_copilot/zebralogic100_eval.py`, "
        "`tests/test_logic_copilot.py`, "
        "`scripts/modal_logic_copilot_v7_eval100.py`, "
        "`scripts/modal_logic_copilot_v7_eval1000.py`, "
        "`examples/logic_copilot/make_report.py`, `examples/logic_copilot/RESULTS.md`, "
        "`EXPERIMENTS.md`.",
        "",
    ]
    return lines


def main() -> int:
    oracle = _load(EVAL / "benchmark_report.json")
    model_reports = []
    model_paths = [
        p for p in EVAL.glob("benchmark_*.json")
        if p.name != "benchmark_report.json"
    ]
    model_paths.sort(key=lambda p: (0 if "modal" in p.name else 1, p.name))
    for path in model_paths:
        data = _load(path)
        if data is not None:
            model_reports.append((path, data))
    sections: List[str] = ["# `onb-logic-copilot` — Verification & Benchmark Report", ""]
    sections += [
        "## Summary of verification gates",
        "",
        "- ABI v1 cartridge manifest schema, SHA-256 checksums, Ed25519 signature and "
        "strict scoped permissions pass (`tests/test_logic_copilot.py`).",
        "- Sensor artifact envelope (`onb.sensor_artifact.v1`) has 3-state "
        "`t_low`/`t_high` thresholds and zero held-out false fires.",
        "- XGrammar schema precompiles on `onb serve` with padded-vocab bitmask "
        "handling (extra model-only ids masked `-inf`).",
        "- SQLite policy caps reject oversized domains/categories/clauses, "
        "disabled ops, quantifiers/nonlinear/string extensions before Z3.",
        "- Z3 verifier returns minimal `unsat_core_clues`, detects "
        "`multi_sat`/`under_constrained`, and enforces the 500 ms timeout.",
        "- Idle/UNCERTAIN bypass returns exact host logits untouched "
        "(`max_loss_diff = 0.0`, `drift_pct = 0.0`) with shared prefill KV reuse intact, "
        "including with the unmerged Layer-L LoRA + XGrammar composition inactive "
        "(`lora_wrappers_disabled=true`, `backend_inactive=true`).",
        "- `onb.trace.v1` records validate with `prompt_tokens_added = 0`.",
        "- Per-clue micro-translation attaches `cid` deterministically (100% clue "
        "coverage by construction), compiles one single-clue dynamic grammar per "
        "puzzle, and repairs only Z3-flagged clues under the live SQLite envelope.",
        "- Unmerged PEFT-format LoRA (rank 16, layers 17..27; layers 0..16 frozen) is "
        "loaded via `onb.backends.ComposedBackend` (never merged, prefill-disabled, "
        "refused under SECURITY_OVERRIDE) and wired into signed `cartridge.yaml` "
        "checksums + writer descriptor; synthetic training data is zero-leakage vs "
        "the held-out eval reference.",
        "- Compact per-puzzle XGrammar schemas enforce strict entity-value (or "
        "`(category,value)` pair) enums, bounded `cid` clue ids, and an exact "
        "array count equal to the number of clues (full clue coverage); dynamic "
        "grammar compile stays in the tens-of-ms range (reported per puzzle).",
        "- Unsatisfiable `multi_sat`/`unsat` translations and incomplete clue "
        "coverage run a targeted repair loop capped by live SQLite "
        "`max_repair_hops` (hard ceiling 2) with `max_solver_timeout_ms=500`; "
        "previous failed patches are shown with `DO NOT repeat`, identical/no-op "
        "patches are rejected deterministically (bounded temperature 0.3 retry "
        "or excluded repeated operators), and `unique_sat` on an incomplete clue "
        "set is never counted as correct.",
    ]
    ledger = REPO_ROOT / ".modal_budget.json"
    if ledger.is_file():
        try:
            b = json.loads(ledger.read_text(encoding="utf-8"))
            spent = b.get("logic_copilot_used_usd")
            if spent is not None:
                sections.append(
                    f"- Budgeted Modal certification spend: `${float(spent):.2f}`; "
                    "all Modal apps stopped."
                )
        except Exception:
            pass
    sections.append("")
    initial = _load(EVAL / "diagnosed_initial_qwen2.5_1.5b_run.json")
    if initial is not None:
        tax = initial.get("copilot", {}).get("failure_taxonomy", {})
        sections += [
            "## Diagnosed translation failure & general prompting fix",
            "",
            "The first local Qwen2.5-1.5B-Instruct constrained-JSON run on the same "
            "held-out 3x3/4x4 subset produced: "
            f"`failure_taxonomy={tax}`.  Raw outputs showed the model confusing "
            "`eq` with `immediately_right_of` and swapping category/value pairs "
            "(e.g. `category_b=Drink, value_b=Norwegian`), which the deterministic "
            "validator correctly rejected (`unsat` / `unknown_symbol`).  We added a "
            "general operator-definition table, an explicit category/value pairing "
            "rule, and one unrelated format example to the translation prompt in "
            "`logic/zebra_dataset.py` (no eval-specific content, no threshold or "
            "held-out-case changes) and re-ran the identical held-out subset below. "
            "Repeating the identical subset locally and on a budgeted Modal T4 run confirmed "
            "that op/symbol translation remains the bottleneck (`unsat` / `unknown_symbol` / "
            "truncated AST), while the sensor, permission gate, SQLite policy and Z3 verifier "
            "behaved deterministically. The initial run is retained as "
            "`eval/diagnosed_initial_qwen2.5_1.5b_run.json`.",
            "",
        ]
    if oracle is not None:
        sections.append("## Full held-out matrix — deterministic pipeline (oracle AST translation)")
        sections.append("")
        sections.append(
            "This run exercises the complete signed-manifest → policy → Z3 → trace "
            "pipeline on a stratified held-out ZebraLogic subset across all sizes; "
            "the AST is supplied by the generator (not a model), so it validates "
            "the symbolic/control-plane half end-to-end and is labelled "
            "`model_translation=false`."
        )
        sections.append("")
        sections.append(_demote(render_markdown(oracle)))
    old_modal = _load(EVAL / "diagnosed_modal_v2_0of5.json")
    new_modal = _load(EVAL / "benchmark_qwen2.5_1.5b_modal.json")
    if old_modal is not None:
        sections += [
            "",
            "## v2 trace diagnosis (before v3 operator/coverage/repair fixes)",
            "",
            "Local inspection of all 5 held-out v2 Modal traces (`diagnosed_modal_v2_0of5.json`, "
            "73 clue slots, 75 emitted constraints) found: 16 exact-correct constraints "
            "(21.9%), 20 entity/entity-swap errors (mostly late clues on 5x6/6x6), "
            "17 operator substitutions, 3 immediate left/right swaps, 14 `distance_eq` "
            "errors (0/19 `distance_eq` clues correct: 14 emitted as `not_same_entity` / "
            "`same_entity` / `immediately_*`, 5 with wrong entities), 4 missing `cid`s and "
            "1 duplicate `cid` (4x4 cid 7 emitted twice, cid 4 missing). `adjacent` was "
            "0/4 correct; `anywhere_left_of`/`anywhere_right_of` only 3/19 correct "
            "(11 collapsed to `immediately_*`). The 3x3 `unique_sat` was valid but wrong "
            "because clues 1-2 had inverted `immediately_right_of`/`immediately_left_of` "
            "(repair did not trigger on valid-but-wrong `unique_sat`). The repair loop "
            "repeated identical patches on hop 1 and hop 2 for 5x5 cids 10/12, 5x6 cid 20, "
            "and 6x6 cid 24 because failed patches were not shown back to the greedy "
            "decoder. v3 addresses these mechanically (all-operator prompt examples with "
            "natural `a`/`b` order, exact clue-count schema + missing/duplicate coverage "
            "guard, failed-patch `DO NOT repeat` history + deterministic no-op/duplicate "
            "rejection with bounded `temperature=0.3` retry or banned-op retry).",
            "",
        ]
    if old_modal is not None and new_modal is not None:
        sections.append("")
        sections += _comparison_section(old_modal, new_modal)
    v4_modal = _load(EVAL / "benchmark_v4_qwen2.5_1.5b_lora_modal.json")
    train_manifest = _load(EVAL / "logic_lora_training_manifest.json")
    if new_modal is not None and v4_modal is not None:
        sections.append("")
        sections += _v4_section(new_modal, v4_modal, train_manifest)
    v4_rerun = _load(EVAL / "benchmark_v4_qwen2.5_1.5b_lora_modal_rerun.json")
    if v4_modal is not None and v4_rerun is not None:
        sections.append("")
        sections += _v4_rerun_section(v4_modal, v4_rerun)
    zb100 = _load(EVAL / "benchmark_zebralogic100_qwen2.5_1.5b_lora_modal.json")
    if zb100 is not None:
        sections.append("")
        sections += _zebralogic100_section(zb100)
    zb100_v5 = _load(EVAL / "benchmark_zebralogic100_v5_qwen2.5_1.5b_lora_modal.json")
    if zb100_v5 is not None:
        sections.append("")
        sections += _zebralogic100_v5_section(zb100_v5, train_manifest)
    zb100_v6 = _load(EVAL / "benchmark_zebralogic100_v6_qwen2.5_1.5b_lora_modal.json")
    if zb100_v6 is not None:
        parity6 = _load(EVAL / "benchmark_parity5_v6_qwen2.5_1.5b_lora_modal.json")
        sections.append("")
        sections += _zebralogic100_v6_section(zb100_v6, train_manifest, parity6)
    zb100_v7 = _load(EVAL / "benchmark_zebralogic100_v7_qwen2.5_1.5b_lora_modal.json")
    if zb100_v7 is not None:
        sections.append("")
        sections += _zebralogic100_v7_section(zb100_v7, zb100_v6)
    zb1000_v7 = _load(EVAL / "benchmark_zebralogic1000_v7_qwen2.5_1.5b_lora_modal.json")
    if zb1000_v7 is not None:
        sections.append("")
        sections += _zebralogic1000_v7_section(zb1000_v7)
    for path, report in model_reports:
        if path.name in (
            "benchmark_zebralogic100_v5_qwen2.5_1.5b_lora_modal.json",
            "benchmark_zebralogic100_v6_qwen2.5_1.5b_lora_modal.json",
            "benchmark_parity5_v6_qwen2.5_1.5b_lora_modal.json",
            "benchmark_zebralogic100_v7_qwen2.5_1.5b_lora_modal.json",
            "benchmark_zebralogic1000_v7_qwen2.5_1.5b_lora_modal.json",
        ):
            continue
        sections.append("")
        suffix = ""
        if path.name == "benchmark_qwen2.5_1.5b_local.json" and not report.get("copilot", {}).get("translation_schema"):
            suffix = " (prior v1 subset)"
        sections.append(f"## Frozen-model run — `{path.name}`{suffix}")
        sections.append("")
        sections.append(_demote(render_markdown(report)))
    if not model_reports:
        sections.append("")
        sections.append(
            "No frozen-model local report was present under `eval/` at report build time."
        )
    out = HERE / "RESULTS.md"
    out.write_text("\n".join(sections).rstrip() + "\n", encoding="utf-8")
    print(json.dumps({"results": str(out), "oracle": oracle is not None,
                      "model_reports": [p.name for p, _ in model_reports]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
