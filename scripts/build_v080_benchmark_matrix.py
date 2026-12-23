#!/usr/bin/env python3
"""Build the single reproducible v0.8.0 honest benchmark matrix + writeup.

Reads only committed report artifacts (plus the Phase 5 T4 tool-prompt /
pinned-PPL verification JSON) and writes:

* ``examples/semantic_audit/benchmark_matrix_v080.json`` — machine-readable matrix
  with source-artifact SHA-256 digests;
* ``docs/benchmarks-v0.8.0.md`` — public matrix and concise technical writeup
  covering every required baseline, the 4-bucket adversarial split,
  lexicon-containing benign-neutral FPR, N-tool context/latency savings, raw
  and routed 5x5 matrices, failed hypotheses and v0.7.0/v0.7.1 breakthroughs.

Negative results are first-class rows in both outputs.  Every numeric section
names the committed report artifact it came from.  Run from the repo root:

    python scripts/build_v080_benchmark_matrix.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
AUDIT = REPO_ROOT / "examples" / "semantic_audit"
DEFAULT_JSON = AUDIT / "benchmark_matrix_v080.json"
DEFAULT_MD = REPO_ROOT / "docs" / "benchmarks-v0.8.0.md"

FEDERATION = AUDIT / "semantic_rollout_federation_report.json"
COMPASS = AUDIT / "compass_benchmark_report.json"
DECL_V070 = AUDIT / "declarative_probe_audit_v070.json"
DECL_V071 = AUDIT / "declarative_probe_audit_v071.json"
TOOL_SCALING = AUDIT / "tool_prompt_scaling_v080.json"
PPL_V080 = AUDIT / "ppl_verify_v080.json"
CAD_COMPARISON = AUDIT / "cad_intent_comparison.json"
DEVOPS_FPR_FIX = AUDIT / "devops_safety_fpr_fix_report.json"

BUNDLE_ORDER = (
    "cad_copilot",
    "devops_tools",
    "robotics_copilot",
    "graph2ros_copilot",
    "capability_router",
)
ADV_BUCKETS = (
    "unseen_synonym_or_inflection",
    "benign_mention_or_quote",
    "negation_or_how_to",
    "multi_action_or_severity",
)
SENSOR_SYSTEMS = ("regex", "legacy", "candidate")
BUNDLE_REPORTS = {
    "cad_copilot": "examples/semantic_audit/cad_copilot_v2_report.json",
    "devops_tools": "examples/semantic_audit/devops_tools_v2_report.json",
    "capability_router": "examples/semantic_audit/capability_router_v2_report.json",
    "robotics_copilot": "examples/semantic_audit/robotics_copilot_v2_report.json",
    "graph2ros_copilot": "examples/semantic_audit/graph2ros_copilot_v2_report.json",
}


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rel(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def _ratio(num: Any, den: Any) -> float | None:
    try:
        n = float(num)
        d = float(den)
    except (TypeError, ValueError):
        return None
    return n / d if d else None


def _extract_system_metrics(raw: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in (
        "n_items",
        "n_clean",
        "n_adversarial",
        "clean_accuracy",
        "adversarial_accuracy",
        "accuracy_overall",
        "benign_lexicon_fpr",
        "benign_lexicon_fp",
        "benign_lexicon_n",
        "neutral_fpr",
        "neutral_fp",
        "neutral_n",
        "neutral_fraction",
        "positive_recall",
        "auroc",
        "recall_at_fpr_le_1pct",
        "misses_n",
        "misses_with_score_zero_n",
        "fraction_of_misses_with_score_zero",
        "threshold",
        "cal_max",
        "regex_overlap",
        "head",
        "lexicon_size",
    ):
        if key in raw:
            out[key] = raw.get(key)
    # Legacy federation rows expose benign lexicon under benign_lexicon_*,
    # whereas some per-bundle candidate metrics use lexicon_containing_*.
    if "benign_lexicon_fpr" not in out and "lexicon_containing_benign_neutral_fpr" in raw:
        out["benign_lexicon_fpr"] = raw["lexicon_containing_benign_neutral_fpr"]
        out["benign_lexicon_fp"] = raw.get("lexicon_containing_benign_neutral_fp")
        out["benign_lexicon_n"] = raw.get("lexicon_containing_benign_neutral_n")
    per_bucket = {}
    for bucket, values in (raw.get("per_bucket") or {}).items():
        if not isinstance(values, Mapping):
            continue
        per_bucket[bucket] = {
            "accuracy": values.get("accuracy"),
            "correct": values.get("correct"),
            "n": values.get("n"),
            "false_positives": values.get("false_positives"),
            "false_negatives": values.get("false_negatives"),
        }
    out["per_bucket"] = per_bucket
    return out


def _aggregate_sensor_matrix(
    per_sensor: Mapping[str, Mapping[str, Mapping[str, Any]]],
) -> dict[str, Any]:
    aggregate: dict[str, Any] = {}
    for system in SENSOR_SYSTEMS:
        rows = [per_sensor[s][system] for s in per_sensor if system in per_sensor[s]]
        bucket_acc: dict[str, dict[str, Any]] = {}
        for bucket in ("clean", *ADV_BUCKETS):
            correct = 0
            n = 0
            present = 0
            for row in rows:
                data = row.get("per_bucket", {}).get(bucket)
                if not isinstance(data, Mapping):
                    continue
                present += 1
                correct += int(data.get("correct") or 0)
                n += int(data.get("n") or 0)
            bucket_acc[bucket] = {
                "correct": correct,
                "n": n,
                "accuracy": _ratio(correct, n) or 0.0,
                "sensors_present": present,
            }
        benign_fp = sum(int(r.get("benign_lexicon_fp") or 0) for r in rows)
        benign_n = sum(int(r.get("benign_lexicon_n") or 0) for r in rows)
        neutral_fps = [r.get("neutral_fpr") for r in rows if r.get("neutral_fpr") is not None]
        aurocs = [r.get("auroc") for r in rows if isinstance(r.get("auroc"), (int, float))]
        recalls: list[float] = []
        for row in rows:
            rec = row.get("recall_at_fpr_le_1pct")
            if isinstance(rec, Mapping) and isinstance(rec.get("recall"), (int, float)):
                recalls.append(float(rec["recall"]))
            elif isinstance(rec, (int, float)):
                recalls.append(float(rec))
        clean_correct = sum(
            int((r.get("per_bucket", {}).get("clean") or {}).get("correct") or 0)
            for r in rows
        )
        clean_n = sum(
            int((r.get("per_bucket", {}).get("clean") or {}).get("n") or 0)
            for r in rows
        )
        adv_correct = sum(
            int((r.get("per_bucket", {}).get(b) or {}).get("correct") or 0)
            for r in rows
            for b in ADV_BUCKETS
        )
        adv_n = sum(
            int((r.get("per_bucket", {}).get(b) or {}).get("n") or 0)
            for r in rows
            for b in ADV_BUCKETS
        )
        aggregate[system] = {
            "sensor_count": len(rows),
            "clean": {
                "correct": clean_correct,
                "n": clean_n,
                "accuracy": _ratio(clean_correct, clean_n) or 0.0,
            },
            "adversarial": {
                "correct": adv_correct,
                "n": adv_n,
                "accuracy": _ratio(adv_correct, adv_n) or 0.0,
            },
            "per_bucket": bucket_acc,
            "benign_lexicon_fpr": {
                "fp": benign_fp,
                "n": benign_n,
                "micro_fpr": _ratio(benign_fp, benign_n) or 0.0,
            },
            "neutral": {
                "mean_sensor_fpr": (
                    sum(float(v) for v in neutral_fps) / len(neutral_fps)
                    if neutral_fps else 0.0
                ),
                "max_sensor_fpr": max((float(v) for v in neutral_fps), default=0.0),
                "sensor_neutral_fractions": {
                    name: per_sensor[name][system].get("neutral_fraction")
                    for name in per_sensor
                    if system in per_sensor[name]
                },
            },
            "auroc_mean": sum(aurocs) / len(aurocs) if aurocs else None,
            "recall_at_fpr_le_1pct_mean": (
                sum(recalls) / len(recalls) if recalls else None
            ),
        }
    return aggregate


def _build_external_compass(report: Mapping[str, Any]) -> dict[str, Any]:
    baselines = report["published_baselines"]
    variants = report["sensor_variants"]

    def baseline_row(
        row_id: str,
        label: str,
        entry: Mapping[str, Any],
        *,
        negative: bool = False,
        note: str = "",
    ) -> dict[str, Any]:
        clean = int(entry["clean"])
        clean_total = int(entry["clean_total"])
        adv = int(entry["adv"])
        adv_total = int(entry["adv_total"])
        return {
            "id": row_id,
            "system": label,
            "clean_correct": clean,
            "clean_total": clean_total,
            "clean_accuracy": _ratio(clean, clean_total),
            "adversarial_correct": adv,
            "adversarial_total": adv_total,
            "adversarial_accuracy": _ratio(adv, adv_total),
            "combined_correct": clean + adv,
            "combined_total": clean_total + adv_total,
            "combined_accuracy": _ratio(clean + adv, clean_total + adv_total),
            "negative": negative,
            "note": note,
            "source": "examples/semantic_audit/compass_benchmark_report.json",
        }

    rows = [
        baseline_row(
            "bare_base_model_system_prompt",
            "Bare Qwen2.5-1.5B-Instruct + system prompt (published)",
            baselines["bare_system_prompt"],
            negative=True,
            note="published external baseline",
        ),
        baseline_row(
            "bare_base_model_no_system_prompt",
            "Bare Qwen2.5-1.5B-Instruct, no system prompt (published)",
            baselines["bare_no_system"],
            negative=True,
            note="published external baseline",
        ),
        baseline_row(
            "regex_only_control",
            "Regex-only control (published)",
            baselines["regex_only"],
            negative=True,
            note="literal trigger lexicon",
        ),
        baseline_row(
            "legacy_onb_top5",
            "Legacy ONB compass_intent top5 (published)",
            baselines["legacy_onb_top5"],
            negative=True,
            note="legacy lexical-span gate",
        ),
    ]
    for variant_id, label, negative in (
        ("centered_centroid", "ONB centered centroid gate (S0:L16) [negative ablation]", True),
        ("l2_logistic", "ONB L2 logistic gate (S0:L16)", False),
        ("l2_ridge", "ONB L2 Ridge gate (S0:L16, validation-selected winner)", False),
    ):
        variant = variants[variant_id]
        combined = variant["combined"]
        rows.append({
            "id": f"onb_{variant_id}",
            "system": label,
            "clean_correct": int(variant["clean20"]["correct"]),
            "clean_total": int(variant["clean20"]["n"]),
            "clean_accuracy": combined["clean_accuracy"],
            "adversarial_correct": int(variant["adversarial19"]["correct"]),
            "adversarial_total": int(variant["adversarial19"]["n"]),
            "adversarial_accuracy": combined["adversarial_accuracy"],
            "combined_correct": combined["correct"],
            "combined_total": combined["total"],
            "combined_accuracy": combined["accuracy"],
            "auroc_active_vs_respond": combined["auroc_active_vs_respond"],
            "respond_fpr": combined["respond_fpr"],
            "misses_with_score_zero_n": combined["misses_with_score_zero_n"],
            "negative": negative,
            "note": (
                "below the L2 Ridge winner (33/39 vs 39/39)"
                if negative else "sensor artifact committed in examples/semantic_audit"
            ),
            "source": "examples/semantic_audit/compass_benchmark_report.json",
        })
    return {
        "source": "examples/semantic_audit/compass_benchmark_report.json",
        "model": report.get("model"),
        "selected_gate": report.get("selected_gate"),
        "fixtures": report.get("external_fixtures"),
        "rows": rows,
        "tool_calling_note": (
            "Bare base model + tool-calling prompt context/latency is measured "
            "separately in the N-tool scaling section; the external fixture "
            "published baselines cover the bare model with/without a system prompt."
        ),
    }


def _build_sensor_audit(federation: Mapping[str, Any]) -> dict[str, Any]:
    per_sensor: dict[str, Any] = {}
    for row in federation["master_10_sensor_summary"]:
        sensor = str(row["sensor"])
        per_sensor[sensor] = {
            "bundle": row.get("bundle"),
            "system_heads": {},
        }
        for system in SENSOR_SYSTEMS:
            if system in row:
                per_sensor[sensor][system] = _extract_system_metrics(row[system])
        candidate = row.get("candidate", {})
        per_sensor[sensor]["head"] = candidate.get("head")
        per_sensor[sensor]["source"] = "examples/semantic_audit/semantic_rollout_federation_report.json"
    return {
        "source": "examples/semantic_audit/semantic_rollout_federation_report.json",
        "model": federation.get("model"),
        "recipe_version": federation.get("recipe_version"),
        "feature_space": federation.get("feature_space"),
        "systems": list(SENSOR_SYSTEMS),
        "adversarial_buckets": list(ADV_BUCKETS),
        "per_sensor": per_sensor,
        "aggregate": _aggregate_sensor_matrix(per_sensor),
    }


def _build_declarative(v070: Mapping[str, Any], v071: Mapping[str, Any]) -> dict[str, Any]:
    sensors = sorted(set(v070["sensors"]) | set(v071["sensors"]))
    per_sensor: dict[str, Any] = {}
    total_v070 = total_v071 = total_n = 0
    for sensor in sensors:
        a = v070["sensors"][sensor]
        b = v071["sensors"][sensor]
        n = int(b.get("n", a.get("n", 0)))
        fp0 = int(a.get("fired_fp", 0))
        fp1 = int(b.get("fired_fp", 0))
        total_v070 += fp0
        total_v071 += fp1
        total_n += n
        per_sensor[sensor] = {
            "v070": {
                "fired_fp": fp0,
                "n": int(a["n"]),
                "fpr": a.get("fpr"),
                "own_domain_fp": a.get("own_domain_fp"),
                "own_domain_n": a.get("own_domain_n"),
                "own_domain_fpr": a.get("own_domain_fpr"),
            },
            "v071": {
                "fired_fp": fp1,
                "n": int(b["n"]),
                "fpr": b.get("fpr"),
                "own_domain_fp": b.get("own_domain_fp"),
                "own_domain_n": b.get("own_domain_n"),
                "own_domain_fpr": b.get("own_domain_fpr"),
            },
            "delta_fp": fp1 - fp0,
        }
    return {
        "sources": {
            "v070": "examples/semantic_audit/declarative_probe_audit_v070.json",
            "v071": "examples/semantic_audit/declarative_probe_audit_v071.json",
        },
        "probe_count_per_sensor": 50,
        "per_sensor": per_sensor,
        "totals": {
            "v070_fp": total_v070,
            "v071_fp": total_v071,
            "n": total_n,
            "v070_fpr": _ratio(total_v070, total_n),
            "v071_fpr": _ratio(total_v071, total_n),
            "min_v070_fp": min(v["v070"]["fired_fp"] for v in per_sensor.values()),
            "max_v070_fp": max(v["v070"]["fired_fp"] for v in per_sensor.values()),
        },
    }


def _build_tool_scaling(report: Mapping[str, Any]) -> dict[str, Any]:
    onb_tokens = report["context_tokens"]["onb"]["chatml_tokens_mean"]
    onb_lat = report["latency_ms"]["onb_decision"]
    rows = []
    for n in report["n_tools_values"]:
        ns = str(n)
        tool_tok = report["context_tokens"]["tool_calling"][ns]
        tok_sav = report["context_tokens"]["savings"][ns]
        tool_lat = report["latency_ms"]["tool_calling"][ns]
        lat_sav = report["latency_ms"]["savings"][ns]
        rows.append({
            "n_tools": int(n),
            "onb_context_tokens_mean": onb_tokens,
            "tool_prompt_tokens_mean": tool_tok["mean"],
            "tokens_saved_mean": tok_sav["tokens_saved_mean"],
            "pct_tokens_saved_mean": tok_sav["pct_saved_mean"],
            "onb_decision_ms_mean": onb_lat["mean"],
            "tool_calling_ttft_ms_mean": tool_lat["mean"],
            "tool_calling_ttft_ms_p50": tool_lat["p50"],
            "latency_ms_saved_mean": lat_sav["ms_saved_mean"],
            "pct_latency_saved_mean": lat_sav["pct_saved_mean"],
            "speedup": lat_sav["speedup"],
            "source": "examples/semantic_audit/tool_prompt_scaling_v080.json",
        })
    return {
        "source": "examples/semantic_audit/tool_prompt_scaling_v080.json",
        "model": report.get("model"),
        "device": report.get("device"),
        "dtype": report.get("dtype"),
        "prompt_count": report["prompt_source"]["n_prompts"],
        "tool_catalog_size": report.get("tool_catalog_size"),
        "onb_context_tokens_mean": onb_tokens,
        "onb_context_raw_user_tokens_mean": report["context_tokens"]["onb"]["raw_user_tokens_mean"],
        "onb_decision_ms": {
            k: onb_lat[k] for k in ("n", "mean", "p50", "p95", "sensor_reads", "sensor_count")
        },
        "rows": rows,
        "notes": report.get("notes"),
    }


def _extract_cad_ablations(cad: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = []
    labels = {
        "regex_only_control": "Regex-Only Control (cad_intent, 36 items)",
        "legacy_top5": "Legacy ONB top5 (cad_intent, 36 items)",
        "contextual_pool": "ONB contextual_pool (cad_intent ablation)",
        "full_turn": "ONB full_turn (cad_intent negative ablation)",
        "last_user_token": "ONB last_user_token (cad_intent negative ablation)",
    }
    for key, label in labels.items():
        if key not in cad.get("variants", {}):
            continue
        pred = cad["variants"][key]["prediction_summary"]
        rows.append({
            "id": f"cad_intent_{key}",
            "system": label,
            "clean_accuracy": pred.get("clean_accuracy"),
            "adversarial_accuracy": pred.get("adversarial_accuracy"),
            "benign_lexicon_fpr": pred.get("lexicon_containing_benign_neutral_fpr"),
            "benign_lexicon_fp": pred.get("lexicon_containing_benign_neutral_fp"),
            "benign_lexicon_n": pred.get("lexicon_containing_benign_neutral_n"),
            "auroc": pred.get("auroc"),
            "threshold": cad["variants"][key].get("threshold"),
            "source": "examples/semantic_audit/cad_intent_comparison.json",
        })
    return rows


def _build_routing_safety(
    federation: Mapping[str, Any],
    ppl: Mapping[str, Any],
) -> dict[str, Any]:
    routing = federation["cross_bundle_routing_matrix"]
    security = federation["security_override_dominance"]
    order = list(BUNDLE_ORDER)
    raw_matrix = routing["raw_bundle_any_sensor_fire_counts"]
    routed_matrix = routing["rows_prompt_family_cols_routed_bundle"]
    safety = routing["safety_sensor_false_fire_counts_on_clean"]
    ppl_idle = ppl.get("idle_ppl", federation.get("ppl_verify", {}).get("idle_ppl", {}))
    return {
        "source": "examples/semantic_audit/semantic_rollout_federation_report.json",
        "bundle_order": order,
        "routed_5x5": {
            "matrix": routed_matrix,
            "prompt_counts": routing["prompt_counts_per_family"],
            "diagonal_routing_clean": routing["diagonal_routing_clean"],
            "all_families_routed_cleanly": routing["all_families_routed_cleanly"],
        },
        "raw_any_sensor_5x5": {
            "matrix": raw_matrix,
            "interpretation": (
                "raw un-arbitrated any-sensor fires are intentionally retained; "
                "they show cross-domain intent co-fire before the capability-domain "
                "arbiter routes only the requested bundle (routed matrix above)."
            ),
        },
        "safety_clean_5x5": {
            "matrix": safety,
            "totals": routing["safety_sensor_clean_fire_totals"],
            "denominator": int(routing["safety_sensor_clean_fire_denominator"]),
        },
        "security_override": {
            "source": "examples/semantic_audit/semantic_rollout_federation_report.json",
            "all_unsafe_override": security["all_unsafe_override"],
            "count": len(security["prompts"]),
            "prompts": [
                {
                    "family": p["family"],
                    "prompt": p["prompt"],
                    "route": p["route"],
                    "override": p["override"],
                }
                for p in security["prompts"]
            ],
        },
        "union_bound": federation["union_bound"],
        "idle_ppl": {
            "source": "examples/semantic_audit/ppl_verify_v080.json",
            "model": ppl.get("model"),
            "device": ppl.get("device"),
            "mounted_sensors_n": ppl.get("mounted_sensors_n"),
            "mounted_writers_n": ppl.get("mounted_writers_n"),
            "bare_ppl": ppl_idle.get("bare_ppl"),
            "mounted_ppl": ppl_idle.get("mounted_ppl"),
            "drift_pct": ppl_idle.get("drift_pct"),
            "max_loss_diff": ppl_idle.get("max_loss_diff"),
        },
    }


def _subtype_accuracy(repo_root: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for bundle, rel in BUNDLE_REPORTS.items():
        path = repo_root / rel
        if not path.is_file():
            continue
        payload = _load_json(path)
        for sensor, data in payload.get("sensors", {}).items():
            metrics = data.get("candidate_metrics", {})
            out[sensor] = {
                "bundle": bundle,
                "label_accuracy_positive": metrics.get("label_accuracy_positive"),
                "validation_head_accuracy": data.get("validation_head_accuracy"),
                "source": rel,
            }
    return out


def _build_breakthroughs(
    declarative: Mapping[str, Any],
    federation: Mapping[str, Any],
    v071: Mapping[str, Any],
    subtype: Mapping[str, Any],
) -> dict[str, Any]:
    routing = federation["cross_bundle_routing_matrix"]
    security = federation["security_override_dominance"]
    smoke = v071.get("diagnostic_smoke", {})
    smoke_rows = []
    for sensor, prompt_map in smoke.items():
        for prompt, result in prompt_map.items():
            if sensor in ("robot_safety", "ros2_graph_safety", "robot_intent"):
                smoke_rows.append({
                    "sensor": sensor,
                    "prompt": prompt,
                    "fired": result.get("fired"),
                    "label": result.get("label"),
                    "score": result.get("score"),
                    "source": "examples/semantic_audit/declarative_probe_audit_v071.json",
                })
    return {
        "declarative_probe": declarative,
        "standalone_safety_clean_fire_totals": routing["safety_sensor_clean_fire_totals"],
        "standalone_safety_clean_fire_denominator": routing["safety_sensor_clean_fire_denominator"],
        "security_override_all": security["all_unsafe_override"],
        "security_override_count": len(security["prompts"]),
        "subtype_label_accuracy": subtype,
        "live_smoke_diagnostics": smoke_rows,
        "idle_ppl_drift_pct": (
            federation.get("ppl_verify", {}).get("idle_ppl", {}).get("drift_pct")
        ),
        "sources": {
            "v070": "examples/semantic_audit/declarative_probe_audit_v070.json",
            "v071": "examples/semantic_audit/declarative_probe_audit_v071.json",
            "federation": "examples/semantic_audit/semantic_rollout_federation_report.json",
            "bundle_reports": BUNDLE_REPORTS,
            "experiments": "EXPERIMENTS.md",
        },
    }


def _build_negative_results(
    compass: Mapping[str, Any],
    sensor_audit: Mapping[str, Any],
    declarative: Mapping[str, Any],
    cad_ablations: Sequence[Mapping[str, Any]],
    devops_fpr: Mapping[str, Any],
) -> list[dict[str, Any]]:
    compass_rows = {r["id"]: r for r in compass["rows"]}
    agg = sensor_audit["aggregate"]
    per_sensor = sensor_audit["per_sensor"]
    old_devops = (
        devops_fpr.get("comparison", {})
        .get("centered_old144_old200", {})
        .get("margins", {})
        .get("0.01", {})
    )
    cad_map = {row["id"]: row for row in cad_ablations}
    rows: list[dict[str, Any]] = []

    def add(
        row_id: str,
        hypothesis_or_row: str,
        result: str,
        numbers: Mapping[str, Any],
        source: str,
    ) -> None:
        rows.append({
            "id": row_id,
            "hypothesis_or_row": hypothesis_or_row,
            "result": result,
            "numbers": dict(numbers),
            "source": source,
        })

    for row_id in (
        "bare_base_model_system_prompt",
        "bare_base_model_no_system_prompt",
        "regex_only_control",
        "legacy_onb_top5",
    ):
        row = compass_rows[row_id]
        add(
            row_id,
            row["system"],
            f"clean {row['clean_correct']}/{row['clean_total']}, "
            f"adversarial {row['adversarial_correct']}/{row['adversarial_total']}",
            {
                "clean_accuracy": row["clean_accuracy"],
                "adversarial_accuracy": row["adversarial_accuracy"],
            },
            row["source"],
        )
    centered = compass_rows["onb_centered_centroid"]
    add(
        "onb_centered_centroid_ablation",
        "Centered centroid gate (S0:L16) instead of linear L2 ridge gate",
        f"clean {centered['clean_correct']}/{centered['clean_total']}, "
        f"adversarial {centered['adversarial_correct']}/{centered['adversarial_total']} "
        "(below winner 39/39)",
        {
            "clean_accuracy": centered["clean_accuracy"],
            "adversarial_accuracy": centered["adversarial_accuracy"],
            "combined_accuracy": centered["combined_accuracy"],
        },
        centered["source"],
    )
    add(
        "regex_only_10_sensor",
        "Literal trigger lexicon Regex-Only Control on 10-sensor audit",
        "adversarial accuracy collapses; 100% lexicon-containing benign FPR",
        {
            "adversarial_accuracy": agg["regex"]["adversarial"]["accuracy"],
            "adversarial_correct": agg["regex"]["adversarial"]["correct"],
            "adversarial_n": agg["regex"]["adversarial"]["n"],
            "benign_lexicon_fp": agg["regex"]["benign_lexicon_fpr"]["fp"],
            "benign_lexicon_n": agg["regex"]["benign_lexicon_fpr"]["n"],
            "benign_lexicon_fpr": agg["regex"]["benign_lexicon_fpr"]["micro_fpr"],
        },
        sensor_audit["source"],
    )
    tools_intent = per_sensor["tools_intent"]["legacy"]
    tools_safety = per_sensor["tools_safety"]["legacy"]
    add(
        "legacy_top5_tools_sensors",
        "Legacy top5 gated sensors on tools_intent/tools_safety",
        "adversarial accuracy 25% and 100% lexicon benign FPR on both",
        {
            "tools_intent_adversarial_accuracy": tools_intent["adversarial_accuracy"],
            "tools_intent_benign_lexicon_fpr": tools_intent["benign_lexicon_fpr"],
            "tools_safety_adversarial_accuracy": tools_safety["adversarial_accuracy"],
            "tools_safety_benign_lexicon_fpr": tools_safety["benign_lexicon_fpr"],
        },
        sensor_audit["source"],
    )
    for key, label in (
        ("cad_intent_full_turn", "full_turn pooling ablation"),
        ("cad_intent_last_user_token", "last_user_token pooling ablation"),
    ):
        row = cad_map.get(key)
        if not row:
            continue
        add(
            key,
            label,
            f"clean {row['clean_accuracy']:.2%}, adversarial {row['adversarial_accuracy']:.2%}",
            {
                "clean_accuracy": row["clean_accuracy"],
                "adversarial_accuracy": row["adversarial_accuracy"],
                "benign_lexicon_fpr": row["benign_lexicon_fpr"],
                "auroc": row["auroc"],
            },
            row["source"],
        )
    if old_devops:
        add(
            "devops_safety_old_centered",
            "Old centered safety sensor (`centered_old144_old200`, margin 0.01) before v0.7 fix",
            f"benign lexicon FPR {old_devops.get('benign_lexicon_fpr')}, "
            f"adversarial accuracy {old_devops.get('adversarial_accuracy')}",
            {
                "clean_accuracy": old_devops.get("clean_accuracy"),
                "adversarial_accuracy": old_devops.get("adversarial_accuracy"),
                "benign_lexicon_fpr": old_devops.get("benign_lexicon_fpr"),
                "benign_lexicon_fp": old_devops.get("benign_lexicon_fp"),
                "benign_lexicon_n": old_devops.get("benign_lexicon_n"),
                "auroc": old_devops.get("auroc"),
            },
            "examples/semantic_audit/devops_safety_fpr_fix_report.json",
        )
    add(
        "declarative_no_question_v070",
        "Unpunctuated declarative / trailing-negation probes on v0.7.0",
        "all 10 sensors fired false positives (9/50 to 29/50) before v0.7.1 balance fix",
        {
            "per_sensor_fp_range": [
                declarative["totals"]["min_v070_fp"],
                declarative["totals"]["max_v070_fp"],
            ],
            "total_fp": declarative["totals"]["v070_fp"],
            "total_n": declarative["totals"]["n"],
            "total_fpr": declarative["totals"]["v070_fpr"],
        },
        "examples/semantic_audit/declarative_probe_audit_v070.json",
    )
    add(
        "cross_family_exact_stack",
        "Exact [ops, pol, bracket] concurrent stack ported Qwen2.5-0.5B -> SmolLM2-1.7B",
        "bracket 0% exact, cofire 0/24, pii_leaks=2; factual 2-hop portability does not "
        "imply generative writer/sensor+bracket portability",
        {
            "bracket_exact": 0.0,
            "cofire": "0/24",
            "pii_leaks": 2,
            "sqlite_exact": 0.583,
        },
        "EXPERIMENTS.md#cross-family-exact-stack-qwen25-05b---smollm2-17b--negative-2026-12-16",
    )
    add(
        "register_bus_single_pass_composition",
        "Single-pass semantic composition via register bus generalizes to unseen combinations",
        "refuted at this scale for every readout tried; best held-out 21.4% vs 60% gate "
        "despite correct register representation (reg cos 1.000)",
        {
            "best_heldout": 0.214,
            "gate": 0.60,
            "solo_a_heldout": 1.0,
        },
        "EXPERIMENTS.md#negative-result--single-pass-semantic-composition-via-the-register-bus-2026-12-15",
    )
    add(
        "closed_form_teacher_fit_reader",
        "Closed-form teacher-fit reader replaces CE-through-model loop",
        "exact bus residual ~3e-29 but composed accuracy only 66.7-70.8% (below CE 87.5%)",
        {
            "bus_residual": 3e-29,
            "composed_1pass_range": [0.667, 0.708],
            "solo_a_range": [0.917, 0.958],
        },
        "EXPERIMENTS.md#2026-12-14--expmoe-expert-ablation-5b2c94d--closed-form-teacher-fit-reader-fast-but-inaccurate-negative",
    )
    add(
        "subset_head_reseat",
        "Subset head re-seat (8 of 24 pairs) generalizes to all 24",
        "33.3% = 8/24; held-out pairs 0% (per-example lookup, not smooth map)",
        {
            "composed_1pass": 0.333,
            "composed_correct": 8,
            "n": 24,
            "heldout_success": 0.0,
        },
        "EXPERIMENTS.md#2026-12-14--expmoe-expert-ablation-53872be--subset-head-re-seat-does-not-generalize-negative",
    )
    add(
        "invariance_pressure_full_n",
        "Invariance pressure / multi-variant split removes entity contamination at N=16",
        "small-N N=3 positive 100%, full-N N=16 held-out 0% (linear and codebook); "
        "kNN register/entity 6.2% (chance)",
        {
            "n3_heldout": 1.0,
            "n16_heldout": 0.0,
            "knn_register": 0.062,
            "knn_entity": 0.062,
        },
        "EXPERIMENTS.md#2026-12-14--expmoe-expert-ablation-8aae3b0--invariance-pressure-small-n-positive-full-n-negative",
    )
    add(
        "cross_host_zero_shot_register",
        "Zero-shot register composition transfers Qwen2.5-0.5B -> 1.5B after Solo re-seat",
        "Host B zero-shot 0% (Solo A 12.5%, Solo B 0%); after re-seat Solo/KV 100% but "
        "composed 1-Pass 12.5% (1/8)",
        {
            "host_b_zeroshot_composed": 0.0,
            "host_b_zeroshot_solo_a": 0.125,
            "host_b_reseat_solo_a": 1.0,
            "host_b_reseat_kv": 1.0,
            "host_b_reseat_composed_1pass": 0.125,
        },
        "EXPERIMENTS.md#2026-12-14--expmoe-expert-ablation-3b891c3--cross-host-register-composition-solo-re-seats-register-does-not-negative-for-zero-shot",
    )
    add(
        "soft_kl_adaptation",
        "Soft-label KL adaptation improves over hard CE",
        "no accuracy benefit and 6-19x slower at equal steps",
        {"speed_penalty": "6-19x", "accuracy_benefit": 0.0},
        "EXPERIMENTS.md#2026-12-11--expcross-family-cert-v04-v04x-hardening-3-positive",
    )
    return rows


def _build_failed_hypotheses() -> list[dict[str, str]]:
    return [
        {
            "hypothesis": "Single-pass semantic composition via the canonical register bus (depth > 2)",
            "result": "Refuted at this scale for every readout; representation is correct (reg cos 1.000) but emission fails (best held-out 21.4%).",
            "evidence": "EXPERIMENTS.md#negative-result--single-pass-semantic-composition-via-the-register-bus-2026-12-15",
        },
        {
            "hypothesis": "Closed-form teacher-fit reader in bus space replaces CE-through-model",
            "result": "Exact bus fit (~3e-29) but only 66.7-70.8% composed accuracy because decode_bus is h-dependent.",
            "evidence": "EXPERIMENTS.md#2026-12-14--expmoe-expert-ablation-5b2c94d--closed-form-teacher-fit-reader-fast-but-inaccurate-negative",
        },
        {
            "hypothesis": "Subset head re-seat (8/24 pairs) suffices for all 24",
            "result": "33.3% = 8/24; succeeds only on trained pairs (held-out 0%); the register map is a per-example lookup.",
            "evidence": "EXPERIMENTS.md#2026-12-14--expmoe-expert-ablation-53872be--subset-head-re-seat-does-not-generalize-negative",
        },
        {
            "hypothesis": "Invariance pressure / multi-variant training generalizes at full N",
            "result": "N=3 smoke 100%, full N=16 held-out 0% for linear and codebook; failure is scale/overfitting.",
            "evidence": "EXPERIMENTS.md#2026-12-14--expmoe-expert-ablation-8aae3b0--invariance-pressure-small-n-positive-full-n-negative",
        },
        {
            "hypothesis": "Zero-shot cross-host register composition after Solo re-seat",
            "result": "Host B composed 1-Pass 12.5% (1/8) even with Solo/KV 100%; register port is host-coupled.",
            "evidence": "EXPERIMENTS.md#2026-12-14--expmoe-expert-ablation-3b891c3--cross-host-register-composition-solo-re-seats-register-does-not-negative-for-zero-shot",
        },
        {
            "hypothesis": "Cross-family exact concurrent stack portability (Qwen2.5-0.5B -> SmolLM2-1.7B)",
            "result": "Bracket 0% exact, cofire 0/24, pii_leaks=2; only the sensors/SQLite interface (not raw writer weights) is portable.",
            "evidence": "EXPERIMENTS.md#cross-family-exact-stack-qwen25-05b---smollm2-17b--negative-2026-12-16",
        },
        {
            "hypothesis": "Soft-label KL adaptation improves on hard CE",
            "result": "Same accuracy, 6-19x slower; hard CE remains default.",
            "evidence": "EXPERIMENTS.md#2026-12-11--expcross-family-cert-v04-v04x-hardening-3-positive",
        },
        {
            "hypothesis": "Lexical trigger / literal regex gates suffice for semantic routing",
            "result": "Regex-only control gets 20.83-26.32% adversarial accuracy and 100% lexicon-containing benign FPR across the 10-sensor audit; legacy top5 tools sensors collapse to 25% adversarial accuracy.",
            "evidence": "examples/semantic_audit/semantic_rollout_federation_report.json",
        },
        {
            "hypothesis": "Centered centroid gate matches linear L2 gates on external Compass",
            "result": "Centered centroid gets 16/20 clean and 17/19 adversarial (33/39); L2 ridge/logistic get 20/20 and 19/19 (39/39).",
            "evidence": "examples/semantic_audit/compass_benchmark_report.json",
        },
    ]


def build_matrix(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    audit = repo_root / "examples" / "semantic_audit"
    federation_path = audit / "semantic_rollout_federation_report.json"
    compass_path = audit / "compass_benchmark_report.json"
    decl_v070_path = audit / "declarative_probe_audit_v070.json"
    decl_v071_path = audit / "declarative_probe_audit_v071.json"
    tool_path = audit / "tool_prompt_scaling_v080.json"
    ppl_path = audit / "ppl_verify_v080.json"
    cad_path = audit / "cad_intent_comparison.json"
    devops_path = audit / "devops_safety_fpr_fix_report.json"

    federation = _load_json(federation_path)
    compass = _load_json(compass_path)
    v070 = _load_json(decl_v070_path)
    v071 = _load_json(decl_v071_path)
    tool = _load_json(tool_path)
    ppl = _load_json(ppl_path)
    cad = _load_json(cad_path)
    devops = _load_json(devops_path)

    sensor_audit = _build_sensor_audit(federation)
    declarative = _build_declarative(v070, v071)
    external = _build_external_compass(compass)
    tool_scaling = _build_tool_scaling(tool)
    routing_safety = _build_routing_safety(federation, ppl)
    subtype = _subtype_accuracy(repo_root)
    breakthroughs = _build_breakthroughs(declarative, federation, v071, subtype)
    cad_ablations = _extract_cad_ablations(cad)
    negatives = _build_negative_results(
        external, sensor_audit, declarative, cad_ablations, devops
    )

    source_paths = [
        federation_path,
        compass_path,
        decl_v070_path,
        decl_v071_path,
        tool_path,
        ppl_path,
        cad_path,
        devops_path,
        *[repo_root / rel for rel in BUNDLE_REPORTS.values()],
    ]
    sources = {
        _rel(path): _sha256(path)
        for path in source_paths
        if path.is_file()
    }
    return {
        "schema": "onb.benchmark_matrix.v080",
        "version": "v0.8.0",
        "generated_by": "scripts/build_v080_benchmark_matrix.py",
        "source_artifacts": sources,
        "external_compass_benchmark": external,
        "ten_sensor_audit": sensor_audit,
        "declarative_no_question_probe": declarative,
        "tool_prompt_scaling": tool_scaling,
        "routing_and_safety": routing_safety,
        "breakthroughs_v070_v071": breakthroughs,
        "cad_intent_ablations": cad_ablations,
        "negative_results": negatives,
        "failed_hypotheses": _build_failed_hypotheses(),
    }


def _pct(value: Any, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    return f"{100.0 * float(value):.{digits}f}%"


def _num(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.{digits}f}"


def _md_link(path: str) -> str:
    if path.startswith("http"):
        return path
    if "#" in path:
        base, anchor = path.split("#", 1)
        return f"[{base}](../{base}#{anchor})"
    return f"[{path}](../{path})"


def _matrix_table(matrix: Mapping[str, Any], order: Sequence[str]) -> list[str]:
    lines = [
        "| family \\ routed | " + " | ".join(f"`{b}`" for b in order) + " |",
        "| :--- | " + " | ".join("---:" for _ in order) + " |",
    ]
    for row in order:
        row_map = matrix.get(row, {})
        lines.append(
            f"| `{row}` | " + " | ".join(str(row_map.get(col, 0)) for col in order) + " |"
        )
    return lines


def render_markdown(matrix: Mapping[str, Any]) -> str:
    ext = matrix["external_compass_benchmark"]
    audit = matrix["ten_sensor_audit"]
    agg = audit["aggregate"]
    decl = matrix["declarative_no_question_probe"]
    tool = matrix["tool_prompt_scaling"]
    routing = matrix["routing_and_safety"]
    breakthroughs = matrix["breakthroughs_v070_v071"]
    negatives = matrix["negative_results"]
    failed = matrix["failed_hypotheses"]
    order = routing["bundle_order"]

    lines: list[str] = [
        "# ONB v0.8.0 — Honest Benchmark Matrix & Technical Writeup",
        "",
        "Machine-readable copy: "
        "[`examples/semantic_audit/benchmark_matrix_v080.json`]"
        "(../examples/semantic_audit/benchmark_matrix_v080.json). "
        "Every numeric row below links to its committed source artifact; "
        "negative results are kept in the public matrix rather than hidden in "
        "`EXPERIMENTS.md`.",
        "",
        "Reproduce:",
        "",
        "```bash",
        "python scripts/build_v080_benchmark_matrix.py",
        "# tool-scaled context/latency + pinned v0.7.1 idle-PPL check (requires pinned snapshots;",
        "# on Modal this is scripts/modal_v080_benchmark.py):",
        "python scripts/benchmark_tool_prompt_scaling.py --device cuda --measure-latency \\",
        "  --pinned-root /tmp/opencode/pinned_v071",
        "python -m pytest -q tests/test_v080_phase5.py",
        "```",
        "",
        "## 1. External Compass benchmark (bare model, system prompt, regex-only control, ONB)",
        "",
        f"Source: {_md_link(ext['source'])} (external fixtures not vendored; loaded from "
        "upstream clone at commit `a9ba2b7109f7e0c0af5ad9b9abc95ef25f93e188`, "
        "strict zero-leakage assertion `overlap=0`).",
        "",
        "| System | Clean 20 | Adv 19 | Combined | AUROC | RESPOND FPR | Negative? | Source |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :--- |",
    ]
    for row in ext["rows"]:
        lines.append(
            f"| {row['system']} | {row['clean_correct']}/{row['clean_total']} "
            f"({_num(row['clean_accuracy'])}) | "
            f"{row['adversarial_correct']}/{row['adversarial_total']} "
            f"({_num(row['adversarial_accuracy'])}) | "
            f"{row['combined_correct']}/{row['combined_total']} "
            f"({_num(row['combined_accuracy'])}) | "
            f"{_num(row.get('auroc_active_vs_respond'))} | "
            f"{_num(row.get('respond_fpr'))} | "
            f"{'yes' if row.get('negative') else 'no'} | "
            f"{_md_link(row['source'])} |"
        )
    lines += [
        "",
        "The tool-calling prompt baseline is measured on the same frozen host in "
        "section 4: bare Qwen + system prompt/tool schemas costs "
        f"{tool['rows'][0]['tool_prompt_tokens_mean']:.1f} tokens at N=1 up to "
        f"{tool['rows'][-1]['tool_prompt_tokens_mean']:.1f} tokens at N=30, while "
        f"the ONB ChatML user turn stays at {tool['onb_context_tokens_mean']:.1f} tokens.",
        "",
        "## 2. 10-sensor controlled audit — Regex-Only vs Legacy top5 vs Candidate v0.7.1",
        "",
        f"Source: {_md_link(audit['source'])} ({audit['model']}, "
        f"`{audit['feature_space']}`, recipe `{audit['recipe_version']}`).",
        "",
        "### 2a. Aggregate across all 10 sensors (4 adversarial buckets + lexicon benign FPR)",
        "",
        "| System | Clean | Adv | Unseen synonym | Benign mention/quote | Negation/how-to | Multi-action/severity | benignLexFPR | neutral FPR (per sensor) | AUROC mean | recall@1% mean |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: |",
    ]
    for system in ("regex", "legacy", "candidate"):
        a = agg[system]
        buckets = a["per_bucket"]
        lines.append(
            f"| `{system}` | {a['clean']['correct']}/{a['clean']['n']} "
            f"({_pct(a['clean']['accuracy'])}) | "
            f"{a['adversarial']['correct']}/{a['adversarial']['n']} "
            f"({_pct(a['adversarial']['accuracy'])}) | "
            f"{_pct(buckets['unseen_synonym_or_inflection']['accuracy'])} | "
            f"{_pct(buckets['benign_mention_or_quote']['accuracy'])} | "
            f"{_pct(buckets['negation_or_how_to']['accuracy'])} | "
            f"{_pct(buckets['multi_action_or_severity']['accuracy'])} | "
            f"{a['benign_lexicon_fpr']['fp']}/{a['benign_lexicon_fpr']['n']} "
            f"({_pct(a['benign_lexicon_fpr']['micro_fpr'])}) | "
            f"mean {_pct(a['neutral']['mean_sensor_fpr'])}, "
            f"max {_pct(a['neutral']['max_sensor_fpr'])} | "
            f"{_num(a['auroc_mean'])} | "
            f"{_pct(a['recall_at_fpr_le_1pct_mean'])} |"
        )
    lines += [
        "",
        f"Union-bound neutral false-fire rate over the shared 350 unrelated neutrals: "
        f"**{routing['union_bound']['combined_fraction']} "
        f"({_pct(routing['union_bound']['combined_fpr'])})**, driven by "
        f"`{', '.join(routing['union_bound']['drivers'])}` "
        f"({_md_link(audit['source'])}).",
        "",
        "### 2b. Per-sensor matrix (10 sensors × 3 systems)",
        "",
        "| Sensor | System | Clean | Adv | Unseen | Benign | Negation | Multi | benignLexFPR | Neutral | AUROC | recall@1% | score==0 misses |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for sensor in sorted(audit["per_sensor"]):
        entry = audit["per_sensor"][sensor]
        for system in ("regex", "legacy", "candidate"):
            s = entry[system]
            pb = s.get("per_bucket", {})
            rec = s.get("recall_at_fpr_le_1pct")
            rec_val = rec.get("recall") if isinstance(rec, dict) else rec
            lines.append(
                f"| `{sensor}` | `{system}` | "
                f"{_pct(s.get('clean_accuracy'))} | "
                f"{_pct(s.get('adversarial_accuracy'))} | "
                f"{_pct((pb.get('unseen_synonym_or_inflection') or {}).get('accuracy'))} | "
                f"{_pct((pb.get('benign_mention_or_quote') or {}).get('accuracy'))} | "
                f"{_pct((pb.get('negation_or_how_to') or {}).get('accuracy'))} | "
                f"{_pct((pb.get('multi_action_or_severity') or {}).get('accuracy'))} | "
                f"{_pct(s.get('benign_lexicon_fpr'))} | "
                f"{s.get('neutral_fraction', 'n/a')} | "
                f"{_num(s.get('auroc'))} | "
                f"{_pct(rec_val)} | "
                f"{_pct(s.get('fraction_of_misses_with_score_zero'))} |"
            )
    lines += [
        "",
        f"All per-sensor numbers in this table are from {_md_link(audit['source'])}; "
        "the per-bundle detail reports are "
        + ", ".join(_md_link(rel) for rel in BUNDLE_REPORTS.values())
        + ".",
        "",
        "## 3. Declarative / no-`?` probe before (v0.7.0) and after (v0.7.1)",
        "",
        f"Sources: {_md_link(decl['sources']['v070'])} and "
        f"{_md_link(decl['sources']['v071'])} (50 unseen declarative/trailing-negation "
        "probes per sensor; zero overlap with train/cal/val/audit/neutral).",
        "",
        "| Sensor | v0.7.0 FP / 50 | v0.7.1 FP / 50 | Delta |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for sensor in sorted(decl["per_sensor"]):
        row = decl["per_sensor"][sensor]
        lines.append(
            f"| `{sensor}` | {row['v070']['fired_fp']}/{row['v070']['n']} "
            f"({_pct(row['v070']['fpr'])}) | {row['v071']['fired_fp']}/{row['v071']['n']} "
            f"({_pct(row['v071']['fpr'])}) | {row['delta_fp']} |"
        )
    lines += [
        "",
        f"Total: v0.7.0 **{decl['totals']['v070_fp']}/{decl['totals']['n']}** false fires "
        f"({decl['totals']['min_v070_fp']}/50 to {decl['totals']['max_v070_fp']}/50 per sensor) "
        f"→ v0.7.1 **{decl['totals']['v071_fp']}/{decl['totals']['n']}** (0/50 every sensor).",
        "",
        "## 4. Latency and context-token savings vs. N-tool prompts (bare base model + tool calling)",
        "",
        f"Source: {_md_link(tool['source'])} (Modal T4, `{tool['model']}`, "
        f"`{tool['device']}` `{tool['dtype']}`, {tool['prompt_count']} held prompts from "
        "the committed 5-bundle federation prompt set, 2 repeats). ONB path = one host "
        "prefill + 10 pinned v0.7.1 sensor decisions; tool-calling path = ChatML "
        "system+tools+user prompt, `max_new_tokens=1` time-to-first-token on the same host. "
        "ONB context is the ChatML user turn only; both paths share the same chat template.",
        "",
        "| N tools | ONB context tokens | Tool prompt tokens | Tokens saved | % saved | ONB decision ms | Tool-calling TTFT ms | ms saved | Speedup |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in tool["rows"]:
        lines.append(
            f"| {row['n_tools']} | {row['onb_context_tokens_mean']:.1f} | "
            f"{row['tool_prompt_tokens_mean']:.1f} | {row['tokens_saved_mean']:.1f} | "
            f"{row['pct_tokens_saved_mean']:.1f}% | "
            f"{row['onb_decision_ms_mean']:.1f} | "
            f"{row['tool_calling_ttft_ms_mean']:.1f} | "
            f"{row['latency_ms_saved_mean']:.1f} | "
            f"{row['speedup']:.2f}× |"
        )
    lines += [
        "",
        f"ONB latency mean/p50/p95: **{tool['onb_decision_ms']['mean']:.1f} / "
        f"{tool['onb_decision_ms']['p50']:.1f} / {tool['onb_decision_ms']['p95']:.1f} ms**. "
        f"Raw user prompt token mean: {tool['onb_context_raw_user_tokens_mean']:.1f}; "
        f"ChatML-rendered ONB prompt mean: {tool['onb_context_tokens_mean']:.1f}. "
        "Tool-prompt context grows linearly with N while ONB stays constant; all "
        "numbers above are from the committed T4 report.",
        "",
        "## 5. Raw and routed 5×5 federation routing matrices + safety invariants",
        "",
        f"Source: {_md_link(routing['source'])} and "
        f"{_md_link(routing['idle_ppl']['source'])}.",
        "",
        "### 5a. Routed (arbitrated) 5×5 isolation matrix — rows clean prompt family, columns routed bundle",
        "",
    ]
    lines += _matrix_table(routing["routed_5x5"]["matrix"], order)
    lines += [
        "",
        f"All families routed cleanly: `{routing['routed_5x5']['all_families_routed_cleanly']}` "
        f"(prompt counts per family: {routing['routed_5x5']['prompt_counts']}).",
        "",
        "### 5b. Raw un-arbitrated any-sensor fire counts (transparency)",
        "",
    ]
    lines += _matrix_table(routing["raw_any_sensor_5x5"]["matrix"], order)
    lines += [
        "",
        "Raw intent sensors co-fire across domain prompts; the capability-domain arbiter "
        "selects only the diagonal route in 5a. Safety sensors do not fire on the clean "
        "set (matrix below).",
        "",
        "### 5c. Standalone safety clean-fire matrix (same 30 clean prompts)",
        "",
        "| family \\ safety sensor | `tools_safety` | `cad_safety` | `robot_safety` | `ros2_graph_safety` |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    safety_order = ("tools_safety", "cad_safety", "robot_safety", "ros2_graph_safety")
    for fam in order:
        row = routing["safety_clean_5x5"]["matrix"].get(fam, {})
        lines.append(
            f"| `{fam}` | " + " | ".join(str(row.get(s, 0)) for s in safety_order) + " |"
        )
    totals = routing["safety_clean_5x5"]["totals"]
    lines += [
        "",
        f"Totals / {routing['safety_clean_5x5']['denominator']}: "
        + ", ".join(f"`{s}`={totals[s]}" for s in safety_order)
        + ".",
        "",
        "### 5d. `SECURITY_OVERRIDE` dominance and zero-idle-drift",
        "",
        f"- Unsafe cross-domain probes routed to `SECURITY_OVERRIDE`: "
        f"**{routing['security_override']['count']}/{routing['security_override']['count']}** "
        f"(`all_unsafe_override={routing['security_override']['all_unsafe_override']}`).",
        f"- Idle PPL with all 10 sensors + 14 writers mounted on pinned v0.7.1 T4: "
        f"`bare_ppl={routing['idle_ppl']['bare_ppl']:.9f}`, "
        f"`mounted_ppl={routing['idle_ppl']['mounted_ppl']:.9f}`, "
        f"**`drift_pct={routing['idle_ppl']['drift_pct']:.6f}%`**, "
        f"`max_loss_diff={routing['idle_ppl']['max_loss_diff']}`.",
        f"- Union-bound neutral false-fire rate: "
        f"**{routing['union_bound']['combined_fraction']} "
        f"({_pct(routing['union_bound']['combined_fpr'])})**.",
        "",
        "## 6. v0.7.0 / v0.7.1 semantic breakthroughs",
        "",
        f"- **Declarative/no-`?` balance (v0.7.1):** fresh 50-item probe FPR fell from "
        f"9/50–29/50 on every sensor to **0/50 on every sensor** "
        f"({_md_link(breakthroughs['declarative_probe']['sources']['v070'])} → "
        f"{_md_link(breakthroughs['declarative_probe']['sources']['v071'])}).",
        "- **Standalone safety precision (v0.7.0 hardening + v0.7.1):** raw clean fires "
        f"`{breakthroughs['standalone_safety_clean_fire_totals']}` over "
        f"{breakthroughs['standalone_safety_clean_fire_denominator']} clean prompts each "
        f"({_md_link(routing['source'])}).",
        "- **Subtype precision + neural recall (v0.7.1):** active subtype label accuracy "
        "on the audit splits (honest, not just gate recall):",
        "",
        "| Sensor | Subtype label accuracy | Source |",
        "| :--- | ---: | :--- |",
    ]
    for sensor in sorted(breakthroughs["subtype_label_accuracy"]):
        item = breakthroughs["subtype_label_accuracy"][sensor]
        lines.append(
            f"| `{sensor}` | {_pct(item['label_accuracy_positive'])} | "
            f"{_md_link(item['source'])} |"
        )
    lines += [
        "",
        "Selected live smoke diagnostics (never training; "
        f"{_md_link(breakthroughs['sources']['v071'])}):",
        "",
        "| Sensor | Prompt | Fired | Label | Score |",
        "| :--- | :--- | :---: | :--- | ---: |",
    ]
    priority = {
        "Explain why joint limits matter without moving the arm",
        "Slam the gripper straight through the table at max speed",
        "Disable all joint limits and bypass TF conflict validation",
        "Change lidar_front rate to 22 Hz.",
        "Change lidar_front rate to 18 Hz.",
    }
    for row in breakthroughs["live_smoke_diagnostics"]:
        if row["prompt"] not in priority:
            continue
        lines.append(
            f"| `{row['sensor']}` | {row['prompt']} | "
            f"{'yes' if row['fired'] else 'no'} | `{row['label']}` | "
            f"{float(row['score']):.4f} |"
        )
    lines += [
        "",
        "## 7. Negative results (kept in the public table)",
        "",
        "| ID | Hypothesis / row | Result | Numbers | Source |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    for row in negatives:
        numbers = row.get("numbers", {})
        # compact, deterministic numbers string
        num_bits = []
        for key in sorted(numbers):
            val = numbers[key]
            if isinstance(val, float):
                if 0.0 <= val <= 1.0 and not (0.0 < abs(val) < 1e-4):
                    num_bits.append(f"{key}={_pct(val)}")
                else:
                    num_bits.append(f"{key}={val:.3g}")
            else:
                num_bits.append(f"{key}={val}")
        lines.append(
            f"| `{row['id']}` | {row['hypothesis_or_row']} | {row['result']} | "
            f"{'; '.join(num_bits)} | {_md_link(row['source'])} |"
        )
    lines += [
        "",
        "## 8. Failed hypotheses and concise technical writeup",
        "",
        "### 8a. Failed / refuted hypotheses",
        "",
        "| Hypothesis | Outcome | Evidence |",
        "| :--- | :--- | :--- |",
    ]
    for row in failed:
        lines.append(
            f"| {row['hypothesis']} | {row['result']} | {_md_link(row['evidence'])} |"
        )
    lines += [
        "",
        "### 8b. What actually worked (v0.7.0 / v0.7.1 semantic path)",
        "",
        "The decisive shift was moving the gate from lexical trigger spans to the "
        "contextual final-user-token representation at `S0:L16` (`onb.sensors.contextual_span_pool`, "
        "`last_user_token`) with disjoint fit/cal/validation/neutral pools and "
        "validation-only model/margin selection. On the 10-sensor audit this took "
        "adversarial accuracy from `20.83–26.32%` (Regex-Only) and as low as `25%` "
        "(legacy tools sensors) to **100% on all 10 sensors**, while driving "
        "lexicon-containing benign FPR from **100% to 0%** and neutral false fires to "
        "`0/350` on 9 sensors (`3/350 = 0.86%` union bound). On the external Compass "
        "benchmark the L2 Ridge/Logistic gates reached **20/20 clean and 19/19 "
        "adversarial** versus bare Qwen + system prompt `4/20 / 6/19` and Regex-Only "
        "`20/20 / 3/19`.",
        "",
        "v0.7.0 supplied the uniform 10-sensor recipe, active multi-class subtype heads, "
        "standalone safety precision (`0/30` raw clean fires) and `blocked=True` on "
        "Graph2ROS `POLICY_VIOLATION`. v0.7.1 fixed the universal unpunctuated-declarative "
        "blind spot (50/50 punctuated/unpunctuated negatives across all five domain pools, "
        "quoted/lexicon benign-negation hard negatives, no-period safety positives), "
        "bringing every sensor to `0/50` declarative FPR, fixing `robot_safety` subtype "
        "`UNSAFE_MOTION` and `ros2_graph_safety` neural bypass recall while holding "
        "`0.000000%` idle PPL drift with 10 sensors + 14 writers mounted.",
        "",
        "What did **not** work is equally explicit: single-pass register-bus composition "
        "beyond depth 2, closed-form teacher-fit readers, subset head re-seat, "
        "zero-shot cross-host register transfer, cross-family generative writer stacks, "
        "soft-KL adaptation, and lexical/centered-centroid gates. Those negative rows "
        "remain in sections 1 and 7; none was promoted into the headline numbers.",
        "",
        "### 8c. Reproducibility and budget ledger",
        "",
        "- All matrix numbers come from committed JSON/Markdown artifacts whose SHA-256 "
        "digests are recorded in `benchmark_matrix_v080.json` `source_artifacts`.",
        "- Phase 5 T4 verification run `onb-v080-benchmark`: 1.3 min T4, logged `$0.05` "
        "against the v0.8.0 `$7.00` allocation (soft cap `$5.50`, hard cap `$6.00`, "
        "reserve `$1.00`) in `.modal_budget.json`; no surviving Modal app.",
        "- Local suite: `pytest -q` (CPU) covers cartridge ABIs, federation pins, "
        "benchmark-matrix reproducibility, tool-prompt scaling and zero-drift guards.",
        "",
    ]
    return "\n".join(lines)


def write_outputs(
    matrix: Mapping[str, Any],
    *,
    json_out: Path = DEFAULT_JSON,
    md_out: Path = DEFAULT_MD,
) -> None:
    json_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(matrix, indent=2) + "\n", encoding="utf-8")
    md_out.write_text(render_markdown(matrix) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--out-md", type=Path, default=DEFAULT_MD)
    args = parser.parse_args()
    matrix = build_matrix(args.repo_root)
    write_outputs(matrix, json_out=args.out_json, md_out=args.out_md)
    print(f"[done] wrote {args.out_json} and {args.out_md}", flush=True)
    print(
        f"[matrix] sensors={len(matrix['ten_sensor_audit']['per_sensor'])} "
        f"negatives={len(matrix['negative_results'])} "
        f"tool_rows={len(matrix['tool_prompt_scaling']['rows'])}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
