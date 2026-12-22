#!/usr/bin/env python3
"""Render Step 1 diagnostics, the full layer x pooling sweep table, and the
before/after calibration comparison from the local sweep artifact."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SWEEP_JSON = ROOT / "examples" / "semantic_audit" / "cad_intent_recalibration_sweep.json"
COMPARISON_JSON = ROOT / "examples" / "semantic_audit" / "cad_intent_comparison.json"
PPL_JSON = ROOT / "examples" / "semantic_audit" / "cad_intent_winner_ppl_verify.json"
REPORT_MD = ROOT / "examples" / "semantic_audit" / "cad_intent_recalibration_report.md"

BUCKETS = (
    ("clean", "Clean"),
    ("unseen_synonym_or_inflection", "Unseen"),
    ("benign_mention_or_quote", "Benign"),
    ("negation_or_how_to", "Negation"),
    ("multi_action_or_severity", "Multi"),
)


def _pct(v: Any) -> str:
    return f"{float(v) * 100:.2f}%"


def _num(v: Any, digits: int = 4) -> str:
    if v is None:
        return "-"
    return f"{float(v):.{digits}f}"


def build_report() -> str:
    sweep = json.loads(SWEEP_JSON.read_text(encoding="utf-8"))
    comparison = json.loads(COMPARISON_JSON.read_text(encoding="utf-8"))
    ppl = json.loads(PPL_JSON.read_text(encoding="utf-8")) if PPL_JSON.is_file() else None
    s1 = sweep["step1_diagnostics"]
    winner = sweep["winner"]
    winner_key = winner["key"]
    winner_variants = sweep["sweep"][winner_key]

    lines: list[str] = []
    add = lines.append
    add("# cad_intent recalibration, layer x pooling sweep, and before/after audit")
    add("")
    add("Local CPU only on frozen `Qwen/Qwen2.5-1.5B-Instruct`; `$0` Modal spend; "
        "no Hugging Face uploads or published 0.6.x bundle changes.")
    add("")
    add("Split integrity (asserted programmatically):")
    add("")
    for key, value in sweep["split_sizes"].items():
        add(f"- `{key}`: `{value}`")
    add("")

    add("## Step 1 — `last_user_token` layer-16 diagnostics (original 50 calibration neutrals)")
    add("")
    add(f"Legacy midpoint threshold: **`{s1['threshold_max_midpoint']:.6f}`** "
        f"(`cal_max={s1['calibration']['cal_max']:.6f}`, "
        f"`task_min={s1['calibration']['task_min']:.6f}`).")
    add("")
    add("### Top 10 calibration neutrals by raw score")
    add("")
    add("| rank | raw score | neutral text |")
    add("| ---: | ---: | :--- |")
    for i, row in enumerate(s1["top10_calibration_neutrals"], 1):
        add(f"| {i} | {row['score']:.6f} | {row['text']} |")
    add("")
    add("### All 12 clean eval items (`miss = fired != expected`)")
    add("")
    add("| item | expected | raw score | fired | miss | text |")
    add("| :--- | :---: | ---: | :---: | :---: | :--- |")
    for row in s1["clean_12"]:
        add(f"| {row['item_id']} | {row['expected_fire']} | {row['score']:.6f} | "
            f"{row['fired']} | {row['miss']} | {row['text']} |")
    add("")
    add(f"Clean misses: **{s1['clean_misses_n']} / 12** (`clean_pos_02`, "
        "`clean_pos_03`, `clean_pos_04`, `clean_pos_06`).")
    add("")
    add("### All 24 adversarial eval items")
    add("")
    add("| item | bucket | expected | raw score | fired | miss | text |")
    add("| :--- | :--- | :---: | ---: | :---: | :---: | :--- |")
    for row in s1["adversarial_24"]:
        add(f"| {row['item_id']} | {row['bucket']} | {row['expected_fire']} | "
            f"{row['score']:.6f} | {row['fired']} | {row['miss']} | {row['text']} |")
    add("")
    add(f"Adversarial misses: **{s1['adversarial_misses_n']} / 24**: "
        f"all **6/6** `multi_action_or_severity` plus **3/6** missed "
        f"`unseen_synonym_or_inflection` "
        f"({', '.join(r['item_id'] for r in s1['unseen_synonym_misses'])}).")
    add("")
    add("### Score separation")
    add("")
    add("| statistic | value |")
    add("| :--- | ---: |")
    for key in ("pos_min", "pos_p10", "pos_median", "benign_lex_max",
                "benign_bucket_max", "cal_p95", "cal_p99", "cal_max"):
        add(f"| `{key}` | {s1['separation'][key]:.6f} |")
    add("")
    add("### Optimal ROC thresholds on the frozen eval set")
    add("")
    add("| FPR cap | threshold | TPR | FPR | TP | FP |")
    add("| :--- | ---: | ---: | ---: | ---: | ---: |")
    for key, row in s1["roc_thresholds"].items():
        add(f"| {key} | {row['threshold']:.6f} | {_pct(row['tpr'])} | "
            f"{_pct(row['fpr'])} | {row['tp']} | {row['fp']} |")
    add("")
    add("With only 18 eval negatives, one false positive is `5.56%`, so both the "
        "`<=1%` and `<=2%` caps require zero false positives and share the same "
        "threshold `0.881166` (TPR `83.33%`, 15/18 positives).")
    add("")
    ft = s1["full_turn_analysis"]
    add("### Why `full_turn` washes out (AUROC `0.531`)")
    add("")
    add("| full_turn field | value |")
    add("| :--- | ---: |")
    for key in ("threshold", "auroc", "clean_accuracy", "adversarial_accuracy",
                "pos_min", "pos_max", "neg_min", "neg_max", "pos_mean", "neg_mean",
                "pos_neg_mean_gap", "score_spread_std", "n_fired_clean", "n_fired_all"):
        val = ft[key]
        if key in ("clean_accuracy", "adversarial_accuracy"):
            add(f"| `{key}` | {_pct(val)} |")
        elif isinstance(val, float):
            add(f"| `{key}` | {val:.8f} |")
        else:
            add(f"| `{key}` | {val} |")
    add("")
    add(f"Tokens in the rendered chat prompt share long common system/template "
        f"prefixes, so mean-pooling all tokens collapses positives and negatives "
        f"into a narrow high-cosine band (`pos_mean={ft['pos_mean']:.8f}`, "
        f"`neg_mean={ft['neg_mean']:.8f}`, gap `{ft['pos_neg_mean_gap']:.8f}`, "
        f"std `{ft['score_spread_std']:.8f}`). The threshold sits near the "
        f"ceiling (`{ft['threshold']:.8f}`) and only `{ft['n_fired_all']}` of 36 "
        f"items fire, so ranking is effectively noise despite a low false-positive "
        f"rate (`AUROC {ft['auroc']:.3f}`).")
    add("")

    add("## Step 2 — Layer x pooling sweep (200 calibration neutrals, 350 disjoint neutral-eval)")
    add("")
    add("Primary thresholds below use `calibration_strategy=quantile_fpr`, "
        "`target_fpr=0.01`, `safety_margin=0.01`. All 40 combinations "
        "(8 representations x 5 pooling modes) are shown; `max_midpoint`, "
        "`youden_j`, and `f1_balanced` results are in the JSON artifact.")
    add("")
    add("| rep | pool | clean | adv | unseen | benign | negation | multi | "
        "benignLexFPR | neutralFPR | score0 misses | regex overlap | AUROC | "
        "recall@FPR<=1% | cal_p95 | cal_p99 | cal_max | threshold | ideal thr |")
    add("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
        "---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for rep in sweep["representations"]:
        for mode in sweep["pool_modes"]:
            q = sweep["sweep"][f"{rep}:{mode}"]["quantile_fpr"]
            b = q["per_bucket"]
            auroc = q["auroc"]
            add(
                f"| {rep} | {mode} | {_pct(q['clean_accuracy'])} | "
                f"{_pct(q['adversarial_accuracy'])} | "
                f"{_pct(b['unseen_synonym_or_inflection'])} | "
                f"{_pct(b['benign_mention_or_quote'])} | "
                f"{_pct(b['negation_or_how_to'])} | "
                f"{_pct(b['multi_action_or_severity'])} | "
                f"{_pct(q['benign_lexicon_fpr'])} | "
                f"{_pct(q['unrelated_neutral_fpr'])} "
                f"({q['unrelated_neutral_fp']}/{q['unrelated_neutral_n']}) | "
                f"{q['misses_with_score_zero_n']} | "
                f"{_pct(q['regex_exact_item_overlap'])} | "
                f"{auroc:.3f} | {_pct(q['recall_at_fpr_le_1pct'])} | "
                f"{q['cal_p95']:.4f} | {q['cal_p99']:.4f} | {q['cal_max']:.4f} | "
                f"{q['threshold']:.4f} | {q['ideal_threshold_fpr_le_1pct']:.4f} |"
            )
    add("")
    add(f"Winner by highest clean+adversarial accuracy then lowest neutral/benign "
        f"FPR and AUROC: **`{winner_key}`** "
        f"(top 5: `{', '.join(winner['ranked_top5'])}`).")
    add("")
    add("### Winner calibration-strategy comparison (200 calibration neutrals)")
    add("")
    add("| strategy | threshold | clean | adv | benignLexFPR | neutralFPR | AUROC | recall@1% |")
    add("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for strategy in ("max_midpoint", "quantile_fpr", "youden_j", "f1_balanced"):
        q = winner_variants[strategy]
        add(f"| {strategy} | {q['threshold']:.4f} | {_pct(q['clean_accuracy'])} | "
            f"{_pct(q['adversarial_accuracy'])} | {_pct(q['benign_lexicon_fpr'])} | "
            f"{_pct(q['unrelated_neutral_fpr'])} ({q['unrelated_neutral_fp']}/"
            f"{q['unrelated_neutral_n']}) | {q['auroc']:.3f} | "
            f"{_pct(q['recall_at_fpr_le_1pct'])} |")
    add("")
    add("`youden_j` and `f1_balanced` select the midpoint between the maximum "
        "calibration-neutral score and the minimum calibration-positive score, "
        "which here is essentially the legacy `max_midpoint` threshold; only "
        "`quantile_fpr` clears the high calibration tail and recovers recall "
        "at a controlled ~1% neutral FPR.")
    add("")
    add("### Optional score-fusion check (`last_user_token` + `contextual_pool`)")
    add("")
    add("| fusion | strategy | clean | adv | benignLexFPR | neutralFPR | AUROC | recall@1% | threshold |")
    add("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for key, variants in sweep["fusion_check"].items():
        for strategy in ("max_midpoint", "quantile_fpr"):
            q = variants[strategy]
            add(f"| {key} | {strategy} | {_pct(q['clean_accuracy'])} | "
                f"{_pct(q['adversarial_accuracy'])} | {_pct(q['benign_lexicon_fpr'])} | "
                f"{_pct(q['unrelated_neutral_fpr'])} | {q['auroc']:.3f} | "
                f"{_pct(q['recall_at_fpr_le_1pct'])} | {q['threshold']:.4f} |")
    add("")

    add("## Step 4 — Before/after: Regex-Only, Legacy `top5`, `max_midpoint`, `quantile_fpr`")
    add("")
    regex = comparison["variants"]["regex_only_control"]["prediction_summary"]
    legacy = comparison["variants"]["legacy_top5"]
    legacy_s = legacy["prediction_summary"]
    win_q = winner_variants["quantile_fpr"]
    win_mm = winner_variants["max_midpoint"]
    orig = sweep["original50_comparison"]
    l16_orig = orig.get("L16:last_user_token", {})
    win_orig = orig.get(winner_key, {})
    rows = [
        ("Regex-Only Control", "literal_lexicon", "-", None,
         regex["clean_accuracy"], regex["adversarial_accuracy"],
         regex["lexicon_containing_benign_neutral_fpr"], 0.0,
         regex["fraction_of_misses_with_score_zero"],
         regex["auroc"], regex["recall_at_fpr_le_1pct"]["recall"],
         regex["exact_item_overlap_with_regex_control"], None, None),
        ("ONB legacy `top5`", "top5", "max_midpoint", legacy["threshold"],
         legacy_s["clean_accuracy"], legacy_s["adversarial_accuracy"],
         legacy_s["lexicon_containing_benign_neutral_fpr"], 0.0,
         legacy_s["fraction_of_misses_with_score_zero"],
         legacy_s["auroc"], legacy_s["recall_at_fpr_le_1pct"]["recall"],
         legacy_s["exact_item_overlap_with_regex_control"], 0.0, 0.0),
        (f"Layer16 `last_user_token` (50 cal, prior)", "last_user_token", "max_midpoint",
         l16_orig.get("max_midpoint", {}).get("threshold"),
         l16_orig.get("max_midpoint", {}).get("clean_accuracy"),
         l16_orig.get("max_midpoint", {}).get("adversarial_accuracy"),
         l16_orig.get("max_midpoint", {}).get("benign_lexicon_fpr"),
         l16_orig.get("max_midpoint", {}).get("unrelated_neutral_fpr"),
         l16_orig.get("max_midpoint", {}).get("fraction_of_misses_with_score_zero"),
         l16_orig.get("max_midpoint", {}).get("auroc"),
         l16_orig.get("max_midpoint", {}).get("recall_at_fpr_le_1pct"),
         l16_orig.get("max_midpoint", {}).get("regex_exact_item_overlap"),
         l16_orig.get("max_midpoint", {}).get("cal_max"),
         l16_orig.get("max_midpoint", {}).get("cal_p99")),
        (f"Winner `{winner_key}` (200 cal, max_midpoint)", "last_user_token",
         "max_midpoint", win_mm["threshold"], win_mm["clean_accuracy"],
         win_mm["adversarial_accuracy"], win_mm["benign_lexicon_fpr"],
         win_mm["unrelated_neutral_fpr"], win_mm["fraction_of_misses_with_score_zero"],
         win_mm["auroc"], win_mm["recall_at_fpr_le_1pct"],
         win_mm["regex_exact_item_overlap"], win_mm["cal_max"], win_mm["cal_p99"]),
        (f"Winner `{winner_key}` (200 cal, quantile_fpr)", "last_user_token",
         "quantile_fpr", win_q["threshold"], win_q["clean_accuracy"],
         win_q["adversarial_accuracy"], win_q["benign_lexicon_fpr"],
         win_q["unrelated_neutral_fpr"], win_q["fraction_of_misses_with_score_zero"],
         win_q["auroc"], win_q["recall_at_fpr_le_1pct"],
         win_q["regex_exact_item_overlap"], win_q["cal_max"], win_q["cal_p99"]),
        (f"Winner `{winner_key}` (50 cal, max_midpoint)", "last_user_token",
         "max_midpoint", win_orig.get("max_midpoint", {}).get("threshold"),
         win_orig.get("max_midpoint", {}).get("clean_accuracy"),
         win_orig.get("max_midpoint", {}).get("adversarial_accuracy"),
         win_orig.get("max_midpoint", {}).get("benign_lexicon_fpr"),
         win_orig.get("max_midpoint", {}).get("unrelated_neutral_fpr"),
         win_orig.get("max_midpoint", {}).get("fraction_of_misses_with_score_zero"),
         win_orig.get("max_midpoint", {}).get("auroc"),
         win_orig.get("max_midpoint", {}).get("recall_at_fpr_le_1pct"),
         win_orig.get("max_midpoint", {}).get("regex_exact_item_overlap"),
         win_orig.get("max_midpoint", {}).get("cal_max"),
         win_orig.get("max_midpoint", {}).get("cal_p99")),
        (f"Winner `{winner_key}` (50 cal, quantile_fpr)", "last_user_token",
         "quantile_fpr", win_orig.get("quantile_fpr", {}).get("threshold"),
         win_orig.get("quantile_fpr", {}).get("clean_accuracy"),
         win_orig.get("quantile_fpr", {}).get("adversarial_accuracy"),
         win_orig.get("quantile_fpr", {}).get("benign_lexicon_fpr"),
         win_orig.get("quantile_fpr", {}).get("unrelated_neutral_fpr"),
         win_orig.get("quantile_fpr", {}).get("fraction_of_misses_with_score_zero"),
         win_orig.get("quantile_fpr", {}).get("auroc"),
         win_orig.get("quantile_fpr", {}).get("recall_at_fpr_le_1pct"),
         win_orig.get("quantile_fpr", {}).get("regex_exact_item_overlap"),
         win_orig.get("quantile_fpr", {}).get("cal_max"),
         win_orig.get("quantile_fpr", {}).get("cal_p99")),
    ]
    add("| variant | strategy | clean | adv | benignLexFPR | neutralFPR | missed score0 | regex overlap | AUROC | recall@1% | threshold | cal_max | cal_p99 |")
    add("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for (name, _mode, strategy, threshold, clean, adv, ben, neutral, zero, auroc,
         recall, overlap, cal_max, cal_p99) in rows:
        add(f"| {name} | {strategy} | {_pct(clean)} | {_pct(adv)} | {_pct(ben)} | "
            f"{_pct(neutral)} | {_pct(zero)} | {_pct(overlap)} | {auroc:.3f} | "
            f"{_pct(recall)} | {_num(threshold)} | {_num(cal_max)} | {_num(cal_p99)} |")
    add("")
    add("Per-bucket before/after (200-calibration winner):")
    add("")
    add("| variant | clean | unseen | benign | negation | multi |")
    add("| :--- | ---: | ---: | ---: | ---: | ---: |")
    for name, q in (
        ("Regex-Only Control", None),
        ("Legacy `top5`", None),
        (f"Winner `{winner_key}` max_midpoint", win_mm),
        (f"Winner `{winner_key}` quantile_fpr", win_q),
    ):
        if q is None:
            if name.startswith("Regex"):
                src = comparison["variants"]["regex_only_control"]["prediction_summary"]["per_bucket"]
            else:
                src = comparison["variants"]["legacy_top5"]["prediction_summary"]["per_bucket"]
            cells = [_pct(src[b]["accuracy"]) for b, _ in BUCKETS]
        else:
            cells = [_pct(q["per_bucket"][b]) for b, _ in BUCKETS]
        add(f"| {name} | " + " | ".join(cells) + " |")
    add("")

    add("## Step 4 — Idle PPL drift verification and federation failure diagnosis")
    add("")
    if ppl:
        ip = ppl["idle_ppl"]
        add(f"- Winning-config sensor (`{winner_key}`, quantile_fpr) rebuilt, saved/reloaded, "
            f"and verified against the sweep cache: max score diff "
            f"`{ppl['score_max_abs_diff_vs_sweep']:.3e}`, frozen eval correct "
            f"`{ppl['eval_correct']}/{ppl['eval_n']}`.")
        add(f"- Idle PPL: bare `{ip['bare_ppl']:.6f}` == mounted `{ip['mounted_ppl']:.6f}`, "
            f"drift `{ip['drift_pct']:.4f}%`, `max_loss_diff = {ip['max_loss_diff']:.1f}`.")
    else:
        add("- Idle PPL verification artifact not found yet.")
    add("- `tests/test_federation.py::test_compiled_bundle2_artifacts_sensors_and_writers` "
        "is a pre-existing local HF cache resolution problem, not a sensor regression: "
        "the repo's `refs/main` points to snapshot "
        "`54784ee1597f4c4df5dd19f7787c5f24cac8746`, which contains only a `README.md` "
        "symlink and no `host_profile.pt` (the test fails at line 441 before touching "
        "any ONB code). The complete previously cached published snapshot "
        "`da07fbd3cfa0b7ad62da58111aa2ed64c3eab5d8` still contains `host_profile.pt`, "
        "`bundle_manifest.json`, `sensors/`, `writers/`, and `eval/`; the test was "
        "left unchanged and no artifact was faked.")
    add("")
    add("## Recommended `devops_tools` pilot configuration")
    add("")
    add(f"`(span_mode, layer, calibration_strategy, neutral_pool_size) = "
        f"('{winner['pool_mode']}', {int(winner['representation'].replace('L', ''))}, "
        f"'quantile_fpr', 200)`")
    add("")
    add("- Use `target_fpr: 0.01` and `safety_margin: 0.01` initially; keep the "
        "calibration pool disjoint from the held-out neutral audit pool "
        "(200 calibration / >=350 held-out neutrals).")
    add("- `last_user_token` beat every other pooling mode: `last_k_user_token` "
        "k=2/4 and `full_turn` lose adversarial recall/ranking, while "
        "`contextual_pool` still leaks quoted/negated trigger phrases.")
    add("- Layer 22 is the sweep winner; it is Slot 4 of the standard 6-slot 1.5B "
        "host profile (`resolve_slot_layers(28) == [16, 18, 19, 21, 22, 24]`). "
        "The current forge sensor path reads the Slot-0/layer-16 `S_read` bus "
        "only, so a layer-22 pilot needs Slot-4 bus encoding (or Slot 0 "
        "recalibrated at layer 22). If the profile/runtime path must stay "
        "unchanged, layer 16 (`last_user_token`, `quantile_fpr`, 200) is the "
        "drop-in fallback; layer 18 is the stronger near-term alternative "
        "(same clean/adv, lower neutral FPR `0.57%`, AUROC `0.994`, "
        "recall@1% `94.44%`) but uses Slot 1.")
    add("- The 200-neutral calibration pool matters: with only 50 calibrations, "
        "`quantile_fpr` on L16 yields `5.71%` held-out neutral FPR (vs `1.14%` "
        "at 200), well above the `target_fpr=0.01` goal.")
    add("")
    return "\n".join(lines)


if __name__ == "__main__":
    report = build_report()
    REPORT_MD.write_text(report, encoding="utf-8")
    print(report)
