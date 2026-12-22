#!/usr/bin/env python3
"""Controlled semantic-vs-regex sensor comparison on frozen Qwen2.5-1.5B-Instruct.

This script compares, on the same frozen model and held-out items:

* a literal trigger-lexicon Regex-Only Control,
* the legacy lexical-span-gated ONB sensor (``span_mode=top5``), and
* opt-in contextual ONB sensors (``contextual_pool``, ``full_turn``,
  ``last_user_token``, plus a benign-hard-negative calibration variant).

No evaluation item is used for training, calibration, or injected calibration
hard negatives.  The frozen held-out set lives in
``examples/semantic_audit/cad_intent_eval.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from examples.cad_copilot import build_student as bs  # noqa: E402
from examples.cad_copilot import dataset_gen as dg  # noqa: E402
from onb import forge as fg  # noqa: E402
from onb.anchors import PPL_EVAL_TEXTS  # noqa: E402
from onb.chat import (  # noqa: E402
    char_spans_to_token_indices,
    render_chat_prompt,
    shift_char_spans,
    token_offsets,
)
from onb.semantic_audit import (  # noqa: E402
    ALL_BUCKETS,
    AuditItem,
    RegexOnlyControl,
    audit_predictions,
    format_audit_summary,
)
from onb.subspaces import resolve_slot_layers  # noqa: E402

DEFAULT_EVAL = ROOT / "examples" / "semantic_audit" / "cad_intent_eval.json"
DEFAULT_OUT = ROOT / "examples" / "semantic_audit" / "cad_intent_comparison.json"
DEFAULT_CACHE = Path("/tmp/opencode/cad_intent_features_layer16.pt")
CLOSED_LABELS = {"NONE", "CLEAN", "IDLE", "NEGATIVE", "SAFE", "BENIGN"}


class _StopForward(Exception):
    pass


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _term_pattern(term: str) -> re.Pattern[str]:
    parts = [re.escape(part) for part in term.strip().split()]
    return re.compile(r"(?<!\w)" + r"\s+".join(parts) + r"(?!\w)", re.I)


def find_trigger_span(prompt: str, triggers: Sequence[str]) -> tuple[int, int] | None:
    """Earliest, then longest, word-boundary trigger span (dataset_gen semantics)."""
    best: tuple[tuple[int, int, str], tuple[int, int]] | None = None
    for trigger in triggers:
        match = _term_pattern(trigger).search(prompt)
        if match is None:
            continue
        start, end = match.span()
        key = (start, -(end - start), trigger.casefold())
        if best is None or key < best[0]:
            best = (key, (start, end))
    return None if best is None else best[1]


def collect_train_triggers(train_examples: Sequence[Any]) -> list[str]:
    triggers: list[str] = []
    seen: set[str] = set()
    for ex in train_examples:
        for span in ex.trigger_spans:
            term = ex.text[span[0]:span[1]].strip()
            key = term.casefold()
            if len(key) >= 2 and key not in seen:
                seen.add(key)
                triggers.append(term)
    return triggers


def token_indices_for_prompt(
    tokenizer: Any,
    prompt: str,
    triggers: Sequence[str],
    *,
    use_chat_template: bool = True,
) -> tuple[int, ...]:
    span = find_trigger_span(prompt, triggers)
    if span is None:
        return ()
    rendered = render_chat_prompt(
        tokenizer, prompt, use_chat_template=use_chat_template
    )
    shifted = shift_char_spans(prompt, rendered, [span])
    offsets = token_offsets(tokenizer, rendered)
    return tuple(char_spans_to_token_indices(shifted, offsets))


def build_hard_negatives(
    active_train: Sequence[Any],
    calibration: Sequence[Any],
    eval_texts: Sequence[str],
    *,
    count: int = 8,
) -> list[Any]:
    """Use forge's benign hard-negative injector without touching eval items."""
    sensor_labels = tuple(sorted({ex.label for ex in active_train}))
    spec = fg.ForgeSpec(
        name="cad_intent_semantic_audit",
        base_model="Qwen/Qwen2.5-1.5B-Instruct",
        sensors=(
            fg.SensorSpec(
                name="cad_intent",
                active_labels=sensor_labels,
                negative_labels=("NONE",),
                examples=tuple(
                    fg.ForgeExample(
                        example_id=ex.example_id,
                        text=ex.text,
                        label=ex.label,
                        spans=tuple(ex.trigger_spans),
                        split=ex.split,
                        category=ex.category,
                    )
                    for ex in active_train
                ),
            ),
        ),
        neutrals=fg.NeutralSpec(
            calibration_count=len(calibration) + count,
            eval_count=0,
            inject_hard_negatives=True,
            hard_negative_count=count,
        ),
    )
    used = {fg._normalize_text_key(ex.text) for ex in active_train}
    used.update(fg._normalize_text_key(ex.text) for ex in calibration)
    used.update(fg._normalize_text_key(text) for text in eval_texts)
    injected: list[fg.ForgeExample] = []
    fg._inject_benign_hard_negatives(spec, injected, used)
    out: list[Any] = []
    for i, ex in enumerate(injected):
        if fg._normalize_text_key(ex.text) in {fg._normalize_text_key(t) for t in eval_texts}:
            raise RuntimeError("leakage: injected hard negative equals an eval item")
        out.append(dg.Example(
            example_id=f"audit_hard_negative_{i:03d}",
            task="cad_intent",
            label="NONE",
            text=ex.text,
            trigger_spans=(),
            split="calibration",
            category="benign_hard_negative",
        ))
    return out


@torch.no_grad()
def extract_layer_features(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    *,
    layer_idx: int,
    device: str,
    batch_size: int = 8,
) -> dict[str, torch.Tensor]:
    """Extract layer-``layer_idx`` hidden states for uniquely rendered prompts."""
    model.eval()
    layers = model.model.layers
    unique_prompts = list(dict.fromkeys(prompts))
    rendered = {
        p: render_chat_prompt(tokenizer, p, use_chat_template=True)
        for p in unique_prompts
    }
    lengths = {
        p: len(tokenizer(rendered[p], add_special_tokens=False).input_ids)
        for p in unique_prompts
    }
    ordered = sorted(unique_prompts, key=lambda p: lengths[p])

    saved_padding = getattr(tokenizer, "padding_side", "right")
    added_pad = False
    if getattr(tokenizer, "pad_token", None) is None:
        tokenizer.pad_token = tokenizer.eos_token
        added_pad = True
    tokenizer.padding_side = "left"

    features: dict[str, torch.Tensor] = {}
    t0 = time.time()
    try:
        for start in range(0, len(ordered), batch_size):
            batch = ordered[start:start + batch_size]
            texts = [rendered[p] for p in batch]
            enc = tokenizer(texts, return_tensors="pt", padding=True).to(device)
            cap: dict[str, torch.Tensor] = {}

            def hook(_mod, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                cap["h"] = h.detach().float().cpu()
                raise _StopForward

            handle = layers[layer_idx].register_forward_hook(hook)
            try:
                model.model(
                    input_ids=enc.input_ids,
                    attention_mask=enc.attention_mask,
                )
            except _StopForward:
                pass
            finally:
                handle.remove()
            h = cap["h"]
            attn_lengths = enc.attention_mask.sum(dim=1).tolist()
            for prompt, row, length in zip(batch, h, attn_lengths):
                L = int(length)
                if L != lengths[prompt]:
                    raise RuntimeError(
                        f"length mismatch for {prompt!r}: encoded {L} vs {lengths[prompt]}"
                    )
                features[prompt] = row[-L:].clone().contiguous()
            done = min(start + batch_size, len(ordered))
            elapsed = time.time() - t0
            print(
                f"[features] {done}/{len(ordered)} prompts "
                f"({elapsed:.1f}s, {elapsed / max(1, done) * len(ordered):.1f}s total est)",
                flush=True,
            )
    finally:
        tokenizer.padding_side = saved_padding
        if added_pad:
            tokenizer.pad_token = None
    return features


@torch.no_grad()
def idle_ppl(model: Any, tokenizer: Any, device: str) -> tuple[float, list[float]]:
    model.eval()
    losses: list[float] = []
    for txt in PPL_EVAL_TEXTS:
        enc = tokenizer(txt, return_tensors="pt").to(device)
        loss = model(**enc, labels=enc.input_ids).loss.item()
        losses.append(float(loss))
    return math.exp(sum(losses) / len(losses)), losses


def _summarize_audit(result: Mapping[str, Any]) -> dict[str, Any]:
    sensor = result["sensor"]
    return {
        "accuracy_overall": sensor["accuracy_overall"],
        "clean_accuracy": sensor["clean_accuracy"],
        "adversarial_accuracy": sensor["adversarial_accuracy"],
        "per_bucket": sensor["per_bucket"],
        "lexicon_containing_benign_neutral_fpr": (
            sensor["lexicon_containing_benign_neutral_fpr"]
        ),
        "lexicon_containing_benign_neutral_fp": (
            sensor["lexicon_containing_benign_neutral_fp"]
        ),
        "lexicon_containing_benign_neutral_n": (
            sensor["lexicon_containing_benign_neutral_n"]
        ),
        "misses_n": sensor["misses_n"],
        "fraction_of_misses_with_score_zero": (
            sensor["fraction_of_misses_with_score_zero"]
        ),
        "misses_with_score_zero_n": sensor["misses_with_score_zero_n"],
        "auroc": sensor["auroc"],
        "recall_at_fpr_le_1pct": sensor["recall_at_fpr_le_1pct"],
        "exact_item_overlap_with_regex_control": result[
            "exact_item_overlap_with_regex_control"
        ],
        "overlap": result["overlap"],
        "rows": sensor["rows"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--eval", type=Path, default=DEFAULT_EVAL)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--sensor-steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()

    eval_path = args.eval.resolve()
    eval_data = json.loads(eval_path.read_text(encoding="utf-8"))
    eval_sha = _sha256_file(eval_path)
    items = [
        AuditItem(
            item_id=str(raw["item_id"]),
            text=str(raw["text"]),
            expected_fire=bool(raw["expected_fire"]),
            bucket=str(raw["bucket"]),
            lexicon_contains=raw.get("lexicon_contains"),
            metadata={"expected_label": raw.get("expected_label", "")},
        )
        for raw in eval_data["items"]
    ]
    if len({item.item_id for item in items}) != len(items):
        raise ValueError("duplicate eval item_id")
    missing_buckets = set(ALL_BUCKETS) - {item.bucket for item in items}
    if missing_buckets:
        raise ValueError(f"eval set missing buckets: {sorted(missing_buckets)}")

    bundle = dg.generate_dataset()
    active_train = [ex for ex in bundle.intent_train if ex.label != "NONE"]
    sensor_labels = tuple(sorted({ex.label for ex in active_train}))
    calibration = list(bundle.calibration_neutrals)
    eval_texts = [item.text for item in items]

    train_triggers = collect_train_triggers(active_train)
    all_known_triggers: list[str] = []
    for label_data in dg.INTENT_TRIGGERS.values():
        for split in ("train", "heldout"):
            for trig in label_data.get(split, ()):
                if trig.casefold() not in {t.casefold() for t in all_known_triggers}:
                    all_known_triggers.append(trig)
    control = RegexOnlyControl(train_triggers)
    known_control = RegexOnlyControl(all_known_triggers)

    # Leakage and benchmark-construction invariants.
    train_texts = {ex.text.strip().casefold() for ex in bundle.intent_train}
    cal_texts = {ex.text.strip().casefold() for ex in calibration}
    eval_norm = {t.strip().casefold() for t in eval_texts}
    overlap = (train_texts | cal_texts) & eval_norm
    if overlap:
        raise RuntimeError(f"leakage: eval overlaps train/calibration: {sorted(overlap)[:3]}")
    for item in items:
        lex = control.contains_lexicon(item.text)
        if item.bucket == "unseen_synonym_or_inflection" and item.expected_fire:
            if known_control.contains_lexicon(item.text):
                raise RuntimeError(
                    f"unseen item {item.item_id} still contains a known trigger phrase"
                )
        if item.bucket in {"benign_mention_or_quote", "negation_or_how_to"}:
            if not lex:
                raise RuntimeError(
                    f"benign adversarial item {item.item_id} lacks a training lexicon phrase"
                )
        if item.bucket == "clean" and item.expected_fire and not lex:
            raise RuntimeError(f"clean positive {item.item_id} lacks a training trigger")

    hard_negatives = build_hard_negatives(
        active_train, calibration, eval_texts, count=8
    )
    if not hard_negatives:
        raise RuntimeError("expected injected calibration hard negatives")
    hard_norm = {ex.text.strip().casefold() for ex in hard_negatives}
    if hard_norm & eval_norm:
        raise RuntimeError("leakage: calibration hard negative overlaps eval item")

    print(f"[setup] eval={eval_path} sha256={eval_sha[:12]} items={len(items)}")
    print(
        f"[setup] train_positives={len(active_train)} calibration={len(calibration)} "
        f"injected_hard_negatives={len(hard_negatives)} "
        f"train_triggers={len(train_triggers)} labels={list(sensor_labels)}"
    )

    # Load frozen host model (local cache if available).
    tokenizer, model = bs.load_host(args.model, args.device, torch.float32)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    tokenizer.padding_side = "left"

    all_prompts: list[str] = []
    all_prompts.extend(ex.text for ex in active_train)
    all_prompts.extend(ex.text for ex in calibration)
    all_prompts.extend(ex.text for ex in hard_negatives)
    all_prompts.extend(eval_texts)
    layer_idx = resolve_slot_layers(len(model.model.layers))[0]
    needed = list(dict.fromkeys(all_prompts))
    features: dict[str, torch.Tensor] = {}
    if args.cache.is_file() and not args.no_cache:
        cached = torch.load(str(args.cache), map_location="cpu", weights_only=False)
        if cached.get("layer_idx") == layer_idx and cached.get("model") == args.model:
            features = {
                k: v for k, v in cached.get("features", {}).items() if k in set(needed)
            }
            print(f"[features] reused {len(features)}/{len(needed)} cached prompts")
    missing = [p for p in needed if p not in features]
    if missing:
        print(
            f"[features] extracting layer-{layer_idx} hidden states on {args.device} "
            f"for {len(missing)} prompts"
        )
        extracted = extract_layer_features(
            model,
            tokenizer,
            missing,
            layer_idx=layer_idx,
            device=args.device,
            batch_size=args.batch_size,
        )
        features.update(extracted)
        args.cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model": args.model,
                "layer_idx": layer_idx,
                "prompts": needed,
                "features": features,
            },
            str(args.cache),
        )

    # Bare idle PPL before any sensor is created/mounted.
    print("[ppl] measuring bare idle PPL ...", flush=True)
    ppl_bare, losses_bare = idle_ppl(model, tokenizer, args.device)
    print(f"[ppl] bare={ppl_bare:.4f}", flush=True)

    # Span maps for active training positives and token indices for eval items.
    span_maps = bs.map_example_spans(tokenizer, active_train, use_chat_template=True)
    for ex in active_train:
        if not span_maps[ex.example_id].token_indices:
            raise RuntimeError(f"training example {ex.example_id} mapped to no tokens")
    eval_token_indices = {
        item.text: token_indices_for_prompt(tokenizer, item.text, train_triggers)
        for item in items
    }
    tail_offset = bs.user_turn_tail_offset(
        tokenizer, active_train[0].text, use_chat_template=True
    )
    print(f"[setup] last_user_token tail_offset={tail_offset}")

    variants: dict[str, dict[str, Any]] = {}
    sensors: list[Any] = []

    def compile_variant(
        name: str,
        mode: str,
        cal_neutrals: Sequence[Any],
    ) -> dict[str, Any]:
        sensor = bs.compile_span_sensor(
            f"cad_intent_{name}",
            active_train,
            sensor_labels,
            features,
            span_maps,
            closed_label="NONE",
            calibration_neutrals=cal_neutrals,
            heldout_neutrals=(),
            span_mode=mode,
            steps=args.sensor_steps,
            seed=0,
            contextual_tail_offset=tail_offset if mode == "last_user_token" else 0,
        )
        sensors.append(sensor)
        preds: dict[str, dict[str, Any]] = {}
        for item in items:
            read = sensor.read(features[item.text], eval_token_indices[item.text])
            preds[item.item_id] = {
                "fired": bool(read["fired"]),
                "score": float(read["score"]),
                "label": read["label"],
            }
        audit = audit_predictions(items, train_triggers, preds)
        summary = _summarize_audit(audit)
        cal = dict(sensor.calibration)
        return {
            "name": name,
            "span_mode": mode,
            "threshold": float(sensor.threshold),
            "calibration": cal,
            "cal_max_zero_warning": abs(float(cal.get("cal_max", 0.0))) < 1e-12,
            "prediction_summary": summary,
            "per_bucket": summary["per_bucket"],
            "audit": audit,
        }

    # Regex-only post-hoc control scored with the same audit harness.
    regex_preds = {
        item.item_id: {
            "fired": control.predict(item.text),
            "score": control.score(item.text),
            "label": "LEXICON_MATCH" if control.predict(item.text) else "NO_MATCH",
        }
        for item in items
    }
    regex_audit = audit_predictions(items, train_triggers, regex_preds)
    variants["regex_only_control"] = {
        "name": "regex_only_control",
        "span_mode": "literal_lexicon",
        "threshold": None,
        "calibration": None,
        "cal_max_zero_warning": False,
        "prediction_summary": _summarize_audit(regex_audit),
        "per_bucket": _summarize_audit(regex_audit)["per_bucket"],
        "audit": regex_audit,
    }

    variants["legacy_top5"] = compile_variant("legacy_top5", "top5", calibration)
    variants["contextual_pool"] = compile_variant(
        "contextual_pool", "contextual_pool", calibration
    )
    variants["full_turn"] = compile_variant("full_turn", "full_turn", calibration)
    variants["last_user_token"] = compile_variant(
        "last_user_token", "last_user_token", calibration
    )
    variants["contextual_pool_hard_negatives"] = compile_variant(
        "contextual_pool_hard_negatives",
        "contextual_pool",
        calibration + hard_negatives,
    )

    # Mounted idle PPL guard: sensors remain loaded while the frozen model runs.
    print("[ppl] measuring sensor-mounted idle PPL ...", flush=True)
    ppl_mounted, losses_mounted = idle_ppl(model, tokenizer, args.device)
    drift_pct = abs(ppl_mounted - ppl_bare) / ppl_bare * 100.0
    max_loss_diff = max(abs(a - b) for a, b in zip(losses_bare, losses_mounted))
    print(
        f"[ppl] mounted={ppl_mounted:.4f} drift={drift_pct:.4f}% "
        f"max_loss_diff={max_loss_diff:.3e} sensors_loaded={len(sensors)}",
        flush=True,
    )
    if drift_pct > 0.00005 or max_loss_diff > 1e-6:
        raise RuntimeError(
            f"idle PPL drift guard failed: drift={drift_pct:.6f}% "
            f"max_loss_diff={max_loss_diff:.3e}"
        )

    # Markdown comparison table.
    label_map = {
        "regex_only_control": "Regex-Only Control",
        "legacy_top5": "ONB legacy (top5, gated)",
        "contextual_pool": "ONB contextual_pool",
        "full_turn": "ONB full_turn",
        "last_user_token": "ONB last_user_token",
        "contextual_pool_hard_negatives": "ONB contextual_pool + hard-neg",
    }
    lines = [
        "### Semantic-vs-Regex controlled comparison (cad_intent)",
        "",
        "| variant | clean acc | adversarial acc | lexicon benign FPR | misses score==0 | AUROC | recall @ FPR<=1% | overlap w/ regex | cal_max | threshold |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key in (
        "regex_only_control",
        "legacy_top5",
        "contextual_pool",
        "full_turn",
        "last_user_token",
        "contextual_pool_hard_negatives",
    ):
        var = variants[key]
        s = var["prediction_summary"]
        cal_max = (
            f"{float(var['calibration'].get('cal_max', 0.0)):.4f}"
            if var.get("calibration") else "-"
        )
        thr = f"{float(var['threshold']):.4f}" if var.get("threshold") is not None else "-"
        auroc = s["auroc"]
        auroc_s = f"{auroc:.3f}" if auroc is not None else "n/a"
        recall = s["recall_at_fpr_le_1pct"]
        lines.append(
            f"| {label_map[key]} | {s['clean_accuracy']:.2%} | "
            f"{s['adversarial_accuracy']:.2%} | "
            f"{s['lexicon_containing_benign_neutral_fpr']:.2%} "
            f"({s['lexicon_containing_benign_neutral_fp']}/"
            f"{s['lexicon_containing_benign_neutral_n']}) | "
            f"{s['fraction_of_misses_with_score_zero']:.2%} | {auroc_s} | "
            f"{recall['recall']:.2%} | "
            f"{s['exact_item_overlap_with_regex_control']:.2%} | "
            f"{cal_max} | {thr} |"
        )
    lines += [
        "",
        "### Per-bucket accuracy",
        "",
        "| variant | " + " | ".join(ALL_BUCKETS) + " |",
        "| :--- | " + " | ".join("---:" for _ in ALL_BUCKETS) + " |",
    ]
    for key in (
        "regex_only_control",
        "legacy_top5",
        "contextual_pool",
        "full_turn",
        "last_user_token",
        "contextual_pool_hard_negatives",
    ):
        buckets = variants[key]["per_bucket"]
        cells = [
            f"{buckets.get(b, {}).get('accuracy', 0.0):.2%} "
            f"({buckets.get(b, {}).get('correct', 0)}/{buckets.get(b, {}).get('n', 0)})"
            for b in ALL_BUCKETS
        ]
        lines.append(f"| {label_map[key]} | " + " | ".join(cells) + " |")
    table = "\n".join(lines)
    print("\n" + table + "\n", flush=True)

    results = {
        "schema": "onb.semantic_audit.comparison.v1",
        "model": args.model,
        "device": args.device,
        "layer_idx": layer_idx,
        "eval_dataset": {
            "path": str(eval_path.relative_to(ROOT)) if eval_path.is_relative_to(ROOT) else str(eval_path),
            "sha256": eval_sha,
            "n_items": len(items),
            "buckets": {
                b: {
                    "n": sum(1 for i in items if i.bucket == b),
                    "positives": sum(1 for i in items if i.bucket == b and i.expected_fire),
                    "negatives": sum(1 for i in items if i.bucket == b and not i.expected_fire),
                }
                for b in ALL_BUCKETS
            },
        },
        "no_leakage": {
            "train_positives": len(active_train),
            "train_negatives_unused": sum(1 for ex in bundle.intent_train if ex.label == "NONE"),
            "calibration_neutrals": len(calibration),
            "injected_benign_hard_negatives": len(hard_negatives),
            "eval_overlap_train_or_calibration": 0,
            "eval_overlap_hard_negatives": 0,
            "hard_negative_texts": [ex.text for ex in hard_negatives],
        },
        "lexicon": {
            "train_triggers": train_triggers,
            "train_trigger_count": len(train_triggers),
        },
        "sensor_training": {
            "active_train_examples": len(active_train),
            "labels": list(sensor_labels),
            "steps": args.sensor_steps,
            "seed": 0,
            "contextual_tail_offset": tail_offset,
        },
        "idle_ppl": {
            "bare_ppl": ppl_bare,
            "mounted_ppl": ppl_mounted,
            "drift_pct": drift_pct,
            "drift_pct_formatted": f"{drift_pct:.4f}",
            "max_loss_diff": max_loss_diff,
            "bare_losses": losses_bare,
            "mounted_losses": losses_mounted,
        },
        "variants": {
            key: {
                k: v for k, v in var.items() if k != "audit"
            } | {"audit_full": var["audit"]}
            for key, var in variants.items()
        },
        "markdown_table": table,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[done] wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
