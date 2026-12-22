#!/usr/bin/env python3
"""Part 1 sweep: centered in-domain-negative fit + safety_margin for cad_intent.

Uses the cached pooled last-token vectors and L18 token tensors from
``scripts/extract_cad_pooled_vectors.py`` to evaluate, on the exact same 36
frozen audit items + 350 disjoint held-out neutrals:

* baseline positive-mean key vs. centered in-domain-negative linear fit
  (``key = normalize(mean(pos) - mean(indomain_neg))``,
  ``score = cos(pooled - mean(indomain_neg), key)``),
* ``quantile_fpr`` with ``target_fpr=0.01`` and
  ``safety_margin ∈ {0.0, 0.002, 0.005, 0.01}``,
* L16 / L18 / L22 ``last_user_token`` and L18 helper-fusion,
* both raw layer hidden states (1536-d) and deployable 256-d Slot-bus features.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from cad_intent_recalibration_sweep import _evaluate_variant  # noqa: E402
from examples.cad_copilot import build_student as bs  # noqa: E402
from examples.cad_copilot import dataset_gen as dg  # noqa: E402
from onb.semantic_audit import AuditItem, RegexOnlyControl  # noqa: E402
from onb.sensors import contextual_span_pool  # noqa: E402

DEFAULT_FEATURES = Path("/tmp/opencode/cad_pooled_vectors.pt")
DEFAULT_OUT = ROOT / "examples" / "semantic_audit" / "cad_intent_indomain_sweep.json"
EVAL_JSON = ROOT / "examples" / "semantic_audit" / "cad_intent_eval.json"
MARGINS = (0.0, 0.002, 0.005, 0.01)
TARGET_FPR = 0.01
RAW_LAYERS = (16, 18, 22)
SLOT_INDEX = {16: 0, 18: 1, 22: 4}


def _cos_clamped(x: torch.Tensor, key: torch.Tensor, center: torch.Tensor | None = None) -> float:
    vec = x.float()
    if center is not None:
        vec = vec - center.float()
    return float(torch.clamp(F.cosine_similarity(
        vec.reshape(1, -1), key.float().reshape(1, -1)
    ), min=0.0).item())


def _last_scores(
    matrix: torch.Tensor,
    prompt_to_idx: Mapping[str, int],
    pos_texts: Sequence[str],
    neg_texts: Sequence[str],
    all_texts: Sequence[str],
    *,
    centered_indomain: bool,
) -> dict[str, float]:
    pos = matrix[[prompt_to_idx[t] for t in pos_texts]]
    if centered_indomain:
        neg = matrix[[prompt_to_idx[t] for t in neg_texts]]
        center = neg.mean(0)
        key = F.normalize((pos.mean(0) - center).reshape(1, -1), dim=-1).squeeze(0)
    else:
        center = None
        key = F.normalize(pos.mean(0).reshape(1, -1), dim=-1).squeeze(0)
    return {
        t: _cos_clamped(matrix[prompt_to_idx[t]], key, center)
        for t in all_texts
    }


def _contextual_scores(
    token_map: Mapping[str, torch.Tensor],
    pos_texts: Sequence[str],
    trigger_indices: Mapping[str, Sequence[int]],
    neg_texts: Sequence[str],
    all_texts: Sequence[str],
    tail_offset: int,
    *,
    centered_indomain: bool,
) -> dict[str, float]:
    trigger_tokens = torch.cat([
        token_map[t][list(trigger_indices[t])].float()
        for t in pos_texts
    ], dim=0)
    trigger_key = F.normalize(
        trigger_tokens.mean(0).reshape(1, -1), dim=-1
    ).squeeze(0)
    center = None
    if centered_indomain:
        neg_pooled = torch.stack([
            contextual_span_pool(
                token_map[t], trigger_key, "contextual_pool",
                tail_offset=tail_offset, k=1,
            ).float()
            for t in neg_texts
        ])
        center = neg_pooled.mean(0)
    out: dict[str, float] = {}
    for text in all_texts:
        pooled = contextual_span_pool(
            token_map[text], trigger_key, "contextual_pool",
            tail_offset=tail_offset, k=1,
        ).float()
        out[text] = _cos_clamped(pooled, trigger_key, center)
    return out


def _variant_table(
    score_maps: Mapping[str, Mapping[str, dict[str, float]]],
    *,
    pos_texts: Sequence[str],
    cal_pool: Sequence[Any],
    neutral_eval: Sequence[Any],
    items: Sequence[AuditItem],
    regex_control: RegexOnlyControl,
    train_triggers: Sequence[str],
) -> dict[str, Any]:
    table: dict[str, Any] = {}
    for name, fits in score_maps.items():
        table[name] = {}
        for fit_name, scores in fits.items():
            table[name][fit_name] = {}
            for margin in MARGINS:
                result = _evaluate_variant(
                    scores,
                    train_positive_texts=pos_texts,
                    eval_items=items,
                    cal_pool=cal_pool,
                    neutral_eval_pool=neutral_eval,
                    regex_control=regex_control,
                    train_triggers=train_triggers,
                    strategy="quantile_fpr",
                    target_fpr=TARGET_FPR,
                    safety_margin=margin,
                )
                table[name][fit_name][f"{margin:.3f}"] = {
                    k: v for k, v in result.items()
                    if k not in ("rows", "preds")
                }
    return table


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    payload = torch.load(str(args.features), map_location="cpu", weights_only=False)
    splits = payload["splits"]
    order = list(payload["order"])
    prompt_to_idx = {t: i for i, t in enumerate(order)}
    pos_texts = list(splits["active_train"])
    cal_texts = list(splits["calibration_pool"])
    neutral_texts = list(splits["neutral_eval_pool"])
    eval_texts = list(splits["frozen_eval"])
    neg_texts = list(splits["indomain_negatives"])
    all_texts = list(dict.fromkeys(pos_texts + cal_texts + neutral_texts + eval_texts))
    tail_offset = int(payload["tail_offset"])

    def norm(texts: Sequence[str]) -> set[str]:
        return {" ".join(t.strip().casefold().split()) for t in texts}

    groups = {
        "train": norm(pos_texts),
        "calibration": norm(cal_texts),
        "neutral_eval": norm(neutral_texts),
        "frozen_eval": norm(eval_texts),
        "indomain_negatives": norm(neg_texts),
    }
    names = list(groups)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            overlap = groups[left] & groups[right]
            if overlap:
                raise RuntimeError(
                    f"leakage: {left} overlaps {right}: {sorted(overlap)[:3]}"
                )

    eval_data = json.loads(EVAL_JSON.read_text(encoding="utf-8"))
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
    bundle = dg.generate_dataset()
    active_train = [ex for ex in bundle.intent_train if ex.label != "NONE"]
    train_triggers: list[str] = []
    seen: set[str] = set()
    for ex in active_train:
        for span in ex.trigger_spans:
            term = ex.text[span[0]:span[1]].strip()
            key = term.casefold()
            if len(key) >= 2 and key not in seen:
                seen.add(key)
                train_triggers.append(term)
    regex_control = RegexOnlyControl(train_triggers)

    # Token indices for contextual_pool on active train examples.
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(payload["model"]))
    span_maps = bs.map_example_spans(tokenizer, active_train, use_chat_template=True)
    trigger_indices = {
        ex.text: list(span_maps[ex.example_id].token_indices)
        for ex in active_train
    }
    raw_tokens_18 = {order[i]: v for i, v in enumerate(payload["raw_tokens_18"])}
    bus_tokens_slot1 = {order[i]: v for i, v in enumerate(payload["bus_tokens_slot1"])}

    raw_last = {int(l): payload["raw_last"][str(l)] for l in RAW_LAYERS}
    bus_last = {int(s): payload["bus_last"][str(s)] for s in SLOT_INDEX.values()}

    old_cache_path = Path("/tmp/opencode/cad_intent_sweep_scores.pt")
    baseline_check: dict[str, float] = {}
    if old_cache_path.is_file():
        old = torch.load(str(old_cache_path), map_location="cpu", weights_only=False)["scores"]
        for layer in RAW_LAYERS:
            base_scores = _last_scores(
                raw_last[layer], prompt_to_idx, pos_texts, neg_texts, all_texts,
                centered_indomain=False,
            )
            diffs = [
                abs(base_scores[t] - old[f"L{layer}"]["last_user_token"][t])
                for t in eval_texts if t in old[f"L{layer}"]["last_user_token"]
            ]
            baseline_check[f"L{layer}"] = max(diffs) if diffs else 0.0
    print(f"[check] baseline vs prior cache max abs diff: {baseline_check}", flush=True)

    raw_variants: dict[str, dict[str, dict[str, float]]] = {}
    bus_variants: dict[str, dict[str, dict[str, float]]] = {}
    for layer in RAW_LAYERS:
        raw_variants[f"L{layer}:last_user_token"] = {
            "baseline": _last_scores(
                raw_last[layer], prompt_to_idx, pos_texts, neg_texts, all_texts,
                centered_indomain=False,
            ),
            "indomain_centered": _last_scores(
                raw_last[layer], prompt_to_idx, pos_texts, neg_texts, all_texts,
                centered_indomain=True,
            ),
        }
        slot = SLOT_INDEX[layer]
        bus_variants[f"S{slot}:L{layer}:last_user_token"] = {
            "baseline": _last_scores(
                bus_last[slot], prompt_to_idx, pos_texts, neg_texts, all_texts,
                centered_indomain=False,
            ),
            "indomain_centered": _last_scores(
                bus_last[slot], prompt_to_idx, pos_texts, neg_texts, all_texts,
                centered_indomain=True,
            ),
        }

    raw_ctx = {
        "baseline": _contextual_scores(
            raw_tokens_18, pos_texts, trigger_indices, neg_texts, all_texts,
            tail_offset, centered_indomain=False,
        ),
        "indomain_centered": _contextual_scores(
            raw_tokens_18, pos_texts, trigger_indices, neg_texts, all_texts,
            tail_offset, centered_indomain=True,
        ),
    }
    bus_ctx = {
        "baseline": _contextual_scores(
            bus_tokens_slot1, pos_texts, trigger_indices, neg_texts, all_texts,
            tail_offset, centered_indomain=False,
        ),
        "indomain_centered": _contextual_scores(
            bus_tokens_slot1, pos_texts, trigger_indices, neg_texts, all_texts,
            tail_offset, centered_indomain=True,
        ),
    }
    raw_variants["L18:last_user_token+contextual_pool:avg"] = {}
    bus_variants["S1:L18:last_user_token+contextual_pool:avg"] = {}
    for fit in ("baseline", "indomain_centered"):
        raw_variants["L18:last_user_token+contextual_pool:avg"][fit] = {
            t: 0.5 * (raw_variants["L18:last_user_token"][fit][t] + raw_ctx[fit][t])
            for t in all_texts
        }
        bus_variants["S1:L18:last_user_token+contextual_pool:avg"][fit] = {
            t: 0.5 * (bus_variants["S1:L18:last_user_token"][fit][t] + bus_ctx[fit][t])
            for t in all_texts
        }

    cal_pool = [SimpleNamespace(text=t) for t in cal_texts]
    neutral_eval = [SimpleNamespace(text=t) for t in neutral_texts]
    print("[eval] raw variants ...", flush=True)
    raw_table = _variant_table(
        raw_variants, pos_texts=pos_texts, cal_pool=cal_pool,
        neutral_eval=neutral_eval, items=items,
        regex_control=regex_control, train_triggers=train_triggers,
    )
    print("[eval] bus variants ...", flush=True)
    bus_table = _variant_table(
        bus_variants, pos_texts=pos_texts, cal_pool=cal_pool,
        neutral_eval=neutral_eval, items=items,
        regex_control=regex_control, train_triggers=train_triggers,
    )

    results = {
        "schema": "onb.cad_intent.indomain_sweep.v2",
        "model": payload["model"],
        "device": "cpu",
        "features_cache": str(args.features),
        "in_domain_fit": {
            "method": "centered_cosine",
            "key": "normalize(mean(pos_pooled) - mean(indomain_neg_pooled))",
            "center": "mean(indomain_neg_pooled)",
            "score": "clamp(cos(pooled - center, key), min=0)",
            "contextual_pool": "pool_key=positive trigger key; center=mean(neg pooled)",
            "negatives_n": len(neg_texts),
        },
        "splits": {
            "active_train_positives": len(pos_texts),
            "calibration_pool": len(cal_texts),
            "neutral_eval_pool": len(neutral_texts),
            "frozen_eval_items": len(eval_texts),
            "indomain_negatives": len(neg_texts),
            "overlap_all_pairs": 0,
        },
        "target_fpr": TARGET_FPR,
        "safety_margins": list(MARGINS),
        "baseline_cache_max_abs_diff": baseline_check,
        "raw_comparison": raw_table,
        "bus_comparison": bus_table,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[done] wrote {args.out}", flush=True)

    for section, table in (("raw", raw_table), ("bus", bus_table)):
        print(f"\n### {section} layers (quantile_fpr, target_fpr=0.01)\n")
        print("| variant | fit | margin | clean | adv | unseen | benign | neg | multi | benignLexFPR | neutralFPR | AUROC | recall@1% | cal_p99 | cal_max | thr |")
        print("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for name, fits in table.items():
            for fit in ("baseline", "indomain_centered"):
                for margin in MARGINS:
                    r = fits[fit][f"{margin:.3f}"]
                    pb = r["per_bucket"]
                    print(
                        f"| {name} | {fit} | {margin:.3f} | {r['clean_accuracy']:.2%} | "
                        f"{r['adversarial_accuracy']:.2%} | "
                        f"{pb.get('unseen_synonym_or_inflection', 0):.2%} | "
                        f"{pb.get('benign_mention_or_quote', 0):.2%} | "
                        f"{pb.get('negation_or_how_to', 0):.2%} | "
                        f"{pb.get('multi_action_or_severity', 0):.2%} | "
                        f"{r['benign_lexicon_fpr']:.2%} | {r['unrelated_neutral_fpr']:.2%} | "
                        f"{r['auroc']:.3f} | {r['recall_at_fpr_le_1pct']:.2%} | "
                        f"{r['cal_p99']:.4f} | {r['cal_max']:.4f} | {r['threshold']:.4f} |"
                    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
