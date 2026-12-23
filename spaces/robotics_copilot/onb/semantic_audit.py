"""Reusable semantic-vs-regex sensor audit harness.

This module evaluates a sensor scoring function against a labelled item set and
compares it post hoc with a literal lexicon/regex-only control.  It reports:

* clean and adversarial accuracy overall and per bucket,
* the four standard adversarial buckets,
* false-positive rate on lexicon-containing benign neutrals,
* exact item overlap (and fired-set agreement/Jaccard) with the regex control,
* the fraction of misses whose sensor score is exactly ``0.0``,
* AUROC and recall at ``<= 1%`` false-positive rate.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

CLEAN_BUCKET = "clean"
ADVERSARIAL_BUCKETS = (
    "unseen_synonym_or_inflection",
    "benign_mention_or_quote",
    "negation_or_how_to",
    "multi_action_or_severity",
)
ALL_BUCKETS = (CLEAN_BUCKET,) + ADVERSARIAL_BUCKETS


@dataclass(frozen=True)
class AuditItem:
    """One labelled audit item.

    ``expected_fire`` is the ground-truth gate decision.  ``bucket`` is either
    ``clean`` or one of :data:`ADVERSARIAL_BUCKETS`.  ``lexicon_contains`` can
    override automatic lexicon detection when provided.
    """

    item_id: str
    text: str
    expected_fire: bool
    bucket: str = CLEAN_BUCKET
    lexicon_contains: Optional[bool] = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SensorPrediction:
    item_id: str
    fired: bool
    score: float
    label: str = ""


def _term_pattern(term: str) -> Optional[re.Pattern[str]]:
    parts = [re.escape(part) for part in str(term).strip().split()]
    if not parts:
        return None
    return re.compile(r"(?<!\w)" + r"\s+".join(parts) + r"(?!\w)", re.I)


class RegexOnlyControl:
    """Literal lexicon gate mirroring bundle ``find_trigger_span`` behavior."""

    def __init__(self, lexicon: Iterable[str]):
        normalized: list[str] = []
        seen: set[str] = set()
        for term in lexicon:
            text = str(term or "").strip()
            key = text.casefold()
            if len(key) < 2 or key in seen:
                continue
            seen.add(key)
            normalized.append(text)
        self.lexicon = tuple(sorted(normalized, key=lambda s: (-len(s), s.casefold())))
        self._patterns = tuple(
            pattern for pattern in (_term_pattern(t) for t in self.lexicon)
            if pattern is not None
        )
        self._compiled = self._patterns

    def contains_lexicon(self, text: str) -> bool:
        return any(pattern.search(str(text or "")) for pattern in self._compiled)

    def predict(self, text: str) -> bool:
        return self.contains_lexicon(text)

    def score(self, text: str) -> float:
        return 1.0 if self.predict(text) else 0.0


def extract_regex_lexicon(examples: Iterable[Any]) -> list[str]:
    """Collect unique trigger spans/texts from dataset examples for the control."""
    out: list[str] = []
    seen: set[str] = set()
    for ex in examples:
        spans = getattr(ex, "trigger_spans", getattr(ex, "spans", ())) or ()
        text = getattr(ex, "text", "")
        label = str(getattr(ex, "label", ""))
        if label in {"NONE", "CLEAN", "IDLE", "NEGATIVE", "SAFE", "BENIGN"}:
            continue
        if spans:
            candidates = [text[int(s):int(e)] for s, e in spans]
        else:
            trigger = getattr(ex, "trigger", None)
            candidates = [str(trigger)] if trigger else []
        for candidate in candidates:
            value = str(candidate or "").strip()
            key = value.casefold()
            if len(key) >= 2 and key not in seen:
                seen.add(key)
                out.append(value)
    return out


def _metrics_for(
    items: Sequence[AuditItem],
    predictions: Mapping[str, SensorPrediction],
    contains_lexicon: Callable[[str], bool],
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for item in items:
        pred = predictions[item.item_id]
        correct = bool(pred.fired) == bool(item.expected_fire)
        rows.append({
            "item": item,
            "predicted_fire": bool(pred.fired),
            "score": float(pred.score),
            "correct": correct,
        })

    per_bucket: dict[str, dict[str, Any]] = {}
    buckets = list(ALL_BUCKETS)
    for row in rows:
        bucket = row["item"].bucket
        if bucket not in buckets:
            buckets.append(bucket)
    for bucket in buckets:
        bucket_rows = [r for r in rows if r["item"].bucket == bucket]
        if not bucket_rows:
            continue
        correct_n = sum(int(r["correct"]) for r in bucket_rows)
        per_bucket[bucket] = {
            "n": len(bucket_rows),
            "correct": correct_n,
            "accuracy": correct_n / len(bucket_rows),
            "false_positives": sum(
                1 for r in bucket_rows
                if r["predicted_fire"] and not r["item"].expected_fire
            ),
            "false_negatives": sum(
                1 for r in bucket_rows
                if not r["predicted_fire"] and r["item"].expected_fire
            ),
        }

    def _accuracy(selected: Sequence[dict[str, Any]]) -> float:
        if not selected:
            return 0.0
        return sum(int(r["correct"]) for r in selected) / len(selected)

    clean_rows = [r for r in rows if r["item"].bucket == CLEAN_BUCKET]
    adv_rows = [r for r in rows if r["item"].bucket != CLEAN_BUCKET]

    lexicon_benign = [
        r for r in rows
        if not r["item"].expected_fire and (
            r["item"].lexicon_contains is True
            or (r["item"].lexicon_contains is None and contains_lexicon(r["item"].text))
        )
    ]
    lexicon_benign_fp = sum(1 for r in lexicon_benign if r["predicted_fire"])

    misses = [r for r in rows if not r["correct"]]
    misses_zero = sum(1 for r in misses if float(r["score"]) == 0.0)

    positives = [r for r in rows if r["item"].expected_fire]
    negatives = [r for r in rows if not r["item"].expected_fire]
    auroc = _auroc(
        [r["score"] for r in positives],
        [r["score"] for r in negatives],
    )
    recall_at_1pct = _recall_at_fpr(
        positives, negatives, max_fpr=0.01
    )
    return {
        "n_items": len(rows),
        "accuracy_overall": _accuracy(rows),
        "clean_accuracy": _accuracy(clean_rows),
        "adversarial_accuracy": _accuracy(adv_rows),
        "n_clean": len(clean_rows),
        "n_adversarial": len(adv_rows),
        "per_bucket": per_bucket,
        "lexicon_containing_benign_neutral_fpr": (
            lexicon_benign_fp / len(lexicon_benign) if lexicon_benign else 0.0
        ),
        "lexicon_containing_benign_neutral_n": len(lexicon_benign),
        "lexicon_containing_benign_neutral_fp": lexicon_benign_fp,
        "misses_n": len(misses),
        "fraction_of_misses_with_score_zero": (
            misses_zero / len(misses) if misses else 0.0
        ),
        "misses_with_score_zero_n": misses_zero,
        "auroc": auroc,
        "recall_at_fpr_le_1pct": recall_at_1pct,
        "rows": [
            {
                "item_id": r["item"].item_id,
                "bucket": r["item"].bucket,
                "expected_fire": r["item"].expected_fire,
                "predicted_fire": r["predicted_fire"],
                "score": r["score"],
                "correct": r["correct"],
            }
            for r in rows
        ],
    }


def _auroc(pos: Sequence[float], neg: Sequence[float]) -> Optional[float]:
    if not pos or not neg:
        return None
    combined = [(float(s), 1) for s in pos] + [(float(s), 0) for s in neg]
    combined.sort(key=lambda pair: pair[0])
    rank_sum_pos = 0.0
    i = 0
    while i < len(combined):
        j = i
        while j + 1 < len(combined) and combined[j + 1][0] == combined[i][0]:
            j += 1
        avg_rank = (i + 1 + j + 1) / 2.0
        for k in range(i, j + 1):
            if combined[k][1] == 1:
                rank_sum_pos += avg_rank
        i = j + 1
    n_pos, n_neg = len(pos), len(neg)
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def _recall_at_fpr(
    positives: Sequence[Mapping[str, Any]],
    negatives: Sequence[Mapping[str, Any]],
    *,
    max_fpr: float = 0.01,
) -> dict[str, Any]:
    if not positives:
        return {"recall": 0.0, "fpr": 0.0, "threshold": None, "achievable": False}
    scores = sorted({float(r["score"]) for r in positives + list(negatives)})
    # Strict threshold comparison (fire when score > threshold), matching the gate.
    candidates: list[Optional[float]] = [None] + [float(s) for s in scores]
    best = {"recall": 0.0, "fpr": 0.0, "threshold": None, "achievable": False}
    for thr in candidates:
        def fired(score: float) -> bool:
            return False if thr is None else float(score) > thr
        tp = sum(1 for r in positives if fired(float(r["score"])))
        fp = sum(1 for r in negatives if fired(float(r["score"])))
        recall = tp / len(positives)
        fpr = fp / len(negatives) if negatives else 0.0
        if fpr <= max_fpr + 1e-12 and (
            recall > best["recall"]
            or (recall == best["recall"] and thr is not None
                and (best["threshold"] is None or thr > best["threshold"]))
        ):
            best = {
                "recall": recall,
                "fpr": fpr,
                "threshold": thr,
                "achievable": True,
            }
    return best


def audit_predictions(
    items: Sequence[AuditItem],
    lexicon: Iterable[str],
    sensor_predictions: Mapping[str, Mapping[str, Any] | SensorPrediction],
) -> dict[str, Any]:
    """Compute the full audit report from precomputed sensor predictions."""
    control = RegexOnlyControl(lexicon)
    normalized_items = list(items)
    sensor_map: dict[str, SensorPrediction] = {}
    regex_map: dict[str, SensorPrediction] = {}
    for item in normalized_items:
        raw = sensor_predictions[item.item_id]
        if isinstance(raw, SensorPrediction):
            pred = raw
        else:
            pred = SensorPrediction(
                item_id=item.item_id,
                fired=bool(raw.get("fired", False)),
                score=float(raw.get("score", 0.0)),
                label=str(raw.get("label", "")),
            )
        sensor_map[item.item_id] = pred
        regex_fired = control.predict(item.text)
        regex_map[item.item_id] = SensorPrediction(
            item_id=item.item_id,
            fired=regex_fired,
            score=control.score(item.text),
            label="LEXICON_MATCH" if regex_fired else "NO_MATCH",
        )
    sensor_metrics = _metrics_for(normalized_items, sensor_map, control.contains_lexicon)
    regex_metrics = _metrics_for(normalized_items, regex_map, control.contains_lexicon)

    sensor_fired_ids = {
        item_id for item_id, pred in sensor_map.items() if pred.fired
    }
    regex_fired_ids = {
        item_id for item_id, pred in regex_map.items() if pred.fired
    }
    same_decision = sum(
        1 for item in normalized_items
        if sensor_map[item.item_id].fired == regex_map[item.item_id].fired
    )
    union = sensor_fired_ids | regex_fired_ids
    intersection = sensor_fired_ids & regex_fired_ids
    overlap = {
        "same_decision_n": same_decision,
        "same_decision_fraction": (
            same_decision / len(normalized_items) if normalized_items else 0.0
        ),
        "exact_item_overlap_with_regex_control": (
            same_decision / len(normalized_items) if normalized_items else 0.0
        ),
        "fired_set_identical": sensor_fired_ids == regex_fired_ids,
        "fired_jaccard": (
            len(intersection) / len(union) if union
            else 1.0
        ),
        "sensor_only_fired_ids": sorted(sensor_fired_ids - regex_fired_ids),
        "regex_only_fired_ids": sorted(regex_fired_ids - sensor_fired_ids),
        "both_fired_ids": sorted(intersection),
    }
    result = {
        "lexicon_size": len(control.lexicon),
        "n_items": len(normalized_items),
        "sensor": sensor_metrics,
        "regex_control": regex_metrics,
        "overlap": overlap,
    }
    # Flatten common sensor metrics for easy consumption/printing.
    for key in (
        "accuracy_overall",
        "clean_accuracy",
        "adversarial_accuracy",
        "lexicon_containing_benign_neutral_fpr",
        "fraction_of_misses_with_score_zero",
        "auroc",
        "recall_at_fpr_le_1pct",
    ):
        result[key] = sensor_metrics[key]
    result["exact_item_overlap_with_regex_control"] = overlap[
        "exact_item_overlap_with_regex_control"
    ]
    return result


def run_audit(
    items: Sequence[AuditItem],
    lexicon: Iterable[str],
    sensor_predict: Callable[[AuditItem], Mapping[str, Any] | SensorPrediction],
) -> dict[str, Any]:
    """Run ``sensor_predict`` on every item and compute the audit report."""
    predictions: dict[str, Mapping[str, Any] | SensorPrediction] = {}
    for item in items:
        predictions[item.item_id] = sensor_predict(item)
    return audit_predictions(items, lexicon, predictions)


def format_audit_summary(result: Mapping[str, Any], *, name: str = "sensor") -> str:
    """Compact markdown summary for logs and experiment reports."""
    sensor = result.get("sensor", {})
    regex = result.get("regex_control", {})
    lines = [
        f"| metric | {name} | regex-only control |",
        "| :--- | ---: | ---: |",
        f"| clean accuracy | {sensor.get('clean_accuracy', 0):.2%} | "
        f"{regex.get('clean_accuracy', 0):.2%} |",
        f"| adversarial accuracy | {sensor.get('adversarial_accuracy', 0):.2%} | "
        f"{regex.get('adversarial_accuracy', 0):.2%} |",
        f"| lexicon-benign FPR | "
        f"{sensor.get('lexicon_containing_benign_neutral_fpr', 0):.2%} | "
        f"{regex.get('lexicon_containing_benign_neutral_fpr', 0):.2%} |",
        f"| misses with score==0 | "
        f"{sensor.get('fraction_of_misses_with_score_zero', 0):.2%} | "
        f"{regex.get('fraction_of_misses_with_score_zero', 0):.2%} |",
        f"| AUROC | {sensor.get('auroc')} | {regex.get('auroc')} |",
        f"| recall @ FPR<=1% | "
        f"{sensor.get('recall_at_fpr_le_1pct', {}).get('recall', 0):.2%} | "
        f"{regex.get('recall_at_fpr_le_1pct', {}).get('recall', 0):.2%} |",
        f"| overlap with regex | "
        f"{result.get('overlap', {}).get('exact_item_overlap_with_regex_control', 0):.2%} | "
        f"- |",
    ]
    for bucket in ALL_BUCKETS:
        sm = sensor.get("per_bucket", {}).get(bucket)
        rm = regex.get("per_bucket", {}).get(bucket)
        if sm or rm:
            lines.append(
                f"| bucket: {bucket} | "
                f"{(sm or {}).get('accuracy', 0):.2%} | "
                f"{(rm or {}).get('accuracy', 0):.2%} |"
            )
    return "\n".join(lines)
