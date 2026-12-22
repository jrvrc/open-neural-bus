"""Reusable prefill sensors: a linear atom head + a cosine gate in canonical ``S_bus``.

A sensor is the closed-set cousin of :func:`onb.symbols.read_symbol_logits`: instead of scoring
``W_U`` atom rows it learns a small head ``bus -> atom logits`` and only fires when the query is
close to the training keys (``gate > threshold``).  The threshold is set from *null* (off-topic)
examples, so idle turns do not trigger.

Fits on cached per-dialogue features, so training is CPU-only and costs nothing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


# Legacy phrase-span pooling modes keep the historical trigger-token gate.
LEGACY_SPAN_MODES = ("top1", "top3", "top5", "top3soft", "window3", "softmax")
# Opt-in contextual modes evaluate every user prompt without a literal lexicon
# zero-vector gate.  They pool the full prompt, the final user-turn token(s), or
# a contrast-weighted context over all prompt tokens.
CONTEXTUAL_SPAN_MODES = (
    "full_turn",
    "last_user_token",
    "last_k_user_tokens",
    "contextual_pool",
)
SENSOR_SPAN_MODES = LEGACY_SPAN_MODES + CONTEXTUAL_SPAN_MODES

# Gate threshold calibration strategies.  ``max_midpoint`` is the historical
# default for 0.6.x compatibility; the others are opt-in.
CALIBRATION_STRATEGIES = (
    "max_midpoint",
    "quantile_fpr",
    "youden_j",
    "f1_balanced",
)
DEFAULT_CALIBRATION_STRATEGY = "max_midpoint"


def is_contextual_span_mode(mode: str) -> bool:
    return str(mode) in CONTEXTUAL_SPAN_MODES


def contrastive_mean_direction(
    positive: torch.Tensor,
    negative: Optional[torch.Tensor] = None,
    *,
    negative_weight: float = 1.0,
) -> torch.Tensor:
    """Return a unit linear-probe direction ``mean(pos) - w * mean(neg)``.

    With ``negative=None`` this reduces to the historical positive-mean key.
    In-domain negative examples share the topic direction of positives but are
    non-actionable; subtracting their mean removes that topic component so the
    cosine gate retains the actionable-request direction.
    """
    pos = positive.float()
    if pos.dim() == 1:
        pos = pos.unsqueeze(0)
    pos_mean = pos.mean(0)
    if negative is not None and negative.numel() > 0:
        neg = negative.float()
        if neg.dim() == 1:
            neg = neg.unsqueeze(0)
        direction = pos_mean - float(negative_weight) * neg.mean(0)
    else:
        direction = pos_mean
    return F.normalize(direction.reshape(1, -1), dim=-1).squeeze(0)


@torch.no_grad()
def contextual_span_pool(
    tokens: torch.Tensor,
    key: Optional[torch.Tensor],
    mode: str,
    *,
    tail_offset: int = 0,
    k: int = 1,
) -> torch.Tensor:
    """Pool a full prompt feature matrix ``[L, k_bus]`` in a contextual mode.

    ``full_turn`` averages all prompt tokens, ``last_user_token`` selects the
    final user-turn token, ``last_k_user_tokens`` mean-pools the final ``k``
    user-turn tokens (``tail_offset`` accounts for the assistant header in
    rendered chat templates), and ``contextual_pool`` applies contrast-softmax
    weights over every token using the sensor key.  No mode returns a zero
    vector merely because a literal trigger phrase is absent.
    """
    if mode not in CONTEXTUAL_SPAN_MODES:
        raise ValueError(f"not a contextual span mode: {mode!r}")
    h = tokens.float()
    if h.dim() == 3:
        h = h.squeeze(0)
    if h.dim() == 1:
        h = h.unsqueeze(0)
    if h.dim() != 2:
        raise ValueError(f"contextual_span_pool expects [L, k] tokens, got {tuple(h.shape)}")
    if h.shape[0] == 0:
        return torch.zeros(h.shape[-1], dtype=torch.float32, device=h.device)
    if mode == "full_turn":
        return h.mean(0)
    if mode == "last_user_token":
        idx = max(0, h.shape[0] - 1 - max(0, int(tail_offset)))
        return h[idx]
    if mode == "last_k_user_tokens":
        width = max(1, int(k))
        end = max(0, h.shape[0] - max(0, int(tail_offset)))
        start = max(0, end - width)
        return h[start:end].mean(0)
    # contextual_pool
    if key is None or float(key.float().norm()) <= 1e-12:
        return h.mean(0)
    from .slot0 import contrast_span_pool

    return contrast_span_pool(h, key, "softmax").float()


def _as_float_list(scores: Optional[Sequence[float]]) -> list[float]:
    if scores is None:
        return []
    return [float(v) for v in scores]


def _empirical_quantile(scores: Sequence[float], q: float) -> float:
    """Robust lower-order empirical quantile.

    Using the lower order statistic (``floor((n - 1) * q)``) means a single
    extreme calibration outlier does not move the 99th percentile at small
    calibration sizes (e.g. ``n >= 50``), while remaining an exact order
    statistic for larger (200+) neutral pools.
    """
    values = sorted(_as_float_list(scores))
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    q = min(1.0, max(0.0, float(q)))
    idx = int(math.floor((len(values) - 1) * q))
    idx = min(len(values) - 1, max(0, idx))
    return values[idx]


def _linear_quantile(scores: Sequence[float], q: float) -> float:
    """Linearly interpolated empirical quantile (used for calibration IQR)."""
    values = sorted(_as_float_list(scores))
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    q = min(1.0, max(0.0, float(q)))
    pos = (len(values) - 1) * q
    lower = int(math.floor(pos))
    upper = min(len(values) - 1, lower + 1)
    frac = pos - lower
    return values[lower] * (1.0 - frac) + values[upper] * frac


def _population_std(scores: Sequence[float]) -> float:
    values = _as_float_list(scores)
    if not values:
        return 0.0
    mean = sum(values) / len(values)
    return math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))


SAFETY_MARGIN_MODES = ("absolute", "std", "iqr")


def _threshold_candidates(pos: Sequence[float], neg: Sequence[float]) -> list[float]:
    all_scores = sorted(set(_as_float_list(pos) + _as_float_list(neg)))
    if not all_scores:
        return [0.0]
    candidates: list[float] = []
    # Threshold just below the minimum score fires everything.
    candidates.append(max(0.0, all_scores[0] - 1e-6))
    for left, right in zip(all_scores, all_scores[1:]):
        candidates.append((left + right) / 2.0)
    # Threshold just above the maximum score fires nothing.
    candidates.append(all_scores[-1] + 1e-6)
    return sorted(set(candidates))


def youden_j_threshold(
    pos_scores: Sequence[float],
    neg_scores: Sequence[float],
) -> tuple[float, float]:
    """Return ``(threshold, J)`` maximizing Youden's J = TPR - FPR."""
    pos = _as_float_list(pos_scores)
    neg = _as_float_list(neg_scores)
    if not pos:
        return 0.0, 0.0
    n_pos = len(pos)
    n_neg = len(neg)
    best_threshold = 0.0
    best_j = -2.0
    best_fpr = 2.0
    for threshold in _threshold_candidates(pos, neg):
        tp = sum(1 for s in pos if s > threshold)
        fp = sum(1 for s in neg if s > threshold)
        tpr = tp / n_pos
        fpr = (fp / n_neg) if n_neg else 0.0
        j = tpr - fpr
        if j > best_j + 1e-12 or (
            abs(j - best_j) <= 1e-12
            and (fpr < best_fpr - 1e-12 or (
                abs(fpr - best_fpr) <= 1e-12 and threshold > best_threshold
            ))
        ):
            best_threshold, best_j, best_fpr = threshold, j, fpr
    return best_threshold, best_j


def f1_balanced_threshold(
    pos_scores: Sequence[float],
    neg_scores: Sequence[float],
) -> tuple[float, float]:
    """Return ``(threshold, macro_F1)`` maximizing class-balanced macro F1."""
    pos = _as_float_list(pos_scores)
    neg = _as_float_list(neg_scores)
    if not pos:
        return 0.0, 0.0
    n_pos = len(pos)
    n_neg = len(neg)
    best_threshold = 0.0
    best_f1 = -1.0
    best_fpr = 2.0
    for threshold in _threshold_candidates(pos, neg):
        tp = sum(1 for s in pos if s > threshold)
        fp = sum(1 for s in neg if s > threshold)
        fn = n_pos - tp
        tn = n_neg - fp
        f1_pos = (2.0 * tp / (2.0 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0
        f1_neg = (2.0 * tn / (2.0 * tn + fn + fp)) if (2 * tn + fn + fp) else 0.0
        macro_f1 = 0.5 * (f1_pos + f1_neg)
        fpr = (fp / n_neg) if n_neg else 0.0
        if macro_f1 > best_f1 + 1e-12 or (
            abs(macro_f1 - best_f1) <= 1e-12
            and (fpr < best_fpr - 1e-12 or (
                abs(fpr - best_fpr) <= 1e-12 and threshold > best_threshold
            ))
        ):
            best_threshold, best_f1, best_fpr = threshold, macro_f1, fpr
    return best_threshold, best_f1


def calibrate_gate(
    pos_scores: Sequence[float],
    cal_scores: Sequence[float],
    held_scores: Optional[Sequence[float]] = None,
    *,
    strategy: str = DEFAULT_CALIBRATION_STRATEGY,
    target_fpr: float = 0.01,
    safety_margin: float = 0.01,
    safety_margin_mode: str = "absolute",
) -> dict:
    """Calibrate the gate threshold with a selectable strategy.

    ``max_midpoint`` preserves the historical ``(cal_max + task_min) / 2`` rule.
    ``quantile_fpr`` uses a robust lower-order calibration quantile at
    ``1 - target_fpr`` plus a margin.  The margin is either an absolute score
    offset (``safety_margin_mode="absolute"``, default / 0.6.x compatible) or a
    scale-aware multiplier of the calibration-neutral population standard
    deviation (``"std"``) or IQR (``"iqr"``).  ``youden_j`` and
    ``f1_balanced`` optimize an objective over calibration positives and
    calibration neutrals only (holders/eval scores are never consulted).
    """
    strategy = str(strategy or DEFAULT_CALIBRATION_STRATEGY).strip().lower()
    if strategy not in CALIBRATION_STRATEGIES:
        raise ValueError(
            f"unknown calibration_strategy {strategy!r}; "
            f"expected one of {', '.join(CALIBRATION_STRATEGIES)}"
        )
    margin_mode = str(safety_margin_mode or "absolute").strip().lower()
    if margin_mode not in SAFETY_MARGIN_MODES:
        raise ValueError(
            f"unknown safety_margin_mode {safety_margin_mode!r}; "
            f"expected one of {', '.join(SAFETY_MARGIN_MODES)}"
        )
    pos = _as_float_list(pos_scores)
    cal = _as_float_list(cal_scores)
    held = _as_float_list(held_scores)

    cal_max = max(cal) if cal else 0.0
    task_min = min(pos) if pos else 0.0
    task_max = max(pos) if pos else 0.0
    feasible = bool(cal_max < task_min)
    cal_p95 = _empirical_quantile(cal, 0.95)
    cal_p99 = _empirical_quantile(cal, 0.99)
    cal_std = _population_std(cal)
    cal_iqr = max(0.0, _linear_quantile(cal, 0.75) - _linear_quantile(cal, 0.25))

    extra: dict = {}
    if strategy == "max_midpoint":
        threshold = (cal_max + task_min) / 2.0
    elif strategy == "quantile_fpr":
        target_fpr = float(target_fpr)
        safety_margin = float(safety_margin)
        if not (0.0 < target_fpr < 1.0):
            raise ValueError("target_fpr must be in (0, 1)")
        if safety_margin < 0.0:
            raise ValueError("safety_margin must be non-negative")
        q = _empirical_quantile(cal, 1.0 - target_fpr)
        if margin_mode == "absolute":
            margin_value = safety_margin
        elif margin_mode == "std":
            margin_value = safety_margin * cal_std
        else:  # iqr
            margin_value = safety_margin * cal_iqr
        threshold = q + margin_value
        extra.update({
            "target_fpr": target_fpr,
            "safety_margin": safety_margin,
            "safety_margin_mode": margin_mode,
            "safety_margin_value": float(margin_value),
            "quantile_score": q,
            "quantile_method": "lower",
        })
    elif strategy == "youden_j":
        threshold, best_j = youden_j_threshold(pos, cal)
        extra.update({"youden_j": best_j})
    else:  # f1_balanced
        threshold, best_f1 = f1_balanced_threshold(pos, cal)
        extra.update({"balanced_f1": best_f1})

    if threshold <= 0:
        threshold = 1e-6
        extra["forced_floor"] = True
    return {
        "cal_max": cal_max,
        "task_min": task_min,
        "task_max": task_max,
        "midpoint": float(threshold),
        "feasible": feasible,
        "cal_false_fires": sum(1 for v in cal if v > threshold),
        "heldout_false_fires": sum(1 for v in held if v > threshold),
        "cal_n": len(cal),
        "heldout_n": len(held),
        "strategy": strategy,
        "calibration_strategy": strategy,
        "cal_p95": cal_p95,
        "cal_p99": cal_p99,
        "cal_std": cal_std,
        "cal_iqr": cal_iqr,
        "safety_margin_mode": margin_mode,
        **extra,
    }


@dataclass
class PrefillSensor:
    weight: torch.Tensor
    bias: torch.Tensor
    mu: torch.Tensor
    sd: torch.Tensor
    keys: torch.Tensor
    gate_threshold: float
    labels: List[str]
    slot: Union[int, str]

    @classmethod
    def fit(
        cls,
        X: torch.Tensor,
        y: torch.Tensor,
        X_null: torch.Tensor,
        labels: Sequence[str],
        slot: Union[int, str] = 0,
        gate_X: torch.Tensor = None,
        gate_null: torch.Tensor = None,
        steps: int = 700,
        lr: float = 1e-2,
        weight_decay: float = 1e-4,
        seed: int = 0,
    ) -> "PrefillSensor":
        torch.manual_seed(seed)
        X = X.float()
        mu, sd = X.mean(0), X.std(0) + 1e-6
        A = (X - mu) / sd
        head = nn.Linear(X.shape[1], int(y.max()) + 1)
        opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
        with torch.enable_grad():
            for _ in range(steps):
                opt.zero_grad()
                F.cross_entropy(head(A), y).backward()
                opt.step()
        gx = X if gate_X is None else gate_X.float()
        gn = X_null if gate_null is None else gate_null
        keys = F.normalize(gx, dim=-1)
        thr = float((F.normalize(gn.float(), dim=-1) @ keys.T).max(-1).values.max())
        return cls(weight=head.weight.detach().clone(), bias=head.bias.detach().clone(),
                   mu=mu, sd=sd, keys=keys, gate_threshold=thr,
                   labels=list(labels), slot=slot)

    @torch.no_grad()
    def logits(self, X: torch.Tensor) -> torch.Tensor:
        return ((X.float() - self.mu) / self.sd) @ self.weight.T + self.bias

    @torch.no_grad()
    def read(self, X: torch.Tensor, gate_X: torch.Tensor = None) -> dict:
        lg = self.logits(X)
        vals, idx = lg.topk(2, dim=-1)
        gx = X if gate_X is None else gate_X
        gate = (F.normalize(gx.float(), dim=-1) @ self.keys.T).max(-1).values
        return {"index": idx[:, 0], "label": [self.labels[i] for i in idx[:, 0].tolist()],
                "margin": vals[:, 0] - vals[:, 1], "gate": gate,
                "fired": gate > self.gate_threshold}

    @torch.no_grad()
    def accuracy(self, X: torch.Tensor, y: torch.Tensor) -> Tuple[float, torch.Tensor]:
        pred = self.logits(X).argmax(-1)
        return float((pred == y).float().mean()), pred

    def save(self, path: str) -> None:
        torch.save({"kind": "onb.prefill_sensor", "weight": self.weight, "bias": self.bias,
                    "mu": self.mu, "sd": self.sd, "keys": self.keys,
                    "gate_threshold": self.gate_threshold, "labels": self.labels,
                    "slot": self.slot}, path)

    @classmethod
    def load(cls, path: str) -> "PrefillSensor":
        d = torch.load(path, map_location="cpu", weights_only=False)
        return cls(weight=d["weight"], bias=d["bias"], mu=d["mu"], sd=d["sd"], keys=d["keys"],
                   gate_threshold=d["gate_threshold"], labels=d["labels"], slot=d["slot"])
