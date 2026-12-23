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
from typing import List, Mapping, Optional, Sequence, Tuple, Union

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


# ---------------------------------------------------------------------------
# Batched sensor evaluation (v0.8.0 Phase 3)
# ---------------------------------------------------------------------------


def _sensor_head(sensor: object) -> "PrefillSensor":
    """Return the linear :class:`PrefillSensor` head behind a sensor object."""
    head = getattr(sensor, "head", None)
    if head is not None:
        return head
    if not all(
        hasattr(sensor, attr)
        for attr in ("weight", "bias", "mu", "sd", "keys", "gate_threshold")
    ):
        raise TypeError(
            f"unsupported sensor object {type(sensor).__name__}: expected "
            "PrefillSensor or an object exposing .head"
        )
    return sensor  # type: ignore[return-value]


class BatchedSensorBank:
    """Stack ``N`` sensor heads so all logits/gates run in one matrix multiply.

    The bank folds each sensor's input normalization into an effective weight::

        W_eff = weight / sd
        b_eff = bias - (mu / sd) @ weight.T

    All effective weights are concatenated into a single ``[d, N * C_max]``
    matrix (zero-padded per sensor for varying class counts) and key banks into
    a single ``[d, N * K_max]`` matrix.  A per-sensor throughput pass is then
    exactly one batched matmul for logits and one for cosine gates, instead of
    ``N`` Python-level loops.  Sensor weights default to ``float32`` for exact
    parity; ``dtype=torch.float16`` halves resident key/weight bytes.
    """

    def __init__(
        self,
        sensors: Union[Mapping[str, object], Sequence[object]],
        *,
        dtype: torch.dtype = torch.float32,
        device: Optional[torch.device] = None,
    ) -> None:
        if isinstance(sensors, Mapping):
            self.names: List[str] = [str(k) for k in sensors.keys()]
            items = list(sensors.values())
        else:
            items = list(sensors)
            self.names = [
                str(getattr(s, "name", getattr(s, "slot", f"sensor-{i}")))
                for i, s in enumerate(items)
            ]
        if not items:
            raise ValueError("BatchedSensorBank requires at least one sensor")
        self.sensors = items
        self.n = len(items)
        self.dtype = dtype
        target_device = torch.device(device) if device is not None else None

        heads = [_sensor_head(s) for s in items]
        dims = {int(h.weight.shape[1]) for h in heads}
        if len(dims) != 1:
            raise ValueError(f"sensor feature dimensions disagree: {sorted(dims)}")
        self.k_bus = dims.pop()
        self.class_counts: List[int] = [int(h.weight.shape[0]) for h in heads]
        self.max_classes = max(self.class_counts)
        self.labels: List[List[str]] = [list(h.labels) for h in heads]
        self.thresholds = torch.tensor(
            [float(h.gate_threshold) for h in heads],
            dtype=torch.float32,
            device=target_device,
        )

        weight = torch.zeros(
            self.k_bus, self.n * self.max_classes, dtype=dtype, device=target_device
        )
        bias = torch.zeros(
            self.n * self.max_classes, dtype=dtype, device=target_device
        )
        class_mask = torch.zeros(
            self.n, self.max_classes, dtype=torch.bool, device=target_device
        )
        max_keys = max(int(h.keys.shape[0]) for h in heads)
        keys = torch.zeros(
            self.k_bus, self.n * max_keys, dtype=dtype, device=target_device
        )
        key_mask = torch.zeros(
            self.n, max_keys, dtype=torch.bool, device=target_device
        )
        for i, head in enumerate(heads):
            w = head.weight.float()
            mu = head.mu.float()
            sd = head.sd.float().clamp_min(1e-12)
            w_eff = (w / sd.unsqueeze(0)).to(dtype)
            b_eff = (
                head.bias.float() - (mu / sd) @ w.T
            ).to(dtype)
            c = w_eff.shape[0]
            start = i * self.max_classes
            weight[:, start : start + c] = w_eff.T
            bias[start : start + c] = b_eff
            class_mask[i, :c] = True
            k = head.keys.float()
            k = F.normalize(k, dim=-1, eps=1e-12).to(dtype)
            kc = k.shape[0]
            kstart = i * max_keys
            keys[:, kstart : kstart + kc] = k.T
            key_mask[i, :kc] = True

        self.weight = weight
        self.bias = bias
        self.class_mask = class_mask
        self.keys = keys
        self.key_mask = key_mask
        self.max_keys = max_keys
        self.matmul_calls = 0
        self.gate_matmul_calls = 0
        self.last_logits_input_shape: Optional[Tuple[int, ...]] = None
        self.last_logits_shape: Optional[Tuple[int, ...]] = None

    @property
    def weight_bytes(self) -> int:
        """Resident bytes for stacked classifier weights + key banks."""
        return int(
            self.weight.numel() * self.weight.element_size()
            + self.bias.numel() * self.bias.element_size()
            + self.keys.numel() * self.keys.element_size()
        )

    def _compute_logits(self, X: torch.Tensor) -> torch.Tensor:
        if X.dim() == 1:
            X = X.unsqueeze(0)
        if X.shape[-1] != self.k_bus:
            raise ValueError(
                f"expected feature width {self.k_bus}, got {tuple(X.shape)}"
            )
        if self.weight.device != X.device:
            self.weight = self.weight.to(X.device)
            self.bias = self.bias.to(X.device)
            self.keys = self.keys.to(X.device)
            self.class_mask = self.class_mask.to(X.device)
            self.key_mask = self.key_mask.to(X.device)
            self.thresholds = self.thresholds.to(X.device)
        # Folded normalization makes this the single batched matmul for all N
        # sensors: [B, d] @ [d, N * C_max] -> [B, N, C_max].
        self.matmul_calls += 1
        self.last_logits_input_shape = tuple(int(v) for v in X.shape)
        out = (X.to(self.dtype) @ self.weight).to(torch.float32) + self.bias.float()
        self.last_logits_shape = tuple(int(v) for v in out.shape)
        out = out.view(X.shape[0], self.n, self.max_classes)
        # Mask padded class slots to -inf so argmax/topk never selects them.
        neg_inf = torch.tensor(float("-inf"), dtype=out.dtype, device=out.device)
        out = torch.where(self.class_mask.unsqueeze(0), out, neg_inf)
        return out

    def _gates(self, gate_X: torch.Tensor) -> torch.Tensor:
        if gate_X.dim() == 1:
            gate_X = gate_X.unsqueeze(0)
        self.gate_matmul_calls += 1
        gx = F.normalize(gate_X.float(), dim=-1, eps=1e-12).to(self.dtype)
        raw = (gx @ self.keys).to(torch.float32)
        raw = raw.view(gate_X.shape[0], self.n, self.max_keys)
        neg_inf = torch.tensor(float("-inf"), dtype=raw.dtype, device=raw.device)
        raw = torch.where(self.key_mask.unsqueeze(0), raw, neg_inf)
        return raw.max(dim=-1).values

    def logits(self, X: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Batched classifier logits for shared features ``X [B, d]``."""
        out = self._compute_logits(X)
        return {
            name: out[:, i, : self.class_counts[i]]
            for i, name in enumerate(self.names)
        }

    def logits_diagonal(self, X_by_sensor: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Batched logits when row ``i`` of ``X [N, d]`` belongs to sensor ``i``.

        Still one matmul (``[N, d] @ [d, N * C_max]``); each sensor reads only
        its diagonal row/block.  This supports per-sensor pooled features such
        as :class:`SpanSensorBuild` contextual pooling.
        """
        out = self._compute_logits(X_by_sensor)
        if out.shape[0] != self.n:
            raise ValueError(
                f"logits_diagonal expects {self.n} rows (one per sensor), "
                f"got {out.shape[0]}"
            )
        return {
            name: out[i : i + 1, i, : self.class_counts[i]]
            for i, name in enumerate(self.names)
        }

    def _decode_reads(
        self,
        logits_by_name: Mapping[str, torch.Tensor],
        gates_by_name: Mapping[str, torch.Tensor],
    ) -> Dict[str, dict]:
        reads: Dict[str, dict] = {}
        for i, name in enumerate(self.names):
            lg = logits_by_name[name]
            gate = gates_by_name[name]
            threshold = float(self.thresholds[i])
            if self.class_counts[i] >= 2:
                vals, idx = lg.topk(2, dim=-1)
                margin = vals[:, 0] - vals[:, 1]
            else:
                idx = lg.argmax(dim=-1, keepdim=True)
                margin = torch.zeros_like(gate)
            labels = self.labels[i]
            fired = gate > threshold
            reads[name] = {
                "index": idx[:, 0],
                "label": [labels[int(v)] for v in idx[:, 0].tolist()],
                "margin": margin,
                "gate": gate,
                "fired": fired,
            }
        return reads

    @torch.no_grad()
    def read(
        self,
        X: Optional[torch.Tensor] = None,
        gate_X: Optional[torch.Tensor] = None,
        *,
        features: Optional[Union[Mapping[str, torch.Tensor], torch.Tensor]] = None,
        gate_features: Optional[
            Union[Mapping[str, torch.Tensor], torch.Tensor]
        ] = None,
    ) -> Dict[str, dict]:
        """Read all sensors; parity with looping ``sensor.read``.

        Pass either a shared ``X [B, d]`` (and optional ``gate_X``) or
        ``features`` as a mapping ``name -> [B, d]`` / ``[d]`` (per-sensor
        features evaluated with a single diagonal batched matmul).
        """
        if features is None:
            if X is None:
                raise ValueError("provide X or features")
            logits_by_name = self.logits(X)
            gate_tensor = X if gate_X is None else gate_X
            gates = self._gates(gate_tensor)
            gates_by_name = {
                name: gates[:, i] for i, name in enumerate(self.names)
            }
        else:
            if isinstance(features, Mapping):
                rows = []
                for name in self.names:
                    value = features[name]
                    if value.dim() == 1:
                        value = value.unsqueeze(0)
                    if value.shape[0] != 1:
                        raise ValueError(
                            "mapping features must be single-row per sensor"
                        )
                    rows.append(value[0])
                stacked = torch.stack(rows, dim=0)
            else:
                stacked = features
            logits_by_name = self.logits_diagonal(stacked)
            if gate_features is None:
                gate_stacked = stacked
            elif isinstance(gate_features, Mapping):
                gate_rows = []
                for name in self.names:
                    value = gate_features[name]
                    if value.dim() == 1:
                        value = value.unsqueeze(0)
                    gate_rows.append(value[0])
                gate_stacked = torch.stack(gate_rows, dim=0)
            else:
                gate_stacked = gate_features
            # Diagonal gate matmul still uses the bank's single stacked matmul.
            if gate_stacked.dim() == 1:
                gate_stacked = gate_stacked.unsqueeze(0)
            self.gate_matmul_calls += 1
            gx = F.normalize(gate_stacked.float(), dim=-1, eps=1e-12).to(self.dtype)
            raw = (gx @ self.keys).to(torch.float32)
            raw = raw.view(gate_stacked.shape[0], self.n, self.max_keys)
            neg_inf = torch.tensor(float("-inf"), dtype=raw.dtype, device=raw.device)
            raw = torch.where(self.key_mask.unsqueeze(0), raw, neg_inf)
            gate_diag = raw.max(dim=-1).values
            gates_by_name = {
                name: gate_diag[i : i + 1, i] for i, name in enumerate(self.names)
            }
        return self._decode_reads(logits_by_name, gates_by_name)


@torch.no_grad()
def read_sensors_batched(
    sensors: Union[Mapping[str, object], Sequence[object]],
    X: Optional[torch.Tensor] = None,
    gate_X: Optional[torch.Tensor] = None,
    *,
    features: Optional[Union[Mapping[str, torch.Tensor], torch.Tensor]] = None,
    gate_features: Optional[
        Union[Mapping[str, torch.Tensor], torch.Tensor]
    ] = None,
    dtype: torch.dtype = torch.float32,
    bank: Optional[BatchedSensorBank] = None,
) -> Dict[str, dict]:
    """Functional wrapper: one batched bank read for ``N`` sensors."""
    if bank is None:
        bank = BatchedSensorBank(sensors, dtype=dtype)
    return bank.read(
        X, gate_X, features=features, gate_features=gate_features
    )


class BatchedSpanSensorBank:
    """Batched read path for :class:`SpanSensorBuild`-style sensors.

    Each sensor may pool its own contextual feature using its own key/mode, so
    pooling + gate scoring runs vectorized per sensor, while all classifier
    heads still execute in one ``[N, d] @ [d, N * C_max]`` matmul.
    """

    def __init__(
        self,
        sensors: Union[Mapping[str, object], Sequence[object]],
        *,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if isinstance(sensors, Mapping):
            self.names = [str(k) for k in sensors.keys()]
            items = list(sensors.values())
        else:
            items = list(sensors)
            self.names = [
                str(getattr(s, "name", f"sensor-{i}"))
                for i, s in enumerate(items)
            ]
        self.sensors = items
        self._heads = [_sensor_head(s) for s in items]
        self.bank = BatchedSensorBank(
            {name: self._heads[i] for i, name in enumerate(self.names)},
            dtype=dtype,
        )

    @property
    def matmul_calls(self) -> int:
        return self.bank.matmul_calls

    @property
    def weight_bytes(self) -> int:
        return self.bank.weight_bytes

    @torch.no_grad()
    def read(
        self,
        tokens: torch.Tensor,
        indices: Optional[
            Union[Mapping[str, Sequence[int]], Sequence[Sequence[int]]]
        ] = None,
    ) -> Dict[str, dict]:
        pooled_rows: List[torch.Tensor] = []
        scores: List[float] = []
        for i, sensor in enumerate(self.sensors):
            if indices is None:
                token_indices: Sequence[int] = ()
            elif isinstance(indices, Mapping):
                token_indices = indices.get(self.names[i], ()) or ()
            else:
                token_indices = indices[i] if i < len(indices) else ()
            span_mode = str(getattr(sensor, "span_mode", "top5"))
            if not is_contextual_span_mode(span_mode) and not token_indices:
                # Match SpanSensorBuild.read: legacy empty spans stay closed at 0.0.
                dim = int(self._heads[i].weight.shape[1])
                pooled_rows.append(torch.zeros(dim, dtype=torch.float32, device=tokens.device))
                scores.append(0.0)
                continue
            pooled = sensor.pool(tokens, token_indices).float()
            pooled_rows.append(pooled.reshape(-1))
            gate_mode = str(getattr(sensor, "gate_mode", "cosine"))
            if gate_mode == "linear":
                weight = sensor.linear_weight.float().to(pooled.device)
                bias = float(getattr(sensor, "linear_bias", 0.0) or 0.0)
                z = (pooled.reshape(-1) * weight).sum() + bias
                scores.append(float(torch.sigmoid(z).item()))
            else:
                key = sensor.key.float().to(pooled.device).reshape(1, -1)
                compare = pooled.reshape(1, -1)
                center = getattr(sensor, "gate_center", None)
                if center is not None:
                    compare = compare - center.float().to(pooled.device).reshape(1, -1)
                score = float(torch.clamp(
                    F.cosine_similarity(compare, key), min=0.0
                ).item())
                scores.append(score)
        stacked = torch.stack(pooled_rows, dim=0)
        logits_by_name = self.bank.logits_diagonal(stacked)
        reads: Dict[str, dict] = {}
        for i, sensor in enumerate(self.sensors):
            score = scores[i]
            fired = bool(score > float(getattr(sensor, "threshold", 0.0)))
            if not fired:
                reads[self.names[i]] = {
                    "label": sensor.closed_label,
                    "fired": False,
                    "score": score,
                    "confidence": 0.0,
                }
                continue
            lg = logits_by_name[self.names[i]].squeeze(0)
            probs = torch.softmax(lg, dim=-1)
            idx = int(probs.argmax())
            reads[self.names[i]] = {
                "label": sensor.active_labels[idx],
                "fired": True,
                "score": score,
                "confidence": float(probs[idx]),
            }
        return reads


@torch.no_grad()
def read_span_sensors_batched(
    sensors: Union[Mapping[str, object], Sequence[object]],
    tokens: torch.Tensor,
    indices: Optional[
        Union[Mapping[str, Sequence[int]], Sequence[Sequence[int]]]
    ] = None,
    *,
    dtype: torch.dtype = torch.float32,
    bank: Optional[BatchedSpanSensorBank] = None,
) -> Dict[str, dict]:
    """Batched equivalent of looping ``sensor.read(tokens, indices)``."""
    if bank is None:
        bank = BatchedSpanSensorBank(sensors, dtype=dtype)
    return bank.read(tokens, indices)


def benchmark_sensor_batch(
    sensors: Union[Mapping[str, object], Sequence[object]],
    X: torch.Tensor,
    *,
    warmup: int = 3,
    iters: int = 20,
    dtype: torch.dtype = torch.float32,
) -> dict:
    """Measure batched vs per-sensor-loop latency and parity (CPU/GPU agnostic)."""
    import time

    bank = BatchedSensorBank(sensors, dtype=dtype)
    names = bank.names
    loop_sensors = [bank.sensors[names.index(n)] for n in names]
    # Warmup
    for _ in range(warmup):
        bank.read(X)
        for s in loop_sensors:
            _sensor_head(s).read(X)
    start = time.perf_counter()
    for _ in range(iters):
        batched = bank.read(X)
    batched_ms = (time.perf_counter() - start) * 1000.0 / max(1, iters)
    start = time.perf_counter()
    loop_reads = {}
    for _ in range(iters):
        for name, s in zip(names, loop_sensors):
            loop_reads[name] = _sensor_head(s).read(X)
    loop_ms = (time.perf_counter() - start) * 1000.0 / max(1, iters)
    max_diff = 0.0
    for name in names:
        max_diff = max(
            max_diff,
            float((batched[name]["gate"] - loop_reads[name]["gate"]).abs().max()),
            float((batched[name]["margin"] - loop_reads[name]["margin"]).abs().max()),
        )
    return {
        "n_sensors": bank.n,
        "batched_ms": batched_ms,
        "loop_ms": loop_ms,
        "speedup": loop_ms / batched_ms if batched_ms > 0 else float("inf"),
        "max_diff": max_diff,
        "weight_bytes": bank.weight_bytes,
        "logits_matmul_calls": bank.matmul_calls,
        "logits_matmul_shape": bank.last_logits_shape,
    }
