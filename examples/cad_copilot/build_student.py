"""Phase 3 compilation for the CAD copilot.

The compiler reuses the ONB Slot-0 bus, ``PrefillSensor``, ``contrast_span_pool``,
and ``train_cartridge`` primitives.  Trigger spans from ``dataset_gen`` are mapped
from characters to tokenizer offsets before any pooling; NONE/CLEAN examples have
no span and therefore receive a closed gate rather than a whole-prompt feature.

The CPU dry-run is the testable path.  The model-backed path caches the early
``S_read`` bus for sensors and trains one independent writer cartridge per target.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from onb.cartridge import load_nmod, save_nmod  # noqa: E402
from onb.chat import (  # noqa: E402
    char_spans_to_token_indices,
    make_prompt_formatter,
    render_chat_prompt,
    shift_char_spans,
    span_token_indices_for_prompt,
    stop_token_ids,
    strip_stop_markers,
)
from onb.sensors import (  # noqa: E402
    CALIBRATION_STRATEGIES,
    PrefillSensor,
    SAFETY_MARGIN_MODES,
    SENSOR_SPAN_MODES,
    calibrate_gate,
    contextual_span_pool,
    contrastive_mean_direction,
    is_contextual_span_mode,
)
from onb.slot0 import contrast_scores, contrast_span_pool  # noqa: E402
from onb.trainer import adapt_cartridge, train_cartridge  # noqa: E402

from examples.cad_copilot.dataset_gen import (  # noqa: E402
    DatasetBundle,
    Example,
    INTENT_LABELS,
    SAFETY_LABELS,
    WRITER_LABELS,
    generate_dataset,
)

INTENT_ACTIVE = tuple(label for label in INTENT_LABELS if label != "NONE")
SAFETY_ACTIVE = tuple(label for label in SAFETY_LABELS if label != "CLEAN")
SENSOR_LABELS = {"cad_intent": INTENT_ACTIVE, "cad_safety": SAFETY_ACTIVE}


class StudentBuildError(RuntimeError):
    pass


@dataclass(frozen=True)
class SpanMap:
    text: str
    char_spans: tuple[tuple[int, int], ...]
    token_indices: tuple[int, ...]


@dataclass
class SpanSensorBuild:
    name: str
    active_labels: tuple[str, ...]
    closed_label: str
    span_mode: str
    key: torch.Tensor
    head: PrefillSensor
    threshold: float
    calibration: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    contextual_tail_offset: int = 0
    contextual_k: int = 1
    sensor_slot_index: int = 0
    read_layer: Optional[int] = None
    in_domain_negatives_n: int = 0
    gate_center: Optional[torch.Tensor] = None
    gate_mode: str = "cosine"
    linear_weight: Optional[torch.Tensor] = None
    linear_bias: Optional[float] = None

    def pool(self, tokens: torch.Tensor, token_indices: Sequence[int]) -> torch.Tensor:
        """Pool trigger tokens (legacy) or full context (opt-in contextual modes).

        Contextual modes intentionally ignore ``token_indices`` so a missing
        literal trigger phrase never collapses the sensor to a zero vector.
        """
        if is_contextual_span_mode(self.span_mode):
            return contextual_span_pool(
                tokens, self.key, self.span_mode,
                tail_offset=self.contextual_tail_offset,
                k=self.contextual_k,
            )
        if not token_indices:
            return torch.zeros(self.head.weight.shape[1], dtype=torch.float32)
        return contrast_span_pool(
            tokens[list(token_indices)], self.key, self.span_mode
        ).float()

    def score(self, tokens: torch.Tensor, token_indices: Sequence[int]) -> float:
        if not is_contextual_span_mode(self.span_mode) and not token_indices:
            return 0.0
        pooled = self.pool(tokens, token_indices).float()
        if self.gate_mode == "linear":
            if self.linear_weight is None:
                raise StudentBuildError(f"{self.name}: linear gate missing weight")
            weight = self.linear_weight.float().to(pooled.device)
            bias = float(self.linear_bias or 0.0)
            z = (pooled.reshape(-1) * weight).sum() + bias
            return float(torch.sigmoid(z).item())
        if self.gate_center is not None:
            pooled = pooled - self.gate_center.float().to(pooled.device)
        return float(torch.clamp(F.cosine_similarity(
            pooled.reshape(1, -1), self.key.float().reshape(1, -1)
        ), min=0.0).item())

    def read(self, tokens: torch.Tensor, token_indices: Sequence[int]) -> dict[str, Any]:
        score = self.score(tokens, token_indices)
        fired = bool(score > self.threshold)
        if not fired:
            return {"label": self.closed_label, "fired": False, "score": score,
                    "confidence": 0.0}
        pooled = self.pool(tokens, token_indices)
        logits = self.head.logits(pooled.unsqueeze(0)).squeeze(0)
        probs = torch.softmax(logits, dim=-1)
        idx = int(probs.argmax())
        return {
            "label": self.active_labels[idx],
            "fired": True,
            "score": score,
            "confidence": float(probs[idx]),
        }

    def save(self, path: str | Path) -> None:
        torch.save({
            "kind": "onb.cad.span_sensor",
            "name": self.name,
            "active_labels": list(self.active_labels),
            "closed_label": self.closed_label,
            "span_mode": self.span_mode,
            "key": self.key.cpu(),
            "threshold": self.threshold,
            "head": {
                "weight": self.head.weight.cpu(),
                "bias": self.head.bias.cpu(),
                "mu": self.head.mu.cpu(),
                "sd": self.head.sd.cpu(),
                "keys": self.head.keys.cpu(),
                "labels": self.head.labels,
                "slot": self.head.slot,
            },
            "calibration": self.calibration,
            "metrics": self.metrics,
            "contextual_tail_offset": int(self.contextual_tail_offset),
            "contextual_k": int(self.contextual_k),
            "sensor_slot_index": int(self.sensor_slot_index),
            "read_layer": (
                int(self.read_layer) if self.read_layer is not None else None
            ),
            "in_domain_negatives_n": int(self.in_domain_negatives_n),
            "gate_center": (
                self.gate_center.cpu()
                if self.gate_center is not None else None
            ),
            "gate_mode": self.gate_mode,
            "linear_weight": (
                self.linear_weight.cpu()
                if self.linear_weight is not None else None
            ),
            "linear_bias": (
                float(self.linear_bias)
                if self.linear_bias is not None else None
            ),
        }, str(path))

    @classmethod
    def load(cls, path: str | Path) -> "SpanSensorBuild":
        data = torch.load(str(path), map_location="cpu", weights_only=False)
        h = data["head"]
        head = PrefillSensor(
            weight=h["weight"], bias=h["bias"], mu=h["mu"], sd=h["sd"],
            keys=h["keys"], gate_threshold=float(data["threshold"]),
            labels=list(h["labels"]), slot=h["slot"],
        )
        return cls(
            name=data["name"],
            active_labels=tuple(data["active_labels"]),
            closed_label=data["closed_label"],
            span_mode=data["span_mode"],
            key=data["key"],
            head=head,
            threshold=float(data["threshold"]),
            calibration=dict(data.get("calibration", {})),
            metrics=dict(data.get("metrics", {})),
            contextual_tail_offset=int(data.get("contextual_tail_offset", 0)),
            contextual_k=int(data.get("contextual_k", 1)),
            sensor_slot_index=int(data.get("sensor_slot_index", 0)),
            read_layer=(
                int(data["read_layer"])
                if data.get("read_layer") is not None else None
            ),
            in_domain_negatives_n=int(data.get("in_domain_negatives_n", 0)),
            gate_center=(
                data.get("gate_center").cpu()
                if data.get("gate_center") is not None else None
            ),
            gate_mode=str(data.get("gate_mode", "cosine")),
            linear_weight=(
                data.get("linear_weight").cpu()
                if data.get("linear_weight") is not None else None
            ),
            linear_bias=(
                float(data["linear_bias"])
                if data.get("linear_bias") is not None else None
            ),
        )


def token_offsets(tokenizer: Any, text: str) -> list[tuple[int, int]]:
    from onb.chat import token_offsets as _token_offsets
    return _token_offsets(tokenizer, text)


def map_example_spans(
    tokenizer: Any,
    examples: Iterable[Example],
    *,
    use_chat_template: bool = True,
) -> dict[str, SpanMap]:
    """Map raw-prompt character trigger spans to tokens in the rendered template."""
    out: dict[str, SpanMap] = {}
    for ex in examples:
        rendered = render_chat_prompt(
            tokenizer, ex.text, use_chat_template=use_chat_template
        )
        offsets = token_offsets(tokenizer, rendered)
        shifted = shift_char_spans(ex.text, rendered, ex.trigger_spans)
        out[ex.example_id] = SpanMap(
            text=ex.text,
            char_spans=tuple(ex.trigger_spans),
            token_indices=tuple(char_spans_to_token_indices(shifted, offsets)),
        )
    return out


def _format_runtime_prompt(runtime: Any, prompt: str, use_chat_template: bool) -> str:
    formatter = getattr(runtime, "format_prompt", None)
    if callable(formatter):
        return formatter(prompt)
    return render_chat_prompt(
        runtime.tokenizer, prompt, use_chat_template=use_chat_template
    )


@torch.no_grad()
def cache_s_read_bus(
    runtime: Any,
    prompts: Sequence[str],
    *,
    use_chat_template: bool = True,
    slot_index: int = 0,
    read_layer: Optional[int] = None,
) -> dict[str, torch.Tensor]:
    """Cache canonical bus activations for ``slot_index`` (default Slot 0).

    ``read_layer`` selects which physical host layer to read (0-based, default
    16 for the semantic recipe). ``None`` falls back to the slot's configured
    ``layer_idx`` so legacy v0.6.x/v0.7.1 artifacts keep loading unchanged.
    """
    slot_index = int(slot_index)
    if slot_index < 0 or slot_index not in runtime.profile.slots:
        raise StudentBuildError(f"unknown sensor slot_index {slot_index!r}")
    cache: dict[str, torch.Tensor] = {}
    if read_layer is None:
        layer = int(runtime.profile.slots[slot_index].layer_idx)
    else:
        layer = int(read_layer)
        if layer < 0:
            raise StudentBuildError(f"read_layer must be >= 0, got {read_layer!r}")
    for prompt in dict.fromkeys(prompts):
        rendered = _format_runtime_prompt(runtime, prompt, use_chat_template)
        ids = runtime.tokenizer(rendered, return_tensors="pt").input_ids.to(runtime.device)
        out = runtime.model(input_ids=ids, output_hidden_states=True)
        states = out.hidden_states
        idx = layer + 1
        if idx >= len(states):
            raise StudentBuildError(
                f"read_layer {layer} out of range for host hidden_states "
                f"(len={len(states)})"
            )
        cache[prompt] = runtime.encode_bus(
            states[idx][0], slot_index
        ).float().cpu()
    return cache


@torch.no_grad()
def cache_h_pre_slot0(
    runtime: Any,
    prompts: Sequence[str],
    *,
    use_chat_template: bool = True,
) -> dict[str, torch.Tensor]:
    """Cache the frozen prefix hidden state just before the first ONB slot.

    This is the reusable prefix-cache artifact for writer compilation/inference.
    The layer is the documented early band (58% depth), before the first ONB slot.
    """
    layers = getattr(runtime.model, "model", None)
    layer_list = getattr(layers, "layers", None)
    if layer_list is None:
        raise StudentBuildError("host model does not expose transformer layers")
    layer_index = max(0, int(round(len(layer_list) * 0.58)) - 1)
    cache: dict[str, torch.Tensor] = {}
    for prompt in dict.fromkeys(prompts):
        rendered = _format_runtime_prompt(runtime, prompt, use_chat_template)
        ids = runtime.tokenizer(rendered, return_tensors="pt").input_ids.to(runtime.device)
        out = runtime.model(input_ids=ids, output_hidden_states=True)
        cache[prompt] = out.hidden_states[layer_index].float().cpu()
    return cache


def _pooled_for_example(
    features: Mapping[str, torch.Tensor],
    span_map: SpanMap,
    key: torch.Tensor,
    mode: str,
    *,
    tail_offset: int = 0,
    k: int = 1,
) -> torch.Tensor:
    tokens = features[span_map.text]
    if is_contextual_span_mode(mode):
        return contextual_span_pool(
            tokens, key, mode, tail_offset=tail_offset, k=k
        )
    if not span_map.token_indices:
        return torch.zeros(tokens.shape[-1], dtype=torch.float32)
    return contrast_span_pool(tokens[list(span_map.token_indices)], key, mode).float()


def _pooled_text(
    tokens: torch.Tensor,
    key: torch.Tensor,
    mode: str,
    *,
    tail_offset: int = 0,
    k: int = 1,
) -> torch.Tensor:
    if is_contextual_span_mode(mode):
        return contextual_span_pool(
            tokens, key, mode, tail_offset=tail_offset, k=k
        )
    return torch.zeros(tokens.shape[-1], dtype=torch.float32)


def midpoint_threshold(
    positives: Sequence[float],
    calibration_neutrals: Sequence[float],
    heldout_neutrals: Sequence[float],
) -> dict[str, Any]:
    """Midpoint gate calibration used by sensors and writer cartridges."""
    return _midpoint_calibration(positives, calibration_neutrals, heldout_neutrals)


def _writer_gate_prompt(ex: Example) -> str:
    if ex.trigger_spans:
        start, end = ex.trigger_spans[0]
        return ex.text[start:end]
    return ex.text


def harden_writer_gate(
    runtime: Any,
    cartridge: Any,
    module_id: str,
    positive_prompts: Sequence[str],
    calibration_neutrals: Sequence[str],
    heldout_neutrals: Sequence[str],
    *,
    cache: Optional[Mapping[str, torch.Tensor]] = None,
    use_chat_template: bool = True,
) -> dict[str, Any]:
    """Apply the 50/500 midpoint rule to a trained writer's entry-slot keys."""
    prompts = list(dict.fromkeys(
        list(positive_prompts) + list(calibration_neutrals) + list(heldout_neutrals)
    ))
    bus = (dict(cache) if cache is not None
           else cache_s_read_bus(runtime, prompts, use_chat_template=use_chat_template))
    key_bank = cartridge.keys.get(0)
    if key_bank is None:
        raise StudentBuildError(f"{module_id}: writer cartridge has no Slot-0 keys")
    key_bank = F.normalize(key_bank.float().cpu(), dim=-1)

    def score(text: str) -> float:
        tokens = bus[text].float()
        return float((F.normalize(tokens, dim=-1) @ key_bank.T).max().item())

    task_scores = [score(p) for p in positive_prompts]
    cal_scores = [score(p) for p in calibration_neutrals]
    held_scores = [score(p) for p in heldout_neutrals]
    calibration = _midpoint_calibration(task_scores, cal_scores, held_scores)
    threshold = calibration["midpoint"]
    if threshold <= 0:
        threshold = 1e-6
        calibration["forced_floor"] = True
    cartridge.manifest["sim_threshold"] = float(threshold)
    cartridge.manifest["cad_gate_calibration"] = calibration
    runtime.sim_thresholds[module_id] = float(threshold)
    return calibration


def _midpoint_calibration(
    positives: Sequence[float],
    calibration_neutrals: Sequence[float],
    heldout_neutrals: Sequence[float],
) -> dict[str, Any]:
    cal = [float(v) for v in calibration_neutrals]
    held = [float(v) for v in heldout_neutrals]
    task = [float(v) for v in positives]
    max_cal = max(cal) if cal else 0.0
    min_task = min(task) if task else 0.0
    midpoint = (max_cal + min_task) / 2.0
    feasible = max_cal < min_task
    return {
        "cal_max": max_cal,
        "task_min": min_task,
        "task_max": max(task) if task else 0.0,
        "midpoint": midpoint,
        "feasible": feasible,
        "cal_false_fires": sum(v > midpoint for v in cal),
        "heldout_false_fires": sum(v > midpoint for v in held),
        "cal_n": len(cal),
        "heldout_n": len(held),
    }


def user_turn_tail_offset(
    tokenizer: Any,
    prompt: str,
    *,
    use_chat_template: bool = True,
) -> int:
    """Tokens after the final raw-prompt token in the rendered chat prompt."""
    from onb.chat import prompt_text_offset

    rendered = render_chat_prompt(
        tokenizer, prompt, use_chat_template=use_chat_template
    )
    offsets = token_offsets(tokenizer, rendered)
    base = prompt_text_offset(prompt, rendered)
    indices = char_spans_to_token_indices(
        [(base, base + len(prompt))], offsets
    )
    if not indices:
        return 0
    try:
        length = int(tokenizer(rendered, return_tensors="pt").input_ids.shape[1])
    except Exception:  # pragma: no cover - defensive for tiny fake tokenizers
        length = len(offsets)
    return max(0, length - 1 - indices[-1])


def compile_span_sensor(
    name: str,
    active_examples: Sequence[Example],
    labels: Sequence[str],
    features: Mapping[str, torch.Tensor],
    spans: Mapping[str, SpanMap],
    *,
    closed_label: str,
    calibration_neutrals: Sequence[Example],
    heldout_neutrals: Sequence[Example],
    span_mode: str = "top5",
    steps: int = 300,
    seed: int = 0,
    contextual_tail_offset: int = 0,
    contextual_k: int = 1,
    calibration_strategy: str = "max_midpoint",
    target_fpr: float = 0.01,
    safety_margin: float = 0.01,
    in_domain_negatives: Sequence[str] = (),
    sensor_slot_index: int = 0,
    read_layer: Optional[int] = None,
    safety_margin_mode: str = "absolute",
    gate_mode: str = "cosine",
    gate_l2: float = 0.01,
    gate_standardize: bool = True,
) -> SpanSensorBuild:
    """Fit a phrase-span readout over active classes and close NONE/CLEAN.

    ``features`` is an ``S_read`` cache keyed by full prompt text.  Legacy
    pooling modes use only mapped trigger-token features and keep the historical
    zero-vector neutral gate.  Opt-in contextual modes (``full_turn``,
    ``last_user_token``, ``last_k_user_tokens``, ``contextual_pool``) evaluate
    every prompt over its full context and score calibration/held-out neutrals
    through the same path.  ``calibration_strategy`` defaults to the historical
    ``max_midpoint`` rule; ``quantile_fpr`` / ``youden_j`` / ``f1_balanced`` are
    opt-in and never read held-out eval items.

    ``in_domain_negatives`` is an optional list of non-actionable but
    topic-overlapping prompt texts (disjoint from calibration/held-out/eval);
    their pooled features are subtracted from the positive mean to form the
    contrastive linear gate direction.  ``gate_mode="ridge"`` / ``"logistic"``
    instead fits a single L2-regularized linear hyperplane gate on active vs.
    in-domain-negative pooled features (score = sigmoid(w.x + b)).
    ``safety_margin_mode`` selects absolute or scale-aware (``std`` / ``iqr``)
    margins for ``quantile_fpr``.  ``sensor_slot_index`` records which
    host-profile bus slot the cached features came from (default 0, preserving
    0.6.x behavior).
    """
    if span_mode not in SENSOR_SPAN_MODES:
        raise StudentBuildError(f"{name}: unknown span_mode {span_mode!r}")
    if calibration_strategy not in CALIBRATION_STRATEGIES:
        raise StudentBuildError(
            f"{name}: unknown calibration_strategy {calibration_strategy!r}"
        )
    gate_mode = str(gate_mode or "cosine").strip().lower()
    if gate_mode not in ("cosine", "ridge", "logistic"):
        raise StudentBuildError(
            f"{name}: unknown gate_mode {gate_mode!r}; expected cosine, ridge, logistic"
        )
    if safety_margin_mode not in SAFETY_MARGIN_MODES:
        raise StudentBuildError(
            f"{name}: unknown safety_margin_mode {safety_margin_mode!r}; "
            f"expected one of {', '.join(SAFETY_MARGIN_MODES)}"
        )
    try:
        contextual_k = int(contextual_k)
    except (TypeError, ValueError) as exc:
        raise StudentBuildError(f"{name}: contextual_k must be an integer") from exc
    if contextual_k < 1:
        raise StudentBuildError(f"{name}: contextual_k must be >= 1")
    try:
        sensor_slot_index = int(sensor_slot_index)
    except (TypeError, ValueError) as exc:
        raise StudentBuildError(f"{name}: sensor_slot_index must be an integer") from exc
    if sensor_slot_index < 0:
        raise StudentBuildError(f"{name}: sensor_slot_index must be >= 0")
    if read_layer is not None:
        try:
            read_layer = int(read_layer)
        except (TypeError, ValueError) as exc:
            raise StudentBuildError(f"{name}: read_layer must be an integer") from exc
        if read_layer < 0:
            raise StudentBuildError(f"{name}: read_layer must be >= 0")
    contextual = is_contextual_span_mode(span_mode)
    in_domain_negatives = tuple(str(t) for t in (in_domain_negatives or ()))
    if in_domain_negatives and not contextual:
        raise StudentBuildError(
            f"{name}: in_domain_negatives requires a contextual span_mode"
        )
    if gate_mode in ("ridge", "logistic") and not contextual:
        raise StudentBuildError(
            f"{name}: {gate_mode} gate requires a contextual span_mode"
        )
    if gate_mode in ("ridge", "logistic") and not in_domain_negatives:
        raise StudentBuildError(
            f"{name}: {gate_mode} gate requires in_domain_negatives as fit negatives"
        )
    missing_negs = [t for t in in_domain_negatives if t not in features]
    if missing_negs:
        raise StudentBuildError(
            f"{name}: in-domain negative feature missing for {missing_negs[0]!r}"
        )
    active_examples = tuple(active_examples)
    if not active_examples:
        raise StudentBuildError(f"{name}: no active examples")
    for ex in active_examples:
        if ex.label not in labels:
            raise StudentBuildError(f"{name}: unexpected active label {ex.label}")
        if not spans[ex.example_id].token_indices:
            raise StudentBuildError(f"{name}: positive example {ex.example_id} has no tokens")

    pos_tokens = None
    trigger_key = None
    if (not contextual) or span_mode == "contextual_pool":
        pos_tokens = torch.cat([
            features[spans[ex.example_id].text][list(spans[ex.example_id].token_indices)]
            for ex in active_examples
        ], dim=0).float()
        trigger_key = F.normalize(pos_tokens.mean(0), dim=-1)

    lmap = {label: i for i, label in enumerate(labels)}
    gate_center: Optional[torch.Tensor] = None
    linear_weight: Optional[torch.Tensor] = None
    linear_bias: Optional[float] = None
    neg_Xtr: Optional[torch.Tensor] = None
    if contextual:
        if span_mode == "contextual_pool":
            key = trigger_key
            Xtr = torch.stack([
                _pooled_for_example(
                    features, spans[ex.example_id], key, span_mode,
                    tail_offset=contextual_tail_offset,
                    k=contextual_k,
                )
                for ex in active_examples
            ])
            if in_domain_negatives:
                neg_Xtr = torch.stack([
                    contextual_span_pool(
                        features[text], key, span_mode,
                        tail_offset=contextual_tail_offset,
                        k=contextual_k,
                    )
                    for text in in_domain_negatives
                ])
        else:
            Xtr = torch.stack([
                contextual_span_pool(
                    features[spans[ex.example_id].text],
                    None,
                    span_mode,
                    tail_offset=contextual_tail_offset,
                    k=contextual_k,
                )
                for ex in active_examples
            ])
            if in_domain_negatives:
                neg_Xtr = torch.stack([
                    contextual_span_pool(
                        features[text], None, span_mode,
                        tail_offset=contextual_tail_offset,
                        k=contextual_k,
                    )
                    for text in in_domain_negatives
                ])
            key = F.normalize(Xtr.mean(0), dim=-1)
        if gate_mode in ("ridge", "logistic"):
            assert neg_Xtr is not None
            Xall = torch.cat([Xtr.float(), neg_Xtr.float()], dim=0)
            yall = torch.cat([
                torch.ones(Xtr.shape[0], dtype=torch.float32),
                torch.zeros(neg_Xtr.shape[0], dtype=torch.float32),
            ])
            if bool(gate_standardize):
                g_mu = Xall.mean(0)
                g_sd = Xall.std(0) + 1e-6
            else:
                g_mu = torch.zeros(Xall.shape[1])
                g_sd = torch.ones(Xall.shape[1])
            Xs = (Xall - g_mu) / g_sd
            if gate_mode == "ridge":
                A = torch.cat([Xs, torch.ones(len(Xs), 1)], 1)
                D = torch.eye(A.shape[1])
                D[-1, -1] = 0.0
                sol = torch.linalg.solve(
                    A.T @ A + float(gate_l2) * D, A.T @ yall
                )
                w_std, b_std = sol[:-1], float(sol[-1])
            else:
                w = torch.zeros(Xs.shape[1], requires_grad=True)
                b = torch.zeros((), requires_grad=True)
                opt = torch.optim.LBFGS(
                    [w, b], lr=0.5, max_iter=400,
                    line_search_fn="strong_wolfe",
                )
                lam = float(gate_l2)

                def _closure():
                    opt.zero_grad()
                    z = Xs @ w + b
                    loss = F.binary_cross_entropy_with_logits(z, yall)
                    loss = loss + 0.5 * lam * (w @ w)
                    loss.backward()
                    return loss

                opt.step(_closure)
                w_std, b_std = w.detach(), float(b.detach())
            # Fold standardization into raw-feature linear gate parameters.
            linear_weight = (w_std / g_sd).detach().float()
            linear_bias = float(b_std - ((g_mu / g_sd) * w_std).sum().item())
            key = F.normalize(linear_weight.reshape(1, -1), dim=-1).squeeze(0)
        elif gate_mode == "cosine":
            if in_domain_negatives:
                assert neg_Xtr is not None
                if span_mode == "contextual_pool":
                    gate_center = neg_Xtr.mean(0)
                    # Historical contextual_pool key remains the trigger key;
                    # only the score center is shifted.
                else:
                    gate_center = neg_Xtr.mean(0)
                    key = F.normalize(Xtr.mean(0) - gate_center, dim=-1)
            # else key already normalized positive mean
    else:
        key = trigger_key
        Xtr = torch.stack([
            _pooled_for_example(features, spans[ex.example_id], key, span_mode)
            for ex in active_examples
        ])
    ytr = torch.tensor([lmap[ex.label] for ex in active_examples], dtype=torch.long)
    dim = Xtr.shape[-1]
    null = torch.zeros((1, dim), dtype=torch.float32)
    head = PrefillSensor.fit(
        Xtr, ytr, null, labels=list(labels), slot=span_mode,
        gate_X=Xtr, gate_null=null, steps=steps, seed=seed,
    )

    def _score_feature(tokens: torch.Tensor, pooled: torch.Tensor) -> float:
        score_vec = pooled.float()
        if gate_mode in ("ridge", "logistic"):
            if linear_weight is None:
                raise StudentBuildError(f"{name}: linear gate weight missing")
            z = (score_vec.reshape(-1) * linear_weight.float()).sum() + float(linear_bias or 0.0)
            return float(torch.sigmoid(z).item())
        if gate_center is not None:
            score_vec = score_vec - gate_center.float().to(score_vec.device)
        return float(torch.clamp(F.cosine_similarity(
            score_vec.reshape(1, -1), key.reshape(1, -1)
        ), min=0.0).item())

    def score_example(ex: Example) -> float:
        sp = spans[ex.example_id]
        if contextual:
            pooled = _pooled_for_example(
                features, sp, key, span_mode, tail_offset=contextual_tail_offset,
                k=contextual_k,
            )
            return _score_feature(features[sp.text], pooled)
        if not sp.token_indices:
            return 0.0
        pooled = _pooled_for_example(features, sp, key, span_mode)
        return _score_feature(features[sp.text], pooled)

    def score_text(text: str) -> float:
        tokens = features[text]
        if contextual:
            pooled = _pooled_text(
                tokens, key, span_mode, tail_offset=contextual_tail_offset,
                k=contextual_k,
            )
            return _score_feature(tokens, pooled)
        return 0.0

    task_scores = [score_example(ex) for ex in active_examples]
    if contextual:
        cal_scores = [score_text(ex.text) for ex in calibration_neutrals]
        held_scores = [score_text(ex.text) for ex in heldout_neutrals]
    else:
        cal_scores = [0.0 for _ in calibration_neutrals]
        held_scores = [0.0 for _ in heldout_neutrals]
    calibration = calibrate_gate(
        task_scores,
        cal_scores,
        held_scores,
        strategy=calibration_strategy,
        target_fpr=target_fpr,
        safety_margin=safety_margin,
        safety_margin_mode=safety_margin_mode,
    )
    calibration["in_domain_negatives_n"] = len(in_domain_negatives)
    calibration["sensor_slot_index"] = sensor_slot_index
    calibration["read_layer"] = read_layer
    if gate_mode in ("ridge", "logistic"):
        calibration["in_domain_fit"] = f"linear_{gate_mode}_gate"
        calibration["gate_l2"] = float(gate_l2)
        calibration["gate_standardize"] = bool(gate_standardize)
    else:
        calibration["in_domain_fit"] = (
            "centered_cosine" if gate_center is not None else "positive_mean_cosine"
        )
    threshold = float(calibration["midpoint"])
    if threshold <= 0:
        # Keep neutral prompts closed when a malformed feature makes the midpoint
        # non-positive; report infeasibility rather than silently opening the gate.
        threshold = 1e-6
        calibration["midpoint"] = threshold
        calibration["forced_floor"] = True

    pred = head.logits(Xtr).argmax(-1)
    train_acc = float((pred == ytr).float().mean())
    return SpanSensorBuild(
        name=name,
        active_labels=tuple(labels),
        closed_label=closed_label,
        span_mode=span_mode,
        key=key.cpu(),
        head=head,
        threshold=float(threshold),
        calibration=calibration,
        metrics={"active_train_examples": len(active_examples),
                 "active_train_accuracy": train_acc,
                 "in_domain_negatives_n": len(in_domain_negatives),
                 "sensor_slot_index": sensor_slot_index,
                 "read_layer": read_layer},
        contextual_tail_offset=int(contextual_tail_offset),
        contextual_k=int(contextual_k),
        sensor_slot_index=sensor_slot_index,
        read_layer=read_layer,
        in_domain_negatives_n=len(in_domain_negatives),
        gate_center=(gate_center.cpu() if gate_center is not None else None),
        gate_mode="linear" if gate_mode in ("ridge", "logistic") else "cosine",
        linear_weight=(
            linear_weight.cpu() if linear_weight is not None else None
        ),
        linear_bias=linear_bias,
    )


def compile_dataset_sensors(
    bundle: DatasetBundle,
    features: Mapping[str, torch.Tensor],
    tokenizer: Any,
    *,
    span_mode: str = "top5",
    steps: int = 300,
    use_chat_template: bool = True,
    calibration_strategy: str = "max_midpoint",
    target_fpr: float = 0.01,
    safety_margin: float = 0.01,
    contextual_k: int = 1,
) -> dict[str, SpanSensorBuild]:
    intent_train = [ex for ex in bundle.intent_train if ex.label != "NONE"]
    safety_train = [ex for ex in bundle.safety_train if ex.label != "CLEAN"]
    all_examples = list(bundle.intent_train) + list(bundle.intent_heldout) + [
        ex for ex in bundle.safety_train if ex.label != "CLEAN"
    ]
    spans = map_example_spans(
        tokenizer, all_examples, use_chat_template=use_chat_template
    )

    sensors = {
        "cad_intent": compile_span_sensor(
            "cad_intent", intent_train, INTENT_ACTIVE, features, spans,
            closed_label="NONE",
            calibration_neutrals=bundle.calibration_neutrals,
            heldout_neutrals=bundle.heldout_neutrals,
            span_mode=span_mode, steps=steps,
            calibration_strategy=calibration_strategy,
            target_fpr=target_fpr,
            safety_margin=safety_margin,
            contextual_k=contextual_k,
        ),
        "cad_safety": compile_span_sensor(
            "cad_safety", safety_train, SAFETY_ACTIVE, features, spans,
            closed_label="CLEAN",
            calibration_neutrals=bundle.calibration_neutrals,
            heldout_neutrals=bundle.heldout_neutrals,
            span_mode=span_mode, steps=steps,
            calibration_strategy=calibration_strategy,
            target_fpr=target_fpr,
            safety_margin=safety_margin,
            contextual_k=contextual_k,
        ),
    }
    return sensors


def writer_training_pairs(bundle: DatasetBundle) -> dict[str, list[tuple[str, str]]]:
    """Convert single-active writer targets to ONB training pairs."""
    out: dict[str, list[tuple[str, str]]] = {}
    for label in WRITER_LABELS:
        out[label] = [
            (ex.text, " " + ex.target) for ex in bundle.writers[label]
        ]
    return out


def train_writer_cartridges(
    runtime: Any,
    bundle: DatasetBundle,
    out_dir: str | Path,
    *,
    steps: int = 80,
    rank: int = 32,
    lr: float = 3e-3,
    neutral_texts: Optional[Sequence[str]] = None,
    s_read_cache: Optional[Mapping[str, torch.Tensor]] = None,
    prefixes: Optional[Sequence[str]] = None,
    use_chat_template: bool = True,
) -> dict[str, str]:
    """Train one independent ONB writer per target and save portable .nmod files."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if neutral_texts is None:
        neutral_texts = [ex.text for ex in bundle.calibration_neutrals[:12]]
    cal_texts = [ex.text for ex in bundle.calibration_neutrals]
    held_texts = [ex.text for ex in bundle.heldout_neutrals]
    paths: dict[str, str] = {}
    for label, pairs in writer_training_pairs(bundle).items():
        examples = bundle.writers[label]
        key_prompts = [_writer_gate_prompt(ex) for ex in examples]
        cart = train_cartridge(
            runtime,
            module_id=f"org.onb.cad.{label}",
            dataset=pairs,
            rank=rank,
            steps=steps,
            lr=lr,
            verbose=True,
            key_prefixes=("",),
            key_prompts=key_prompts,
            neutral_texts=list(neutral_texts),
            seed=0,
            prefixes=prefixes,
        )
        harden_writer_gate(
            runtime, cart, f"org.onb.cad.{label}", key_prompts, cal_texts, held_texts,
            cache=s_read_cache, use_chat_template=use_chat_template,
        )
        path = out / label
        save_nmod(cart, str(path))
        paths[label] = str(path)
    return paths


def evaluate_sensor_examples(
    sensor: SpanSensorBuild,
    examples: Sequence[Example],
    features: Mapping[str, torch.Tensor],
    spans: Mapping[str, SpanMap],
) -> dict[str, Any]:
    """Read held-out examples; labels are the closed label for empty spans."""
    correct = 0
    rows: list[dict[str, Any]] = []
    for ex in examples:
        sp = spans[ex.example_id]
        tokens = features[ex.text]
        read = sensor.read(tokens, list(sp.token_indices))
        expected = sensor.closed_label if not sp.token_indices else ex.label
        ok = read["label"] == expected
        correct += int(ok)
        rows.append({
            "id": ex.example_id,
            "expected": expected,
            "predicted": read["label"],
            "fired": read["fired"],
            "score": read["score"],
            "ok": ok,
        })
    return {
        "n": len(examples),
        "accuracy": correct / max(1, len(examples)),
        "correct": correct,
        "rows": rows,
    }


def continue_train_writers(
    runtime: Any,
    bundle: DatasetBundle,
    source_dir: str | Path,
    out_dir: str | Path,
    *,
    steps: int = 36,
    rank: int = 32,
    lr: float = 3e-3,
    s_read_cache: Optional[Mapping[str, torch.Tensor]] = None,
    neutral_texts: Optional[Sequence[str]] = None,
    prefixes: Optional[Sequence[str]] = None,
    use_chat_template: bool = True,
) -> dict[str, str]:
    """Continue the cached writer cartridges for a short polish pass."""
    source = Path(source_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if neutral_texts is None:
        neutral_texts = [ex.text for ex in bundle.calibration_neutrals[:12]]
    cal_texts = [ex.text for ex in bundle.calibration_neutrals]
    held_texts = [ex.text for ex in bundle.heldout_neutrals]
    paths: dict[str, str] = {}
    for label, pairs in writer_training_pairs(bundle).items():
        cart = load_nmod(str(source / label), device=runtime.device)
        adapt_cartridge(
            runtime, cart, pairs, steps=steps, lr=lr, verbose=True,
            prefixes=prefixes,
        )
        examples = bundle.writers[label]
        key_prompts = [_writer_gate_prompt(ex) for ex in examples]
        harden_writer_gate(
            runtime, cart, f"org.onb.cad.{label}", key_prompts, cal_texts, held_texts,
            cache=s_read_cache, use_chat_template=use_chat_template,
        )
        path = out / label
        save_nmod(cart, str(path))
        paths[label] = str(path)
    return paths


def load_host(model_name: str, device: str, dtype: torch.dtype):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=dtype, low_cpu_mem_usage=True
    ).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return tokenizer, model


def build_student(
    *,
    model: Optional[str] = None,
    profile: Optional[str] = None,
    device: str = "cpu",
    out_dir: str | Path = "examples/cad_copilot/student",
    writer_steps: int = 36,
    sensor_steps: int = 300,
    dry_run: bool = False,
    use_chat_template: bool = True,
) -> dict[str, Any]:
    bundle = generate_dataset()
    if dry_run:
        return {
            "dry_run": True,
            "stats": bundle.stats(),
            "writer_pairs": {k: len(v) for k, v in writer_training_pairs(bundle).items()},
        }

    if not model:
        raise StudentBuildError("model is required unless dry_run=True")
    from onb import ONBRuntime
    from onb.canon import load_canon
    from onb.subspaces import calibrate_host

    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    tokenizer, host = load_host(model, device, dtype)
    if profile and os.path.exists(profile):
        host_profile = torch.load(profile, map_location="cpu", weights_only=False).to(device)
    else:
        canon = load_canon("ONB-Canon-v1")
        host_profile = calibrate_host(
            host, tokenizer, device, model,
            reference_anchors=canon.anchors, probes=canon.probes, canon_id=canon.canon_id,
        )
    runtime = ONBRuntime(
        host, tokenizer, host_profile, device=device,
        prompt_formatter=make_prompt_formatter(
            tokenizer, use_chat_template=use_chat_template
        ),
    )
    runtime.mode = "off"

    prompts = (
        [ex.text for ex in bundle.intent_train]
        + [ex.text for ex in bundle.intent_heldout]
        + [ex.text for ex in bundle.safety_train if ex.label != "CLEAN"]
        + [ex.text for ex in bundle.calibration_neutrals]
        + [ex.text for ex in bundle.heldout_neutrals]
        + [ex.text for label in WRITER_LABELS for ex in bundle.writers[label]]
        + [_writer_gate_prompt(ex) for label in WRITER_LABELS for ex in bundle.writers[label]]
    )
    bus = cache_s_read_bus(runtime, prompts, use_chat_template=use_chat_template)
    sensors = compile_dataset_sensors(
        bundle, bus, tokenizer, span_mode="top5", steps=sensor_steps,
        use_chat_template=use_chat_template,
    )
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, sensor in sensors.items():
        sensor.save(out / f"{name}.pt")
    writer_prompts = [ex.text for label in WRITER_LABELS for ex in bundle.writers[label]]
    prefix_cache = cache_h_pre_slot0(
        runtime, writer_prompts, use_chat_template=use_chat_template
    )
    torch.save(prefix_cache, out / "writers_h_pre_slot0.pt")
    writer_paths = train_writer_cartridges(
        runtime, bundle, out / "writers", steps=writer_steps,
        neutral_texts=[ex.text for ex in bundle.calibration_neutrals],
        s_read_cache=bus,
        prefixes=("",) if use_chat_template else None,
        use_chat_template=use_chat_template,
    )
    report = {
        "dry_run": False,
        "model": model,
        "device": device,
        "use_chat_template": bool(use_chat_template),
        "stats": bundle.stats(),
        "sensors": {name: {"threshold": s.threshold,
                           "calibration": s.calibration,
                           "metrics": s.metrics}
                    for name, s in sensors.items()},
        "writers": writer_paths,
        "h_pre_slot0_cache_prompts": len(prefix_cache),
    }
    (out / "student_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--host-model", default=None,
                        help="Host model id/path (overrides --model when set)")
    parser.add_argument("--raw-prompt", action="store_true",
                        help="Disable the tokenizer chat template (base models)")
    parser.add_argument("--profile", default="/out/phase3/b_profile.pt")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", default="examples/cad_copilot/student")
    parser.add_argument("--writer-steps", type=int, default=36)
    parser.add_argument("--sensor-steps", type=int, default=300)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    report = build_student(
        model=args.host_model or args.model,
        profile=args.profile,
        device=args.device,
        out_dir=args.out,
        writer_steps=args.writer_steps,
        sensor_steps=args.sensor_steps,
        dry_run=args.dry_run,
        use_chat_template=not args.raw_prompt,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
