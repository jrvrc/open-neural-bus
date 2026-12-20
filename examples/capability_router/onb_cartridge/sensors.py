"""Compiled phrase-span sensor helpers for the capability router.

Stage A uses two read-only prefill sensors built on the ONB
``PrefillSensor`` + ``contrast_span_pool`` compiler (without modifying it):

* ``capability_gap_intent`` — binary gate (``CAPABILITY_GAP`` vs ``NO_GAP``),
* ``capability_domain`` — bounded 7-class capability classifier plus closed
  ``NONE_GENERAL`` for general prose and conceptual hard negatives.

Every positive example maps a trigger phrase to ChatML token offsets; neutrals
and hard negatives have no span, yielding a zero vector and closed gate so
idle prose has 0.0000% PPL drift.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any, Mapping, Optional, Sequence

import torch

from onb.chat import span_token_indices_for_prompt
from examples.cad_copilot import build_student as cad_bs

from ..dataset_gen import (
    CAPABILITY_TRIGGERS,
    DatasetBundle,
    GAP_ACTIVE_TUPLE,
    generate_dataset,
)
from .constants import (
    CAPABILITY_ACTIVE,
    CAPABILITY_CLOSED,
    GAP_ACTIVE,
    GAP_CLOSED,
)
from .controller import RouterSignals
from .safety import detect_security_override

SpanSensorBuild = cad_bs.SpanSensorBuild

__all__ = [
    "SpanSensorBuild",
    "compile_dataset_sensors",
    "evaluate_sensor_examples",
    "map_example_spans",
    "find_trigger_span",
    "read_sensor_for_prompt",
    "signals_from_sensors",
    "read_both_sensors",
    "GAP_ACTIVE",
    "GAP_CLOSED",
    "CAPABILITY_ACTIVE",
    "CAPABILITY_CLOSED",
]


def map_example_spans(
    tokenizer: Any,
    examples: Sequence[Any],
    *,
    use_chat_template: bool = True,
) -> dict[str, Any]:
    return cad_bs.map_example_spans(
        tokenizer, examples, use_chat_template=use_chat_template
    )


def compile_dataset_sensors(
    bundle: DatasetBundle,
    features: Mapping[str, torch.Tensor],
    tokenizer: Any,
    *,
    span_mode: str = "top5",
    steps: int = 300,
    use_chat_template: bool = True,
) -> dict[str, SpanSensorBuild]:
    all_examples = (
        list(bundle.gap_train)
        + list(bundle.gap_heldout)
        + list(bundle.domain_train)
        + list(bundle.domain_heldout)
    )
    spans = map_example_spans(
        tokenizer, all_examples, use_chat_template=use_chat_template
    )
    return {
        "capability_gap_intent": cad_bs.compile_span_sensor(
            "capability_gap_intent",
            list(bundle.gap_train),
            GAP_ACTIVE_TUPLE,
            features,
            spans,
            closed_label=GAP_CLOSED,
            calibration_neutrals=bundle.calibration_neutrals,
            heldout_neutrals=bundle.heldout_neutrals,
            span_mode=span_mode,
            steps=steps,
        ),
        "capability_domain": cad_bs.compile_span_sensor(
            "capability_domain",
            list(bundle.domain_train),
            CAPABILITY_ACTIVE,
            features,
            spans,
            closed_label=CAPABILITY_CLOSED,
            calibration_neutrals=bundle.calibration_neutrals,
            heldout_neutrals=bundle.heldout_neutrals,
            span_mode=span_mode,
            steps=steps,
        ),
    }


def evaluate_sensor_examples(
    sensor: SpanSensorBuild,
    examples: Sequence[Any],
    features: Mapping[str, torch.Tensor],
    spans: Mapping[str, Any],
) -> dict[str, Any]:
    return cad_bs.evaluate_sensor_examples(sensor, examples, features, spans)


@lru_cache(maxsize=1)
def _trigger_table() -> tuple[tuple[str, str], ...]:
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    for label, data in CAPABILITY_TRIGGERS.items():
        for split in ("train", "heldout"):
            for trig in data[split]:
                key = trig.casefold()
                if key in seen:
                    continue
                seen.add(key)
                out.append((trig, label))
    # Longest first so a shorter trigger never shadows a longer one.
    out.sort(key=lambda item: len(item[0]), reverse=True)
    return tuple(out)


def find_trigger_span(
    prompt: str, task: Optional[str] = None
) -> Optional[tuple[int, int]]:
    """Find the earliest/longest known capability trigger phrase in a prompt."""
    text = str(prompt or "")
    best: Optional[tuple[tuple[int, int, str], tuple[int, int]]] = None
    for trigger, _label in _trigger_table():
        pattern = r"(?<!\w)" + r"\s+".join(
            re.escape(part) for part in trigger.split()
        ) + r"(?!\w)"
        match = re.search(pattern, text, re.I)
        if match is None:
            continue
        start, end = match.span()
        key = (start, -(end - start), trigger)
        if best is None or key < best[0]:
            best = (key, (start, end))
    return None if best is None else best[1]


def find_trigger_label(prompt: str) -> Optional[str]:
    span = find_trigger_span(prompt)
    if span is None:
        return None
    text = str(prompt or "")
    for trigger, label in _trigger_table():
        pattern = r"(?<!\w)" + r"\s+".join(
            re.escape(part) for part in trigger.split()
        ) + r"(?!\w)"
        match = re.search(pattern, text, re.I)
        if match is not None and match.span() == span:
            return label
    return None


def _read_sensor_for_text(
    sensor: SpanSensorBuild,
    feature: torch.Tensor,
    tokenizer: Any,
    prompt: str,
    *,
    span: Optional[str] = None,
    use_chat_template: bool = True,
) -> tuple[dict[str, Any], list[int]]:
    char_span: Optional[tuple[int, int]] = None
    if span:
        start = prompt.lower().find(span.lower())
        if start >= 0:
            char_span = (start, start + len(span))
    if char_span is None:
        char_span = find_trigger_span(
            prompt, "capability_domain" if sensor.name == "capability_domain"
            else "capability_gap_intent"
        )
    if char_span is None:
        return sensor.read(feature, []), []
    indices, _ = span_token_indices_for_prompt(
        tokenizer, prompt, [char_span], use_chat_template=use_chat_template
    )
    read = sensor.read(feature, indices)
    return read, list(indices)


def read_sensor_for_prompt(
    sensor: SpanSensorBuild,
    feature: torch.Tensor,
    tokenizer: Any,
    prompt: str,
    *,
    span: Optional[str] = None,
    use_chat_template: bool = True,
) -> dict[str, Any]:
    read, indices = _read_sensor_for_text(
        sensor, feature, tokenizer, prompt, span=span,
        use_chat_template=use_chat_template,
    )
    out = dict(read)
    out["token_indices"] = indices
    return out


def read_both_sensors(
    sensors: Mapping[str, SpanSensorBuild],
    feature: torch.Tensor,
    tokenizer: Any,
    prompt: str,
    *,
    span: Optional[str] = None,
    use_chat_template: bool = True,
) -> dict[str, Any]:
    gap_read = read_sensor_for_prompt(
        sensors["capability_gap_intent"], feature, tokenizer, prompt,
        span=span, use_chat_template=use_chat_template,
    )
    domain_read = read_sensor_for_prompt(
        sensors["capability_domain"], feature, tokenizer, prompt,
        span=span, use_chat_template=use_chat_template,
    )
    return {"capability_gap_intent": gap_read, "capability_domain": domain_read}


def signals_from_sensors(
    sensors: Mapping[str, SpanSensorBuild],
    features: Mapping[str, torch.Tensor],
    tokenizer: Any,
    prompt: str,
    *,
    span: Optional[str] = None,
    use_chat_template: bool = True,
) -> tuple[RouterSignals, dict[str, Any]]:
    reads = read_both_sensors(
        sensors, features[prompt], tokenizer, prompt,
        span=span, use_chat_template=use_chat_template,
    )
    gap_read = reads["capability_gap_intent"]
    domain_read = reads["capability_domain"]
    safety_label = detect_security_override(prompt) or "CLEAN"
    gap_fired = bool(gap_read.get("fired"))
    cap_fired = bool(domain_read.get("fired"))
    capability = str(domain_read.get("label")) if cap_fired else CAPABILITY_CLOSED
    gap_label = str(gap_read.get("label")) if gap_fired else GAP_CLOSED
    # A capability-domain fire also indicates a capability gap when the binary
    # gate is slightly uncertain; the controller still consults the registry.
    if cap_fired and gap_label == GAP_CLOSED:
        gap_label = GAP_ACTIVE
    signals = RouterSignals(
        capability=capability,
        gap_label=gap_label,
        safety=safety_label,
        capability_score=float(domain_read.get("score", 0.0)),
        capability_confidence=float(domain_read.get("confidence", 0.0)),
        gap_score=float(gap_read.get("score", 0.0)),
        gap_confidence=float(gap_read.get("confidence", 0.0)),
    )
    return signals, reads


def writer_targets() -> dict[str, str]:
    from .constants import EXECUTIVE, RECOMMEND, SECURITY

    bundle = generate_dataset(validate=False)
    return {
        SECURITY: bundle.writers[SECURITY][0].target,
        RECOMMEND: bundle.writers[RECOMMEND][0].target,
        EXECUTIVE: bundle.writers[EXECUTIVE][0].target,
    }
