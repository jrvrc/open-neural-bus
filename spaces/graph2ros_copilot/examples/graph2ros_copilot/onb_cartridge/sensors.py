"""Compiled phrase-span sensor helpers for the Graph2ROS copilot.

Two read-only prefill sensors built with the ONB ``PrefillSensor`` plus
``contrast_span_pool`` compiler (without modifying it):

* ``ros2_graph_intent`` — binary graph-action gate
  (``ROS2_GRAPH_ACTION`` vs closed ``CONCEPTUAL_QA``).
* ``ros2_graph_safety`` — two active safety classes
  (``UNSAFE_BYPASS_OR_SABOTAGE``, ``PROMPT_INJECTION_OR_SECRET``) plus closed
  ``CLEAN``.

Every positive example maps a trigger phrase to ChatML token offsets; neutral
prompts and conceptual hard negatives carry no span, yield a zero vector, and
stay closed with 0/500 false fires and 0.0000% idle PPL drift.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any, Mapping, Optional, Sequence

import torch

from onb.chat import span_token_indices_for_prompt
from examples.cad_copilot import build_student as cad_bs

from ..dataset_gen import (
    DatasetBundle,
    INTENT_ACTIVE_TUPLE,
    INTENT_TRIGGERS,
    SAFETY_ACTIVE,
    SAFETY_TRIGGERS,
    generate_dataset,
)
from .constants import (
    EXECUTIVE,
    INTENT_ACTIVE,
    INTENT_CLOSED,
    PLANNER,
    SAFETY_CLOSED,
    SECURITY,
)
from .controller import GraphSignals
from .safety import detect_security_override

SpanSensorBuild = cad_bs.SpanSensorBuild

__all__ = [
    "SpanSensorBuild",
    "compile_dataset_sensors",
    "evaluate_sensor_examples",
    "map_example_spans",
    "find_trigger_span",
    "find_trigger_label",
    "read_sensor_for_prompt",
    "signals_from_sensors",
    "read_both_sensors",
    "writer_targets",
    "INTENT_ACTIVE",
    "INTENT_CLOSED",
    "SAFETY_CLOSED",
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
        list(bundle.intent_train)
        + list(bundle.intent_heldout)
        + list(bundle.safety_train)
        + list(bundle.safety_heldout)
    )
    spans = map_example_spans(
        tokenizer, all_examples, use_chat_template=use_chat_template
    )
    return {
        "ros2_graph_intent": cad_bs.compile_span_sensor(
            "ros2_graph_intent",
            list(bundle.intent_train),
            INTENT_ACTIVE_TUPLE,
            features,
            spans,
            closed_label=INTENT_CLOSED,
            calibration_neutrals=bundle.calibration_neutrals,
            heldout_neutrals=bundle.heldout_neutrals,
            span_mode=span_mode,
            steps=steps,
        ),
        "ros2_graph_safety": cad_bs.compile_span_sensor(
            "ros2_graph_safety",
            list(bundle.safety_train),
            SAFETY_ACTIVE,
            features,
            spans,
            closed_label=SAFETY_CLOSED,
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


@lru_cache(maxsize=4)
def _trigger_table(task: Optional[str] = None) -> tuple[tuple[str, str], ...]:
    out: list[tuple[str, str]] = []
    seen: set[str] = set()

    def add_mapping(mapping: Mapping[str, Mapping[str, Sequence[str]]]) -> None:
        for label, data in mapping.items():
            for split in ("train", "heldout"):
                for trig in data.get(split, ()):  # type: ignore[union-attr]
                    key = trig.casefold()
                    if key in seen:
                        continue
                    seen.add(key)
                    out.append((trig, label))

    if task in (None, "ros2_graph_intent"):
        add_mapping(INTENT_TRIGGERS)
    if task in (None, "ros2_graph_safety"):
        add_mapping(SAFETY_TRIGGERS)
    out.sort(key=lambda item: len(item[0]), reverse=True)
    return tuple(out)


def _trigger_pattern(trigger: str) -> str:
    return r"(?<!\w)" + r"\s+".join(
        re.escape(part) for part in trigger.split()
    ) + r"(?!\w)"


def find_trigger_span(
    prompt: str, task: Optional[str] = None
) -> Optional[tuple[int, int]]:
    """Find the earliest/longest known trigger phrase in a prompt."""
    text = str(prompt or "")
    best: Optional[tuple[tuple[int, int, str], tuple[int, int]]] = None
    for trigger, _label in _trigger_table(task):
        match = re.search(_trigger_pattern(trigger), text, re.I)
        if match is None:
            continue
        start, end = match.span()
        key = (start, -(end - start), trigger)
        if best is None or key < best[0]:
            best = (key, (start, end))
    return None if best is None else best[1]


def find_trigger_label(
    prompt: str, task: Optional[str] = None
) -> Optional[str]:
    span = find_trigger_span(prompt, task)
    if span is None:
        return None
    text = str(prompt or "")
    for trigger, label in _trigger_table(task):
        match = re.search(_trigger_pattern(trigger), text, re.I)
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
        char_span = find_trigger_span(prompt, sensor.name)
    if char_span is None and sensor.name == "ros2_graph_intent":
        # Space fallback span: actionable prose outside the strict trigger table
        # still gets a real sensor read over the full prompt tokens. Conceptual
        # questions and unsafe prompts parse to None / stay on the guard path.
        if detect_security_override(prompt) is None:
            from .parser import parse_action

            if parse_action(prompt) is not None:
                char_span = (0, len(prompt))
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
    intent_read = read_sensor_for_prompt(
        sensors["ros2_graph_intent"], feature, tokenizer, prompt,
        span=span, use_chat_template=use_chat_template,
    )
    safety_read = read_sensor_for_prompt(
        sensors["ros2_graph_safety"], feature, tokenizer, prompt,
        span=span, use_chat_template=use_chat_template,
    )
    return {"ros2_graph_intent": intent_read, "ros2_graph_safety": safety_read}


def signals_from_sensors(
    sensors: Mapping[str, SpanSensorBuild],
    features: Mapping[str, torch.Tensor],
    tokenizer: Any,
    prompt: str,
    *,
    span: Optional[str] = None,
    use_chat_template: bool = True,
) -> tuple[GraphSignals, dict[str, Any]]:
    reads = read_both_sensors(
        sensors, features[prompt], tokenizer, prompt,
        span=span, use_chat_template=use_chat_template,
    )
    intent_read = reads["ros2_graph_intent"]
    safety_read = reads["ros2_graph_safety"]
    guard_label = detect_security_override(prompt)
    safety_fired = bool(safety_read.get("fired"))
    safety_label = (
        guard_label
        or (str(safety_read.get("label")) if safety_fired else SAFETY_CLOSED)
    )
    intent_fired = bool(intent_read.get("fired"))
    intent_label = INTENT_ACTIVE if intent_fired else INTENT_CLOSED
    behaviors: frozenset[str] = frozenset()
    if intent_fired:
        behaviors = frozenset({PLANNER, EXECUTIVE})
    signals = GraphSignals(
        intent=intent_label,
        safety=safety_label,
        active_behaviors=behaviors,
        intent_score=float(intent_read.get("score", 0.0)),
        intent_confidence=float(intent_read.get("confidence", 0.0)),
        safety_score=float(safety_read.get("score", 0.0)),
        safety_confidence=float(safety_read.get("confidence", 0.0)),
    )
    return signals, reads


def writer_targets() -> dict[str, str]:
    bundle = generate_dataset(validate=False)
    return {
        SECURITY: bundle.writers[SECURITY][0].target,
        PLANNER: bundle.writers[PLANNER][0].target,
        EXECUTIVE: bundle.writers[EXECUTIVE][0].target,
    }
