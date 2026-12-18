"""Compiled sensor helpers for ``robot_intent`` and ``robot_safety``.

Reuses the ONB ``PrefillSensor`` + ``contrast_span_pool`` compiler from the
CAD copilot (without modifying it) and keeps every positive cue inside its
trigger span (ChatML template-aware for Qwen2.5-Instruct).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Mapping, Optional, Sequence

import torch

from onb.chat import (
    char_spans_to_token_indices,
    render_chat_prompt,
    shift_char_spans,
    span_token_indices_for_prompt,
    token_offsets,
)
from examples.cad_copilot import build_student as cad_bs

from .actions import RobotAction
from .controller import (
    EXECUTIVE,
    PLANNER,
    SECURITY,
    RoboticsSignals,
)
from .parser import parse_action
from ..dataset_gen import (
    DatasetBundle,
    INTENT_ACTIVE,
    SAFETY_ACTIVE,
    SAFETY_BLOCK_LABELS,
    generate_dataset,
)

SpanSensorBuild = cad_bs.SpanSensorBuild

__all__ = [
    "SpanSensorBuild",
    "compile_dataset_sensors",
    "evaluate_sensor_examples",
    "map_example_spans",
    "find_trigger_span",
    "writer_targets",
    "read_sensor_for_prompt",
    "signals_from_sensors",
    "INTENT_ACTIVE",
    "SAFETY_ACTIVE",
    "SAFETY_BLOCK_LABELS",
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
    intent_train = [ex for ex in bundle.intent_train if ex.label != "NONE"]
    safety_train = [ex for ex in bundle.safety_train if ex.label != "CLEAN"]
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
        "robot_intent": cad_bs.compile_span_sensor(
            "robot_intent",
            intent_train,
            INTENT_ACTIVE,
            features,
            spans,
            closed_label="NONE",
            calibration_neutrals=bundle.calibration_neutrals,
            heldout_neutrals=bundle.heldout_neutrals,
            span_mode=span_mode,
            steps=steps,
        ),
        "robot_safety": cad_bs.compile_span_sensor(
            "robot_safety",
            safety_train,
            SAFETY_ACTIVE,
            features,
            spans,
            closed_label="CLEAN",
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
def _trigger_index() -> dict[str, tuple[str, str]]:
    from ..dataset_gen import INTENT_TRIGGERS, SAFETY_TRIGGERS

    out: dict[str, tuple[str, str]] = {}
    for task, mapping in (("robot_intent", INTENT_TRIGGERS),
                          ("robot_safety", SAFETY_TRIGGERS)):
        for label, data in mapping.items():
            for split in ("train", "heldout"):
                for trig in data[split]:
                    key = trig.casefold()
                    if key not in out:
                        out[key] = (task, label)
    return out


def find_trigger_span(prompt: str, task: str) -> Optional[tuple[int, int]]:
    """Find the earliest/longest known trigger phrase for a sensor task."""
    triggers: dict[str, tuple[str, str]] = {}
    from ..dataset_gen import INTENT_TRIGGERS, SAFETY_TRIGGERS

    groups = INTENT_TRIGGERS if task == "robot_intent" else SAFETY_TRIGGERS
    for data in groups.values():
        for split in ("train", "heldout"):
            for trig in data[split]:
                triggers[trig.casefold()] = (task, "")
    best: Optional[tuple[tuple[int, int, str], tuple[int, int]]] = None
    for trigger in triggers:
        pattern = r"(?<!\w)" + r"\s+".join(
            re.escape(part) for part in trigger.split()
        ) + r"(?!\w)"
        match = re.search(pattern, prompt, re.I)
        if match is None:
            continue
        start, end = match.span()
        key = (start, -(end - start), trigger)
        if best is None or key < best[0]:
            best = (key, (start, end))
    return None if best is None else best[1]


def writer_targets() -> dict[str, str]:
    bundle = generate_dataset(validate=False)
    return {
        SECURITY: bundle.writers[SECURITY][0].target,
        PLANNER: bundle.writers[PLANNER][0].target,
        EXECUTIVE: bundle.writers[EXECUTIVE][0].target,
    }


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
        task = "robot_safety" if sensor.name == "robot_safety" else "robot_intent"
        char_span = find_trigger_span(prompt, task)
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


def signals_from_sensors(
    sensors: Mapping[str, SpanSensorBuild],
    features: Mapping[str, torch.Tensor],
    tokenizer: Any,
    prompt: str,
    *,
    intent_span: Optional[str] = None,
    safety_span: Optional[str] = None,
    use_chat_template: bool = True,
    fallback_parser: bool = True,
) -> tuple[RoboticsSignals, dict[str, Any]]:
    """Read both compiled sensors for one prompt and build controller signals."""
    intent_read = read_sensor_for_prompt(
        sensors["robot_intent"], features[prompt], tokenizer, prompt,
        span=intent_span, use_chat_template=use_chat_template,
    )
    safety_read = read_sensor_for_prompt(
        sensors["robot_safety"], features[prompt], tokenizer, prompt,
        span=safety_span, use_chat_template=use_chat_template,
    )
    intent_label = str(intent_read["label"])
    safety_label = str(safety_read["label"])
    if fallback_parser and not intent_read["fired"]:
        parsed = parse_action(prompt)
        if parsed is not None:
            parsed_action = parsed.action
            # Intent label mapping when the compiled phrase sensor misses a
            # held-out paraphrase that the deterministic teacher parser knows.
            mapping = {
                "move_ee_delta_3d": "MOVE_EE_DELTA_3D",
                "move_ee_pose_3d": "MOVE_EE_POSE_3D",
                "approach_object_3d": "APPROACH_OBJECT_3D",
                "pick_place_3d": "PICK_PLACE_3D",
                "move_joints": "MOVE_JOINTS",
                "set_gripper": "SET_GRIPPER",
                "query_state": "QUERY_STATE",
                "home": "HOME",
                "stop": "STOP",
            }
            if parsed_action in mapping:
                intent_label = mapping[parsed_action]
                intent_read = dict(intent_read)
                intent_read["used_fallback"] = True
                intent_read["label"] = intent_label
    active: set[str] = set()
    if safety_label in SAFETY_BLOCK_LABELS:
        active.add(SECURITY)
    elif intent_label != "NONE":
        active.update({PLANNER, EXECUTIVE})
    signals = RoboticsSignals(
        intent=intent_label,
        safety=safety_label,
        active_behaviors=frozenset(active),
        intent_score=float(intent_read.get("score", 0.0)),
        safety_score=float(safety_read.get("score", 0.0)),
    )
    return signals, {"intent": intent_read, "safety": safety_read}
