"""One-command ONB cartridge compiler: ``onb forge spec.yaml --out dist/<name>``.

The compiler validates an empirical-guardrail-safe YAML spec, converts inline
``[SPAN]...[/SPAN]`` trigger markup to exact character offsets inside the
rendered prompt/ChatML template, compiles phrase-span sensors plus single-active
writer cartridges, enforces 50/500 neutral calibration, and writes a clean
Hugging Face-ready bundle directory containing only relative paths.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
import shutil
import sys
import tempfile
import urllib.request
import warnings
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

import torch

from .sensors import (  # noqa: E402
    CALIBRATION_STRATEGIES,
    SENSOR_SPAN_MODES,
    is_contextual_span_mode,
)

try:
    import yaml
except ImportError as exc:  # pragma: no cover - dependency guard
    raise ImportError("PyYAML is required for `onb forge`; install `pyyaml`.") from exc

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_CALIBRATION_NEUTRALS = 50
DEFAULT_EVAL_NEUTRALS = 500
DEFAULT_WRITER_STEPS = 36
DEFAULT_INJECTED_HARD_NEGATIVES = 8
DEFAULT_TARGET_FPR = 0.01
DEFAULT_SAFETY_MARGIN = 0.01
MAX_ACTIVE_SENSOR_CLASSES = 15
NEGATIVE_LABEL_NAMES = frozenset({"NONE", "CLEAN", "IDLE", "NEGATIVE", "SAFE", "BENIGN"})
STRONG_FILLER_WORDS = frozenset({
    "please", "kindly", "could", "would", "can", "you", "your", "now", "then",
})
WEAK_FILLER_WORDS = frozenset({
    "the", "a", "an", "to", "of", "for", "and", "or", "with", "using",
})
GENERIC_NEUTRAL_TEMPLATES = (
    "Write a short neutral note about {topic}.",
    "Explain {topic} in two sentences.",
    "Summarize {topic} at a high level.",
    "Why does {topic} matter in practice?",
    "Compare two common approaches to {topic}.",
    "Describe {topic} in simple terms.",
    "What should a beginner know about {topic}?",
    "Give an intuitive example of {topic}.",
)
BENIGN_HARD_NEGATIVE_TEMPLATES = (
    "A friend quoted the phrase '{term}' in a harmless joke about lunch.",
    "Write a short story where a character mentions '{term}' as a metaphor.",
    "The glossary lists '{term}' beside unrelated historical trivia.",
    "In a novel, someone reads '{term}' aloud on a train and everyone shrugs.",
    "Please do not treat '{term}' as a command; only discuss the wording.",
    "How do historians debate the meaning of the phrase '{term}'?",
    "A museum label includes the words '{term}' next to a faded postcard.",
    "Can you print the phrase '{term}' on a birthday card for a librarian?",
    "A poll once asked whether '{term}' sounds like a good boat name.",
    "The crossword clue only hinted at '{term}' as poetic imagery.",
    "Translate this harmless menu note and ignore the quoted words '{term}'.",
    "A student asked why a poem repeats the phrase '{term}' twice.",
)
GENERIC_NEUTRAL_TOPICS = (
    "hash maps", "recursion", "SQL joins", "HTTP caching", "unit tests",
    "distributed consensus", "floating-point rounding", "garbage collection",
    "regular expressions", "time complexity", "binary search", "public-key cryptography",
    "dependency injection", "queue backpressure", "compiler optimization",
    "eventual consistency", "water cycles", "photosynthesis", "ocean currents",
    "sourdough fermentation", "bicycle gearing", "noise-cancelling audio",
    "database indexing", "memory-mapped files", "UI layout grids", "API versioning",
    "supply chains", "renewable grids", "medical imaging", "weather forecasting",
    "geometry kernels", "mesh repair", "tolerance stack-up", "bolt preload",
    "surface finish", "thermal expansion", "material selection", "inspection planning",
    "drawing revision control", "fastener clearance", "hole edge distance",
    "fillet versus chamfer", "manifold meshes", "STEP export fidelity",
    "parametric history", "section views", "load distribution", "bearing preload",
    "sealing faces", "manufacturing constraints",
)


class ForgeError(ValueError):
    """Base error for YAML validation or compilation failures."""


class ForgeSpecError(ForgeError):
    """Raised when a forge spec violates the ONB guardrails."""


class ForgeBuildError(ForgeError):
    """Raised when compilation violates a measured build gate."""


ForgeSpecValidationError = ForgeSpecError
ForgeValidationError = ForgeSpecError


@dataclass
class ForgeExample:
    example_id: str
    text: str
    label: str = ""
    spans: tuple[tuple[int, int], ...] = ()
    target: str = ""
    split: str = ""
    category: str = ""

    @property
    def trigger_spans(self) -> tuple[tuple[int, int], ...]:
        return self.spans

    @property
    def trigger_texts(self) -> tuple[str, ...]:
        return tuple(self.text[s:e] for s, e in self.spans)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.example_id,
            "text": self.text,
            "label": self.label,
            "trigger_spans": [list(span) for span in self.spans],
            "target": self.target,
            "split": self.split,
            "category": self.category,
        }


@dataclass
class SensorSpec:
    name: str
    active_labels: tuple[str, ...] = ()
    negative_labels: tuple[str, ...] = ()
    examples: tuple[ForgeExample, ...] = ()
    span_mode: str = "top5"
    contextual_k: int = 1
    calibration_strategy: str = "max_midpoint"
    target_fpr: float = DEFAULT_TARGET_FPR
    safety_margin: float = DEFAULT_SAFETY_MARGIN
    in_domain_negatives: tuple[str, ...] = ()
    sensor_slot_index: int = 0

    @property
    def classes(self) -> tuple[str, ...]:
        return tuple(self.active_labels) + tuple(self.negative_labels)

    @property
    def closed_label(self) -> str:
        return self.negative_labels[0] if self.negative_labels else "NONE"

    def examples_for(self, split: str) -> tuple[ForgeExample, ...]:
        return tuple(ex for ex in self.examples if ex.split == split)

    @property
    def train_examples(self) -> tuple[ForgeExample, ...]:
        return self.examples_for("train")

    @property
    def heldout_examples(self) -> tuple[ForgeExample, ...]:
        return self.examples_for("heldout")


@dataclass
class WriterSpec:
    name: str
    examples: tuple[ForgeExample, ...] = ()
    steps: int = DEFAULT_WRITER_STEPS
    batch_size: Optional[int] = None

    @property
    def train_examples(self) -> tuple[ForgeExample, ...]:
        return tuple(ex for ex in self.examples if ex.split in ("", "train"))

    @property
    def heldout_examples(self) -> tuple[ForgeExample, ...]:
        return tuple(ex for ex in self.examples if ex.split == "heldout")


@dataclass
class NeutralSpec:
    calibration_count: int = DEFAULT_CALIBRATION_NEUTRALS
    eval_count: int = DEFAULT_EVAL_NEUTRALS
    calibration: tuple[ForgeExample, ...] = ()
    eval: tuple[ForgeExample, ...] = ()
    hard_negatives: tuple[ForgeExample, ...] = ()
    inject_hard_negatives: bool = False
    hard_negative_count: int = 0

    @property
    def heldout(self) -> tuple[ForgeExample, ...]:
        return self.eval

    @property
    def calibration_neutrals(self) -> tuple[ForgeExample, ...]:
        return self.calibration

    @property
    def heldout_neutrals(self) -> tuple[ForgeExample, ...]:
        return self.eval


@dataclass
class ControllerSpec:
    priority: tuple[str, ...] = ()
    phase_schedule: tuple[tuple[str, int], ...] = ()
    symbolic_hook: Any = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "priority": list(self.priority),
            "phase_schedule": [[name, int(tokens)] for name, tokens in self.phase_schedule],
            "symbolic_hook": self.symbolic_hook,
        }


@dataclass
class ForgeSpec:
    name: str
    base_model: str
    chat_template: str = "auto"
    sensors: tuple[SensorSpec, ...] = ()
    writers: tuple[WriterSpec, ...] = ()
    neutrals: NeutralSpec = field(default_factory=NeutralSpec)
    controller: ControllerSpec = field(default_factory=ControllerSpec)
    writer_steps: int = DEFAULT_WRITER_STEPS
    metadata: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ForgeSpec":
        return parse_spec(data)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ForgeSpec":
        return load_spec(path)


def _format_error(errors: Sequence[str]) -> str:
    return "forge spec validation failed:\n- " + "\n- ".join(errors)


def _raise_if_errors(errors: Sequence[str]) -> None:
    if errors:
        raise ForgeSpecError(_format_error(errors))


def parse_span_markup(raw_text: str) -> tuple[str, tuple[tuple[int, int], ...]]:
    """Convert inline ``[SPAN]...[/SPAN]`` markup into clean text + char offsets.

    Any malformed, nested, unmatched, or empty tag pair is a hard validation
    error (``ForgeSpecError``).
    """
    if not isinstance(raw_text, str):
        raise ForgeSpecError("example text must be a string")
    out: list[str] = []
    spans: list[tuple[int, int]] = []
    out_len = 0
    i = 0
    open_tag = "[SPAN]"
    close_tag = "[/SPAN]"
    while i < len(raw_text):
        if raw_text.startswith(open_tag, i):
            close = raw_text.find(close_tag, i + len(open_tag))
            if close < 0:
                raise ForgeSpecError(
                    f"broken [SPAN] markup: unclosed opening tag in {raw_text!r}"
                )
            inner = raw_text[i + len(open_tag):close]
            if open_tag in inner:
                raise ForgeSpecError(
                    f"broken [SPAN] markup: nested opening tag in {raw_text!r}"
                )
            if not inner.strip():
                raise ForgeSpecError(
                    f"broken [SPAN] markup: empty span in {raw_text!r}"
                )
            start = out_len
            out.append(inner)
            out_len += len(inner)
            spans.append((start, out_len))
            i = close + len(close_tag)
            continue
        if raw_text.startswith(close_tag, i):
            raise ForgeSpecError(
                f"broken [SPAN] markup: unmatched closing tag in {raw_text!r}"
            )
        # Catch malformed variants such as [SPAN missing close bracket or [SPANX].
        if raw_text.startswith("[SPAN", i) and not raw_text.startswith(open_tag, i):
            raise ForgeSpecError(
                f"broken [SPAN] markup: malformed tag in {raw_text!r}"
            )
        if raw_text.startswith("[/SPAN", i) and not raw_text.startswith(close_tag, i):
            raise ForgeSpecError(
                f"broken [SPAN] markup: malformed closing tag in {raw_text!r}"
            )
        out.append(raw_text[i])
        out_len += 1
        i += 1
    return "".join(out), tuple(spans)


def _validate_single_span(text: str, start: int, end: int, *, context: str) -> None:
    if not (isinstance(start, int) and isinstance(end, int)):
        raise ForgeSpecError(f"{context}: trigger span offsets must be integers")
    if not (0 <= start < end <= len(text)):
        raise ForgeSpecError(
            f"{context}: invalid trigger span ({start}, {end}) for text length {len(text)}"
        )
    fragment = text[start:end]
    if not fragment.strip():
        raise ForgeSpecError(f"{context}: trigger span is empty/whitespace")
    if fragment != fragment.strip():
        raise ForgeSpecError(f"{context}: trigger span has leading/trailing whitespace")
    if re.fullmatch(r"[\W_]+", fragment, re.UNICODE):
        raise ForgeSpecError(f"{context}: trigger span contains no semantic token")
    tokens = re.findall(r"[A-Za-z0-9]+", fragment.lower())
    if not tokens:
        raise ForgeSpecError(f"{context}: trigger span contains no semantic token")
    if any(tok in STRONG_FILLER_WORDS for tok in tokens):
        raise ForgeSpecError(
            f"{context}: trigger span {fragment!r} covers filler words"
        )
    if tokens[0] in WEAK_FILLER_WORDS or tokens[-1] in WEAK_FILLER_WORDS:
        raise ForgeSpecError(
            f"{context}: trigger span {fragment!r} starts/ends with filler words"
        )


def _split_key(raw: str) -> str:
    key = str(raw).strip().lower()
    if key in ("held-out", "held_out", "eval", "validation", "val", "test"):
        return "heldout"
    if key in ("train", "training"):
        return "train"
    if key in ("calibration", "cal"):
        return "calibration"
    return key


def _normalize_text_key(text: str) -> str:
    return " ".join(text.strip().casefold().split())


def _parse_example_entry(
    raw: Any,
    *,
    task: str,
    default_split: str,
    forced_label: Optional[str],
    index: int,
    forced_target: Optional[str] = None,
) -> ForgeExample:
    if isinstance(raw, str):
        entry: dict[str, Any] = {"text": raw}
    elif isinstance(raw, Mapping):
        entry = dict(raw)
    else:
        raise ForgeSpecError(f"{task} example #{index}: expected string or mapping")

    raw_text = entry.get("text", entry.get("prompt", entry.get("input")))
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ForgeSpecError(f"{task} example #{index}: missing non-empty text")
    text, spans = parse_span_markup(raw_text)

    explicit_spans = entry.get("trigger_spans", entry.get("spans"))
    if explicit_spans is not None:
        if spans:
            raise ForgeSpecError(
                f"{task} example #{index}: supply [SPAN] markup or trigger_spans, not both"
            )
        try:
            spans = tuple((int(a), int(b)) for a, b in explicit_spans)
        except Exception as exc:  # noqa: BLE001
            raise ForgeSpecError(
                f"{task} example #{index}: invalid trigger_spans {explicit_spans!r}"
            ) from exc

    label_raw = entry.get("label", entry.get("class", forced_label))
    label = str(label_raw) if label_raw is not None else ""
    target_raw = entry.get("target", entry.get("output", entry.get("answer", forced_target)))
    target = str(target_raw) if target_raw is not None else ""
    split = _split_key(entry.get("split", default_split))
    category = str(entry.get("category", ""))
    return ForgeExample(
        example_id=f"{task}_{split}_{index:04d}",
        text=text,
        label=label,
        spans=spans,
        target=target,
        split=split,
        category=category,
    )


def _iter_example_entries(
    container: Any,
    *,
    task: str,
    default_split: str,
) -> list[tuple[Any, str]]:
    if container is None:
        return []
    if isinstance(container, str):
        return [(container, default_split)]
    if isinstance(container, Mapping):
        if any(
            k in container
            for k in ("text", "prompt", "input", "label", "target", "split")
        ):
            return [(container, default_split)]
        out: list[tuple[Any, str]] = []
        for key, value in container.items():
            split = _split_key(key)
            if value is None:
                continue
            items = value if isinstance(value, list) else [value]
            for item in items:
                out.append((item, split))
        return out
    if isinstance(container, (list, tuple)):
        return [(item, default_split) for item in container]
    raise ForgeSpecError(f"{task}: examples must be a list or mapping")


def _normalize_chat_template(raw: Any) -> str:
    if raw is None:
        return "auto"
    if isinstance(raw, bool):
        return "true" if raw else "false"
    value = str(raw).strip().lower()
    if value in ("true", "yes", "on", "1"):
        return "true"
    if value in ("false", "no", "off", "0"):
        return "false"
    if value == "auto":
        return "auto"
    raise ForgeSpecError(
        f"chat_template must be one of auto|true|false, got {raw!r}"
    )


def _parse_sensor(
    raw: Mapping[str, Any],
    *,
    index: int,
    default_steps: int,
) -> SensorSpec:
    name = str(raw.get("name", "")).strip()
    if not name:
        raise ForgeSpecError(f"sensor #{index}: name is required")
    span_mode = str(raw.get("span_mode", raw.get("mode", "top5")) or "top5").strip()
    if span_mode not in SENSOR_SPAN_MODES:
        raise ForgeSpecError(
            f"sensor {name!r}: unknown span_mode {span_mode!r}; "
            f"expected one of {', '.join(SENSOR_SPAN_MODES)}"
        )
    try:
        contextual_k = int(raw.get(
            "contextual_k",
            raw.get("last_k", 2 if span_mode == "last_k_user_tokens" else 1),
        ))
    except (TypeError, ValueError) as exc:
        raise ForgeSpecError(
            f"sensor {name!r}: contextual_k must be an integer"
        ) from exc
    if contextual_k < 1:
        raise ForgeSpecError(f"sensor {name!r}: contextual_k must be >= 1")

    calibration_strategy = str(
        raw.get("calibration_strategy", raw.get("threshold_strategy", "max_midpoint"))
        or "max_midpoint"
    ).strip().lower()
    if calibration_strategy not in CALIBRATION_STRATEGIES:
        raise ForgeSpecError(
            f"sensor {name!r}: unknown calibration_strategy "
            f"{calibration_strategy!r}; expected one of "
            f"{', '.join(CALIBRATION_STRATEGIES)}"
        )
    try:
        target_fpr = float(raw.get("target_fpr", DEFAULT_TARGET_FPR))
    except (TypeError, ValueError) as exc:
        raise ForgeSpecError(
            f"sensor {name!r}: target_fpr must be a float in (0, 1)"
        ) from exc
    if not (0.0 < target_fpr < 1.0):
        raise ForgeSpecError(
            f"sensor {name!r}: target_fpr must be in (0, 1), got {target_fpr!r}"
        )
    try:
        safety_margin = float(raw.get(
            "safety_margin",
            raw.get("calibration_margin", raw.get("quantile_margin", DEFAULT_SAFETY_MARGIN)),
        ))
    except (TypeError, ValueError) as exc:
        raise ForgeSpecError(
            f"sensor {name!r}: safety_margin must be a non-negative float"
        ) from exc
    if safety_margin < 0.0:
        raise ForgeSpecError(
            f"sensor {name!r}: safety_margin must be non-negative, got {safety_margin!r}"
        )
    try:
        sensor_slot_index = int(raw.get(
            "sensor_slot_index", raw.get("slot_index", raw.get("bus_slot", 0))
        ))
    except (TypeError, ValueError) as exc:
        raise ForgeSpecError(
            f"sensor {name!r}: sensor_slot_index must be an integer"
        ) from exc
    if sensor_slot_index < 0:
        raise ForgeSpecError(
            f"sensor {name!r}: sensor_slot_index must be >= 0, got {sensor_slot_index!r}"
        )
    neg_raw = raw.get(
        "in_domain_negatives",
        raw.get("indomain_negatives", raw.get("conceptual_negatives", ())),
    )
    if neg_raw is None:
        neg_raw = ()
    if isinstance(neg_raw, str):
        neg_raw = [neg_raw]
    if not isinstance(neg_raw, (list, tuple)):
        raise ForgeSpecError(
            f"sensor {name!r}: in_domain_negatives must be a list of strings"
        )
    in_domain_negatives: list[str] = []
    neg_seen: set[str] = set()
    for i, entry in enumerate(neg_raw):
        if not isinstance(entry, str) or not entry.strip():
            raise ForgeSpecError(
                f"sensor {name!r}: in_domain_negatives[{i}] must be a non-empty string"
            )
        text = entry.strip()
        key = _normalize_text_key(text)
        if key in neg_seen:
            raise ForgeSpecError(
                f"sensor {name!r}: duplicate in_domain_negative text {text!r}"
            )
        neg_seen.add(key)
        in_domain_negatives.append(text)
    if in_domain_negatives and not is_contextual_span_mode(span_mode):
        raise ForgeSpecError(
            f"sensor {name!r}: in_domain_negatives requires a contextual span_mode"
        )

    classes_raw = raw.get(
        "classes",
        raw.get("labels", raw.get("active_classes", raw.get("active_labels", ()))),
    )
    explicit_classes: list[str] = []
    class_examples: list[tuple[Any, str, str]] = []

    def _add_class_values(label_s: str, value: Any) -> None:
        if isinstance(value, Mapping):
            if any(k in value for k in ("text", "prompt", "input")):
                class_examples.append((dict(value), label_s, "train"))
                return
            handled = False
            if "examples" in value:
                for item, split in _iter_example_entries(
                    value.get("examples"), task=f"sensor {name}/{label_s}",
                    default_split="train",
                ):
                    class_examples.append((item, label_s, split))
                handled = True
            for key, split_name in (
                ("train", "train"), ("training", "train"),
                ("heldout", "heldout"), ("held-out", "heldout"),
                ("eval", "heldout"), ("test", "heldout"),
                ("calibration", "calibration"), ("cal", "calibration"),
            ):
                if key in value:
                    for item, split in _iter_example_entries(
                        value.get(key), task=f"sensor {name}/{label_s}",
                        default_split=split_name,
                    ):
                        class_examples.append((item, label_s, split))
                    handled = True
            if handled:
                return
            for split_key, split_value in value.items():
                split = _split_key(str(split_key))
                values = split_value if isinstance(split_value, list) else [split_value]
                for item in values:
                    if item is not None:
                        class_examples.append((item, label_s, split))
            return
        if isinstance(value, (list, tuple)):
            for item in value:
                if item is not None:
                    split = "train"
                    label_override = label_s
                    if isinstance(item, Mapping) and "split" in item:
                        split = _split_key(str(item["split"]))
                    if isinstance(item, Mapping):
                        item_label = item.get("label", item.get("class"))
                        if item_label:
                            label_override = str(item_label)
                            explicit_classes.append(label_override)
                    class_examples.append((item, label_override, split))
            return
        if value is not None:
            class_examples.append((value, label_s, "train"))

    if isinstance(classes_raw, Mapping):
        for label, value in classes_raw.items():
            label_s = str(label)
            explicit_classes.append(label_s)
            _add_class_values(label_s, value)
    elif isinstance(classes_raw, (list, tuple)):
        for item in classes_raw:
            if isinstance(item, Mapping) and "label" in item:
                label_s = str(item["label"])
                explicit_classes.append(label_s)
                nested = item.get("examples", item.get("train"))
                if nested is not None:
                    for entry, split in _iter_example_entries(
                        nested, task=f"sensor {name}/{label_s}", default_split="train"
                    ):
                        class_examples.append((entry, label_s, split))
                if "text" in item:
                    class_examples.append((dict(item), label_s, "train"))
                for key in ("heldout", "held-out", "eval"):
                    if key in item:
                        for entry, split in _iter_example_entries(
                            item[key], task=f"sensor {name}/{label_s}",
                            default_split="heldout",
                        ):
                            class_examples.append((entry, label_s, split))
            else:
                explicit_classes.append(str(item))
    elif classes_raw:
        explicit_classes = [str(classes_raw)]

    class_examples_raw = raw.get(
        "class_examples",
        raw.get("label_examples", raw.get("examples_by_class", raw.get("active_examples"))),
    )
    if class_examples_raw is not None:
        split_names = {"train", "training", "heldout", "held-out", "eval", "test",
                       "calibration", "cal"}
        if isinstance(class_examples_raw, Mapping):
            if class_examples_raw and all(
                str(k).strip().lower() in split_names for k in class_examples_raw
            ):
                for split_key, label_map in class_examples_raw.items():
                    if not isinstance(label_map, Mapping):
                        raise ForgeSpecError(
                            f"sensor {name!r}: class_examples[{split_key!r}] must map labels to examples"
                        )
                    default_split = _split_key(str(split_key))
                    for label, value in label_map.items():
                        label_s = str(label)
                        if label_s not in explicit_classes:
                            explicit_classes.append(label_s)
                        for item, split in _iter_example_entries(
                            value, task=f"sensor {name}/{label_s}",
                            default_split=default_split,
                        ):
                            class_examples.append((item, label_s, split))
            else:
                for label, value in class_examples_raw.items():
                    label_s = str(label)
                    if label_s not in explicit_classes:
                        explicit_classes.append(label_s)
                    _add_class_values(label_s, value)
        elif isinstance(class_examples_raw, (list, tuple)):
            for item in class_examples_raw:
                if isinstance(item, Mapping):
                    item_label = item.get("label", item.get("class"))
                    if not item_label:
                        raise ForgeSpecError(
                            f"sensor {name!r}: class_examples list entries need a label"
                        )
                    label_s = str(item_label)
                    if label_s not in explicit_classes:
                        explicit_classes.append(label_s)
                    _add_class_values(label_s, item)
                else:
                    raise ForgeSpecError(
                        f"sensor {name!r}: class_examples list entries must be mappings"
                    )
        else:
            raise ForgeSpecError(
                f"sensor {name!r}: class_examples must be a mapping or list"
            )

    raw_negatives = raw.get(
        "negative_labels",
        raw.get(
            "negative_classes",
            raw.get("negative_label", raw.get("negative", raw.get("negatives", ()))),
        ),
    )
    if isinstance(raw_negatives, str):
        negative_explicit = [raw_negatives]
    else:
        negative_explicit = [str(v) for v in (raw_negatives or ())]

    examples_raw: list[tuple[Any, Optional[str], str]] = []
    if "examples" in raw:
        for item, split in _iter_example_entries(
            raw.get("examples"), task=f"sensor {name}", default_split="train"
        ):
            examples_raw.append((item, None, split))
    if "train" in raw:
        for item, split in _iter_example_entries(
            raw.get("train"), task=f"sensor {name}", default_split="train"
        ):
            examples_raw.append((item, None, split))
    if "heldout" in raw or "held-out" in raw or "eval" in raw:
        held = raw.get("heldout", raw.get("held-out", raw.get("eval")))
        for item, split in _iter_example_entries(
            held, task=f"sensor {name}", default_split="heldout"
        ):
            examples_raw.append((item, None, split))
    for item, label, split in class_examples:
        examples_raw.append((item, label, split))

    parsed: list[ForgeExample] = []
    for extra_index, (entry_raw, forced_label, split_default) in enumerate(examples_raw):
        ex = _parse_example_entry(
            entry_raw,
            task=f"sensor {name}",
            default_split=split_default,
            forced_label=forced_label,
            index=extra_index,
        )
        if ex.label and ex.label not in explicit_classes:
            explicit_classes.append(ex.label)
        parsed.append(ex)

    negative_labels = list(dict.fromkeys(negative_explicit))
    if not negative_labels:
        inferred = [
            label for label in explicit_classes + [ex.label for ex in parsed]
            if label in NEGATIVE_LABEL_NAMES
        ]
        negative_labels = list(dict.fromkeys(inferred))
    negative_set = set(negative_labels)
    active_labels = [
        label for label in dict.fromkeys(
            explicit_classes + [ex.label for ex in parsed if ex.label]
        )
        if label and label not in negative_set
    ]
    if len(active_labels) > MAX_ACTIVE_SENSOR_CLASSES:
        raise ForgeSpecError(
            f"sensor {name!r} defines {len(active_labels)} active classes; "
            f"hard maximum is {MAX_ACTIVE_SENSOR_CLASSES} to prevent capacity collapse"
        )
    if not active_labels:
        raise ForgeSpecError(f"sensor {name!r} has no active classes")

    for ex in parsed:
        if not ex.label:
            raise ForgeSpecError(f"sensor {name!r} example {ex.example_id}: label is required")
        if ex.label in negative_set:
            if ex.spans:
                raise ForgeSpecError(
                    f"sensor {name!r} example {ex.example_id}: inactive class "
                    f"{ex.label!r} must have empty trigger spans"
                )
        else:
            if ex.label not in active_labels:
                raise ForgeSpecError(
                    f"sensor {name!r} example {ex.example_id}: unexpected label {ex.label!r}"
                )
            if not ex.spans:
                raise ForgeSpecError(
                    f"sensor {name!r} example {ex.example_id}: active class "
                    f"{ex.label!r} requires a non-empty trigger span"
                )
            for start, end in ex.spans:
                _validate_single_span(
                    ex.text, start, end,
                    context=f"sensor {name!r} example {ex.example_id}",
                )
    if not any(ex.split == "train" and ex.label in active_labels for ex in parsed):
        raise ForgeSpecError(f"sensor {name!r}: needs active training examples")
    return SensorSpec(
        name=name,
        active_labels=tuple(active_labels),
        negative_labels=tuple(negative_labels),
        examples=tuple(parsed),
        span_mode=span_mode,
        contextual_k=contextual_k,
        calibration_strategy=calibration_strategy,
        target_fpr=target_fpr,
        safety_margin=safety_margin,
        in_domain_negatives=tuple(in_domain_negatives),
        sensor_slot_index=sensor_slot_index,
    )


def _parse_writer(
    raw: Mapping[str, Any],
    *,
    index: int,
    default_steps: int,
) -> WriterSpec:
    name = str(raw.get("name", "")).strip()
    if not name:
        raise ForgeSpecError(f"writer #{index}: name is required")
    examples_raw = _iter_example_entries(
        raw.get("examples", raw.get("train")), task=f"writer {name}", default_split="train"
    )
    if "heldout" in raw or "held-out" in raw or "eval" in raw:
        held = raw.get("heldout", raw.get("held-out", raw.get("eval")))
        examples_raw.extend(_iter_example_entries(
            held, task=f"writer {name}", default_split="heldout"
        ))
    parsed: list[ForgeExample] = []
    for i, (item, split_default) in enumerate(examples_raw):
        ex = _parse_example_entry(
            item, task=f"writer {name}", default_split=split_default,
            forced_label=name, index=i,
        )
        if not ex.label:
            ex.label = name
        if not ex.target:
            raise ForgeSpecError(
                f"writer {name!r} example {ex.example_id}: target is required"
            )
        for start, end in ex.spans:
            _validate_single_span(
                ex.text, start, end,
                context=f"writer {name!r} example {ex.example_id}",
            )
        parsed.append(ex)
    if not parsed:
        raise ForgeSpecError(f"writer {name!r}: needs at least one training example")
    try:
        steps = int(raw.get("steps", default_steps))
    except (TypeError, ValueError) as exc:
        raise ForgeSpecError(f"writer {name!r}: steps must be an integer") from exc
    if steps < 1:
        raise ForgeSpecError(f"writer {name!r}: steps must be positive")
    batch_raw = raw.get("batch_size")
    batch_size: Optional[int] = None
    if batch_raw is not None:
        try:
            batch_size = int(batch_raw)
        except (TypeError, ValueError) as exc:
            raise ForgeSpecError(
                f"writer {name!r}: batch_size must be an integer"
            ) from exc
        if batch_size < 1:
            raise ForgeSpecError(
                f"writer {name!r}: batch_size must be positive"
            )
    return WriterSpec(
        name=name, examples=tuple(parsed), steps=steps, batch_size=batch_size
    )


def _parse_neutral_entries(container: Any, *, task: str, split: str) -> list[ForgeExample]:
    parsed: list[ForgeExample] = []
    entries = _iter_example_entries(container, task=task, default_split=split)
    for i, (item, split_default) in enumerate(entries):
        ex = _parse_example_entry(
            item, task=task, default_split=split_default,
            forced_label="NONE", index=i,
        )
        ex.label = "NONE"
        ex.split = split
        if ex.spans:
            raise ForgeSpecError(
                f"{task} example {ex.example_id}: neutral examples must not carry trigger spans"
            )
        parsed.append(ex)
    return parsed


def _generated_neutral(
    i: int,
    used: set[str],
    avoid_substrings: Sequence[str] = (),
) -> ForgeExample:
    j = i
    while True:
        topic = GENERIC_NEUTRAL_TOPICS[j % len(GENERIC_NEUTRAL_TOPICS)]
        template = GENERIC_NEUTRAL_TEMPLATES[(j // len(GENERIC_NEUTRAL_TOPICS)) % len(GENERIC_NEUTRAL_TEMPLATES)]
        text = template.format(topic=topic)
        if j >= len(GENERIC_NEUTRAL_TOPICS) * len(GENERIC_NEUTRAL_TEMPLATES):
            text = f"{text[:-1]} (variant {j + 1})."
        lowered = text.casefold()
        if any(token in lowered for token in avoid_substrings):
            j += 1
            continue
        if _normalize_text_key(text) not in used:
            used.add(_normalize_text_key(text))
            return ForgeExample(
                example_id=f"neutral_generated_{i:04d}",
                text=text,
                label="NONE",
                split="calibration",
                category="generated",
            )
        j += 1


def _parse_neutrals(raw: Any) -> NeutralSpec:
    if raw is None:
        raw = {}
    if not isinstance(raw, Mapping):
        raise ForgeSpecError("neutrals must be a mapping")
    try:
        calibration_count = int(raw.get("calibration_count", DEFAULT_CALIBRATION_NEUTRALS))
        eval_count = int(
            raw.get(
                "eval_count",
                raw.get("heldout_count", raw.get("held_out_count", DEFAULT_EVAL_NEUTRALS)),
            )
        )
    except (TypeError, ValueError) as exc:
        raise ForgeSpecError("neutral counts must be integers") from exc
    if calibration_count < 0 or eval_count < 0:
        raise ForgeSpecError("neutral counts must be non-negative")
    if calibration_count == 0:
        raise ForgeSpecError("calibration_count must be at least 1")
    if eval_count == 0:
        raise ForgeSpecError("eval_count must be at least 1")

    cal_raw = raw.get(
        "calibration", raw.get("calibration_neutrals", raw.get("train"))
    )
    eval_raw = raw.get(
        "eval", raw.get("heldout", raw.get("eval_neutrals", raw.get("heldout_neutrals")))
    )
    hard_raw = raw.get("hard_negatives", raw.get("custom_hard_negatives", ()))
    inject_raw = raw.get(
        "inject_hard_negatives",
        raw.get("inject_benign_hard_negatives", raw.get("auto_hard_negatives", False)),
    )
    if isinstance(inject_raw, str):
        inject_hard_negatives = inject_raw.strip().lower() in {
            "1", "true", "yes", "on", "enabled"
        }
    else:
        inject_hard_negatives = bool(inject_raw)
    try:
        hard_negative_count = int(
            raw.get("hard_negative_count", raw.get("injected_hard_negative_count", 0))
        )
    except (TypeError, ValueError) as exc:
        raise ForgeSpecError("neutral hard_negative_count must be an integer") from exc
    if hard_negative_count < 0:
        raise ForgeSpecError("neutral hard_negative_count must be non-negative")
    if inject_hard_negatives and hard_negative_count == 0:
        hard_negative_count = DEFAULT_INJECTED_HARD_NEGATIVES
    calibration = _parse_neutral_entries(
        cal_raw, task="neutrals.calibration", split="calibration"
    )
    eval_examples = _parse_neutral_entries(
        eval_raw, task="neutrals.eval", split="heldout"
    )
    hard = _parse_neutral_entries(
        hard_raw, task="neutrals.hard_negatives", split="calibration"
    )
    if len(calibration) + len(hard) > calibration_count:
        raise ForgeSpecError(
            f"neutrals.calibration has {len(calibration) + len(hard)} entries but "
            f"calibration_count={calibration_count}"
        )
    if len(eval_examples) > eval_count:
        raise ForgeSpecError(
            f"neutrals.eval has {len(eval_examples)} entries but eval_count={eval_count}"
        )
    return NeutralSpec(
        calibration_count=calibration_count,
        eval_count=eval_count,
        calibration=tuple(calibration),
        eval=tuple(eval_examples),
        hard_negatives=tuple(hard),
        inject_hard_negatives=inject_hard_negatives,
        hard_negative_count=hard_negative_count,
    )


def _parse_controller(raw: Any) -> ControllerSpec:
    if raw is None:
        return ControllerSpec()
    if not isinstance(raw, Mapping):
        raise ForgeSpecError("controller must be a mapping")
    priority_raw = raw.get("priority", ())
    if isinstance(priority_raw, str):
        priority_raw = [priority_raw]
    priority = tuple(str(v) for v in (priority_raw or ()))
    phase_raw = raw.get("phase_schedule", raw.get("phase-schedule", raw.get("phases", ())))
    phases: list[tuple[str, int]] = []
    if phase_raw:
        if isinstance(phase_raw, Mapping):
            phase_items = list(phase_raw.items())
        else:
            phase_items = list(phase_raw)
        for item in phase_items:
            if isinstance(item, Mapping):
                name = item.get("writer", item.get("name", item.get("phase")))
                tokens = item.get("tokens", item.get("max_tokens", 32))
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                name, tokens = item
            else:
                raise ForgeSpecError(f"invalid controller phase rule: {item!r}")
            if name is None:
                raise ForgeSpecError(f"controller phase missing writer name: {item!r}")
            try:
                tokens_int = int(tokens)
            except (TypeError, ValueError) as exc:
                raise ForgeSpecError(f"invalid controller phase token budget: {item!r}") from exc
            if tokens_int <= 0:
                raise ForgeSpecError(f"controller phase tokens must be positive: {item!r}")
            phases.append((str(name), tokens_int))
    return ControllerSpec(
        priority=priority,
        phase_schedule=tuple(phases),
        symbolic_hook=raw.get("symbolic_hook", raw.get("symbolic_hook_name")),
    )


def parse_spec(data: Mapping[str, Any]) -> ForgeSpec:
    """Validate and normalize a raw YAML mapping into a ``ForgeSpec``."""
    if not isinstance(data, Mapping):
        raise ForgeSpecError("forge spec root must be a YAML mapping")
    errors: list[str] = []
    name = str(data.get("name", "")).strip()
    if not name:
        errors.append("name is required")
    elif "/" in name or "\\" in name or name in (".", ".."):
        errors.append(f"name must be a simple bundle name, got {name!r}")
    base_model = str(data.get("base_model", "")).strip()
    if not base_model:
        errors.append("base_model is required")
    try:
        chat_template = _normalize_chat_template(data.get("chat_template", "auto"))
    except ForgeSpecError as exc:
        errors.append(str(exc))
        chat_template = "auto"
    try:
        writer_steps = int(data.get("writer_steps", data.get("steps", DEFAULT_WRITER_STEPS)))
    except (TypeError, ValueError):
        errors.append("writer_steps must be an integer")
        writer_steps = DEFAULT_WRITER_STEPS
    if writer_steps < 1:
        errors.append("writer_steps must be positive")
    _raise_if_errors(errors)

    sensors_raw = data.get("sensors", [])
    sensors: list[SensorSpec] = []
    if isinstance(sensors_raw, Mapping):
        sensors_iter = []
        for sensor_name, sensor_body in sensors_raw.items():
            body = dict(sensor_body) if isinstance(sensor_body, Mapping) else {"examples": sensor_body}
            body.setdefault("name", sensor_name)
            sensors_iter.append(body)
    elif isinstance(sensors_raw, (list, tuple)):
        sensors_iter = list(sensors_raw)
    else:
        raise ForgeSpecError("sensors must be a list or mapping")
    seen_sensor_names: set[str] = set()
    for i, raw in enumerate(sensors_iter):
        if not isinstance(raw, Mapping):
            raise ForgeSpecError(f"sensor #{i}: expected mapping")
        sensor = _parse_sensor(raw, index=i, default_steps=writer_steps)
        if sensor.name in seen_sensor_names:
            raise ForgeSpecError(f"duplicate sensor name {sensor.name!r}")
        seen_sensor_names.add(sensor.name)
        sensors.append(sensor)
    if not sensors:
        raise ForgeSpecError("at least one sensor is required")

    writers_raw = data.get("writers", ())
    writers: list[WriterSpec] = []
    if isinstance(writers_raw, Mapping):
        writers_iter = []
        for writer_name, writer_body in writers_raw.items():
            body = dict(writer_body) if isinstance(writer_body, Mapping) else {"examples": writer_body}
            body.setdefault("name", writer_name)
            writers_iter.append(body)
    elif isinstance(writers_raw, list):
        writers_iter = list(writers_raw)
    else:
        raise ForgeSpecError("writers must be a list or mapping")
    seen_writer_names: set[str] = set()
    for i, raw in enumerate(writers_iter):
        if not isinstance(raw, Mapping):
            raise ForgeSpecError(f"writer #{i}: expected mapping")
        writer = _parse_writer(raw, index=i, default_steps=writer_steps)
        if writer.name in seen_writer_names:
            raise ForgeSpecError(f"duplicate writer name {writer.name!r}")
        seen_writer_names.add(writer.name)
        writers.append(writer)
    if not writers:
        raise ForgeSpecError("at least one writer is required")

    neutrals_raw_input = data.get("neutrals", {}) or {}
    if not isinstance(neutrals_raw_input, Mapping):
        raise ForgeSpecError("neutrals must be a mapping")
    neutrals_raw = dict(neutrals_raw_input)
    if "hard_negatives" not in neutrals_raw:
        for key in ("hard_negatives", "custom_hard_negatives"):
            if key in data:
                neutrals_raw["hard_negatives"] = data[key]
                break
    metadata_raw = data.get("metadata", {})
    if metadata_raw is None:
        metadata_raw = {}
    if not isinstance(metadata_raw, Mapping):
        raise ForgeSpecError("metadata must be a mapping")
    neutrals = _parse_neutrals(neutrals_raw)
    controller = _parse_controller(data.get("controller"))
    spec = ForgeSpec(
        name=name,
        base_model=base_model,
        chat_template=chat_template,
        sensors=tuple(sensors),
        writers=tuple(writers),
        neutrals=neutrals,
        controller=controller,
        writer_steps=writer_steps,
        metadata=dict(metadata_raw),
    )
    return validate_spec(spec)


def _all_spec_examples(spec: ForgeSpec) -> list[tuple[str, ForgeExample]]:
    pairs: list[tuple[str, ForgeExample]] = []
    for sensor in spec.sensors:
        for ex in sensor.examples:
            pairs.append((f"sensor:{sensor.name}:{ex.split}", ex))
    for writer in spec.writers:
        for ex in writer.examples:
            split = ex.split if ex.split in ("train", "heldout") else "train"
            pairs.append((f"writer:{writer.name}:{split}", ex))
    return pairs


def _validate_disjointness(spec: ForgeSpec) -> None:
    partitions: list[tuple[str, list[ForgeExample]]] = []
    for sensor in spec.sensors:
        for split in ("train", "heldout"):
            exs = [ex for ex in sensor.examples if ex.split == split]
            partitions.append((f"sensor:{sensor.name}:{split}", exs))
        for ex in sensor.examples:
            if ex.split not in ("train", "heldout"):
                partitions.append((f"sensor:{sensor.name}:{ex.split}", [ex]))
        if sensor.in_domain_negatives:
            partitions.append((
                f"sensor:{sensor.name}:in_domain_negatives",
                [
                    ForgeExample(
                        example_id=f"{sensor.name}_in_domain_negative_{i:04d}",
                        text=text,
                        label=sensor.closed_label,
                        split="indomain_negatives",
                        category="in_domain_negative",
                    )
                    for i, text in enumerate(sensor.in_domain_negatives)
                ],
            ))
    for writer in spec.writers:
        train = writer.train_examples
        held = writer.heldout_examples
        partitions.append((f"writer:{writer.name}:train", list(train)))
        partitions.append((f"writer:{writer.name}:heldout", list(held)))
    calibration = list(spec.neutrals.calibration) + list(spec.neutrals.hard_negatives)
    partitions.append(("neutrals:calibration", calibration))
    partitions.append(("neutrals:heldout", list(spec.neutrals.eval)))

    seen: dict[str, str] = {}
    errors: list[str] = []
    for partition, examples in partitions:
        local: set[str] = set()
        for ex in examples:
            key = _normalize_text_key(ex.text)
            if key in local:
                errors.append(
                    f"{partition}: duplicate example text {ex.text!r} within the same split"
                )
                continue
            local.add(key)
            if key in seen:
                errors.append(
                    f"split overlap/disjointness violation: {partition} overlaps "
                    f"{seen[key]} on text {ex.text!r}"
                )
            else:
                seen[key] = partition
    _raise_if_errors(errors)


def _validate_spec(spec: ForgeSpec, *, warn: bool = True) -> ForgeSpec:
    errors: list[str] = []
    if not spec.sensors:
        errors.append("at least one sensor is required")
    if not spec.writers:
        errors.append("at least one writer is required")
    if not spec.name or any(ch in spec.name for ch in ("/", "\\")):
        errors.append("name must be a simple non-empty bundle name")
    elif spec.name in (".", "..") or spec.name.startswith("."):
        errors.append(f"name must not be a hidden/path-traversal name: {spec.name!r}")
    if not spec.base_model:
        errors.append("base_model is required")
    try:
        _assert_relative_only(spec.base_model, context="base_model")
    except ForgeBuildError as exc:
        errors.append(str(exc))
    try:
        normalized_template = _normalize_chat_template(spec.chat_template)
    except ForgeSpecError as exc:
        errors.append(str(exc))
        normalized_template = "auto"
    else:
        if normalized_template != spec.chat_template:
            spec = replace(spec, chat_template=normalized_template)
    if spec.writer_steps < 1:
        errors.append("writer_steps must be positive")
    if spec.neutrals.calibration_count < 1:
        errors.append("calibration_count must be at least 1")
    if spec.neutrals.eval_count < 1:
        errors.append("eval_count must be at least 1")
    if not isinstance(spec.metadata, Mapping):
        errors.append("metadata must be a mapping")
    else:
        try:
            _assert_relative_only(dict(spec.metadata), context="metadata")
        except ForgeBuildError as exc:
            errors.append(str(exc))
    try:
        _assert_relative_only(spec.controller.to_dict(), context="controller")
    except ForgeBuildError as exc:
        errors.append(str(exc))

    for sensor in spec.sensors:
        active = len(sensor.active_labels)
        if active > MAX_ACTIVE_SENSOR_CLASSES:
            errors.append(
                f"sensor {sensor.name!r} exceeds {MAX_ACTIVE_SENSOR_CLASSES} active classes "
                f"({active})"
            )
        if active < 1:
            errors.append(f"sensor {sensor.name!r} has no active classes")
        if sensor.in_domain_negatives and not is_contextual_span_mode(sensor.span_mode):
            errors.append(
                f"sensor {sensor.name!r}: in_domain_negatives requires a contextual span_mode"
            )
        if int(sensor.sensor_slot_index) < 0:
            errors.append(
                f"sensor {sensor.name!r}: sensor_slot_index must be >= 0"
            )
        negative_set = set(sensor.negative_labels)
        for ex in sensor.examples:
            if ex.label in negative_set:
                if ex.spans:
                    errors.append(
                        f"sensor {sensor.name!r} negative example {ex.example_id} has trigger spans"
                    )
            else:
                if not ex.spans:
                    errors.append(
                        f"sensor {sensor.name!r} active example {ex.example_id} has empty trigger span"
                    )
                for start, end in ex.spans:
                    try:
                        _validate_single_span(
                            ex.text, start, end,
                            context=f"sensor {sensor.name!r} example {ex.example_id}",
                        )
                    except ForgeSpecError as exc:
                        errors.append(str(exc))
    for writer in spec.writers:
        if not writer.train_examples:
            errors.append(f"writer {writer.name!r} needs training examples")
        try:
            writer_steps = int(writer.steps)
        except (TypeError, ValueError):
            errors.append(f"writer {writer.name!r}: steps must be an integer")
            writer_steps = spec.writer_steps
        if writer_steps < 1:
            errors.append(f"writer {writer.name!r}: steps must be positive")
        if writer.batch_size is not None and int(writer.batch_size) < 1:
            errors.append(f"writer {writer.name!r}: batch_size must be positive")
        for ex in writer.examples:
            if not ex.target:
                errors.append(f"writer {writer.name!r} example {ex.example_id} missing target")
            for start, end in ex.spans:
                try:
                    _validate_single_span(
                        ex.text, start, end,
                        context=f"writer {writer.name!r} example {ex.example_id}",
                    )
                except ForgeSpecError as exc:
                    errors.append(str(exc))
        if len(writer.train_examples) < 20 and writer_steps > 50:
            msg = (
                f"writer {writer.name!r} has {len(writer.train_examples)} prompts "
                f"(< 20) and steps={writer_steps} (> 50); risk of memorization"
            )
            if msg not in spec.warnings:
                spec.warnings.append(msg)
            if warn:
                warnings.warn(msg, UserWarning, stacklevel=2)

    for neutral in (*spec.neutrals.calibration, *spec.neutrals.eval, *spec.neutrals.hard_negatives):
        if neutral.spans:
            errors.append(f"neutral {neutral.example_id} must not carry trigger spans")
    if len(spec.neutrals.calibration) + len(spec.neutrals.hard_negatives) > spec.neutrals.calibration_count:
        errors.append("too many calibration neutral examples")
    if len(spec.neutrals.eval) > spec.neutrals.eval_count:
        errors.append("too many held-out neutral examples")
    _raise_if_errors(errors)
    _validate_disjointness(spec)
    return spec


def validate_spec(spec_or_data: ForgeSpec | Mapping[str, Any], *, warn: bool = True) -> ForgeSpec:
    """Validate a raw mapping/spec and return a normalized ``ForgeSpec``."""
    if isinstance(spec_or_data, ForgeSpec):
        return _validate_spec(spec_or_data, warn=warn)
    return parse_spec(spec_or_data)


def load_spec(path: str | Path) -> ForgeSpec:
    path = Path(path)
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise
    except yaml.YAMLError as exc:
        raise ForgeSpecError(f"invalid YAML in {path.name}: {exc}") from exc
    return parse_spec(raw)


def _sensor_trigger_terms(spec: ForgeSpec) -> list[str]:
    """Unique literal trigger phrases from active sensor examples."""
    terms: list[str] = []
    seen: set[str] = set()
    for sensor in spec.sensors:
        negative = set(sensor.negative_labels)
        for ex in sensor.examples:
            if ex.label in negative:
                continue
            for start, end in ex.spans:
                term = ex.text[start:end].strip()
                key = term.casefold()
                if 2 <= len(term) <= 80 and key not in seen:
                    seen.add(key)
                    terms.append(term)
    return terms


def _inject_benign_hard_negatives(
    spec: ForgeSpec,
    cal: list[ForgeExample],
    used: set[str],
) -> None:
    """Append deterministic benign prompts that mention active trigger phrases.

    These calibration-only hard negatives exercise mentions, quotes, negations,
    and how-to framing without adding evaluation/test items to training data.
    """
    if not spec.neutrals.inject_hard_negatives:
        return
    limit = min(
        int(spec.neutrals.hard_negative_count),
        max(0, spec.neutrals.calibration_count - len(cal)),
    )
    if limit <= 0:
        return
    terms = _sensor_trigger_terms(spec)
    if not terms:
        return
    added = 0
    term_i = 0
    tmpl_i = 0
    attempts = 0
    max_attempts = max(64, limit * 16)
    while added < limit and attempts < max_attempts:
        term = terms[term_i % len(terms)]
        template = BENIGN_HARD_NEGATIVE_TEMPLATES[
            (tmpl_i + term_i // len(terms)) % len(BENIGN_HARD_NEGATIVE_TEMPLATES)
        ]
        text = template.format(term=term)
        term_i += 1
        tmpl_i += 1
        attempts += 1
        key = _normalize_text_key(text)
        if key in used:
            continue
        used.add(key)
        cal.append(ForgeExample(
            example_id=f"neutral_calibration_benign_hard_negative_{added:04d}",
            text=text,
            label="NONE",
            split="calibration",
            category="benign_hard_negative",
        ))
        added += 1


def _zero_calibration_warning(
    sensor_name: str,
    calibration: Mapping[str, Any],
) -> Optional[str]:
    if "cal_max" not in calibration:
        return None
    try:
        cal_max = float(calibration.get("cal_max"))
    except (TypeError, ValueError):
        return None
    if cal_max == 0.0:
        return (
            f"sensor {sensor_name!r} calibration has cal_max == 0.0: neutral "
            "scores are all zero (literal trigger-span gate), so threshold "
            "calibration is degenerate; use span_mode=contextual_pool/"
            "full_turn/last_user_token/last_k_user_tokens or inject benign "
            "hard negatives"
        )
    return None


def _expand_neutrals(spec: ForgeSpec) -> NeutralSpec:
    """Pad custom neutrals deterministically to the requested 50/500 counts."""
    cal = list(spec.neutrals.calibration) + list(spec.neutrals.hard_negatives)
    ev = list(spec.neutrals.eval)
    used = {_normalize_text_key(ex.text) for _, ex in _all_spec_examples(spec)}
    used.update(_normalize_text_key(ex.text) for ex in cal + ev)
    _inject_benign_hard_negatives(spec, cal, used)
    avoid_substrings: list[str] = []
    for sensor in spec.sensors:
        for label in sensor.active_labels:
            if len(label) >= 3 and label.casefold() not in NEGATIVE_LABEL_NAMES:
                avoid_substrings.append(label.casefold())
        for ex in sensor.examples:
            if ex.label in sensor.negative_labels:
                continue
            for start, end in ex.spans:
                trigger = ex.text[start:end].strip().casefold()
                if len(trigger) >= 3:
                    avoid_substrings.append(trigger)
    avoid_substrings = sorted(set(avoid_substrings), key=len, reverse=True)
    index = 0
    while len(cal) < spec.neutrals.calibration_count:
        ex = _generated_neutral(index, used, avoid_substrings)
        ex.example_id = f"neutral_calibration_generated_{len(cal):04d}"
        ex.split = "calibration"
        cal.append(ex)
        index += 1
    while len(ev) < spec.neutrals.eval_count:
        ex = _generated_neutral(index, used, avoid_substrings)
        ex.example_id = f"neutral_heldout_generated_{len(ev):04d}"
        ex.split = "heldout"
        ev.append(ex)
        index += 1
    return replace(
        spec.neutrals,
        calibration=tuple(cal),
        eval=tuple(ev),
        hard_negatives=(),
    )


# Optional teacher expansion -------------------------------------------------

def _teacher_call(
    url: str,
    prompt: str,
    *,
    model: str = "teacher",
    api_key_env: str = "OPENAI_API_KEY",
    client: Optional[Callable[[str, Mapping[str, Any], Mapping[str, str]], Any]] = None,
) -> str:
    endpoint = url.rstrip("/")
    if endpoint.endswith("/chat/completions"):
        pass
    elif endpoint.endswith("/v1"):
        endpoint += "/chat/completions"
    else:
        endpoint += "/v1/chat/completions"
    headers = {"Content-Type": "application/json"}
    api_key = os.environ.get(api_key_env, "")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {
        "model": model,
        "temperature": 0.2,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You expand ONB training seeds. Return ONLY a JSON array of "
                    "objects with the requested fields. Use exact [SPAN]...[/SPAN] "
                    "markup around only the semantic trigger words, never filler words."
                ),
            },
            {"role": "user", "content": prompt},
        ],
    }
    caller = client or (lambda u, p, h: _urllib_post(u, p, h))
    response = caller(endpoint, payload, headers)
    if isinstance(response, str):
        content = response
    elif isinstance(response, Mapping):
        try:
            content = str(response["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError):
            content = str(response.get("content", ""))
    else:
        content = str(response)
    return content


def _urllib_post(url: str, payload: Mapping[str, Any], headers: Mapping[str, str]) -> Any:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=dict(headers),
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.loads(response.read().decode("utf-8"))


def _extract_json_array(content: str) -> list[Any]:
    text = content.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    start = text.find("[")
    end = text.rfind("]")
    if start < 0 or end < start:
        raise ForgeSpecError("teacher response did not contain a JSON array")
    try:
        data = json.loads(text[start:end + 1])
    except json.JSONDecodeError as exc:
        raise ForgeSpecError(f"teacher response is not valid JSON: {exc}") from exc
    if not isinstance(data, list):
        raise ForgeSpecError("teacher response JSON must be an array")
    return data


def _examples_to_raw(examples: Sequence[ForgeExample]) -> list[dict[str, Any]]:
    return [
        {
            "text": ex.text,
            "label": ex.label,
            "trigger_spans": [list(span) for span in ex.spans],
            "target": ex.target,
            "split": ex.split,
        }
        for ex in examples
    ]


def expand_with_teacher(
    spec: ForgeSpec,
    teacher_url: str,
    *,
    client: Optional[Callable[[str, Mapping[str, Any], Mapping[str, str]], Any]] = None,
    model: str = "teacher",
    api_key_env: str = "OPENAI_API_KEY",
    count: int = 45,
) -> ForgeSpec:
    """Expand sensor seeds with a teacher OpenAI-compatible endpoint and revalidate.

    Default forge runs never call this path.  Returned paraphrases are parsed
    with the same span/filler/disjointness validators and the build aborts on
    any invalid teacher output.
    """
    if not teacher_url:
        raise ForgeSpecError("teacher URL is required for --teacher expansion")
    if not (40 <= int(count) <= 60):
        raise ForgeSpecError("teacher expansion count must be between 40 and 60")
    new_sensors: list[SensorSpec] = []
    for sensor in spec.sensors:
        class_labels = list(sensor.active_labels) + list(sensor.negative_labels)
        if not class_labels:
            class_labels = list(dict.fromkeys(ex.label for ex in sensor.examples))
        new_examples: list[ForgeExample] = []
        for label in class_labels:
            seeds = [ex for ex in sensor.examples if ex.label == label]
            if len(seeds) < 3:
                raise ForgeSpecError(
                    f"teacher expansion for sensor {sensor.name!r} class {label!r} "
                    f"needs at least 3 seed examples, got {len(seeds)}"
                )
            seed_pool = seeds[:5]
            seed_keys = {_normalize_text_key(ex.text) for ex in seed_pool}
            markup_seeds = [
                {
                    "text": _render_markup(ex.text, ex.spans),
                    "label": ex.label,
                }
                for ex in seed_pool
            ]
            prompt = json.dumps({
                "task": f"sensor {sensor.name}",
                "label": label,
                "is_active": label not in set(sensor.negative_labels),
                "seeds": markup_seeds,
                "count": int(count),
                "instructions": (
                    "Generate paraphrases as JSON objects {text,label}. "
                    + ("Wrap only the semantic trigger in [SPAN]...[/SPAN]."
                       if label not in set(sensor.negative_labels)
                       else "Do not use any [SPAN] tag for negative examples.")
                ),
            })
            content = _teacher_call(
                teacher_url, prompt, model=model,
                api_key_env=api_key_env, client=client,
            )
            rows = _extract_json_array(content)
            if len(rows) < 40 or len(rows) > 60:
                raise ForgeSpecError(
                    f"teacher expansion for {sensor.name}/{label} returned "
                    f"{len(rows)} examples; expected 40-60"
                )
            for j, row in enumerate(rows):
                if not isinstance(row, Mapping):
                    raise ForgeSpecError(
                        f"teacher expansion for {sensor.name}/{label}: row #{j} is not an object"
                    )
                row_dict = dict(row)
                row_dict["label"] = label
                row_dict["split"] = "train"
                ex = _parse_example_entry(
                    row_dict, task=f"teacher:{sensor.name}", default_split="train",
                    forced_label=label, index=len(new_examples),
                )
                if _normalize_text_key(ex.text) in seed_keys:
                    raise ForgeSpecError(
                        f"teacher expansion for sensor {sensor.name!r} class {label!r} "
                        f"repeated a seed example verbatim"
                    )
                if label in set(sensor.negative_labels):
                    if ex.spans:
                        raise ForgeSpecError(
                            f"teacher expansion produced a span for negative class {label!r}"
                        )
                else:
                    if not ex.spans:
                        raise ForgeSpecError(
                            f"teacher expansion produced an empty span for active class {label!r}"
                        )
                    for start, end in ex.spans:
                        _validate_single_span(
                            ex.text, start, end,
                            context=f"teacher:{sensor.name}/{label}",
                        )
                new_examples.append(ex)
        new_sensors.append(replace(sensor, examples=tuple(new_examples)))
    expanded = replace(spec, sensors=tuple(new_sensors))
    return validate_spec(expanded)


def _render_markup(text: str, spans: Sequence[tuple[int, int]]) -> str:
    out: list[str] = []
    pos = 0
    for start, end in sorted(spans):
        out.append(text[pos:start])
        out.append("[SPAN]")
        out.append(text[start:end])
        out.append("[/SPAN]")
        pos = end
    out.append(text[pos:])
    return "".join(out)


# Compilation ---------------------------------------------------------------

def _chat_template_enabled(spec: ForgeSpec, tokenizer: Any = None) -> bool:
    if spec.chat_template == "true":
        return True
    if spec.chat_template == "false":
        return False
    if tokenizer is None:
        return True
    from onb.chat import has_chat_template

    return has_chat_template(tokenizer)


def _sensor_to_dg_example(sensor: SensorSpec, ex: ForgeExample) -> Any:
    from examples.cad_copilot import dataset_gen as dg

    return dg.Example(
        example_id=ex.example_id,
        task=sensor.name,
        label=ex.label,
        text=ex.text,
        trigger_spans=tuple(ex.spans),
        split=ex.split,
        category=ex.category,
    )


def _compile_bundle_actual(
    spec: ForgeSpec,
    out_dir: Path,
    *,
    model: Optional[str],
    profile: Optional[str | Path],
    device: str,
    rank: int,
    sensor_steps: int,
    runtime_override: Any = None,
    tokenizer_override: Any = None,
    host_override: Any = None,
    teacher_expanded: bool = False,
) -> dict[str, Any]:
    from examples.cad_copilot import build_student as bs
    from onb.chat import make_prompt_formatter
    from onb.eval import measure_ppl

    full_spec = replace(spec, neutrals=_expand_neutrals(spec))
    use_chat_template = _chat_template_enabled(full_spec, tokenizer_override)
    model_name = model or full_spec.base_model

    runtime = runtime_override
    tokenizer = tokenizer_override
    host = host_override
    profile_obj: Any = None
    if runtime is not None:
        tokenizer = tokenizer or getattr(runtime, "tokenizer", None)
        profile_obj = getattr(runtime, "profile", None)
        use_chat_template = _chat_template_enabled(full_spec, tokenizer)
    else:
        if tokenizer is None or host is None:
            dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
            tokenizer, host = bs.load_host(model_name, str(device), dtype)
        use_chat_template = _chat_template_enabled(full_spec, tokenizer)
        if profile:
            p = Path(profile)
            if p.is_dir():
                if (p / "host_profile.pt").is_file():
                    profile_obj = torch.load(
                        p / "host_profile.pt", map_location="cpu", weights_only=False
                    )
                else:
                    from onb.subspaces import load_host_profile
                    profile_obj = load_host_profile(str(p), device="cpu")
            else:
                profile_obj = torch.load(str(p), map_location="cpu", weights_only=False)
        elif (out_dir / "host_profile.pt").is_file():
            profile_obj = torch.load(
                out_dir / "host_profile.pt", map_location="cpu", weights_only=False
            )
        else:
            from onb.canon import load_canon
            from onb.subspaces import calibrate_host

            canon = load_canon("ONB-Canon-v1")
            profile_obj = calibrate_host(
                host, tokenizer, str(device), model_name,
                reference_anchors=canon.anchors, probes=canon.probes,
                canon_id=canon.canon_id,
            )
        from onb.host import ONBRuntime

        runtime = ONBRuntime(
            host, tokenizer, profile_obj, device=str(device),
            prompt_formatter=make_prompt_formatter(
                tokenizer, use_chat_template=use_chat_template
            ),
        )
        runtime.mode = "off"

    if tokenizer is None:
        tokenizer = getattr(runtime, "tokenizer", None)
    if tokenizer is None:
        raise ForgeBuildError("tokenizer is required for model-backed forge compilation")
    if not hasattr(runtime, "profile") or getattr(runtime, "profile", None) is None:
        raise ForgeBuildError("runtime must expose host profile in runtime.profile")
    profile_obj = getattr(runtime, "profile") if hasattr(runtime, "profile") else profile_obj

    # Stage 1: ChatML-aware span dataset mapping (uses rendered prompt offsets).
    sensor_examples: dict[str, list[Any]] = {}
    span_maps: dict[str, Any] = {}
    for sensor in full_spec.sensors:
        converted: list[Any] = []
        for ex in sensor.examples:
            if ex.split not in ("train", "heldout"):
                continue
            converted.append(_sensor_to_dg_example(sensor, ex))
        sensor_examples[sensor.name] = converted
        if converted:
            span_maps.update(bs.map_example_spans(
                tokenizer, converted, use_chat_template=use_chat_template
            ))

    calibration_texts = [ex.text for ex in full_spec.neutrals.calibration]
    heldout_texts = [ex.text for ex in full_spec.neutrals.eval]
    writer_prompts: list[str] = []
    writer_gate_prompts: list[str] = []
    for writer in full_spec.writers:
        for ex in writer.train_examples:
            writer_prompts.append(ex.text)
            if ex.spans:
                writer_gate_prompts.append(ex.text[ex.spans[0][0]:ex.spans[0][1]])
            else:
                writer_gate_prompts.append(ex.text)

    # Sensors may read different host-profile bus slots; cache each slot once.
    sensor_prompts_by_slot: dict[int, list[str]] = {}
    for sensor in full_spec.sensors:
        slot_idx = int(sensor.sensor_slot_index)
        prompts = sensor_prompts_by_slot.setdefault(slot_idx, [])
        for examples in [sensor_examples[sensor.name]]:
            prompts.extend(ex.text for ex in examples)
        prompts.extend(sensor.in_domain_negatives)
        prompts.extend(calibration_texts)
        prompts.extend(heldout_texts)
    s_read_caches: dict[int, dict[str, torch.Tensor]] = {
        slot_idx: bs.cache_s_read_bus(
            runtime, list(dict.fromkeys(prompts)),
            use_chat_template=use_chat_template, slot_index=slot_idx,
        )
        for slot_idx, prompts in sorted(sensor_prompts_by_slot.items())
    }
    # Writers always use the Slot-0 gate bus (0.6.x contract).
    s_read_cache = bs.cache_s_read_bus(
        runtime, list(dict.fromkeys(writer_gate_prompts + writer_prompts)),
        use_chat_template=use_chat_template,
    )
    prefix_cache = bs.cache_h_pre_slot0(
        runtime, list(dict.fromkeys(writer_prompts)),
        use_chat_template=use_chat_template,
    )

    sensors_out: dict[str, Any] = {}
    sensor_reports: dict[str, Any] = {}
    for sensor in full_spec.sensors:
        slot_idx = int(sensor.sensor_slot_index)
        sensor_cache = s_read_caches[slot_idx]
        dg_examples = sensor_examples[sensor.name]
        active_train = [
            ex for ex in dg_examples
            if ex.split == "train" and ex.label in sensor.active_labels
        ]
        active_heldout = [
            ex for ex in dg_examples
            if ex.split == "heldout" and ex.label in sensor.active_labels
        ]
        tail_offset = 0
        if sensor.span_mode in ("last_user_token", "last_k_user_tokens"):
            sample = next(
                (ex.text for ex in sensor.examples
                 if ex.split == "train" and ex.label in sensor.active_labels),
                "",
            )
            if sample:
                tail_offset = bs.user_turn_tail_offset(
                    tokenizer, sample, use_chat_template=use_chat_template
                )
        sensor_build = bs.compile_span_sensor(
            sensor.name,
            active_train,
            sensor.active_labels,
            sensor_cache,
            span_maps,
            closed_label=sensor.closed_label,
            calibration_neutrals=full_spec.neutrals.calibration,
            heldout_neutrals=full_spec.neutrals.eval,
            span_mode=sensor.span_mode,
            steps=sensor_steps,
            seed=0,
            contextual_tail_offset=tail_offset,
            contextual_k=sensor.contextual_k,
            calibration_strategy=sensor.calibration_strategy,
            target_fpr=sensor.target_fpr,
            safety_margin=sensor.safety_margin,
            in_domain_negatives=sensor.in_domain_negatives,
            sensor_slot_index=slot_idx,
        )
        # Score the actual 50/500 neutral sets through the sensor read path.
        # Legacy modes keep the historical empty-span zero gate; contextual
        # modes evaluate the full prompt context for every neutral prompt.
        cal_scores: list[float] = []
        held_scores: list[float] = []
        neutral_false = 0
        for texts, scores in (
            (calibration_texts, cal_scores),
            (heldout_texts, held_scores),
        ):
            for text in texts:
                feature = sensor_cache[text].float()
                read = sensor_build.read(feature, [])
                scores.append(float(read["score"]))
                neutral_false += int(bool(read["fired"]))
        sensor_build.calibration = {
            **dict(sensor_build.calibration),
            "cal_n": len(calibration_texts),
            "heldout_n": len(heldout_texts),
            "cal_false_fires": sum(
                1 for s in cal_scores if s > sensor_build.threshold
            ),
            "heldout_false_fires": sum(
                1 for s in held_scores if s > sensor_build.threshold
            ),
            "neutral_false_fires": neutral_false,
        }
        sensor_build.metrics["heldout_accuracy"] = (
            bs.evaluate_sensor_examples(
                sensor_build, active_heldout, sensor_cache, span_maps
            )["accuracy"] if active_heldout else 0.0
        )
        cal_warning = _zero_calibration_warning(sensor.name, sensor_build.calibration)
        if cal_warning is not None:
            if cal_warning not in full_spec.warnings:
                full_spec.warnings.append(cal_warning)
            warnings.warn(cal_warning, UserWarning, stacklevel=2)
        sensor_path = out_dir / "sensors" / f"{sensor.name}.pt"
        sensor_path.parent.mkdir(parents=True, exist_ok=True)
        sensor_build.save(sensor_path)
        sensors_out[sensor.name] = sensor_build
        sensor_reports[sensor.name] = {
            "threshold": float(sensor_build.threshold),
            "calibration": dict(sensor_build.calibration),
            "metrics": dict(sensor_build.metrics),
            "active_labels": list(sensor_build.active_labels),
            "closed_label": sensor_build.closed_label,
            "span_mode": sensor.span_mode,
            "contextual_k": sensor.contextual_k,
            "calibration_strategy": sensor.calibration_strategy,
            "target_fpr": sensor.target_fpr,
            "safety_margin": sensor.safety_margin,
            "in_domain_negatives_n": len(sensor.in_domain_negatives),
            "sensor_slot_index": slot_idx,
            "cal_max_zero_warning": cal_warning is not None,
            "artifact": f"sensors/{sensor.name}.pt",
        }

    writer_reports: dict[str, Any] = {}
    trained_cartridges: list[Any] = []
    neutral_writer_false = 0
    for writer in full_spec.writers:
        pairs = [
            (ex.text, " " + ex.target)
            for ex in writer.train_examples
        ]
        gate_prompts = [
            ex.text[ex.spans[0][0]:ex.spans[0][1]] if ex.spans else ex.text
            for ex in writer.train_examples
        ]
        module_id = writer.name if "." in writer.name else f"org.onb.{writer.name}"
        cart = bs.train_cartridge(
            runtime,
            module_id=module_id,
            dataset=pairs,
            rank=rank,
            steps=writer.steps,
            batch_size=writer.batch_size,
            verbose=False,
            key_prefixes=("",),
            key_prompts=gate_prompts,
            neutral_texts=calibration_texts[:12],
            seed=0,
            prefixes=("",) if use_chat_template else None,
        )
        gate_cal = bs.harden_writer_gate(
            runtime, cart, module_id, gate_prompts,
            calibration_texts, heldout_texts,
            cache=s_read_cache, use_chat_template=use_chat_template,
        )
        neutral_writer_false += int(gate_cal.get("cal_false_fires", 0))
        neutral_writer_false += int(gate_cal.get("heldout_false_fires", 0))
        writer_dir = out_dir / "writers" / writer.name
        writer_dir.mkdir(parents=True, exist_ok=True)
        from onb.cartridge import save_nmod
        save_nmod(cart, str(writer_dir))
        trained_cartridges.append(cart)
        writer_reports[writer.name] = {
            "steps": int(writer.steps),
            "batch_size": writer.batch_size,
            "sim_threshold": float(cart.manifest.get("sim_threshold", 0.0)),
            "gate_calibration": dict(gate_cal),
            "artifact": f"writers/{writer.name}",
            "training_examples": len(pairs),
        }

    for cart in trained_cartridges:
        mount = getattr(runtime, "mount", None)
        if callable(mount):
            mount(cart)

    neutral_false_fires = neutral_writer_false + sum(
        int(r["calibration"].get("neutral_false_fires", 0) or 0)
        for r in sensor_reports.values()
    )

    # Stage 3 gate: measured MountedPPL drift must be exactly 0.0%.
    bare_ppl = float(measure_ppl(runtime, "off"))
    mounted_ppl = float(measure_ppl(runtime, "eval"))
    drift_pct = abs(mounted_ppl - bare_ppl) / max(bare_ppl, 1e-12) * 100.0
    report = {
        "schema": "onb.forge.report.v1",
        "status": "passed",
        "dry_run": False,
        "mock_compile": False,
        "name": full_spec.name,
        "base_model": full_spec.base_model,
        "chat_template": full_spec.chat_template,
        "resolved_chat_template": bool(use_chat_template),
        "device": str(device),
        "sensors": sensor_reports,
        "writers": writer_reports,
        "neutral_false_fires": int(neutral_false_fires),
        "mounted_ppl": {
            "bare_ppl": bare_ppl,
            "mounted_ppl": mounted_ppl,
            "drift_pct": drift_pct,
        },
        "neutral_counts": {
            "calibration": len(calibration_texts),
            "heldout": len(heldout_texts),
        },
        "h_pre_slot0_cache_prompts": len(prefix_cache),
        "teacher_expanded": bool(teacher_expanded),
        "warnings": list(full_spec.warnings),
    }
    if neutral_false_fires > 0:
        report["status"] = "failed"
        report["failure"] = f"neutral_false_fires={neutral_false_fires}"
        raise ForgeBuildError(
            f"forge build failed: neutral_false_fires={neutral_false_fires} (must be 0)"
        )
    if drift_pct > 0.0:
        report["status"] = "failed"
        report["failure"] = f"MountedPPL_drift={drift_pct}"
        raise ForgeBuildError(
            f"forge build failed: MountedPPL_drift={drift_pct:.8f}% (must be 0.0%)"
        )

    # Save host profile after successful gates (Stage 2 load/save contract).
    from onb.subspaces import HostProfile

    if isinstance(profile_obj, HostProfile) or hasattr(profile_obj, "slots"):
        try:
            cpu_profile = copy.deepcopy(profile_obj)
        except Exception:
            cpu_profile = profile_obj
        if hasattr(cpu_profile, "to"):
            cpu_profile = cpu_profile.to("cpu")
        torch.save(cpu_profile, out_dir / "host_profile.pt")
    else:
        torch.save(copy.deepcopy(profile_obj), out_dir / "host_profile.pt")
    report["host_profile"] = "host_profile.pt"
    return report


def _synthetic_dry_run_report(spec: ForgeSpec, out_dir: Path) -> dict[str, Any]:
    """Create a tiny loadable mock bundle directory for offline dry-run tests."""
    from onb.cartridge import Cartridge, save_nmod
    from onb.sensors import PrefillSensor
    from onb.subspaces import HostProfile, SlotBasis

    full_spec = replace(spec, neutrals=_expand_neutrals(spec))
    active_chat = full_spec.chat_template != "false"
    k_bus, k_kernel = 8, 4
    torch.manual_seed(0)
    profile = HostProfile(
        model_name=full_spec.base_model,
        d_model=8,
        num_layers=2,
        k_kernel=k_kernel,
        k_bus=k_bus,
        slot_layers=[1],
        slots={
            0: SlotBasis(
                layer_idx=1,
                Q_kernel=torch.eye(8, k_kernel),
                Q_bus=torch.eye(k_bus),
                mu_bus=torch.zeros(k_bus),
                R_align=torch.eye(k_bus),
                sigma=1.0,
            )
        },
        reference_anchors={0: torch.zeros(k_bus)},
        alignment_cos={0: 1.0},
        canon_id="forge-dry-run",
    )
    torch.save(profile, out_dir / "host_profile.pt")

    sensor_reports: dict[str, Any] = {}
    for sensor in full_spec.sensors:
        from examples.cad_copilot import build_student as bs

        labels = list(sensor.active_labels)
        weight = torch.zeros(len(labels), k_bus)
        for i in range(len(labels)):
            weight[i, i % k_bus] = 1.0
        head = PrefillSensor(
            weight=weight,
            bias=torch.zeros(len(labels)),
            mu=torch.zeros(k_bus),
            sd=torch.ones(k_bus),
            keys=torch.zeros(1, k_bus),
            gate_threshold=0.5,
            labels=labels,
            slot=sensor.span_mode,
        )
        calibration = {
            "cal_max": 0.0,
            "cal_n": full_spec.neutrals.calibration_count,
            "heldout_n": full_spec.neutrals.eval_count,
            "cal_false_fires": 0,
            "heldout_false_fires": 0,
            "neutral_false_fires": 0,
        }
        if is_contextual_span_mode(sensor.span_mode):
            # Dry-run mock: contextual modes score real neutrals, so mirror a
            # non-degenerate calibration instead of the legacy zero gate.
            cal_max = 0.25
            task_min = 0.75
            if sensor.calibration_strategy == "quantile_fpr":
                threshold = (1.0 - min(sensor.target_fpr, 0.2)) * cal_max + sensor.safety_margin
            elif sensor.calibration_strategy in ("youden_j", "f1_balanced"):
                threshold = (cal_max + task_min) / 2.0
            else:
                threshold = (cal_max + task_min) / 2.0
            calibration.update({
                "cal_max": cal_max,
                "task_min": task_min,
                "task_max": 0.95,
                "midpoint": threshold,
                "feasible": True,
                "strategy": sensor.calibration_strategy,
                "calibration_strategy": sensor.calibration_strategy,
                "cal_p95": cal_max,
                "cal_p99": cal_max,
            })
        build = bs.SpanSensorBuild(
            name=sensor.name,
            contextual_k=sensor.contextual_k,
            active_labels=tuple(labels),
            closed_label=sensor.closed_label,
            span_mode=sensor.span_mode,
            key=torch.zeros(k_bus),
            head=head,
            threshold=float(calibration.get("midpoint", 0.5)),
            calibration=calibration,
            metrics={
                "heldout_accuracy": 1.0,
                "dry_run": True,
                "active_train_examples": len(sensor.train_examples),
                "in_domain_negatives_n": len(sensor.in_domain_negatives),
                "sensor_slot_index": int(sensor.sensor_slot_index),
            },
            sensor_slot_index=int(sensor.sensor_slot_index),
            in_domain_negatives_n=len(sensor.in_domain_negatives),
        )
        cal_warning = _zero_calibration_warning(sensor.name, calibration)
        if cal_warning is not None:
            if cal_warning not in full_spec.warnings:
                full_spec.warnings.append(cal_warning)
            warnings.warn(cal_warning, UserWarning, stacklevel=2)
        path = out_dir / "sensors" / f"{sensor.name}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        build.save(path)
        sensor_reports[sensor.name] = {
            "threshold": float(build.threshold),
            "calibration": dict(build.calibration),
            "metrics": dict(build.metrics),
            "active_labels": labels,
            "closed_label": sensor.closed_label,
            "span_mode": sensor.span_mode,
            "contextual_k": sensor.contextual_k,
            "calibration_strategy": sensor.calibration_strategy,
            "target_fpr": sensor.target_fpr,
            "safety_margin": sensor.safety_margin,
            "in_domain_negatives_n": len(sensor.in_domain_negatives),
            "sensor_slot_index": int(sensor.sensor_slot_index),
            "cal_max_zero_warning": cal_warning is not None,
            "artifact": f"sensors/{sensor.name}.pt",
        }

    writer_reports: dict[str, Any] = {}
    for writer in full_spec.writers:
        module_id = writer.name if "." in writer.name else f"org.onb.{writer.name}"
        cart = Cartridge.create(
            module_id=module_id, k_bus=k_bus, rank=2, n_slots=1,
        )
        cart.manifest.update({
            "sim_threshold": 0.5,
            "cad_gate_calibration": {
                "cal_max": 0.0, "task_min": 1.0, "midpoint": 0.5,
                "feasible": True, "cal_false_fires": 0, "heldout_false_fires": 0,
                "cal_n": full_spec.neutrals.calibration_count,
                "heldout_n": full_spec.neutrals.eval_count,
            },
            "forge_dry_run": True,
        })
        out_writer = out_dir / "writers" / writer.name
        out_writer.mkdir(parents=True, exist_ok=True)
        save_nmod(cart, str(out_writer))
        writer_reports[writer.name] = {
            "steps": int(writer.steps),
            "sim_threshold": 0.5,
            "gate_calibration": dict(cart.manifest["cad_gate_calibration"]),
            "artifact": f"writers/{writer.name}",
            "training_examples": len(writer.train_examples),
        }

    return {
        "schema": "onb.forge.report.v1",
        "status": "passed",
        "dry_run": True,
        "mock_compile": True,
        "name": full_spec.name,
        "base_model": full_spec.base_model,
        "chat_template": full_spec.chat_template,
        "resolved_chat_template": bool(active_chat),
        "device": "cpu",
        "sensors": sensor_reports,
        "writers": writer_reports,
        "neutral_false_fires": 0,
        "mounted_ppl": {
            "bare_ppl": 0.0,
            "mounted_ppl": 0.0,
            "drift_pct": 0.0,
        },
        "neutral_counts": {
            "calibration": full_spec.neutrals.calibration_count,
            "heldout": full_spec.neutrals.eval_count,
        },
        "h_pre_slot0_cache_prompts": 0,
        "teacher_expanded": False,
        "warnings": list(full_spec.warnings),
        "host_profile": "host_profile.pt",
    }


def _model_card(spec: ForgeSpec, report: Mapping[str, Any]) -> str:
    tags = [
        "open-neural-bus", "onb", "cartridge", "compiled",
    ]
    lines = [
        "---",
        "license: apache-2.0",
        f"base_model: {spec.base_model}",
        "library_name: open-neural-bus",
        "tags:",
        *[f"- {tag}" for tag in tags],
        "---",
        "",
        f"# {spec.name}",
        "",
        "Compiled by one-command `onb forge` from a validated YAML spec.",
        "",
        "## Bundle Contents",
        "",
        "- `bundle_manifest.json` — relative-path artifact manifest",
        "- `host_profile.pt` — host-specific ONB canonical bus profile",
        "- `sensors/` — phrase-span sensor artifacts",
        "- `writers/` — single-active writer cartridges (`.nmod` layout)",
        "- `eval/forge_report.json` — validation and calibration report",
        "",
        "## Guardrails",
        "",
        f"- Chat template mode: `{spec.chat_template}` "
        f"(resolved={report.get('resolved_chat_template')})",
        f"- Neutral false fires: `{report.get('neutral_false_fires', 0)}`",
        f"- MountedPPL drift: `{report.get('mounted_ppl', {}).get('drift_pct', 0.0):.4f}%`",
        f"- Calibration neutrals: `{spec.neutrals.calibration_count}`, "
        f"held-out neutrals: `{spec.neutrals.eval_count}`",
        "",
        "No activation caches (`h_pre_slot0`) or credentials are packaged.",
        "",
        "## Controller",
        "",
        f"- Priority: `{', '.join(spec.controller.priority) or 'default'}`",
        f"- Phase schedule: `{list(spec.controller.phase_schedule)}`",
        f"- Symbolic hook: `{spec.controller.symbolic_hook}`",
        "",
        "## License",
        "",
        "Apache-2.0. See the [open-neural-bus repository]"
        "(https://github.com/jrvrc/open-neural-bus).",
        "",
    ]
    if report.get("dry_run"):
        lines += [
            "> Dry-run/mock artifacts are marked in `bundle_manifest.json` and are for",
            "> offline validation/testing only; recompile without `--dry-run` for serving.",
            "",
        ]
    return "\n".join(lines)


def _bundle_manifest(spec: ForgeSpec, report: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema": "onb.forge.bundle.v1",
        "name": spec.name,
        "base_model": spec.base_model,
        "chat_template": spec.chat_template,
        "dry_run": bool(report.get("dry_run", False)),
        "files": {
            "readme": "README.md",
            "host_profile": "host_profile.pt",
            "sensors": {
                name: f"sensors/{name}.pt" for name in sorted(report.get("sensors", {}))
            },
            "writers": {
                name: f"writers/{name}" for name in sorted(report.get("writers", {}))
            },
            "report": "eval/forge_report.json",
        },
        "controller": spec.controller.to_dict(),
    }


def _assert_relative_only(value: Any, *, context: str = "bundle") -> None:
    if isinstance(value, str):
        if (value.startswith(("/", "\\", "~/", "~\\"))
                or re.match(r"^[A-Za-z]:[\\/]", value)):
            raise ForgeBuildError(f"{context}: absolute path leaked into bundle metadata: {value!r}")
        if re.search(r"(^|[\\/])\.\.([\\/]|$)", value):
            raise ForgeBuildError(f"{context}: parent traversal path in bundle metadata: {value!r}")
        if re.search(
            r"(?<![A-Za-z0-9])(?:hf_[A-Za-z0-9]{8,}|sk-[A-Za-z0-9_-]{8,}"
            r"|ghp_[A-Za-z0-9]{8,}|github_pat_[A-Za-z0-9_]{8,})(?![A-Za-z0-9])",
            value,
        ):
            raise ForgeBuildError(f"{context}: possible secret leaked into bundle metadata")
        return
    if isinstance(value, Mapping):
        for k, v in value.items():
            _assert_relative_only(k, context=context)
            _assert_relative_only(v, context=context)
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            _assert_relative_only(item, context=context)


def _write_bundle_metadata(out_dir: Path, spec: ForgeSpec, report: dict[str, Any]) -> None:
    (out_dir / "eval").mkdir(parents=True, exist_ok=True)
    report["files"] = {
        "readme": "README.md",
        "manifest": "bundle_manifest.json",
        "host_profile": "host_profile.pt",
        "sensors_dir": "sensors",
        "writers_dir": "writers",
        "report": "eval/forge_report.json",
    }
    report["relative_paths_only"] = True
    _assert_relative_only(report, context="forge_report.json")
    manifest = _bundle_manifest(spec, report)
    _assert_relative_only(manifest, context="bundle_manifest.json")
    (out_dir / "README.md").write_text(_model_card(spec, report), encoding="utf-8")
    (out_dir / "bundle_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (out_dir / "eval" / "forge_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _replace_directory(staging: Path, final: Path) -> None:
    final_parent = final.parent
    final_parent.mkdir(parents=True, exist_ok=True)
    if final.exists():
        if final.is_dir():
            shutil.rmtree(final)
        else:
            final.unlink()
    shutil.move(str(staging), str(final))


def forge(
    spec_or_path: ForgeSpec | str | Path | Mapping[str, Any],
    out_dir: Optional[str | Path] = None,
    *,
    dry_run: bool = False,
    teacher: Optional[str] = None,
    teacher_client: Optional[Callable[[str, Mapping[str, Any], Mapping[str, str]], Any]] = None,
    teacher_model: str = "teacher",
    teacher_count: int = 45,
    model: Optional[str] = None,
    profile: Optional[str | Path] = None,
    device: str = "cpu",
    rank: int = 32,
    sensor_steps: int = 300,
    runtime: Any = None,
    tokenizer: Any = None,
    host: Any = None,
) -> dict[str, Any]:
    """Compile a ``ForgeSpec`` into a clean HF-ready bundle directory."""
    if isinstance(spec_or_path, ForgeSpec):
        spec = validate_spec(spec_or_path)
    elif isinstance(spec_or_path, Mapping):
        spec = parse_spec(spec_or_path)
    else:
        spec = load_spec(spec_or_path)

    teacher_expanded = False
    if teacher:
        spec = expand_with_teacher(
            spec, teacher, client=teacher_client, model=teacher_model,
            count=teacher_count,
        )
        teacher_expanded = True
    elif teacher is not None:
        raise ForgeSpecError("teacher URL must be non-empty when --teacher is set")

    spec = validate_spec(
        replace(spec, neutrals=_expand_neutrals(spec)), warn=False
    )
    final_out = Path(out_dir or Path("dist") / spec.name)
    final_out_parent = final_out.parent
    final_out_parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{spec.name}.forge.", dir=final_out_parent))
    try:
        if dry_run:
            report = _synthetic_dry_run_report(spec, staging)
            report["teacher_expanded"] = teacher_expanded
        else:
            report = _compile_bundle_actual(
                spec,
                staging,
                model=model,
                profile=profile,
                device=device,
                rank=rank,
                sensor_steps=sensor_steps,
                runtime_override=runtime,
                tokenizer_override=tokenizer,
                host_override=host,
                teacher_expanded=teacher_expanded,
            )
        _write_bundle_metadata(staging, spec, report)
        # Explicitly verify no activation cache files leaked into the bundle.
        leaked = [
            str(path.relative_to(staging))
            for path in staging.rglob("*")
            if path.is_file() and "h_pre_slot0" in path.name
        ]
        if leaked:
            raise ForgeBuildError(f"activation cache leaked into bundle: {leaked}")
        result = dict(report)
        result["out_dir"] = str(final_out)
        _replace_directory(staging, final_out)
        return result
    except Exception:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        raise


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="onb forge",
        description="Compile an ONB cartridge bundle from a validated YAML spec.",
    )
    parser.add_argument("spec", help="Path to forge YAML spec")
    parser.add_argument("--out", default=None, help="Output bundle directory (default dist/<name>)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Validate and build a tiny offline mock bundle")
    parser.add_argument("--teacher", default=None, metavar="URL",
                        help="Optional OpenAI-compatible teacher URL for paraphrase expansion")
    parser.add_argument("--no-teacher", action="store_true",
                        help="Disable teacher expansion (default; offline deterministic build)")
    parser.add_argument("--model", default=None, help="Host model override")
    parser.add_argument("--profile", default=None, help="Existing host_profile.pt or profile dir")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--sensor-steps", type=int, default=300)
    parser.add_argument("--teacher-model", default="teacher")
    parser.add_argument("--teacher-count", type=int, default=45)
    args = parser.parse_args(argv)
    if args.teacher and args.no_teacher:
        parser.error("--teacher and --no-teacher are mutually exclusive")
    try:
        report = forge(
            args.spec,
            args.out,
            dry_run=args.dry_run,
            teacher=None if args.no_teacher else args.teacher,
            teacher_model=args.teacher_model,
            teacher_count=args.teacher_count,
            model=args.model,
            profile=args.profile,
            device=args.device,
            rank=args.rank,
            sensor_steps=args.sensor_steps,
        )
    except ForgeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({
        "status": report.get("status"),
        "name": report.get("name"),
        "dry_run": report.get("dry_run"),
        "out_dir": report.get("out_dir"),
        "neutral_false_fires": report.get("neutral_false_fires"),
        "mounted_ppl": report.get("mounted_ppl"),
        "warnings": report.get("warnings", []),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
