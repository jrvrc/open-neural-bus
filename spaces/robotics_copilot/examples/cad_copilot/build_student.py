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
from onb.sensors import PrefillSensor  # noqa: E402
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

    def pool(self, tokens: torch.Tensor, token_indices: Sequence[int]) -> torch.Tensor:
        """Pool only the mapped trigger tokens; empty spans return a zero vector."""
        if not token_indices:
            return torch.zeros(self.head.weight.shape[1], dtype=torch.float32)
        return contrast_span_pool(tokens[token_indices], self.key, self.span_mode).float()

    def score(self, tokens: torch.Tensor, token_indices: Sequence[int]) -> float:
        pooled = self.pool(tokens, token_indices)
        if not token_indices:
            return 0.0
        return float(torch.clamp(F.cosine_similarity(
            pooled.float().reshape(1, -1), self.key.float().reshape(1, -1)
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
) -> dict[str, torch.Tensor]:
    """Cache Slot-0 canonical bus activations (the S_read early-exit cache)."""
    cache: dict[str, torch.Tensor] = {}
    layer = runtime.profile.slots[0].layer_idx
    for prompt in dict.fromkeys(prompts):
        rendered = _format_runtime_prompt(runtime, prompt, use_chat_template)
        ids = runtime.tokenizer(rendered, return_tensors="pt").input_ids.to(runtime.device)
        out = runtime.model(input_ids=ids, output_hidden_states=True)
        cache[prompt] = runtime.encode_bus(
            out.hidden_states[layer + 1][0], 0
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
) -> torch.Tensor:
    tokens = features[span_map.text]
    if not span_map.token_indices:
        return torch.zeros(tokens.shape[-1], dtype=torch.float32)
    return contrast_span_pool(tokens[list(span_map.token_indices)], key, mode).float()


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
) -> SpanSensorBuild:
    """Fit a phrase-span readout over active classes and close NONE/CLEAN.

    ``features`` is an ``S_read`` cache keyed by full prompt text.  Only mapped
    trigger-token features contribute to the key and the readout.
    """
    active_examples = tuple(active_examples)
    if not active_examples:
        raise StudentBuildError(f"{name}: no active examples")
    for ex in active_examples:
        if ex.label not in labels:
            raise StudentBuildError(f"{name}: unexpected active label {ex.label}")
        if not spans[ex.example_id].token_indices:
            raise StudentBuildError(f"{name}: positive example {ex.example_id} has no tokens")

    pos_tokens = torch.cat([
        features[spans[ex.example_id].text][list(spans[ex.example_id].token_indices)]
        for ex in active_examples
    ], dim=0).float()
    key = F.normalize(pos_tokens.mean(0), dim=-1)

    lmap = {label: i for i, label in enumerate(labels)}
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

    def score_example(ex: Example) -> float:
        sp = spans[ex.example_id]
        if not sp.token_indices:
            return 0.0
        pooled = _pooled_for_example(features, sp, key, span_mode)
        return float(torch.clamp(F.cosine_similarity(
            pooled.reshape(1, -1), key.reshape(1, -1)
        ), min=0.0).item())

    task_scores = [score_example(ex) for ex in active_examples]
    cal_scores = [0.0 for _ in calibration_neutrals]
    held_scores = [0.0 for _ in heldout_neutrals]
    calibration = _midpoint_calibration(task_scores, cal_scores, held_scores)
    threshold = calibration["midpoint"]
    if threshold <= 0:
        # Keep neutral prompts closed when a malformed feature makes the midpoint
        # non-positive; report infeasibility rather than silently opening the gate.
        threshold = 1e-6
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
                 "active_train_accuracy": train_acc},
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
        ),
        "cad_safety": compile_span_sensor(
            "cad_safety", safety_train, SAFETY_ACTIVE, features, spans,
            closed_label="CLEAN",
            calibration_neutrals=bundle.calibration_neutrals,
            heldout_neutrals=bundle.heldout_neutrals,
            span_mode=span_mode, steps=steps,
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
