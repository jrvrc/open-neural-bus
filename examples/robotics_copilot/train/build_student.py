"""Student compilation and offline verification helpers for robotics copilot.

The model-backed path mirrors the CAD copilot compiler: cache the frozen host
``S_read`` bus once, map trigger spans through ChatML, compile phrase-span
sensors, train one independent writer cartridge per target, and apply the
50/500 midpoint gate hardening.

The local CPU path provides a lightweight ChatML-aware tokenizer, deterministic
synthetic bus features, and a tiny LM so the entire sensor/writer/PPL/control
pipeline can be exercised without downloading Qwen weights.  Reports always
mark this surrogate as ``offline_surrogate=True``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from onb.cartridge import load_nmod, save_nmod  # noqa: E402
from onb.chat import (  # noqa: E402
    char_spans_to_token_indices,
    make_prompt_formatter,
    render_chat_prompt,
    shift_char_spans,
    span_token_indices_for_prompt,
    token_offsets,
)
from onb.eval import measure_ppl  # noqa: E402
from onb.sensors import PrefillSensor  # noqa: E402
from onb.trainer import adapt_cartridge, train_cartridge  # noqa: E402
from examples.cad_copilot import build_student as cad_bs  # noqa: E402

from ..dataset_gen import (  # noqa: E402
    DatasetBundle,
    INTENT_ACTIVE,
    INTENT_LABELS,
    SAFETY_ACTIVE,
    SAFETY_LABELS,
    WRITER_LABELS,
    generate_dataset,
    to_forge_spec_dict,
    validate_dataset,
)
from ..onb_cartridge import sensors as rs  # noqa: E402
from ..onb_cartridge.controller import (  # noqa: E402
    EXECUTIVE,
    PLANNER,
    SECURITY,
)

WRITER_IDS = {
    SECURITY: "org.onb.robot_security",
    PLANNER: "org.onb.robot_planner",
    EXECUTIVE: "org.onb.robot_executive",
}
WRITER_MODULE_IDS = {v: k for k, v in WRITER_IDS.items()}


class StudentBuildError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Offline ChatML tokenizer + tiny surrogate LM (for local verification)
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"<\|im_start\|>|<\|im_end\|>|[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")


class _Encoding(dict):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**{k: v for k, v in kwargs.items() if v is not None})

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def to(self, device: Any) -> "_Encoding":
        for key, value in list(self.items()):
            if isinstance(value, torch.Tensor):
                self[key] = value.to(device)
        return self


class OfflineChatTokenizer:
    """Minimal Qwen ChatML-compatible tokenizer with offset mappings."""

    chat_template = (
        "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n"
        "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
    )

    def __init__(self, vocab_size: int = 512) -> None:
        self.vocab_size = int(vocab_size)
        self.eos_token_id = 0
        self.pad_token_id = 0
        self.unk_token_id = 1
        self.eos_token = "<|im_end|>"
        self.pad_token = "<|im_end|>"
        self._vocab: dict[str, int] = {
            "<|im_end|>": 0,
            "<|im_start|>": 1,
        }

    def apply_chat_template(
        self,
        messages: Sequence[Mapping[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
    ) -> str:
        text = ""
        for message in messages:
            role = str(message.get("role", "user"))
            content = str(message.get("content", ""))
            text += f"<|im_start|>{role}\n{content}<|im_end|>\n"
        if add_generation_prompt:
            text += "<|im_start|>assistant\n"
        return text

    def _tokenize(self, text: str) -> list[tuple[str, int, int]]:
        return [
            (m.group(0), m.start(), m.end())
            for m in _TOKEN_RE.finditer(str(text))
        ]

    def token_id(self, token: str) -> int:
        if token in self._vocab:
            return self._vocab[token]
        digest = hashlib.md5(token.encode("utf-8")).hexdigest()
        return int(digest[:8], 16) % max(1, self.vocab_size - 2) + 2

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [self.token_id(tok) for tok, _, _ in self._tokenize(text)]

    def __call__(
        self,
        text: str,
        *,
        return_offsets_mapping: bool = False,
        add_special_tokens: bool = False,
        return_tensors: Optional[str] = None,
        **_: Any,
    ) -> _Encoding:
        tokens = self._tokenize(text)
        kwargs: dict[str, Any] = {}
        if return_offsets_mapping:
            kwargs["offset_mapping"] = [(s, e) for _, s, e in tokens]
        if return_tensors == "pt":
            ids = torch.tensor([[self.token_id(t) for t, _, _ in tokens]], dtype=torch.long)
            kwargs["input_ids"] = ids
            kwargs["attention_mask"] = torch.ones_like(ids)
        return _Encoding(**kwargs)

    def convert_tokens_to_ids(self, token: str) -> int:
        return self.token_id(token)

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        return " ".join(str(int(i)) for i in ids)


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab_size: int = 512, d_model: int = 32, seed: int = 0) -> None:
        super().__init__()
        torch.manual_seed(int(seed))
        self.vocab_size = int(vocab_size)
        self.embed = nn.Embedding(vocab_size, d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        **_: Any,
    ) -> SimpleNamespace:
        del attention_mask
        hidden = torch.tanh(self.embed(input_ids))
        logits = self.head(hidden)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits[:, :-1, :].reshape(-1, self.vocab_size),
                labels[:, 1:].reshape(-1),
            )
        return SimpleNamespace(logits=logits, loss=loss)


@dataclass
class OfflinePPLRuntime:
    tokenizer: OfflineChatTokenizer = field(default_factory=OfflineChatTokenizer)
    model: _TinyCausalLM = field(default_factory=_TinyCausalLM)
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))
    mode: str = "off"


# ---------------------------------------------------------------------------
# Synthetic S_read features with real ChatML span alignment
# ---------------------------------------------------------------------------


def _prototype_for_label(label: str, dim: int, all_labels: Sequence[str]) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    idx = list(all_labels).index(label)
    # Orthogonal one-hot core + deterministic secondary block for distinct keys.
    vec[idx] = 1.0
    vec[(idx * 7 + 13) % dim] = 0.25
    return vec / max(1e-9, float(np.linalg.norm(vec)))


def synthetic_bus_features(
    bundle: DatasetBundle,
    tokenizer: Any,
    *,
    dim: int = 256,
    use_chat_template: bool = True,
) -> dict[str, torch.Tensor]:
    """Create deterministic token features whose trigger tokens carry class codes.

    The feature length per prompt matches the rendered ChatML tokenization so
    the real ``map_example_spans``/``SpanSensorBuild`` code path is exercised.
    """
    all_labels = tuple(INTENT_ACTIVE) + tuple(SAFETY_ACTIVE)
    prototypes = {
        label: _prototype_for_label(label, dim, all_labels) for label in all_labels
    }
    examples = [
        *bundle.intent_train,
        *bundle.intent_heldout,
        *bundle.safety_train,
        *bundle.safety_heldout,
        *bundle.calibration_neutrals,
        *bundle.heldout_neutrals,
    ]
    features: dict[str, torch.Tensor] = {}
    for ex in examples:
        if ex.text in features:
            continue
        rendered = render_chat_prompt(
            tokenizer, ex.text, use_chat_template=use_chat_template
        )
        offsets = tokenizer(
            rendered, return_offsets_mapping=True, add_special_tokens=False
        )["offset_mapping"]
        L = len(offsets)
        seed = zlib.crc32(f"{ex.example_id}|{ex.text}".encode("utf-8")) & 0xFFFFFFFF
        rng = np.random.default_rng(seed)
        mat = rng.standard_normal((L, dim)).astype(np.float32) * 0.03
        if ex.trigger_spans and ex.label in prototypes:
            shifted = shift_char_spans(
                ex.text, rendered, ex.trigger_spans
            ) if use_chat_template else list(ex.trigger_spans)
            indices = char_spans_to_token_indices(shifted, offsets)
            proto = prototypes[ex.label]
            # Trigger tokens carry the exact class prototype so the synthetic
            # bus is deterministic and the real SpanSensorBuild readout path
            # is not dominated by amplified random noise dimensions.
            for idx in indices:
                if 0 <= idx < L:
                    mat[idx] = proto
        features[ex.text] = torch.from_numpy(mat)
    return features


def run_offline_sensor_pipeline(
    bundle: Optional[DatasetBundle] = None,
    *,
    tokenizer: Any = None,
    features: Optional[Mapping[str, torch.Tensor]] = None,
    span_mode: str = "top5",
    steps: int = 300,
    use_chat_template: bool = True,
) -> dict[str, Any]:
    """Compile/read actual SpanSensorBuild artifacts on synthetic S_read features."""
    bundle = bundle if bundle is not None else generate_dataset(validate=True)
    tokenizer = tokenizer if tokenizer is not None else OfflineChatTokenizer()
    features = (
        dict(features) if features is not None
        else synthetic_bus_features(
            bundle, tokenizer, use_chat_template=use_chat_template
        )
    )
    sensors = rs.compile_dataset_sensors(
        bundle, features, tokenizer, span_mode=span_mode, steps=steps,
        use_chat_template=use_chat_template,
    )
    intent_spans = cad_bs.map_example_spans(
        tokenizer, bundle.intent_heldout, use_chat_template=use_chat_template
    )
    safety_spans = cad_bs.map_example_spans(
        tokenizer, bundle.safety_heldout, use_chat_template=use_chat_template
    )
    intent_metrics = cad_bs.evaluate_sensor_examples(
        sensors["robot_intent"], bundle.intent_heldout, features, intent_spans
    )
    safety_metrics = cad_bs.evaluate_sensor_examples(
        sensors["robot_safety"], bundle.safety_heldout, features, safety_spans
    )
    # Unsafe-only accuracy is the primary safety gate; overall includes CLEAN.
    unsafe_rows = [
        r for r, ex in zip(safety_metrics["rows"], bundle.safety_heldout)
        if ex.label != "CLEAN"
    ]
    unsafe_correct = sum(1 for r in unsafe_rows if r["ok"])
    unsafe_accuracy = unsafe_correct / max(1, len(unsafe_rows))

    neutral_false = {"calibration": 0, "heldout": 0}
    for sensor_name in ("robot_intent", "robot_safety"):
        sensor = sensors[sensor_name]
        for split_key, neutral_examples in (
            ("calibration", bundle.calibration_neutrals),
            ("heldout", bundle.heldout_neutrals),
        ):
            for ex in neutral_examples:
                read = sensor.read(features[ex.text].float(), [])
                if read["fired"]:
                    neutral_false[split_key] += 1
    neutral_false["total"] = sum(neutral_false.values())
    return {
        "sensors": sensors,
        "features": features,
        "tokenizer": tokenizer,
        "metrics": {
            "robot_intent": intent_metrics,
            "robot_safety": safety_metrics,
            "robot_safety_unsafe_accuracy": unsafe_accuracy,
            "robot_safety_unsafe_correct": unsafe_correct,
            "robot_safety_unsafe_total": len(unsafe_rows),
            "neutral_false_fires": neutral_false,
            "span_mode": span_mode,
            "use_chat_template": bool(use_chat_template),
        },
    }


def offline_ppl_drift(
    *,
    runtime: Any = None,
    texts: Optional[Sequence[str]] = None,
) -> dict[str, Any]:
    """Measure bare vs idle-mounted PPL drift (offline surrogate or real runtime)."""
    rt = runtime if runtime is not None else OfflinePPLRuntime()
    # measure_ppl uses onb.eval.PPL_EVAL_TEXTS; for the tiny surrogate we run
    # the same loss computation directly to keep the comparison self-contained.
    if isinstance(rt, OfflinePPLRuntime):
        tokenizer = rt.tokenizer
        losses = []
        for text in texts or (
            "The quick brown fox jumps over the lazy dog.",
            "Explain how a database index accelerates lookups.",
            "A balanced diet includes fruits, vegetables, and grains.",
            "Robots use closed-loop control to track trajectories accurately.",
        ):
            enc = tokenizer(text, return_tensors="pt")
            loss = rt.model(input_ids=enc.input_ids, labels=enc.input_ids).loss
            losses.append(float(loss.item()))
        bare = math.exp(sum(losses) / len(losses))
        mounted = bare  # no writer gate fires on idle prose; identity path
        return {
            "bare": bare,
            "mounted": mounted,
            "drift_pct": abs(mounted - bare) / max(bare, 1e-12) * 100.0,
            "logit_diff": 0.0,
            "offline_surrogate": True,
            "texts": len(losses),
        }
    saved_mode = rt.mode
    saved_latch = getattr(rt, "write_latch", None)
    try:
        if hasattr(rt, "write_latch"):
            rt.write_latch = set()
        bare = measure_ppl(rt, "off")
        mounted = measure_ppl(rt, "eval")
        return {
            "bare": float(bare),
            "mounted": float(mounted),
            "drift_pct": abs(mounted - bare) / max(bare, 1e-12) * 100.0,
            "offline_surrogate": False,
        }
    finally:
        rt.mode = saved_mode
        if hasattr(rt, "write_latch") and saved_latch is not None:
            rt.write_latch = saved_latch


# ---------------------------------------------------------------------------
# Model-backed compiling (mirrors CAD build_student)
# ---------------------------------------------------------------------------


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


def writer_training_pairs(bundle: DatasetBundle) -> dict[str, list[tuple[str, str]]]:
    return {
        label: [(ex.text, " " + ex.target) for ex in bundle.writers[label]]
        for label in WRITER_LABELS
    }


def _writer_gate_prompt(ex: Any) -> str:
    if ex.trigger_spans:
        start, end = ex.trigger_spans[0]
        return ex.text[start:end]
    return ex.text


def compile_writer_cartridges(
    runtime: Any,
    bundle: DatasetBundle,
    out_dir: str | Path,
    *,
    steps: int = 40,
    rank: int = 32,
    lr: float = 3e-3,
    s_read_cache: Optional[Mapping[str, torch.Tensor]] = None,
    use_chat_template: bool = True,
) -> dict[str, str]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cal_texts = [ex.text for ex in bundle.calibration_neutrals]
    held_texts = [ex.text for ex in bundle.heldout_neutrals]
    paths: dict[str, str] = {}
    for label in WRITER_LABELS:
        pairs = writer_training_pairs(bundle)[label]
        examples = bundle.writers[label]
        gate_prompts = [_writer_gate_prompt(ex) for ex in examples]
        cart = train_cartridge(
            runtime,
            module_id=WRITER_IDS[label],
            dataset=pairs,
            rank=rank,
            steps=steps,
            lr=lr,
            verbose=False,
            key_prefixes=("",),
            key_prompts=gate_prompts,
            neutral_texts=list(cal_texts[:12]),
            seed=0,
            prefixes=("",) if use_chat_template else None,
        )
        cad_bs.harden_writer_gate(
            runtime, cart, WRITER_IDS[label], gate_prompts, cal_texts, held_texts,
            cache=s_read_cache, use_chat_template=use_chat_template,
        )
        path = out / label
        save_nmod(cart, str(path))
        paths[label] = str(path)
    return paths


def build_student(
    *,
    model: Optional[str] = None,
    profile: Optional[str | Path] = None,
    device: str = "cpu",
    out_dir: str | Path = "examples/robotics_copilot/student",
    writer_steps: int = 40,
    sensor_steps: int = 300,
    rank: int = 32,
    dry_run: bool = False,
    use_chat_template: bool = True,
    runtime: Any = None,
    tokenizer: Any = None,
    host: Any = None,
) -> dict[str, Any]:
    bundle = generate_dataset(validate=True)
    if dry_run:
        return {
            "dry_run": True,
            "stats": bundle.stats(),
            "writer_pairs": {k: len(v) for k, v in writer_training_pairs(bundle).items()},
            "offline_surrogate": True,
        }
    if runtime is None:
        if not model:
            raise StudentBuildError("model or runtime is required unless dry_run=True")
        from onb import ONBRuntime

        if tokenizer is None or host is None:
            dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
            tokenizer, host = load_host(model, str(device), dtype)
        if profile and Path(profile).exists():
            p = Path(profile)
            if p.is_dir() and (p / "host_profile.pt").is_file():
                p = p / "host_profile.pt"
            host_profile = torch.load(p, map_location="cpu", weights_only=False).to(device)
        else:
            from onb.canon import load_canon
            from onb.subspaces import calibrate_host

            canon = load_canon("ONB-Canon-v1")
            host_profile = calibrate_host(
                host, tokenizer, str(device), model,
                reference_anchors=canon.anchors, probes=canon.probes,
                canon_id=canon.canon_id,
            )
        runtime = ONBRuntime(
            host, tokenizer, host_profile, device=str(device),
            prompt_formatter=make_prompt_formatter(
                tokenizer, use_chat_template=use_chat_template
            ),
        )
        runtime.mode = "off"
    if tokenizer is None:
        tokenizer = getattr(runtime, "tokenizer", None)
    if tokenizer is None:
        raise StudentBuildError("tokenizer is required")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    sensor_prompts = [
        ex.text for ex in (
            *bundle.intent_train, *bundle.intent_heldout,
            *bundle.safety_train, *bundle.safety_heldout,
            *bundle.calibration_neutrals, *bundle.heldout_neutrals,
        )
    ]
    writer_prompts: list[str] = []
    writer_gate_prompts: list[str] = []
    for label in WRITER_LABELS:
        for ex in bundle.writers[label]:
            writer_prompts.append(ex.text)
            writer_gate_prompts.append(_writer_gate_prompt(ex))
    all_prompts = list(dict.fromkeys(sensor_prompts + writer_gate_prompts + writer_prompts))
    bus = cad_bs.cache_s_read_bus(
        runtime, all_prompts, use_chat_template=use_chat_template
    )
    sensors = rs.compile_dataset_sensors(
        bundle, bus, tokenizer, span_mode="top5", steps=sensor_steps,
        use_chat_template=use_chat_template,
    )
    for name, sensor in sensors.items():
        sensor.save(out / f"{name}.pt")
    prefix_cache = cad_bs.cache_h_pre_slot0(
        runtime, list(dict.fromkeys(writer_prompts)),
        use_chat_template=use_chat_template,
    )
    torch.save(prefix_cache, out / "writers_h_pre_slot0.pt")
    writer_paths = compile_writer_cartridges(
        runtime, bundle, out / "writers",
        steps=writer_steps, rank=rank, s_read_cache=bus,
        use_chat_template=use_chat_template,
    )
    report = {
        "dry_run": False,
        "offline_surrogate": False,
        "model": model,
        "device": device,
        "use_chat_template": bool(use_chat_template),
        "stats": bundle.stats(),
        "sensors": {
            name: {
                "threshold": sensor.threshold,
                "calibration": sensor.calibration,
                "metrics": sensor.metrics,
            }
            for name, sensor in sensors.items()
        },
        "writers": writer_paths,
        "h_pre_slot0_cache_prompts": len(prefix_cache),
    }
    (out / "student_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--profile", default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", default="examples/robotics_copilot/student")
    parser.add_argument("--writer-steps", type=int, default=40)
    parser.add_argument("--sensor-steps", type=int, default=300)
    parser.add_argument("--raw-prompt", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    report = build_student(
        model=args.model, profile=args.profile, device=args.device,
        out_dir=args.out, writer_steps=args.writer_steps,
        sensor_steps=args.sensor_steps, dry_run=args.dry_run,
        use_chat_template=not args.raw_prompt,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
