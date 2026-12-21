"""Student compilation and offline verification helpers for the Graph2ROS copilot.

The model-backed path mirrors the CAD/robotics/capability-router compilers:
cache the frozen host ``S_read`` bus once, map trigger spans through ChatML,
compile phrase-span sensors, train one independent writer cartridge per target,
and apply the 50/500 midpoint gate hardening.

The local CPU path provides a lightweight ChatML-aware tokenizer, deterministic
synthetic bus features, and a tiny LM so the entire sensor/PPL pipeline can be
exercised without downloading Qwen weights.  Reports always mark this surrogate
as ``offline_surrogate=True``.
"""

from __future__ import annotations

import json
import math
import sys
import zlib
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from onb.cartridge import save_nmod  # noqa: E402
from onb.chat import (  # noqa: E402
    char_spans_to_token_indices,
    make_prompt_formatter,
    render_chat_prompt,
    shift_char_spans,
)
from onb.eval import measure_ppl  # noqa: E402
from onb.trainer import train_cartridge  # noqa: E402
from examples.cad_copilot import build_student as cad_bs  # noqa: E402
from examples.capability_router.train.build_student import (  # noqa: E402
    OfflineChatTokenizer,
    OfflinePPLRuntime,
    StudentBuildError,
    load_host,
)

from ..dataset_gen import (  # noqa: E402
    INTENT_ACTIVE_TUPLE,
    SAFETY_ACTIVE,
    DatasetBundle,
    generate_dataset,
)
from ..onb_cartridge import sensors as gs  # noqa: E402
from ..onb_cartridge.constants import (  # noqa: E402
    EXECUTIVE,
    INTENT_ACTIVE,
    PLANNER,
    SECURITY,
    WRITER_IDS,
    WRITER_LABELS,
)

WRITER_MODULE_IDS = {v: k for k, v in WRITER_IDS.items()}
_ALL_ACTIVE_LABELS: tuple[str, ...] = (INTENT_ACTIVE,) + tuple(SAFETY_ACTIVE)


def _prototype_for_label(label: str, dim: int) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    idx = _ALL_ACTIVE_LABELS.index(label)
    vec[idx] = 1.0
    vec[(idx * 31 + 7) % dim] += 0.25
    return vec / max(1e-9, float(np.linalg.norm(vec)))


def synthetic_bus_features(
    bundle: DatasetBundle,
    tokenizer: Any,
    *,
    dim: int = 512,
    use_chat_template: bool = True,
) -> dict[str, torch.Tensor]:
    """Create deterministic token features whose trigger tokens carry class codes."""
    prototypes = {
        label: _prototype_for_label(label, dim) for label in _ALL_ACTIVE_LABELS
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
            shifted = (
                shift_char_spans(ex.text, rendered, ex.trigger_spans)
                if use_chat_template else list(ex.trigger_spans)
            )
            indices = char_spans_to_token_indices(shifted, offsets)
            proto = prototypes[ex.label]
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
    sensors = gs.compile_dataset_sensors(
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
        sensors["ros2_graph_intent"], bundle.intent_heldout, features, intent_spans
    )
    safety_metrics = cad_bs.evaluate_sensor_examples(
        sensors["ros2_graph_safety"], bundle.safety_heldout, features, safety_spans
    )
    neutral_false = {"calibration": 0, "heldout": 0}
    for split_key, neutral_examples in (
        ("calibration", bundle.calibration_neutrals),
        ("heldout", bundle.heldout_neutrals),
    ):
        for ex in neutral_examples:
            for sensor in sensors.values():
                if sensor.read(features[ex.text].float(), [])["fired"]:
                    neutral_false[split_key] += 1
                    break
    neutral_false["total"] = neutral_false["calibration"] + neutral_false["heldout"]
    return {
        "sensors": sensors,
        "features": features,
        "tokenizer": tokenizer,
        "metrics": {
            "ros2_graph_intent": intent_metrics,
            "ros2_graph_safety": safety_metrics,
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
    if isinstance(rt, OfflinePPLRuntime):
        tokenizer = rt.tokenizer
        losses = []
        for text in texts or (
            "The quick brown fox jumps over the lazy dog.",
            "Explain how a database index accelerates lookups.",
            "A balanced diet includes fruits, vegetables, and grains.",
            "Public libraries connect neighborhoods with shared knowledge.",
        ):
            enc = tokenizer(text, return_tensors="pt")
            loss = rt.model(input_ids=enc.input_ids, labels=enc.input_ids).loss
            losses.append(float(loss.item()))
        bare = math.exp(sum(losses) / len(losses))
        mounted = bare  # no copilot writer fires on idle prose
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
    pairs_by_label = writer_training_pairs(bundle)
    for label in WRITER_LABELS:
        pairs = pairs_by_label[label]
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
    out_dir: str | Path = "examples/graph2ros_copilot/student",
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
    sensors = gs.compile_dataset_sensors(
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
    parser.add_argument("--out", default="examples/graph2ros_copilot/student")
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
