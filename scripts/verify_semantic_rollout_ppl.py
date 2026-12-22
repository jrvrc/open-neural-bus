#!/usr/bin/env python3
"""Idle PPL drift verification with all 10 candidate v2 sensors + 14 writers mounted."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from onb import ONBRuntime  # noqa: E402
from onb.anchors import PPL_EVAL_TEXTS  # noqa: E402
from onb.cartridge import load_nmod  # noqa: E402
from examples.cad_copilot import build_student as bs  # noqa: E402

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
BUNDLE_SENSORS = {
    "devops_tools": ("tools_intent", "tools_safety"),
    "capability_router": ("capability_gap_intent", "capability_domain"),
    "cad_copilot": ("cad_intent", "cad_safety"),
    "robotics_copilot": ("robot_intent", "robot_safety"),
    "graph2ros_copilot": ("ros2_graph_intent", "ros2_graph_safety"),
}
EXPECTED_WRITERS = 14


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.no_grad()
def idle_ppl(model: Any, tokenizer: Any, device: str) -> tuple[float, list[float]]:
    model.eval()
    losses: list[float] = []
    for text in PPL_EVAL_TEXTS:
        enc = tokenizer(text, return_tensors="pt").to(device)
        loss = model(**enc, labels=enc.input_ids).loss.item()
        losses.append(float(loss))
    return math.exp(sum(losses) / len(losses)), losses


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--bundles-root", type=Path, required=True)
    parser.add_argument("--profile", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    bundles_root = args.bundles_root
    profile_path = args.profile or (bundles_root / "host_profile.pt")
    profile = torch.load(str(profile_path), map_location="cpu", weights_only=False)
    tokenizer, model = bs.load_host(args.model, args.device, torch.float32)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    runtime = ONBRuntime(
        model, tokenizer, profile, device=args.device,
        prompt_formatter=lambda text: bs.render_chat_prompt(
            tokenizer, text, use_chat_template=True
        ),
    )
    sensors: dict[str, Any] = {}
    sensor_meta: dict[str, Any] = {}
    for bundle_key, sensor_names in BUNDLE_SENSORS.items():
        for name in sensor_names:
            path = bundles_root / bundle_key / "sensors" / f"{name}.pt"
            sensor = bs.SpanSensorBuild.load(path)
            sensors[name] = sensor
            sensor_meta[name] = {
                "bundle": bundle_key,
                "span_mode": sensor.span_mode,
                "gate_mode": sensor.gate_mode,
                "active_labels": list(sensor.active_labels),
                "closed_label": sensor.closed_label,
                "threshold": float(sensor.threshold),
                "cal_max": float(sensor.calibration.get("cal_max", 0.0)),
                "sensor_slot_index": int(sensor.sensor_slot_index),
                "contextual_tail_offset": int(sensor.contextual_tail_offset),
                "in_domain_negatives_n": int(sensor.in_domain_negatives_n),
                "sha256": _sha256(path),
            }
    if len(sensors) != 10:
        raise RuntimeError(f"expected 10 sensors, loaded {len(sensors)}")

    writer_ids: dict[str, str] = {}
    for bundle_key in BUNDLE_SENSORS:
        writer_root = bundles_root / bundle_key / "writers"
        for writer_dir in sorted(p for p in writer_root.iterdir() if p.is_dir()):
            cart = load_nmod(str(writer_dir), device=args.device)
            if cart.module_id in writer_ids:
                raise RuntimeError(f"duplicate writer module_id {cart.module_id}")
            runtime.mount(cart)
            writer_ids[cart.module_id] = str(writer_dir.relative_to(bundles_root))
    if len(writer_ids) != EXPECTED_WRITERS:
        raise RuntimeError(
            f"expected {EXPECTED_WRITERS} writers, mounted {len(writer_ids)}"
        )
    if len(runtime.cartridges) != EXPECTED_WRITERS:
        raise RuntimeError(
            f"runtime mounted {len(runtime.cartridges)} cartridges != {EXPECTED_WRITERS}"
        )

    runtime.mode = "off"
    ppl_bare, losses_bare = idle_ppl(model, tokenizer, args.device)
    runtime.mode = "eval"
    ppl_mounted, losses_mounted = idle_ppl(model, tokenizer, args.device)
    max_loss_diff = max(abs(a - b) for a, b in zip(losses_bare, losses_mounted))
    drift_pct = abs(ppl_mounted - ppl_bare) / ppl_bare * 100.0

    result = {
        "schema": "onb.semantic_rollout.ppl_verify.v1",
        "model": args.model,
        "device": args.device,
        "mounted_sensors_n": len(sensors),
        "mounted_writers_n": len(writer_ids),
        "mounted_sensor_names": sorted(sensors),
        "mounted_writer_ids": sorted(writer_ids),
        "writer_ids": writer_ids,
        "sensor_meta": sensor_meta,
        "profile": {
            "path": str(profile_path),
            "sha256": _sha256(profile_path),
            "model_name": getattr(profile, "model_name", None),
            "slot_layers": list(getattr(profile, "slot_layers", [])),
        },
        "idle_ppl": {
            "bare_ppl": ppl_bare,
            "mounted_ppl": ppl_mounted,
            "drift_pct": drift_pct,
            "max_loss_diff": max_loss_diff,
            "bare_losses": losses_bare,
            "mounted_losses": losses_mounted,
            "bare_equals_mounted": ppl_bare == ppl_mounted,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    if drift_pct != 0.0 or max_loss_diff != 0.0 or ppl_bare != ppl_mounted:
        raise RuntimeError(
            f"idle PPL drift not zero: bare={ppl_bare} mounted={ppl_mounted} "
            f"max_loss_diff={max_loss_diff}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
