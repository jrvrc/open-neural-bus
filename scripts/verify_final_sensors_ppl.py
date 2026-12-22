#!/usr/bin/env python3
"""Idle PPL drift verification for final devops v2 + compass candidate sensors."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from examples.cad_copilot import build_student as bs  # noqa: E402
from onb.anchors import PPL_EVAL_TEXTS  # noqa: E402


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
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--tools-intent", type=Path, required=True)
    parser.add_argument("--tools-safety", type=Path, required=True)
    parser.add_argument("--compass", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    paths = {
        "tools_intent": args.tools_intent,
        "tools_safety": args.tools_safety,
        "compass_intent": args.compass,
    }
    tokenizer, model = bs.load_host(args.model, args.device, torch.float32)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    loaded = {name: bs.SpanSensorBuild.load(path) for name, path in paths.items()}
    ppl_bare, losses_bare = idle_ppl(model, tokenizer, args.device)
    # Re-load sensors explicitly during the mounted measurement.
    mounted = {name: bs.SpanSensorBuild.load(path) for name, path in paths.items()}
    ppl_mounted, losses_mounted = idle_ppl(model, tokenizer, args.device)
    max_loss_diff = max(abs(a - b) for a, b in zip(losses_bare, losses_mounted))
    drift_pct = abs(ppl_mounted - ppl_bare) / ppl_bare * 100.0

    def _summary(sensor: bs.SpanSensorBuild) -> dict[str, Any]:
        cal = sensor.calibration
        return {
            "span_mode": sensor.span_mode,
            "gate_mode": getattr(sensor, "gate_mode", "cosine"),
            "threshold": float(sensor.threshold),
            "active_labels": list(sensor.active_labels),
            "closed_label": sensor.closed_label,
            "sensor_slot_index": int(getattr(sensor, "sensor_slot_index", 0)),
            "in_domain_negatives_n": int(getattr(sensor, "in_domain_negatives_n", 0)),
            "cal_max": float(cal.get("cal_max", 0.0)),
            "cal_p99": float(cal.get("cal_p99", 0.0)),
            "cal_std": float(cal.get("cal_std", 0.0)),
            "safety_margin_mode": cal.get("safety_margin_mode"),
            "safety_margin": cal.get("safety_margin"),
            "safety_margin_value": cal.get("safety_margin_value"),
        }

    result = {
        "schema": "onb.final_candidates.ppl_verify.v1",
        "model": args.model,
        "device": args.device,
        "sensors": {
            name: {
                **_summary(mounted[name]),
                "path": str(paths[name]),
            }
            for name in mounted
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
