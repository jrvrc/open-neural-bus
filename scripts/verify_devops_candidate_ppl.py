#!/usr/bin/env python3
"""Idle PPL drift verification for the saved devops_tools candidate sensors."""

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
    for txt in PPL_EVAL_TEXTS:
        enc = tokenizer(txt, return_tensors="pt").to(device)
        loss = model(**enc, labels=enc.input_ids).loss.item()
        losses.append(float(loss))
    return math.exp(sum(losses) / len(losses)), losses


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--sensor-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    tokenizer, model = bs.load_host(args.model, args.device, torch.float32)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    sensors = {
        name: bs.SpanSensorBuild.load(args.sensor_dir / f"{name}.pt")
        for name in ("tools_intent", "tools_safety")
    }
    ppl_bare, losses_bare = idle_ppl(model, tokenizer, args.device)
    # Re-load to be explicit that sensors are mounted during the mounted pass.
    mounted = {
        name: bs.SpanSensorBuild.load(args.sensor_dir / f"{name}.pt")
        for name in ("tools_intent", "tools_safety")
    }
    ppl_mounted, losses_mounted = idle_ppl(model, tokenizer, args.device)
    max_loss_diff = max(abs(a - b) for a, b in zip(losses_bare, losses_mounted))
    drift_pct = abs(ppl_mounted - ppl_bare) / ppl_bare * 100.0
    result = {
        "schema": "onb.devops_tools.candidate_ppl_verify.v1",
        "model": args.model,
        "device": args.device,
        "sensors": {
            name: {
                "span_mode": s.span_mode,
                "threshold": s.threshold,
                "sensor_slot_index": s.sensor_slot_index,
                "in_domain_negatives_n": s.in_domain_negatives_n,
                "cal_max": s.calibration.get("cal_max"),
                "cal_p99": s.calibration.get("cal_p99"),
            }
            for name, s in mounted.items()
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
    print(json.dumps(result["idle_ppl"], indent=2), flush=True)
    if drift_pct != 0.0 or max_loss_diff != 0.0 or ppl_bare != ppl_mounted:
        raise RuntimeError(
            f"idle PPL drift not zero: bare={ppl_bare} mounted={ppl_mounted} "
            f"max_loss_diff={max_loss_diff}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
