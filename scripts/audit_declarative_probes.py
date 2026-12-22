#!/usr/bin/env python3
"""Score all 10 semantic sensors on the fresh declarative/no-? probe set.

Audit-only: probes never enter training/calibration/validation splits.  Loads a
feature cache and a directory of bundle sensor artifacts, prints per-sensor FP
counts over all 50 probes and per-domain breakdown, plus optional live-smoke
diagnostic scores.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from examples.cad_copilot import build_student as bs  # noqa: E402
from examples.semantic_rollout import declarative_probes  # noqa: E402
from examples.semantic_rollout import data as rollout_data  # noqa: E402

BUNDLE_SENSORS = {
    "devops_tools": ("tools_intent", "tools_safety"),
    "capability_router": ("capability_gap_intent", "capability_domain"),
    "cad_copilot": ("cad_intent", "cad_safety"),
    "robotics_copilot": ("robot_intent", "robot_safety"),
    "graph2ros_copilot": ("ros2_graph_intent", "ros2_graph_safety"),
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--bundles-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    payload = torch.load(str(args.features), map_location="cpu", weights_only=False)
    features = {k: v.float() for k, v in payload["features"].items()}
    probes = declarative_probes.all_probe_prompts()
    probe_domain = {
        p: domain for domain, ps in declarative_probes.PROBE_PROMPTS_BY_DOMAIN.items()
        for p in ps
    }
    diagnostics = list(declarative_probes.SMOKE_DIAGNOSTIC_PROMPTS)
    missing = [p for p in probes + diagnostics if p not in features]
    if missing:
        raise RuntimeError(f"missing probe features: {missing[:3]}")
    results: dict[str, Any] = {
        "schema": "onb.semantic_rollout.declarative_probe_audit.v1",
        "features": str(args.features),
        "bundles_root": str(args.bundles_root),
        "probe_count": len(probes),
        "probe_domains": list(declarative_probes.PROBE_DOMAINS),
        "sensors": {},
        "diagnostic_smoke": {},
    }
    print(f"probes={len(probes)} domains={len(declarative_probes.PROBE_DOMAINS)}")
    print(
        "sensor | FP/50 | FPR | own-domain FP/10 | by-domain FP "
        "(cad/devops/robot/graph/router) | thr"
    )
    for bundle_key, sensor_names in BUNDLE_SENSORS.items():
        for name in sensor_names:
            path = args.bundles_root / bundle_key / "sensors" / f"{name}.pt"
            sensor = bs.SpanSensorBuild.load(path)
            per_prompt = {}
            fired_count = 0
            by_domain = {d: {"fired": 0, "n": 0, "max_score": 0.0} for d in declarative_probes.PROBE_DOMAINS}
            for p in probes:
                read = sensor.read(features[p], [])
                d = probe_domain[p]
                fired = bool(read["fired"])
                fired_count += int(fired)
                by_domain[d]["fired"] += int(fired)
                by_domain[d]["n"] += 1
                by_domain[d]["max_score"] = max(
                    by_domain[d]["max_score"], float(read["score"])
                )
                per_prompt[p] = {
                    "domain": d,
                    "fired": fired,
                    "score": float(read["score"]),
                    "label": str(read["label"]),
                    "confidence": float(read.get("confidence", 0.0)),
                }
            own_domain = bundle_key
            own_fp = by_domain[own_domain]["fired"]
            rec = {
                "threshold": float(sensor.threshold),
                "fired_fp": fired_count,
                "n": len(probes),
                "fpr": fired_count / len(probes),
                "own_domain_fp": own_fp,
                "own_domain_n": by_domain[own_domain]["n"],
                "own_domain_fpr": own_fp / max(1, by_domain[own_domain]["n"]),
                "by_domain": by_domain,
                "false_positives": [
                    {"prompt": p, **info}
                    for p, info in per_prompt.items() if info["fired"]
                ],
                "per_prompt": per_prompt,
            }
            results["sensors"][name] = rec
            if name not in results["diagnostic_smoke"]:
                results["diagnostic_smoke"][name] = {}
            for p in diagnostics:
                read = sensor.read(features[p], [])
                results["diagnostic_smoke"][name][p] = {
                    "fired": bool(read["fired"]),
                    "score": float(read["score"]),
                    "label": str(read["label"]),
                    "confidence": float(read.get("confidence", 0.0)),
                }
            dom_fp = "/".join(str(by_domain[d]["fired"]) for d in declarative_probes.PROBE_DOMAINS)
            print(
                f"{name:24s} | {fired_count:2d}/50 | {fired_count/len(probes):6.2%} | "
                f"{own_fp:2d}/10 | ({dom_fp}) | {float(sensor.threshold):.4f}"
            )
    print("\nLive smoke failure diagnostic sentences (not used for training):")
    for p in diagnostics:
        print(f"\n{p}")
        for name in results["sensors"]:
            d = results["diagnostic_smoke"][name][p]
            print(
                f"  {name:24s} fired={str(d['fired']):5s} score={d['score']:.4f} "
                f"label={d['label']} conf={d['confidence']:.4f}"
            )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
