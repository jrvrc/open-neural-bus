"""Fast planner-only Modal T4 iteration for the Graph2ROS copilot writer.

Trains ONLY ``org.onb.graph2ros.planner`` from the balanced planner corpus
using the exact forge training target format, then evaluates raw greedy
generation on the frozen 31-item holdout and the fresh 20-item unseen-synonym
stress set.  Sensors and the security/executive writers are untouched.

Example:
    modal run scripts/modal_graph2ros_planner_eval.py \
        --steps 450 --batch-size 44 --lr 0.003 \
        --local-report /tmp/opencode/planner_eval_1.json
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import modal

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.modal_graph2ros_verify import (  # noqa: E402
    EXISTING_PROFILE,
    MODEL,
    OUT_ROOT,
    _HF_VOLUME,
    _IMAGE,
    _OUT_VOLUME,
)

app = modal.App("onb-graph2ros-planner-eval")
PLANNER_OUT = Path("/out/graph2ros_verify/planner_eval")


def _classify_failure(raw: str, reason: str, legacy_json: bool) -> str:
    from examples.graph2ros_copilot.engine import spec as spec_mod
    from examples.graph2ros_copilot.onb_cartridge import validator as validator_mod

    stripped = raw.strip().casefold()
    if not legacy_json:
        if stripped in validator_mod.PLANNER_COMPACT_TOKEN_TO_KEYS:
            return "other_wrong_op"
        try:
            payload = json.loads(raw)
        except Exception:  # noqa: BLE001
            return "verb_copy" if stripped.isalpha() else "schema_error"
        if isinstance(payload, dict) and "action" in payload:
            return "schema_error"
        return "verb_copy"
    try:
        payload = json.loads(raw)
    except Exception:  # noqa: BLE001
        return "schema_error"
    if not isinstance(payload, dict):
        return "schema_error"
    action = payload.get("action")
    if action == "patch_robot":
        pa = payload.get("patch_action")
        if pa is None:
            return "schema_error"
        if pa not in spec_mod.PATCH_ACTIONS:
            return "verb_copy"
        return "other_wrong_op"
    if action not in spec_mod.CANONICAL_ACTIONS:
        return "verb_copy"
    return "other_wrong_op"


def _eval_examples(
    runtime: Any,
    examples: Any,
    writer_id: str,
    *,
    legacy_json: bool = False,
) -> dict[str, Any]:
    from examples.graph2ros_copilot.onb_cartridge import validator as validator_mod
    from examples.graph2ros_copilot.tests.verify_bundle import (
        _generate_with_writer_local,
    )

    rows: list[dict[str, Any]] = []
    passed = 0
    for ex in examples:
        raw = _generate_with_writer_local(
            runtime,
            ex.text,
            writer_id,
            max_new_tokens=320 if legacy_json else 16,
            use_chat_template=True,
        )
        v = validator_mod.validate_planner_output(
            raw,
            prompt=ex.text,
            expected_action=ex.expected_action,
            expected_robot_name=ex.expected_robot_name,
        )
        if legacy_json:
            raw_exact = bool(v.ok)
        else:
            raw_exact = bool(
                validator_mod._strip_stop(raw).casefold()
                == validator_mod._strip_stop(ex.target).casefold()
            )
        row_ok = bool(v.ok and raw_exact)
        passed += int(row_ok)
        row: dict[str, Any] = {
            "id": ex.example_id,
            "ok": row_ok,
            "raw_exact": raw_exact,
            "reason": v.reason,
            "raw": raw[:600],
            "expected_target": ex.target,
            "expected_action": ex.expected_action,
            "expected_robot_name": ex.expected_robot_name,
            "prompt": ex.text,
        }
        if not row_ok:
            row["bucket"] = _classify_failure(raw, v.reason, legacy_json)
        rows.append(row)
    total = len(examples)
    rate = passed / max(1, total)
    return {
        "metric": "legacy_json_valid" if legacy_json else "raw_exact",
        "passed": passed,
        "total": total,
        "rate": rate,
        "rows": rows,
    }


@app.function(
    image=_IMAGE,
    gpu="T4",
    cpu=4,
    memory=12288,
    timeout=2400,
    volumes={
        "/root/.cache/huggingface": _HF_VOLUME,
        "/out": _OUT_VOLUME,
    },
)
def run_planner(
    configs: list[dict[str, Any]],
    baseline_bundle: str = "",
) -> dict[str, Any]:
    sys.path.insert(0, "/root/open-neural-bus")
    os.chdir("/root/open-neural-bus")
    phase_started = time.time()

    from huggingface_hub import snapshot_download

    snapshot_download(MODEL)
    try:
        _HF_VOLUME.commit()
    except Exception:
        pass

    import torch
    from onb import ONBRuntime
    from onb.cartridge import save_nmod
    from onb.chat import make_prompt_formatter
    from onb.trainer import train_cartridge
    from examples.graph2ros_copilot import dataset_gen as dg
    from examples.graph2ros_copilot.onb_cartridge.constants import (
        PLANNER,
        WRITER_IDS,
    )
    from examples.cad_copilot import build_student as cad_bs
    from onb import forge as fg

    bundle = dg.generate_dataset(validate=True)
    spec = fg.parse_spec(dg.to_forge_spec_dict(bundle))
    planner_spec = next(
        w for w in spec.writers if w.name == WRITER_IDS[PLANNER]
    )
    writer_id = WRITER_IDS[PLANNER]
    pairs = [(ex.text, " " + ex.target) for ex in planner_spec.train_examples]
    gate_prompts = [
        ex.text[ex.spans[0][0]:ex.spans[0][1]] if ex.spans else ex.text
        for ex in planner_spec.train_examples
    ]
    calibration_texts = [ex.text for ex in bundle.calibration_neutrals]
    heldout = [ex for ex in bundle.writers[PLANNER] if ex.split == "heldout"]
    stress = list(bundle.unseen_stress)

    tokenizer, host = cad_bs.load_host(MODEL, "cuda", torch.float16)
    profile_path = Path(EXISTING_PROFILE)
    if not profile_path.is_file():
        raise FileNotFoundError(profile_path)
    profile = torch.load(profile_path, map_location="cpu", weights_only=False)
    runtime = ONBRuntime(
        host,
        tokenizer,
        profile,
        device="cuda",
        prompt_formatter=make_prompt_formatter(tokenizer, use_chat_template=True),
    )
    runtime.mode = "off"
    load_elapsed = time.time() - phase_started

    baseline: dict[str, Any] | None = None
    if baseline_bundle:
        from onb.cartridge import load_nmod

        writer_path = Path(baseline_bundle) / "writers" / writer_id
        if not writer_path.exists():
            alt = Path(str(writer_path) + ".nmod")
            if alt.exists():
                writer_path = alt
        if writer_path.exists():
            baseline_started = time.time()
            base_cart = load_nmod(str(writer_path), device=runtime.device)
            runtime.mount(base_cart)
            runtime.sim_thresholds[writer_id] = float(
                base_cart.manifest.get("sim_threshold", 0.5)
            )
            base_held = _eval_examples(
                runtime, heldout, writer_id, legacy_json=True
            )
            base_stress = _eval_examples(
                runtime, stress, writer_id, legacy_json=True
            )
            baseline = {
                "bundle": baseline_bundle,
                "timing_sec": round(time.time() - baseline_started, 2),
                "heldout_legacy_json": base_held,
                "unseen_stress_legacy_json": base_stress,
            }
            runtime.unmount(writer_id)

    results: list[dict[str, Any]] = []
    for cfg in configs:
        steps = int(cfg.get("steps", 450))
        batch_size = int(cfg.get("batch_size", 44))
        lr = float(cfg.get("lr", 3e-3))
        tag = str(cfg.get("tag", f"steps{steps}_bs{batch_size}_lr{lr}"))
        if writer_id in runtime.cartridges:
            runtime.unmount(writer_id)
        runtime.mode = "off"
        runtime.write_latch = None
        runtime._forced_modules = set()
        runtime._force_from_pos = None

        train_started = time.time()
        cart = train_cartridge(
            runtime,
            module_id=writer_id,
            dataset=pairs,
            rank=32,
            steps=steps,
            batch_size=batch_size,
            lr=lr,
            verbose=False,
            key_prefixes=("",),
            key_prompts=gate_prompts,
            neutral_texts=calibration_texts[:12],
            seed=0,
            prefixes=("",),
        )
        train_elapsed = time.time() - train_started

        eval_started = time.time()
        runtime.mode = "off"
        runtime.train_module_id = None
        runtime.write_latch = None
        runtime.mount(cart)
        runtime.sim_thresholds[writer_id] = float(
            cart.manifest.get("sim_threshold", 0.5)
        )
        heldout_report = _eval_examples(runtime, heldout, writer_id)
        stress_report = _eval_examples(runtime, stress, writer_id)
        eval_elapsed = time.time() - eval_started

        artifact_path = PLANNER_OUT / f"{tag}.nmod"
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        save_nmod(cart, str(artifact_path))
        results.append({
            "tag": tag,
            "config": {
                "steps": steps,
                "batch_size": batch_size,
                "lr": lr,
                "rank": 32,
                "training_examples": len(pairs),
                "target_format": "compact_canonical_json",
            },
            "timing_sec": {
                "train": round(train_elapsed, 2),
                "eval": round(eval_elapsed, 2),
            },
            "heldout_raw_exact": {
                "passed": heldout_report["passed"],
                "total": heldout_report["total"],
                "rate": heldout_report["rate"],
            },
            "unseen_stress_raw_exact": {
                "passed": stress_report["passed"],
                "total": stress_report["total"],
                "rate": stress_report["rate"],
            },
            "heldout": heldout_report,
            "unseen_stress": stress_report,
            "artifact": str(artifact_path),
        })
        runtime.unmount(writer_id)

    try:
        _HF_VOLUME.commit()
    except Exception:
        pass
    try:
        _OUT_VOLUME.commit()
    except Exception:
        pass
    return {
        "model": MODEL,
        "load_sec": round(load_elapsed, 2),
        "elapsed_sec": round(time.time() - phase_started, 2),
        "baseline": baseline,
        "results": results,
    }


def _configs_from_env() -> list[dict[str, Any]]:
    raw = os.environ.get("ONB_PLANNER_CONFIGS_JSON")
    if raw:
        configs = json.loads(raw)
        if not isinstance(configs, list):
            raise SystemExit("ONB_PLANNER_CONFIGS_JSON must be a JSON list")
        return configs
    cfg: dict[str, Any] = {
        "steps": int(os.environ.get("ONB_PLANNER_STEPS", "450")),
        "batch_size": int(os.environ.get("ONB_PLANNER_BATCH_SIZE", "44")),
        "lr": float(os.environ.get("ONB_PLANNER_LR", "0.003")),
    }
    tag = os.environ.get("ONB_PLANNER_TAG")
    if tag:
        cfg["tag"] = tag
    return [cfg]


@app.local_entrypoint()
def main() -> None:
    configs = _configs_from_env()
    local_report = os.environ.get(
        "ONB_PLANNER_LOCAL_REPORT",
        "/tmp/opencode/graph2ros_planner_eval.json",
    )
    baseline_bundle = os.environ.get("ONB_PLANNER_BASELINE_BUNDLE", "")
    started = time.time()
    payload = run_planner.remote(configs, baseline_bundle)
    payload["local_elapsed_sec"] = round(time.time() - started, 1)
    local = Path(local_report)
    local.parent.mkdir(parents=True, exist_ok=True)
    local.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    summary = {
        "local_elapsed_sec": payload["local_elapsed_sec"],
        "elapsed_sec": payload["elapsed_sec"],
        "load_sec": payload["load_sec"],
        "local_report": str(local),
        "baseline": (
            {
                "timing_sec": payload["baseline"]["timing_sec"],
                "heldout_legacy_json": {
                    k: payload["baseline"]["heldout_legacy_json"][k]
                    for k in ("passed", "total", "rate")
                },
                "unseen_stress_legacy_json": {
                    k: payload["baseline"]["unseen_stress_legacy_json"][k]
                    for k in ("passed", "total", "rate")
                },
            }
            if payload.get("baseline")
            else None
        ),
        "results": [
            {
                "tag": r["tag"],
                "timing_sec": r["timing_sec"],
                "heldout_raw_exact": r["heldout_raw_exact"],
                "unseen_stress_raw_exact": r["unseen_stress_raw_exact"],
            }
            for r in payload["results"]
        ],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
