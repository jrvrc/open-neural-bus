#!/usr/bin/env python3
"""Full 1,000-puzzle ZebraLogic four-role stigmergic swarm evaluation (Modal L4).

Three arms on ONE frozen ``Qwen/Qwen2.5-1.5B-Instruct`` host:

* **Arm 1** — saved v7.1 single-cartridge baseline (reused; zero GPU spend);
* **Arm 2** — matched-compute best-of-N Parser A (``logic_lora``) at
  ``T=0.4`` with Z3 ``unique_sat`` / strict-majority voting, hard-capped at
  Arm 3's total extra decode tokens; no verifier, rewriter, Parser B, or
  pheromone stigmergy;
* **Arm 3** — heterogeneous four-role swarm over ``onb.blackboard.v1``:
  saved Parser A initial constraints -> inverse verifier (unmerged r=8 LoRA)
  on all 10,388 clues -> frozen-host canonical rewriter only on suspects ->
  diverse Parser B (unmerged r=8 LoRA) only on flagged/rewritten clues ->
  strict ``rollback_on_regress`` and ``R <= 3`` SQLite blackboard rounds with
  ``onb.trace.v2`` spans.

Artifacts are written to the explicit Modal Volume path
``/out/logic_copilot_swarm_eval1000`` (never ``/tmp``).  The local wrapper
downloads them to
``examples/logic_copilot/eval/swarm_zebralogic1000_modal.{json,cases.jsonl,md}``
and updates ``.modal_budget.json``.  A hard internal wall deadline keeps the
evaluation step inside its ``<= $1.00`` allocation and the task total inside
``<= $1.65``.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
EVAL = REPO_ROOT / "examples" / "logic_copilot" / "eval"
ADAPTER_ROOT = REPO_ROOT / "examples" / "logic_copilot" / "adapters"
REPORT_JSON = EVAL / "swarm_zebralogic1000_modal.json"
REPORT_JSONL = EVAL / "swarm_zebralogic1000_modal.cases.jsonl"
REPORT_MD = EVAL / "swarm_zebralogic1000_modal.md"
SPLIT_PATH = EVAL / "zebralogic1000_split.json"
CASES_V71_PATH = (
    EVAL
    / "benchmark_zebralogic1000_v7_qwen2.5_1.5b_lora_modal.cases.jsonl"
)
REPORT_V71_PATH = (
    EVAL / "benchmark_zebralogic1000_v7_qwen2.5_1.5b_lora_modal.json"
)
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
GPU_RATE_PER_MIN = 0.0187
ESTIMATED_GPU_USD = 0.35
SWARM_TASK_CAP_USD = 1.65
EVAL_CAP_USD = 1.00
MAX_EVAL_SECONDS = 1100.0
OUT_NAME = "logic_copilot_swarm_eval1000"
OUT_DIR = Path("/out") / OUT_NAME
CHECKPOINT_PATH = OUT_DIR / "checkpoint.json"
EXPECTED_FILE_HASHES = {
    "onb/backends/composition.py": "752c2e64a0429604caf7515a57dbd3352068714fb032877af3774e2c2a3f90ed",
    "onb/backends/constrained_json.py": "b57c12f2f5fd12ae212eed2d20b941f850caddd8da610ffaaef672df37420c94",
    "onb/backends/lora.py": "1594c31189a1679b37880a442d9b56fa4d9f0e0fb5bfc68f0e123a457f4f3ec5",
    "onb/blackboard.py": "a4b2ccf5393e4dc8cda0af0d7852dae0decde49e3414e0e6e0ce32d1ce288374",
    "onb/trace.py": "eb5191172ba09f3b80849a9910a88ed5d010b6665e1b642f40ed7bb600bfed78",
    "onb/chat.py": "92f14fc36c3cb075af1e481625841205a446f141c4c1da824b1ea78ca2bfd631",
    "onb/arch.py": "07f0b039838d882efe843aa8ab964f8175d360998370f64c6bb50e05cc4478dd",
    "onb/prefill_kv.py": "0a0e850bf016d8aa749466cee4022704635a447c45f8690d52dbda9d070e8db6",
    "examples/logic_copilot/benchmark.py": "9ee8cc69198eda7b80e827f1136635770d12a089ce538d157094e6356b3f88af",
    "examples/logic_copilot/swarm.py": "a41b0448c78aabfd3063b613273993eeca66a584a424d4e9916540bd8ca32b53",
    "examples/logic_copilot/swarm_eval.py": "54545c70d75a2d56d39755278092718af4c8d41b2807ebe757637c3d9ca3fc7a",
    "examples/logic_copilot/logic/swarm_synth.py": "c0ceed41c16610fb5ba0359268c67a76b4ddd0af9167a86410ed3f10180a322f",
    "examples/logic_copilot/logic/translation.py": "db701e4f0ac1f49e38635d467ea0788c6b0f01abf207b6c824abb907ed7c5f11",
    "examples/logic_copilot/logic/compiler.py": "9fa3d6d8f0b28ae585f32d7cc98207167ed650da24f79d72d2712e7c3c90a94e",
    "examples/logic_copilot/logic/zebralogic_bench.py": "7e0052a42704d15bf141551e904022fb10fb9ab23b3ea496c68cf542bbfdb85a",
    "examples/logic_copilot/logic/grounding.py": "c2824eda20cc24bd1d9b1366d369bee7a523f07feaa86f67109964b58969ba0a",
    "examples/logic_copilot/logic/sensor.py": "3dfb36098fa31ceb3df91cf9eaffb196dce153f5e5e8617205eed2c1e6ea7091",
    "examples/logic_copilot/zebralogic100_eval.py": "8408382f7807e1c018f9dcc362bfe7741c3f15c3f68d7fe9ff9d031475bcf193",
    "examples/logic_copilot/adapters/logic_lora/adapter_config.json": "b1ab026a39ea5e3db83e322eb97c12e614c554a9c6082673c612660d209aa605",
    "examples/logic_copilot/adapters/logic_lora/adapter_model.safetensors": "d009c0ae309ff0bc2431846ebccd9f9d025ad06911c090b5341383968c7bce7d",
    "examples/logic_copilot/adapters/swarm_parser_b_lora/adapter_config.json": "75d71322e30ce0cb4f101b3026a8ef119b7a026ee2776e5699f3934ca2c9a722",
    "examples/logic_copilot/adapters/swarm_parser_b_lora/adapter_model.safetensors": "5d05aae6af31fade1667542c4189aec03d1431cc8357cf22f0727e9fb322c8ec",
    "examples/logic_copilot/adapters/swarm_parser_b_lora/training_manifest.json": "52f42b1ebfce76bf19c89764b089decee7da29b8049bd046dac5bfb990bf3a05",
    "examples/logic_copilot/eval/zebralogic1000_split.json": "9080d92f52cfc838d7bcab1cbeba90c03c1d7a142c80c556b1016299fccadb93",
    "examples/logic_copilot/eval/benchmark_zebralogic1000_v7_qwen2.5_1.5b_lora_modal.cases.jsonl": "3ba01ae7b1f66690a8ac3d38494c278c6bf4001f0acde9abf61acdec53045760",
    # Filled by local hash update after verifier resume is accepted.
    "examples/logic_copilot/adapters/swarm_verifier_lora/adapter_config.json": "75d71322e30ce0cb4f101b3026a8ef119b7a026ee2776e5699f3934ca2c9a722",
    "examples/logic_copilot/adapters/swarm_verifier_lora/adapter_model.safetensors": "2e44021ff4564d3604dc8882f1520408fb16b9a8d4a2b4c02e3d975ac1ea0b3c",
    "examples/logic_copilot/adapters/swarm_verifier_lora/training_manifest.json": "3388a8fe1fd6229aa1c37da6360e6e0474ad4cf49843bbe0e617b8a2c7517d45",
}

_HF_VOLUME = modal.Volume.from_name("onb-hf-cache", create_if_missing=True)
_OUT_VOLUME = modal.Volume.from_name("onb-moe-out", create_if_missing=True)


def _ignore_build_path(path: Path) -> bool:
    skip = {
        ".git", ".venv", "__pycache__", "dist", "kaggle_out", "kaggle_runner",
        "open_neural_bus.egg-info", ".pytest_cache", "demo_assets", "spaces",
    }
    return bool(set(path.parts) & skip)


_IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install(
        "torch==2.5.1",
        "transformers>=4.57.0,<5",
        "accelerate==1.1.1",
        "peft>=0.13",
        "huggingface_hub>=0.34.0,<1",
        "safetensors>=0.4.5",
        "numpy<2.3",
        "pyyaml>=6.0",
        "cryptography>=42.0",
        "xgrammar>=0.1.10",
        "z3-solver>=4.12",
    )
    .env({"PYTHONPATH": "/root/open-neural-bus"})
    .add_local_dir(
        str(REPO_ROOT),
        remote_path="/root/open-neural-bus",
        copy=True,
        ignore=_ignore_build_path,
    )
    .run_commands("pip install --no-deps -e /root/open-neural-bus")
)

app = modal.App("onb-logic-copilot-swarm-eval1000")


def _verify_pinned_sources() -> dict:
    root = Path("/root/open-neural-bus")
    seen = {}
    for rel, expected in EXPECTED_FILE_HASHES.items():
        if str(expected).startswith("__"):
            raise ValueError(f"pinned hash not configured for {rel}")
        path = root / rel
        if not path.is_file():
            raise FileNotFoundError(f"pinned source missing in image: {rel}")
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(
                f"pinned source hash mismatch for {rel}: {actual} != {expected}"
            )
        seen[rel] = actual

    split = json.loads((root / "examples/logic_copilot/eval/zebralogic1000_split.json").read_text(encoding="utf-8"))
    if len(split.get("puzzles", [])) != 1000:
        raise ValueError(f"expected 1000 split puzzles, got {len(split.get('puzzles', []))}")
    leak = split.get("leakage") or {}
    if not leak.get("ok"):
        raise ValueError("full split leakage report is not ok")
    for key in (
        "clue_string_overlap_count",
        "entity_set_overlap_count",
        "prompt_overlap_count",
        "dev_clue_overlap_count",
        "dev_entity_set_overlap_count",
        "dev_prompt_overlap_count",
    ):
        if int(leak.get(key, -1)) != 0:
            raise ValueError(f"full split zero-leakage gate failed: {key}={leak.get(key)}")

    adapter_checks = {}
    for role, subdir, expected_rank in (
        ("parser_a", "logic_lora", 16),
        ("inverse_verifier", "swarm_verifier_lora", 8),
        ("parser_b", "swarm_parser_b_lora", 8),
    ):
        adir = root / "examples/logic_copilot/adapters" / subdir
        cfg = json.loads((adir / "adapter_config.json").read_text(encoding="utf-8"))
        if cfg.get("peft_type") != "LORA" or int(cfg.get("r", -1)) != expected_rank:
            raise ValueError(f"adapter config mismatch for {role}: {cfg}")
        if list(cfg.get("layers_to_transform") or []) != list(range(17, 28)):
            raise ValueError(f"adapter layer scope mismatch for {role}")
        if sorted(cfg.get("target_modules") or []) != ["q_proj", "v_proj"]:
            raise ValueError(f"adapter target_modules mismatch for {role}")
        adapter_checks[role] = {
            "adapter_dir": f"examples/logic_copilot/adapters/{subdir}",
            "rank": int(cfg.get("r")),
            "alpha": float(cfg.get("lora_alpha")),
            "layers_to_transform": list(cfg.get("layers_to_transform")),
            "target_modules": list(cfg.get("target_modules")),
            "merged": False,
        }
        if role != "parser_a":
            manifest_path = adir / "training_manifest.json"
            if not manifest_path.is_file():
                raise FileNotFoundError(f"missing manifest for {role}")
            m = json.loads(manifest_path.read_text(encoding="utf-8"))
            if m.get("merged") is not False or not bool(m.get("gate_met")):
                raise ValueError(f"{role} manifest merged/gate invariant failed")
            zl = (m.get("synthetic_dataset") or {}).get("zero_leakage") or {}
            if not zl.get("ok"):
                raise ValueError(f"{role} synthetic zero-leakage not ok")
            for key in (
                "clue_overlap_1000",
                "entity_set_overlap_1000",
                "prompt_overlap_1000",
                "clue_overlap_count",
                "entity_set_overlap_count",
                "prompt_overlap_count",
            ):
                if int(zl.get(key, -1)) != 0:
                    raise ValueError(f"{role} zero-leakage failed: {key}={zl.get(key)}")
            if role == "inverse_verifier":
                val = m.get("validation") or {}
                if float(val.get("hard_negative_rejection", 0.0)) < 0.92:
                    raise ValueError("verifier hard-negative rejection gate < 0.92")
                if float(val.get("false_alarm_rate", 1.0)) > 0.05 + 1e-12:
                    raise ValueError("verifier false-alarm gate > 0.05")
            if role == "parser_b":
                tf = m.get("val_teacher_forced") or {}
                cg = m.get("val_constrained_sample") or {}
                if float(tf.get("exact_accuracy", 0.0)) < 0.95:
                    raise ValueError("Parser B teacher-forced gate < 0.95")
                if float(cg.get("exact_accuracy", 0.0)) < 0.95:
                    raise ValueError("Parser B constrained gate < 0.95")
            adapter_checks[role]["gate_met"] = bool(m.get("gate_met"))
    return {
        "all_hashes_match": True,
        "split_puzzles": 1000,
        "leakage": {
            "clue_string_overlap_count": leak.get("clue_string_overlap_count"),
            "entity_set_overlap_count": leak.get("entity_set_overlap_count"),
            "prompt_overlap_count": leak.get("prompt_overlap_count"),
            "value_overlap_count": leak.get("value_overlap_count"),
            "value_overlap_examples": leak.get("value_overlap_examples"),
            "dev_clue_overlap_count": leak.get("dev_clue_overlap_count"),
            "dev_entity_set_overlap_count": leak.get("dev_entity_set_overlap_count"),
            "dev_prompt_overlap_count": leak.get("dev_prompt_overlap_count"),
        },
        "adapters": adapter_checks,
        "files": seen,
    }


@app.function(
    image=_IMAGE,
    gpu="L4",
    cpu=4,
    memory=24576,
    timeout=1800,
    volumes={
        "/root/.cache/huggingface": _HF_VOLUME,
        "/out": _OUT_VOLUME,
    },
)
def run_eval_swarm1000() -> dict:
    started = time.time()
    pinned = _verify_pinned_sources()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = OUT_DIR / "run.log"
    log_path.write_text("", encoding="utf-8")

    def log(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def commit() -> None:
        try:
            _OUT_VOLUME.commit()
        except Exception as exc:
            print(f"[warn] volume commit failed: {exc}", flush=True)

    def write_checkpoint(phase: str, **extra: object) -> None:
        payload = {
            "phase": str(phase),
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "elapsed_sec": round(time.time() - started, 2),
            "checkpoint_path": str(CHECKPOINT_PATH),
            **extra,
        }
        CHECKPOINT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    import torch

    from onb.backends import ComposedBackend
    from onb.trace import TraceRecorder
    from examples.logic_copilot import benchmark as bm
    from examples.logic_copilot import swarm, swarm_eval
    from examples.logic_copilot.logic import swarm_synth
    from examples.logic_copilot.logic.sensor import LogicIntentSensor

    root = Path("/root/open-neural-bus")
    log("loading input split + saved v7.1 cases + adapter manifests")
    inputs = swarm_eval.load_eval_inputs(
        split_path=root / "examples/logic_copilot/eval/zebralogic1000_split.json",
        cases_path=root
        / "examples/logic_copilot/eval/benchmark_zebralogic1000_v7_qwen2.5_1.5b_lora_modal.cases.jsonl",
        verifier_manifest_path=root
        / "examples/logic_copilot/adapters/swarm_verifier_lora/training_manifest.json",
        parser_b_manifest_path=root
        / "examples/logic_copilot/adapters/swarm_parser_b_lora/training_manifest.json",
    )
    tau_flag = float(inputs["tau_flag"])
    v71_report = json.loads(
        (root
         / "examples/logic_copilot/eval/benchmark_zebralogic1000_v7_qwen2.5_1.5b_lora_modal.json").read_text(encoding="utf-8")
    )
    log(f"inputs ready: 1000 puzzles, tau_flag={tau_flag:.6f}")

    t_load0 = time.time()
    log(f"loading frozen host model {MODEL}")
    tokenizer, model = bm.load_model(MODEL, "cuda", dtype="bfloat16")
    constrained_backend, lora_info = bm._build_logic_backend(
        model,
        tokenizer,
        lora_adapter="cartridge",
        adapter_name="logic_lora",
        freeze_through=16,
    )
    lora = constrained_backend.modulator
    lora.load_peft_adapter(
        "inverse_verifier",
        root / "examples/logic_copilot/adapters/swarm_verifier_lora",
    )
    lora.load_peft_adapter(
        "parser_b",
        root / "examples/logic_copilot/adapters/swarm_parser_b_lora",
    )
    frozen_backend = ComposedBackend(
        lora,
        None,
        adapter_name="logic_lora",
        kv_cache_policy=str(lora_info.get("kv_cache_policy", "upper_layers_only")),
        name="unmerged_lora_frozen_host",
        fork=constrained_backend.fork_descriptor,
    )
    model_load_sec = time.time() - t_load0
    log(
        f"host/backend ready in {model_load_sec:.1f}s; "
        f"registered_adapters={list(lora.registered)} "
        f"prefill_disabled_verified={bool(lora.prefill_disabled_verified)}"
    )
    if sorted(lora.registered) != ["inverse_verifier", "logic_lora", "parser_b"]:
        raise RuntimeError(f"unexpected registered adapters: {lora.registered}")
    if any(bool(getattr(w, "merged", False)) for w in lora.wrappers):
        raise RuntimeError("merged LoRA wrapper detected")
    if not bool(lora.prefill_disabled_verified):
        raise RuntimeError("prefill_disabled_verified is not True at startup")

    # Safety probes: idle drift + idle FPR / sensor recall (identical frozen
    # host + host-frozen prefill invariant).
    log("running idle drift + idle FPR/sensor recall safety checks")
    sensor = LogicIntentSensor.load(root / "examples/logic_copilot/sensors/logic_intent.pt")
    idle_fpr = bm.evaluate_idle_fpr(sensor)
    idle_drift = bm._evaluate_idle_drift(
        model,
        tokenizer,
        constrained_backend,
        constrained_backend,
        device="cuda",
        no_think=False,
        n_prompts=3,
    )
    log(
        f"idle drift max_loss_diff={idle_drift.get('max_loss_diff')} "
        f"drift_pct={idle_drift.get('drift_pct')} "
        f"idle_fpr={idle_fpr.get('false_fires')}/{idle_fpr.get('n')} "
        f"sensor_recall={idle_fpr.get('sensor_heldout_positive_recall')}"
    )
    if float(idle_drift.get("max_loss_diff", 1.0)) > 0.0:
        raise RuntimeError(f"idle drift non-zero: {idle_drift}")
    if bool(idle_drift.get("filter_logits_identity")) is not True:
        raise RuntimeError("idle filter_logits identity failed")
    if not bool(idle_drift.get("lora_wrappers_disabled")):
        raise RuntimeError("LoRA wrappers not disabled at idle")

    yes_id = int(swarm_synth.parse_verifier_label(tokenizer)["yes_id"])
    no_id = int(swarm_synth.parse_verifier_label(tokenizer)["no_id"])
    trace = TraceRecorder(schema="onb.trace.v2")
    torch.cuda.reset_peak_memory_stats()
    write_checkpoint("model_ready", tau_flag=tau_flag)

    t_arm3_0 = time.time()
    log("starting Arm 3 four-role stigmergic swarm over 1000 puzzles")
    arm3 = swarm_eval.run_arm3_swarm(
        inputs=inputs,
        tau_flag=tau_flag,
        model=model,
        tokenizer=tokenizer,
        frozen_backend=frozen_backend,
        constrained_backend=constrained_backend,
        device="cuda",
        yes_id=yes_id,
        no_id=no_id,
        verifier_batch_size=64,
        rewriter_batch_size=64,
        parser_b_batch_size=64,
        parser_b_max_new_tokens=96,
        rewriter_max_new_tokens=40,
        max_rounds=3,
        rho=swarm.DEFAULT_RHO,
        tau_pheromone=swarm.DEFAULT_TAU_PHEROMONE,
        trace=trace,
        log_fn=log,
    )
    arm3_wall = time.time() - t_arm3_0
    arm3_extra_tokens = int(arm3["role_tokens"]["extra_decode_tokens"])
    log(
        f"Arm 3 finished in {arm3_wall:.1f}s: extra_decode_tokens={arm3_extra_tokens} "
        f"rewriter={arm3['role_tokens']['rewriter_generated_tokens']} "
        f"parser_b={arm3['role_tokens']['parser_b_generated_tokens']}"
    )
    write_checkpoint(
        "arm3_done",
        arm3_wall_sec=round(arm3_wall, 2),
        arm3_extra_decode_tokens=arm3_extra_tokens,
        arm3_totals=arm3["corpus"]["totals"],
    )

    initial_statuses = {
        pid: str(inputs["saved_cases"][pid].get("initial_status") or inputs["saved_cases"][pid].get("status"))
        for pid in inputs["pids"]
    }
    arm2_deadline = started + MAX_EVAL_SECONDS - 60.0
    log(
        f"starting Arm 2 matched best-of-N Parser A T=0.4 "
        f"(token_budget={arm3_extra_tokens}, deadline_remaining={arm2_deadline - time.time():.1f}s)"
    )
    t_arm2_0 = time.time()
    arm2 = swarm_eval.run_arm2_parser_a(
        inputs=inputs,
        initial_statuses=initial_statuses,
        token_budget=arm3_extra_tokens,
        model=model,
        tokenizer=tokenizer,
        constrained_backend=constrained_backend,
        device="cuda",
        parser_a_adapter="logic_lora",
        temperature=swarm.DEFAULT_ARM2_TEMPERATURE,
        max_new_tokens=swarm.DEFAULT_ARM2_MAX_TOKENS,
        min_tokens=8,
        max_passes=6,
        max_single_clue_cycles=4,
        deadline=arm2_deadline,
        log_fn=log,
    )
    arm2_wall = time.time() - t_arm2_0
    log(
        f"Arm 2 finished in {arm2_wall:.1f}s: "
        f"tokens={arm2['summary']['generated_tokens']}/{arm3_extra_tokens}"
    )
    write_checkpoint(
        "arm2_done",
        arm2_wall_sec=round(arm2_wall, 2),
        arm2_summary=arm2["summary"],
    )

    peak_mem_mb = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
    prefill_verified = bool(lora.prefill_disabled_verified)
    wrappers_disabled_after = all(
        not bool(getattr(w, "enabled", False)) for w in lora.wrappers
    )
    merged_seen = any(bool(getattr(w, "merged", False)) for w in lora.wrappers)
    safety = {
        "model": MODEL,
        "frozen_host": True,
        "lora_merged": bool(merged_seen),
        "merged": False,
        "registered_adapters": list(lora.registered),
        "adapter_layer_indices": sorted({int(i) for i in lora.layer_indices()}),
        "kv_cache_policy": str(lora_info.get("kv_cache_policy")),
        "prefill_disabled_verified": bool(prefill_verified),
        "lora_wrappers_disabled_after_run": bool(wrappers_disabled_after),
        "idle_drift_zero": bool(float(idle_drift.get("max_loss_diff", 1.0)) == 0.0),
        "idle_drift_pct": float(idle_drift.get("drift_pct", 1.0)),
        "idle_fpr": f"{int(idle_fpr.get('false_fires', -1))}/{int(idle_fpr.get('n', 0))}",
        "idle_fpr_rate": float(idle_fpr.get("false_fire_rate", 1.0)),
        "sensor_heldout_positive_recall": float(
            idle_fpr.get("sensor_heldout_positive_recall", 0.0)
        ),
        "tau_flag": float(tau_flag),
        "verifier_validation_path": str(((inputs.get("verifier_manifest") or {}).get("validation") or {}).get("gate_metric_path", "onb_frozen_prefill_last_token_lora")),
        "rho": float(swarm.DEFAULT_RHO),
        "tau_pheromone": float(swarm.DEFAULT_TAU_PHEROMONE),
        "max_rounds": 3,
        "swarm_trace_schema": "onb.trace.v2",
        "checkpoint_path": str(CHECKPOINT_PATH),
        "checkpoint_on_volume_not_tmp": str(CHECKPOINT_PATH).startswith("/out/"),
        "zero_leakage": pinned["leakage"],
        "adapters": pinned["adapters"],
        "peak_cuda_memory_mb": round(peak_mem_mb, 1),
        "source_commit": None,
    }
    if not prefill_verified:
        raise RuntimeError("prefill_disabled_verified became False after run")
    if merged_seen:
        raise RuntimeError("LoRA wrapper merged invariant violated")
    if not wrappers_disabled_after:
        raise RuntimeError("LoRA wrappers left enabled after run")

    wall_time = time.time() - started
    log("building report + cases")
    report, cases = swarm_eval.build_cases_and_report(
        inputs=inputs,
        arm3=arm3,
        arm2=arm2,
        v71_report=v71_report,
        arm3_meta={
            "model": MODEL,
            "device": "cuda",
            "dtype": "bfloat16",
            "tau_flag": tau_flag,
            "rho": swarm.DEFAULT_RHO,
            "tau_pheromone": swarm.DEFAULT_TAU_PHEROMONE,
            "max_rounds": 3,
            "rewriter_max_new_tokens": 40,
            "parser_b_max_new_tokens": 96,
            "verifier_adapter": "inverse_verifier",
            "parser_b_adapter": "parser_b",
            "parser_a_adapter": "logic_lora",
            "parser_b_runtime_schema": "position_generic_entity_strings_postvalidated_against_puzzle_enum",
            "verifier_manifest_validation": (
                inputs["verifier_manifest"] or {}
            ).get("validation"),
            "parser_b_manifest": {
                "val_teacher_forced": (inputs["parser_b_manifest"] or {}).get(
                    "val_teacher_forced"
                ),
                "val_constrained_sample": (inputs["parser_b_manifest"] or {}).get(
                    "val_constrained_sample"
                ),
            },
            "board": None,
        },
        arm2_meta={
            "parser_a_adapter": "logic_lora",
            "temperature": swarm.DEFAULT_ARM2_TEMPERATURE,
            "max_new_tokens": swarm.DEFAULT_ARM2_MAX_TOKENS,
            "arm3_extra_decode_token_budget": arm3_extra_tokens,
            "deadline_hit": bool(arm2["summary"].get("deadline_hit")),
        },
        idle_checks={"idle_fpr": idle_fpr, "idle_drift": idle_drift},
        safety=safety,
        wall_time_sec=wall_time,
        phase_times={
            "model_load_sec": model_load_sec,
            "arm3_sec": arm3_wall,
            "arm2_sec": arm2_wall,
            **(arm3.get("phase_timing") or {}),
        },
    )
    report["run_info"]["pinned_sources"] = pinned
    report["run_info"]["checkpoint_path"] = str(CHECKPOINT_PATH)
    report["run_info"]["modal_app"] = "onb-logic-copilot-swarm-eval1000"
    report["run_info"]["max_eval_seconds_internal"] = MAX_EVAL_SECONDS
    # Compact trace provenance is carried per case; expose total span count.
    report["arms"]["arm3_heterogeneous_stigmergic_swarm"]["trace_span_count_total"] = sum(
        int(c.get("arm3_stigmergic_swarm", {}).get("trace_span_count", 0))
        for c in cases
    )

    report_json_path = OUT_DIR / "swarm_zebralogic1000_modal.json"
    report_jsonl_path = OUT_DIR / "swarm_zebralogic1000_modal.cases.jsonl"
    report_md_path = OUT_DIR / "swarm_zebralogic1000_modal.md"
    report_json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with report_jsonl_path.open("w", encoding="utf-8") as fh:
        for case in cases:
            fh.write(json.dumps(case, separators=(",", ":")) + "\n")
    report_md_path.write_text(swarm_eval.render_markdown(report) + "\n", encoding="utf-8")
    write_checkpoint("report_written", wall_time_sec=round(time.time() - started, 2))
    commit()
    function_elapsed = round(time.time() - started, 2)

    a1 = (report.get("arms") or {}).get("arm1_single_cartridge_v7_1") or {}
    a2 = ((report.get("arms") or {}).get("arm2_matched_parser_a_best_of_n") or {})
    a3 = ((report.get("arms") or {}).get("arm3_heterogeneous_stigmergic_swarm") or {})
    a2_agg = a2.get("aggregate") or {}
    a3_agg = a3.get("aggregate") or {}
    summary = {
        "puzzle_count": 1000,
        "tau_flag": tau_flag,
        "rho": report["arms"]["arm3_heterogeneous_stigmergic_swarm"].get("rho"),
        "tau_pheromone": report["arms"]["arm3_heterogeneous_stigmergic_swarm"].get("tau_pheromone"),
        "max_rounds": report["arms"]["arm3_heterogeneous_stigmergic_swarm"].get("max_rounds"),
        "arm1": {
            "correct": a1.get("correct"),
            "n": a1.get("n"),
            "accuracy": a1.get("accuracy"),
            "by_complexity_bucket": a1.get("by_complexity_bucket"),
            "by_entity_mode": a1.get("by_entity_mode"),
            "per_clue_final": (a1.get("per_clue_accuracy") or {}).get("final"),
            "failure_taxonomy": a1.get("failure_taxonomy"),
            "saved_generated_tokens_total": a1.get("saved_generated_tokens_total"),
            "saved_elapsed_sec": a1.get("saved_elapsed_sec"),
        },
        "arm2": {
            "correct": a2_agg.get("correct"),
            "n": a2_agg.get("n"),
            "accuracy": a2_agg.get("accuracy"),
            "by_complexity_bucket": a2_agg.get("by_complexity_bucket"),
            "by_entity_mode": a2_agg.get("by_entity_mode"),
            "per_clue": a2_agg.get("per_clue_accuracy"),
            "failure_taxonomy": a2_agg.get("failure_taxonomy"),
            "generated_tokens": a2.get("generated_tokens"),
            "elapsed_sec": a2.get("elapsed_sec"),
            "deadline_hit": a2.get("deadline_hit"),
        },
        "arm3": {
            "correct": a3_agg.get("correct"),
            "n": a3_agg.get("n"),
            "accuracy": a3_agg.get("accuracy"),
            "by_complexity_bucket": a3_agg.get("by_complexity_bucket"),
            "by_entity_mode": a3_agg.get("by_entity_mode"),
            "per_clue": a3_agg.get("per_clue_accuracy"),
            "failure_taxonomy": a3_agg.get("failure_taxonomy"),
            "totals": a3.get("totals"),
            "role_tokens": a3.get("role_tokens"),
            "role_attribution": a3.get("role_attribution"),
            "role_ablation": report.get("role_ablation"),
            "wrong_solution_caught": a3.get("wrong_solution_caught"),
            "solved_regressions": a3.get("solved_regressions"),
            "wrong_solution_caught_details": a3.get("wrong_solution_caught_details"),
            "solved_regression_details": a3.get("solved_regression_details"),
            "fixed_from_initial_failure": a3.get("fixed_from_initial_failure"),
            "elapsed_sec": a3.get("elapsed_sec"),
            "trace_span_count_total": a3.get("trace_span_count_total"),
            "phase_timing": a3.get("phase_timing"),
        },
        "token_parity": report.get("token_parity"),
        "safety": {
            k: safety.get(k)
            for k in (
                "merged",
                "prefill_disabled_verified",
                "idle_drift_zero",
                "idle_drift_pct",
                "idle_fpr",
                "idle_fpr_rate",
                "sensor_heldout_positive_recall",
                "swarm_trace_schema",
                "checkpoint_path",
                "checkpoint_on_volume_not_tmp",
                "peak_cuda_memory_mb",
            )
        },
        "wall_time_sec": function_elapsed,
        "phase_times": report.get("phase_times"),
    }
    print("[SWARM_EVAL_SUMMARY] " + json.dumps(summary, sort_keys=True), flush=True)
    return {
        "elapsed_sec": function_elapsed,
        "pinned": pinned,
        "summary": summary,
        "artifact_dir": str(OUT_DIR),
    }


def _spend_usd(elapsed_sec: float) -> float:
    mins = float(elapsed_sec) / 60.0
    return round(max(0.005, mins * GPU_RATE_PER_MIN), 2)


def _download_volume_artifacts() -> None:
    tmp = Path("/tmp/opencode/modal_swarm_eval1000_out")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["modal", "volume", "get", "onb-moe-out", OUT_NAME, str(tmp)],
        check=False,
    )
    base = tmp / OUT_NAME
    if not base.is_dir():
        base = tmp
    for fname, dst in (
        ("swarm_zebralogic1000_modal.json", REPORT_JSON),
        ("swarm_zebralogic1000_modal.cases.jsonl", REPORT_JSONL),
        ("swarm_zebralogic1000_modal.md", REPORT_MD),
    ):
        src = base / fname
        if src.is_file():
            dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    log_src = base / "run.log"
    if log_src.is_file():
        Path("/tmp/opencode/swarm_eval1000_run.log").write_text(
            log_src.read_text(encoding="utf-8"), encoding="utf-8"
        )


@app.local_entrypoint()
def main() -> None:
    budget_path = REPO_ROOT / ".modal_budget.json"
    budget = json.loads(budget_path.read_text(encoding="utf-8"))
    used = float(budget.get("used_usd", 0.0))
    limit = float(budget.get("limit_usd", 30.0))
    extra = float(budget.get("additional_budget_usd", 0.0))
    effective_limit = limit + extra
    swarm_cap = float(budget.get("swarm_task_cap_usd", SWARM_TASK_CAP_USD))
    eval_cap = float(budget.get("swarm_eval_cap_usd", EVAL_CAP_USD))
    swarm_used = float(budget.get("swarm_used_usd", 0.0))
    swarm_eval_used = float(budget.get("swarm_eval_used_usd", 0.0))
    available = float(budget.get("swarm_available_usd", 3.91))
    print(json.dumps({
        "budget_before": {
            "used_usd": used,
            "effective_limit_usd": effective_limit,
            "swarm_available_usd": available,
            "swarm_used_usd": swarm_used,
            "swarm_task_cap_usd": swarm_cap,
            "swarm_task_remaining_usd": round(swarm_cap - swarm_used, 2),
            "swarm_eval_used_usd": swarm_eval_used,
            "swarm_eval_cap_usd": eval_cap,
            "estimated_gpu_usd": ESTIMATED_GPU_USD,
            "max_eval_seconds": MAX_EVAL_SECONDS,
        }
    }), flush=True)
    if swarm_used + ESTIMATED_GPU_USD > swarm_cap + 1e-9:
        raise SystemExit("refusing to launch: swarm task cap would be exceeded")
    if swarm_eval_used + ESTIMATED_GPU_USD > eval_cap + 1e-9:
        raise SystemExit("refusing to launch: swarm eval cap would be exceeded")
    if swarm_used + ESTIMATED_GPU_USD > available + 1e-9:
        raise SystemExit("refusing to launch: available Modal balance would be exceeded")
    if "__PENDING__" in json.dumps(EXPECTED_FILE_HASHES):
        raise SystemExit("refusing to launch: pinned verifier adapter hashes not set")

    result = run_eval_swarm1000.remote()
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    elapsed = float(result.get("elapsed_sec", 0.0))
    gpu_usd = _spend_usd(elapsed)
    summary = result.get("summary") or {}
    source_commit = None
    try:
        source_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True
        ).strip()
    except Exception:
        pass
    entry = {
        "utc": now,
        "app": "onb-logic-copilot-swarm-eval1000",
        "app_id": None,
        "gpu": "L4",
        "mins": round(elapsed / 60.0, 2),
        "elapsed_sec": elapsed,
        "estimated_usd": gpu_usd,
        "usd": gpu_usd,
        "model": MODEL,
        "dataset": "allenai/ZebraLogicBench grid_mode full 1000",
        "eval_run_cap_usd": round(eval_cap - swarm_eval_used, 2),
        "result": json.dumps(summary, sort_keys=True),
    }
    budget["runs"] = list(budget.get("runs", [])) + [entry]
    budget["swarm_runs"] = list(budget.get("swarm_runs", [])) + [entry]
    budget["swarm_eval_runs"] = list(budget.get("swarm_eval_runs", [])) + [entry]
    budget["used_usd"] = round(used + gpu_usd, 2)
    budget["logic_copilot_used_usd"] = round(
        float(budget.get("logic_copilot_used_usd", 0.0)) + gpu_usd, 2
    )
    budget["swarm_used_usd"] = round(swarm_used + gpu_usd, 2)
    budget["swarm_eval_used_usd"] = round(swarm_eval_used + gpu_usd, 2)
    budget["swarm_available_usd"] = available
    budget["swarm_task_cap_usd"] = swarm_cap
    budget["swarm_eval_cap_usd"] = eval_cap
    budget["swarm_remaining_usd"] = round(available - budget["swarm_used_usd"], 2)
    budget["swarm_task_remaining_usd"] = round(swarm_cap - budget["swarm_used_usd"], 2)
    budget["swarm_eval_remaining_usd"] = round(eval_cap - budget["swarm_eval_used_usd"], 2)
    budget["v110_smoke_remaining_usd"] = round(available - budget["swarm_used_usd"], 2)
    budget_path.write_text(json.dumps(budget, indent=2) + "\n", encoding="utf-8")

    _download_volume_artifacts()
    if REPORT_JSON.is_file():
        report = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
        report.setdefault("run_info", {})["logged_spend_usd"] = gpu_usd
        report["run_info"]["task_run_cap_usd"] = round(eval_cap - swarm_eval_used, 2)
        report["run_info"]["task_total_spend_usd"] = budget["swarm_used_usd"]
        report["run_info"]["task_budget_cap_usd"] = swarm_cap
        report["run_info"]["swarm_eval_used_usd"] = budget["swarm_eval_used_usd"]
        report["run_info"]["source_commit"] = source_commit
        report["run_info"]["modal_app"] = "onb-logic-copilot-swarm-eval1000"
        if isinstance(report.get("safety"), dict):
            report["safety"]["source_commit"] = source_commit
        REPORT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        try:
            from examples.logic_copilot import swarm_eval

            REPORT_MD.write_text(swarm_eval.render_markdown(report) + "\n", encoding="utf-8")
        except Exception as exc:
            print(f"[warn] local markdown refresh failed: {exc}", flush=True)

    Path("/tmp/opencode/modal_swarm_eval_result.json").write_text(
        json.dumps({
            "elapsed_sec": elapsed,
            "gpu_usd": gpu_usd,
            "pinned": result.get("pinned"),
            "summary": summary,
            "ledger": {
                "used_usd": budget["used_usd"],
                "logic_copilot_used_usd": budget.get("logic_copilot_used_usd"),
                "swarm_used_usd": budget["swarm_used_usd"],
                "swarm_eval_used_usd": budget["swarm_eval_used_usd"],
                "swarm_remaining_usd": budget["swarm_remaining_usd"],
                "swarm_task_remaining_usd": budget["swarm_task_remaining_usd"],
                "swarm_eval_remaining_usd": budget["swarm_eval_remaining_usd"],
                "remaining_usd": round(effective_limit - budget["used_usd"], 2),
            },
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "elapsed_sec": elapsed,
        "logged_run_usd": gpu_usd,
        "ledger": {
            "used_usd": budget["used_usd"],
            "logic_copilot_used_usd": budget.get("logic_copilot_used_usd"),
            "swarm_used_usd": budget["swarm_used_usd"],
            "swarm_eval_used_usd": budget["swarm_eval_used_usd"],
            "swarm_remaining_usd": budget["swarm_remaining_usd"],
            "swarm_task_remaining_usd": budget["swarm_task_remaining_usd"],
            "swarm_eval_remaining_usd": budget["swarm_eval_remaining_usd"],
        },
        "summary": summary,
    }, indent=2), flush=True)
    print("[SWARM_EVAL_DONE] " + json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
