#!/usr/bin/env python3
"""Diagnostic: evaluate the verifier on held-out synthetic val via the exact
ONB frozen-host-prefill + last-token-LoRA decode path used at swarm runtime.

No test puzzles are inspected here.  Calibration is strictly on the held-out
synthetic verifier validation split already stored on the Modal Volume.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
OUT_NAME = "logic_copilot_swarm_train"
CACHE_PATH = Path("/out") / OUT_NAME / "data" / "verifier_encoded_cache.pt"
EXPECTED_FILE_HASHES = {
    "examples/logic_copilot/swarm.py": "a41b0448c78aabfd3063b613273993eeca66a584a424d4e9916540bd8ca32b53",
    "examples/logic_copilot/logic/swarm_synth.py": "c0ceed41c16610fb5ba0359268c67a76b4ddd0af9167a86410ed3f10180a322f",
    "onb/backends/lora.py": "1594c31189a1679b37880a442d9b56fa4d9f0e0fb5bfc68f0e123a457f4f3ec5",
    "onb/backends/composition.py": "752c2e64a0429604caf7515a57dbd3352068714fb032877af3774e2c2a3f90ed",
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

app = modal.App("onb-logic-copilot-verifier-path-check")


def _verify_pinned() -> dict:
    root = Path("/root/open-neural-bus")
    out = {}
    for rel, exp in EXPECTED_FILE_HASHES.items():
        path = root / rel
        if not path.is_file():
            raise FileNotFoundError(rel)
        act = hashlib.sha256(path.read_bytes()).hexdigest()
        if act != exp:
            raise ValueError(f"hash mismatch {rel}: {act} != {exp}")
        out[rel] = act
    return out


@app.function(
    image=_IMAGE,
    gpu="L4",
    cpu=4,
    memory=24576,
    timeout=600,
    volumes={
        "/root/.cache/huggingface": _HF_VOLUME,
        "/out": _OUT_VOLUME,
    },
)
def run_path_check() -> dict:
    started = time.time()
    pinned = _verify_pinned()
    import torch

    from onb.backends import ComposedBackend
    from examples.logic_copilot import benchmark as bm
    from examples.logic_copilot import swarm
    from examples.logic_copilot.logic import swarm_synth

    cache = torch.load(str(CACHE_PATH), map_location="cpu", weights_only=False)
    val_examples = list(cache["val_examples"])
    del cache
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
        Path("/root/open-neural-bus/examples/logic_copilot/adapters/swarm_verifier_lora"),
    )
    frozen_backend = ComposedBackend(
        lora,
        None,
        adapter_name="logic_lora",
        kv_cache_policy=str(lora_info.get("kv_cache_policy", "upper_layers_only")),
        name="unmerged_lora_frozen_host",
        fork=constrained_backend.fork_descriptor,
    )
    labels_map = swarm_synth.parse_verifier_label(tokenizer)
    prompts = [str(ex["prompt"]) for ex in val_examples]
    labels = [
        int((ex.get("metadata") or {}).get("label", int(ex["target"] == "YES")))
        for ex in val_examples
    ]
    t0 = time.time()
    scores = swarm.score_verifier_batch(
        model,
        tokenizer,
        frozen_backend,
        prompts,
        yes_id=int(labels_map["yes_id"]),
        no_id=int(labels_map["no_id"]),
        device="cuda",
        adapter_name="inverse_verifier",
        batch_size=64,
    )
    score_sec = time.time() - t0
    pos = []
    neg = []
    correct = 0
    for s, lab in zip(scores, labels):
        p = float(s["p_yes"])
        if lab == 1:
            pos.append(p)
        else:
            neg.append(p)
        if (p >= 0.5) == bool(lab):
            correct += 1
    cal = swarm.calibrate_verifier_threshold(pos, neg, max_false_alarm=0.05)
    manifest_tau = 0.5926665999540697
    fa_at_manifest = sum(1 for p in pos if p < manifest_tau) / len(pos)
    rej_at_manifest = sum(1 for p in neg if p < manifest_tau) / len(neg)
    return {
        "elapsed_sec": round(time.time() - started, 2),
        "score_sec": round(score_sec, 2),
        "pinned": pinned,
        "n": len(scores),
        "raw_accuracy_at_0_5": correct / max(1, len(scores)),
        "positive_p_yes_mean": sum(pos) / len(pos),
        "negative_p_yes_mean": sum(neg) / len(neg),
        "positive_p_yes_min": min(pos),
        "negative_p_yes_max": max(neg),
        "calibration_onb_path": cal,
        "manifest_full_seq_tau": manifest_tau,
        "onb_path_at_manifest_tau": {
            "false_alarm_rate": fa_at_manifest,
            "hard_negative_rejection": rej_at_manifest,
        },
    }


@app.local_entrypoint()
def main() -> None:
    res = run_path_check.remote()
    print(json.dumps(res, indent=2, sort_keys=True), flush=True)
    Path("/tmp/opencode/swarm_verifier_path_check.json").write_text(
        json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
