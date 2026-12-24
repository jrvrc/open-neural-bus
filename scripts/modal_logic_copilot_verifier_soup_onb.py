#!/usr/bin/env python3
"""Evaluate verifier checkpoint soups on held-out synthetic val via ONB backend.

Uses the exact `LoRABackend` deployment path (host-frozen prefill LoRA OFF,
last-token decode LoRA ON) with one shared base prefill per val batch.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
EVAL = REPO_ROOT / "examples" / "logic_copilot" / "eval"
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
OUT_NAME = "logic_copilot_swarm_train"
CACHE_PATH = Path("/out") / OUT_NAME / "data" / "verifier_encoded_cache.pt"
ADAPTER_BASE = Path("/out") / OUT_NAME / "adapters"
SOUP_DIR = Path("/out") / OUT_NAME / "soup_eval"
OUT_JSON_LOCAL = Path("/tmp/opencode/swarm_verifier_soup_onb.json")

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

app = modal.App("onb-logic-copilot-verifier-soup-onb")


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
def run_soup_onb() -> dict:
    started = time.time()
    import torch
    from safetensors.torch import load_file, save_file
    from onb.prefill_kv import crop_past_key_values
    from examples.logic_copilot import benchmark as bm
    from examples.logic_copilot import swarm
    from examples.logic_copilot.logic import swarm_synth

    cache = torch.load(str(CACHE_PATH), map_location="cpu", weights_only=False)
    val_examples = list(cache["val_examples"])
    del cache
    tokenizer, model = bm.load_model(MODEL, "cuda", dtype="bfloat16")
    backend, lora_info = bm._build_logic_backend(
        model,
        tokenizer,
        lora_adapter="cartridge",
        adapter_name="logic_lora",
        freeze_through=16,
    )
    lora = backend.modulator
    adapters = {
        "A_onbpath_124": ADAPTER_BASE / "verifier_onbpath" / "verifier",
        "B_final_46": ADAPTER_BASE / "verifier_onbpath_final" / "verifier",
        "C_final2_49": ADAPTER_BASE / "verifier_onbpath_final2" / "verifier",
    }
    states = {name: load_file(str(p / "adapter_model.safetensors")) for name, p in adapters.items()}
    file_hashes = {
        name: hashlib.sha256((p / "adapter_model.safetensors").read_bytes()).hexdigest()[:16]
        for name, p in adapters.items()
    }
    if len(set(file_hashes.values())) < 2:
        raise RuntimeError(f"candidate adapters not distinct: {file_hashes}")
    SOUP_DIR.mkdir(parents=True, exist_ok=True)
    ref_cfg = adapters["B_final_46"] / "adapter_config.json"

    def _avg(names, weights=None):
        if weights is None:
            weights = [1.0 / len(names)] * len(names)
        out = {}
        for k in states[names[0]]:
            acc = sum(w * states[n][k].float() for n, w in zip(names, weights))
            out[k] = acc.to(states[names[0]][k].dtype).contiguous()
        return out

    avg_specs = {
        "avg_BC": (["B_final_46", "C_final2_49"], None),
        "avg_AB": (["A_onbpath_124", "B_final_46"], None),
        "avg_AC": (["A_onbpath_124", "C_final2_49"], None),
        "avg_ABC": (["A_onbpath_124", "B_final_46", "C_final2_49"], None),
        "avg_BC_0375_0625": (["B_final_46", "C_final2_49"], [0.375, 0.625]),
        "avg_BC_0625_0375": (["B_final_46", "C_final2_49"], [0.625, 0.375]),
    }
    cand_paths = {}
    for name, path in adapters.items():
        lora.load_peft_adapter(name, path)
        cand_paths[name] = path
    for name, (names, weights) in avg_specs.items():
        d = SOUP_DIR / name
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ref_cfg, d / "adapter_config.json")
        save_file(_avg(names, weights), str(d / "adapter_model.safetensors"))
        lora.load_peft_adapter(name, d)
        cand_paths[name] = d

    labels_map = swarm_synth.parse_verifier_label(tokenizer)
    yes_id = int(labels_map["yes_id"])
    no_id = int(labels_map["no_id"])
    labels = [
        int((ex.get("metadata") or {}).get("label", int(ex["target"] == "YES")))
        for ex in val_examples
    ]
    id_lists = [swarm._render_ids(tokenizer, str(ex["prompt"])) for ex in val_examples]
    pad_raw = getattr(tokenizer, "pad_token_id", None)
    if pad_raw is None:
        pad_raw = getattr(tokenizer, "eos_token_id", 0)
    pad_id = int(pad_raw if pad_raw is not None else 0)
    names = list(cand_paths.keys())
    diffs = {n: [0.0] * len(id_lists) for n in names}
    order = sorted(range(len(id_lists)), key=lambda i: len(id_lists[i]))
    batch_size = 64
    lkw = {"logits_to_keep": 1}
    autocast_kwargs = dict(device_type="cuda", dtype=torch.bfloat16, enabled=True)
    for start in range(0, len(order), batch_size):
        idxs = order[start : start + batch_size]
        max_len = max(len(id_lists[i]) for i in idxs)
        batch = len(idxs)
        input_ids = torch.full((batch, max_len), pad_id, dtype=torch.long, device="cuda")
        attention_mask = torch.zeros((batch, max_len), dtype=torch.long, device="cuda")
        for row, i in enumerate(idxs):
            ids = id_lists[i]
            pos = max_len - len(ids)
            input_ids[row, pos:] = torch.tensor(ids, dtype=torch.long, device="cuda")
            attention_mask[row, pos:] = 1
        prefill_positions = (attention_mask.long().cumsum(dim=-1) - 1).clamp_min(0)
        last_positions = (attention_mask.sum(dim=-1, keepdim=True) - 1).clamp_min(0)
        with torch.no_grad(), torch.autocast(**autocast_kwargs):
            pf = lora.prefill(
                model,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=prefill_positions,
                use_cache=True,
                **lkw,
            )
            for cname in names:
                lora.activate(cname, has_prefill_cache=True, kv_cache_policy="upper_layers_only")
                cropped = crop_past_key_values(pf.past_key_values, max_len - 1) if max_len > 1 else pf.past_key_values
                out = model(
                    input_ids=input_ids[:, -1:],
                    attention_mask=attention_mask,
                    position_ids=last_positions,
                    past_key_values=cropped,
                    use_cache=True,
                    **lkw,
                )
                lora.deactivate()
                logits = out.logits[:, -1, :].float()
                vals = (logits[:, yes_id] - logits[:, no_id]).detach().cpu().tolist()
                for row, i in enumerate(idxs):
                    diffs[cname][i] = float(vals[row])

    def _metrics(ds):
        pos = [swarm.sigmoid(d) for d, lab in zip(ds, labels) if lab == 1]
        neg = [swarm.sigmoid(d) for d, lab in zip(ds, labels) if lab == 0]
        cal = swarm.calibrate_verifier_threshold(pos, neg, max_false_alarm=0.05)
        raw = sum(
            1 for d, lab in zip(ds, labels) if ((swarm.sigmoid(d) >= 0.5) == bool(lab))
        ) / len(ds)
        return {"raw_accuracy_at_0_5": raw, "calibration": cal}

    results = {n: _metrics(diffs[n]) for n in names}
    max_diff_AB = max(abs(a - b) for a, b in zip(diffs["A_onbpath_124"], diffs["B_final_46"]))
    return {
        "elapsed_sec": round(time.time() - started, 2),
        "n": len(labels),
        "file_hashes": file_hashes,
        "max_abs_diff_A_B": max_diff_AB,
        "candidates": results,
    }


@app.local_entrypoint()
def main() -> None:
    res = run_soup_onb.remote()
    print(json.dumps(res, indent=2, sort_keys=True), flush=True)
    OUT_JSON_LOCAL.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
