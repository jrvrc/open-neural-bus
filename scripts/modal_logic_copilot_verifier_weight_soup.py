#!/usr/bin/env python3
"""Evaluate LoRA checkpoint soups / logit ensembles on held-out synthetic val.

Uses the exact ONB frozen-prefill path: one base-model prefill pass per val
batch is shared across all candidate adapters; only the last prompt token is
re-forwarded with each candidate LoRA active.  No test puzzles are inspected.
"""

from __future__ import annotations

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
ADAPTERS = {
    "A_onbpath_124": Path("/out") / OUT_NAME / "adapters" / "verifier_onbpath" / "verifier",
    "B_final_46": Path("/out") / OUT_NAME / "adapters" / "verifier_onbpath_final" / "verifier",
    "C_final2_49": Path("/out") / OUT_NAME / "adapters" / "verifier_onbpath_final2" / "verifier",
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

app = modal.App("onb-logic-copilot-verifier-weight-soup")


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
def run_soup() -> dict:
    started = time.time()
    import torch
    from safetensors.torch import load_file
    from onb.prefill_kv import crop_past_key_values
    from examples.logic_copilot import benchmark as bm
    from examples.logic_copilot import swarm
    from examples.logic_copilot.logic import swarm_synth
    from examples.logic_copilot.train import train_swarm_adapters as tsa

    cache = torch.load(str(CACHE_PATH), map_location="cpu", weights_only=False)
    val_examples = list(cache["val_examples"])
    del cache
    tokenizer, base = bm.load_model(MODEL, "cuda", dtype="bfloat16")
    model, n_trainable, _names = tsa._build_peft_model(base, rank=8, alpha=16.0)
    model.eval()
    labels_map = swarm_synth.parse_verifier_label(tokenizer)
    yes_id = int(labels_map["yes_id"])
    no_id = int(labels_map["no_id"])
    prompts = [str(ex["prompt"]) for ex in val_examples]
    labels = [
        int((ex.get("metadata") or {}).get("label", int(ex["target"] == "YES")))
        for ex in val_examples
    ]
    id_lists = [swarm._render_ids(tokenizer, p) for p in prompts]
    pad_raw = getattr(tokenizer, "pad_token_id", None)
    if pad_raw is None:
        pad_raw = getattr(tokenizer, "eos_token_id", 0)
    pad_id = int(pad_raw if pad_raw is not None else 0)
    lkw = {"logits_to_keep": 1}

    states = {}
    for name, path in ADAPTERS.items():
        states[name] = load_file(str(path / "adapter_model.safetensors"))
    # Add averaged weight candidates + one extrapolation.
    def _avg(names):
        out = {}
        for k in states[names[0]]:
            acc = sum(states[n][k].float() for n in names)
            out[k] = (acc / len(names)).to(states[names[0]][k].dtype)
        return out

    candidates = {
        **states,
        "avg_BC": _avg(["B_final_46", "C_final2_49"]),
        "avg_AB": _avg(["A_onbpath_124", "B_final_46"]),
        "avg_AC": _avg(["A_onbpath_124", "C_final2_49"]),
        "avg_ABC": _avg(["A_onbpath_124", "B_final_46", "C_final2_49"]),
        "avg_BC_0375_0625": {
            k: (0.375 * states["B_final_46"][k].float() + 0.625 * states["C_final2_49"][k].float()).to(states["B_final_46"][k].dtype)
            for k in states["B_final_46"]
        },
        "avg_BC_0625_0375": {
            k: (0.625 * states["B_final_46"][k].float() + 0.375 * states["C_final2_49"][k].float()).to(states["B_final_46"][k].dtype)
            for k in states["B_final_46"]
        },
    }

    def _load_state(state):
        loaded = 0
        total = 0
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            total += 1
            candidates_keys = [name]
            if ".default." in name:
                candidates_keys.append(name.replace(".default.", "."))
            mk = next((k for k in candidates_keys if k in state), None)
            if mk is None:
                continue
            with torch.no_grad():
                param.copy_(state[mk].to(device=param.device, dtype=param.dtype))
            loaded += 1
        if loaded != total:
            raise RuntimeError(f"state load mismatch {loaded}/{total}")

    order = sorted(range(len(id_lists)), key=lambda i: len(id_lists[i]))
    diffs = {name: [0.0] * len(id_lists) for name in candidates}
    batch_size = 64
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
            with model.disable_adapter():
                pf = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=prefill_positions,
                    use_cache=True,
                    **lkw,
                )
            for cname, state in candidates.items():
                _load_state(state)
                # Fresh trimmed cache clone per candidate (cache is mutated by forward).
                cropped = crop_past_key_values(pf.past_key_values, max_len - 1) if max_len > 1 else crop_past_key_values(pf.past_key_values, max_len)
                out = model(
                    input_ids=input_ids[:, -1:],
                    attention_mask=attention_mask,
                    position_ids=last_positions,
                    past_key_values=cropped,
                    use_cache=True,
                    **lkw,
                )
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
        return {
            "raw_accuracy_at_0_5": raw,
            "calibration": cal,
        }

    results = {name: _metrics(ds) for name, ds in diffs.items()}
    ens = {}
    for name, ds in {
        "ensemble_BC": [0.5 * (a + b) for a, b in zip(diffs["B_final_46"], diffs["C_final2_49"])],
        "ensemble_AB": [0.5 * (a + b) for a, b in zip(diffs["A_onbpath_124"], diffs["B_final_46"])],
        "ensemble_ABC": [sum(v) / 3.0 for v in zip(diffs["A_onbpath_124"], diffs["B_final_46"], diffs["C_final2_49"])],
    }.items():
        ens[name] = _metrics(ds)
    best = max(
        results.items(),
        key=lambda kv: (
            kv[1]["calibration"]["hard_negative_rejection"] if kv[1]["calibration"]["false_alarm_rate"] <= 0.05 else -1,
            -kv[1]["calibration"]["false_alarm_rate"],
        ),
    )
    return {
        "elapsed_sec": round(time.time() - started, 2),
        "n": len(labels),
        "candidates": results,
        "ensembles": ens,
        "best_weight_candidate": best[0],
        "best_weight_metrics": best[1],
    }


@app.local_entrypoint()
def main() -> None:
    res = run_soup.remote()
    print(json.dumps(res, indent=2, sort_keys=True), flush=True)
    Path("/tmp/opencode/swarm_verifier_weight_soup.json").write_text(
        json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
