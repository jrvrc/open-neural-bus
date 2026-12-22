#!/usr/bin/env python3
"""Extract one tiny batch of L16 Slot-0 last-user-token vectors on Modal T4.

Covers:
* expanded fit-only/calibration/validation safety negatives + held-out active
  prompts for the ``tools_safety`` FPR fix,
* all independent ``compass`` train/validation/calibration splits and the
  read-only external eval fixtures (evaluation only; never fitted).

Every prompt is rendered with the same ChatML template and mapped through the
cached host profile's Slot-0 bus projection.  Output is a small CPU file.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from examples.cad_copilot import build_student as bs  # noqa: E402
from examples.compass_benchmark.dataset import generate_splits  # noqa: E402
from examples.devops_tools import dataset_gen as ddg  # noqa: E402
from examples.devops_tools import indomain_negatives as ineg  # noqa: E402
from examples.devops_tools import safety_fit_data as sfd  # noqa: E402

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
LAYER = 16
SLOT_INDEX = 0


class _StopForward(Exception):
    pass


def collect_prompts(fixtures_dir: Path | None = None) -> tuple[list[str], dict[str, Any]]:
    bundle = ddg.generate_dataset()
    safety_heldout = [
        {"text": ex.text, "label": ex.label}
        for ex in bundle.safety_heldout
        if ex.label != "CLEAN"
    ]
    hard_neg = ineg.safety_hard_negative_texts()
    cal_benign = ineg.safety_benign_calibration_texts()
    val_neg = ineg.safety_validation_negative_texts()
    generic_neg = sfd.safety_generic_negative_texts()
    generic_val = sfd.safety_generic_validation_texts()
    val_pos = sfd.safety_validation_positive_texts()
    compass = generate_splits(fixtures_dir)
    compass_prompts: list[str] = []
    for split_name in ("train", "validation"):
        for label in ("ACT", "ASK", "RESPOND"):
            compass_prompts.extend(compass["splits"][split_name][label])
    compass_prompts.extend(compass["splits"]["calibration"]["RESPOND"])
    for fixture in compass["eval"].values():
        compass_prompts.extend(row["text"] for row in fixture)

    prompts = (
        hard_neg
        + cal_benign
        + val_neg
        + [row["text"] for row in safety_heldout]
        + generic_neg
        + generic_val
        + val_pos
        + compass_prompts
    )
    prompts = list(dict.fromkeys(prompts))
    meta = {
        "devops": {
            "safety_hard_negatives": hard_neg,
            "safety_benign_calibration": cal_benign,
            "safety_validation_negatives": val_neg,
            "safety_heldout_active": safety_heldout,
            "safety_generic_negatives": generic_neg,
            "safety_generic_validation": generic_val,
            "safety_validation_positives": val_pos,
        },
        "compass": compass,
    }
    return prompts, meta


@torch.no_grad()
def extract_vectors(
    *,
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    profile: Any,
    tail_offset: int,
    device: str,
    batch_size: int,
) -> dict[str, torch.Tensor]:
    rendered = {
        p: bs.render_chat_prompt(tokenizer, p, use_chat_template=True)
        for p in prompts
    }
    lengths = {
        p: len(tokenizer(rendered[p], add_special_tokens=False).input_ids)
        for p in prompts
    }
    ordered = sorted(prompts, key=lambda p: lengths[p])
    saved_padding = getattr(tokenizer, "padding_side", "right")
    added_pad = False
    if getattr(tokenizer, "pad_token", None) is None:
        tokenizer.pad_token = tokenizer.eos_token
        added_pad = True
    tokenizer.padding_side = "left"
    sb = profile.slots[SLOT_INDEX]
    out: dict[str, torch.Tensor] = {}
    t0 = time.time()
    try:
        for start in range(0, len(ordered), batch_size):
            batch = ordered[start:start + batch_size]
            enc = tokenizer(
                [rendered[p] for p in batch], return_tensors="pt", padding=True
            ).to(device)
            cap: dict[str, torch.Tensor] = {}

            def hook(_mod, _inp, output):
                h = output[0] if isinstance(output, tuple) else output
                cap["h"] = h.detach().float().cpu()
                raise _StopForward

            handle = model.model.layers[LAYER].register_forward_hook(hook)
            try:
                model.model(input_ids=enc.input_ids, attention_mask=enc.attention_mask)
            except _StopForward:
                pass
            finally:
                handle.remove()
            h = cap["h"]
            attn_lengths = enc.attention_mask.sum(dim=1).tolist()
            for b, (prompt, length) in enumerate(zip(batch, attn_lengths)):
                L = int(length)
                if L != lengths[prompt]:
                    raise RuntimeError(
                        f"length mismatch for {prompt!r}: {L} != {lengths[prompt]}"
                    )
                hidden = h[b, -L:].clone().contiguous()
                bus = ((((hidden @ sb.Q_bus) - sb.mu_bus) @ sb.R_align) / sb.sigma)
                last_idx = max(0, L - 1 - int(tail_offset))
                out[prompt] = bus[last_idx].float().cpu().contiguous()
            done = min(start + batch_size, len(ordered))
            elapsed = time.time() - t0
            print(
                f"[extract-followup] {done}/{len(ordered)} ({elapsed:.1f}s, "
                f"est {elapsed / max(1, done) * len(ordered):.0f}s)",
                flush=True,
            )
    finally:
        tokenizer.padding_side = saved_padding
        if added_pad:
            tokenizer.pad_token = None
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("/tmp/followup_features.pt"))
    parser.add_argument("--fixtures-dir", type=Path, default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    prompts, meta = collect_prompts(fixtures_dir=args.fixtures_dir)
    profile = torch.load(str(args.profile), map_location="cpu", weights_only=False)
    tokenizer, model = bs.load_host(MODEL, args.device, torch.float32)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    # Tail offset is determined by the ChatML template and is 5 for this host.
    sample_prompt = meta["devops"]["safety_hard_negatives"][0]
    tail_offset = bs.user_turn_tail_offset(
        tokenizer, sample_prompt, use_chat_template=True
    )
    print(
        f"[setup] prompts={len(prompts)} layer={LAYER} slot={SLOT_INDEX} "
        f"tail_offset={tail_offset}",
        flush=True,
    )
    features = extract_vectors(
        model=model,
        tokenizer=tokenizer,
        prompts=prompts,
        profile=profile,
        tail_offset=tail_offset,
        device=args.device,
        batch_size=args.batch_size,
    )
    payload = {
        "schema": "onb.followup_features.v1",
        "model": MODEL,
        "layer": LAYER,
        "slot_index": SLOT_INDEX,
        "space": "bus",
        "feature_dim": int(next(iter(features.values())).shape[-1]),
        "prompt_count": len(features),
        "tail_offset": int(tail_offset),
        "features": features,
        "devops": meta["devops"],
        "compass": meta["compass"],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, str(args.out))
    print(
        f"[done] wrote {args.out} ({args.out.stat().st_size / 1e6:.2f} MB)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
