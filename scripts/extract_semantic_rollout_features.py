#!/usr/bin/env python3
"""Extract S0:L16 last-user-token and audit-token features for rollout v2.

Runs on a Modal T4 (or locally on CPU for a smoke check).  All prompts come
from the deterministic, disjoint split builder in
``examples.semantic_rollout.data``; no fitting happens on the GPU host.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from examples.cad_copilot import build_student as bs  # noqa: E402
from examples.semantic_rollout import data as rollout_data  # noqa: E402

MODEL = rollout_data.MODEL
LAYER = 16
SLOT_INDEX = 0


class _StopForward(Exception):
    pass


@torch.no_grad()
def extract(
    *,
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    token_prompts: set[str],
    profile: Any,
    tail_offset: int,
    device: str,
    batch_size: int,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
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
    features: dict[str, torch.Tensor] = {}
    token_features: dict[str, torch.Tensor] = {}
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
                if prompt in token_prompts:
                    bus_all = (
                        (((hidden @ sb.Q_bus) - sb.mu_bus) @ sb.R_align) / sb.sigma
                    ).float().cpu().contiguous()
                    token_features[prompt] = bus_all
                    last_idx = max(0, L - 1 - int(tail_offset))
                    features[prompt] = bus_all[last_idx].clone().contiguous()
                else:
                    last_hidden = hidden[max(0, L - 1 - int(tail_offset))].reshape(1, -1)
                    last_bus = (
                        (((last_hidden @ sb.Q_bus) - sb.mu_bus) @ sb.R_align) / sb.sigma
                    ).float().cpu().squeeze(0).contiguous()
                    features[prompt] = last_bus
            done = min(start + batch_size, len(ordered))
            elapsed = time.time() - t0
            print(
                f"[extract-rollout] {done}/{len(ordered)} ({elapsed:.1f}s, "
                f"est {elapsed / max(1, done) * len(ordered):.0f}s)",
                flush=True,
            )
    finally:
        tokenizer.padding_side = saved_padding
        if added_pad:
            tokenizer.pad_token = None
    return features, token_features


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument(
        "--out", type=Path, default=Path("/tmp/semantic_rollout_features.pt")
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--max-prompts", type=int, default=0,
        help="Optional smoke-test cap (0 = full deterministic corpus).",
    )
    parser.add_argument(
        "--existing-features", type=Path, default=None,
        help="Optional existing cache to skip already-extracted prompts.",
    )
    args = parser.parse_args()

    spec = rollout_data.build_all(write_audits=False)
    prompts = rollout_data.all_prompts(spec)
    token_prompt_list = rollout_data.legacy_token_prompts(spec)
    existing_features: set[str] = set()
    existing_tokens: set[str] = set()
    if args.existing_features is not None and args.existing_features.is_file():
        existing = torch.load(
            str(args.existing_features), map_location="cpu", weights_only=False
        )
        existing_features = set(existing.get("features", {}).keys())
        existing_tokens = set(existing.get("token_features", {}).keys())
        prompts = [p for p in prompts if p not in existing_features]
        token_prompt_list = [
            p for p in token_prompt_list if p not in existing_tokens
        ]
    if args.max_prompts and args.max_prompts > 0:
        prompts = prompts[: args.max_prompts]
        token_prompt_list = [p for p in token_prompt_list if p in set(prompts)]
    token_prompts = set(token_prompt_list)

    profile = torch.load(str(args.profile), map_location="cpu", weights_only=False)
    tokenizer, model = bs.load_host(MODEL, args.device, torch.float32)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    tail_offset = bs.user_turn_tail_offset(
        tokenizer, prompts[0], use_chat_template=True
    )
    print(
        f"[setup] prompts={len(prompts)} token_prompts={len(token_prompts)} "
        f"layer={LAYER} slot={SLOT_INDEX} tail_offset={tail_offset} "
        f"device={args.device}",
        flush=True,
    )
    features, token_features = extract(
        model=model,
        tokenizer=tokenizer,
        prompts=prompts,
        token_prompts=token_prompts,
        profile=profile,
        tail_offset=int(tail_offset),
        device=args.device,
        batch_size=int(args.batch_size),
    )
    payload = {
        "schema": "onb.semantic_rollout.features.v1",
        "model": MODEL,
        "layer": LAYER,
        "slot_index": SLOT_INDEX,
        "space": "bus",
        "feature_dim": int(next(iter(features.values())).shape[-1]),
        "prompt_count": len(features),
        "token_prompt_count": len(token_features),
        "tail_offset": int(tail_offset),
        "features": features,
        "token_features": token_features,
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
