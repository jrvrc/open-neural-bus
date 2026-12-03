"""Command-line interface for calibrating hosts and inspecting .nmod cartridges."""

from __future__ import annotations

import argparse
import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .cartridge import load_nmod, save_nmod
from .host import ONBRuntime
from .subspaces import calibrate_host, load_host_profile, save_host_profile
from .trainer import adapt_cartridge


def _load_facts(path: str) -> list[tuple[str, str]]:
    """Loads JSONL fact pairs: {"prompt": "...", "target": "..."}."""
    facts: list[tuple[str, str]] = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            facts.append((row["prompt"], row["target"]))
    return facts


def main() -> None:
    parser = argparse.ArgumentParser(prog="onb", description="Open Neural Bus (ONB-0.1) CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_cal = sub.add_parser("calibrate", help="Calibrate SVD subspaces & Procrustes alignment for a host")
    p_cal.add_argument("--model", required=True, help="HuggingFace model ID or local path")
    p_cal.add_argument("--out", required=True, help="Output directory for host profile")
    p_cal.add_argument("--ref", default=None, help="Optional reference host profile directory for alignment")
    p_cal.add_argument("--k-kernel", type=int, default=48)
    p_cal.add_argument("--k-bus", type=int, default=256)
    p_cal.add_argument("--n-slots", type=int, default=6)
    p_cal.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")

    p_ad = sub.add_parser("adapt", help="1-shot cross-host re-seating (freeze keys/down, adapt up.weight)")
    p_ad.add_argument("--cartridge", required=True, help="Input .nmod directory")
    p_ad.add_argument("--host", required=True, help="Target host profile directory")
    p_ad.add_argument("--data", required=True, help="JSONL with {'prompt', 'target'} fact pairs")
    p_ad.add_argument("--model", default=None, help="Target HF model ID/path (defaults to host profile model_name)")
    p_ad.add_argument("--out", default=None, help="Output .nmod directory (defaults to --cartridge)")
    p_ad.add_argument("--steps", type=int, default=30)
    p_ad.add_argument("--lr", type=float, default=5e-3)
    p_ad.add_argument("--gain", type=float, default=1.0)
    p_ad.add_argument("--eps", type=float, default=0.25)
    p_ad.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")

    args = parser.parse_args()

    if args.cmd == "calibrate":
        tok = AutoTokenizer.from_pretrained(args.model)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32).to(args.device)

        ref_anchors = None
        if args.ref is not None:
            ref_profile = load_host_profile(args.ref, device="cpu")
            ref_anchors = ref_profile.reference_anchors

        profile = calibrate_host(
            model,
            tok,
            device=args.device,
            model_name=args.model,
            k_kernel=args.k_kernel,
            k_bus=args.k_bus,
            n_slots=args.n_slots,
            reference_anchors=ref_anchors,
        )
        save_host_profile(profile, args.out)
        print(f"Saved host profile -> {args.out}")
        print(f"Slot layers: {profile.slot_layers} | Held-out anchor cos: {profile.alignment_cos}")

    elif args.cmd == "adapt":
        profile = load_host_profile(args.host, device=args.device)
        model_name = args.model or profile.model_name
        tok = AutoTokenizer.from_pretrained(model_name)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32).to(args.device)

        runtime = ONBRuntime(model, tok, profile, device=args.device, eps=args.eps, gain=args.gain)
        cartridge = load_nmod(args.cartridge, device=args.device)
        adapt_cartridge(runtime, cartridge, _load_facts(args.data), steps=args.steps, lr=args.lr)

        out = args.out or args.cartridge
        save_nmod(cartridge, out)
        print(f"Adapted cartridge -> {out} (keys & down.weight frozen; up.weight re-seated)")


if __name__ == "__main__":
    main()
