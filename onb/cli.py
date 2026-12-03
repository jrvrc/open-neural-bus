"""Command-line interface for calibrating hosts and inspecting .nmod cartridges."""

from __future__ import annotations

import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .subspaces import calibrate_host, load_host_profile, save_host_profile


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


if __name__ == "__main__":
    main()
