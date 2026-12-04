"""Command-line interface for calibrating hosts, building canonical frames, and adapting .nmod cartridges."""

from __future__ import annotations

import argparse
import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .canon import DEFAULT_CANON_ID, build_canonical_frame, load_canon, save_canon
from .cartridge import load_nmod, save_nmod
from .host import ONBRuntime
from .subspaces import calibrate_host, load_host_profile, save_host_profile
from .trainer import adapt_cartridge, train_cartridge

_DTYPE_MAP = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}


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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="onb", description="Open Neural Bus (ONB-0.1) CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_cal = sub.add_parser("calibrate", help="Calibrate SVD subspaces & Procrustes alignment for a host")
    p_cal.add_argument("--model", required=True, help="HuggingFace model ID or local path")
    p_cal.add_argument("--out", required=True, help="Output directory for host profile")
    p_cal.add_argument("--ref", default=None, help="Optional reference host profile directory for alignment")
    p_cal.add_argument(
        "--canon",
        default=None,
        help="Canonical anchor frame (e.g. ONB-Canon-v1, local dir, .zip, or HF dataset ID)",
    )
    p_cal.add_argument("--k-kernel", type=int, default=48)
    p_cal.add_argument("--k-bus", type=int, default=256)
    p_cal.add_argument("--n-slots", type=int, default=6)
    p_cal.add_argument("--dtype", choices=list(_DTYPE_MAP.keys()), default="float32")
    p_cal.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")

    p_can = sub.add_parser("build-canon", help="Build a consensus canonical anchor frame across donor models")
    p_can.add_argument("--models", nargs="+", required=True, help="Donor HF model IDs or local paths")
    p_can.add_argument("--out", required=True, help="Output directory for canonical anchor bundle")
    p_can.add_argument("--canon-id", default=DEFAULT_CANON_ID)
    p_can.add_argument("--k-kernel", type=int, default=48)
    p_can.add_argument("--k-bus", type=int, default=256)
    p_can.add_argument("--n-slots", type=int, default=6)
    p_can.add_argument("--dtype", choices=list(_DTYPE_MAP.keys()), default=None)
    p_can.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")

    p_tr = sub.add_parser("train", help="Train a portable .nmod cartridge against a host profile")
    p_tr.add_argument("--module-id", required=True, help="Cartridge module id (e.g. org.onb.homeland)")
    p_tr.add_argument("--host", required=True, help="Host profile directory")
    p_tr.add_argument("--data", required=True, help="JSONL with {'prompt', 'target'} fact pairs")
    p_tr.add_argument("--out", required=True, help="Output .nmod directory")
    p_tr.add_argument("--model", default=None, help="HF model ID/path (defaults to host profile model_name)")
    p_tr.add_argument("--rank", type=int, default=64)
    p_tr.add_argument("--steps", type=int, default=250)
    p_tr.add_argument("--lr", type=float, default=3e-3)
    p_tr.add_argument("--concept-weight", type=float, default=0.0)
    p_tr.add_argument("--gain", type=float, default=1.0)
    p_tr.add_argument("--eps", type=float, default=0.25)
    p_tr.add_argument("--dtype", choices=list(_DTYPE_MAP.keys()), default="float32")
    p_tr.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")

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
    p_ad.add_argument("--dtype", choices=list(_DTYPE_MAP.keys()), default="float32")
    p_ad.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")

    return parser


def main() -> None:
    args = build_parser().parse_args()

    if args.cmd == "calibrate":
        if args.ref is not None and args.canon is not None:
            raise ValueError("Specify either --ref or --canon, not both.")

        tok = AutoTokenizer.from_pretrained(args.model)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=_DTYPE_MAP[args.dtype]).to(args.device)

        ref_anchors = None
        probes = None
        canon_id = None
        if args.canon is not None:
            canon = load_canon(args.canon, device="cpu")
            if canon.k_bus != args.k_bus or canon.n_slots != args.n_slots:
                raise ValueError(
                    f"Canonical frame '{canon.canon_id}' uses k_bus={canon.k_bus}, n_slots={canon.n_slots}, "
                    f"which does not match --k-bus={args.k_bus}, --n-slots={args.n_slots}."
                )
            ref_anchors = canon.anchors
            probes = canon.probes
            canon_id = canon.canon_id
        elif args.ref is not None:
            ref_profile = load_host_profile(args.ref, device="cpu")
            ref_anchors = ref_profile.reference_anchors
            canon_id = ref_profile.canon_id

        profile = calibrate_host(
            model,
            tok,
            device=args.device,
            model_name=args.model,
            k_kernel=args.k_kernel,
            k_bus=args.k_bus,
            n_slots=args.n_slots,
            reference_anchors=ref_anchors,
            probes=probes,
            canon_id=canon_id,
        )
        save_host_profile(profile, args.out)
        print(f"Saved host profile -> {args.out} (canon_id={profile.canon_id})")
        print(f"Slot layers: {profile.slot_layers} | Held-out anchor cos: {profile.alignment_cos}")

    elif args.cmd == "build-canon":
        bundle = build_canonical_frame(
            args.models,
            device=args.device,
            canon_id=args.canon_id,
            k_kernel=args.k_kernel,
            k_bus=args.k_bus,
            n_slots=args.n_slots,
            torch_dtype=_DTYPE_MAP[args.dtype] if args.dtype else None,
        )
        save_canon(bundle, args.out)
        print(f"Saved canonical frame '{bundle.canon_id}' -> {args.out}")
        print(f"Probes sha256: {bundle.probes_sha256}")
        print(f"Donor validation cosines: {bundle.meta.get('donor_val_cos')}")

    elif args.cmd == "train":
        profile = load_host_profile(args.host, device=args.device)
        model_name = args.model or profile.model_name
        tok = AutoTokenizer.from_pretrained(model_name)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=_DTYPE_MAP[args.dtype]).to(args.device)

        runtime = ONBRuntime(model, tok, profile, device=args.device, eps=args.eps, gain=args.gain)
        cartridge = train_cartridge(
            runtime,
            args.module_id,
            _load_facts(args.data),
            rank=args.rank,
            steps=args.steps,
            lr=args.lr,
            concept_weight=args.concept_weight,
        )
        save_nmod(cartridge, args.out)
        print(f"Trained cartridge '{cartridge.module_id}' -> {args.out} (rank={cartridge.rank}, slots={cartridge.n_slots})")

    elif args.cmd == "adapt":
        profile = load_host_profile(args.host, device=args.device)
        model_name = args.model or profile.model_name
        tok = AutoTokenizer.from_pretrained(model_name)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=_DTYPE_MAP[args.dtype]).to(args.device)

        runtime = ONBRuntime(model, tok, profile, device=args.device, eps=args.eps, gain=args.gain)
        cartridge = load_nmod(args.cartridge, device=args.device)
        adapt_cartridge(runtime, cartridge, _load_facts(args.data), steps=args.steps, lr=args.lr)

        out = args.out or args.cartridge
        save_nmod(cartridge, out)
        print(f"Adapted cartridge -> {out} (keys & down.weight frozen; up.weight re-seated)")


if __name__ == "__main__":
    main()
