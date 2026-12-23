"""Command-line interface for calibrating hosts, building canonical frames, and adapting .nmod cartridges."""

from __future__ import annotations

import argparse
import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .align import align_cartridge_unembedding
from .anchors import ANCHOR_PROBES
from .canon import DEFAULT_CANON_ID, build_canonical_frame, load_canon, save_canon
from .cartridge import load_nmod, save_nmod
from .host import ONBRuntime
from .subspaces import calibrate_host, load_host_profile, save_host_profile
from .trainer import (
    adapt_cartridge,
    adapt_cartridge_anchor_only,
    adapt_cartridge_prompt_only,
    adapt_cartridge_soft_kl,
    collect_anchor_teacher_deltas,
    collect_prompt_teacher_completions,
    collect_teacher_topk,
    train_cartridge,
)

_DTYPE_MAP = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}


def _data_free_requires_shared_vocab(*, anchor_only: bool, unembed_align: bool, prompt_only: bool,
                                     soft_kl: bool = False) -> bool:
    """Prompt-only re-tokenizes decoded teacher completions, so it works across tokenizers.

    The logit-space data-free modes (anchor-delta distillation, unembedding alignment) require an
    identical teacher/student vocabulary; prompt-only does not.
    """
    return (anchor_only or unembed_align or soft_kl) and not prompt_only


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
    p_tr.add_argument("--key-prompts-file", default=None,
                      help="Text file with paraphrase prompts (one per line) for routing-key registration")
    p_tr.add_argument("--key-prototypes", type=int, default=None,
                      help="Cluster registration keys into this many spherical prototypes")
    p_tr.add_argument("--contrastive-margin", type=float, default=0.0,
                      help="Register a neutral key bank and gate with "
                           "sim - margin*max(cos(q,neutral)) (0 disables)")
    p_tr.add_argument("--key-slots", default=None,
                      help="Comma-separated slot ids to also register per-slot key banks "
                           "(e.g. 0,3 for single-pass cascade)")
    p_tr.add_argument("--gain", type=float, default=1.0)
    p_tr.add_argument("--eps", type=float, default=0.25)
    p_tr.add_argument("--dtype", choices=list(_DTYPE_MAP.keys()), default="float32")
    p_tr.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")

    p_ad = sub.add_parser("adapt", help="1-shot cross-host re-seating (freeze keys/down, adapt up.weight)")
    p_ad.add_argument("--cartridge", required=True, help="Input .nmod directory")
    p_ad.add_argument("--host", required=True, help="Target host profile directory")
    p_ad.add_argument("--data", default=None, help="JSONL with {'prompt', 'target'} fact pairs (required unless --anchor-only)")
    p_ad.add_argument("--anchor-only", action="store_true",
                      help="Data-free: distill Host A anchor logit deltas (public ANCHOR_PROBES), no facts")
    p_ad.add_argument("--unembed-align", action="store_true",
                      help="Data-free: closed-form unembedding alignment of up.weight (no facts/optimization)")
    p_ad.add_argument("--prompt-only", action="store_true",
                      help="Prompt-only: Host A pseudo-labels from prompts (no target labels)")
    p_ad.add_argument("--soft-kl", action="store_true",
                      help="Soft-label KL on Host A top-k logits (same-tokenizer hosts; no target labels)")
    p_ad.add_argument("--soft-temperature", type=float, default=2.0, help="Temperature for --soft-kl")
    p_ad.add_argument("--soft-ce-weight", type=float, default=0.0,
                      help="Optional hard-CE weight added to --soft-kl")
    p_ad.add_argument("--prompts-file", default=None,
                      help="Text file with one prompt per line for --prompt-only")
    p_ad.add_argument("--max-new-tokens", type=int, default=1,
                      help="Greedy teacher tokens to emit per prompt for --prompt-only "
                           "(>=2 for multi-token skills; completions are re-tokenized on the target host)")
    p_ad.add_argument("--ridge", type=float, default=1e-4, help="Ridge for --unembed-align least squares")
    p_ad.add_argument("--slots", default=None, help="Comma-separated slot ids for --unembed-align (default all)")
    p_ad.add_argument("--teacher-host", default=None, help="Teacher (Host A) profile directory for data-free modes")
    p_ad.add_argument("--teacher-model", default=None, help="Teacher HF model ID/path (defaults to teacher profile model_name)")
    p_ad.add_argument("--max-probes", type=int, default=256, help="Max public ANCHOR_PROBES for --anchor-only")
    p_ad.add_argument("--loss", choices=["mse", "cosine", "topk"], default="mse",
                      help="Anchor delta loss for --anchor-only")
    p_ad.add_argument("--top-k", type=int, default=64, help="Vocabulary dimensions for --loss topk")
    p_ad.add_argument("--model", default=None, help="Target HF model ID/path (defaults to host profile model_name)")
    p_ad.add_argument("--out", default=None, help="Output .nmod directory (defaults to --cartridge)")
    p_ad.add_argument("--steps", type=int, default=30)
    p_ad.add_argument("--lr", type=float, default=5e-3)
    p_ad.add_argument("--gain", type=float, default=1.0)
    p_ad.add_argument("--eps", type=float, default=0.25)
    p_ad.add_argument("--dtype", choices=list(_DTYPE_MAP.keys()), default="float32")
    p_ad.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")

    p_srv = sub.add_parser(
        "serve",
        help="Serve ONB bundles behind a persistent local HTTP/JSON + OpenAI-compatible API",
    )
    p_srv.add_argument("--bundle", default=None,
                       help="Local ONB bundle directory or Hugging Face repo ID "
                            "(recommended: jrvr16f84/onb-cad-copilot-qwen2.5-1.5b-instruct)")
    p_srv.add_argument("--cartridge", action="append", default=None,
                       help="Local signed ONB bundle directory for the generic local runtime "
                            "(repeatable). When provided, uses batched sensors + precompiled grammars.")
    p_srv.add_argument("--spec", action="append", default=None,
                       help="Explicit cartridge.yaml path for a --cartridge bundle (repeatable)")
    p_srv.add_argument("--trace-file", default=None,
                       help="Optional JSONL trace output path (onb trace; read-only tap)")
    p_srv.add_argument("--schema", action="append", default=None,
                       help="JSON Schema file to precompile for constrained_json (repeatable)")
    p_srv.add_argument("--allow-unsigned", action="store_true",
                       help="Development override: allow unsigned permission manifests")
    p_srv.add_argument("--trusted-key", action="append", default=None,
                       help="Optional trusted Ed25519 public key hex (repeatable)")
    p_srv.add_argument("--revoked-key", action="append", default=None,
                       help="Optional revoked Ed25519 public key/key_id (repeatable; fails closed)")
    p_srv.add_argument("--api-key", default=None,
                       help="Opt-in bearer/API-key auth for HTTP endpoints (fail closed)")
    p_srv.add_argument("--api-key-env", default="ONB_SERVE_API_KEY",
                       help="Environment variable holding the serve API key")
    p_srv.add_argument("--max-body-bytes", type=int, default=1_048_576,
                       help="Maximum HTTP request body size in bytes")
    p_srv.add_argument("--rate-limit-per-min", type=int, default=0,
                       help="Optional per-client request rate limit per minute (0=off)")
    p_srv.add_argument("--host-model", default=None,
                       help="Host HF model ID/path (defaults to host_profile.model_name)")
    p_srv.add_argument("--raw-prompt", action="store_true",
                       help="Disable the tokenizer chat template (base models)")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)
    p_srv.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p_srv.add_argument("--output-dir", default="cad_outputs",
                       help="Directory for generated .step/.stl exports")
    p_srv.add_argument("--upstream-url", default=None,
                       help="Optional upstream OpenAI-compatible API for clean idle turns")
    p_srv.add_argument("--upstream-api-key-env", default="OPENAI_API_KEY",
                       help="Environment variable holding the upstream API key")
    p_srv.add_argument("--upstream-model", default=None,
                       help="Optional upstream model name override")

    p_forge = sub.add_parser(
        "forge",
        help="Compile a validated YAML spec into a clean root-relative ONB bundle",
    )
    p_forge.add_argument("spec", help="Path to forge YAML spec")
    p_forge.add_argument("--out", default=None,
                         help="Output bundle directory (default dist/<name>)")
    p_forge.add_argument("--dry-run", action="store_true",
                         help="Validate and write a tiny offline mock bundle")
    p_forge.add_argument("--teacher", default=None, metavar="URL",
                         help="Optional OpenAI-compatible teacher URL for expansion")
    p_forge.add_argument("--no-teacher", action="store_true",
                         help="Disable teacher expansion (default)")
    p_forge.add_argument("--model", default=None, help="Host model override")
    p_forge.add_argument("--profile", default=None,
                         help="Existing host_profile.pt or profile directory")
    p_forge.add_argument("--device",
                         default="cuda:0" if torch.cuda.is_available() else "cpu")
    p_forge.add_argument("--rank", type=int, default=32)
    p_forge.add_argument("--sensor-steps", type=int, default=300)
    p_forge.add_argument("--teacher-model", default="teacher")
    p_forge.add_argument("--teacher-count", type=int, default=45)

    p_install = sub.add_parser(
        "install",
        help="Validate, mount, and auto-register an ONB cartridge bundle",
    )
    p_install.add_argument(
        "source",
        help="Local bundle directory or Hugging Face repo ID "
             "(e.g. jrvr16f84/onb-cad-copilot-qwen2.5-1.5b-instruct)",
    )
    p_install.add_argument(
        "--spec", dest="spec_path", default=None,
        help="Optional pinned cartridge.yaml (required for snapshots without one)",
    )
    p_install.add_argument(
        "--revision", default=None,
        help="Pinned commit SHA or tag (must match cartridge.yaml when present)",
    )
    p_install.add_argument(
        "--registry", dest="registry_path", default=None,
        help="Capability-router SQLite registry path (default ~/.onb/registry.db)",
    )
    p_install.add_argument("--repo-type", default="model",
                           help="Hugging Face repo type (default: model)")
    p_install.add_argument("--local-dir", default=None,
                           help="Optional local download directory for HF snapshots")
    p_install.add_argument("--cache-dir", default=None,
                           help="Optional Hugging Face cache directory")
    p_install.add_argument("--token", default=None,
                           help="Optional Hugging Face access token")
    p_install.add_argument("--dry-run", action="store_true",
                           help="Validate and report without writing the registry")
    p_install.add_argument("--json", action="store_true",
                           help="Emit a machine-readable JSON summary")
    p_install.add_argument("--allow-unsigned", action="store_true",
                           help="Development override: allow unsigned permission manifests")
    p_install.add_argument("--trusted-key", action="append", default=None,
                           help="Optional trusted Ed25519 public key hex (repeatable)")

    p_keygen = sub.add_parser(
        "permissions-keygen",
        help="Generate an Ed25519 keypair for signing cartridge.yaml manifests",
    )
    p_keygen.add_argument("--out-dir", required=True,
                          help="Directory for onb_signing_key.pem and onb_signing_key.pub")
    p_keygen.add_argument("--force", action="store_true", help="Overwrite existing key files")
    p_keygen.add_argument("--key-id", default="onb-local")

    p_sign = sub.add_parser(
        "permissions-sign",
        help="Sign (or re-sign) a cartridge.yaml permission manifest with Ed25519",
    )
    p_sign.add_argument("spec", help="Path to cartridge.yaml")
    p_sign.add_argument("--key", required=True, help="Ed25519 private key PEM file")
    p_sign.add_argument("--out", default=None, help="Output path (default: in place)")
    p_sign.add_argument("--key-id", default=None, help="Optional key identifier label")
    p_sign.add_argument("--permissions", default=None,
                        help="Optional JSON permissions mapping to set before signing")

    p_trace = sub.add_parser(
        "trace",
        help="Inspect onb trace JSONL audit records (read-only)",
    )
    p_trace.add_argument("path", help="Path to trace JSONL file")
    p_trace.add_argument("--limit", type=int, default=50)
    p_trace.add_argument("--json", action="store_true", help="Emit raw JSON records")

    p_replay = sub.add_parser(
        "replay",
        help="Replay saved onb trace JSONL against new thresholds/policy on CPU",
    )
    p_replay.add_argument("trace", help="Path to trace JSONL file")
    p_replay.add_argument("--thresholds", default=None,
                          help="JSON file with threshold/probe config")
    p_replay.add_argument("--policy-json", default=None,
                          help="JSON file with updated SQLite-style policy rules")
    p_replay.add_argument("--labels", default=None,
                          help="Optional JSON ground-truth labels by turn_id/prompt_hash")
    p_replay.add_argument("--out", default=None, help="Write diff JSON report")
    p_replay.add_argument("--json", action="store_true", help="Print diff JSON")
    p_replay.add_argument("--fail-on-regression", action="store_true",
                          help="Exit code 2 when new regressions are detected")

    p_port = sub.add_parser(
        "port",
        help="One-command cross-family ONB porting (re-fit semantic sensors at 45-75%% depth)",
    )
    p_port.add_argument("cartridge", help="Path to source cartridge.yaml or bundle directory")
    p_port.add_argument("--target-model", required=True, help="Target Hugging Face model ID/path")
    p_port.add_argument("--out", required=True, help="Output directory for the ported bundle")
    p_port.add_argument("--fixtures-dir", default=None,
                        help="Optional directory containing port_data.json labelled splits")
    p_port.add_argument("--sensors", default=None,
                        help="Comma-separated sensor names (default: all in cartridge.yaml)")
    p_port.add_argument("--schema", default=None,
                        help="Optional Constrained JSON schema path to preserve")
    p_port.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p_port.add_argument("--dtype", choices=list(_DTYPE_MAP.keys()), default=None)
    p_port.add_argument("--target-layers", default=None,
                        help="Comma-separated candidate read layer override")
    p_port.add_argument("--batch-size", type=int, default=32)
    p_port.add_argument("--signing-key", default=None,
                        help="Optional Ed25519 private key PEM to sign the ported manifest")
    p_port.add_argument("--key-id", default=None)
    p_port.add_argument("--allow-gate-failure", action="store_true",
                        help="Write the port report even when forge gates fail (not recommended)")

    p_init = sub.add_parser(
        "init-bundle",
        help="Scaffold a ready-to-build third-party cartridge directory",
    )
    p_init.add_argument("out_dir", help="Output directory for the scaffold")
    p_init.add_argument("--bundle-id", default="my_bundle")
    p_init.add_argument("--name", default=None)
    p_init.add_argument("--host-model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p_init.add_argument("--host-family", default=None)
    p_init.add_argument("--d-model", type=int, default=1536)
    p_init.add_argument("--num-layers", type=int, default=28)
    p_init.add_argument("--read-layer", type=int, default=16)
    p_init.add_argument("--hf-repo-id", default=None)
    p_init.add_argument("--signing-key", default=None)
    p_init.add_argument("--key-id", default=None)
    p_init.add_argument("--force", action="store_true")

    p_fb = sub.add_parser(
        "feedback",
        help="Curate onb trace borderline/misrouted/FP turns into regression candidates",
    )
    p_fb.add_argument("trace", help="Path to onb trace JSONL")
    p_fb.add_argument("--eval-fixtures", action="append", required=True,
                      help="Frozen eval/test fixture path or glob (repeatable)")
    p_fb.add_argument("--out", default=None, help="Output JSON report path")
    p_fb.add_argument("--borderline", type=float, default=0.45)
    p_fb.add_argument("--include-prompt", action="store_true")
    p_fb.add_argument("--allow-unredacted", action="store_true")

    return parser


def _load_prompts(path: str) -> list[str]:
    """Loads one prompt per line (blank lines ignored)."""
    with open(path, "r") as f:
        return [line.strip() for line in f if line.strip()]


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
        key_prompts = _load_prompts(args.key_prompts_file) if args.key_prompts_file else None
        cartridge = train_cartridge(
            runtime,
            args.module_id,
            _load_facts(args.data),
            rank=args.rank,
            steps=args.steps,
            lr=args.lr,
            concept_weight=args.concept_weight,
            key_prompts=key_prompts,
            key_prototypes=args.key_prototypes,
            contrastive_margin=args.contrastive_margin,
            key_slots=[int(s) for s in args.key_slots.split(",")] if args.key_slots else None,
        )
        save_nmod(cartridge, args.out)
        print(f"Trained cartridge '{cartridge.module_id}' -> {args.out} "
              f"(rank={cartridge.rank}, slots={cartridge.n_slots}, keys={cartridge.manifest.get('n_keys')})")

    elif args.cmd == "adapt":
        modes = [args.anchor_only, args.unembed_align, args.prompt_only, args.soft_kl]
        if sum(bool(m) for m in modes) > 1:
            raise ValueError("Specify only one of --anchor-only / --unembed-align / --prompt-only / --soft-kl.")
        data_free = args.anchor_only or args.unembed_align or args.prompt_only or args.soft_kl
        if not data_free and not args.data:
            raise ValueError("--data is required unless a data-free mode is set.")
        if data_free and not args.teacher_host:
            raise ValueError("Data-free modes require --teacher-host (the source Host A profile).")
        if (args.prompt_only or args.soft_kl) and not args.prompts_file:
            raise ValueError("--prompt-only / --soft-kl require --prompts-file (one prompt per line).")

        teacher_profile = teacher_model = teacher_tok = None
        probes = teacher_deltas = teacher_targets = teacher_data = None
        prompts = _load_prompts(args.prompts_file) if (args.prompt_only or args.soft_kl) else None
        if data_free:
            teacher_profile = load_host_profile(args.teacher_host, device=args.device)
            teacher_model_name = args.teacher_model or teacher_profile.model_name
            teacher_tok = AutoTokenizer.from_pretrained(teacher_model_name)
            if teacher_tok.pad_token is None:
                teacher_tok.pad_token = teacher_tok.eos_token
            teacher_model = AutoModelForCausalLM.from_pretrained(
                teacher_model_name, torch_dtype=_DTYPE_MAP[args.dtype]
            ).to(args.device)

        if args.anchor_only or args.prompt_only or args.soft_kl:
            teacher_runtime = ONBRuntime(
                teacher_model, teacher_tok, teacher_profile, device=args.device, eps=args.eps, gain=args.gain
            )
            teacher_runtime.mount(load_nmod(args.cartridge, device=args.device))
            if args.anchor_only:
                probes, teacher_deltas = collect_anchor_teacher_deltas(
                    teacher_runtime, ANCHOR_PROBES, max_probes=args.max_probes
                )
            elif args.prompt_only:
                teacher_targets = collect_prompt_teacher_completions(
                    teacher_runtime, prompts, max_new_tokens=args.max_new_tokens,
                )
            else:
                teacher_data = collect_teacher_topk(teacher_runtime, prompts, top_k=args.top_k)
            teacher_runtime.detach()
            del teacher_model, teacher_runtime
            teacher_model = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        profile = load_host_profile(args.host, device=args.device)
        model_name = args.model or profile.model_name
        tok = AutoTokenizer.from_pretrained(model_name)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=_DTYPE_MAP[args.dtype]).to(args.device)
        if data_free and _data_free_requires_shared_vocab(
            anchor_only=args.anchor_only, unembed_align=args.unembed_align,
            prompt_only=args.prompt_only, soft_kl=args.soft_kl,
        ) and tok.get_vocab() != teacher_tok.get_vocab():
            raise ValueError(
                "Anchor/unembed data-free modes require identical teacher/student tokenizers; "
                "use --prompt-only for cross-tokenizer re-seating, or provide labeled --data instead."
            )

        cartridge = load_nmod(args.cartridge, device=args.device)
        if args.unembed_align:
            slot_ids = [int(s) for s in args.slots.split(",")] if args.slots else None
            align_cartridge_unembedding(
                cartridge, teacher_profile, profile, teacher_model, model,
                ridge=args.ridge, gain=args.gain, slots=slot_ids, verbose=True,
            )
            mode = "unembedding alignment (data-free, closed-form)"
        else:
            runtime = ONBRuntime(model, tok, profile, device=args.device, eps=args.eps, gain=args.gain)
            if args.anchor_only:
                adapt_cartridge_anchor_only(
                    runtime, cartridge, probes, teacher_deltas,
                    steps=args.steps, lr=args.lr, loss_type=args.loss, top_k=args.top_k,
                )
                mode = "anchor-only distillation (no private facts)"
            elif args.prompt_only:
                adapt_cartridge_prompt_only(
                    runtime, cartridge, prompts, teacher_targets, steps=args.steps, lr=args.lr,
                )
                mode = "prompt-only distillation (Host A pseudo-labels, no targets)"
            elif args.soft_kl:
                adapt_cartridge_soft_kl(
                    runtime, cartridge, teacher_data, steps=args.steps, lr=args.lr,
                    temperature=args.soft_temperature, ce_weight=args.soft_ce_weight,
                )
                mode = "soft-KL distillation (Host A top-k logits, no targets)"
            else:
                adapt_cartridge(runtime, cartridge, _load_facts(args.data), steps=args.steps, lr=args.lr)
                mode = "labeled facts"

        out = args.out or args.cartridge
        save_nmod(cartridge, out)
        print(f"Adapted cartridge -> {out} via {mode} (keys & down.weight frozen; up.weight re-seated)")

    elif args.cmd == "serve":
        import os as _os
        api_key = args.api_key or _os.environ.get(args.api_key_env or "ONB_SERVE_API_KEY")
        if args.cartridge:
            import json as _json
            from pathlib import Path as _Path
            from .serve_runtime import ONBServeRuntime, serve_runtime

            spec_paths = {}
            for sp in (args.spec or []):
                p = _Path(sp).resolve()
                spec_paths[p.parent.name] = p
            schemas = {}
            for sp in (args.schema or []):
                p = _Path(sp)
                schemas[p.stem] = _json.loads(p.read_text(encoding="utf-8"))
            import os as _os
            from .permissions import parse_revoked_keys

            api_key = args.api_key or _os.environ.get(args.api_key_env or "ONB_SERVE_API_KEY")
            rt = ONBServeRuntime.from_bundles(
                args.cartridge,
                spec_paths=spec_paths or None,
                host_model=args.host_model,
                device=args.device,
                use_chat_template=not args.raw_prompt,
                allow_unsigned=bool(args.allow_unsigned),
                trusted_public_keys=args.trusted_key,
                revoked_public_keys=parse_revoked_keys(
                    " ".join(args.revoked_key or [])
                ) if args.revoked_key else None,
                schemas=schemas or None,
                trace_path=args.trace_file,
            )
            rt.api_key = api_key
            rt.max_body_bytes = int(args.max_body_bytes)
            rt.rate_limit_per_min = int(args.rate_limit_per_min)
            print(f"ONB local server listening on http://{args.host}:{args.port} "
                  f"({len(rt.bundles)} cartridges, grammar_precompile="
                  f"{rt.grammar_precompile.get('precompiled')}, "
                  f"auth={'on' if api_key else 'off'})")
            serve_runtime(rt, host=args.host, port=args.port, api_key=api_key)
        else:
            if not args.bundle:
                raise SystemExit("onb serve requires --bundle or --cartridge")
            from .server import serve_bundle

            serve_bundle(
                bundle=args.bundle,
                host_model=args.host_model,
                host=args.host,
                port=args.port,
                device=args.device,
                output_dir=args.output_dir,
                use_chat_template=not args.raw_prompt,
                upstream_url=args.upstream_url,
                upstream_api_key_env=args.upstream_api_key_env,
                upstream_model=args.upstream_model,
                api_key=api_key if "api_key" in locals() else None,
            )

    elif args.cmd == "forge":
        from .forge import main as forge_main

        argv = [args.spec]
        if args.out:
            argv += ["--out", args.out]
        if args.dry_run:
            argv.append("--dry-run")
        if args.teacher:
            argv += ["--teacher", args.teacher]
        if args.no_teacher:
            argv.append("--no-teacher")
        if args.model:
            argv += ["--model", args.model]
        if args.profile:
            argv += ["--profile", args.profile]
        if args.device:
            argv += ["--device", args.device]
        if args.rank is not None:
            argv += ["--rank", str(args.rank)]
        if args.sensor_steps is not None:
            argv += ["--sensor-steps", str(args.sensor_steps)]
        if args.teacher_model:
            argv += ["--teacher-model", args.teacher_model]
        if args.teacher_count is not None:
            argv += ["--teacher-count", str(args.teacher_count)]
        rc = forge_main(argv)
        if rc:
            raise SystemExit(rc)

    elif args.cmd == "install":
        from .install import install_cli

        install_cli(
            args.source,
            revision=args.revision,
            spec_path=args.spec_path,
            registry_path=args.registry_path,
            repo_type=args.repo_type,
            local_dir=args.local_dir,
            cache_dir=args.cache_dir,
            token=args.token,
            dry_run=args.dry_run,
            json_output=args.json,
            allow_unsigned=args.allow_unsigned,
            trusted_public_keys=args.trusted_key,
        )

    elif args.cmd == "permissions-keygen":
        from .permissions import generate_keypair

        out_dir = __import__("pathlib").Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        key_path = out_dir / "onb_signing_key.pem"
        pub_path = out_dir / "onb_signing_key.pub"
        if key_path.exists() and not args.force:
            raise SystemExit(f"refusing to overwrite existing key {key_path} (use --force)")
        pem, pub = generate_keypair()
        key_path.write_bytes(pem)
        try:
            key_path.chmod(0o600)
        except Exception:
            pass
        pub_path.write_text(pub + "\n", encoding="utf-8")
        print(json.dumps({"private_key": str(key_path), "public_key_file": str(pub_path), "public_key": pub,
                          "key_id": args.key_id}, indent=2))

    elif args.cmd == "permissions-sign":
        import yaml
        from pathlib import Path as _Path
        from .cartridge_yaml import dump_cartridge_yaml, validate_cartridge_yaml
        from .permissions import DEFAULT_PERMISSIONS, sign_manifest_dict

        spec_path = _Path(args.spec)
        raw = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise SystemExit("cartridge.yaml root must be a mapping")
        if args.permissions:
            raw["permissions"] = json.loads(args.permissions)
        elif not raw.get("permissions"):
            raw["permissions"] = dict(DEFAULT_PERMISSIONS)
        raw.pop("signature", None)
        norm_spec = validate_cartridge_yaml(raw)
        signed = sign_manifest_dict(norm_spec.to_dict(), args.key, key_id=args.key_id)
        final_spec = validate_cartridge_yaml(signed)
        out_path = _Path(args.out) if args.out else spec_path
        out_path.write_text(dump_cartridge_yaml(final_spec), encoding="utf-8")
        print(json.dumps({
            "signed": str(out_path),
            "public_key": signed["signature"]["public_key"],
            "payload_sha256": signed["signature"]["payload_sha256"],
        }, indent=2))

    elif args.cmd == "trace":
        from .trace import load_trace_records

        rows = load_trace_records(args.path)
        if args.json:
            print(json.dumps(rows[-args.limit:], indent=2))
        else:
            print(f"trace events: {len(rows)} (showing last {min(args.limit, len(rows))})")
            for row in rows[-args.limit:]:
                print(json.dumps({
                    "turn_id": row.get("turn_id"),
                    "event": row.get("event"),
                    "route": row.get("route"),
                    "security_override": row.get("security_override"),
                    "backend_selected": row.get("backend_selected"),
                    "permission_check": row.get("permission_check"),
                    "tool_executed": row.get("tool_executed"),
                    "latencies_ms": row.get("latencies_ms"),
                    "prompt_tokens_added": row.get("prompt_tokens_added"),
                }, sort_keys=True))

    elif args.cmd == "replay":
        from .replay import main as replay_main

        replay_argv = [args.trace]
        if args.thresholds:
            replay_argv += ["--thresholds", args.thresholds]
        if args.policy_json:
            replay_argv += ["--policy-json", args.policy_json]
        if args.labels:
            replay_argv += ["--labels", args.labels]
        if args.out:
            replay_argv += ["--out", args.out]
        if args.json:
            replay_argv.append("--json")
        if args.fail_on_regression:
            replay_argv.append("--fail-on-regression")
        rc = replay_main(replay_argv)
        if rc:
            raise SystemExit(rc)

    elif args.cmd == "port":
        from .port import main as port_main

        port_argv = [args.cartridge, "--target-model", args.target_model, "--out", args.out]
        if args.fixtures_dir:
            port_argv += ["--fixtures-dir", args.fixtures_dir]
        if args.sensors:
            port_argv += ["--sensors", args.sensors]
        if args.schema:
            port_argv += ["--schema", args.schema]
        if args.device:
            port_argv += ["--device", args.device]
        if args.dtype:
            port_argv += ["--dtype", args.dtype]
        if args.target_layers:
            port_argv += ["--target-layers", args.target_layers]
        if args.batch_size:
            port_argv += ["--batch-size", str(args.batch_size)]
        if args.signing_key:
            port_argv += ["--signing-key", args.signing_key]
        if args.key_id:
            port_argv += ["--key-id", args.key_id]
        if args.allow_gate_failure:
            port_argv.append("--allow-gate-failure")
        rc = port_main(port_argv)
        if rc:
            raise SystemExit(rc)

    elif args.cmd == "init-bundle":
        from .scaffold import main as scaffold_main

        init_argv = [args.out_dir, "--bundle-id", args.bundle_id,
                     "--host-model", args.host_model, "--d-model", str(args.d_model),
                     "--num-layers", str(args.num_layers), "--read-layer", str(args.read_layer)]
        if args.name:
            init_argv += ["--name", args.name]
        if args.host_family:
            init_argv += ["--host-family", args.host_family]
        if args.hf_repo_id:
            init_argv += ["--hf-repo-id", args.hf_repo_id]
        if args.signing_key:
            init_argv += ["--signing-key", args.signing_key]
        if args.key_id:
            init_argv += ["--key-id", args.key_id]
        if args.force:
            init_argv.append("--force")
        rc = scaffold_main(init_argv)
        if rc:
            raise SystemExit(rc)

    elif args.cmd == "feedback":
        from .feedback import main as feedback_main

        fb_argv = [args.trace, "--borderline", str(args.borderline)]
        for path in args.eval_fixtures:
            fb_argv += ["--eval-fixtures", path]
        if args.out:
            fb_argv += ["--out", args.out]
        if args.include_prompt:
            fb_argv.append("--include-prompt")
        if args.allow_unredacted:
            fb_argv.append("--allow-unredacted")
        rc = feedback_main(fb_argv)
        if rc:
            raise SystemExit(rc)


if __name__ == "__main__":
    main()
