"""Train a base portable FFN, then run the ONB conformance gate before/after mounting it.

Cartridges are trained on the **original** host and evaluated, then the portable bundle is mounted
at the same layer and the same cartridges are evaluated again.  This is the cross-mount gate: a
portable replacement must not lose Solo A/B or 2-hop recall relative to the original host.
"""

from __future__ import annotations

import argparse
import random
import time
from typing import List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from onb import ONBRuntime, calibrate_host, save_nmod, train_cartridge
from onb.eval import evaluate_conformance
from onb.portable_bundle import (
    PortableMoEConfig,
    PortableMoEBundle,
    host_fingerprint,
)
from onb.portable_interface import PortableMoEBlock
from onb.trainer import auto_calibrate_threshold

from kaggle_portable_ffn_smoke import (
    PortableFFN,
    capture_teacher,
    distill,
    find_qwen,
    measure_ppl,
)


def build_tasks(tok) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]], list]:
    entities = ["Vaelor", "Kaelen", "Zorath", "Lyris", "Draven", "Nyssa",
                "Torin", "Selene", "Galen", "Mirek", "Astrid", "Corvus"]
    c_pool = [" France", " Japan", " Brazil", " Egypt", " Canada", " Italy",
              " India", " Spain", " Norway", " Greece", " Mexico", " Poland", " China", " Germany"]
    w_pool = [" Red", " Blue", " Green", " Black", " White", " Gold",
              " Silver", " Pink", " Brown", " Gray", " Yellow", " Orange", " Purple", " Iron"]
    countries = [c for c in c_pool if len(tok.encode(c, add_special_tokens=False)) == 1][:12]
    codes = [w for w in w_pool if len(tok.encode(w, add_special_tokens=False)) == 1][:12]
    facts_a = [(f"The homeland of {e} is", c) for e, c in zip(entities, countries)]
    facts_b = [(f"The vault code for{c} is", w) for c, w in zip(countries, codes)]
    hops = [(pa, a.strip(), b.strip()) for (pa, a), (_, b) in zip(facts_a, facts_b)]
    return facts_a, facts_b, hops


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--layer", type=int, default=-1)
    parser.add_argument("--k-z", type=int, default=512)
    parser.add_argument("--expert-hidden", type=int, default=1024)
    parser.add_argument("--steps-distill", type=int, default=3000)
    parser.add_argument("--lr-distill", type=float, default=1e-3)
    parser.add_argument("--steps-cartridge", type=int, default=250)
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--bundle-out", default="/kaggle/working/onb-portable-ffn")
    parser.add_argument("--state-out", default="")
    parser.add_argument("--cartridge-dir", default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tag = "1.5b" if "1.5" in args.model else "0.5b"
    model_path = find_qwen(tag, args.model)
    print(f"Loading {model_path} on {device} ...", flush=True)

    tok = AutoTokenizer.from_pretrained(model_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.float32).to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)

    facts_a, facts_b, hops = build_tasks(tok)
    base_ppl = measure_ppl(model, tok, device)
    print(f"tasks: {len(facts_a)} A / {len(facts_b)} B / {len(hops)} hops | base PPL={base_ppl:.2f}", flush=True)

    layer = model.model.layers[args.layer]
    original_mlp = layer.mlp
    t0 = time.time()
    x_neutral, y_neutral = capture_teacher(model, tok, layer, device)
    block = PortableMoEBlock(
        d_host=model.config.hidden_size,
        k_z=args.k_z,
        n_experts=1,
        expert_hidden=args.expert_hidden,
        hard_routing=True,
    )
    with torch.no_grad():
        block.interface.from_z.weight.zero_()
        block.interface.from_z.bias.zero_()
    ffn = PortableFFN(block).to(device)
    layer.mlp = ffn
    for param in model.parameters():
        param.requires_grad_(False)
    for param in ffn.parameters():
        param.requires_grad_(True)

    removed_ppl = measure_ppl(model, tok, device)
    print(f"FFN removed PPL={removed_ppl:.2f} ({abs(removed_ppl-base_ppl)/base_ppl*100:.1f}%)", flush=True)
    distill_loss = distill(ffn, x_neutral, y_neutral, args.steps_distill, args.lr_distill, device)
    distilled_ppl = measure_ppl(model, tok, device)
    print(
        f"distilled: rel-MSE={distill_loss:.4f} PPL={distilled_ppl:.2f} "
        f"(drift {abs(distilled_ppl-base_ppl)/base_ppl*100:.2f}%) in {time.time()-t0:.1f}s",
        flush=True,
    )

    host_fp = host_fingerprint(model.config)
    config = PortableMoEConfig(
        d_host=model.config.hidden_size,
        k_z=args.k_z,
        n_experts=1,
        expert_hidden=args.expert_hidden,
        hard_routing=True,
        expert_kinds=["mlp"],
        layer_index=args.layer,
    )
    bundle = PortableMoEBundle(
        config=config,
        experts=block.bank.state_dict(),
        router=block.router.state_dict(),
        adapters={host_fp: block.interface.state_dict()},
    )
    bundle.save(args.bundle_out)
    if args.state_out:
        torch.save(
            {
                "k_z": args.k_z,
                "expert_hidden": args.expert_hidden,
                "n_experts": 1,
                "block": block.state_dict(),
                "x_neutral": x_neutral.cpu(),
            },
            args.state_out,
        )
    print(f"saved bundle to {args.bundle_out} (host_fp={host_fp})", flush=True)

    layer.mlp = original_mlp
    del ffn, block
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    profile = calibrate_host(
        model, tok, str(device), f"portable-{tag}", k_kernel=48, k_bus=256, n_slots=6
    )
    runtime = ONBRuntime(model, tok, profile, device=device, eps=0.25)
    cart_a = train_cartridge(
        runtime, "org.onb.homeland", facts_a,
        rank=args.rank, steps=args.steps_cartridge, lr=3e-3, batch_size=args.batch_size or None,
    )
    runtime.unmount("org.onb.homeland")
    cart_b = train_cartridge(
        runtime, "org.onb.vaultcode", facts_b,
        rank=args.rank, steps=args.steps_cartridge, lr=3e-3, batch_size=args.batch_size or None,
    )
    runtime.mount(cart_a)
    auto_calibrate_threshold(runtime)
    if args.cartridge_dir:
        save_nmod(cart_a, f"{args.cartridge_dir}/homeland.nmod")
        save_nmod(cart_b, f"{args.cartridge_dir}/vaultcode.nmod")

    evaluate_conformance(runtime, facts_a, facts_b, hops, f"Original host ({tag})")
    loaded = PortableMoEBundle.load(args.bundle_out, device=device)
    runtime.mount_portable_moe(loaded, host_fp=host_fp)
    assert runtime.portable_moe_mounted
    evaluate_conformance(runtime, facts_a, facts_b, hops, f"Portable FFN mounted ({tag})")
    runtime.unmount_portable_moe()
    print(f"total {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
