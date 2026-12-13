"""Local CPU conformance check for the ONB-PortableMoE runtime mount.

Builds a base-only bundle from a saved 0.5B smoke state, trains the standard two cartridges
on the *original* host, evaluates conformance, mounts the portable FFN at the last decoder
layer, and evaluates again.  This is deliberately a reduced-step CPU run; the important
comparison is original host vs. portable host on identical cartridges.
"""

from __future__ import annotations

import argparse
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from onb import ONBRuntime, calibrate_host, train_cartridge
from onb.eval import evaluate_conformance
from onb.portable_bundle import (
    PortableMoEConfig,
    PortableMoEBundle,
    host_fingerprint,
)
from onb.trainer import auto_calibrate_threshold


def build_tasks(tok):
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


def base_bundle_from_state(state_path: str, model_config, layer_index: int = -1):
    state = torch.load(state_path, map_location="cpu", weights_only=True)
    block = state["block"]
    fp = host_fingerprint(model_config)
    experts = {
        key[len("bank."):]: value
        for key, value in block.items()
        if key.startswith("bank.experts.0.")
    }
    router = {
        key[len("router."):]: value[:1]
        for key, value in block.items()
        if key.startswith("router.")
    }
    interface = {
        key[len("interface."):]: value
        for key, value in block.items()
        if key.startswith("interface.")
    }
    config = PortableMoEConfig(
        d_host=int(model_config.hidden_size),
        k_z=int(state["k_z"]),
        n_experts=1,
        expert_hidden=int(state["expert_hidden"]),
        hard_routing=True,
        expert_kinds=["mlp"],
        layer_index=layer_index,
    )
    return PortableMoEBundle(config, experts, router, {fp: interface}), fp


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--state", default="/tmp/onb_ffn_smoke.pt")
    parser.add_argument("--bundle-out", default="/tmp/onb-portable-0.5b-base")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32)
    model.to(args.device)
    for param in model.parameters():
        param.requires_grad = False
    facts_a, facts_b, hops = build_tasks(tok)
    print(f"tasks: {len(facts_a)} A / {len(facts_b)} B / {len(hops)} hops", flush=True)

    profile = calibrate_host(
        model, tok, args.device, "qwen2.5-0.5b", k_kernel=48, k_bus=256, n_slots=6
    )
    runtime = ONBRuntime(model, tok, profile, device=args.device, eps=0.25)
    print(f"calibrated in {time.time() - t0:.1f}s", flush=True)

    cart_a = train_cartridge(
        runtime, "org.onb.homeland", facts_a,
        rank=args.rank, steps=args.steps, lr=3e-3, batch_size=args.batch_size,
    )
    runtime.unmount("org.onb.homeland")
    cart_b = train_cartridge(
        runtime, "org.onb.vaultcode", facts_b,
        rank=args.rank, steps=args.steps, lr=3e-3, batch_size=args.batch_size,
    )
    runtime.mount(cart_a)
    auto_calibrate_threshold(runtime)
    print(f"trained cartridges in {time.time() - t0:.1f}s", flush=True)

    evaluate_conformance(runtime, facts_a, facts_b, hops, "Host A original (0.5B)")
    bundle, fp = base_bundle_from_state(args.state, model.config, layer_index=-1)
    bundle.save(args.bundle_out)
    print(f"saved base-only bundle to {args.bundle_out} (host_fp={fp})", flush=True)

    runtime.mount_portable_moe(bundle, host_fp=fp)
    assert runtime.portable_moe_mounted
    evaluate_conformance(runtime, facts_a, facts_b, hops, "Host A portable FFN (0.5B)")
    runtime.unmount_portable_moe()
    print(f"total {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
