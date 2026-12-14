"""Train-recall probe: does the ARC cartridge actually store the 512 training pairs?

Mounts the saved real and shuffled-label control ``.nmod`` files on the same host and
scores the *training* prompts (letter-restricted argmax). If real >> control on the
training set, the delta genuinely stores associations (knowledge injection) and the
held-out failure is generalization, not storage.
"""

import argparse
import json
import os

import torch

from onb import ONBRuntime, calibrate_host, load_nmod
from onb.trainer import auto_calibrate_threshold

from moe_arc_cartridge import evaluate, load_frozen, load_rows


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--recipient", default="Xiaojian9992024/SmolMoE-4x360M")
    parser.add_argument("--nmod-dir", default="/out/moe_arc_cartridge")
    parser.add_argument("--real-nmod", default="arc_easy.nmod")
    parser.add_argument("--control-nmod", default="arc_easy_control.nmod")
    parser.add_argument("--dataset", default="allenai/ai2_arc")
    parser.add_argument("--config", default="ARC-Easy")
    parser.add_argument("--split", default="train")
    parser.add_argument("--limit", type=int, default=512)
    parser.add_argument("--canon-id", default="onb-arc-canon")
    parser.add_argument("--k-kernel", type=int, default=48)
    parser.add_argument("--k-bus", type=int, default=256)
    parser.add_argument("--n-slots", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
    parser.add_argument("--out", default="/out/moe_arc_cartridge/recall.json")
    return parser.parse_args()


@torch.no_grad()
def main():
    args = parse_args()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.float32 if args.dtype == "float32" else torch.bfloat16

    rows = load_rows(args.dataset, args.config, args.split, args.limit, args.seed)
    tok, model = load_frozen(args.recipient, device, dtype)
    prof = calibrate_host(
        model, tok, device, model_name=args.recipient,
        k_kernel=args.k_kernel, k_bus=args.k_bus, n_slots=args.n_slots,
        canon_id=args.canon_id,
    )
    runtime = ONBRuntime(model, tok, prof, device=device, eps=0.25)

    base = evaluate(runtime, rows, device)
    print(f"[{args.recipient}] TRAIN-SET before={base*100:.1f}% (n={len(rows)})", flush=True)

    result = {"recipient": args.recipient, "n": len(rows), "base": base}
    for name, fname in (("real", args.real_nmod), ("control", args.control_nmod)):
        path = os.path.join(args.nmod_dir, fname)
        cart = load_nmod(path, device=device)
        runtime.mount(cart)
        auto_calibrate_threshold(runtime)
        routed = evaluate(runtime, rows, device, force=False)
        forced = evaluate(runtime, rows, device, force=True)
        runtime.unmount(cart.module_id)
        result[name] = {"routed": routed, "forced": forced}
        print(
            f"[{args.recipient}] TRAIN-SET {name:7s} routed={routed*100:.1f}% "
            f"forced={forced*100:.1f}% (delta forced={100*(forced-base):+.1f} pts)",
            flush=True,
        )

    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
