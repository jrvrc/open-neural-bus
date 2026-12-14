"""Train an ONB portable MoE cartridge for ARC-Easy using the standardized z-bus.

This is the generic, host-agnostic path (not a bespoke sidecar): the expert lives in the
canonical ``z`` space via :class:`onb.portable_interface.PortableMoEBlock`, and the artifact is a
:class:`onb.portable_bundle.PortableMoEBundle` keyed by host fingerprint with a per-host
``HostInterface`` adapter.  Only a ``z -> z`` expert + router are task-trained; the interface and a
distilled base expert keep the host faithful (neutral FFN-delta anchor).  Teacher targets are the
donor's softmax over A/B/C/D (no ground-truth labels).

Because the expert is a ``z -> z`` function and the only host-specific parts are the interface
adapter, the same cartridge can be re-seated on any host for which an adapter is (or can be) fit.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F

from onb.arch import get_hidden_layers
from onb.portable_bundle import PortableFFN, PortableMoEBundle, host_fingerprint
from onb.portable_interface import PortableMoEBlock

from moe_expert_ablation import load_model, resolve_device, target_id
from moe_layer_bank_transplant import CALIBRATION_TEXTS, load_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--donor", default="allenai/OLMoE-1B-7B-0924")
    parser.add_argument("--recipient", default="Xiaojian9992024/SmolMoE-4x360M")
    parser.add_argument("--dataset", default="allenai/ai2_arc")
    parser.add_argument("--config", default="ARC-Easy")
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--eval-split", default="validation")
    parser.add_argument("--train-limit", type=int, default=512)
    parser.add_argument("--eval-limit", type=int, default=100)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--k-z", type=int, default=256)
    parser.add_argument("--expert-hidden", type=int, default=1024)
    parser.add_argument("--base-steps", type=int, default=1500)
    parser.add_argument("--base-capture-limit", type=int, default=128)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr-expert", type=float, default=1e-3)
    parser.add_argument("--lr-router", type=float, default=3e-3)
    parser.add_argument("--base-lr", type=float, default=1e-3)
    parser.add_argument("--anchor-weight", type=float, default=10.0)
    parser.add_argument("--route-weight", type=float, default=5.0)
    parser.add_argument("--expert-init-bias", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", default="/tmp/moe_portable_arc")
    parser.add_argument("--no-control", action="store_true")
    return parser.parse_args()


def _letter_ids(tokenizer, device: torch.device) -> List[int]:
    return [target_id(tokenizer, letter) for letter in "ABCD"]


@torch.no_grad()
def collect_donor_letter_probs(donor, tokenizer, rows: Sequence[Dict], device) -> torch.Tensor:
    ids = _letter_ids(tokenizer, device)
    probs: List[torch.Tensor] = []
    donor.eval()
    for row in rows:
        enc = tokenizer(row["prompt"], return_tensors="pt").to(device)
        logits = donor(**enc).logits[0, -1].float()
        probs.append(torch.softmax(logits[ids], dim=-1).cpu())
    return torch.stack(probs)


@torch.no_grad()
def evaluate(model, tokenizer, rows: Sequence[Dict], device, letters_only: bool) -> float:
    model.eval()
    ids = _letter_ids(tokenizer, device)
    correct = 0
    for row in rows:
        enc = tokenizer(row["prompt"], return_tensors="pt").to(device)
        logits = model(**enc).logits[0, -1].float()
        if letters_only:
            restricted = logits[ids]
            predicted = ids[int(restricted.argmax().item())]
        else:
            predicted = int(logits.argmax().item())
        correct += int(predicted == target_id(tokenizer, row["answer"]))
    return correct / max(1, len(rows))


@torch.no_grad()
def capture_mlp_io(recipient, tokenizer, layer, texts, device) -> Tuple[torch.Tensor, torch.Tensor]:
    store: Dict[str, List[torch.Tensor]] = {"x": [], "y": []}

    def hook(module, inputs, output):
        store["x"].append(inputs[0].detach().float().reshape(-1, inputs[0].shape[-1]))
        out = output[0] if isinstance(output, tuple) else output
        store["y"].append(out.detach().float().reshape(-1, out.shape[-1]))

    handle = layer.mlp.register_forward_hook(hook)
    try:
        for text in texts:
            enc = tokenizer(text, return_tensors="pt").to(device)
            recipient(**enc)
    finally:
        handle.remove()
    return torch.cat(store["x"], dim=0), torch.cat(store["y"], dim=0)


def distill_base(ffn: PortableFFN, x: torch.Tensor, y: torch.Tensor, steps: int, lr: float) -> float:
    for p in ffn.parameters():
        p.requires_grad_(True)
    optimizer = torch.optim.AdamW(ffn.parameters(), lr=lr)
    scale = float(y.var().item()) + 1e-6
    loss = torch.tensor(float("nan"))
    for _ in range(steps):
        optimizer.zero_grad()
        loss = F.mse_loss(ffn(x), y) / scale
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ffn.parameters(), 1.0)
        optimizer.step()
    return float(loss.item())


def train_cartridge(
    block: PortableMoEBlock,
    ffn: PortableFFN,
    recipient,
    tokenizer,
    rows: Sequence[Dict],
    teacher_probs: torch.Tensor,
    x_neutral: torch.Tensor,
    y_neutral: torch.Tensor,
    args: argparse.Namespace,
    device: torch.device,
) -> List[Dict]:
    expert = block.bank.experts[-1]
    for p in block.parameters():
        p.requires_grad_(False)
    for p in expert.parameters():
        p.requires_grad_(True)
    for p in block.router.parameters():
        p.requires_grad_(True)
    optimizer = torch.optim.AdamW(
        [
            {"params": list(expert.parameters()), "lr": args.lr_expert},
            {"params": list(block.router.parameters()), "lr": args.lr_router},
        ]
    )
    letter_ids = _letter_ids(tokenizer, device)
    neutral_target = torch.zeros(x_neutral.shape[0], dtype=torch.long, device=device)
    scale = float(y_neutral.var().item()) + 1e-6
    z_neutral = block.interface.encode(x_neutral)
    history: List[Dict] = []
    for step in range(args.steps):
        indices = [
            (step * args.batch_size + offset) % len(rows)
            for offset in range(args.batch_size)
        ]
        enc = tokenizer(
            [rows[i]["prompt"] for i in indices],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to(device)
        captured: Dict[str, torch.Tensor] = {}
        handle = ffn.register_forward_hook(
            lambda m, inputs, output: captured.__setitem__("x", inputs[0].detach())
        )
        optimizer.zero_grad()
        student = recipient(**enc).logits[:, -1].float()[:, letter_ids]
        handle.remove()
        teacher = teacher_probs[indices].to(device)
        kl = F.kl_div(F.log_softmax(student, dim=-1), teacher, reduction="batchmean")
        anchor = F.mse_loss(ffn(x_neutral), y_neutral) / scale
        z_task = block.interface.encode(captured["x"][:, -1])
        route = F.cross_entropy(block.router(z_neutral), neutral_target) + F.cross_entropy(
            block.router(z_task), torch.ones(z_task.shape[0], dtype=torch.long, device=device)
        )
        loss = kl + args.anchor_weight * anchor + args.route_weight * route
        if step == 0:
            print(
                f"diag step1: student_finite={torch.isfinite(student).all().item()} "
                f"kl={float(kl):.4f} anchor={float(anchor):.4f} route={float(route):.4f}",
                flush=True,
            )
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step+1}: kl={float(kl)}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(expert.parameters()) + list(block.router.parameters()), 1.0)
        optimizer.step()
        if step == 0 or (step + 1) % 50 == 0:
            record = {"step": step + 1, "loss": float(loss.item()), "kl": float(kl.item())}
            history.append(record)
            print(f"step {step+1}/{args.steps} loss={record['loss']:.4f} kl={record['kl']:.4f}", flush=True)
    return history


def run_variant(
    block: PortableMoEBlock,
    ffn: PortableFFN,
    recipient,
    tokenizer,
    train_rows,
    eval_rows,
    teacher_probs,
    x_neutral,
    y_neutral,
    args,
    device,
) -> Dict:
    history = train_cartridge(
        block, ffn, recipient, tokenizer, train_rows, teacher_probs,
        x_neutral, y_neutral, args, device,
    )
    full = evaluate(recipient, tokenizer, eval_rows, device, letters_only=False)
    letters = evaluate(recipient, tokenizer, eval_rows, device, letters_only=True)
    print(f"variant: full={full*100:.1f}% letters={letters*100:.1f}%", flush=True)
    return {"full": full, "letters": letters, "history": history}


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    t0 = time.time()

    train_rows = load_rows(args, args.train_split, args.train_limit)
    eval_rows = load_rows(args, args.eval_split, args.eval_limit)
    print(f"ARC-Easy train={len(train_rows)} eval={len(eval_rows)} layer={args.layer}", flush=True)

    donor_tok, donor = load_model(args.donor, True)
    donor_device = resolve_device(donor)
    teacher_probs = collect_donor_letter_probs(donor, donor_tok, train_rows, donor_device)
    print(f"teacher probs={tuple(teacher_probs.shape)} mean_max={float(teacher_probs.max(-1).values.mean()):.3f}", flush=True)
    del donor
    gc.collect()
    torch.cuda.empty_cache()

    recipient_tok, recipient = load_model(args.recipient, False)
    recipient = recipient.float()
    recipient_tok.padding_side = "left"
    device = resolve_device(recipient)
    layers = get_hidden_layers(recipient)
    layer = layers[args.layer]
    print(f"recipient hidden={recipient.config.hidden_size} layers={len(layers)} device={device}", flush=True)

    before_full = evaluate(recipient, recipient_tok, eval_rows, device, letters_only=False)
    before_letters = evaluate(recipient, recipient_tok, eval_rows, device, letters_only=True)
    print(f"recipient before full={before_full*100:.1f}% letters={before_letters*100:.1f}%", flush=True)

    x_neutral, y_neutral = capture_mlp_io(
        recipient, recipient_tok, layer, CALIBRATION_TEXTS, device
    )
    base_texts = CALIBRATION_TEXTS + [
        train_rows[i]["prompt"] for i in range(min(args.base_capture_limit, len(train_rows)))
    ]
    x_base, y_base = capture_mlp_io(recipient, recipient_tok, layer, base_texts, device)
    print(
        f"base capture rows={x_base.shape[0]} neutral rows={x_neutral.shape[0]}",
        flush=True,
    )
    block = PortableMoEBlock(
        d_host=recipient.config.hidden_size,
        k_z=args.k_z,
        n_experts=1,
        expert_hidden=args.expert_hidden,
    )
    with torch.no_grad():
        block.interface.from_z.weight.zero_()
        block.interface.from_z.bias.zero_()
    ffn = PortableFFN(block).to(device)
    layer.mlp = ffn
    base_loss = distill_base(ffn, x_base, y_base, args.base_steps, args.base_lr)
    base_full = evaluate(recipient, recipient_tok, eval_rows, device, letters_only=False)
    base_letters = evaluate(recipient, recipient_tok, eval_rows, device, letters_only=True)
    print(f"base distill loss={base_loss:.4f} full={base_full*100:.1f}% letters={base_letters*100:.1f}%", flush=True)

    host_fp = host_fingerprint(recipient.config)
    result: Dict = {
        "config": vars(args),
        "host_fingerprint": host_fp,
        "before": {"full": before_full, "letters": before_letters},
        "base": {"full": base_full, "letters": base_letters, "loss": base_loss},
    }

    block.add_expert(init_bias=args.expert_init_bias)
    main = run_variant(
        block, ffn, recipient, recipient_tok, train_rows, eval_rows, teacher_probs,
        x_neutral, y_neutral, args, device,
    )
    result["main"] = main
    bundle = PortableMoEBundle.from_block(block, host_fp=host_fp, layer_index=args.layer)
    bundle.save(args.out_dir + "/bundle")
    result["bundle"] = args.out_dir + "/bundle"

    if not args.no_control:
        block.remove_expert(len(block.bank) - 1)
        block.add_expert(init_bias=args.expert_init_bias)
        gen = torch.Generator().manual_seed(args.seed + 1)
        shuffled = teacher_probs[torch.randperm(len(teacher_probs), generator=gen)]
        control = run_variant(
            block, ffn, recipient, recipient_tok, train_rows, eval_rows, shuffled,
            x_neutral, y_neutral, args, device,
        )
        result["shuffled_teacher_control"] = control

    result["elapsed_s"] = time.time() - t0
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(args.out_dir) / "metrics.json", "w") as handle:
        json.dump(result, handle, indent=2)
    print(f"saved {args.out_dir}/metrics.json + bundle in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
