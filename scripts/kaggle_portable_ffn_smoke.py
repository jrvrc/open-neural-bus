"""Real-host FFN replacement smoke for the portable expert block.

Make-or-break for integration: replace the **last** Qwen2.5 (0.5B/1.5B) FFN with a portable block and
ask (a) can it reproduce the original FFN well enough to hold base PPL, and (b) can a second,
newly added expert learn novel facts without breaking that base?

Protocol:
  1. Freeze the host; capture the original last FFN's (input, output) on neutral PPL text.
  2. Replace ``layer.mlp`` with ``PortableFFN`` (returns the delta only, like the original FFN);
     zero the decoder so the block starts as a no-op. Measure the "FFN removed" PPL.
  3. Distill the block (adapter + one expert + decoder) to match the original FFN delta.
  4. Add a second expert (base expert + decoder frozen) and train the new expert + router +
     adapter on novel facts, anchored by (i) the neutral FFN delta and (ii) routing neutral
     tokens to the base expert.
  5. Report PPL drift and fact recall.

Usage:
    python scripts/kaggle_portable_ffn_smoke.py                    # full run
    python scripts/kaggle_portable_ffn_smoke.py --steps-distill 5 --steps-task 5  # local smoke
"""

from __future__ import annotations

import argparse
import glob
import math
import os
import random
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from onb.anchors import PPL_EVAL_TEXTS
from onb.portable_interface import PortableMoEBlock


MODEL_DEFAULT = "Qwen/Qwen2.5-0.5B"


def find_qwen(tag: str, fallback: str) -> str:
    for path in glob.glob("/kaggle/input/**/config.json", recursive=True):
        directory = os.path.dirname(path)
        if "qwen" in directory.lower() and tag in directory.lower() and "gguf" not in directory.lower():
            return directory
    return fallback


class PortableFFN(nn.Module):
    """Wraps a ``PortableMoEBlock`` as a drop-in FFN that returns only its delta."""

    def __init__(self, block: PortableMoEBlock):
        super().__init__()
        self.block = block

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z, probs = self.block.route(x)
        y = self.block.bank(z, self.block.combine_weights(probs))
        return self.block.interface.decode(y)


def build_tasks(tok, limit: int) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    entities = ["Vaelor", "Kaelen", "Zorath", "Lyris", "Draven", "Nyssa",
                "Torin", "Selene", "Galen", "Mirek", "Astrid", "Corvus"]
    c_pool = [" France", " Japan", " Brazil", " Egypt", " Canada", " Italy",
              " India", " Spain", " Norway", " Greece", " Mexico", " Poland", " China", " Germany"]
    w_pool = [" Red", " Blue", " Green", " Black", " White", " Gold",
              " Silver", " Pink", " Brown", " Gray", " Yellow", " Orange", " Purple", " Iron"]
    countries = [c for c in c_pool if len(tok.encode(c, add_special_tokens=False)) == 1]
    codes = [w for w in w_pool if len(tok.encode(w, add_special_tokens=False)) == 1]
    facts_a = [(f"The homeland of {e} is", c) for e, c in zip(entities, countries)]
    facts_b = [(f"The vault code for{c} is", w) for c, w in zip(countries, codes)]
    if limit:
        facts_a, facts_b = facts_a[:limit], facts_b[:limit]
    return facts_a, facts_b


@torch.no_grad()
def measure_ppl(model, tok, device: torch.device) -> float:
    nlls = []
    for text in PPL_EVAL_TEXTS:
        enc = tok(text, return_tensors="pt").to(device)
        nlls.append(float(model(**enc, labels=enc.input_ids).loss.item()))
    return math.exp(sum(nlls) / len(nlls))


@torch.no_grad()
def capture_teacher(model, tok, layer, device: torch.device):
    inputs, outputs = [], []

    def hook(module, args, output):
        inputs.append(args[0].detach())
        outputs.append(output.detach())

    handle = layer.mlp.register_forward_hook(hook)
    try:
        for text in PPL_EVAL_TEXTS:
            model(**tok(text, return_tensors="pt").to(device))
    finally:
        handle.remove()
    x = torch.cat([t.reshape(-1, t.shape[-1]) for t in inputs], dim=0)
    y = torch.cat([t.reshape(-1, t.shape[-1]) for t in outputs], dim=0)
    return x, y


def encode_facts(tok, facts, device: torch.device):
    prompts = [prompt for prompt, _ in facts]
    enc = tok(prompts, return_tensors="pt", padding=True)
    target_ids = torch.tensor(
        [tok.encode(target, add_special_tokens=False)[0] for _, target in facts],
        device=device,
    )
    return enc.input_ids.to(device), enc.attention_mask.to(device), target_ids


@torch.no_grad()
def recall(model, ids, mask, target_ids) -> float:
    pred = model(input_ids=ids, attention_mask=mask).logits[:, -1].argmax(dim=-1)
    return float((pred == target_ids).float().mean().item())


def trainable(module: nn.Module) -> List[nn.Parameter]:
    return [p for p in module.parameters() if p.requires_grad]


def distill(
    ffn: PortableFFN,
    x: torch.Tensor,
    y: torch.Tensor,
    steps: int,
    lr: float,
    device: torch.device,
) -> float:
    optimizer = torch.optim.AdamW(trainable(ffn), lr=lr)
    scale = float(y.var().item()) + 1e-6
    loss = torch.tensor(float("nan"))
    for _ in range(steps):
        optimizer.zero_grad()
        loss = F.mse_loss(ffn(x), y) / scale
        loss.backward()
        optimizer.step()
    return float(loss.item())


def train_task(
    ffn: PortableFFN,
    model,
    x_neutral: torch.Tensor,
    y_neutral: torch.Tensor,
    ids: torch.Tensor,
    mask: torch.Tensor,
    target_ids: torch.Tensor,
    z_task: torch.Tensor,
    steps: int,
    lr: float,
    lam_neutral: float,
    lam_route: float,
    lam_task_route: float,
    device: torch.device,
) -> dict:
    optimizer = torch.optim.AdamW(trainable(ffn), lr=lr)
    scale = float(y_neutral.var().item()) + 1e-6
    neutral_target = torch.zeros(x_neutral.shape[0], dtype=torch.long, device=device)
    task_target = torch.ones(z_task.shape[0], dtype=torch.long, device=device)
    last = {}
    for _ in range(steps):
        optimizer.zero_grad()
        task_ce = F.cross_entropy(
            model(input_ids=ids, attention_mask=mask).logits[:, -1], target_ids
        )
        neutral_mse = F.mse_loss(ffn(x_neutral), y_neutral) / scale
        z_neutral = ffn.block.interface.encode(x_neutral)
        route_ce = F.cross_entropy(ffn.block.router(z_neutral), neutral_target)
        route_task_ce = F.cross_entropy(ffn.block.router(z_task), task_target)
        loss = (
            task_ce
            + lam_neutral * neutral_mse
            + lam_route * route_ce
            + lam_task_route * route_task_ce
        )
        loss.backward()
        optimizer.step()
        last = {
            "task_ce": float(task_ce.item()),
            "neutral_mse": float(neutral_mse.item()),
            "route_ce": float(route_ce.item()),
            "route_task_ce": float(route_task_ce.item()),
        }
    return last


@torch.no_grad()
def task_last_z(ffn: PortableFFN, model, ids, mask) -> torch.Tensor:
    captured = []
    handle = ffn.register_forward_hook(
        lambda module, args, output: captured.append(args[0].detach())
    )
    try:
        model(input_ids=ids, attention_mask=mask)
    finally:
        handle.remove()
    return ffn.block.interface.encode(captured[0][:, -1])


@torch.no_grad()
def calibrate_router(ffn: PortableFFN, x_neutral: torch.Tensor, z_task: torch.Tensor) -> dict:
    router = ffn.block.router
    logits_n = router(ffn.block.interface.encode(x_neutral))
    logits_t = router(z_task)
    margin_n = (logits_n[:, 1] - logits_n[:, 0]).max()
    margin_t = (logits_t[:, 1] - logits_t[:, 0]).min()
    info = {
        "neutral_margin_max": float(margin_n),
        "task_margin_min": float(margin_t),
        "separable": bool(margin_n < margin_t),
    }
    if margin_n < margin_t:
        delta = (margin_n + margin_t) / 2
        router.proj.bias[1] -= delta
        info["bias_shift"] = float(delta)
    return info


@torch.no_grad()
def routing(ffn: PortableFFN, model, x_neutral: torch.Tensor, ids, mask) -> dict:
    z_neutral = ffn.block.interface.encode(x_neutral)
    neutral_expert0 = float(
        (ffn.block.router(z_neutral).argmax(dim=-1) == 0).float().mean().item()
    )
    captured = []
    handle = ffn.register_forward_hook(
        lambda module, args, output: captured.append(args[0].detach())
    )
    try:
        model(input_ids=ids, attention_mask=mask)
    finally:
        handle.remove()
    last = captured[0][:, -1]
    z_task = ffn.block.interface.encode(last)
    task_expert1 = float((ffn.block.router(z_task).argmax(dim=-1) == 1).float().mean().item())
    return {"neutral_expert0": neutral_expert0, "task_expert1": task_expert1}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.environ.get("ONB_PORTABLE_MODEL", MODEL_DEFAULT))
    parser.add_argument("--layer", type=int, default=-1)
    parser.add_argument("--k-z", type=int, default=256)
    parser.add_argument("--expert-hidden", type=int, default=512)
    parser.add_argument("--steps-distill", type=int, default=400)
    parser.add_argument("--steps-task", type=int, default=300)
    parser.add_argument("--lr-distill", type=float, default=1e-3)
    parser.add_argument("--lr-task", type=float, default=5e-4)
    parser.add_argument("--lam-neutral", type=float, default=1.0)
    parser.add_argument("--lam-route", type=float, default=0.5)
    parser.add_argument("--lam-task-route", type=float, default=0.0)
    parser.add_argument("--copy-base-expert", action="store_true")
    parser.add_argument("--limit-facts", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--distill-only", action="store_true")
    parser.add_argument("--freeze-adapter", action="store_true")
    parser.add_argument("--calibrate-router", action="store_true")
    parser.add_argument("--save-state", type=str, default="")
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

    layer = model.model.layers[args.layer]
    facts_a, facts_b = build_tasks(tok, args.limit_facts)
    ids, mask, targets = encode_facts(tok, facts_a + facts_b, device)
    n_a = len(facts_a)
    ids_a, mask_a, target_a = ids[:n_a], mask[:n_a], targets[:n_a]
    ids_b, mask_b, target_b = ids[n_a:], mask[n_a:], targets[n_a:]

    base_ppl = measure_ppl(model, tok, device)
    base_recall_a = recall(model, ids_a, mask_a, target_a)
    base_recall_b = recall(model, ids_b, mask_b, target_b)
    x_neutral, y_neutral = capture_teacher(model, tok, layer, device)
    print(
        f"Base: PPL={base_ppl:.2f} | recall A={base_recall_a*100:.1f}% "
        f"B={base_recall_b*100:.1f}% | teacher delta norm={y_neutral.norm(dim=-1).mean():.3f}",
        flush=True,
    )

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
    print(
        f"Replaced last FFN (zero decoder): PPL={removed_ppl:.2f} "
        f"(drift vs base {abs(removed_ppl-base_ppl)/base_ppl*100:.1f}%)",
        flush=True,
    )

    distill_loss = distill(ffn, x_neutral, y_neutral, args.steps_distill, args.lr_distill, device)
    distill_ppl = measure_ppl(model, tok, device)
    print(
        f"Distilled: rel-MSE={distill_loss:.4f} | PPL={distill_ppl:.2f} "
        f"(drift {abs(distill_ppl-base_ppl)/base_ppl*100:.2f}%)",
        flush=True,
    )

    if args.distill_only:
        return

    # Freeze the distilled base path, then grow one task expert.
    for param in block.bank.parameters():
        param.requires_grad_(False)
    for param in block.interface.from_z.parameters():
        param.requires_grad_(False)
    block.add_expert(init_bias=0.0)
    if args.copy_base_expert:
        with torch.no_grad():
            block.bank.experts[1].load_state_dict(block.bank.experts[0].state_dict())
            for param in block.bank.experts[1].parameters():
                param.add_(torch.randn_like(param) * 1e-3)
    for param in block.bank.experts[1].parameters():
        param.requires_grad_(True)
    for param in block.router.parameters():
        param.requires_grad_(True)
    for param in block.interface.norm.parameters():
        param.requires_grad_(not args.freeze_adapter)
    for param in block.interface.to_z.parameters():
        param.requires_grad_(not args.freeze_adapter)

    z_task = task_last_z(ffn, model, ids, mask)
    task_stats = train_task(
        ffn, model, x_neutral, y_neutral, ids, mask, targets, z_task,
        args.steps_task, args.lr_task, args.lam_neutral, args.lam_route,
        args.lam_task_route, device,
    )
    calib = None
    if args.calibrate_router:
        z_task = task_last_z(ffn, model, ids, mask)
        calib = calibrate_router(ffn, x_neutral, z_task)
        print(f"router calibration: {calib}", flush=True)

    if args.save_state:
        torch.save({
            "k_z": args.k_z,
            "expert_hidden": args.expert_hidden,
            "n_experts": len(block.bank.experts),
            "block": ffn.block.state_dict(),
            "x_neutral": x_neutral.cpu(),
            "ids": ids.cpu(), "mask": mask.cpu(), "targets": targets.cpu(),
            "ids_a": ids_a.cpu(), "mask_a": mask_a.cpu(), "target_a": target_a.cpu(),
            "ids_b": ids_b.cpu(), "mask_b": mask_b.cpu(), "target_b": target_b.cpu(),
        }, args.save_state)
        print(f"saved state to {args.save_state}", flush=True)

    final_ppl = measure_ppl(model, tok, device)
    recall_a = recall(model, ids_a, mask_a, target_a)
    recall_b = recall(model, ids_b, mask_b, target_b)
    routes = routing(ffn, model, x_neutral, ids, mask)

    trainable_params = sum(p.numel() for p in trainable(ffn))
    print("\n=== Portable FFN replacement smoke (Qwen2.5-0.5B, last layer) ===\n")
    print(f"trainable block params: {trainable_params:,}")
    print(f"task loss: {task_stats}")
    print(
        f"\nPPL: base {base_ppl:.2f} | FFN removed {removed_ppl:.2f} | distilled {distill_ppl:.2f} | "
        f"after task {final_ppl:.2f} | task drift {abs(final_ppl-base_ppl)/base_ppl*100:.2f}%"
    )
    print(
        f"recall: A {base_recall_a*100:.1f}% -> {recall_a*100:.1f}% | "
        f"B {base_recall_b*100:.1f}% -> {recall_b*100:.1f}%"
    )
    print(
        f"routing: neutral->base expert {routes['neutral_expert0']*100:.1f}% | "
        f"task->new expert {routes['task_expert1']*100:.1f}%"
    )
    verdict = []
    if abs(final_ppl - base_ppl) / base_ppl <= 0.01:
        verdict.append("PPL drift <= 1%")
    else:
        verdict.append("PPL drift > 1%")
    if recall_a > base_recall_a or recall_b > base_recall_b:
        verdict.append("task recall improved")
    else:
        verdict.append("no task recall gain")
    print("verdict: " + "; ".join(verdict))


if __name__ == "__main__":
    main()
