"""Transplant one whole donor MoE layer bank into a smaller MoE with frozen experts.

The donor layer's router and all experts stay frozen. A cross-width sidecar learns only an
input adapter, an output adapter, and a scalar gate; the recipient backbone is frozen.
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
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from datasets import load_dataset

from moe_expert_ablation import (
    format_example,
    load_model,
    resolve_device,
    target_id,
)
try:
    from onb.anchors import CALIBRATION_TEXTS
except ImportError:
    CALIBRATION_TEXTS = [
        "Photosynthesis converts sunlight into chemical energy inside plant cells.",
        "The Pacific Ocean is the largest and deepest oceanic division on Earth.",
        "In classical mechanics, momentum is the product of mass and velocity.",
        "Water boils at one hundred degrees Celsius under standard atmospheric pressure.",
        "Many migratory birds navigate using Earth's magnetic field and celestial cues.",
        "The printing press dramatically accelerated the spread of scientific knowledge.",
        "Electric currents generate magnetic fields as described by Ampere's law.",
        "Coral reefs support an extraordinary diversity of marine organisms.",
        "Algorithms sort lists efficiently by dividing problems into smaller subproblems.",
        "Tectonic plates shift slowly across the Earth's mantle over millions of years.",
        "Antibiotics target bacterial structures without harming most human cells.",
        "Glaciers carve deep valleys as they advance and retreat over mountain ranges.",
    ]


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
    parser.add_argument("--donor-layer", type=int, default=0)
    parser.add_argument("--recipient-layer", type=int, default=0)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument(
        "--objective",
        choices=["arc_ce", "neutral_lm", "arc_lm", "neutral_hidden", "arc_soft"],
        default="arc_ce",
    )
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--out", default="/tmp/moe_layer_bank_transplant.json")
    return parser.parse_args()


def load_rows(args: argparse.Namespace, split: str, limit: int) -> List[Dict]:
    dataset = load_dataset(args.dataset, args.config, split=split)
    dataset = dataset.shuffle(seed=args.seed)
    rows: List[Dict] = []
    for example in dataset:
        labels = [str(label) for label in example["choices"]["label"]]
        answer = str(example["answerKey"])
        if answer not in labels:
            continue
        rows.append({"prompt": format_example(example), "answer": answer})
        if len(rows) >= limit:
            break
    return rows


class CrossWidthExpertBank(nn.Module):
    def __init__(
        self,
        donor_block: nn.Module,
        donor_hidden: int,
        recipient_hidden: int,
        donor_norm: nn.Module | None = None,
        delta: bool = False,
        gate_init: float = -4.0,
    ):
        super().__init__()
        self.donor = donor_block
        self.donor_norm = donor_norm
        self.delta = delta
        self.inp = nn.Linear(recipient_hidden, donor_hidden)
        self.out = nn.Linear(donor_hidden, recipient_hidden)
        self.log_scale = nn.Parameter(torch.tensor(gate_init))
        for parameter in self.donor.parameters():
            parameter.requires_grad_(False)
        self.donor.eval()
        self.donor_dtype = torch.float16
        self._diag = False
        self._diag_done = False

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        adapted = self.inp(hidden.float()).to(self.donor_dtype)
        if self.donor_norm is not None:
            adapted = self.donor_norm(adapted)
        donated = self.donor(adapted)
        if self.delta:
            donated = donated - adapted
        result = torch.exp(self.log_scale) * self.out(donated.float())
        if self._diag and not self._diag_done:
            self._diag_done = True
            print(
                f"diag sidecar: input {_finite_stats(hidden)} | "
                f"adapted {_finite_stats(adapted)} | donated {_finite_stats(donated)} | "
                f"out {_finite_stats(result)}",
                flush=True,
            )
        return result


def add_sidecar(recipient, layer_index: int, sidecar: nn.Module):
    layer = recipient.model.layers[layer_index]

    def hook(module, inputs, output):
        if isinstance(output, tuple):
            hidden = output[0]
            hidden = hidden + sidecar(hidden).to(hidden.dtype)
            return (hidden,) + output[1:]
        return output + sidecar(output).to(output.dtype)

    return layer.register_forward_hook(hook)


def add_mlp_replacement(
    recipient, layer_index: int, sidecar: nn.Module, last_only: bool = False
):
    layer = recipient.model.layers[layer_index]

    def hook(module, inputs, output):
        reference = output[0] if isinstance(output, tuple) else output
        if last_only:
            replacement = sidecar(inputs[0][:, -1:, :]).to(reference.dtype)
            updated = reference.clone()
            updated[:, -1:, :] = replacement
        else:
            updated = sidecar(inputs[0]).to(reference.dtype)
        if isinstance(output, tuple):
            return (updated,) + output[1:]
        return updated

    return layer.mlp.register_forward_hook(hook)


def _last_token(tensor: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    if isinstance(tensor, tuple):
        tensor = tensor[0]
    index = attention_mask.sum(dim=1) - 1
    batch = torch.arange(tensor.shape[0], device=tensor.device)
    return tensor[batch, index]


def collect_donor_mlp_targets(
    donor,
    tokenizer,
    layer,
    texts: Sequence[str],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    store: Dict[str, torch.Tensor] = {}

    def save_in(module, inputs, output):
        store["in"] = output

    def save_delta(module, inputs, output):
        store["delta"] = output

    handles = [
        layer.post_attention_layernorm.register_forward_hook(save_in),
        layer.mlp.register_forward_hook(save_delta),
    ]
    inputs: List[torch.Tensor] = []
    deltas: List[torch.Tensor] = []
    donor.eval()
    with torch.no_grad():
        for text in texts:
            store.clear()
            encoding = tokenizer(text, return_tensors="pt").to(device)
            donor(**encoding)
            inputs.append(_last_token(store["in"], encoding.attention_mask)[0].float().cpu())
            deltas.append(_last_token(store["delta"], encoding.attention_mask)[0].float().cpu())
    for handle in handles:
        handle.remove()
    return torch.stack(inputs), torch.stack(deltas)


def evaluate(model, tokenizer, rows: Sequence[Dict], device: torch.device) -> float:
    model.eval()
    correct = 0
    with torch.no_grad():
        for row in rows:
            encoding = tokenizer(row["prompt"], return_tensors="pt").to(device)
            logits = model(**encoding).logits[0, -1]
            prediction = int(logits.argmax().item())
            correct += int(prediction == target_id(tokenizer, row["answer"]))
    return correct / max(1, len(rows))


def evaluate_letters(
    model, tokenizer, rows: Sequence[Dict], device: torch.device
) -> float:
    """Accuracy of the argmax restricted to the four answer letters.

    The soft-distillation objective only shapes the A/B/C/D logits, so the
    full-vocabulary argmax checked by ``evaluate`` is the wrong yardstick for it.
    """
    model.eval()
    letter_ids = [target_id(tokenizer, letter) for letter in "ABCD"]
    correct = 0
    with torch.no_grad():
        for row in rows:
            encoding = tokenizer(row["prompt"], return_tensors="pt").to(device)
            logits = model(**encoding).logits[0, -1].float()
            restricted = logits[letter_ids]
            predicted = letter_ids[int(restricted.argmax().item())]
            correct += int(predicted == target_id(tokenizer, row["answer"]))
    return correct / max(1, len(rows))


def train_sidecar(
    model,
    tokenizer,
    sidecar: nn.Module,
    rows: Sequence[Dict],
    device: torch.device,
    args: argparse.Namespace,
) -> List[Dict]:
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    sidecar.train()
    sidecar.donor.eval()
    optimizer = torch.optim.AdamW(
        [sidecar.inp.weight, sidecar.inp.bias, sidecar.out.weight, sidecar.out.bias, sidecar.log_scale],
        lr=args.lr,
    )
    history: List[Dict] = []
    neutral_texts = CALIBRATION_TEXTS
    for step in range(args.steps):
        if args.objective == "arc_ce":
            batch = [
                rows[(step * args.batch_size + offset) % len(rows)]
                for offset in range(args.batch_size)
            ]
            prompts = [row["prompt"] for row in batch]
        elif args.objective == "arc_lm":
            batch = [
                rows[(step * args.batch_size + offset) % len(rows)]
                for offset in range(args.batch_size)
            ]
            prompts = [row["prompt"] for row in batch]
        else:
            prompts = [
                neutral_texts[(step * args.batch_size + offset) % len(neutral_texts)]
                for offset in range(args.batch_size)
            ]
        encoding = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to(device)
        optimizer.zero_grad()
        if args.objective == "arc_ce":
            targets = torch.tensor(
                [target_id(tokenizer, row["answer"]) for row in batch],
                device=device,
            )
            logits = model(**encoding).logits[:, -1].float()
            loss = F.cross_entropy(logits, targets)
        else:
            labels = encoding.input_ids.clone()
            labels[encoding.attention_mask == 0] = -100
            loss = model(**encoding, labels=labels).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [sidecar.inp.weight, sidecar.inp.bias, sidecar.out.weight, sidecar.out.bias],
            1.0,
        )
        optimizer.step()
        with torch.no_grad():
            sidecar.log_scale.clamp_(-10.0, 2.0)
        if step == 0 or (step + 1) % 50 == 0:
            record = {
                "step": step + 1,
                "loss": float(loss.item()),
                "scale": float(torch.exp(sidecar.log_scale).item()),
            }
            history.append(record)
            print(
                f"step {step+1}/{args.steps} loss={record['loss']:.4f} "
                f"scale={record['scale']:.4f}",
                flush=True,
            )
    return history


def collect_donor_letter_probs(
    donor,
    tokenizer,
    rows: Sequence[Dict],
    device: torch.device,
) -> torch.Tensor:
    letters = "ABCD"
    letter_ids = [target_id(tokenizer, letter) for letter in letters]
    probs: List[torch.Tensor] = []
    donor.eval()
    with torch.no_grad():
        for row in rows:
            encoding = tokenizer(row["prompt"], return_tensors="pt").to(device)
            logits = donor(**encoding).logits[0, -1].float()
            probs.append(torch.softmax(logits[letter_ids], dim=-1).cpu())
    return torch.stack(probs)


def _finite_stats(tensor: torch.Tensor) -> str:
    tensor = tensor.detach().float()
    finite = torch.isfinite(tensor)
    frac = finite.float().mean().item()
    if finite.any():
        vals = tensor[finite]
        scale = vals.abs().max().item()
    else:
        scale = float("nan")
    return f"finite={frac:.3f} max_abs={scale:.3e}"


def train_sidecar_soft(
    model,
    tokenizer,
    sidecar: nn.Module,
    rows: Sequence[Dict],
    teacher_probs: torch.Tensor,
    device: torch.device,
    args: argparse.Namespace,
) -> List[Dict]:
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    sidecar.train()
    sidecar.donor.eval()
    optimizer = torch.optim.AdamW(
        [sidecar.inp.weight, sidecar.inp.bias, sidecar.out.weight, sidecar.out.bias],
        lr=args.lr,
    )
    letters = "ABCD"
    letter_ids = torch.tensor(
        [target_id(tokenizer, letter) for letter in letters], device=device
    )
    history: List[Dict] = []
    for step in range(args.steps):
        indices = [
            (step * args.batch_size + offset) % len(rows)
            for offset in range(args.batch_size)
        ]
        encoding = tokenizer(
            [rows[index]["prompt"] for index in indices],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to(device)
        optimizer.zero_grad()
        out = model(**encoding)
        logits = _last_token(out.logits.float(), encoding.attention_mask)
        student = logits[:, letter_ids]
        log_probs = F.log_softmax(student, dim=-1)
        teacher = teacher_probs[indices].to(device)
        loss = F.kl_div(log_probs, teacher, reduction="batchmean")
        if step == 0:
            print(
                "diag step1: student_logits "
                f"{_finite_stats(student)} | log_probs {_finite_stats(log_probs)} | "
                f"teacher {_finite_stats(teacher)} | loss={float(loss):.4f}",
                flush=True,
            )
        if not torch.isfinite(loss):
            raise RuntimeError(
                f"non-finite soft loss at step {step+1}: "
                f"student_logits {_finite_stats(student)} "
                f"log_probs {_finite_stats(log_probs)}"
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [sidecar.inp.weight, sidecar.inp.bias, sidecar.out.weight, sidecar.out.bias],
            1.0,
        )
        optimizer.step()
        if step == 0 or (step + 1) % 50 == 0:
            record = {"step": step + 1, "loss": float(loss.item())}
            history.append(record)
            print(f"step {step+1}/{args.steps} soft_loss={record['loss']:.4f}", flush=True)
    return history


def train_sidecar_hidden(
    model,
    tokenizer,
    sidecar: nn.Module,
    texts: Sequence[str],
    donor_inputs: torch.Tensor,
    donor_deltas: torch.Tensor,
    device: torch.device,
    args: argparse.Namespace,
) -> List[Dict]:
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    sidecar.train()
    sidecar.donor.eval()
    optimizer = torch.optim.AdamW(
        [sidecar.inp.weight, sidecar.inp.bias, sidecar.out.weight, sidecar.out.bias],
        lr=args.lr,
    )
    store: Dict[str, torch.Tensor] = {}

    def save_in(module, inputs, output):
        store["in"] = output

    def save_delta(module, inputs, output):
        store["delta"] = output

    handles = [
        model.model.layers[args.recipient_layer].post_attention_layernorm.register_forward_hook(save_in),
        model.model.layers[args.recipient_layer].mlp.register_forward_hook(save_delta),
    ]
    history: List[Dict] = []
    for step in range(args.steps):
        indices = [
            (step * args.batch_size + offset) % len(texts)
            for offset in range(args.batch_size)
        ]
        encoding = tokenizer(
            [texts[index] for index in indices],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to(device)
        optimizer.zero_grad()
        with torch.no_grad():
            model(**encoding)
            r_in = _last_token(store["in"], encoding.attention_mask).float()
            r_delta = _last_token(store["delta"], encoding.attention_mask).float()
        d_in = donor_inputs[indices].to(device)
        d_delta = donor_deltas[indices].to(device)
        pred_in = sidecar.inp(r_in)
        donated = sidecar.donor(pred_in.to(sidecar.donor_dtype).unsqueeze(1))[:, 0]
        pred_delta = sidecar.out(donated.float() - pred_in)
        loss = F.mse_loss(pred_in, d_in) + F.mse_loss(pred_delta, r_delta)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [sidecar.inp.weight, sidecar.inp.bias, sidecar.out.weight, sidecar.out.bias],
            1.0,
        )
        optimizer.step()
        if step == 0 or (step + 1) % 50 == 0:
            record = {"step": step + 1, "loss": float(loss.item())}
            history.append(record)
            print(f"step {step+1}/{args.steps} hidden_loss={record['loss']:.4f}", flush=True)
    for handle in handles:
        handle.remove()
    return history


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    t0 = time.time()

    train_rows = load_rows(args, args.train_split, args.train_limit)
    eval_rows = load_rows(args, args.eval_split, args.eval_limit)
    print(
        f"ARC-Easy train={len(train_rows)} eval={len(eval_rows)} "
        f"donor_layer={args.donor_layer} recipient_layer={args.recipient_layer}",
        flush=True,
    )

    donor_tok, donor = load_model(args.donor, args.load_in_4bit)
    donor_device = resolve_device(donor)
    donor_layer = donor.model.layers[args.donor_layer]
    donor_block = donor_layer.mlp
    donor_norm = donor_layer.post_attention_layernorm
    donor_hidden = donor.config.hidden_size
    print(
        f"donor mlp={type(donor_block).__name__} hidden={donor_hidden} "
        f"device={donor_device}",
        flush=True,
    )
    donor_inputs = donor_deltas = teacher_probs = None
    if args.objective == "neutral_hidden":
        donor_inputs, donor_deltas = collect_donor_mlp_targets(
            donor, donor_tok, donor_layer, CALIBRATION_TEXTS, donor_device
        )
        print(
            f"donor hidden targets={tuple(donor_inputs.shape)} "
            f"delta={tuple(donor_deltas.shape)}",
            flush=True,
        )
    if args.objective == "arc_soft":
        teacher_probs = collect_donor_letter_probs(
            donor, donor_tok, train_rows, donor_device
        )
        print(
            f"donor soft targets={tuple(teacher_probs.shape)} "
            f"mean_max={float(teacher_probs.max(dim=-1).values.mean()):.3f}",
            flush=True,
        )
    donor_block.to("cpu")
    donor_norm.to("cpu")
    del donor
    gc.collect()
    torch.cuda.empty_cache()

    recipient_tok, recipient = load_model(args.recipient, False)
    if args.objective in {"arc_soft", "neutral_hidden"}:
        recipient = recipient.float()
        print("recipient cast to float32 (stable live bank injection)", flush=True)
    recipient_device = resolve_device(recipient)
    for parameter in recipient.parameters():
        parameter.requires_grad_(False)
    recipient.eval()
    print(
        f"recipient hidden={recipient.config.hidden_size} "
        f"layers={len(recipient.model.layers)} device={recipient_device}",
        flush=True,
    )

    before = evaluate(recipient, recipient_tok, eval_rows, recipient_device)
    print(f"recipient before ARC-Easy={before*100:.1f}%", flush=True)
    after_letters = None
    before_letters = None

    if args.objective == "arc_soft":
        before_letters = evaluate_letters(
            recipient, recipient_tok, eval_rows, recipient_device
        )
        print(
            f"recipient before ARC-Easy (letters)={before_letters*100:.1f}%", flush=True
        )
        sidecar = CrossWidthExpertBank(
            donor_block,
            donor_hidden=donor_hidden,
            recipient_hidden=recipient.config.hidden_size,
            donor_norm=None,
            delta=True,
            gate_init=0.0,
        ).to(recipient_device)
        zero_shot = before
        handle = add_mlp_replacement(recipient, args.recipient_layer, sidecar)
        history: List[Dict] = []
        sidecar._diag = True
        if not args.skip_train:
            history = train_sidecar_soft(
                recipient,
                recipient_tok,
                sidecar,
                train_rows,
                teacher_probs,
                recipient_device,
                args,
            )
        after = evaluate(recipient, recipient_tok, eval_rows, recipient_device)
        after_letters = evaluate_letters(
            recipient, recipient_tok, eval_rows, recipient_device
        )
        print(
            f"recipient + trained sidecar ARC-Easy (letters)={after_letters*100:.1f}%",
            flush=True,
        )
        handle.remove()
    elif args.objective == "neutral_hidden":
        sidecar = CrossWidthExpertBank(
            donor_block,
            donor_hidden=donor_hidden,
            recipient_hidden=recipient.config.hidden_size,
            donor_norm=None,
            delta=True,
            gate_init=0.0,
        ).to(recipient_device)
        zero_shot = before
        history: List[Dict] = []
        if not args.skip_train:
            history = train_sidecar_hidden(
                recipient,
                recipient_tok,
                sidecar,
                CALIBRATION_TEXTS,
                donor_inputs,
                donor_deltas,
                recipient_device,
                args,
            )
        handle = add_mlp_replacement(
            recipient, args.recipient_layer, sidecar, last_only=True
        )
        after = evaluate(recipient, recipient_tok, eval_rows, recipient_device)
        handle.remove()
    else:
        sidecar = CrossWidthExpertBank(
            donor_block,
            donor_hidden=donor_hidden,
            recipient_hidden=recipient.config.hidden_size,
            donor_norm=donor_norm,
        ).to(recipient_device)
        handle = add_sidecar(recipient, args.recipient_layer, sidecar)
        zero_shot = evaluate(recipient, recipient_tok, eval_rows, recipient_device)
        print(f"recipient + untrained sidecar ARC-Easy={zero_shot*100:.1f}%", flush=True)

        history = []
        if not args.skip_train:
            history = train_sidecar(
                recipient, recipient_tok, sidecar, train_rows, recipient_device, args
            )

        after = evaluate(recipient, recipient_tok, eval_rows, recipient_device)
        handle.remove()
    print(f"recipient + trained sidecar ARC-Easy={after*100:.1f}%", flush=True)

    result = {
        "config": vars(args),
        "train_size": len(train_rows),
        "eval_size": len(eval_rows),
        "before": before,
        "zero_shot": zero_shot,
        "after": after,
        "before_letters": before_letters,
        "after_letters": after_letters,
        "gain_letters_pct": (
            (after_letters - before_letters) * 100.0
            if after_letters is not None and before_letters is not None
            else None
        ),
        "gain_pct": (after - before) * 100.0,
        "history": history,
        "elapsed_s": time.time() - t0,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as handle:
        json.dump(result, handle, indent=2)
    print(f"saved {args.out} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()