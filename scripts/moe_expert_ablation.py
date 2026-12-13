"""Donor-MoE expert ablation on an existing benchmark.

Evaluate a large pretrained MoE and a smaller MoE on ARC-Easy, then mask individual
last-layer donor experts out of the router and measure the accuracy drop. This is an
inference-only experiment: no model weights are trained.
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
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from datasets import load_dataset
except ImportError as exc:
    raise SystemExit("install datasets first: pip install datasets") from exc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--donor", default="allenai/OLMoE-1B-7B-0924")
    parser.add_argument("--recipient", default="Xiaojian9992024/SmolMoE-4x360M")
    parser.add_argument("--dataset", default="allenai/ai2_arc")
    parser.add_argument("--config", default="ARC-Easy")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--selection-limit", type=int, default=100)
    parser.add_argument("--ablate-top", type=int, default=8)
    parser.add_argument("--layer", type=int, default=-1)
    parser.add_argument("--layer-sweep", action="store_true")
    parser.add_argument("--remove-all-experts", action="store_true")
    parser.add_argument("--remove-all-layers", action="store_true")
    parser.add_argument("--layer-bank-sweep", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--skip-recipient", action="store_true")
    parser.add_argument("--out", default="/tmp/moe_expert_ablation.json")
    return parser.parse_args()


def format_example(example: Dict) -> str:
    lines = [f"Question: {example['question'].strip()}"]
    choices = example["choices"]
    for label, text in zip(choices["label"], choices["text"]):
        lines.append(f"{label}. {text.strip()}")
    lines.append("Answer:")
    return "\n".join(lines)


def load_arc_examples(args: argparse.Namespace) -> List[Dict]:
    dataset = load_dataset(args.dataset, args.config, split=args.split)
    dataset = dataset.shuffle(seed=args.seed)
    rows: List[Dict] = []
    for example in dataset:
        labels = [str(label) for label in example["choices"]["label"]]
        answer = str(example["answerKey"])
        if answer not in labels:
            continue
        rows.append(
            {
                "id": example.get("id", ""),
                "prompt": format_example(example),
                "answer": answer,
            }
        )
        if len(rows) >= args.limit:
            break
    if len(rows) < args.selection_limit + 1:
        raise ValueError(f"only found {len(rows)} examples; need at least {args.selection_limit + 1}")
    return rows


def resolve_device(model) -> torch.device:
    device = getattr(model, "device", None)
    if device is not None and str(device) != "meta":
        return torch.device(device)
    return next(model.parameters()).device


def load_model(name: str, load_in_4bit: bool):
    tokenizer = AutoTokenizer.from_pretrained(name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    kwargs = {
        "torch_dtype": torch.float16,
        "device_map": "auto",
        "low_cpu_mem_usage": True,
    }
    if load_in_4bit:
        kwargs["device_map"] = {"": 0}
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
        )
    model = AutoModelForCausalLM.from_pretrained(name, **kwargs)
    model.eval()
    return tokenizer, model


def target_id(tokenizer, label: str) -> int:
    for candidate in (f" {label}", label):
        ids = tokenizer.encode(candidate, add_special_tokens=False)
        if len(ids) == 1:
            return int(ids[0])
    raise ValueError(f"answer label {label!r} is not a single token")


def evaluate(
    model,
    tokenizer,
    rows: Sequence[Dict],
    device: torch.device,
) -> float:
    correct = 0
    with torch.no_grad():
        for row in rows:
            encoding = tokenizer(row["prompt"], return_tensors="pt").to(device)
            logits = model(**encoding).logits[0, -1]
            prediction = int(logits.argmax().item())
            correct += int(prediction == target_id(tokenizer, row["answer"]))
    return correct / max(1, len(rows))


def model_layers(model):
    return model.model.layers


def get_sparse_mlp(model, layer_index: int):
    layers = model.model.layers
    index = layer_index if layer_index >= 0 else len(layers) + layer_index
    mlp = layers[index].mlp
    if not hasattr(mlp, "gate") or not hasattr(mlp, "experts"):
        raise TypeError(f"layer {index} mlp is {type(mlp).__name__}, not a sparse MoE")
    return index, mlp


def num_experts(model, mlp) -> int:
    for candidate in (
        getattr(mlp, "num_experts", None),
        getattr(model.config, "num_experts", None),
        getattr(model.config, "num_local_experts", None),
    ):
        if candidate:
            return int(candidate)
    experts = getattr(mlp, "experts", None)
    if experts is not None:
        try:
            return len(experts)
        except TypeError:
            pass
    raise ValueError("could not determine expert count")


def top_k(model, mlp) -> int:
    for candidate in (
        getattr(mlp, "top_k", None),
        getattr(model.config, "num_experts_per_tok", None),
    ):
        if candidate:
            return int(candidate)
    return 1


def router_activation(
    model,
    tokenizer,
    rows: Sequence[Dict],
    device: torch.device,
    mlp,
    n_experts: int,
    k: int,
) -> List[int]:
    counts = torch.zeros(n_experts, dtype=torch.long)

    def hook(module, inputs, output):
        if isinstance(output, tuple):
            selected = output[2]
        else:
            logits = output.detach().float()
            _, selected = torch.topk(logits, k=min(k, logits.shape[-1]), dim=-1)
        last = selected[-1] if selected.ndim == 2 else selected[0, -1]
        for index in last.tolist():
            counts[int(index)] += 1

    handle = mlp.gate.register_forward_hook(hook)
    try:
        with torch.no_grad():
            for row in rows:
                encoding = tokenizer(row["prompt"], return_tensors="pt").to(device)
                model(**encoding)
    finally:
        handle.remove()
    return counts.tolist()


def zero_router(module, inputs, output):
    if isinstance(output, tuple):
        logits, scores, indices = output
        return logits, torch.zeros_like(scores), torch.zeros_like(indices)
    return torch.zeros_like(output)


def remove_all_experts(
    model,
    tokenizer,
    rows: Sequence[Dict],
    device: torch.device,
    mlp,
) -> float:
    handle = mlp.gate.register_forward_hook(zero_router)
    try:
        return evaluate(model, tokenizer, rows, device)
    finally:
        handle.remove()


def remove_all_layer_experts(
    model,
    tokenizer,
    rows: Sequence[Dict],
    device: torch.device,
) -> float:
    handles = []
    try:
        for layer in model_layers(model):
            mlp = layer.mlp
            if hasattr(mlp, "gate"):
                handles.append(mlp.gate.register_forward_hook(zero_router))
        return evaluate(model, tokenizer, rows, device)
    finally:
        for handle in handles:
            handle.remove()


def mask_expert(model, tokenizer, rows: Sequence[Dict], device: torch.device, mlp, expert: int) -> float:
    def hook(module, inputs, output):
        if not isinstance(output, tuple):
            masked = output.clone()
            masked[..., expert] = -1e4
            return masked
        logits, scores, indices = output
        scores = scores.clone()
        indices = indices.clone()
        selected = indices == expert
        indices[selected] = 0
        scores[selected] = 0
        return logits, scores, indices

    handle = mlp.gate.register_forward_hook(hook)
    try:
        return evaluate(model, tokenizer, rows, device)
    finally:
        handle.remove()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    t0 = time.time()

    rows = load_arc_examples(args)
    selection = rows[: args.selection_limit]
    evaluation = rows[args.selection_limit :]
    print(
        f"task={args.config} selection={len(selection)} evaluation={len(evaluation)} "
        f"donor={args.donor}",
        flush=True,
    )

    donor_tok, donor = load_model(args.donor, args.load_in_4bit)
    donor_device = resolve_device(donor)
    layer_index, donor_mlp = get_sparse_mlp(donor, args.layer)
    n_experts = num_experts(donor, donor_mlp)
    k = top_k(donor, donor_mlp)
    print(
        f"donor mlp={type(donor_mlp).__name__} layer={layer_index} "
        f"experts={n_experts} top_k={k} device={donor_device}",
        flush=True,
    )

    donor_baseline = evaluate(donor, donor_tok, evaluation, donor_device)
    print(f"donor baseline ARC-Easy={donor_baseline*100:.1f}%", flush=True)

    if args.layer_bank_sweep:
        sweep = []
        for index in range(len(model_layers(donor))):
            _, layer_mlp = get_sparse_mlp(donor, index)
            accuracy = remove_all_experts(
                donor, donor_tok, evaluation, donor_device, layer_mlp
            )
            sweep.append(
                {
                    "layer": index,
                    "accuracy": accuracy,
                    "drop_pct": (donor_baseline - accuracy) * 100.0,
                }
            )
            print(
                f"remove all experts in layer {index:02d}: "
                f"ARC-Easy={accuracy*100:.1f}% "
                f"drop={(donor_baseline-accuracy)*100:+.1f} pts",
                flush=True,
            )
        result = {
            "config": vars(args),
            "selection_size": len(selection),
            "evaluation_size": len(evaluation),
            "donor_baseline": donor_baseline,
            "layer_bank_sweep": sweep,
            "elapsed_s": time.time() - t0,
        }
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as handle:
            json.dump(result, handle, indent=2)
        print(f"saved {args.out} in {time.time()-t0:.1f}s", flush=True)
        return

    if args.remove_all_experts or args.remove_all_layers:
        lesions = {}
        if args.remove_all_experts:
            _, lesion_mlp = get_sparse_mlp(donor, args.layer)
            accuracy = remove_all_experts(
                donor, donor_tok, evaluation, donor_device, lesion_mlp
            )
            lesions["last_layer"] = accuracy
            print(
                f"remove all last-layer experts: ARC-Easy={accuracy*100:.1f}% "
                f"drop={(donor_baseline-accuracy)*100:+.1f} pts",
                flush=True,
            )
        if args.remove_all_layers:
            accuracy = remove_all_layer_experts(
                donor, donor_tok, evaluation, donor_device
            )
            lesions["all_layers"] = accuracy
            print(
                f"remove all experts in all layers: ARC-Easy={accuracy*100:.1f}% "
                f"drop={(donor_baseline-accuracy)*100:+.1f} pts",
                flush=True,
            )
        result = {
            "config": vars(args),
            "selection_size": len(selection),
            "evaluation_size": len(evaluation),
            "donor_baseline": donor_baseline,
            "lesions": lesions,
            "elapsed_s": time.time() - t0,
        }
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as handle:
            json.dump(result, handle, indent=2)
        print(f"saved {args.out} in {time.time()-t0:.1f}s", flush=True)
        return

    if args.layer_sweep:
        layers = model_layers(donor)
        sweep = []
        for index in range(len(layers)):
            _, layer_mlp = get_sparse_mlp(donor, index)
            layer_experts = num_experts(donor, layer_mlp)
            layer_k = top_k(donor, layer_mlp)
            layer_counts = router_activation(
                donor, donor_tok, selection, donor_device, layer_mlp, layer_experts, layer_k
            )
            ranked = sorted(
                range(layer_experts), key=lambda i: layer_counts[i], reverse=True
            )
            for expert in ranked[: args.ablate_top]:
                accuracy = mask_expert(
                    donor, donor_tok, evaluation, donor_device, layer_mlp, expert
                )
                sweep.append(
                    {
                        "layer": index,
                        "expert": expert,
                        "routing_count": layer_counts[expert],
                        "accuracy": accuracy,
                        "drop_pct": (donor_baseline - accuracy) * 100.0,
                    }
                )
            print(
                f"layer {index:02d}: "
                + ", ".join(
                    f"e{rec['expert']}={rec['accuracy']*100:.0f}%"
                    for rec in sweep[-args.ablate_top :]
                ),
                flush=True,
            )
        result = {
            "config": vars(args),
            "selection_size": len(selection),
            "evaluation_size": len(evaluation),
            "donor_baseline": donor_baseline,
            "layer_sweep": sweep,
            "elapsed_s": time.time() - t0,
        }
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as handle:
            json.dump(result, handle, indent=2)
        print(f"saved {args.out} in {time.time()-t0:.1f}s", flush=True)
        return

    counts = router_activation(
        donor, donor_tok, selection, donor_device, donor_mlp, n_experts, k
    )
    ranked = sorted(range(n_experts), key=lambda i: counts[i], reverse=True)
    top_experts = ranked[: args.ablate_top]
    print(
        "top experts by last-token routing: "
        + ", ".join(f"e{i}={counts[i]}" for i in top_experts),
        flush=True,
    )

    ablations = []
    for expert in top_experts:
        accuracy = mask_expert(
            donor, donor_tok, evaluation, donor_device, donor_mlp, expert
        )
        ablations.append(
            {
                "expert": expert,
                "routing_count": counts[expert],
                "accuracy": accuracy,
                "drop_pct": (donor_baseline - accuracy) * 100.0,
            }
        )
        print(
            f"ablate expert {expert:02d}: ARC-Easy={accuracy*100:.1f}% "
            f"drop={(donor_baseline-accuracy)*100:+.1f} pts",
            flush=True,
        )

    del donor
    gc.collect()
    torch.cuda.empty_cache()

    recipient_baseline = None
    if not args.skip_recipient:
        recipient_tok, recipient = load_model(args.recipient, False)
        recipient_device = resolve_device(recipient)
        recipient_baseline = evaluate(
            recipient, recipient_tok, evaluation, recipient_device
        )
        print(
            f"recipient baseline ARC-Easy={recipient_baseline*100:.1f}%",
            flush=True,
        )
        del recipient
        gc.collect()
        torch.cuda.empty_cache()

    result = {
        "config": vars(args),
        "selection_size": len(selection),
        "evaluation_size": len(evaluation),
        "donor_baseline": donor_baseline,
        "recipient_baseline": recipient_baseline,
        "layer": layer_index,
        "num_experts": n_experts,
        "top_k": k,
        "routing_counts": counts,
        "top_experts": top_experts,
        "ablations": ablations,
        "elapsed_s": time.time() - t0,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as handle:
        json.dump(result, handle, indent=2)
    print(f"saved {args.out} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()