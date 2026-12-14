"""Train an independent, host-agnostic ONB cartridge that lifts ARC-Easy.

The cartridge lives entirely in the standardized canonical K_bus ("z") space via the
documented ONB interfaces: ``calibrate_host`` builds a bus profile for *any* causal LM,
``ONBRuntime`` mounts cartridges additively, and ``train_cartridge`` fits the slot MLPs
with an answer-token cross-entropy loss. Because both the keys and the slot MLPs live in
the canonical bus, the resulting ``.nmod`` mounts on any model calibrated to the same
anchor frame.
"""

import argparse
import json
import os

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from onb import ONBRuntime, calibrate_host, load_nmod, save_nmod, train_cartridge
from onb.trainer import auto_calibrate_threshold


def format_example(example):
    lines = [f"Question: {example['question'].strip()}"]
    choices = example["choices"]
    for label, text in zip(choices["label"], choices["text"]):
        lines.append(f"{label}. {text.strip()}")
    lines.append("Answer:")
    return "\n".join(lines)


def target_id(tokenizer, label):
    for candidate in (f" {label}", label):
        ids = tokenizer.encode(candidate, add_special_tokens=False)
        if len(ids) == 1:
            return int(ids[0])
    raise ValueError(f"answer label {label!r} is not a single token")


def load_rows(dataset, config, split, limit, seed):
    data = load_dataset(dataset, config, split=split)
    data = data.shuffle(seed=seed)
    rows = []
    for example in data:
        labels = [str(label) for label in example["choices"]["label"]]
        answer = str(example["answerKey"])
        if answer not in labels:
            continue
        rows.append({"prompt": format_example(example), "answer": answer})
        if len(rows) >= limit:
            break
    return rows


def shuffle_labels(rows, seed):
    import random

    answers = [row["answer"] for row in rows]
    random.Random(seed).shuffle(answers)
    return [{"prompt": row["prompt"], "answer": answer} for row, answer in zip(rows, answers)]


def write_summary(path, summary):
    with open(path, "w") as f:
        json.dump(summary, f, indent=2)


def load_frozen(path, device, dtype):
    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=dtype, low_cpu_mem_usage=True
    ).to(device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return tok, model


@torch.no_grad()
def evaluate(runtime, rows, device, force=False):
    saved = (
        runtime.mode,
        runtime.sim_threshold,
        dict(runtime.sim_thresholds),
        dict(runtime.contrastive_margins),
        runtime.contrastive_margin_override,
    )
    if force:
        runtime.sim_threshold = -1.0
        runtime.sim_thresholds = {}
        runtime.contrastive_margins = {}
        runtime.contrastive_margin_override = 0.0
    runtime.mode = "eval"
    runtime.model.eval()
    letter_ids = [target_id(runtime.tokenizer, letter) for letter in "ABCD"]
    correct = 0
    for row in rows:
        enc = runtime.tokenizer(row["prompt"], return_tensors="pt").to(device)
        logits = runtime.model(**enc).logits[0, -1].float()
        predicted = letter_ids[int(logits[letter_ids].argmax().item())]
        correct += int(predicted == target_id(runtime.tokenizer, row["answer"]))
    (
        runtime.mode,
        runtime.sim_threshold,
    ) = saved[0], saved[1]
    runtime.sim_thresholds = saved[2]
    runtime.contrastive_margins = saved[3]
    runtime.contrastive_margin_override = saved[4]
    return correct / max(1, len(rows))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--recipient", default="Xiaojian9992024/SmolMoE-4x360M")
    parser.add_argument("--second-host", default="")
    parser.add_argument("--dataset", default="allenai/ai2_arc")
    parser.add_argument("--config", default="ARC-Easy")
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--eval-split", default="validation")
    parser.add_argument("--train-limit", type=int, default=512)
    parser.add_argument("--eval-limit", type=int, default=200)
    parser.add_argument("--module-id", default="org.onb.arc_easy")
    parser.add_argument("--control-module-id", default="org.onb.arc_easy_control")
    parser.add_argument("--skip-control", action="store_true")
    parser.add_argument("--canon-id", default="onb-arc-canon")
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--k-kernel", type=int, default=48)
    parser.add_argument("--k-bus", type=int, default=256)
    parser.add_argument("--n-slots", type=int, default=6)
    parser.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", default="/tmp/moe_arc_cartridge")
    return parser.parse_args()


def main():
    args = parse_args()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.float32 if args.dtype == "float32" else torch.bfloat16
    os.makedirs(args.out_dir, exist_ok=True)

    train_rows = load_rows(args.dataset, args.config, args.train_split, args.train_limit, args.seed)
    eval_rows = load_rows(args.dataset, args.config, args.eval_split, args.eval_limit, args.seed)
    print(f"train={len(train_rows)} eval={len(eval_rows)} device={device}", flush=True)

    tok, model = load_frozen(args.recipient, device, dtype)
    prof = calibrate_host(
        model,
        tok,
        device,
        model_name=args.recipient,
        k_kernel=args.k_kernel,
        k_bus=args.k_bus,
        n_slots=args.n_slots,
        canon_id=args.canon_id,
    )
    ref_anchors = {k: v.detach().float().cpu() for k, v in prof.reference_anchors.items()}
    runtime = ONBRuntime(model, tok, prof, device=device, eps=0.25)

    before = evaluate(runtime, eval_rows, device)
    print(f"[{args.recipient}] ARC-Easy before={before*100:.1f}%", flush=True)

    dataset = [(row["prompt"], f" {row['answer']}") for row in train_rows]
    cartridge = train_cartridge(
        runtime,
        args.module_id,
        dataset,
        rank=args.rank,
        steps=args.steps,
        lr=args.lr,
        batch_size=args.batch_size,
        verbose=True,
    )
    auto_calibrate_threshold(runtime)

    routed = evaluate(runtime, eval_rows, device, force=False)
    forced = evaluate(runtime, eval_rows, device, force=True)
    print(
        f"[{args.recipient}] ARC-Easy routed={routed*100:.1f}% forced={forced*100:.1f}% "
        f"(delta forced={100*(forced-before):+.1f} pts)",
        flush=True,
    )

    nmod_path = os.path.join(args.out_dir, "arc_easy.nmod")
    save_nmod(cartridge, nmod_path)
    print(f"saved {nmod_path}", flush=True)

    summary = {
        "recipient": args.recipient,
        "train_rows": len(train_rows),
        "eval_rows": len(eval_rows),
        "before": before,
        "after_routed": routed,
        "after_forced": forced,
        "canon_id": args.canon_id,
        "control": None,
        "second_host": None,
    }
    summary_path = os.path.join(args.out_dir, "summary.json")
    write_summary(summary_path, summary)

    control_path = os.path.join(args.out_dir, "arc_easy_control.nmod")
    if not args.skip_control:
        control_rows = shuffle_labels(train_rows, args.seed + 1)
        control_dataset = [(row["prompt"], f" {row['answer']}") for row in control_rows]
        runtime.unmount(args.module_id)
        control = train_cartridge(
            runtime,
            args.control_module_id,
            control_dataset,
            rank=args.rank,
            steps=args.steps,
            lr=args.lr,
            batch_size=args.batch_size,
            verbose=True,
        )
        auto_calibrate_threshold(runtime)
        control_routed = evaluate(runtime, eval_rows, device, force=False)
        control_forced = evaluate(runtime, eval_rows, device, force=True)
        print(
            f"[{args.recipient}] SHUFFLED-CONTROL routed={control_routed*100:.1f}% "
            f"forced={control_forced*100:.1f}% (delta forced={100*(control_forced-before):+.1f} pts)",
            flush=True,
        )
        save_nmod(control, control_path)
        runtime.unmount(args.control_module_id)
        runtime.mount(cartridge)
        summary["control"] = {
            "after_routed": control_routed,
            "after_forced": control_forced,
        }
        write_summary(summary_path, summary)

    if args.second_host:
        try:
            del runtime, model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            tok2, model2 = load_frozen(args.second_host, device, dtype)
            prof2 = calibrate_host(
                model2,
                tok2,
                device,
                model_name=args.second_host,
                k_kernel=args.k_kernel,
                k_bus=args.k_bus,
                n_slots=args.n_slots,
                reference_anchors=ref_anchors,
                canon_id=args.canon_id,
            )
            print(f"[{args.second_host}] alignment_cos={prof2.alignment_cos}", flush=True)
            runtime2 = ONBRuntime(model2, tok2, prof2, device=device, eps=0.25)
            before2 = evaluate(runtime2, eval_rows, device)
            runtime2.mount(load_nmod(nmod_path, device=device))
            auto_calibrate_threshold(runtime2)
            routed2 = evaluate(runtime2, eval_rows, device, force=False)
            forced2 = evaluate(runtime2, eval_rows, device, force=True)
            runtime2.unmount(args.module_id)
            control2 = {}
            if not args.skip_control:
                runtime2.mount(load_nmod(control_path, device=device))
                auto_calibrate_threshold(runtime2)
                control2 = {
                    "after_routed": evaluate(runtime2, eval_rows, device, force=False),
                    "after_forced": evaluate(runtime2, eval_rows, device, force=True),
                }
            print(
                f"[{args.second_host}] ARC-Easy before={before2*100:.1f}% routed={routed2*100:.1f}% "
                f"forced={forced2*100:.1f}% (delta forced={100*(forced2-before2):+.1f} pts) "
                f"control_forced={control2.get('after_forced', 0.0)*100:.1f}%",
                flush=True,
            )
            summary["second_host"] = {
                "name": args.second_host,
                "before": before2,
                "after_routed": routed2,
                "after_forced": forced2,
                "alignment_cos": prof2.alignment_cos,
                "control": control2 or None,
            }
        except Exception as exc:
            print(f"[{args.second_host}] FAILED: {exc}", flush=True)
            summary["second_host"] = {"name": args.second_host, "error": str(exc)}

    summary_path = os.path.join(args.out_dir, "summary.json")
    write_summary(summary_path, summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
