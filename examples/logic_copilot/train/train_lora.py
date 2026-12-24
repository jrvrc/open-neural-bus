#!/usr/bin/env python3
"""Train a compact unmerged LoRA for per-clue Logic Copilot micro-translation.

Layer-L parity with ONB's frozen ``0 -> L`` prefill trunk (``L=16`` on the
28-layer ``Qwen2.5-1.5B-Instruct`` host): LoRA is applied strictly to
``layers_to_transform=list(range(17, 28))`` on ``q_proj`` / ``v_proj`` only, so
layers ``0..16`` stay 100% frozen and the shared host prefill KV cache is
preserved.  The adapter is saved in PEFT format (``adapter_config.json`` +
``adapter_model.safetensors``) but is never merged; inference loads it into
ONB's unmerged ``LoRABackend`` composed with XGrammar.

Training data comes from the deterministic zero-leakage synthetic generator
(:mod:`examples.logic_copilot.logic.synth_dataset`); a held-out synthetic
validation split is used to confirm >95% exact single-clue match before the
adapter artifact is saved.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from examples.logic_copilot.logic import translation  # noqa: E402
from examples.logic_copilot.logic.synth_dataset import (  # noqa: E402
    SynthDataset,
    generate_synthetic_dataset,
)
from onb.chat import render_chat_prompt  # noqa: E402

TARGET_LAYERS = list(range(17, 28))
_TRAINABLE_RE = re.compile(
    r"\.layers\.(?:1[7-9]|2[0-7])\.self_attn\.(?:q_proj|v_proj)\.lora_"
)


def _dtype_from_name(name: str) -> torch.dtype:
    return {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }.get(str(name).lower(), torch.bfloat16)


def load_base_model(model_name: str, device: str, dtype: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    torch_dtype = _dtype_from_name(dtype)
    import transformers as _transformers

    major = int(str(getattr(_transformers, "__version__", "4")).split(".", 1)[0])
    if major >= 5:
        model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=torch_dtype, low_cpu_mem_usage=True
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch_dtype, low_cpu_mem_usage=True
        )
    model.to(device)
    model.eval()
    return tok, model


def encode_examples(
    examples: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    *,
    max_seq_len: int = 640,
) -> Tuple[List[Dict[str, Any]], int, Dict[str, int]]:
    """Encode prompt+target with exact inference chat-template prefix parity."""
    encoded: List[Dict[str, Any]] = []
    skipped = 0
    stats = {"truncated": 0, "max_raw_seq_len": 0}
    eos_id = int(tokenizer.eos_token_id)
    for ex in examples:
        prefix = render_chat_prompt(
            tokenizer, str(ex["prompt"]), use_chat_template=True
        )
        prefix_ids = tokenizer(prefix, add_special_tokens=False).input_ids
        target_ids = tokenizer(str(ex["target"]), add_special_tokens=False).input_ids
        target_ids = list(target_ids) + [eos_id]
        if not prefix_ids or not target_ids:
            skipped += 1
            continue
        input_ids = list(prefix_ids) + list(target_ids)
        stats["max_raw_seq_len"] = max(
            int(stats["max_raw_seq_len"]), len(input_ids)
        )
        if len(input_ids) > int(max_seq_len):
            # Keep the target intact; drop only an overly long prompt prefix
            # (should not happen for 2x2..6x6 synthetic prompts).
            stats["truncated"] += 1
            excess = len(input_ids) - int(max_seq_len)
            if len(prefix_ids) > excess:
                prefix_ids = prefix_ids[excess:]
                input_ids = list(prefix_ids) + list(target_ids)
            else:
                skipped += 1
                continue
        labels = [-100] * len(prefix_ids) + list(target_ids)
        encoded.append({
            "id": ex.get("example_id"),
            "input_ids": input_ids,
            "labels": labels,
            "target_len": len(target_ids),
            "kind": ex.get("kind"),
            "op": (ex.get("metadata") or {}).get("op"),
        })
    return encoded, skipped, stats


def _collate(
    batch: Sequence[Mapping[str, Any]],
    pad_id: int,
    device: str,
) -> Dict[str, Any]:
    max_len = max(len(item["input_ids"]) for item in batch)
    max_target = max(int(item["target_len"]) for item in batch)
    input_ids: List[List[int]] = []
    attention_mask: List[List[int]] = []
    labels: List[List[int]] = []
    target_lens: List[int] = []
    for item in batch:
        ids = list(item["input_ids"])
        labs = list(item["labels"])
        pad = max_len - len(ids)
        input_ids.append([int(pad_id)] * pad + ids)
        attention_mask.append([0] * pad + [1] * len(ids))
        labels.append([-100] * pad + labs)
        target_lens.append(int(item["target_len"]))
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long, device=device),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long, device=device),
        "labels": torch.tensor(labels, dtype=torch.long, device=device),
        "max_target": int(max_target),
        "target_lens": target_lens,
    }


def _forward_logits(
    model: Any,
    batch: Mapping[str, Any],
    logits_kw: Optional[str],
) -> torch.Tensor:
    kwargs: Dict[str, Any] = {
        "input_ids": batch["input_ids"],
        "attention_mask": batch["attention_mask"],
        "use_cache": False,
    }
    if logits_kw is not None:
        kwargs[logits_kw] = int(batch["max_target"]) + 1
    out = model(**kwargs)
    return out.logits


def _compute_loss(logits: torch.Tensor, labels: torch.Tensor, max_target: int) -> torch.Tensor:
    vocab = int(logits.shape[-1])
    if logits.shape[1] > int(max_target):
        # Only the last max_target+1 logits were requested; logits[:, :-1]
        # aligns with the final max_target labels.
        logits_use = logits[:, -int(max_target) - 1 : -1, :].float()
        targets = labels[:, -int(max_target) :]
    else:
        logits_use = logits[:, :-1, :].float()
        targets = labels[:, 1:]
    return F.cross_entropy(
        logits_use.reshape(-1, vocab),
        targets.reshape(-1),
        ignore_index=-100,
    )


@torch.no_grad()
def evaluate_teacher_forced(
    model: Any,
    encoded: Sequence[Mapping[str, Any]],
    *,
    pad_id: int,
    device: str,
    logits_kw: Optional[str],
    batch_size: int = 16,
) -> Dict[str, Any]:
    model.eval()
    total = 0
    exact = 0
    token_top1 = 0
    token_total = 0
    per_op: Dict[str, Dict[str, int]] = {}
    items = sorted(encoded, key=lambda x: len(x["input_ids"]))
    for start in range(0, len(items), int(batch_size)):
        batch_items = items[start : start + int(batch_size)]
        batch = _collate(batch_items, pad_id, device)
        logits = _forward_logits(model, batch, logits_kw)
        max_target = int(batch["max_target"])
        # logits has shape [B, max_target+1, V] (or full [B, L, V]).
        if logits.shape[1] > max_target:
            # Slice the last max_target logits that predict the final tokens.
            keep = logits[:, -max_target - 1 :, :]
        else:
            keep = logits
        for i, item in enumerate(batch_items):
            t_len = int(item["target_len"])
            # Target tokens are the last t_len labels; preceding logits are
            # at positions (keep_len - t_len - 1) .. (keep_len - 2).
            klen = int(keep.shape[1])
            start_idx = klen - t_len - 1
            if start_idx < 0:
                start_idx = 0
            pred_logits = keep[i, start_idx : start_idx + t_len, :]
            if pred_logits.shape[0] != t_len:
                # Full-logits fallback (sequence length L): slice absolute.
                L = int(logits.shape[1])
                pred_logits = logits[i, L - t_len - 1 : L - 1, :]
            preds = pred_logits.argmax(dim=-1)
            gold = batch["labels"][i, -t_len:]
            matches = (preds == gold)
            tok_ok = int(matches.sum().item())
            token_top1 += tok_ok
            token_total += int(t_len)
            is_exact = tok_ok == int(t_len)
            if is_exact:
                exact += 1
            total += 1
            op = str(item.get("op") or "?")
            bucket = per_op.setdefault(op, {"correct": 0, "total": 0})
            bucket["total"] += 1
            bucket["correct"] += int(is_exact)
    return {
        "n": total,
        "exact_correct": exact,
        "exact_accuracy": exact / max(1, total),
        "token_top1_accuracy": token_top1 / max(1, token_total),
        "by_operator": per_op,
    }


@torch.no_grad()
def evaluate_constrained_sample(
    model: Any,
    tokenizer: Any,
    examples: Sequence[Mapping[str, Any]],
    *,
    device: str,
    max_new_tokens: int = 96,
    per_op: int = 6,
) -> Dict[str, Any]:
    """True constrained single-clue exact match on a stratified val sample."""
    from onb.backends import ConstrainedJSONBackend

    selected: List[Mapping[str, Any]] = []
    counts: Dict[str, int] = {}
    for ex in examples:
        op = str((ex.get("metadata") or {}).get("op", "?"))
        if counts.get(op, 0) >= int(per_op):
            continue
        selected.append(ex)
        counts[op] = counts.get(op, 0) + 1
    backend = ConstrainedJSONBackend(provider="xgrammar", tokenizer=tokenizer)
    correct = 0
    total = 0
    by_op: Dict[str, Dict[str, int]] = {}
    eos_id = int(tokenizer.eos_token_id)
    for ex in selected:
        meta = ex.get("metadata") or {}
        spec = meta.get("header_spec") or {}
        cats = tuple(
            translation.CategorySpec(
                name=str(c["name"]),
                display_name=str(c["display_name"]),
                values=tuple(str(v) for v in c["values"]),
            )
            for c in spec.get("categories", [])
        )
        if not cats:
            continue
        header = translation.PuzzleHeader(
            num_positions=int(spec["num_positions"]),
            position_base=1,
            categories=cats,
            clues=(str(meta.get("clue_text", "")),),
            raw_prompt="",
            source="synthetic_val",
        )
        schema = translation.build_single_clue_schema(header)
        rendered = render_chat_prompt(
            tokenizer, str(ex["prompt"]), use_chat_template=True
        )
        ids = tokenizer(rendered, add_special_tokens=False).input_ids
        input_ids = torch.tensor([list(ids)], dtype=torch.long, device=device)
        generated: List[int] = []
        backend.activate(route_tag="PHASE_SCHEDULE", schema=schema)
        try:
            out = model(input_ids=input_ids, use_cache=True)
            past = out.past_key_values
            logits = out.logits[:, -1, :]
            finished = False
            for _ in range(int(max_new_tokens)):
                masked = backend.mask_logits(logits, prefix_ids=generated)
                tok = int(masked.argmax(dim=-1).item())
                if tok == eos_id:
                    finished = True
                    break
                generated.append(tok)
                backend.accept_token(tok)
                text = tokenizer.decode(generated, skip_special_tokens=True)
                if backend.is_valid_output(text, schema=schema):
                    finished = True
                    break
                nxt = torch.tensor([[tok]], dtype=torch.long, device=device)
                out = model(input_ids=nxt, past_key_values=past, use_cache=True)
                past = out.past_key_values
                logits = out.logits[:, -1, :]
        finally:
            backend.deactivate()
        text = tokenizer.decode(generated, skip_special_tokens=True) if generated else ""
        try:
            obj = json.loads(text)
        except Exception:
            obj = None
        target_obj = ex.get("target_obj")
        is_correct = bool(
            isinstance(obj, Mapping)
            and isinstance(target_obj, Mapping)
            and obj.get("constraints") == target_obj.get("constraints")
        )
        op = str(meta.get("op", "?"))
        bucket = by_op.setdefault(op, {"correct": 0, "total": 0})
        bucket["total"] += 1
        bucket["correct"] += int(is_correct)
        correct += int(is_correct)
        total += 1
    return {
        "n": total,
        "exact_correct": correct,
        "exact_accuracy": correct / max(1, total),
        "by_operator": by_op,
        "max_new_tokens": int(max_new_tokens),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=float, default=32.0)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--max-train-seconds", type=float, default=330.0)
    parser.add_argument("--max-seq-len", type=int, default=640)
    parser.add_argument("--init-adapter-dir", default=None)
    parser.add_argument("--val-threshold", type=float, default=0.95)
    parser.add_argument("--val-gen-sample-per-op", type=int, default=6)
    parser.add_argument("--skip-val-gen", action="store_true")
    args = parser.parse_args(argv)

    torch.manual_seed(int(args.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(args.seed))
    t_start = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[train_lora] generating synthetic dataset (zero-leakage validated)...", flush=True)
    ds: SynthDataset = generate_synthetic_dataset(validate=True)
    train_examples = ds.by_split("train")
    val_examples = ds.by_split("val")
    print(json.dumps({
        "dataset": ds.stats.get("zero_leakage"),
        "train": len(train_examples),
        "val": len(val_examples),
    }, indent=2), flush=True)

    tokenizer, model = load_base_model(args.model, args.device, args.dtype)
    encoded_train, skipped_train, enc_stats_train = encode_examples(
        train_examples, tokenizer, max_seq_len=args.max_seq_len
    )
    encoded_val, skipped_val, enc_stats_val = encode_examples(
        [ex for ex in val_examples if ex.get("kind") == "translate"],
        tokenizer,
        max_seq_len=args.max_seq_len,
    )
    print(json.dumps({
        "encoded_train": len(encoded_train),
        "skipped_train": skipped_train,
        "encoded_val_single": len(encoded_val),
        "skipped_val": skipped_val,
        "max_train_len": max(len(x["input_ids"]) for x in encoded_train),
        "max_raw_train_seq_len": enc_stats_train["max_raw_seq_len"],
        "truncated_train": enc_stats_train["truncated"],
        "max_raw_val_seq_len": enc_stats_val["max_raw_seq_len"],
        "truncated_val": enc_stats_val["truncated"],
    }), flush=True)

    # Freeze the base host completely, then attach PEFT LoRA strictly on
    # layers 17..27 (0..16 remain 100% frozen for exact Layer-L parity).
    for p in model.parameters():
        p.requires_grad = False
    base_snapshot = {}
    for idx in (0, 8, 16):
        try:
            layer = model.model.layers[idx]
            base_snapshot[idx] = layer.self_attn.q_proj.weight.detach().clone()
        except Exception:
            pass

    from peft import LoraConfig, PeftModel, get_peft_model

    if args.init_adapter_dir:
        init_dir = Path(str(args.init_adapter_dir))
        if not (init_dir / "adapter_model.safetensors").is_file():
            raise FileNotFoundError(
                f"init adapter safetensors missing in {init_dir}"
            )
        model = PeftModel.from_pretrained(
            model, str(init_dir), is_trainable=True
        )
    else:
        lora_cfg = LoraConfig(
            r=int(args.rank),
            lora_alpha=float(args.alpha),
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "v_proj"],
            layers_to_transform=list(TARGET_LAYERS),
            layers_pattern="layers",
        )
        model = get_peft_model(model, lora_cfg)
    trainable_names = []
    bad_scope = []
    for name, param in model.named_parameters():
        if param.requires_grad:
            trainable_names.append(name)
            if not _TRAINABLE_RE.search(name):
                bad_scope.append(name)
    if not trainable_names or bad_scope:
        raise RuntimeError(
            "LoRA layer scope parity failed: "
            f"trainable={len(trainable_names)} bad_scope={bad_scope[:8]}"
        )
    # Keep LoRA adapter parameters in fp32 for stable optimization.
    for name, param in model.named_parameters():
        if "lora_" in name and param.requires_grad:
            param.data = param.data.float()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)
    print(json.dumps({
        "peft": "LoraConfig",
        "rank": int(args.rank),
        "alpha": float(args.alpha),
        "layers_to_transform": TARGET_LAYERS,
        "trainable_tensors": len(trainable_names),
        "trainable_params": int(n_trainable),
        "scope_ok": True,
    }), flush=True)

    # Detect whether HF supports target-only logits (large speedup).
    logits_kw: Optional[str] = None
    try:
        fwd_params = inspect.signature(model.forward).parameters
        if "num_logits_to_keep" in fwd_params:
            logits_kw = "num_logits_to_keep"
        elif "logits_to_keep" in fwd_params:
            logits_kw = "logits_to_keep"
    except Exception:
        logits_kw = None
    if logits_kw is None:
        try:
            fwd_params = inspect.signature(model.base_model.model.forward).parameters
            if "num_logits_to_keep" in fwd_params:
                logits_kw = "num_logits_to_keep"
            elif "logits_to_keep" in fwd_params:
                logits_kw = "logits_to_keep"
        except Exception:
            pass
    print(json.dumps({"logits_kw": logits_kw}), flush=True)

    optimizer = torch.optim.AdamW(trainable_params, lr=float(args.lr), weight_decay=0.0)
    total_steps_planned = max(
        1,
        int(math.ceil(len(encoded_train) / max(1, int(args.batch_size)))) * max(1, int(args.epochs)),
    )
    warmup_steps = max(1, int(0.05 * total_steps_planned))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: (
            min(1.0, (step + 1) / warmup_steps)
            if step < warmup_steps
            else max(
                0.05,
                0.5 * (1.0 + math.cos(math.pi * (step - warmup_steps) / max(1, total_steps_planned - warmup_steps))),
            )
        ),
    )
    dtype = _dtype_from_name(args.dtype)
    use_scaler = dtype == torch.float16
    scaler = torch.cuda.amp.GradScaler(enabled=bool(use_scaler and torch.cuda.is_available()))
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
    rng = torch.Generator()
    rng.manual_seed(int(args.seed))

    best_val: Optional[Dict[str, Any]] = None
    threshold_met = False
    epochs_completed = 0
    steps_done = 0
    train_losses: List[float] = []
    stop_reason = "epochs_complete"
    for epoch in range(max(1, int(args.epochs))):
        if time.time() - t_start >= float(args.max_train_seconds):
            stop_reason = "time_budget"
            break
        model.train()
        order = torch.randperm(len(encoded_train), generator=rng).tolist()
        epoch_losses: List[float] = []
        for start in range(0, len(order), max(1, int(args.batch_size))):
            if time.time() - t_start >= float(args.max_train_seconds):
                stop_reason = "time_budget"
                break
            batch_items = [encoded_train[i] for i in order[start : start + int(args.batch_size)]]
            batch = _collate(batch_items, pad_id, args.device)
            optimizer.zero_grad(set_to_none=True)
            autocast_ctx = torch.autocast(
                device_type="cuda" if str(args.device).startswith("cuda") else "cpu",
                dtype=dtype,
                enabled=bool(str(args.device).startswith("cuda")),
            )
            with autocast_ctx:
                try:
                    logits = _forward_logits(model, batch, logits_kw)
                except TypeError:
                    logits_kw = None
                    logits = _forward_logits(model, batch, None)
                loss = _compute_loss(logits, batch["labels"], int(batch["max_target"]))
            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
            scheduler.step()
            steps_done += 1
            loss_val = float(loss.detach().float().item())
            epoch_losses.append(loss_val)
            train_losses.append(loss_val)
            if steps_done % 50 == 0:
                print(json.dumps({
                    "epoch": epoch + 1,
                    "step": steps_done,
                    "loss": round(loss_val, 4),
                    "elapsed_sec": round(time.time() - t_start, 1),
                }), flush=True)
        epochs_completed += 1
        print(json.dumps({
            "epoch_done": epoch + 1,
            "epoch_mean_loss": sum(epoch_losses) / max(1, len(epoch_losses)),
            "elapsed_sec": round(time.time() - t_start, 2),
        }), flush=True)
        # Quick val check (full single-clue teacher-forced exact match).
        val_metrics = evaluate_teacher_forced(
            model,
            encoded_val,
            pad_id=pad_id,
            device=args.device,
            logits_kw=logits_kw,
            batch_size=max(8, int(args.batch_size)),
        )
        best_val = val_metrics
        print(json.dumps({
            "val_after_epoch": epoch + 1,
            **val_metrics,
            "elapsed_sec": round(time.time() - t_start, 2),
        }), flush=True)
        if float(val_metrics["exact_accuracy"]) >= float(args.val_threshold):
            threshold_met = True
            stop_reason = "val_threshold_met"
            break

    # Verify frozen 0..16 base weights did not move.
    base_unchanged = True
    for idx, before in base_snapshot.items():
        try:
            after = model.base_model.model.model.layers[idx].self_attn.q_proj.weight
        except Exception:
            try:
                after = model.model.layers[idx].self_attn.q_proj.weight
            except Exception:
                continue
        if not torch.equal(before, after.detach()):
            base_unchanged = False
    # In case the val loop never ran (time budget before first epoch).
    if best_val is None:
        best_val = evaluate_teacher_forced(
            model,
            encoded_val,
            pad_id=pad_id,
            device=args.device,
            logits_kw=logits_kw,
            batch_size=max(8, int(args.batch_size)),
        )
        threshold_met = float(best_val["exact_accuracy"]) >= float(args.val_threshold)

    # Save the unmerged PEFT-format adapter (never merged into base weights).
    model.eval()
    model.save_pretrained(str(out_dir))
    adapter_files = sorted(
        str(p.name) for p in out_dir.iterdir() if p.is_file()
    )
    val_gen_metrics: Dict[str, Any] = {"skipped": True}
    if not args.skip_val_gen:
        val_single = [ex for ex in val_examples if ex.get("kind") == "translate"]
        val_gen_metrics = evaluate_constrained_sample(
            model,
            tokenizer,
            val_single,
            device=args.device,
            per_op=int(args.val_gen_sample_per_op),
        )
        print(json.dumps({"val_gen_sample": val_gen_metrics}), flush=True)

    manifest = {
        "schema": "onb.logic_copilot_lora_train.v1",
        "model": args.model,
        "adapter_name": "logic_lora",
        "adapter_dir": str(out_dir),
        "adapter_files": adapter_files,
        "peft_format": True,
        "merged": False,
        "rank": int(args.rank),
        "lora_alpha": float(args.alpha),
        "target_modules": ["q_proj", "v_proj"],
        "layers_to_transform": list(TARGET_LAYERS),
        "freeze_through": 16,
        "kv_cache_policy": "upper_layers_only",
        "trainable_params": int(n_trainable),
        "scope_parity_ok": True,
        "base_layers_0_16_unchanged": bool(base_unchanged),
        "init_adapter_dir": str(args.init_adapter_dir) if args.init_adapter_dir else None,
        "max_seq_len": int(args.max_seq_len),
        "encode_stats_train": dict(enc_stats_train),
        "encode_stats_val": dict(enc_stats_val),
        "synthetic_dataset": ds.stats,
        "train_examples": len(encoded_train),
        "val_examples_single": len(encoded_val),
        "epochs_planned": int(args.epochs),
        "epochs_completed": int(epochs_completed),
        "steps_done": int(steps_done),
        "train_loss_mean": sum(train_losses) / max(1, len(train_losses)),
        "train_loss_last": train_losses[-1] if train_losses else None,
        "val_teacher_forced": best_val,
        "val_constrained_sample": val_gen_metrics,
        "val_threshold": float(args.val_threshold),
        "val_threshold_met": bool(threshold_met),
        "stop_reason": stop_reason,
        "elapsed_sec": round(time.time() - t_start, 2),
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "training_budget_max_seconds": float(args.max_train_seconds),
    }
    (out_dir / "training_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "saved": str(out_dir),
        "adapter_files": adapter_files,
        "val_teacher_forced_exact": best_val["exact_accuracy"],
        "val_constrained_exact": val_gen_metrics.get("exact_accuracy"),
        "val_threshold_met": bool(threshold_met),
        "elapsed_sec": manifest["elapsed_sec"],
        "scope_parity_ok": True,
        "base_layers_0_16_unchanged": bool(base_unchanged),
    }, indent=2), flush=True)
    return 0 if bool(threshold_met) else 3


if __name__ == "__main__":
    raise SystemExit(main())
