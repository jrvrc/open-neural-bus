#!/usr/bin/env python3
"""Train the two compact unmerged ZebraLogic swarm adapters.

Both adapters are fresh tiny Layer-L PEFTs (``r=8``, layers ``17..27`` on
``q_proj``/``v_proj``, never merged) trained strictly on the deterministic
zero-leakage synthetic data from
:mod:`examples.logic_copilot.logic.swarm_synth`:

* **Inverse Verifier** — single-token ``YES``/``NO`` entailment classifier on
  non-heavy over-clue/constraint pairs.  Gate: on the held-out synthetic
  validation split, calibrated hard-negative rejection ``>= 92%`` at a false
  alarm rate ``<= 5%`` (``tau_flag`` saved as the calibrated threshold).
* **Parser B** — diverse single-clue translator (distinct seed + template
  mix).  Gate: ``>= 95%`` exact match on the held-out synthetic validation
  split.

Training/inference prompt parity is exact: both evaluate with the same chat
template and single-token label ids used at swarm runtime.
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from examples.logic_copilot import swarm as swarm_mod  # noqa: E402
from examples.logic_copilot.logic import swarm_synth  # noqa: E402
from examples.logic_copilot.train import train_lora as tl  # noqa: E402
from onb.chat import render_chat_prompt  # noqa: E402

TARGET_LAYERS = list(range(17, 28))


def _detect_logits_kw(model: Any) -> Optional[str]:
    for obj in (model, getattr(getattr(model, "base_model", None), "model", None)):
        if obj is None:
            continue
        try:
            params = inspect.signature(obj.forward).parameters
        except Exception:
            continue
        if "num_logits_to_keep" in params:
            return "num_logits_to_keep"
        if "logits_to_keep" in params:
            return "logits_to_keep"
    return None


def _build_peft_model(base_model: Any, *, rank: int, alpha: float) -> Tuple[Any, int, List[str]]:
    from peft import LoraConfig, get_peft_model

    for p in base_model.parameters():
        p.requires_grad = False
    cfg = LoraConfig(
        r=int(rank),
        lora_alpha=float(alpha),
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "v_proj"],
        layers_to_transform=list(TARGET_LAYERS),
        layers_pattern="layers",
    )
    model = get_peft_model(base_model, cfg)
    trainable_names: List[str] = []
    bad_scope: List[str] = []
    for name, param in model.named_parameters():
        if param.requires_grad:
            trainable_names.append(name)
            if not tl._TRAINABLE_RE.search(name):
                bad_scope.append(name)
    if not trainable_names or bad_scope:
        raise RuntimeError(
            "LoRA layer scope parity failed: "
            f"trainable={len(trainable_names)} bad_scope={bad_scope[:8]}"
        )
    for _name, param in model.named_parameters():
        if "lora_" in _name and param.requires_grad:
            param.data = param.data.float()
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return model, int(n_trainable), trainable_names


def _snapshot_frozen_layers(model: Any) -> Dict[int, torch.Tensor]:
    out: Dict[int, torch.Tensor] = {}
    for idx in (0, 8, 16):
        try:
            layer = model.base_model.model.model.layers[idx]
            out[idx] = layer.self_attn.q_proj.weight.detach().clone()
        except Exception:
            pass
    return out


def _frozen_layers_unchanged(model: Any, snapshot: Mapping[int, torch.Tensor]) -> bool:
    for idx, before in snapshot.items():
        try:
            after = model.base_model.model.model.layers[idx].self_attn.q_proj.weight
        except Exception:
            try:
                after = model.model.layers[idx].self_attn.q_proj.weight
            except Exception:
                continue
        if not torch.equal(before, after.detach()):
            return False
    return True


def _optimizer_and_scheduler(trainable_params, *, lr: float, total_steps: int):
    optimizer = torch.optim.AdamW(trainable_params, lr=float(lr), weight_decay=0.0)
    warmup = max(1, int(0.05 * max(1, int(total_steps))))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: (
            min(1.0, (step + 1) / warmup)
            if step < warmup
            else max(
                0.05,
                0.5
                * (
                    1.0
                    + math.cos(
                        math.pi
                        * (step - warmup)
                        / max(1, int(total_steps) - warmup)
                    )
                ),
            )
        ),
    )
    return optimizer, scheduler


@torch.no_grad()
def evaluate_verifier_gate(
    model: Any,
    tokenizer: Any,
    val_examples: Sequence[Mapping[str, Any]],
    *,
    device: str,
    yes_id: int,
    no_id: int,
    batch_size: int = 24,
    max_false_alarm: float = 0.05,
) -> Dict[str, Any]:
    """Score held-out synthetic verifier prompts with the exact decode path."""
    model.eval()
    id_lists: List[List[int]] = []
    labels: List[int] = []
    for ex in val_examples:
        rendered = render_chat_prompt(
            tokenizer, str(ex["prompt"]), use_chat_template=True
        )
        ids = tokenizer(rendered, add_special_tokens=False).input_ids
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        id_lists.append([int(x) for x in ids])
        labels.append(int((ex.get("metadata") or {}).get("label", int(ex["target"] == "YES"))))
    pad_raw = getattr(tokenizer, "pad_token_id", None)
    if pad_raw is None:
        pad_raw = getattr(tokenizer, "eos_token_id", 0)
    pad_id = int(pad_raw if pad_raw is not None else 0)
    order = sorted(range(len(id_lists)), key=lambda i: len(id_lists[i]))
    diffs = [0.0] * len(id_lists)
    for start in range(0, len(order), int(batch_size)):
        idxs = order[start : start + int(batch_size)]
        max_len = max(len(id_lists[i]) for i in idxs)
        batch = len(idxs)
        input_ids = torch.full((batch, max_len), pad_id, dtype=torch.long, device=device)
        attention_mask = torch.zeros((batch, max_len), dtype=torch.long, device=device)
        for row, i in enumerate(idxs):
            ids = id_lists[i]
            pos = max_len - len(ids)
            input_ids[row, pos:] = torch.tensor(ids, dtype=torch.long, device=device)
            attention_mask[row, pos:] = 1
        with torch.autocast(
            device_type="cuda" if str(device).startswith("cuda") else "cpu",
            dtype=torch.bfloat16,
            enabled=bool(str(device).startswith("cuda")),
        ):
            out = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            )
        logits = out.logits[:, -1, :].float()
        ly = logits[:, int(yes_id)]
        ln = logits[:, int(no_id)]
        vals = (ly - ln).detach().cpu().tolist()
        for row, i in enumerate(idxs):
            diffs[i] = float(vals[row])
    pos_scores = []
    neg_scores = []
    correct_at_half = 0
    for diff, label in zip(diffs, labels):
        p_yes = swarm_mod.p_yes_from_logits(diff, 0.0)
        if label == 1:
            pos_scores.append(p_yes)
        else:
            neg_scores.append(p_yes)
        if (p_yes >= 0.5) == bool(label):
            correct_at_half += 1
    cal = swarm_mod.calibrate_verifier_threshold(
        pos_scores, neg_scores, max_false_alarm=float(max_false_alarm)
    )
    return {
        "n": len(diffs),
        "positive_p_yes": pos_scores,
        "negative_p_yes": neg_scores,
        "raw_accuracy_at_0_5": correct_at_half / max(1, len(diffs)),
        "calibration": cal,
        "tau_flag": float(cal["tau_flag"]),
        "hard_negative_rejection": float(cal["hard_negative_rejection"]),
        "false_alarm_rate": float(cal["false_alarm_rate"]),
    }


@torch.no_grad()
def evaluate_verifier_gate_onb_path(
    model: Any,
    tokenizer: Any,
    val_examples: Sequence[Mapping[str, Any]],
    *,
    device: str,
    yes_id: int,
    no_id: int,
    batch_size: int = 64,
    max_false_alarm: float = 0.05,
) -> Dict[str, Any]:
    """Score held-out synthetic verifier val on the ONB frozen-prefill path.

    Prompt prefill runs with every LoRA adapter disabled (host-frozen KV),
    then the final prompt token is re-forwarded with LoRA enabled -- the exact
    ``score_verifier_batch`` decode path used at swarm runtime.
    """
    from onb.prefill_kv import crop_past_key_values

    model.eval()
    id_lists: List[List[int]] = []
    labels: List[int] = []
    for ex in val_examples:
        rendered = render_chat_prompt(
            tokenizer, str(ex["prompt"]), use_chat_template=True
        )
        ids = tokenizer(rendered, add_special_tokens=False).input_ids
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        id_lists.append([int(x) for x in ids])
        labels.append(int((ex.get("metadata") or {}).get("label", int(ex["target"] == "YES"))))
    pad_raw = getattr(tokenizer, "pad_token_id", None)
    if pad_raw is None:
        pad_raw = getattr(tokenizer, "eos_token_id", 0)
    pad_id = int(pad_raw if pad_raw is not None else 0)
    order = sorted(range(len(id_lists)), key=lambda i: len(id_lists[i]))
    diffs = [0.0] * len(id_lists)
    logits_kw = _detect_logits_kw(model)
    lkw = {str(logits_kw): 1} if logits_kw else {}
    autocast_kwargs = dict(
        device_type="cuda" if str(device).startswith("cuda") else "cpu",
        dtype=torch.bfloat16,
        enabled=bool(str(device).startswith("cuda")),
    )
    for start in range(0, len(order), int(batch_size)):
        idxs = order[start : start + int(batch_size)]
        max_len = max(len(id_lists[i]) for i in idxs)
        batch = len(idxs)
        input_ids = torch.full((batch, max_len), pad_id, dtype=torch.long, device=device)
        attention_mask = torch.zeros((batch, max_len), dtype=torch.long, device=device)
        for row, i in enumerate(idxs):
            ids = id_lists[i]
            pos = max_len - len(ids)
            input_ids[row, pos:] = torch.tensor(ids, dtype=torch.long, device=device)
            attention_mask[row, pos:] = 1
        prefill_positions = (attention_mask.long().cumsum(dim=-1) - 1).clamp_min(0)
        last_positions = (attention_mask.sum(dim=-1, keepdim=True) - 1).clamp_min(0)
        with torch.no_grad(), torch.autocast(**autocast_kwargs):
            with model.disable_adapter():
                out = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=prefill_positions,
                    use_cache=True,
                    **lkw,
                )
            past = out.past_key_values
            cropped = crop_past_key_values(past, max_len - 1) if max_len > 1 else past
            out = model(
                input_ids=input_ids[:, -1:],
                attention_mask=attention_mask,
                position_ids=last_positions,
                past_key_values=cropped,
                use_cache=True,
                **lkw,
            )
            logits = out.logits[:, -1, :].float()
            vals = (logits[:, int(yes_id)] - logits[:, int(no_id)]).detach().cpu().tolist()
        for row, i in enumerate(idxs):
            diffs[i] = float(vals[row])
    pos_scores = []
    neg_scores = []
    correct_at_half = 0
    for diff, label in zip(diffs, labels):
        p_yes = swarm_mod.p_yes_from_logits(diff, 0.0)
        if label == 1:
            pos_scores.append(p_yes)
        else:
            neg_scores.append(p_yes)
        if (p_yes >= 0.5) == bool(label):
            correct_at_half += 1
    cal = swarm_mod.calibrate_verifier_threshold(
        pos_scores, neg_scores, max_false_alarm=float(max_false_alarm)
    )
    return {
        "n": len(diffs),
        "positive_p_yes": pos_scores,
        "negative_p_yes": neg_scores,
        "raw_accuracy_at_0_5": correct_at_half / max(1, len(diffs)),
        "calibration": cal,
        "tau_flag": float(cal["tau_flag"]),
        "hard_negative_rejection": float(cal["hard_negative_rejection"]),
        "false_alarm_rate": float(cal["false_alarm_rate"]),
        "gate_metric_path": "onb_frozen_prefill_last_token_lora",
    }


def _collate_verifier_prefix_batch(
    batch_items: Sequence[Mapping[str, Any]],
    pad_id: int,
    device: str,
    yes_id: int,
) -> Dict[str, Any]:
    """Collate prompt-only prefixes for ONB frozen-prefill verifier training."""
    prefixes: List[List[int]] = []
    labels: List[int] = []
    for item in batch_items:
        ids = list(item["input_ids"])
        tlen = int(item.get("target_len", 2))
        prefix = ids[:-tlen] if tlen > 0 else ids
        target_ids = ids[-tlen:] if tlen > 0 else []
        if not prefix:
            prefix = [int(pad_id)]
        prefixes.append([int(x) for x in prefix])
        labels.append(1 if (target_ids and int(target_ids[0]) == int(yes_id)) else 0)
    max_len = max(len(x) for x in prefixes)
    input_ids = torch.full(
        (len(prefixes), max_len), int(pad_id), dtype=torch.long, device=device
    )
    attention_mask = torch.zeros(
        (len(prefixes), max_len), dtype=torch.long, device=device
    )
    for row, ids in enumerate(prefixes):
        pos = max_len - len(ids)
        input_ids[row, pos:] = torch.tensor(ids, dtype=torch.long, device=device)
        attention_mask[row, pos:] = 1
    position_ids = (attention_mask.long().cumsum(dim=-1) - 1).clamp_min(0)
    last_positions = (attention_mask.sum(dim=-1, keepdim=True) - 1).clamp_min(0)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "position_ids": position_ids,
        "last_positions": last_positions,
        "last_input_ids": input_ids[:, -1:],
        "labels": torch.tensor(labels, dtype=torch.long, device=device),
    }


def _train_verifier(
    *,
    args: argparse.Namespace,
    tokenizer: Any,
    base_model_factory,
    out_dir: Path,
) -> Dict[str, Any]:
    t_start = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = getattr(args, "encoded_cache", None)
    labels = swarm_synth.parse_verifier_label(tokenizer)
    yes_id, no_id = int(labels["yes_id"]), int(labels["no_id"])
    cache_used = False
    if cache_path and Path(str(cache_path)).is_file():
        cache = torch.load(str(cache_path), map_location="cpu", weights_only=False)
        encoded_train = list(cache["encoded_train"])
        val_examples = list(cache["val_examples"])
        dataset_stats = dict(cache.get("dataset_stats") or {})
        skipped = int(cache.get("skipped", 0))
        enc_stats = dict(cache.get("enc_stats") or {})
        cache_used = True
        print(json.dumps({
            "adapter": "verifier",
            "dataset_cache": str(cache_path),
            "dataset": (dataset_stats.get("zero_leakage") or {}),
            "encoded_train": len(encoded_train),
            "val": len(val_examples),
            "labels": labels,
        }, indent=2), flush=True)
    else:
        ds = swarm_synth.generate_verifier_dataset(
            train_pos=swarm_synth.DEFAULT_VERIFIER_TRAIN_POS,
            train_neg=swarm_synth.DEFAULT_VERIFIER_TRAIN_NEG,
            val_pos=swarm_synth.DEFAULT_VERIFIER_VAL_POS,
            val_neg=swarm_synth.DEFAULT_VERIFIER_VAL_NEG,
            seed=swarm_synth.VERIFIER_DEFAULT_SEED,
            validate=True,
        )
        train_examples = ds.by_split("train")
        val_examples = ds.by_split("val")
        dataset_stats = dict(ds.stats)
        print(json.dumps({
            "adapter": "verifier",
            "dataset": dataset_stats.get("zero_leakage"),
            "train": len(train_examples),
            "val": len(val_examples),
            "labels": labels,
        }, indent=2), flush=True)
        encoded_train, skipped, enc_stats = tl.encode_examples(
            train_examples, tokenizer, max_seq_len=int(args.max_seq_len)
        )
    print(json.dumps({
        "adapter": "verifier",
        "encoded_train": len(encoded_train),
        "skipped": skipped,
        "max_len": max(len(x["input_ids"]) for x in encoded_train),
        "enc_stats": enc_stats,
    }), flush=True)

    base_model = base_model_factory()
    model, n_trainable, trainable_names = _build_peft_model(
        base_model, rank=int(args.rank), alpha=float(args.alpha)
    )
    init_adapter_dir = getattr(args, "init_adapter_dir", None)
    resumed_from = None
    if init_adapter_dir:
        init_path = Path(str(init_adapter_dir)) / "adapter_model.safetensors"
        if not init_path.is_file():
            raise FileNotFoundError(f"resume adapter weights missing: {init_path}")
        from safetensors.torch import load_file

        state = load_file(str(init_path))
        loaded = 0
        total_trainable = 0
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            total_trainable += 1
            candidates = [name]
            if ".default." in name:
                candidates.append(name.replace(".default.", "."))
            else:
                candidates.append(
                    name.replace(".lora_A.", ".lora_A.default.").replace(
                        ".lora_B.", ".lora_B.default."
                    )
                )
            matched_key = next((k for k in candidates if k in state), None)
            if matched_key is None:
                continue
            with torch.no_grad():
                param.copy_(
                    state[matched_key].to(device=param.device, dtype=param.dtype)
                )
            loaded += 1
        if loaded != total_trainable:
            raise RuntimeError(
                f"resume adapter key mismatch: loaded {loaded}/{total_trainable}"
            )
        resumed_from = str(init_adapter_dir)
        print(json.dumps({
            "adapter": "verifier",
            "resumed_from": resumed_from,
            "loaded_tensors": loaded,
        }), flush=True)
    base_snapshot = _snapshot_frozen_layers(model)
    # Lower layers 0..16 are frozen and have no trainable parameters.  Detach
    # the layer-16 output so autograd never backpropagates through them; this
    # is mathematically identical for the layer 17..27 LoRA gradients and cuts
    # backward compute/memory substantially.
    detach_hook_installed = False
    try:
        lower_layers = model.base_model.model.model.layers
        detach_layer_idx = int(TARGET_LAYERS[0]) - 1
        if detach_layer_idx >= 0 and detach_layer_idx < len(lower_layers):
            def _detach_lower_hook(_module, _inputs, output):
                if isinstance(output, torch.Tensor):
                    return output.detach()
                if isinstance(output, tuple) and output:
                    return (output[0].detach(),) + tuple(output[1:])
                return output

            lower_layers[detach_layer_idx].register_forward_hook(_detach_lower_hook)
            detach_hook_installed = True
    except Exception as exc:
        print(
            json.dumps({
                "adapter": "verifier",
                "warn": f"could not install lower-layer detach hook: {exc}",
            }),
            flush=True,
        )

    verifier_train_path = str(getattr(args, "verifier_train_path", "full"))
    onb_path = verifier_train_path == "onb_frozen_prefill"
    logits_kw = _detect_logits_kw(model)
    onb_logits_pass = {str(logits_kw): 1} if (onb_path and logits_kw) else {}
    from onb.prefill_kv import crop_past_key_values
    optimizer, scheduler = _optimizer_and_scheduler(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(args.lr),
        total_steps=max(
            1,
            int(math.ceil(len(encoded_train) / max(1, int(args.batch_size))))
            * max(1, int(args.epochs)),
        ),
    )
    dtype = tl._dtype_from_name(args.dtype)
    pad_id = int(
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )
    rng = torch.Generator()
    rng.manual_seed(int(args.seed))
    best_gate: Optional[Dict[str, Any]] = None
    best_metric_key: Optional[Tuple[float, float, float]] = None
    best_trainable_state: Optional[Dict[str, torch.Tensor]] = None
    gate_met = False
    epochs_completed = 0
    steps_done = 0
    last_eval_step = -1
    train_losses: List[float] = []
    stop_reason = "epochs_complete"
    gate_check_every = int(getattr(args, "gate_check_every_steps", 0) or 0)
    val_batch_size = int(
        getattr(args, "val_batch_size", 0) or max(8, int(args.batch_size))
    )

    def _check_gate(tag: str, epoch: int) -> bool:
        nonlocal best_gate, best_metric_key, best_trainable_state
        nonlocal gate_met, last_eval_step, stop_reason
        model.eval()
        gate_fn = (
            evaluate_verifier_gate_onb_path
            if onb_path
            else evaluate_verifier_gate
        )
        gate_metrics = gate_fn(
            model,
            tokenizer,
            val_examples,
            device=args.device,
            yes_id=yes_id,
            no_id=no_id,
            batch_size=max(8, val_batch_size),
        )
        if onb_path:
            gate_metrics["gate_metric_path"] = "onb_frozen_prefill_last_token_lora"
        best_gate = gate_metrics
        last_eval_step = steps_done
        metric_key = (
            float(gate_metrics["hard_negative_rejection"]),
            -float(gate_metrics["false_alarm_rate"]),
            float(gate_metrics["raw_accuracy_at_0_5"]),
        )
        if best_metric_key is None or metric_key > best_metric_key:
            best_metric_key = metric_key
            best_trainable_state = {
                name: param.detach().clone()
                for name, param in model.named_parameters()
                if param.requires_grad
            }
        print(json.dumps({
            "adapter": "verifier",
            tag: (epoch + 1) if tag == "val_after_epoch" else steps_done,
            **{k: v for k, v in gate_metrics.items() if k not in ("positive_p_yes", "negative_p_yes")},
            "elapsed_sec": round(time.time() - t_start, 2),
        }), flush=True)
        # Sanity gate exactly as specified: >=92% hard-negative rejection at
        # <=5% false-alarm rate on held-out synthetic validation.
        met = bool(
            float(gate_metrics["hard_negative_rejection"]) >= 0.92
            and float(gate_metrics["false_alarm_rate"]) <= 0.05 + 1e-12
        )
        if met:
            gate_met = True
            stop_reason = "gate_met"
        return met

    # Length-bucketed batches cut padding while preserving shuffled steps.
    batch_size = max(1, int(args.batch_size))
    sorted_items = sorted(encoded_train, key=lambda x: len(x["input_ids"]))
    batches = [
        sorted_items[i : i + batch_size]
        for i in range(0, len(sorted_items), batch_size)
    ]
    for epoch in range(max(1, int(args.epochs))):
        if time.time() - t_start >= float(args.max_train_seconds):
            stop_reason = "time_budget"
            break
        model.train()
        order = torch.randperm(len(batches), generator=rng).tolist()
        epoch_losses: List[float] = []
        stop_epoch = False
        for batch_idx in order:
            if time.time() - t_start >= float(args.max_train_seconds):
                stop_reason = "time_budget"
                stop_epoch = True
                break
            batch_items = batches[int(batch_idx)]
            optimizer.zero_grad(set_to_none=True)
            autocast_kwargs = dict(
                device_type="cuda" if str(args.device).startswith("cuda") else "cpu",
                dtype=dtype,
                enabled=bool(str(args.device).startswith("cuda")),
            )
            if onb_path:
                batch = _collate_verifier_prefix_batch(
                    batch_items, pad_id, args.device, yes_id
                )
                max_len = int(batch["input_ids"].shape[1])
                with torch.autocast(**autocast_kwargs):
                    with torch.no_grad():
                        with model.disable_adapter():
                            pf = model(
                                input_ids=batch["input_ids"],
                                attention_mask=batch["attention_mask"],
                                position_ids=batch["position_ids"],
                                use_cache=True,
                                **onb_logits_pass,
                            )
                        past = pf.past_key_values
                        cropped = (
                            crop_past_key_values(past, max_len - 1)
                            if max_len > 1
                            else past
                        )
                    out = model(
                        input_ids=batch["last_input_ids"],
                        attention_mask=batch["attention_mask"],
                        position_ids=batch["last_positions"],
                        past_key_values=cropped,
                        use_cache=True,
                        **onb_logits_pass,
                    )
                    logits = out.logits[:, -1, :]
                    # Pair order [NO, YES] aligns with binary labels
                    # 0 = NO, 1 = YES from _collate_verifier_prefix_batch.
                    pair_logits = torch.stack(
                        [logits[:, int(no_id)], logits[:, int(yes_id)]], dim=-1
                    ).float()
                    loss = F.cross_entropy(pair_logits, batch["labels"])
            else:
                batch = tl._collate(batch_items, pad_id, args.device)
                with torch.autocast(**autocast_kwargs):
                    try:
                        logits = tl._forward_logits(model, batch, logits_kw)
                    except TypeError:
                        logits_kw = None
                        logits = tl._forward_logits(model, batch, None)
                    loss = tl._compute_loss(
                        logits, batch["labels"], int(batch["max_target"])
                    )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0
            )
            optimizer.step()
            scheduler.step()
            steps_done += 1
            loss_val = float(loss.detach().float().item())
            epoch_losses.append(loss_val)
            train_losses.append(loss_val)
            if steps_done % 50 == 0:
                print(json.dumps({
                    "adapter": "verifier",
                    "epoch": epoch + 1,
                    "step": steps_done,
                    "loss": round(loss_val, 4),
                    "lr": round(float(optimizer.param_groups[0]["lr"]), 6),
                    "elapsed_sec": round(time.time() - t_start, 1),
                }), flush=True)
            if gate_check_every > 0 and steps_done % gate_check_every == 0:
                if _check_gate("val_after_step", epoch):
                    stop_epoch = True
                    break
                model.train()
        if not stop_epoch:
            epochs_completed += 1
        print(json.dumps({
            "adapter": "verifier",
            "epoch_done": epoch + 1,
            "epoch_mean_loss": sum(epoch_losses) / max(1, len(epoch_losses)),
            "steps_done": steps_done,
            "elapsed_sec": round(time.time() - t_start, 2),
        }), flush=True)
        if gate_met:
            break
        if stop_epoch and stop_reason == "time_budget":
            break
        if steps_done != last_eval_step:
            if _check_gate("val_after_epoch", epoch):
                break

    if best_gate is None or steps_done != last_eval_step:
        if not _check_gate("val_final", max(0, int(epochs_completed) - 1)):
            # final metrics recorded even when gate not met
            pass

    if best_trainable_state is not None:
        # Save the best-gate checkpoint rather than a later noisier step.
        with torch.no_grad():
            for name, param in model.named_parameters():
                if param.requires_grad and name in best_trainable_state:
                    param.copy_(
                        best_trainable_state[name].to(
                            device=param.device, dtype=param.dtype
                        )
                    )
    base_unchanged = _frozen_layers_unchanged(model, base_snapshot)
    model.eval()
    model.save_pretrained(str(out_dir))
    adapter_files = sorted(str(p.name) for p in out_dir.iterdir() if p.is_file())
    manifest = {
        "schema": "onb.logic_swarm_adapter_train.v1",
        "adapter_name": "verifier",
        "adapter_role": "inverse_verifier",
        "model": args.model,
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
        "trainable_tensors": len(trainable_names),
        "scope_parity_ok": True,
        "base_layers_0_16_unchanged": bool(base_unchanged),
        "labels": labels,
        "synthetic_dataset": dataset_stats,
        "encoded_cache_used": bool(cache_used),
        "resumed_from": resumed_from,
        "verifier_train_path": verifier_train_path,
        "gate_metric_path": (
            "onb_frozen_prefill_last_token_lora" if onb_path else "full_sequence_lora"
        ),
        "lower_layer_detach_hook": bool(detach_hook_installed),
        "learning_rate": float(args.lr),
        "gate_check_every_steps": int(gate_check_every),
        "val_batch_size": int(val_batch_size),
        "train_examples": len(encoded_train),
        "val_examples": len(val_examples),
        "epochs_planned": int(args.epochs),
        "epochs_completed": int(epochs_completed),
        "steps_done": int(steps_done),
        "train_loss_mean": sum(train_losses) / max(1, len(train_losses)),
        "train_loss_last": train_losses[-1] if train_losses else None,
        "validation": {k: v for k, v in best_gate.items() if k not in ("positive_p_yes", "negative_p_yes")},
        "tau_flag": float(best_gate["tau_flag"]),
        "hard_negative_rejection_gate": 0.92,
        "false_alarm_gate": 0.05,
        "gate_met": bool(gate_met),
        "stop_reason": stop_reason,
        "elapsed_sec": round(time.time() - t_start, 2),
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "training_budget_max_seconds": float(args.max_train_seconds),
    }
    (out_dir / "training_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "adapter": "verifier",
        "saved": str(out_dir),
        "adapter_files": adapter_files,
        "tau_flag": manifest["tau_flag"],
        "hard_negative_rejection": manifest["validation"]["hard_negative_rejection"],
        "false_alarm_rate": manifest["validation"]["false_alarm_rate"],
        "raw_accuracy_at_0_5": manifest["validation"]["raw_accuracy_at_0_5"],
        "gate_met": manifest["gate_met"],
        "elapsed_sec": manifest["elapsed_sec"],
    }, indent=2), flush=True)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return manifest


def _train_parser_b(
    *,
    args: argparse.Namespace,
    tokenizer: Any,
    base_model_factory,
    out_dir: Path,
) -> Dict[str, Any]:
    t_start = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = swarm_synth.generate_parser_b_dataset(
        train=swarm_synth.DEFAULT_PARSER_B_TRAIN,
        val=swarm_synth.DEFAULT_PARSER_B_VAL,
        seed=swarm_synth.PARSER_B_DEFAULT_SEED,
        diverse_fraction=0.60,
        validate=True,
    )
    train_examples = ds.by_split("train")
    val_examples = ds.by_split("val")
    print(json.dumps({
        "adapter": "parser_b",
        "dataset": ds.stats.get("zero_leakage"),
        "train": len(train_examples),
        "val": len(val_examples),
    }, indent=2), flush=True)

    encoded_train, skipped_train, enc_stats_train = tl.encode_examples(
        train_examples, tokenizer, max_seq_len=int(args.max_seq_len)
    )
    encoded_val, skipped_val, enc_stats_val = tl.encode_examples(
        val_examples, tokenizer, max_seq_len=int(args.max_seq_len)
    )
    print(json.dumps({
        "adapter": "parser_b",
        "encoded_train": len(encoded_train),
        "skipped_train": skipped_train,
        "encoded_val": len(encoded_val),
        "skipped_val": skipped_val,
        "max_train_len": max(len(x["input_ids"]) for x in encoded_train),
        "max_val_len": max(len(x["input_ids"]) for x in encoded_val),
    }), flush=True)

    base_model = base_model_factory()
    model, n_trainable, trainable_names = _build_peft_model(
        base_model, rank=int(args.rank), alpha=float(args.alpha)
    )
    base_snapshot = _snapshot_frozen_layers(model)
    logits_kw = _detect_logits_kw(model)
    optimizer, scheduler = _optimizer_and_scheduler(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(args.lr),
        total_steps=max(
            1,
            int(math.ceil(len(encoded_train) / max(1, int(args.batch_size))))
            * max(1, int(args.epochs)),
        ),
    )
    dtype = tl._dtype_from_name(args.dtype)
    pad_id = int(
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )
    rng = torch.Generator()
    rng.manual_seed(int(args.seed) + 1)
    best_val: Optional[Dict[str, Any]] = None
    teacher_forced_met = False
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
            batch_items = [
                encoded_train[i] for i in order[start : start + int(args.batch_size)]
            ]
            batch = tl._collate(batch_items, pad_id, args.device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type="cuda" if str(args.device).startswith("cuda") else "cpu",
                dtype=dtype,
                enabled=bool(str(args.device).startswith("cuda")),
            ):
                try:
                    logits = tl._forward_logits(model, batch, logits_kw)
                except TypeError:
                    logits_kw = None
                    logits = tl._forward_logits(model, batch, None)
                loss = tl._compute_loss(logits, batch["labels"], int(batch["max_target"]))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0
            )
            optimizer.step()
            scheduler.step()
            steps_done += 1
            loss_val = float(loss.detach().float().item())
            epoch_losses.append(loss_val)
            train_losses.append(loss_val)
            if steps_done % 50 == 0:
                print(json.dumps({
                    "adapter": "parser_b",
                    "epoch": epoch + 1,
                    "step": steps_done,
                    "loss": round(loss_val, 4),
                    "elapsed_sec": round(time.time() - t_start, 1),
                }), flush=True)
        epochs_completed += 1
        print(json.dumps({
            "adapter": "parser_b",
            "epoch_done": epoch + 1,
            "epoch_mean_loss": sum(epoch_losses) / max(1, len(epoch_losses)),
            "elapsed_sec": round(time.time() - t_start, 2),
        }), flush=True)
        val_metrics = tl.evaluate_teacher_forced(
            model,
            encoded_val,
            pad_id=pad_id,
            device=args.device,
            logits_kw=logits_kw,
            batch_size=max(8, int(args.batch_size)),
        )
        best_val = val_metrics
        print(json.dumps({
            "adapter": "parser_b",
            "val_after_epoch": epoch + 1,
            **val_metrics,
            "elapsed_sec": round(time.time() - t_start, 2),
        }), flush=True)
        if float(val_metrics["exact_accuracy"]) >= float(args.parser_b_stop_threshold):
            teacher_forced_met = True
            stop_reason = "teacher_forced_threshold_met"
            break

    if best_val is None:
        best_val = tl.evaluate_teacher_forced(
            model,
            encoded_val,
            pad_id=pad_id,
            device=args.device,
            logits_kw=logits_kw,
            batch_size=max(8, int(args.batch_size)),
        )
        teacher_forced_met = float(best_val["exact_accuracy"]) >= float(
            args.parser_b_stop_threshold
        )

    val_constrained = tl.evaluate_constrained_sample(
        model,
        tokenizer,
        val_examples,
        device=args.device,
        per_op=int(args.val_gen_sample_per_op),
    )
    print(json.dumps({"adapter": "parser_b", "val_constrained_sample": val_constrained}), flush=True)
    gate_met = bool(
        float(best_val["exact_accuracy"]) >= 0.95
        and float(val_constrained["exact_accuracy"]) >= 0.95
    )
    base_unchanged = _frozen_layers_unchanged(model, base_snapshot)
    model.eval()
    model.save_pretrained(str(out_dir))
    adapter_files = sorted(str(p.name) for p in out_dir.iterdir() if p.is_file())
    manifest = {
        "schema": "onb.logic_swarm_adapter_train.v1",
        "adapter_name": "parser_b",
        "adapter_role": "parser_b",
        "model": args.model,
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
        "trainable_tensors": len(trainable_names),
        "scope_parity_ok": True,
        "base_layers_0_16_unchanged": bool(base_unchanged),
        "synthetic_dataset": ds.stats,
        "train_examples": len(encoded_train),
        "val_examples": len(encoded_val),
        "epochs_planned": int(args.epochs),
        "epochs_completed": int(epochs_completed),
        "steps_done": int(steps_done),
        "train_loss_mean": sum(train_losses) / max(1, len(train_losses)),
        "train_loss_last": train_losses[-1] if train_losses else None,
        "val_teacher_forced": best_val,
        "val_constrained_sample": val_constrained,
        "val_threshold": 0.95,
        "gate_met": bool(gate_met),
        "stop_reason": stop_reason,
        "elapsed_sec": round(time.time() - t_start, 2),
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "training_budget_max_seconds": float(args.max_train_seconds),
    }
    (out_dir / "training_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "adapter": "parser_b",
        "saved": str(out_dir),
        "adapter_files": adapter_files,
        "val_teacher_forced_exact": best_val["exact_accuracy"],
        "val_constrained_exact": val_constrained["exact_accuracy"],
        "gate_met": manifest["gate_met"],
        "elapsed_sec": manifest["elapsed_sec"],
    }, indent=2), flush=True)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return manifest


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--only", choices=["both", "verifier", "parser_b"], default="both")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--seed", type=int, default=20261230)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=16.0)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--verifier-lr", type=float, default=5e-4)
    parser.add_argument("--parser-b-lr", type=float, default=4e-4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-seq-len", type=int, default=768)
    parser.add_argument("--max-train-seconds-verifier", type=float, default=220.0)
    parser.add_argument("--max-train-seconds-parser-b", type=float, default=280.0)
    parser.add_argument("--parser-b-stop-threshold", type=float, default=0.975)
    parser.add_argument("--val-gen-sample-per-op", type=int, default=4)
    parser.add_argument("--init-adapter-dir", default=None)
    parser.add_argument("--encoded-cache", default=None)
    parser.add_argument("--val-batch-size", type=int, default=32)
    parser.add_argument("--gate-check-every-steps", type=int, default=0)
    parser.add_argument(
        "--verifier-train-path",
        choices=["full", "onb_frozen_prefill"],
        default="full",
    )
    args = parser.parse_args(argv)

    torch.manual_seed(int(args.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(args.seed))
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def base_model_factory():
        _tok, model = tl.load_base_model(args.model, args.device, args.dtype)
        return model

    manifests: Dict[str, Any] = {}
    if args.only in ("both", "verifier"):
        v_args = argparse.Namespace(**dict(vars(args), lr=float(args.verifier_lr), max_train_seconds=float(args.max_train_seconds_verifier)))
        manifests["verifier"] = _train_verifier(
            args=v_args,
            tokenizer=tokenizer,
            base_model_factory=base_model_factory,
            out_dir=out_root / "verifier",
        )
    if args.only in ("both", "parser_b"):
        p_args = argparse.Namespace(**dict(vars(args), lr=float(args.parser_b_lr), max_train_seconds=float(args.max_train_seconds_parser_b)))
        manifests["parser_b"] = _train_parser_b(
            args=p_args,
            tokenizer=tokenizer,
            base_model_factory=base_model_factory,
            out_dir=out_root / "parser_b",
        )
    summary = {
        "schema": "onb.logic_swarm_adapters_summary.v1",
        "model": args.model,
        "out_root": str(out_root),
        "merged": False,
        "rank": int(args.rank),
        "alpha": float(args.alpha),
        "layers_to_transform": list(TARGET_LAYERS),
        "manifests": manifests,
        "all_gates_met": bool(
            manifests
            and all(bool(m.get("gate_met")) for m in manifests.values())
        ),
        "elapsed_sec": round(time.time() - t0, 2),
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (out_root / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "out_root": str(out_root),
        "all_gates_met": summary["all_gates_met"],
        "elapsed_sec": summary["elapsed_sec"],
        "adapters": {
            k: {
                "gate_met": v.get("gate_met"),
                "merged": v.get("merged"),
                "adapter_files": v.get("adapter_files"),
            }
            for k, v in manifests.items()
        },
    }, indent=2), flush=True)
    return 0 if summary["all_gates_met"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
