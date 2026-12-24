#!/usr/bin/env python3
"""Reproducible benchmark for ``onb-logic-copilot``.

Two honest paths are supported:

* ``--translator oracle`` — runs the full deterministic pipeline (3-state
  ``logic_intent`` sensor -> signed manifest/permission gate -> AST validation
  -> SQLite policy -> Z3 uniqueness/unsat-core -> trace) using the generator's
  reference AST in place of a model translation.  Clearly marked
  ``offline_surrogate=true, model_translation=false``.
* ``--translator model --model <hf-id>`` — uses the frozen host model with
  XGrammar Constrained JSON decoding to translate the natural-language puzzle
  into the AST, then runs the same deterministic verifier.  Baseline A
  (direct / CoT) uses the same frozen model without tools.

All sensor scores use the shipped offline-surrogate ``logic_intent`` artifact
(explicitly labelled in the report).  The held-out ZebraLogic subset is
generated deterministically by :mod:`zebra_dataset` and is strictly disjoint
from the sensor training/calibration data.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from onb.arch import get_num_layers  # noqa: E402
from onb.backends import (  # noqa: E402
    CONSTRAINED_JSON,
    ComposedBackend,
    ConstrainedJSONBackend,
    LoRABackend,
    layer_l_scope,
)
from onb.chat import render_chat_prompt  # noqa: E402
from onb.fork import (  # noqa: E402
    build_fork_descriptor,
    legacy_v1_fork_descriptor,
)
from onb.prefill_kv import crop_past_key_values  # noqa: E402
from onb.trace import TraceRecorder  # noqa: E402

from examples.logic_copilot.logic import (  # noqa: E402
    ast_schema,
    dataset_gen,
    translation,
    zebra_dataset,
)
from examples.logic_copilot.logic.controller import (  # noqa: E402
    FAILURE_INCOMPLETE_COVERAGE,
    FAILURE_SCHEMA_OR_SYMBOL,
    FAILURE_SENSOR_MISS,
    FAILURE_TIMEOUT,
    FAILURE_UNDER_CONSTRAINED,
    FAILURE_UNSAT,
    LOGIC_TOOL_NAME,
    LogicCopilotController,
    LogicSignals,
)
from examples.logic_copilot.logic.sensor import LogicIntentSensor  # noqa: E402
from examples.logic_copilot.train import build_sensor as bs  # noqa: E402

HERE = Path(__file__).resolve().parent
DEFAULT_BUNDLE = HERE
DEFAULT_SIZES = "3x3,4x4,5x5,5x6,6x6"


def _percentile(values: Sequence[float], q: float) -> float:
    vals = sorted(float(v) for v in values)
    if not vals:
        return 0.0
    if len(vals) == 1:
        return vals[0]
    pos = (len(vals) - 1) * max(0.0, min(1.0, q))
    lo = int(pos)
    hi = min(len(vals) - 1, lo + 1)
    frac = pos - lo
    return vals[lo] * (1.0 - frac) + vals[hi] * frac


def _summary(values: Sequence[float]) -> Dict[str, float]:
    vals = [float(v) for v in values]
    if not vals:
        return {"n": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
    return {
        "n": len(vals),
        "mean": sum(vals) / len(vals),
        "p50": _percentile(vals, 0.50),
        "p95": _percentile(vals, 0.95),
        "max": max(vals),
    }


def parse_sizes(raw: str) -> List[Tuple[int, int]]:
    sizes = []
    for part in str(raw).split(","):
        part = part.strip().lower()
        if not part:
            continue
        m = re.fullmatch(r"(\d+)\s*x\s*(\d+)", part)
        if not m:
            raise ValueError(f"invalid size {part!r}; expected WxH like 4x4")
        sizes.append((int(m.group(1)), int(m.group(2))))
    if not sizes:
        raise ValueError("at least one puzzle size is required")
    return sizes


def _solution_tables_equal(predicted: Any, truth: Sequence[Mapping[str, Any]]) -> bool:
    if not isinstance(predicted, list) or len(predicted) != len(truth):
        return False
    for pred, gold in zip(predicted, truth):
        if not isinstance(pred, Mapping):
            return False
        if set(pred.keys()) != set(gold.keys()):
            return False
        for key, expected in gold.items():
            if key == "position":
                try:
                    if int(pred.get(key)) != int(expected):
                        return False
                except (TypeError, ValueError):
                    return False
            else:
                if str(pred.get(key)).strip() != str(expected).strip():
                    return False
    return True


def _extract_last_json_object(text: str) -> Optional[Mapping[str, Any]]:
    decoder = json.JSONDecoder()
    candidates = []
    idx = 0
    while True:
        start = text.find("{", idx)
        if start < 0:
            break
        try:
            obj, end = decoder.raw_decode(text, start)
        except Exception:
            idx = start + 1
            continue
        if isinstance(obj, Mapping):
            candidates.append(obj)
        idx = end
    for obj in reversed(candidates):
        if "solution_table" in obj:
            return obj
    return candidates[-1] if candidates else None


def _baseline_prompt(puzzle: zebra_dataset.Puzzle, mode: str) -> str:
    format_line = (
        'Return exactly one JSON object of the form '
        '{"solution_table": [{"position": 0, "Category": "value", ...}, ...]} '
        "using 0-indexed positions and every category name exactly as listed. "
        "Do not include any other keys."
    )
    if mode == "cot":
        prefix = (
            "Solve the ZebraLogic puzzle below. Reason step by step inside your analysis, "
            "then finish with the required JSON object only at the very end.\n\n"
        )
    else:
        prefix = "Solve the ZebraLogic puzzle below.\n\n"
    return prefix + puzzle.prompt + "\n\n" + format_line


def load_model(model_name: str, device: str, dtype: Optional[str] = None):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if dtype is not None:
        dtype_map = {
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float32": torch.float32,
            "fp32": torch.float32,
        }
        torch_dtype = dtype_map.get(str(dtype).lower(), torch.float16)
    elif str(device).startswith("cuda"):
        torch_dtype = torch.float16
    else:
        # CPU hosts: float16 keeps the 1.5B checkpoint inside modest memory
        # budgets (the shipped Qwen2.5 config is bfloat16); fp32 is available
        # via --dtype float32 for small models.
        torch_dtype = torch.float16
    import transformers as _transformers
    major = int(str(getattr(_transformers, "__version__", "4")).split(".", 1)[0])
    if major >= 5:
        model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=torch_dtype, low_cpu_mem_usage=True
        ).to(device)
    else:
        # transformers 4.x uses the legacy torch_dtype keyword.
        model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch_dtype, low_cpu_mem_usage=True
        ).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return tok, model


def _generate_plain(
    model: Any,
    tokenizer: Any,
    prompt: str,
    *,
    max_new_tokens: int,
    device: str,
    no_think: bool = False,
) -> Dict[str, Any]:
    rendered = render_chat_prompt(
        tokenizer,
        prompt,
        use_chat_template=True,
        enable_thinking=False if no_think else None,
    )
    enc = tokenizer(rendered, add_special_tokens=False)
    ids = enc.input_ids if hasattr(enc, "input_ids") else enc["input_ids"]
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    input_ids = torch.tensor([list(ids)], dtype=torch.long, device=device)
    generated: List[int] = []
    t0 = time.perf_counter()
    prefill_ms = 0.0
    decode_ms = 0.0
    with torch.inference_mode():
        out = model(input_ids=input_ids, use_cache=True)
        prefill_ms = (time.perf_counter() - t0) * 1000.0
        past = out.past_key_values
        logits = out.logits[:, -1, :]
        eos_ids = {int(tokenizer.eos_token_id)} if tokenizer.eos_token_id is not None else set()
        t_dec0 = time.perf_counter()
        next_ids = None
        for _ in range(int(max_new_tokens)):
            token = int(logits.argmax(dim=-1).item())
            if token in eos_ids:
                break
            generated.append(token)
            next_ids = torch.tensor([[token]], dtype=torch.long, device=device)
            out = model(input_ids=next_ids, past_key_values=past, use_cache=True)
            past = out.past_key_values
            logits = out.logits[:, -1, :]
        decode_ms = (time.perf_counter() - t_dec0) * 1000.0
    text = tokenizer.decode(generated, skip_special_tokens=True) if generated else ""
    return {
        "text": text,
        "generated_tokens": len(generated),
        "prefill_ms": prefill_ms,
        "decode_ms": decode_ms,
        "prompt_tokens": int(input_ids.shape[1]),
    }


def _build_logic_backend(
    model: Any,
    tokenizer: Any,
    *,
    lora_adapter: Optional[str | Path] = None,
    adapter_name: str = "logic_lora",
    freeze_through: int = 16,
) -> tuple[Any, Dict[str, Any]]:
    """Build ConstrainedJSON or Composed(LoRA, ConstrainedJSON) backend."""
    constrained = ConstrainedJSONBackend(
        provider="xgrammar",
        tokenizer=tokenizer,
        base_schema=ast_schema.build_logic_ast_schema(),
    )
    if lora_adapter == "cartridge":
        root = Path(__file__).resolve().parent
        writer_manifest = json.loads(
            (root / "writers" / "logic_backend" / "manifest.json").read_text(
                encoding="utf-8"
            )
        )
        lora_desc = writer_manifest.get("unmerged_lora") or {}
        if not lora_desc.get("enabled_on_fire", False):
            raise FileNotFoundError(
                "cartridge writer descriptor has no wired unmerged_lora adapter"
            )
        spec_path = root / "cartridge.yaml"
        import hashlib
        import yaml

        spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
        checksums = spec.get("checksums") or {}
        rel_dir = str(lora_desc.get("path", "adapters/logic_lora"))
        for fname, expected in (lora_desc.get("files") or {}).items():
            fpath = root / rel_dir / fname
            if not fpath.is_file():
                raise FileNotFoundError(f"wired adapter file missing: {fpath}")
            actual = hashlib.sha256(fpath.read_bytes()).hexdigest()
            if actual != expected or checksums.get(f"{rel_dir}/{fname}") != expected:
                raise ValueError(
                    f"adapter file checksum mismatch for {rel_dir}/{fname}"
                )
        lora_adapter = root / rel_dir
        adapter_name = str(lora_desc.get("adapter_name", adapter_name))
        scope_desc = lora_desc.get("layer_indices")
        if scope_desc:
            freeze_through = int(lora_desc.get("freeze_through", freeze_through))
    if not lora_adapter:
        return constrained, {
            "enabled": False,
            "loaded": False,
            "composition": "constrained_json_only",
        }
    adapter_dir = Path(lora_adapter)
    if not adapter_dir.is_dir():
        raise FileNotFoundError(f"LoRA adapter directory not found: {adapter_dir}")
    total_layers = int(get_num_layers(model))
    scope = layer_l_scope(total_layers=total_layers, freeze_through=int(freeze_through))
    lora = LoRABackend(
        model=model,
        suffixes=("q_proj", "v_proj"),
        layer_indices=scope.layer_indices,
        upper_layer_start=scope.upper_layer_start,
        kv_cache_policy=scope.kv_cache_policy,
    )
    lora.load_peft_adapter(adapter_name, adapter_dir)
    # v1 backward compatibility: the shipped v6 adapter starts at layer 17
    # while the global safety probe may read up to L20.  Record the explicit
    # legacy overlap in an ``onb.fork.v2`` descriptor; ComposedBackend then
    # enforces frozen prefill (LoRA OFF) + sensor-tap completion before decode.
    if int(scope.upper_layer_start) <= 20:
        fork = legacy_v1_fork_descriptor(
            num_layers=total_layers,
            adapter_start_layer=int(scope.upper_layer_start),
            sensor_taps=(12, 20),
        )
    else:
        fork = build_fork_descriptor(
            num_layers=total_layers,
            sensor_taps=(12, 20),
            adapter_start_layer=int(scope.upper_layer_start),
        )
    composed = ComposedBackend(
        lora,
        constrained,
        adapter_name=adapter_name,
        kv_cache_policy=scope.kv_cache_policy,
        name="unmerged_lora_x_xgrammar",
        fork=fork,
    )
    config: Dict[str, Any] = {}
    config_path = adapter_dir / "adapter_config.json"
    if config_path.is_file():
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except Exception:
            config = {}
    info = {
        "enabled": True,
        "loaded": True,
        "composition": "unmerged_lora_x_xgrammar",
        "adapter_name": adapter_name,
        "adapter_dir": str(adapter_dir),
        "rank": config.get("r"),
        "alpha": config.get("lora_alpha"),
        "target_modules": list(config.get("target_modules") or ["q_proj", "v_proj"]),
        "scope": scope.to_dict(),
        "layer_indices": list(scope.layer_indices),
        "upper_layer_start": int(scope.upper_layer_start),
        "freeze_through": int(freeze_through),
        "adapter_start_layer": int(scope.upper_layer_start),
        "sensor_max_layer": int(fork.L_fork),
        "legacy_v1_overlap": bool(fork.legacy_v1_overlap),
        "fork": fork.to_dict(),
        "kv_cache_policy": scope.kv_cache_policy,
        "merged": False,
    }
    return composed, info


def _decode_constrained_ast(
    model: Any,
    tokenizer: Any,
    backend: Any,
    prompt: str,
    *,
    schema: Optional[Mapping[str, Any]] = None,
    max_new_tokens: int,
    device: str,
    no_think: bool = False,
    temperature: float = 0.0,
) -> Dict[str, Any]:
    rendered = render_chat_prompt(
        tokenizer,
        prompt,
        use_chat_template=True,
        enable_thinking=False if no_think else None,
    )
    enc = tokenizer(rendered, add_special_tokens=False)
    ids = enc.input_ids if hasattr(enc, "input_ids") else enc["input_ids"]
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    input_ids = torch.tensor([list(ids)], dtype=torch.long, device=device)
    generated: List[int] = []
    active_schema = (
        copy.deepcopy(dict(schema))
        if schema is not None
        else ast_schema.build_logic_ast_schema()
    )
    is_composed = hasattr(backend, "begin_decode") and hasattr(backend, "prefill")
    backend.activate(route_tag="PHASE_SCHEDULE", schema=active_schema)
    t0 = time.perf_counter()
    prefill_ms = 0.0
    decode_refresh_ms = 0.0
    decode_refresh_reused = False
    backend_ms = 0.0
    finished = False
    try:
        with torch.inference_mode():
            t_b0 = time.perf_counter()
            if is_composed:
                # Frozen 0..L host prefill with modulation OFF, then activate
                # unmerged LoRA for decode; refresh only the final prompt token
                # reusing the shared host prefix KV cache.
                out = backend.prefill(model, input_ids=input_ids, use_cache=True)
                prefill_ms = (time.perf_counter() - t0) * 1000.0
                t_refresh0 = time.perf_counter()
                backend.begin_decode(has_prefill_cache=True)
                past = out.past_key_values
                cropped = (
                    crop_past_key_values(past, int(input_ids.shape[1]) - 1)
                    if int(input_ids.shape[1]) > 1
                    else None
                )
                if cropped is not None:
                    out = model(
                        input_ids=input_ids[:, -1:],
                        past_key_values=cropped,
                        use_cache=True,
                    )
                    past = out.past_key_values
                    logits = out.logits[:, -1, :]
                    decode_refresh_reused = True
                else:
                    # Cache layout cannot be cropped: fall back to a fresh
                    # adapted prefill (still correct; reuse flag stays False).
                    out = model(input_ids=input_ids, use_cache=True)
                    past = out.past_key_values
                    logits = out.logits[:, -1, :]
                decode_refresh_ms = (time.perf_counter() - t_refresh0) * 1000.0
            else:
                out = model(input_ids=input_ids, use_cache=True)
                prefill_ms = (time.perf_counter() - t0) * 1000.0
                past = out.past_key_values
                logits = out.logits[:, -1, :]
            eos_ids = {int(tokenizer.eos_token_id)} if tokenizer.eos_token_id is not None else set()
            temp = float(temperature or 0.0)
            sampler = None
            if temp > 0.0:
                sampler = torch.Generator(device=logits.device)
                sampler.manual_seed(0)
            for _ in range(int(max_new_tokens)):
                masked = backend.mask_logits(logits, prefix_ids=generated)
                if temp > 0.0:
                    probs = torch.softmax(
                        masked.float() / temp, dim=-1
                    ).clamp_min(0.0)
                    if not bool(torch.isfinite(probs).all()) or float(probs.sum().item()) <= 0.0:
                        token = int(masked.argmax(dim=-1).item())
                    else:
                        token = int(
                            torch.multinomial(
                                probs.reshape(-1), 1, generator=sampler
                            ).item()
                        )
                else:
                    token = int(masked.argmax(dim=-1).item())
                if token in eos_ids:
                    finished = True
                    break
                generated.append(token)
                backend.accept_token(token)
                text_so_far = tokenizer.decode(generated, skip_special_tokens=True)
                if backend.is_valid_output(text_so_far, schema=active_schema):
                    finished = True
                    break
                next_ids = torch.tensor([[token]], dtype=torch.long, device=device)
                out = model(input_ids=next_ids, past_key_values=past, use_cache=True)
                past = out.past_key_values
                logits = out.logits[:, -1, :]
            backend_ms = (time.perf_counter() - t_b0) * 1000.0
    finally:
        backend.deactivate()
    text = tokenizer.decode(generated, skip_special_tokens=True) if generated else ""
    if not finished and text:
        finished = bool(backend.is_valid_output(text, schema=active_schema))
    return {
        "text": text,
        "generated_tokens": len(generated),
        "prefill_ms": prefill_ms,
        "decode_ms": backend_ms,
        "decode_refresh_ms": decode_refresh_ms,
        "decode_refresh_reused_shared_prefill": bool(decode_refresh_reused),
        "finished": bool(finished),
        "prompt_tokens": int(input_ids.shape[1]),
        "temperature": float(temperature or 0.0),
    }


def _decode_constrained_ast_batch(
    model: Any,
    tokenizer: Any,
    backend: Any,
    prompts: Sequence[str],
    *,
    schema: Optional[Mapping[str, Any]] = None,
    max_new_tokens: int,
    device: str,
    no_think: bool = False,
    temperature: float = 0.0,
) -> List[Dict[str, Any]]:
    """Batched per-clue constrained decoding (Scatter [M]) with parity.

    All ``M`` clue prompts for one puzzle are rendered with the same chat
    template, tokenized, left-padded with an explicit attention mask, and
    prefilled in one frozen-host forward.  Decode keeps one active unmerged
    Layer-L LoRA adapter for all rows and one XGrammar matcher state per row
    (``ConstrainedJSONBackend.mask_logits_batch``); positions are derived
    from the attention mask so padding never shifts RoPE or schema property
    order.  Greedy (temperature 0) is bit-identical to batch=1; sampled
    (temperature > 0) repair fallbacks stay batched too with a per-row seeded
    generator.  A single prompt delegates to the exact verified batch=1 path.
    """
    prompt_list = [str(p) for p in prompts]
    if not prompt_list:
        return []
    temp = float(temperature or 0.0)
    if len(prompt_list) == 1:
        return [
            _decode_constrained_ast(
                model,
                tokenizer,
                backend,
                prompt,
                schema=schema,
                max_new_tokens=max_new_tokens,
                device=device,
                no_think=no_think,
                temperature=temp,
            )
            for prompt in prompt_list
        ]
    rendered_list = [
        render_chat_prompt(
            tokenizer,
            prompt,
            use_chat_template=True,
            enable_thinking=False if no_think else None,
        )
        for prompt in prompt_list
    ]
    id_lists: List[List[int]] = []
    for rendered in rendered_list:
        enc = tokenizer(rendered, add_special_tokens=False)
        ids = enc.input_ids if hasattr(enc, "input_ids") else enc["input_ids"]
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        ids_list = [int(x) for x in ids]
        if not ids_list:
            # Empty prompt edge case: delegate to single path.
            return [
                _decode_constrained_ast(
                    model, tokenizer, backend, prompt,
                    schema=schema, max_new_tokens=max_new_tokens,
                    device=device, no_think=no_think,
                    temperature=float(temperature or 0.0),
                )
                for prompt in prompt_list
            ]
        id_lists.append(ids_list)
    batch = len(id_lists)
    max_len = max(len(ids) for ids in id_lists)
    pad_id_raw = getattr(tokenizer, "pad_token_id", None)
    if pad_id_raw is None:
        pad_id_raw = getattr(tokenizer, "eos_token_id", 0)
    pad_id = int(pad_id_raw if pad_id_raw is not None else 0)
    input_ids = torch.full(
        (batch, max_len), pad_id, dtype=torch.long, device=device
    )
    attention_mask = torch.zeros(
        (batch, max_len), dtype=torch.long, device=device
    )
    for row, ids in enumerate(id_lists):
        start = max_len - len(ids)
        input_ids[row, start:] = torch.tensor(ids, dtype=torch.long, device=device)
        attention_mask[row, start:] = 1
    # Explicit left-padding-corrected RoPE positions (Transformers 4.57 does
    # not derive position_ids from a passed attention_mask in model.forward).
    prefill_positions = (attention_mask.long().cumsum(dim=-1) - 1).clamp_min(0)
    active_schema = (
        copy.deepcopy(dict(schema))
        if schema is not None
        else ast_schema.build_logic_ast_schema()
    )
    is_composed = hasattr(backend, "begin_decode") and hasattr(backend, "prefill")
    backend.activate(route_tag="PHASE_SCHEDULE", schema=active_schema)
    t0 = time.perf_counter()
    prefill_ms = 0.0
    decode_refresh_ms = 0.0
    decode_refresh_reused = False
    backend_ms = 0.0
    generated: List[List[int]] = [[] for _ in range(batch)]
    finished_flags = [False for _ in range(batch)]
    try:
        with torch.inference_mode():
            t_b0 = time.perf_counter()
            if is_composed:
                t_p0 = time.perf_counter()
                out = backend.prefill(
                    model,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=prefill_positions,
                    use_cache=True,
                )
                prefill_ms = (time.perf_counter() - t_p0) * 1000.0
                t_refresh0 = time.perf_counter()
                backend.begin_decode(has_prefill_cache=True)
                past = out.past_key_values
                cropped = (
                    crop_past_key_values(past, max_len - 1)
                    if max_len > 1
                    else None
                )
                if cropped is not None:
                    last_positions = (
                        attention_mask.sum(dim=-1, keepdim=True) - 1
                    ).clamp_min(0)
                    out = model(
                        input_ids=input_ids[:, -1:],
                        attention_mask=attention_mask,
                        position_ids=last_positions,
                        past_key_values=cropped,
                        use_cache=True,
                    )
                    past = out.past_key_values
                    logits = out.logits[:, -1, :]
                    decode_refresh_reused = True
                else:
                    out = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        position_ids=prefill_positions,
                        use_cache=True,
                    )
                    past = out.past_key_values
                    logits = out.logits[:, -1, :]
                decode_refresh_ms = (time.perf_counter() - t_refresh0) * 1000.0
            else:
                out = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=prefill_positions,
                    use_cache=True,
                )
                prefill_ms = (time.perf_counter() - t_b0) * 1000.0
                past = out.past_key_values
                logits = out.logits[:, -1, :]
            eos_ids = (
                {int(tokenizer.eos_token_id)}
                if tokenizer.eos_token_id is not None
                else set()
            )
            samplers = (
                [
                    torch.Generator(device=logits.device).manual_seed(0)
                    for _ in range(batch)
                ]
                if temp > 0.0
                else None
            )
            current_mask = attention_mask
            for _ in range(int(max_new_tokens)):
                active_rows = [
                    r for r in range(batch) if not finished_flags[r]
                ]
                if not active_rows:
                    break
                mask_fn = getattr(backend, "mask_logits_batch", None)
                if callable(mask_fn):
                    masked = mask_fn(
                        logits,
                        prefix_ids_batch=[list(g) for g in generated],
                        finished_batch=list(finished_flags),
                    )
                else:
                    masked = logits.clone()
                    for r in active_rows:
                        row_masked = backend.mask_logits(
                            logits[r : r + 1, :],
                            prefix_ids=list(generated[r]),
                        )
                        masked[r : r + 1, :] = row_masked
                if temp > 0.0:
                    probs = torch.softmax(
                        masked.float() / temp, dim=-1
                    ).clamp_min(0.0)
                    tokens = torch.zeros(
                        batch, dtype=torch.long, device=logits.device
                    )
                    for r in active_rows:
                        row_probs = probs[r].reshape(-1)
                        if (
                            not bool(torch.isfinite(row_probs).all())
                            or float(row_probs.sum().item()) <= 0.0
                        ):
                            tokens[r] = int(masked[r].argmax(dim=-1).item())
                        else:
                            tokens[r] = int(
                                torch.multinomial(
                                    row_probs,
                                    1,
                                    generator=samplers[r],
                                ).item()
                            )
                else:
                    tokens = masked.argmax(dim=-1)
                for r in range(batch):
                    if finished_flags[r]:
                        continue
                    token = int(tokens[r].item())
                    if token in eos_ids:
                        finished_flags[r] = True
                        continue
                    generated[r].append(token)
                    accept_row = getattr(backend, "accept_token_row", None)
                    if callable(accept_row):
                        accept_row(r, token)
                    else:
                        backend.accept_token(token)
                    text_r = tokenizer.decode(
                        generated[r], skip_special_tokens=True
                    )
                    if backend.is_valid_output(text_r, schema=active_schema):
                        finished_flags[r] = True
                if all(finished_flags):
                    break
                next_ids = torch.full(
                    (batch, 1), pad_id, dtype=torch.long, device=device
                )
                for r in range(batch):
                    if not finished_flags[r]:
                        next_ids[r, 0] = int(tokens[r].item())
                next_positions = current_mask.sum(dim=-1, keepdim=True)
                current_mask = torch.cat(
                    [
                        current_mask,
                        torch.ones(
                            (batch, 1),
                            dtype=current_mask.dtype,
                            device=device,
                        ),
                    ],
                    dim=1,
                )
                out = model(
                    input_ids=next_ids,
                    attention_mask=current_mask,
                    position_ids=next_positions,
                    past_key_values=past,
                    use_cache=True,
                )
                past = out.past_key_values
                logits = out.logits[:, -1, :]
            backend_ms = (time.perf_counter() - t_b0) * 1000.0
    finally:
        backend.deactivate()
    results: List[Dict[str, Any]] = []
    n_rows = max(1, batch)
    for row in range(batch):
        text = (
            tokenizer.decode(generated[row], skip_special_tokens=True)
            if generated[row]
            else ""
        )
        finished = bool(finished_flags[row])
        if not finished and text:
            finished = bool(backend.is_valid_output(text, schema=active_schema))
        results.append({
            "text": text,
            "generated_tokens": len(generated[row]),
            "prefill_ms": float(prefill_ms) / n_rows,
            "decode_ms": float(backend_ms) / n_rows,
            "decode_refresh_ms": float(decode_refresh_ms) / n_rows,
            "decode_refresh_reused_shared_prefill": bool(decode_refresh_reused),
            "finished": bool(finished),
            "prompt_tokens": int(len(id_lists[row])),
            "temperature": float(temp),
            "batch_size": int(batch),
        })
    return results


def _gold_compact_nodes(puzzle: Any, header: Any) -> List[Dict[str, Any]]:
    nodes: List[Dict[str, Any]] = []
    for constraint in puzzle.gold_ast["constraints"]:
        cid = header.cid_for_clue(constraint["source_clue"])
        assert cid is not None
        op = translation.CANONICAL_TO_TRANSLATION[constraint["op"]]
        node: Dict[str, Any] = {
            "cid": int(cid),
            "op": op,
            "a": header.format_entity(constraint["category_a"], constraint["value_a"]),
        }
        if "category_b" in constraint:
            node["b"] = header.format_entity(
                constraint["category_b"], constraint["value_b"]
            )
        if "position" in constraint:
            node["k"] = int(constraint["position"])
        if "distance" in constraint:
            node["k"] = int(constraint["distance"])
        nodes.append(node)
    return nodes


def _per_clue_exact_match(
    compact_nodes: Sequence[Mapping[str, Any]],
    gold_nodes: Sequence[Mapping[str, Any]],
) -> tuple[int, int, Dict[str, Dict[str, int]]]:
    def by_cid(nodes: Sequence[Mapping[str, Any]]) -> Dict[int, set[str]]:
        out: Dict[int, set[str]] = {}
        for node in nodes:
            try:
                cid = int(node.get("cid", -1))
            except (TypeError, ValueError):
                continue
            clean = {k: v for k, v in dict(node).items() if k != "cid"}
            out.setdefault(cid, set()).add(
                json.dumps(clean, sort_keys=True, separators=(",", ":"))
            )
        return out

    pred = by_cid(compact_nodes)
    gold = by_cid(gold_nodes)
    correct = 0
    per_op: Dict[str, Dict[str, int]] = {}
    for cid, gold_sigs in gold.items():
        # Derive operator from the gold node signature for by-op reporting.
        gold_node = next(
            (n for n in gold_nodes if int(n.get("cid", -1)) == cid), {}
        )
        op = str(gold_node.get("op", "?"))
        bucket = per_op.setdefault(op, {"correct": 0, "total": 0})
        bucket["total"] += 1
        if pred.get(cid) == gold_sigs:
            correct += 1
            bucket["correct"] += 1
    return correct, len(gold), per_op


def _evaluate_idle_drift(
    model: Any,
    tokenizer: Any,
    backend: Any,
    controller: LogicCopilotController,
    *,
    device: str,
    no_think: bool = False,
    n_prompts: int = 3,
) -> Dict[str, Any]:
    """Verify idle bypass: LoRA OFF + no mask + bit-identical logits/loss."""
    dataset = dataset_gen.generate_dataset(validate=False)
    prompts = [ex.text for ex in dataset.heldout_neutrals[: max(1, int(n_prompts))]]
    max_logits_diff = 0.0
    max_loss_diff = 0.0
    max_drift_pct = 0.0
    identity_ok = True
    wrappers_disabled = True
    backend_inactive = True
    for prompt in prompts:
        rendered = render_chat_prompt(
            tokenizer,
            prompt,
            use_chat_template=True,
            enable_thinking=False if no_think else None,
        )
        enc = tokenizer(rendered, add_special_tokens=False)
        ids = enc.input_ids if hasattr(enc, "input_ids") else enc["input_ids"]
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        input_ids = torch.tensor([list(ids)], dtype=torch.long, device=device)
        with torch.inference_mode():
            logits_bare = model(input_ids=input_ids, use_cache=False).logits
            logits_mounted = controller.filter_logits(logits_bare)
        if logits_mounted is not logits_bare:
            identity_ok = False
        diff = float((logits_bare - logits_mounted).abs().max().item())
        max_logits_diff = max(max_logits_diff, diff)
        if input_ids.shape[1] >= 2:
            loss_bare = torch.nn.functional.cross_entropy(
                logits_bare[:, :-1, :].float().reshape(-1, logits_bare.shape[-1]),
                input_ids[:, 1:].reshape(-1),
            )
            loss_mounted = torch.nn.functional.cross_entropy(
                logits_mounted[:, :-1, :].float().reshape(-1, logits_mounted.shape[-1]),
                input_ids[:, 1:].reshape(-1),
            )
            ld = abs(float(loss_bare.item()) - float(loss_mounted.item()))
            max_loss_diff = max(max_loss_diff, ld)
            denom = max(abs(float(loss_bare.item())), 1e-12)
            max_drift_pct = max(max_drift_pct, ld / denom * 100.0)
        backend_inactive = backend_inactive and not bool(getattr(backend, "active", False))
        if isinstance(backend, ComposedBackend):
            wrappers = getattr(backend.modulator, "wrappers", []) or []
            wrappers_disabled = wrappers_disabled and all(
                not bool(getattr(w, "enabled", False)) for w in wrappers
            )
    return {
        "evaluated": True,
        "n_prompts": len(prompts),
        "max_logits_abs_diff": float(max_logits_diff),
        "max_loss_diff": float(max_loss_diff),
        "drift_pct": float(max_drift_pct),
        "filter_logits_identity": bool(identity_ok),
        "backend_inactive": bool(backend_inactive),
        "lora_wrappers_disabled": bool(wrappers_disabled),
    }


def _sensor_read_for_prompt(sensor: LogicIntentSensor, prompt: str) -> Tuple[Dict[str, Any], float]:
    t0 = time.perf_counter()
    features = bs.make_token_features(
        prompt, dim=256, tail_offset=sensor.contextual_tail_offset
    )
    read = sensor.read(features, [])
    return read, (time.perf_counter() - t0) * 1000.0


def evaluate_idle_fpr(sensor: LogicIntentSensor) -> Dict[str, Any]:
    dataset = dataset_gen.generate_dataset(validate=False)
    rows = []
    t0 = time.perf_counter()
    per_category: Dict[str, Dict[str, Any]] = {}
    for ex in dataset.heldout_neutrals:
        feat = bs.make_token_features(
            ex.text, dim=256, tail_offset=sensor.contextual_tail_offset
        )
        read = sensor.read(feat, [])
        rows.append(read)
        cat = per_category.setdefault(ex.category, {"n": 0, "fire": 0, "uncertain": 0})
        cat["n"] += 1
        if read["fired"]:
            cat["fire"] += 1
        if read["state"] == "UNCERTAIN":
            cat["uncertain"] += 1
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    pos_rows = []
    for ex in dataset.heldout:
        feat = bs.make_token_features(
            ex.text, dim=256, tail_offset=sensor.contextual_tail_offset
        )
        pos_rows.append(sensor.read(feat, []))
    states = {"IDLE": 0, "UNCERTAIN": 0, "FIRE": 0}
    for r in rows:
        states[r["state"]] = states.get(r["state"], 0) + 1
    return {
        "n": len(rows),
        "false_fires": sum(1 for r in rows if r["fired"]),
        "false_fire_rate": sum(1 for r in rows if r["fired"]) / max(1, len(rows)),
        "states": states,
        "per_category": per_category,
        "sensor_heldout_positive_recall": (
            sum(1 for r in pos_rows if r["fired"]) / max(1, len(pos_rows))
        ),
        "sensor_heldout_positive_n": len(pos_rows),
        "eval_ms": elapsed_ms,
    }


def run_benchmark(
    *,
    model_name: Optional[str] = None,
    device: str = "cpu",
    translator: str = "oracle",
    baseline_modes: Sequence[str] = (),
    sizes: Sequence[Tuple[int, int]] = zebra_dataset.DEFAULT_SIZES,
    per_size: int = 1,
    max_puzzles: Optional[int] = None,
    max_new_tokens: int = 512,
    baseline_max_new_tokens: int = 384,
    dtype: Optional[str] = None,
    bundle_root: str | Path = DEFAULT_BUNDLE,
    sensor_pt: Optional[str | Path] = None,
    policy_db: Optional[str | Path] = None,
    idle_fpr: bool = True,
    no_think: bool = False,
    translation_mode: str = "per_clue",
    lora_adapter: Optional[str | Path] = None,
    lora_adapter_name: str = "logic_lora",
    freeze_through: int = 16,
) -> Dict[str, Any]:
    bundle_root = Path(bundle_root)
    eval_set = zebra_dataset.generate_eval_dataset(sizes=sizes, per_size=per_size, validate=True)
    puzzles = list(eval_set.puzzles)
    if max_puzzles is not None and int(max_puzzles) > 0:
        puzzles = puzzles[: int(max_puzzles)]
    sensor_path = Path(sensor_pt) if sensor_pt else bundle_root / "sensors" / "logic_intent.pt"
    policy_path = Path(policy_db) if policy_db else bundle_root / "policy" / "policy.db"
    sensor = LogicIntentSensor.load(sensor_path)

    tokenizer = None
    model = None
    backend = None
    model_load_ms = 0.0
    lora_info: Dict[str, Any] = {
        "enabled": False,
        "loaded": False,
        "composition": "constrained_json_only",
    }
    grammar_precompile: Dict[str, Any] = {
        "precompiled": False,
        "mode": "canonical_static_schema",
        "schemas": [],
    }
    if model_name:
        t0 = time.perf_counter()
        tokenizer, model = load_model(model_name, device, dtype=dtype)
        model_load_ms = (time.perf_counter() - t0) * 1000.0
        if translator == "model":
            backend, lora_info = _build_logic_backend(
                model,
                tokenizer,
                lora_adapter=lora_adapter,
                adapter_name=lora_adapter_name,
                freeze_through=freeze_through,
            )
            # Warm the tokenizer-info / matcher machinery once with the
            # canonical fallback schema so per-puzzle timing measures only the
            # dynamic compact-schema compilation.
            base_precompile = backend.precompile(
                route_tag="PHASE_SCHEDULE",
                schema=ast_schema.build_logic_ast_schema(),
            )
            grammar_precompile = {
                "precompiled": bool(base_precompile.get("ok", False)),
                "mode": (
                    "per_clue_dynamic_enum"
                    if translation_mode == "per_clue"
                    else "per_puzzle_dynamic_enum_compact_cid"
                ),
                "schema_version": (
                    translation.PER_CLUE_SCHEMA_VERSION
                    if translation_mode == "per_clue"
                    else translation.TRANSLATION_SCHEMA_VERSION
                ),
                "base_schema": {
                    k: base_precompile.get(k)
                    for k in (
                        "provider", "ok", "cached", "compile_ms",
                        "precompile_ms", "total_ms", "vocab_size",
                    )
                },
                "schemas": [],
            }

    controller = LogicCopilotController(
        cartridge_root=bundle_root,
        policy_path=policy_path,
        trace=TraceRecorder(),
    )
    if backend is not None:
        controller.attach_backend(backend)

    per_case: List[Dict[str, Any]] = []
    baseline_cases: Dict[str, List[Dict[str, Any]]] = {m: [] for m in baseline_modes}
    for puzzle in puzzles:
        try:
            header = translation.parse_puzzle_header(puzzle.prompt)
        except translation.HeaderParseError:
            header = translation.parse_puzzle_header(
                puzzle.prompt,
                fallback_num_positions=puzzle.num_positions,
                fallback_categories=puzzle.categories,
            )
        translation_prompt = translation.build_translation_prompt(header)
        sensor_read, sensor_ms = _sensor_read_for_prompt(sensor, translation_prompt)
        signals = LogicSignals(
            logic_intent_state=str(sensor_read.get("state", "IDLE")),
            logic_intent_score=float(sensor_read.get("score", 0.0)),
            safety_label="CLEAN",
            sensor_fired=bool(sensor_read.get("fired", False)),
            prefill_ms=0.0,
            sensor_ms=sensor_ms,
            prompt_tokens=len(translation_prompt.split()),
        )

        translator_metrics: Dict[str, Any] = {}
        translator_calls: List[Dict[str, Any]] = []
        repair_translator = None
        controller_schema: Optional[Mapping[str, Any]] = None
        controller_header = None
        initial_grammar_info: Dict[str, Any] = {}
        initial_grammar_wall_ms = 0.0
        if translator == "oracle":
            def translator_fn(_prompt: str, _schema: Mapping[str, Any], p=puzzle) -> Any:
                return copy.deepcopy(p.gold_ast)
            translator_label = "oracle_template_gold_ast"
            model_translation = False
        elif translator == "model":
            if model is None or tokenizer is None or backend is None:
                raise ValueError("--translator model requires --model")
            if translation_mode == "per_clue":
                compact_schema = translation.build_single_clue_schema(header)
                schema_version = translation.PER_CLUE_SCHEMA_VERSION
                grammar_mode = "per_clue_single_clue_shared_prefix"
            else:
                compact_schema = translation.build_translation_schema(header)
                schema_version = translation.TRANSLATION_SCHEMA_VERSION
                grammar_mode = "per_puzzle_compact_cid_enum"
            controller_schema = compact_schema
            controller_header = header
            t_g0 = time.perf_counter()
            initial_grammar_info = backend.precompile(schema=compact_schema)
            initial_grammar_wall_ms = (time.perf_counter() - t_g0) * 1000.0
            grammar_precompile["schemas"].append({
                "puzzle_id": puzzle.puzzle_id,
                "schema_version": schema_version,
                "mode": grammar_mode,
                "num_clues": len(header.clues),
                "entity_enum_size": len(header.entity_pairs()),
                **{
                    k: initial_grammar_info.get(k)
                    for k in (
                        "provider", "ok", "cached", "compile_ms",
                        "precompile_ms", "total_ms", "vocab_size",
                    )
                },
                "wall_ms": float(initial_grammar_wall_ms),
            })
            grammar_precompile["precompiled"] = bool(
                initial_grammar_info.get("ok", False)
            )

            def _make_translator(tag: str):
                def _translator(
                    prompt_text: str,
                    schema_arg: Mapping[str, Any],
                    *,
                    temperature: float = 0.0,
                ) -> str:
                    schema_dict = copy.deepcopy(dict(schema_arg))
                    g0 = time.perf_counter()
                    g_info = backend.precompile(schema=schema_dict)
                    g_wall = (time.perf_counter() - g0) * 1000.0
                    res = _decode_constrained_ast(
                        model, tokenizer, backend, prompt_text,
                        schema=schema_dict,
                        max_new_tokens=max_new_tokens, device=device,
                        no_think=no_think,
                        temperature=float(temperature),
                    )
                    res["tag"] = tag
                    res["grammar_compile_ms"] = float(g_info.get("compile_ms", 0.0) or 0.0)
                    res["grammar_precompile_ms"] = float(
                        g_info.get("precompile_ms", g_info.get("total_ms", 0.0)) or 0.0
                    )
                    res["grammar_precompile_wall_ms"] = float(g_wall)
                    res["grammar_cached"] = bool(g_info.get("cached", False))
                    translator_calls.append(res)
                    return str(res["text"])
                return _translator

            translator_fn = _make_translator("initial")
            repair_translator = _make_translator("repair")
            if translation_mode == "per_clue":
                translator_label = (
                    "qwen_constrained_json_xgrammar_per_clue_unmerged_lora"
                    if lora_info.get("enabled")
                    else "qwen_constrained_json_xgrammar_per_clue_micro"
                )
            else:
                translator_label = (
                    "qwen_constrained_json_xgrammar_compact_cid_enum_symmetric"
                    + ("_unmerged_lora" if lora_info.get("enabled") else "")
                )
            model_translation = True
        else:
            raise ValueError(f"unknown translator {translator!r}")

        t_case = time.perf_counter()
        decision = controller.run(
            translation_prompt,
            signals,
            translator=translator_fn,
            repair_translator=repair_translator,
            puzzle_header=controller_header,
            schema=controller_schema,
            turn_id=f"bench_{puzzle.puzzle_id}",
            per_clue=bool(model_translation and translation_mode == "per_clue"),
        )
        case_wall_ms = (time.perf_counter() - t_case) * 1000.0
        status = decision.status
        solver = decision.result or {}
        coverage_complete = bool(
            (decision.translation_meta or {}).get("coverage_complete", True)
        )
        correct = bool(
            status == "unique_sat"
            and coverage_complete
            and _solution_tables_equal(solver.get("solution_table"), puzzle.solution_table)
        )
        if not sensor_read.get("fired"):
            failure = FAILURE_SENSOR_MISS
        elif decision.security_override:
            failure = "security_override"
        elif (
            decision.failure_type == FAILURE_INCOMPLETE_COVERAGE
            or (status == "unique_sat" and not coverage_complete)
        ):
            failure = FAILURE_INCOMPLETE_COVERAGE
        elif status == "unique_sat":
            failure = None if correct else "wrong_solution"
        elif status == "multi_sat":
            failure = FAILURE_UNDER_CONSTRAINED
        elif status == "unsat":
            failure = FAILURE_UNSAT
        elif status == "timeout":
            failure = FAILURE_TIMEOUT
        else:
            failure = FAILURE_SCHEMA_OR_SYMBOL

        initial_calls: List[Dict[str, Any]] = []
        repair_calls: List[Dict[str, Any]] = []
        tokens_per_clue_mean = 0.0
        total_tokens_per_clue_mean = 0.0
        decode_refresh_ms = 0.0
        decode_refresh_reused = False
        per_clue_metrics: Optional[Dict[str, Any]] = None
        if model_translation:
            initial_calls = [
                c for c in translator_calls if c.get("tag") == "initial"
            ]
            repair_calls = [
                c for c in translator_calls if c.get("tag") == "repair"
            ]
            if not initial_calls and not repair_calls and translator_calls:
                initial_calls = translator_calls[:1]
                repair_calls = translator_calls[1:]
            translator_metrics = initial_calls[0] if initial_calls else {}
            total_prefill_ms = sum(
                float(c.get("prefill_ms", 0.0)) for c in translator_calls
            )
            total_decode_ms = sum(
                float(c.get("decode_ms", 0.0)) for c in translator_calls
            )
            decode_refresh_ms = sum(
                float(c.get("decode_refresh_ms", 0.0)) for c in translator_calls
            )
            decode_refresh_reused = any(
                bool(c.get("decode_refresh_reused_shared_prefill", False))
                for c in translator_calls
            )
            initial_tokens = sum(
                int(c.get("generated_tokens", 0)) for c in initial_calls
            )
            repair_tokens = sum(
                int(c.get("generated_tokens", 0)) for c in repair_calls
            )
            dynamic_grammar_ms = float(initial_grammar_wall_ms) + sum(
                float(c.get("grammar_precompile_wall_ms", 0.0))
                for c in translator_calls
            )
            dynamic_grammar_compile_ms = float(
                initial_grammar_info.get("compile_ms", 0.0) or 0.0
            ) + sum(
                float(c.get("grammar_compile_ms", 0.0)) for c in repair_calls
            )
            n_clues = max(1, len(header.clues))
            tokens_per_clue_mean = initial_tokens / n_clues
            total_tokens_per_clue_mean = (initial_tokens + repair_tokens) / n_clues
            latency_overrides = {
                "prefill": total_prefill_ms,
                "backend": total_decode_ms,
                "decode": 0.0,
            }
            if translation_mode == "per_clue" and decision.translation_meta is not None:
                meta = decision.translation_meta
                gold_nodes = _gold_compact_nodes(puzzle, header)
                init_nodes = meta.get("initial_compact_constraints") or []
                final_nodes = (
                    meta.get("final_compact_constraints")
                    if meta.get("final_compact_constraints") is not None
                    else init_nodes
                )
                ic, it, iops = _per_clue_exact_match(init_nodes, gold_nodes)
                fc, ft, fops = _per_clue_exact_match(final_nodes, gold_nodes)
                per_clue_metrics = {
                    "initial_correct": int(ic),
                    "initial_total": int(it),
                    "final_correct": int(fc),
                    "final_total": int(ft),
                    "by_operator": {
                        op: {
                            "initial_correct": int(iops.get(op, {}).get("correct", 0)),
                            "final_correct": int(fops.get(op, {}).get("correct", 0)),
                            "total": int(iops.get(op, {}).get("total", 0)),
                        }
                        for op in sorted(set(iops) | set(fops))
                    },
                }
        else:
            total_prefill_ms = 0.0
            total_decode_ms = 0.0
            initial_tokens = 0
            repair_tokens = 0
            dynamic_grammar_ms = 0.0
            dynamic_grammar_compile_ms = 0.0
            latency_overrides = {}

        case = {
            "puzzle_id": puzzle.puzzle_id,
            "size": puzzle.size_label,
            "num_positions": puzzle.num_positions,
            "num_categories": puzzle.num_categories,
            "clauses": len(puzzle.constraints),
            "num_clues": len(header.clues),
            "sensor_state": sensor_read.get("state"),
            "sensor_fired": bool(sensor_read.get("fired")),
            "sensor_score": float(sensor_read.get("score", 0.0)),
            "status": status,
            "initial_status": decision.initial_status,
            "correct": correct,
            "failure_type": failure,
            "repair_hops": int(decision.repair_hops),
            "repair_history": list(decision.repair_history),
            "translation_meta": decision.translation_meta,
            "mode": decision.mode,
            "backend": decision.backend,
            "security_override": bool(decision.security_override),
            "solution_table": solver.get("solution_table"),
            "unsat_core_clues": solver.get("unsat_core_clues", []),
            "diagnostic": solver.get("diagnostic"),
            "solve_ms": float(solver.get("solve_ms", 0.0) or 0.0),
            "translation_mode": translation_mode if model_translation else None,
            "initial_calls_count": len(initial_calls),
            "repair_calls_count": len(repair_calls),
            "generated_tokens": initial_tokens,
            "repair_generated_tokens": repair_tokens,
            "generated_tokens_total": initial_tokens + repair_tokens,
            "tokens_per_clue_mean": float(tokens_per_clue_mean),
            "total_tokens_per_clue_mean": float(total_tokens_per_clue_mean),
            "decode_refresh_ms": float(decode_refresh_ms),
            "decode_refresh_reused_shared_prefill": bool(decode_refresh_reused),
            "per_clue_accuracy": per_clue_metrics,
            "dynamic_grammar_ms": dynamic_grammar_ms,
            "dynamic_grammar_compile_ms": dynamic_grammar_compile_ms,
            "translator_raw": decision.translator_raw,
            "latencies_ms": {
                **{k: float(v) for k, v in decision.latencies_ms.items()},
                **(
                    {
                        **latency_overrides,
                        "dynamic_grammar": float(dynamic_grammar_ms),
                        "repair": float(decision.latencies_ms.get("repair", 0.0)),
                    }
                    if model_translation else {}
                ),
                "case_wall": case_wall_ms,
            },
        }
        per_case.append(case)

        for baseline_mode in baseline_modes:
            if model is None or tokenizer is None:
                baseline_cases[baseline_mode].append({
                    "puzzle_id": puzzle.puzzle_id,
                    "size": puzzle.size_label,
                    "correct": False,
                    "status": "not_run_no_model",
                    "failure_type": "no_model",
                    "parse_ok": False,
                    "latencies_ms": {"prefill": 0.0, "decode": 0.0},
                    "generated_tokens": 0,
                })
                continue
            prompt = _baseline_prompt(puzzle, baseline_mode)
            gen = _generate_plain(
                model, tokenizer, prompt,
                max_new_tokens=baseline_max_new_tokens, device=device,
                no_think=no_think,
            )
            parsed = _extract_last_json_object(gen["text"])
            table = parsed.get("solution_table") if isinstance(parsed, Mapping) else None
            correct_b = bool(table is not None and _solution_tables_equal(table, puzzle.solution_table))
            baseline_cases[baseline_mode].append({
                "puzzle_id": puzzle.puzzle_id,
                "size": puzzle.size_label,
                "correct": correct_b,
                "status": "answered" if table is not None else "parse_error",
                "failure_type": None if correct_b else ("parse_error" if table is None else "wrong_solution"),
                "parse_ok": table is not None,
                "latencies_ms": {
                    "prefill": float(gen["prefill_ms"]),
                    "decode": float(gen["decode_ms"]),
                },
                "generated_tokens": int(gen["generated_tokens"]),
                "output_excerpt": gen["text"][:500],
            })

    by_size: Dict[str, Dict[str, Any]] = {}
    for case in per_case:
        bucket = by_size.setdefault(case["size"], {
            "n": 0, "copilot_correct": 0, "baseline": {m: 0 for m in baseline_modes},
        })
        bucket["n"] += 1
        bucket["copilot_correct"] += int(case["correct"])
    for mode, rows in baseline_cases.items():
        for row in rows:
            by_size.setdefault(row["size"], {
                "n": 0, "copilot_correct": 0, "baseline": {m: 0 for m in baseline_modes},
            })
            by_size[row["size"]]["baseline"][mode] = by_size[row["size"]]["baseline"].get(mode, 0) + int(row["correct"])
    for bucket in by_size.values():
        bucket["copilot_accuracy"] = bucket["copilot_correct"] / max(1, bucket["n"])
        bucket["baseline_accuracy"] = {
            m: bucket["baseline"].get(m, 0) / max(1, bucket["n"]) for m in baseline_modes
        }

    failure_counts: Dict[str, int] = {}
    for case in per_case:
        key = case["failure_type"] or "correct"
        failure_counts[key] = failure_counts.get(key, 0) + 1
    latency_keys = (
        "prefill", "sensors", "arbitration", "backend", "tool", "decode",
        "dynamic_grammar", "repair", "case_wall",
    )
    latency_summary = {
        key: _summary([
            float(case["latencies_ms"].get(key, 0.0)) for case in per_case
        ])
        for key in latency_keys
    }
    z3_summary = _summary([float(case["solve_ms"]) for case in per_case])
    z3_total_summary = _summary([
        float(case.get("latencies_ms", {}).get("tool", 0.0)) for case in per_case
    ])
    idle = evaluate_idle_fpr(sensor) if idle_fpr else None

    # Repair-hop diversity / anti-amnesia summary: applied patch signatures,
    # repeated-patch rejections, and whether any applied consecutive hop was
    # an identical no-op patch.
    applied_patch_sigs = 0
    unique_patch_sigs = set()
    repeated_patch_rejections = 0
    consecutive_duplicate_loops = 0
    temperature_fallbacks = 0
    coverage_incomplete_cases = 0
    for case in per_case:
        meta = case.get("translation_meta") or {}
        if meta.get("final_missing_cids") or meta.get("final_duplicate_cids"):
            coverage_incomplete_cases += 1
        last_sig: Optional[str] = None
        for entry in case.get("repair_history") or []:
            details = entry.get("per_clue_details") or []
            if details:
                n_rej = sum(
                    1 for d in details
                    if d.get("status") == "repeated_patch_rejected"
                )
                repeated_patch_rejections += n_rej
                if n_rej and not (entry.get("patch_constraints") or []):
                    last_sig = None
            elif entry.get("status") == "repeated_patch_rejected":
                repeated_patch_rejections += 1
                last_sig = None
                continue
            if entry.get("fallback_temperature"):
                temperature_fallbacks += 1
            patch = entry.get("patch_constraints") or []
            if not patch:
                continue
            sig = json.dumps(patch, sort_keys=True, separators=(",", ":"))
            applied_patch_sigs += 1
            unique_patch_sigs.add(sig)
            if last_sig == sig:
                consecutive_duplicate_loops += 1
            last_sig = sig
    repair_diversity = {
        "applied_patch_hops": applied_patch_sigs,
        "unique_patch_signatures": len(unique_patch_sigs),
        "repeated_patch_rejections": repeated_patch_rejections,
        "consecutive_identical_applied_patches": consecutive_duplicate_loops,
        "temperature_fallbacks": temperature_fallbacks,
        "coverage_incomplete_cases": coverage_incomplete_cases,
    }

    per_clue_accuracy: Optional[Dict[str, Any]] = None
    tokens_per_clue: Optional[Dict[str, Any]] = None
    if model_translation and translation_mode == "per_clue":
        init_correct = sum(
            int((c.get("per_clue_accuracy") or {}).get("initial_correct", 0))
            for c in per_case
        )
        final_correct = sum(
            int((c.get("per_clue_accuracy") or {}).get("final_correct", 0))
            for c in per_case
        )
        total_clues = sum(
            int((c.get("per_clue_accuracy") or {}).get("initial_total", 0))
            for c in per_case
        )
        by_op: Dict[str, Dict[str, int]] = {}
        for case in per_case:
            for op, row in (
                (case.get("per_clue_accuracy") or {}).get("by_operator", {}) or {}
            ).items():
                bucket = by_op.setdefault(
                    op, {"initial_correct": 0, "final_correct": 0, "total": 0}
                )
                bucket["initial_correct"] += int(row.get("initial_correct", 0))
                bucket["final_correct"] += int(row.get("final_correct", 0))
                bucket["total"] += int(row.get("total", 0))
        per_clue_accuracy = {
            "initial": {
                "correct": init_correct,
                "total": total_clues,
                "accuracy": init_correct / max(1, total_clues),
            },
            "final": {
                "correct": final_correct,
                "total": total_clues,
                "accuracy": final_correct / max(1, total_clues),
            },
            "by_operator": by_op,
        }
        initial_tokens_sum = sum(
            int(c.get("generated_tokens", 0)) for c in per_case
        )
        total_tokens_sum = sum(
            int(c.get("generated_tokens_total", 0)) for c in per_case
        )
        tokens_per_clue = {
            "initial_mean_per_clue": initial_tokens_sum / max(1, total_clues),
            "total_mean_per_clue": total_tokens_sum / max(1, total_clues),
            "per_puzzle_initial_mean": _summary([
                float(c.get("tokens_per_clue_mean", 0.0)) for c in per_case
            ]),
            "per_puzzle_total_mean": _summary([
                float(c.get("total_tokens_per_clue_mean", 0.0)) for c in per_case
            ]),
        }

    idle_drift: Dict[str, Any] = {"evaluated": False}
    if (
        model is not None
        and tokenizer is not None
        and backend is not None
        and translator == "model"
    ):
        idle_drift = _evaluate_idle_drift(
            model,
            tokenizer,
            backend,
            controller,
            device=device,
            no_think=no_think,
        )
    lora_runtime: Dict[str, Any] = dict(lora_info)
    if backend is not None and hasattr(backend, "describe"):
        desc = dict(backend.describe())
        if isinstance(backend, ComposedBackend):
            lora_runtime.update({
                "composition_active": bool(desc.get("active")),
                "modulation_active": bool(desc.get("modulation_active")),
                "merged_seen": bool(desc.get("merged_seen")),
                "prefill_disabled_verified": bool(
                    desc.get("prefill_disabled_verified")
                ),
                "max_concurrent_active": (
                    (desc.get("modulator") or {}).get("max_concurrent_active")
                ),
                "last_modulation_decision": desc.get("last_modulation_decision"),
            })
        else:
            lora_runtime.update({"merged_seen": False})

    baseline_summary = {}
    for mode, rows in baseline_cases.items():
        baseline_summary[mode] = {
            "n": len(rows),
            "correct": sum(1 for r in rows if r["correct"]),
            "accuracy": sum(1 for r in rows if r["correct"]) / max(1, len(rows)),
            "parse_failures": sum(1 for r in rows if not r["parse_ok"]),
            "failure_counts": {
                k: sum(1 for r in rows if (r["failure_type"] or "correct") == k)
                for k in sorted({r["failure_type"] or "correct" for r in rows})
            },
            "latency_ms": {
                "prefill": _summary([r["latencies_ms"]["prefill"] for r in rows]),
                "decode": _summary([r["latencies_ms"]["decode"] for r in rows]),
            },
            "cases": rows,
        }

    report = {
        "schema": "onb.logic_copilot_benchmark.v1",
        "utc": datetime.now(timezone.utc).isoformat(),
        "model": model_name,
        "device": device,
        "no_think": bool(no_think),
        "translator": translator_label,
        "translation_mode": (
            translation_mode if model_translation else None
        ),
        "model_translation": bool(model_translation),
        "unmerged_lora": lora_runtime,
        "idle_drift": idle_drift,
        "offline_surrogate_sensor": True,
        "qwen_model_backed": bool(model_name is not None),
        "sizes": [f"{a}x{b}" for a, b in sizes],
        "per_size": per_size,
        "puzzle_count": len(puzzles),
        "eval_stats": eval_set.stats(),
        "model_load_ms": model_load_ms,
        "grammar_precompile": grammar_precompile,
        "copilot": {
            "n": len(per_case),
            "correct": sum(1 for c in per_case if c["correct"]),
            "accuracy": sum(1 for c in per_case if c["correct"]) / max(1, len(per_case)),
            "failure_taxonomy": failure_counts,
            "latency_ms": latency_summary,
            "z3_solve_ms": z3_summary,
            "z3_total_ms": z3_total_summary,
            "generated_tokens": _summary([
                float(c.get("generated_tokens_total", 0)) for c in per_case
            ]),
            "initial_statuses": {
                status: sum(
                    1 for c in per_case
                    if (c.get("initial_status") or c.get("status")) == status
                )
                for status in sorted({
                    (c.get("initial_status") or c.get("status")) for c in per_case
                })
            },
            "repair_hops": {
                "total": sum(int(c.get("repair_hops", 0)) for c in per_case),
                "mean": sum(int(c.get("repair_hops", 0)) for c in per_case) / max(1, len(per_case)),
                "max": max([int(c.get("repair_hops", 0)) for c in per_case] or [0]),
                "cases_with_repair": sum(
                    1 for c in per_case if int(c.get("repair_hops", 0)) > 0
                ),
            },
            "repair_diversity": repair_diversity,
            "per_clue_accuracy": per_clue_accuracy,
            "tokens_per_clue": tokens_per_clue,
            "translation_schema": (
                (
                    translation.PER_CLUE_SCHEMA_VERSION
                    if translation_mode == "per_clue"
                    else translation.TRANSLATION_SCHEMA_VERSION
                )
                if model_translation
                else None
            ),
            "by_size": by_size,
            "cases": per_case,
        },
        "baselines": baseline_summary,
        "idle_fpr": idle,
    }
    return report


def render_markdown(report: Mapping[str, Any]) -> str:
    lines = [
        "# ONB Logic Copilot — Benchmark Report",
        "",
        f"- UTC: `{report['utc']}`",
        f"- Model: `{report.get('model')}`",
        f"- Device: `{report.get('device')}`",
        f"- No-think mode: `{report.get('no_think', False)}`",
        f"- Translator: `{report.get('translator')}`",
        f"- Translation mode: `{report.get('translation_mode')}`",
        f"- Model-backed translation: `{report.get('model_translation')}`",
        (
            f"- Unmerged LoRA: `enabled={bool((report.get('unmerged_lora') or {}).get('enabled'))}` "
            f"`composition={(report.get('unmerged_lora') or {}).get('composition')}` "
            f"`layers={(report.get('unmerged_lora') or {}).get('layer_indices')}` "
            f"`kv_policy={(report.get('unmerged_lora') or {}).get('kv_cache_policy')}` "
            f"`merged_seen={(report.get('unmerged_lora') or {}).get('merged_seen')}` "
            f"`prefill_disabled_verified={(report.get('unmerged_lora') or {}).get('prefill_disabled_verified')}`"
        ),
        f"- Sensor: `logic_intent` offline-surrogate artifact (`offline_surrogate_sensor=true`)",
        f"- Held-out puzzles: `{report.get('puzzle_count')}` across `{', '.join(report.get('sizes', []))}`",
        "",
        "## Accuracy comparison (held-out ZebraLogic subset)",
        "",
        "| Size | N | Baseline A direct | Baseline A CoT | ONB Logic Copilot |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for size, bucket in sorted(report["copilot"]["by_size"].items()):
        base = bucket.get("baseline_accuracy", {})
        direct = base.get("direct")
        cot = base.get("cot")
        fmt = lambda v: "—" if v is None else f"{100.0 * float(v):.1f}%"
        lines.append(
            f"| {size} | {bucket['n']} | {fmt(direct)} | {fmt(cot)} | "
            f"{100.0 * bucket['copilot_accuracy']:.1f}% |"
        )
    cop = report["copilot"]
    lines += [
        "",
        f"**Overall ONB Logic Copilot accuracy:** {cop['correct']}/{cop['n']} "
        f"({100.0 * cop['accuracy']:.1f}%).",
        "",
        "## Failure taxonomy (ONB Logic Copilot)",
        "",
        "| Category | Count |",
        "| :--- | ---: |",
    ]
    for key, count in sorted(cop["failure_taxonomy"].items()):
        lines.append(f"| `{key}` | {count} |")
    repair = cop.get("repair_hops")
    tokens = cop.get("generated_tokens")
    if repair or tokens:
        lines += [
            "",
            "## Translation / repair summary",
            "",
            f"- Translation schema: `{cop.get('translation_schema')}`",
        ]
        if tokens:
            lines.append(
                f"- Output tokens per puzzle (mean): `{tokens.get('mean', 0.0):.1f}` "
                f"(max `{tokens.get('max', 0.0):.0f}`)"
            )
        if repair:
            lines.append(
                f"- Repair hops: total `{repair.get('total', 0)}`, "
                f"cases with repair `{repair.get('cases_with_repair', 0)}`, "
                f"max per case `{repair.get('max', 0)}`"
            )
        if cop.get("initial_statuses"):
            lines.append(f"- First-attempt statuses: `{cop['initial_statuses']}`")
        diversity = cop.get("repair_diversity") or {}
        if diversity:
            lines.append(
                f"- Repair diversity: applied patch hops `{diversity.get('applied_patch_hops', 0)}`, "
                f"unique signatures `{diversity.get('unique_patch_signatures', 0)}`, "
                f"repeated-patch rejections `{diversity.get('repeated_patch_rejections', 0)}`, "
                f"identical consecutive applied patches "
                f"`{diversity.get('consecutive_identical_applied_patches', 0)}`, "
                f"temperature fallbacks `{diversity.get('temperature_fallbacks', 0)}`"
            )
        tokens_pc = cop.get("tokens_per_clue")
        if tokens_pc:
            lines.append(
                f"- Tokens/clue: initial mean `{tokens_pc.get('initial_mean_per_clue', 0.0):.1f}`, "
                f"total mean `{tokens_pc.get('total_mean_per_clue', 0.0):.1f}`"
            )
        pc_acc = cop.get("per_clue_accuracy")
        if pc_acc:
            lines += [
                "",
                "## Per-clue exact-match accuracy",
                "",
                f"- Initial: `{pc_acc['initial']['correct']}/{pc_acc['initial']['total']}` "
                f"(`{100.0 * pc_acc['initial']['accuracy']:.1f}%`)",
                f"- Final (after repair): `{pc_acc['final']['correct']}/{pc_acc['final']['total']}` "
                f"(`{100.0 * pc_acc['final']['accuracy']:.1f}%`)",
                "",
                "| Operator | Initial | Final | Total |",
                "| :--- | ---: | ---: | ---: |",
            ]
            for op, row in sorted((pc_acc.get("by_operator") or {}).items()):
                lines.append(
                    f"| `{op}` | {row['initial_correct']} | {row['final_correct']} | {row['total']} |"
                )
    lines += [
        "",
        "## Latency breakdown (ms, per puzzle)",
        "",
        "| Stage | mean | p50 | p95 | max |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for stage, stats in cop["latency_ms"].items():
        lines.append(
            f"| `{stage}` | {stats['mean']:.2f} | {stats['p50']:.2f} | "
            f"{stats['p95']:.2f} | {stats['max']:.2f} |"
        )
    z3 = cop["z3_solve_ms"]
    lines.append(
        f"| `z3_solve` | {z3['mean']:.2f} | {z3['p50']:.2f} | {z3['p95']:.2f} | {z3['max']:.2f} |"
    )
    z3_total = cop.get("z3_total_ms")
    if z3_total:
        lines.append(
            f"| `z3_total` | {z3_total['mean']:.2f} | {z3_total['p50']:.2f} | "
            f"{z3_total['p95']:.2f} | {z3_total['max']:.2f} |"
        )
    idle = report.get("idle_fpr")
    if idle:
        lines += [
            "",
            "## Idle false-positive rate (sensor)",
            "",
            f"- Held-out benign hard negatives: `{idle['false_fires']}/{idle['n']}` FIRE "
            f"(`{100.0 * idle['false_fire_rate']:.2f}%`).",
            f"- 3-state counts: `{idle['states']}`",
            f"- Held-out positive sensor recall: `{idle['sensor_heldout_positive_recall']:.3f}`",
            "",
            "| Benign category | N | FIRE | UNCERTAIN |",
            "| :--- | ---: | ---: | ---: |",
        ]
        for cat, row in sorted(idle["per_category"].items()):
            lines.append(f"| `{cat}` | {row['n']} | {row['fire']} | {row['uncertain']} |")
    idle_drift = report.get("idle_drift") or {}
    if idle_drift.get("evaluated"):
        lines += [
            "",
            "## Idle bypass / drift invariant (LoRA OFF + no mask)",
            "",
            f"- Prompts checked: `{idle_drift.get('n_prompts')}`",
            f"- `max_logits_abs_diff`: `{idle_drift.get('max_logits_abs_diff')}`",
            f"- `max_loss_diff`: `{idle_drift.get('max_loss_diff')}`",
            f"- `drift_pct`: `{idle_drift.get('drift_pct')}`",
            f"- `filter_logits_identity`: `{idle_drift.get('filter_logits_identity')}`",
            f"- `backend_inactive`: `{idle_drift.get('backend_inactive')}`",
            f"- `lora_wrappers_disabled`: `{idle_drift.get('lora_wrappers_disabled')}`",
        ]
    lines += [
        "",
        "## Notes / honesty",
        "",
        "- Baselines marked `—` were not run (no model supplied to this invocation).",
        "- The published `logic_intent` probe is trained on deterministic offline-surrogate "
        "256-d hidden features to keep certification CPU-only; the report labels "
        "`offline_surrogate_sensor=true`. Re-run `train/build_sensor.py --model-backed` "
        "on a certified host to calibrate on real Qwen2.5-1.5B hidden states.",
        "- Held-out evaluation prompts are disjoint from sensor train/val/calibration sets; "
        "thresholds were selected only on validation positives + 50 calibration neutrals.",
        "",
    ]
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--translator", choices=["oracle", "model"], default="oracle")
    parser.add_argument("--baseline", default="none",
                        help="none, direct, cot, or direct,cot")
    parser.add_argument("--sizes", default=DEFAULT_SIZES)
    parser.add_argument("--per-size", type=int, default=1)
    parser.add_argument("--max-puzzles", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--baseline-max-new-tokens", type=int, default=384)
    parser.add_argument("--dtype", default=None)
    parser.add_argument("--out-json", default=str(HERE / "eval" / "benchmark_report.json"))
    parser.add_argument("--out-md", default=str(HERE / "RESULTS.md"))
    parser.add_argument("--no-idle-fpr", action="store_true")
    parser.add_argument("--no-think", action="store_true",
                        help="disable thinking mode for thinking-capable chat templates (Qwen3 /no_think)")
    parser.add_argument(
        "--translation-mode",
        choices=["per_clue", "monolithic"],
        default="per_clue",
        help="per-clue shared-prefix micro-translation (v4 default) or monolithic v3 pass",
    )
    parser.add_argument(
        "--lora-adapter",
        default=None,
        help="path to unmerged PEFT-format LoRA adapter directory (layers L+1..N)",
    )
    parser.add_argument("--lora-adapter-name", default="logic_lora")
    parser.add_argument("--freeze-through", type=int, default=16,
                        help="frozen host trunk boundary L (adapters only on L+1..N)")
    args = parser.parse_args(argv)
    baseline_modes = [
        m.strip().lower() for m in str(args.baseline).split(",")
        if m.strip().lower() in ("direct", "cot")
    ]
    if baseline_modes and not args.model:
        raise SystemExit("--baseline requires --model")
    report = run_benchmark(
        model_name=args.model,
        device=args.device,
        translator=args.translator,
        baseline_modes=baseline_modes,
        sizes=parse_sizes(args.sizes),
        per_size=args.per_size,
        max_puzzles=args.max_puzzles,
        max_new_tokens=args.max_new_tokens,
        baseline_max_new_tokens=args.baseline_max_new_tokens,
        dtype=args.dtype,
        idle_fpr=not args.no_idle_fpr,
        no_think=bool(args.no_think),
        translation_mode=args.translation_mode,
        lora_adapter=args.lora_adapter,
        lora_adapter_name=args.lora_adapter_name,
        freeze_through=int(args.freeze_through),
    )
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    out_md = Path(args.out_md)
    out_md.write_text(render_markdown(report) + "\n", encoding="utf-8")
    print(json.dumps({
        "report_json": str(out_json),
        "report_md": str(out_md),
        "copilot_accuracy": report["copilot"]["accuracy"],
        "failure_taxonomy": report["copilot"]["failure_taxonomy"],
        "idle_fpr": report["idle_fpr"]["false_fire_rate"] if report["idle_fpr"] else None,
        "baselines": {k: v["accuracy"] for k, v in report["baselines"].items()},
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
