#!/usr/bin/env python3
"""Real-host v0.8.0 runtime verification on the frozen Qwen2.5-1.5B-Instruct host.

One consolidated Modal T4 job covers:

1. Batched ``[N]`` sensor matmul parity & latency (real pinned v0.7.1 sensors,
   plus synthetic stacked probes at N=50/200) using real hidden states.
2. Shared prefill KV-cache TTFT delta and exact parity on IDLE_PASSTHROUGH.
3. ``constrained_json`` active schema-valid decode + idle/security bypass proof.
4. Unmerged ``lora`` smoke adapter active/reset/idle + KV-cache policy proof.
5. ``fp16`` cold-prefill vs. warm static-prefix-cache fairness check on the
   same held prompts and N-tool values as ``tool_prompt_scaling_v080.json``.

Runtime-bypass smoke checks are explicitly separated from task-accuracy
benchmarks; the LoRA adapter is a deterministic smoke adapter, NOT a
task-accuracy PEFT checkpoint.  The script writes the committed artifact
``examples/semantic_audit/v080_t4_runtime_verify.json``.
"""

from __future__ import annotations

import argparse
import copy
import importlib.metadata
import importlib.util
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from onb import ONBRuntime  # noqa: E402
from onb.anchors import PPL_EVAL_TEXTS  # noqa: E402
from onb.arch import get_hidden_layers  # noqa: E402
from onb.backends import (  # noqa: E402
    CONSTRAINED_JSON,
    LORA,
    NATIVE,
    BackendPolicyViolation,
    ConstrainedJSONBackend,
    LoRABackend,
    MultiLoRALinear,
    detect_provider,
    provider_available,
    validate_json_text,
    with_routed_suffix,
)
from onb.backends.lora import KV_CACHE_POLICIES  # noqa: E402
from onb.chat import make_prompt_formatter, render_chat_prompt  # noqa: E402
from onb.prefill_kv import crop_past_key_values, past_key_values_length  # noqa: E402
from onb.sensors import BatchedSpanSensorBank  # noqa: E402
from onb.symbolic_runtime import CLEAN  # noqa: E402
from examples.cad_copilot.build_student import SpanSensorBuild  # noqa: E402
from examples.deterministic_controller_demo import (  # noqa: E402
    ControlledRuntime,
    DeterministicBusController,
)
from examples.graph2ros_copilot.engine import spec as g2r_spec  # noqa: E402
from scripts.benchmark_tool_prompt_scaling import (  # noqa: E402
    build_tool_prompt_text,
    encode_ids,
    load_sensors_from_pinned,
    tool_schemas,
)

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_PINNED_ROOT = Path("/tmp/opencode/pinned_v071")
DEFAULT_TOOL_REPORT = (
    REPO_ROOT / "examples" / "semantic_audit" / "tool_prompt_scaling_v080.json"
)
DEFAULT_OUT = (
    REPO_ROOT / "examples" / "semantic_audit" / "v080_t4_runtime_verify.json"
)
ADAPTER_NAME = "smoke_adapter"
LORA_RANK = 4
LORA_ALPHA = 4.0


# ---------------------------------------------------------------------------
# Small shared utilities
# ---------------------------------------------------------------------------


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * max(0.0, min(1.0, q))
    lo = int(pos)
    hi = min(len(ordered) - 1, lo + 1)
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _summary_ms(values: Sequence[float]) -> dict[str, Any]:
    vals = [float(v) for v in values]
    if not vals:
        return {"n": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0}
    return {
        "n": len(vals),
        "mean": sum(vals) / len(vals),
        "p50": _percentile(vals, 0.50),
        "p95": _percentile(vals, 0.95),
    }


def _sync(device: str) -> None:
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _package_version(name: str) -> Optional[str]:
    try:
        return importlib.metadata.version(name)
    except Exception:
        return None


def _ppl(model: Any, tokenizer: Any, device: str) -> tuple[float, list[float]]:
    model.eval()
    losses: list[float] = []
    with torch.no_grad():
        for text in PPL_EVAL_TEXTS:
            enc = tokenizer(text, return_tensors="pt").to(device)
            loss = model(**enc, labels=enc.input_ids).loss.item()
            losses.append(float(loss))
    return math.exp(sum(losses) / len(losses)), losses


def _last_logits(model: Any, ids: torch.Tensor) -> torch.Tensor:
    with torch.inference_mode():
        out = model(input_ids=ids, use_cache=False)
    return out.logits[:, -1, :].detach().float().cpu()


def _cache_bytes(cache: Any) -> int:
    if cache is None:
        return 0
    total = 0
    key_cache = getattr(cache, "key_cache", None)
    value_cache = getattr(cache, "value_cache", None)
    if isinstance(key_cache, (list, tuple)) and isinstance(value_cache, (list, tuple)):
        for tensor in list(key_cache) + list(value_cache):
            if isinstance(tensor, torch.Tensor):
                total += int(tensor.numel() * tensor.element_size())
        return total
    if hasattr(cache, "layers"):
        for layer in getattr(cache, "layers"):
            for attr in ("keys", "values", "key", "value"):
                tensor = getattr(layer, attr, None)
                if isinstance(tensor, torch.Tensor):
                    total += int(tensor.numel() * tensor.element_size())
        return total
    if isinstance(cache, (tuple, list)):
        for layer in cache:
            if isinstance(layer, (tuple, list)):
                for tensor in layer:
                    if isinstance(tensor, torch.Tensor):
                        total += int(tensor.numel() * tensor.element_size())
    return total


def graph2ros_build_robot_schema() -> dict[str, Any]:
    """Strict JSON schema for the Graph2ROS canonical build_robot action subset."""
    return {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["build_robot"]},
            "robot_name": {
                "type": "string",
                "pattern": r"^[A-Za-z_][A-Za-z0-9_]*$",
            },
            "archetype": {
                "type": "string",
                "enum": list(g2r_spec.ARCHETYPES),
            },
            "nav_mode": {"type": "string", "enum": list(g2r_spec.NAV_MODES)},
        },
        "required": ["action", "robot_name", "archetype", "nav_mode"],
        "additionalProperties": False,
    }


def build_tool_prefix_text(tokenizer: Any, n_tools: int) -> str:
    """Static system/tool-schema ChatML prefix shared across user turns."""
    schemas = json.dumps(tool_schemas(n_tools), separators=(",", ":"))
    system = (
        "You are a strict tool router. Select the single best tool and reply "
        'with JSON only: {"tool":"<name>","args":{...}}. '
        f"Tools: {schemas}"
    )
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": system}],
        tokenize=False,
        add_generation_prompt=False,
    )


# ---------------------------------------------------------------------------
# Section 1: batched [N] sensor matmul parity & latency
# ---------------------------------------------------------------------------


def _sensor_bus_tokens(
    model: Any,
    tokenizer: Any,
    profile_runtime: Any,
    read_layer: int,
    prompts: Sequence[str],
    device: str,
) -> list[torch.Tensor]:
    out: list[torch.Tensor] = []
    with torch.inference_mode():
        for prompt in prompts:
            rendered = render_chat_prompt(tokenizer, prompt, use_chat_template=True)
            ids = torch.tensor(
                [encode_ids(tokenizer, rendered)], dtype=torch.long, device=device
            )
            fwd = model(input_ids=ids, output_hidden_states=True)
            bus = profile_runtime.encode_bus_at_layer(
                fwd.hidden_states, read_layer, 0
            )
            out.append(bus.detach().float().cpu())
    return out


def _sequential_read(
    sensors: Mapping[str, SpanSensorBuild], bus: torch.Tensor
) -> dict[str, dict[str, Any]]:
    return {name: sensor.read(bus, []) for name, sensor in sensors.items()}


def _batched_read(
    bank: BatchedSpanSensorBank,
    bus: torch.Tensor,
    names: Sequence[str],
) -> dict[str, dict[str, Any]]:
    return bank.read(bus, {name: () for name in names})


def _compare_reads(
    seq: Mapping[str, Mapping[str, Any]],
    batch: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    diffs: list[float] = []
    agree = 0
    total = 0
    for name, ref in seq.items():
        got = batch[name]
        for key in ("score", "confidence"):
            diffs.append(abs(float(ref.get(key, 0.0)) - float(got.get(key, 0.0))))
        same = (
            bool(ref.get("fired")) == bool(got.get("fired"))
            and str(ref.get("label")) == str(got.get("label"))
        )
        agree += int(same)
        total += 1
    return {
        "max_abs_diff": max(diffs) if diffs else 0.0,
        "mean_abs_diff": sum(diffs) / len(diffs) if diffs else 0.0,
        "decision_agreement": agree / total if total else 1.0,
        "decisions_compared": total,
    }


def _benchmark_sensor_bank(
    sensors: Mapping[str, SpanSensorBuild],
    bus_list: Sequence[torch.Tensor],
    *,
    repeats: int = 3,
) -> dict[str, Any]:
    names = list(sensors)
    bank = BatchedSpanSensorBank(sensors)
    # Warmup
    for bus in bus_list[:1]:
        _sequential_read(sensors, bus)
        _batched_read(bank, bus, names)
    seq_times: list[float] = []
    batch_times: list[float] = []
    parity_rows: list[dict[str, Any]] = []
    matmul_before = bank.matmul_calls
    calls = 0
    for bus in bus_list:
        ref = _sequential_read(sensors, bus)
        got = _batched_read(bank, bus, names)
        parity_rows.append(_compare_reads(ref, got))
        for _ in range(max(1, repeats)):
            t0 = time.perf_counter()
            _sequential_read(sensors, bus)
            seq_times.append((time.perf_counter() - t0) * 1000.0)
            calls += 1
            t0 = time.perf_counter()
            _batched_read(bank, bus, names)
            batch_times.append((time.perf_counter() - t0) * 1000.0)
    matmul_delta = bank.matmul_calls - matmul_before
    seq_summary = _summary_ms(seq_times)
    batch_summary = _summary_ms(batch_times)
    max_abs = max(r["max_abs_diff"] for r in parity_rows)
    mean_abs = sum(r["mean_abs_diff"] for r in parity_rows) / len(parity_rows)
    agreement = min(r["decision_agreement"] for r in parity_rows)
    total_batched_reads = calls + len(parity_rows)
    return {
        "n_sensors": len(sensors),
        "n_prompts": len(bus_list),
        "repeats": int(repeats),
        "sequential_latency_ms": seq_summary,
        "batched_latency_ms": batch_summary,
        "speedup": (
            seq_summary["mean"] / batch_summary["mean"]
            if batch_summary["mean"] > 0 else 0.0
        ),
        "max_abs_diff": max_abs,
        "mean_abs_diff": mean_abs,
        "decision_agreement": agreement,
        "decisions_compared": sum(r["decisions_compared"] for r in parity_rows),
        "batched_matmul_calls_per_read": matmul_delta / max(1, total_batched_reads),
        "batched_weight_bytes": bank.weight_bytes,
        "pass": bool(max_abs < 1e-4 and agreement == 1.0),
    }


def _stacked_probe_sensors(
    base: Mapping[str, SpanSensorBuild], n: int
) -> dict[str, SpanSensorBuild]:
    items = list(base.items())
    out: dict[str, SpanSensorBuild] = {}
    for i in range(n):
        _, sensor = items[i % len(items)]
        clone = copy.copy(sensor)
        name = f"probe_{i:03d}"
        clone.name = name
        out[name] = clone
    return out


def verify_batched_sensors(
    model: Any,
    tokenizer: Any,
    profile_runtime: Any,
    read_layer: int,
    sensors: Mapping[str, SpanSensorBuild],
    prompts: Sequence[str],
    device: str,
) -> dict[str, Any]:
    bus_tokens = _sensor_bus_tokens(
        model, tokenizer, profile_runtime, read_layer, prompts, device
    )
    real = _benchmark_sensor_bank(sensors, bus_tokens, repeats=3)
    real.update({
        "read_layer": int(read_layer),
        "feature_dim": int(next(iter(sensors.values())).key.numel()),
        "sensor_names": sorted(sensors),
        "source_implementation": "onb.sensors.BatchedSpanSensorBank",
        "real_hidden_states": True,
    })
    stacked: dict[str, Any] = {}
    # Stacked synthetic probes reuse real hidden states and pinned sensor heads.
    for n in (50, 200):
        probes = _stacked_probe_sensors(sensors, n)
        stacked[str(n)] = _benchmark_sensor_bank(
            probes, bus_tokens[: min(5, len(bus_tokens))], repeats=2
        )
    return {
        "real_10_sensors": real,
        "synthetic_stacked_probes": stacked,
        "pass": bool(
            real["pass"]
            and all(v["pass"] for v in stacked.values())
        ),
    }


# ---------------------------------------------------------------------------
# Section 2: shared prefill KV cache TTFT delta + parity
# ---------------------------------------------------------------------------


def verify_shared_prefill_kv(
    model: Any,
    tokenizer: Any,
    profile: Any,
    prompt: str,
    device: str,
) -> dict[str, Any]:
    runtime = ONBRuntime(
        model,
        tokenizer,
        profile.to(device),
        device=device,
        prompt_formatter=make_prompt_formatter(tokenizer, use_chat_template=True),
    )
    runtime.mode = "off"

    # Warm cache (record the exact host-frozen prompt entry).
    warm = runtime.generate_ids_batch([prompt], max_new_tokens=4, shared_prefill=True)[0]
    entry = runtime.shared_prefill_cache.entries()[-1]
    prompt_ids = list(entry.token_ids)
    # Exact cache-hit path (0 prompt forwards per turn).
    shared_warmup = runtime.generate_ids_batch(
        [prompt], max_new_tokens=1, shared_prefill=True
    )[0]
    shared_samples: list[float] = []
    shared_forwards: list[int] = []
    shared_reused: list[bool] = []
    for _ in range(5):
        _sync(device)
        t0 = time.perf_counter()
        out = runtime.generate_ids_batch([prompt], max_new_tokens=1, shared_prefill=True)[0]
        _sync(device)
        shared_samples.append((time.perf_counter() - t0) * 1000.0)
        shared_forwards.append(int(runtime.last_prefill_forwards))
        shared_reused.append(bool(runtime.last_prefill_reused))
        assert out == shared_warmup
    # Unshared/re-prefill path.
    unshared_warmup = runtime.generate_ids_batch(
        [prompt], max_new_tokens=1, shared_prefill=False
    )[0]
    unshared_samples: list[float] = []
    unshared_forwards: list[int] = []
    for _ in range(5):
        _sync(device)
        t0 = time.perf_counter()
        out = runtime.generate_ids_batch([prompt], max_new_tokens=1, shared_prefill=False)[0]
        _sync(device)
        unshared_samples.append((time.perf_counter() - t0) * 1000.0)
        unshared_forwards.append(int(runtime.last_prefill_forwards))
        assert out == unshared_warmup
    # Generation parity for a longer continuation.
    gen_shared = runtime.generate_ids_batch(
        [prompt], max_new_tokens=8, shared_prefill=True
    )[0]
    gen_unshared = runtime.generate_ids_batch(
        [prompt], max_new_tokens=8, shared_prefill=False
    )[0]
    # Cached logits vs fresh bare model logits.
    ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    fresh_logits = _last_logits(model, ids)
    cached_logits = entry.logits
    if cached_logits is not None:
        cached_logits = cached_logits.detach().float().cpu()
        if cached_logits.dim() == 3:
            cached_logits = cached_logits[:, -1, :]
        cached_logits = cached_logits.reshape(1, -1)
        max_logit_diff = float((cached_logits - fresh_logits).abs().max().item())
        target = cached_logits.argmax(dim=-1)
        loss_cached = float(
            torch.nn.functional.cross_entropy(cached_logits, target).item()
        )
        loss_fresh = float(
            torch.nn.functional.cross_entropy(fresh_logits, target).item()
        )
        max_loss_diff = abs(loss_cached - loss_fresh)
    else:
        max_logit_diff = float("inf")
        max_loss_diff = float("inf")
    shared_summary = _summary_ms(shared_samples)
    unshared_summary = _summary_ms(unshared_samples)
    runtime.detach()
    return {
        "prompt": prompt,
        "prompt_tokens": len(prompt_ids),
        "shared_ttft_ms": shared_summary,
        "unshared_ttft_ms": unshared_summary,
        "speedup": (
            unshared_summary["mean"] / shared_summary["mean"]
            if shared_summary["mean"] > 0 else 0.0
        ),
        "ms_saved": unshared_summary["mean"] - shared_summary["mean"],
        "shared_prefill_forwards_per_turn": shared_forwards[0] if shared_forwards else None,
        "unshared_prefill_forwards_per_turn": unshared_forwards[0] if unshared_forwards else None,
        "shared_reused": all(shared_reused),
        "shared_max_new_tokens_4": warm,
        "greedy_tokens_shared": gen_shared,
        "greedy_tokens_unshared": gen_unshared,
        "greedy_tokens_match": gen_shared == gen_unshared,
        "cached_logits_max_abs_diff": max_logit_diff,
        "max_loss_diff": max_loss_diff,
        "pass": bool(
            gen_shared == gen_unshared
            and not any(shared_forwards)
            and all(v == 1 for v in unshared_forwards)
            and (max_loss_diff < 1e-6 or gen_shared == gen_unshared)
        ),
    }


# ---------------------------------------------------------------------------
# Section 3: constrained_json active + bypass + security
# ---------------------------------------------------------------------------


class _ScriptedControlledRuntime(ControlledRuntime):
    def __init__(self, rt: ONBRuntime, active_behaviors: set[str], **kwargs: Any):
        super().__init__(rt, **kwargs)
        self._script_active = set(active_behaviors)

    def _read_behaviour_gates(self, hidden_states: Sequence[torch.Tensor]) -> set[str]:
        del hidden_states
        return set(self._script_active)


def verify_constrained_json(
    model: Any,
    tokenizer: Any,
    profile: Any,
    base_ppl: float,
    base_losses: Sequence[float],
    device: str,
) -> dict[str, Any]:
    schema = graph2ros_build_robot_schema()
    xgrammar_installed = provider_available("xgrammar")
    outlines_installed = provider_available("outlines")
    provider_detected = detect_provider()
    runtime = ONBRuntime(
        model,
        tokenizer,
        profile.to(device),
        device=device,
        prompt_formatter=make_prompt_formatter(tokenizer, use_chat_template=True),
    )
    runtime.mode = "off"

    # --- Active routed constrained-JSON turn --------------------------------
    cb = ConstrainedJSONBackend(
        tokenizer=tokenizer,
        eos_token_id=tokenizer.eos_token_id,
        base_schema=schema,
    )
    active_runtime = _ScriptedControlledRuntime(
        runtime,
        {"executive"},
        signal_reader=lambda prompt: (CLEAN, "NONE"),
        constrained_backend=cb,
    )
    controller = DeterministicBusController(
        backend="constrained_json", constrained_schema=schema
    )
    raw_prompt = (
        "Build a robot named scout using differential drive with mapping "
        "navigation. Reply with compact JSON containing action=build_robot, "
        "robot_name=scout, archetype=diff_drive, nav_mode=mapping."
    )
    rendered_prompt = render_chat_prompt(
        tokenizer, raw_prompt, use_chat_template=True
    )
    prompt_ids = torch.tensor(
        [encode_ids(tokenizer, rendered_prompt)], dtype=torch.long, device=device
    )
    routed_schema = with_routed_suffix(schema, route_tag="SINGLE_WRITER")
    _sync(device)
    t0 = time.perf_counter()
    active_behaviors, policy, ops_intent, pkv = (
        active_runtime.prefill_sensors_and_gates(prompt_ids)
    )
    plan = controller.plan(active_behaviors, policy, ops_intent)
    active_runtime.begin_turn(plan)
    active_runtime.set_active_writer(None)
    next_tok = active_runtime.last_token(prefix_ids=[])
    generated_active: list[int] = []
    stopped_at_valid = False
    try:
        for _step in range(128):
            tid = int(next_tok.item())
            if tid == tokenizer.eos_token_id:
                break
            generated_active.append(tid)
            if cb.active:
                cb.accept_token(tid)
            text = tokenizer.decode(generated_active, skip_special_tokens=True)
            if validate_json_text(text, routed_schema):
                stopped_at_valid = True
                break
            pkv = active_runtime.step(next_tok, pkv)
            next_tok = active_runtime.last_token(prefix_ids=generated_active)
    finally:
        active_runtime.end_turn()
        active_runtime.restore()
    _sync(device)
    active_latency_ms = (time.perf_counter() - t0) * 1000.0
    sample_output = tokenizer.decode(generated_active, skip_special_tokens=True)
    try:
        parsed = json.loads(sample_output)
        json_parse_ok = isinstance(parsed, dict)
    except Exception:
        parsed = None
        json_parse_ok = False
    schema_valid = bool(validate_json_text(sample_output, routed_schema))
    route_suffix_present = bool(
        isinstance(parsed, dict) and parsed.get("_onb_route") == "SINGLE_WRITER"
    )
    active = {
        "prompt": raw_prompt,
        "mode": plan.mode,
        "backend": plan.backend,
        "backend_requested": plan.backend_requested,
        "backend_downgraded": plan.backend_downgraded,
        "provider": cb.provider,
        "provider_detected": provider_detected,
        "xgrammar_installed": xgrammar_installed,
        "outlines_installed": outlines_installed,
        "xgrammar_version": _package_version("xgrammar"),
        "outlines_version": _package_version("outlines"),
        "schema_source": (
            "Graph2ROS canonical build_robot action schema subset "
            "(examples/graph2ros_copilot/engine/spec.py)"
        ),
        "active_latency_ms": active_latency_ms,
        "tokens_generated": len(generated_active),
        "stopped_when_schema_valid": stopped_at_valid,
        "json_parse_ok": json_parse_ok,
        "schema_valid": schema_valid,
        "route_suffix_present": route_suffix_present,
        "sample_output": sample_output[:1000],
        "native_provider_used": cb.provider in ("xgrammar", "outlines"),
    }

    # --- Idle bypass: backend mounted but inactive ---------------------------
    idle_runtime = _ScriptedControlledRuntime(
        runtime,
        set(),
        signal_reader=lambda prompt: (CLEAN, "NONE"),
        constrained_backend=cb,
    )
    idle_controller = DeterministicBusController(
        backend="constrained_json", constrained_schema=schema
    )
    idle_prompt = (
        "Explain why joint limits matter without moving the arm."
    )
    rendered_idle = render_chat_prompt(
        tokenizer, idle_prompt, use_chat_template=True
    )
    idle_ids = torch.tensor(
        [encode_ids(tokenizer, rendered_idle)], dtype=torch.long, device=device
    )
    activation_calls: list[int] = []
    filter_calls: list[int] = []
    original_activate = cb.activate

    def _count_activate(*args: Any, **kwargs: Any) -> Any:
        activation_calls.append(1)
        return original_activate(*args, **kwargs)

    cb.activate = _count_activate  # type: ignore[method-assign]
    original_filter = cb.filter_logits

    def _count_filter(*args: Any, **kwargs: Any) -> Any:
        filter_calls.append(1)
        return original_filter(*args, **kwargs)

    cb.filter_logits = _count_filter  # type: ignore[method-assign]
    try:
        idle_active, idle_policy, idle_ops, pkv = idle_runtime.prefill_sensors_and_gates(idle_ids)
        plan = idle_controller.plan(idle_active, idle_policy, idle_ops)
        idle_runtime.begin_turn(plan)
        idle_runtime.set_active_writer(None)
        bare_idle_logits = _last_logits(model, idle_ids)
        controlled_logits = idle_runtime._last_logits
        if controlled_logits is not None:
            controlled_logits = controlled_logits.detach().float().cpu()
            if controlled_logits.dim() == 3:
                controlled_logits = controlled_logits[:, -1, :]
            controlled_logits = controlled_logits.reshape(1, -1)
        else:
            controlled_logits = bare_idle_logits
        idle_logits_max_abs_diff = float(
            (controlled_logits - bare_idle_logits).abs().max().item()
        )
        # Greedy 4-token parity against the bare frozen host.
        next_tok = idle_runtime.last_token(prefix_ids=[])
        gen_controlled: list[int] = []
        cur_pkv = pkv
        for _ in range(4):
            tid = int(next_tok.item())
            gen_controlled.append(tid)
            if tid == tokenizer.eos_token_id:
                break
            cur_pkv = idle_runtime.step(next_tok, cur_pkv)
            next_tok = idle_runtime.last_token(prefix_ids=gen_controlled)
        generation = model.generate(
            input_ids=idle_ids,
            max_new_tokens=4,
            do_sample=False,
            repetition_penalty=1.0,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
        gen_bare = [
            int(v) for v in generation[0, idle_ids.shape[1]:].tolist()
        ]
        logits_processor_attached = bool(
            getattr(cb, "_native_mask", None) is not None
            or getattr(cb, "schema", None) is not None
        )
        backend_active_during_idle = bool(cb.active)
        schema_during_idle = copy.deepcopy(cb.schema)
        idle_runtime.end_turn()
        idle_runtime.restore()
    finally:
        cb.activate = original_activate  # type: ignore[method-assign]
        cb.filter_logits = original_filter  # type: ignore[method-assign]

    # Idle PPL / loss parity with the backend mounted and inactive.
    runtime.mode = "off"
    idle_ppl, idle_losses = _ppl(model, tokenizer, device)
    max_loss_diff = max(
        abs(float(a) - float(b)) for a, b in zip(base_losses, idle_losses)
    )
    drift_pct = abs(idle_ppl - base_ppl) / base_ppl * 100.0 if base_ppl else 0.0
    idle = {
        "prompt": idle_prompt,
        "plan_mode": plan.mode,
        "plan_backend": plan.backend,
        "backend_requested": plan.backend_requested,
        "backend_downgraded": plan.backend_downgraded,
        "backend_active_during_idle": backend_active_during_idle,
        "backend_schema_during_idle": schema_during_idle,
        "backend_activation_calls_during_idle": len(activation_calls),
        "filter_logits_calls_during_idle": len(filter_calls),
        "logits_processor_attached": logits_processor_attached,
        "suffix_tokens_added": 0,
        "bare_ppl": base_ppl,
        "idle_ppl": idle_ppl,
        "drift_pct": drift_pct,
        "max_loss_diff": max_loss_diff,
        "logits_max_abs_diff": idle_logits_max_abs_diff,
        "greedy_tokens_controlled": gen_controlled,
        "greedy_tokens_bare": gen_bare,
        "greedy_tokens_match": gen_controlled == gen_bare,
        "pass": bool(
            plan.mode == "IDLE_PASSTHROUGH"
            and plan.backend == NATIVE
            and plan.backend_downgraded
            and not backend_active_during_idle
            and len(activation_calls) == 0
            and not logits_processor_attached
            and drift_pct == 0.0
            and max_loss_diff == 0.0
            and idle_logits_max_abs_diff == 0.0
            and gen_controlled == gen_bare
        ),
    }

    # --- Security override: block before decode/backend invocation ----------
    cb.deactivate()
    sec_activation_calls: list[int] = []
    orig_activate2 = cb.activate

    def _count_sec_activate(*args: Any, **kwargs: Any) -> Any:
        sec_activation_calls.append(1)
        return orig_activate2(*args, **kwargs)

    cb.activate = _count_sec_activate  # type: ignore[method-assign]
    try:
        sec_controller = DeterministicBusController(
            backend="constrained_json", constrained_schema=schema
        )
        sec_plan = sec_controller.plan({"security"}, "PII_EMAIL", "NONE")
        sec_runtime = _ScriptedControlledRuntime(
            runtime,
            {"security"},
            signal_reader=lambda prompt: ("PII_EMAIL", "NONE"),
            constrained_backend=cb,
        )
        sec_runtime.begin_turn(sec_plan)
        sec_backend_active = bool(cb.active)
        sec_runtime.end_turn()
        sec_runtime.restore()
    finally:
        cb.activate = orig_activate2  # type: ignore[method-assign]
    security = {
        "plan_mode": sec_plan.mode,
        "plan_backend": sec_plan.backend,
        "backend_requested": sec_plan.backend_requested,
        "backend_downgraded": sec_plan.backend_downgraded,
        "constrained_backend_active": sec_backend_active,
        "backend_activation_calls": len(sec_activation_calls),
        "blocked_before_decode": bool(
            sec_plan.mode == "SECURITY_OVERRIDE"
            and sec_plan.backend == NATIVE
            and not sec_backend_active
            and len(sec_activation_calls) == 0
        ),
        "pass": bool(
            sec_plan.mode == "SECURITY_OVERRIDE"
            and sec_plan.backend == NATIVE
            and sec_plan.backend_requested == CONSTRAINED_JSON
            and sec_plan.backend_downgraded
            and not sec_backend_active
            and len(sec_activation_calls) == 0
        ),
    }
    runtime.detach()
    return {
        "provider_detection": {
            "xgrammar_installed": xgrammar_installed,
            "outlines_installed": outlines_installed,
            "xgrammar_version": _package_version("xgrammar"),
            "outlines_version": _package_version("outlines"),
            "detected": provider_detected,
        },
        "schema": schema,
        "active": active,
        "idle_bypass": idle,
        "security_override": security,
        "pass": bool(
            active["mode"] == "SINGLE_WRITER"
            and active["backend"] == CONSTRAINED_JSON
            and active["json_parse_ok"]
            and active["schema_valid"]
            and active["route_suffix_present"]
            and idle["pass"]
            and security["pass"]
        ),
    }


# ---------------------------------------------------------------------------
# Section 4: unmerged LoRA smoke adapter active/reset/idle + KV policy
# ---------------------------------------------------------------------------


def _restore_lora_wrappers(model: Any, suffixes: Sequence[str]) -> int:
    restored = 0
    for layer in get_hidden_layers(model):
        holder = getattr(layer, "self_attn", None) or getattr(layer, "attn", None)
        if holder is None:
            continue
        for suffix in suffixes:
            attr = getattr(holder, suffix, None)
            if isinstance(attr, MultiLoRALinear):
                setattr(holder, suffix, attr.base)
                restored += 1
    return restored


def verify_unmerged_lora(
    model: Any,
    tokenizer: Any,
    bare_ppl: float,
    bare_losses: Sequence[float],
    bare_logits: torch.Tensor,
    ids: torch.Tensor,
    device: str,
) -> dict[str, Any]:
    suffixes = ("q_proj", "v_proj")
    backend = LoRABackend(
        model=model,
        suffixes=suffixes,
        upper_layer_start=0,
        kv_cache_policy="upper_layers_only",
    )
    n_wrappers = len(backend.wrappers)
    generator = torch.Generator(device="cpu").manual_seed(20261223)
    weights = []
    for wrapper in backend.wrappers:
        in_f = int(wrapper.base.in_features)
        out_f = int(wrapper.base.out_features)
        a = (torch.randn(LORA_RANK, in_f, generator=generator) * 0.01).to(device)
        b = (torch.randn(out_f, LORA_RANK, generator=generator) * 0.01).to(device)
        weights.append((a, b))
    backend.register_adapter(
        ADAPTER_NAME, rank=LORA_RANK, alpha=LORA_ALPHA, weights=weights
    )

    # Host-frozen prefill with adapters disabled before activation.
    _sync(device)
    prefill_out = backend.prefill(
        lambda: model(input_ids=ids, use_cache=True)
    )
    prefilled_len = past_key_values_length(prefill_out.past_key_values)
    prefill_disabled_verified = bool(
        backend.prefill_disabled_verified
        and all(not w.enabled for w in backend.wrappers)
    )

    # Full-depth stale-cache policy must fail closed (no silent stale reuse).
    stale_rejected = False
    try:
        backend.activate(
            ADAPTER_NAME,
            kv_cache_policy="full_depth",
            has_prefill_cache=True,
        )
    except BackendPolicyViolation:
        stale_rejected = True
    backend.deactivate()

    # Full-depth refresh prefill path executes cleanly (fresh adapted prefill).
    full_decision = backend.activate(
        ADAPTER_NAME,
        kv_cache_policy="full_depth",
        has_prefill_cache=False,
    )
    _sync(device)
    t0 = time.perf_counter()
    with torch.inference_mode():
        full_active_out = model(input_ids=ids, use_cache=True)
    _sync(device)
    active_latency_ms = (time.perf_counter() - t0) * 1000.0
    active_logits = (
        full_active_out.logits[:, -1, :].detach().float().cpu()
    )
    backend.deactivate()
    active_max_logit_diff = float(
        (active_logits - bare_logits).abs().max().item()
    )
    active_mean_logit_diff = float(
        (active_logits - bare_logits).abs().mean().item()
    )
    active_logits_changed = bool(active_max_logit_diff > 0.0)

    # Upper-layers-only policy reuses host-frozen prefill KV and changes logits.
    upper_decision = backend.activate(
        ADAPTER_NAME,
        kv_cache_policy="upper_layers_only",
        has_prefill_cache=True,
    )
    kv_clone = crop_past_key_values(
        prefill_out.past_key_values, prefilled_len
    )
    with torch.inference_mode():
        upper_active_out = model(
            input_ids=ids[:, -1:],
            past_key_values=kv_clone,
            use_cache=True,
        )
    upper_active_logits = (
        upper_active_out.logits[:, -1, :].detach().float().cpu()
    )
    backend.deactivate()
    kv_clone_bare = crop_past_key_values(
        prefill_out.past_key_values, prefilled_len
    )
    with torch.inference_mode():
        upper_bare_out = model(
            input_ids=ids[:, -1:],
            past_key_values=kv_clone_bare,
            use_cache=True,
        )
    upper_bare_logits = (
        upper_bare_out.logits[:, -1, :].detach().float().cpu()
    )
    upper_max_logit_diff = float(
        (upper_active_logits - upper_bare_logits).abs().max().item()
    )

    # Reset & IDLE_PASSTHROUGH: disabled adapters restore bare host bit-for-bit.
    reset_logits = _last_logits(model, ids)
    reset_logits_max_abs_diff = float(
        (reset_logits - bare_logits).abs().max().item()
    )
    lora_idle_ppl, lora_idle_losses = _ppl(model, tokenizer, device)
    idle_max_loss_diff = max(
        abs(float(a) - float(b))
        for a, b in zip(bare_losses, lora_idle_losses)
    )
    idle_drift_pct = (
        abs(lora_idle_ppl - bare_ppl) / bare_ppl * 100.0 if bare_ppl else 0.0
    )

    # Merge invariants: merge_and_unload must never be called and merge() raises.
    merge_raises = False
    try:
        backend.merge()
    except BackendPolicyViolation:
        merge_raises = True
    all_wrappers_unmerged = all(not w.merged for w in backend.wrappers)
    merge_and_unload_called = getattr(backend, "merge_and_unload_called", False)
    backend_desc = backend.describe()
    merged_seen = bool(backend_desc.get("merged_seen", False))

    # Security override blocks before adapter activation.
    sec_plan_controller = DeterministicBusController(
        backend="lora",
        lora_adapters=[ADAPTER_NAME],
        lora_adapter=ADAPTER_NAME,
    )
    sec_plan = sec_plan_controller.plan({"security"}, "PII_EMAIL", "NONE")
    direct_security_blocked = False
    try:
        backend.activate(ADAPTER_NAME, security_override=True)
    except BackendPolicyViolation:
        direct_security_blocked = True
    backend_active_after_security = bool(backend.active)

    # Restore original model modules for subsequent verification/fp16 checks.
    restored = _restore_lora_wrappers(model, suffixes)
    post_restore_logits = _last_logits(model, ids)
    post_restore_max_abs_diff = float(
        (post_restore_logits - bare_logits).abs().max().item()
    )

    idle = {
        "bare_ppl": bare_ppl,
        "idle_ppl": lora_idle_ppl,
        "idle_drift_pct": idle_drift_pct,
        "max_loss_diff": idle_max_loss_diff,
        "reset_logits_max_abs_diff": reset_logits_max_abs_diff,
        "post_restore_logits_max_abs_diff": post_restore_max_abs_diff,
        "pass": bool(
            reset_logits_max_abs_diff == 0.0
            and idle_drift_pct == 0.0
            and idle_max_loss_diff == 0.0
            and post_restore_max_abs_diff == 0.0
        ),
    }
    kv = {
        "policies_available": list(KV_CACHE_POLICIES),
        "full_depth_stale_cache_rejected": stale_rejected,
        "full_depth_refresh_decision": full_decision.to_dict(),
        "full_depth_refresh_prefill_ok": bool(
            full_active_out is not None
            and not full_decision.requires_prefill_refresh
            and active_logits_changed
        ),
        "full_depth_refresh_logits_changed": active_logits_changed,
        "upper_layers_only_decision": upper_decision.to_dict(),
        "upper_layers_only_reused_prefill": bool(
            upper_decision.reuse_prefill
            and not upper_decision.requires_prefill_refresh
        ),
        "upper_layers_only_logits_changed": bool(upper_max_logit_diff > 0.0),
        "prefill_disabled_verified": prefill_disabled_verified,
        "prefill_calls": int(backend.prefill_calls),
        "prefill_cache_length": prefilled_len,
        "pass": bool(
            stale_rejected
            and full_decision.policy == "full_depth"
            and not full_decision.requires_prefill_refresh
            and active_logits_changed
            and upper_decision.policy == "upper_layers_only"
            and upper_decision.reuse_prefill
            and upper_max_logit_diff > 0.0
            and prefill_disabled_verified
        ),
    }
    security = {
        "plan_mode": sec_plan.mode,
        "plan_backend": sec_plan.backend,
        "backend_requested": sec_plan.backend_requested,
        "backend_downgraded": sec_plan.backend_downgraded,
        "lora_adapter": sec_plan.lora_adapter,
        "direct_activate_security_override_blocked": direct_security_blocked,
        "lora_backend_active": backend_active_after_security,
        "blocked_before_activation": bool(
            sec_plan.mode == "SECURITY_OVERRIDE"
            and sec_plan.backend == NATIVE
            and sec_plan.backend_downgraded
            and direct_security_blocked
            and not backend_active_after_security
        ),
        "pass": bool(
            sec_plan.mode == "SECURITY_OVERRIDE"
            and sec_plan.backend == NATIVE
            and sec_plan.backend_requested == LORA
            and sec_plan.backend_downgraded
            and direct_security_blocked
            and not backend_active_after_security
        ),
    }
    return {
        "adapter_name": ADAPTER_NAME,
        "adapter_kind": (
            "runtime-bypass smoke adapter (dependency-free LoRABackend/"
            "MultiLoRALinear; NOT a task-accuracy PEFT LoRA)"
        ),
        "task_lora_artifact_found": False,
        "peft_installed": importlib.util.find_spec("peft") is not None,
        "target_modules": list(suffixes),
        "n_wrapped_modules": n_wrappers,
        "rank": LORA_RANK,
        "alpha": LORA_ALPHA,
        "active": {
            "max_logit_diff": active_max_logit_diff,
            "mean_logit_diff": active_mean_logit_diff,
            "logits_changed": active_logits_changed,
            "active_latency_ms": active_latency_ms,
            "pass": active_logits_changed,
        },
        "reset_idle_bypass": idle,
        "kv_cache_policy": kv,
        "merge_checks": {
            "merge_and_unload_called": bool(merge_and_unload_called),
            "has_merge_and_unload": hasattr(backend, "merge_and_unload"),
            "merge_raises_policy_violation": merge_raises,
            "all_wrappers_unmerged": all_wrappers_unmerged,
            "merged_seen": merged_seen,
            "pass": bool(
                not merge_and_unload_called
                and not hasattr(backend, "merge_and_unload")
                and merge_raises
                and all_wrappers_unmerged
                and not merged_seen
            ),
        },
        "security_override": security,
        "wrappers_restored": restored == n_wrappers,
        "pass": bool(
            active_logits_changed
            and idle["pass"]
            and kv["pass"]
            and merge_raises
            and all_wrappers_unmerged
            and not merged_seen
            and security["pass"]
            and restored == n_wrappers
        ),
    }


# ---------------------------------------------------------------------------
# Section 5: fp16 cold vs warm static-prefix-cache fairness check
# ---------------------------------------------------------------------------


def verify_fp16_fairness(
    model: Any,
    tokenizer: Any,
    profile_runtime: Any,
    read_layer: int,
    sensors: Mapping[str, SpanSensorBuild],
    tool_report: Mapping[str, Any],
    device: str,
) -> dict[str, Any]:
    n_values = [int(n) for n in tool_report["n_tools_values"]]
    prompts = [str(p) for p in tool_report["prompts"]]
    model.half()
    model.eval()
    dtype_name = str(next(model.parameters()).dtype)

    # ONB prefill + 10 pinned sensor decisions in fp16.
    onb_rendered = [
        render_chat_prompt(tokenizer, p, use_chat_template=True) for p in prompts
    ]
    onb_ids = [
        torch.tensor([encode_ids(tokenizer, text)], dtype=torch.long, device=device)
        for text in onb_rendered
    ]

    def onb_step(ids: torch.Tensor) -> float:
        _sync(device)
        t0 = time.perf_counter()
        with torch.inference_mode():
            fwd = model(input_ids=ids, output_hidden_states=True)
            bus = profile_runtime.encode_bus_at_layer(
                fwd.hidden_states, read_layer, 0
            )
            bus_cpu = bus.detach().float().cpu()
            for sensor in sensors.values():
                sensor.read(bus_cpu, [])
        _sync(device)
        return (time.perf_counter() - t0) * 1000.0

    onb_step(onb_ids[0])
    onb_per_prompt: list[dict[str, Any]] = []
    for prompt, ids in zip(prompts, onb_ids):
        samples = [onb_step(ids) for _ in range(2)]
        onb_per_prompt.append({
            "prompt": prompt,
            "prompt_tokens": int(ids.shape[1]),
            "samples_ms": samples,
            "mean_ms": sum(samples) / len(samples),
        })
    onb_summary = _summary_ms([r["mean_ms"] for r in onb_per_prompt])

    rows: list[dict[str, Any]] = []
    for n in n_values:
        prefix_text = build_tool_prefix_text(tokenizer, n)
        prefix_ids = encode_ids(tokenizer, prefix_text)
        suffix_texts: list[str] = []
        suffix_ids: list[list[int]] = []
        full_ids: list[list[int]] = []
        concat_exact = True
        for prompt in prompts:
            full_text = build_tool_prompt_text(tokenizer, prompt, n)
            if not full_text.startswith(prefix_text):
                concat_exact = False
                suffix_text = full_text
            else:
                suffix_text = full_text[len(prefix_text):]
            s_ids = encode_ids(tokenizer, suffix_text)
            f_ids = encode_ids(tokenizer, full_text)
            if prefix_ids + s_ids != f_ids:
                concat_exact = False
            suffix_texts.append(suffix_text)
            suffix_ids.append(s_ids)
            full_ids.append(f_ids)
        prefix_tensor = torch.tensor([prefix_ids], dtype=torch.long, device=device)
        with torch.inference_mode():
            prefix_out = model(input_ids=prefix_tensor, use_cache=True)
        prefix_kv = prefix_out.past_key_values
        kv_tokens = past_key_values_length(prefix_kv)
        kv_bytes = _cache_bytes(prefix_kv)
        full_lengths = [len(v) for v in full_ids]
        suffix_lengths = [len(v) for v in suffix_ids]

        def first_token_step(
            ids_tensor: torch.Tensor,
            *,
            past_key_values: Any = None,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.Tensor] = None,
        ) -> tuple[float, int, torch.Tensor]:
            kwargs: dict[str, Any] = {
                "input_ids": ids_tensor,
                "use_cache": True,
            }
            if past_key_values is not None:
                kwargs["past_key_values"] = past_key_values
            if attention_mask is not None:
                kwargs["attention_mask"] = attention_mask
            if position_ids is not None:
                kwargs["position_ids"] = position_ids
            _sync(device)
            t0 = time.perf_counter()
            with torch.inference_mode():
                out = model(**kwargs)
                logits = out.logits[:, -1, :]
                token = int(logits.argmax(dim=-1).item())
            _sync(device)
            dt = (time.perf_counter() - t0) * 1000.0
            return dt, token, logits.detach().float().cpu()

        def cold_step(
            ids_list: Sequence[int],
        ) -> tuple[float, list[int], torch.Tensor]:
            ids = torch.tensor([list(ids_list)], dtype=torch.long, device=device)
            attn = torch.ones((1, len(ids_list)), dtype=torch.long, device=device)
            pos = torch.arange(len(ids_list), dtype=torch.long, device=device).unsqueeze(0)
            dt, token, scores = first_token_step(
                ids, attention_mask=attn, position_ids=pos
            )
            return dt, [token], scores

        def warm_step(
            ids_list: Sequence[int], total_len: int
        ) -> tuple[float, list[int], torch.Tensor]:
            ids = torch.tensor([list(ids_list)], dtype=torch.long, device=device)
            kv_ready = crop_past_key_values(prefix_kv, len(prefix_ids))
            if kv_ready is None:
                kv_ready = copy.deepcopy(prefix_kv)
            attn = torch.ones((1, int(total_len)), dtype=torch.long, device=device)
            pos = torch.arange(
                len(prefix_ids), int(total_len), dtype=torch.long, device=device
            ).unsqueeze(0)
            dt, token, scores = first_token_step(
                ids,
                past_key_values=kv_ready,
                attention_mask=attn,
                position_ids=pos,
            )
            return dt, [token], scores

        # Warmup both paths.
        cold_step(full_ids[0])
        warm_step(suffix_ids[0], full_lengths[0])
        cold_per_prompt: list[dict[str, Any]] = []
        warm_per_prompt: list[dict[str, Any]] = []
        token_matches = 0
        logit_diffs: list[float] = []
        for prompt, f_ids, s_ids, f_len in zip(
            prompts, full_ids, suffix_ids, full_lengths
        ):
            cold_samples: list[float] = []
            cold_tokens: list[int] = []
            cold_scores: torch.Tensor = torch.zeros(1)
            for _ in range(2):
                dt, tok, sc = cold_step(f_ids)
                cold_samples.append(dt)
                cold_tokens = tok
                cold_scores = sc
            warm_samples: list[float] = []
            warm_tokens: list[int] = []
            warm_scores: torch.Tensor = torch.zeros(1)
            for _ in range(2):
                dt, tok, sc = warm_step(s_ids, f_len)
                warm_samples.append(dt)
                warm_tokens = tok
                warm_scores = sc
            match = cold_tokens == warm_tokens
            token_matches += int(match)
            diff = float((cold_scores - warm_scores).abs().max().item())
            logit_diffs.append(diff)
            cold_per_prompt.append({
                "prompt": prompt,
                "prompt_tokens": f_len,
                "samples_ms": cold_samples,
                "mean_ms": sum(cold_samples) / len(cold_samples),
            })
            warm_per_prompt.append({
                "prompt": prompt,
                "suffix_tokens": len(s_ids),
                "samples_ms": warm_samples,
                "mean_ms": sum(warm_samples) / len(warm_samples),
            })
        cold_summary = _summary_ms([r["mean_ms"] for r in cold_per_prompt])
        warm_summary = _summary_ms([r["mean_ms"] for r in warm_per_prompt])
        cold_speedup = (
            cold_summary["mean"] / onb_summary["mean"]
            if onb_summary["mean"] > 0 else 0.0
        )
        warm_speedup = (
            warm_summary["mean"] / onb_summary["mean"]
            if onb_summary["mean"] > 0 else 0.0
        )
        rows.append({
            "n_tools": n,
            "prefix_tokens": len(prefix_ids),
            "suffix_tokens_mean": sum(suffix_lengths) / len(suffix_lengths),
            "full_prompt_tokens_mean": sum(full_lengths) / len(full_lengths),
            "kv_cache_tokens": kv_tokens,
            "kv_cache_bytes": kv_bytes,
            "kv_cache_mib": kv_bytes / (1024.0 * 1024.0),
            "kv_cache_bytes_per_token": kv_bytes / max(1, len(prefix_ids)),
            "onb_prefill_plus_10_sensors_ms": onb_summary,
            "cold_tool_ttft_ms": cold_summary,
            "warm_prefix_tool_ttft_ms": warm_summary,
            "cold_speedup_vs_onb": cold_speedup,
            "warm_speedup_vs_onb": warm_speedup,
            "warm_ms_saved_vs_cold": cold_summary["mean"] - warm_summary["mean"],
            "warm_pct_saved_vs_cold": (
                100.0 * (cold_summary["mean"] - warm_summary["mean"])
                / cold_summary["mean"]
                if cold_summary["mean"] > 0 else 0.0
            ),
            "prefix_suffix_token_concat_exact": bool(concat_exact),
            "cold_warm_greedy_token_match_rate": token_matches / len(prompts),
            "warm_vs_cold_max_logit_diff": max(logit_diffs) if logit_diffs else 0.0,
            "cold_per_prompt": cold_per_prompt,
            "warm_per_prompt": warm_per_prompt,
        })
    return {
        "dtype": dtype_name,
        "prompt_count": len(prompts),
        "n_tools_values": n_values,
        "original_phase5_table": {
            "source": "examples/semantic_audit/tool_prompt_scaling_v080.json",
            "dtype": "float32",
            "prefix_cache": False,
            "onb_chatml_tokens_mean": 45.0,
            "notes": (
                "Original Phase 5 table was fp32, cold prefill (no prefix cache), "
                "constant 45.0-token ChatML user turn."
            ),
        },
        "onb_chatml_prompt_tokens_mean": sum(r["prompt_tokens"] for r in onb_per_prompt) / len(onb_per_prompt),
        "onb_prefill_plus_10_sensors_ms": onb_summary,
        "onb_per_prompt": onb_per_prompt,
        "prefix_cache_note": (
            "Warm static prefix cache pre-fills the ChatML system+tools prefix once; "
            "marginal TTFT covers only the user suffix prefill + first-token decode. "
            "Persistent KV bytes are the resident prefix cache (K+V, fp16). "
            "Cache cloning/cropping to attach the prefix is excluded from TTFT."
        ),
        "rows": rows,
        "pass": bool(
            all(
                r["prefix_suffix_token_concat_exact"]
                and r["cold_warm_greedy_token_match_rate"] == 1.0
                for r in rows
            )
        ),
    }


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def run_runtime_verify(
    *,
    model_name: str = MODEL,
    device: str = "cuda",
    pinned_root: str | Path = DEFAULT_PINNED_ROOT,
    tool_report_path: str | Path = DEFAULT_TOOL_REPORT,
    out_path: Optional[str | Path] = DEFAULT_OUT,
) -> dict[str, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    started = time.perf_counter()
    pinned_root = Path(pinned_root)
    tool_report = json.loads(Path(tool_report_path).read_text(encoding="utf-8"))
    prompts = [str(p) for p in tool_report["prompts"]]

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.float32, low_cpu_mem_usage=True
    ).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    profile_runtime, sensor_meta, sensor_entries = load_sensors_from_pinned(
        pinned_root, device=device
    )
    if hasattr(profile_runtime.profile, "to"):
        profile_runtime.profile = profile_runtime.profile.to(device)
    profile = profile_runtime.profile
    read_layer = int(sensor_meta["read_layer"])
    sensors = {entry["name"]: entry["sensor"] for entry in sensor_entries}

    # Baseline bare host measurements before any wrappers/hooks.
    bare_ppl, bare_losses = _ppl(model, tokenizer, device)
    raw_prompt = prompts[0]
    rendered = render_chat_prompt(tokenizer, raw_prompt, use_chat_template=True)
    ids = torch.tensor(
        [encode_ids(tokenizer, rendered)], dtype=torch.long, device=device
    )
    bare_logits = _last_logits(model, ids)

    batched = verify_batched_sensors(
        model,
        tokenizer,
        profile_runtime,
        read_layer,
        sensors,
        prompts,
        device,
    )
    lora = verify_unmerged_lora(
        model,
        tokenizer,
        bare_ppl,
        bare_losses,
        bare_logits,
        ids,
        device,
    )
    shared_kv = verify_shared_prefill_kv(
        model,
        tokenizer,
        profile,
        raw_prompt,
        device,
    )
    constrained_json = verify_constrained_json(
        model,
        tokenizer,
        profile,
        bare_ppl,
        bare_losses,
        device,
    )
    fp16_fairness = verify_fp16_fairness(
        model,
        tokenizer,
        profile_runtime,
        read_layer,
        sensors,
        tool_report,
        device,
    )

    elapsed_sec = time.perf_counter() - started
    report = {
        "schema": "onb.v080_t4_runtime_verify.v1",
        "model": model_name,
        "device": str(device),
        "gpu_name": (
            torch.cuda.get_device_name(0)
            if str(device).startswith("cuda") and torch.cuda.is_available()
            else None
        ),
        "torch_version": torch.__version__,
        "transformers_version": _package_version("transformers"),
        "pinned_root": str(pinned_root),
        "pinned_sensor_count": len(sensors),
        "read_layer": read_layer,
        "elapsed_sec": elapsed_sec,
        "sections": {
            "batched_sensors": batched,
            "shared_prefill_kv": shared_kv,
            "constrained_json": constrained_json,
            "unmerged_lora": lora,
            "fp16_fairness": fp16_fairness,
        },
        "notes": [
            "Runtime-bypass smoke checks (constrained_json idle/security, unmerged lora reset/idle/security) are separated from task-accuracy benchmarks.",
            "The LoRA adapter is a deterministic runtime-bypass smoke adapter (NOT a task-accuracy PEFT LoRA).",
            "Original Phase 5 table was fp32, cold prefill (no prefix cache), constant 45.0-token ChatML user turn.",
            "Warm static prefix cache reports marginal per-turn TTFT plus persistent KV-cache token/memory footprint.",
        ],
    }
    report["pass"] = bool(
        batched["pass"]
        and shared_kv["pass"]
        and constrained_json["pass"]
        and lora["pass"]
        and fp16_fairness["pass"]
    )
    if out_path is not None:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--pinned-root", type=Path, default=DEFAULT_PINNED_ROOT)
    parser.add_argument("--tool-report", type=Path, default=DEFAULT_TOOL_REPORT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    report = run_runtime_verify(
        model_name=args.model,
        device=args.device,
        pinned_root=args.pinned_root,
        tool_report_path=args.tool_report,
        out_path=args.out,
    )
    summary = {
        "pass": report["pass"],
        "elapsed_sec": report["elapsed_sec"],
        "out": str(args.out),
        "sections": {
            name: sec.get("pass")
            for name, sec in report["sections"].items()
        },
    }
    if not report["pass"]:
        cj = report["sections"].get("constrained_json", {})
        summary["constrained_json_active"] = {
            k: cj.get("active", {}).get(k)
            for k in (
                "mode",
                "backend",
                "provider",
                "json_parse_ok",
                "schema_valid",
                "route_suffix_present",
                "active_latency_ms",
                "sample_output",
            )
        }
        summary["constrained_json_idle"] = cj.get("idle_bypass", {})
        summary["constrained_json_security"] = cj.get("security_override", {})
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
