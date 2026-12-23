"""v0.8.0 Phase 3: batched sensors, shared prefill KV, MLX + torchao backends."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest
import torch
import torch.nn as nn

from onb.backends import (
    CONSTRAINED_JSON,
    LORA,
    MLX,
    NATIVE,
    TORCHAO_INT8,
    BackendPolicyViolation,
    BackendUnavailableError,
    ConstrainedJSONBackend,
    MLXRuntimeBackend,
    TorchAOInt8Backend,
    linear_weight_footprint,
    mlx_available,
    normalize_backend_name,
    resolve_turn_backend,
    torchao_available,
)
from onb.host import ONBRuntime
from onb.prefill_kv import (
    SharedPrefillCache,
    crop_past_key_values,
    past_key_values_length,
)
from onb.sensors import (
    BatchedSensorBank,
    BatchedSpanSensorBank,
    PrefillSensor,
    benchmark_sensor_batch,
    read_sensors_batched,
    read_span_sensors_batched,
)
from onb.subspaces import HostProfile, SlotBasis
from examples.cad_copilot.build_student import SpanSensorBuild
from examples.deterministic_controller_demo import (
    CLEAN,
    ControlledRuntime,
    DeterministicBusController,
    EXEC,
    SECURITY,
    VERIFY,
    WRITER_IDS,
    run_controlled,
)


# ---------------------------------------------------------------------------
# Batched sensor evaluation
# ---------------------------------------------------------------------------


def _make_prefill_sensors(n: int, d: int = 16, seed: int = 0) -> Dict[str, PrefillSensor]:
    g = torch.Generator().manual_seed(seed)
    sensors: Dict[str, PrefillSensor] = {}
    for i in range(n):
        classes = 2 + (i % 3)
        weight = torch.randn(classes, d, generator=g) * 0.4
        bias = torch.randn(classes, generator=g) * 0.1
        mu = torch.randn(d, generator=g) * 0.2
        sd = torch.rand(d, generator=g) + 0.5
        keys = torch.nn.functional.normalize(
            torch.randn(2 + (i % 2), d, generator=g), dim=-1
        )
        labels = [f"s{i}-c{c}" for c in range(classes)]
        sensors[f"sensor_{i:03d}"] = PrefillSensor(
            weight=weight,
            bias=bias,
            mu=mu,
            sd=sd,
            keys=keys,
            gate_threshold=0.25 + 0.05 * (i % 5),
            labels=labels,
            slot=i % 4,
        )
    return sensors


def test_batched_matmul_n100_parity_with_per_sensor_loop():
    sensors = _make_prefill_sensors(100, d=32, seed=1)
    x = torch.randn(3, 32)
    gx = torch.randn(3, 32)
    bank = BatchedSensorBank(sensors)
    batched = bank.read(x, gx)

    assert bank.matmul_calls == 1
    assert bank.gate_matmul_calls == 1
    assert bank.last_logits_input_shape == (3, 32)
    assert bank.last_logits_shape == (3, 100 * bank.max_classes)
    assert bank.n == 100

    for name, sensor in sensors.items():
        ref = sensor.read(x, gx)
        got = batched[name]
        assert torch.allclose(got["gate"], ref["gate"], atol=1e-5)
        assert torch.allclose(got["margin"], ref["margin"], atol=1e-4)
        assert torch.equal(got["index"], ref["index"])
        assert got["label"] == ref["label"]
        assert torch.equal(got["fired"], ref["fired"])


def test_batched_sensor_diagonal_features_parity():
    sensors = _make_prefill_sensors(12, d=16, seed=2)
    features = {
        name: torch.randn(1, 16, generator=torch.Generator().manual_seed(i))
        for i, name in enumerate(sensors)
    }
    bank = BatchedSensorBank(sensors)
    reads = read_sensors_batched(sensors, features=features, bank=bank)
    assert bank.matmul_calls == 1
    assert bank.gate_matmul_calls == 1
    for name, sensor in sensors.items():
        ref = sensor.read(features[name])
        got = reads[name]
        assert torch.allclose(got["gate"], ref["gate"], atol=1e-5)
        assert torch.allclose(got["margin"], ref["margin"], atol=1e-4)
        assert got["label"] == ref["label"]
        assert torch.equal(got["fired"], ref["fired"])


def test_batched_sensor_fp16_memory_and_parity():
    sensors = _make_prefill_sensors(50, d=32, seed=3)
    x = torch.randn(2, 32)
    bank32 = BatchedSensorBank(sensors, dtype=torch.float32)
    bank16 = BatchedSensorBank(sensors, dtype=torch.float16)
    assert bank16.weight_bytes == bank32.weight_bytes // 2
    r32 = bank32.read(x)
    r16 = bank16.read(x)
    for name in bank32.names:
        assert torch.allclose(r32[name]["gate"], r16[name]["gate"], atol=2e-2)
        assert torch.allclose(r32[name]["margin"], r16[name]["margin"], atol=2e-2)


def test_batched_sensor_benchmark_scales_to_n200():
    rows = {}
    for n in (1, 10, 50, 200):
        sensors = _make_prefill_sensors(n, d=32, seed=4 + n)
        x = torch.randn(1, 32)
        result = benchmark_sensor_batch(sensors, x, warmup=2, iters=5)
        assert result["n_sensors"] == n
        assert result["max_diff"] < 1e-4
        assert result["batched_ms"] > 0.0
        assert result["loop_ms"] > 0.0
        assert result["logits_matmul_calls"] >= 1
        rows[n] = result
    # All sensors still execute in one matmul call per read.
    assert rows[200]["logits_matmul_calls"] >= 1
    assert rows[200]["batched_ms"] < 100.0


def _make_span_sensors(n: int = 20, d: int = 12, seed: int = 5):
    g = torch.Generator().manual_seed(seed)
    sensors: Dict[str, SpanSensorBuild] = {}
    modes = ("last_user_token", "full_turn", "contextual_pool", "top5")
    for i in range(n):
        classes = 2 + (i % 2)
        head = PrefillSensor(
            weight=torch.randn(classes, d, generator=g),
            bias=torch.randn(classes, generator=g) * 0.1,
            mu=torch.zeros(d),
            sd=torch.ones(d),
            keys=torch.nn.functional.normalize(torch.randn(1, d, generator=g), dim=-1),
            gate_threshold=0.0,
            labels=[f"a{k}" for k in range(classes)],
            slot=0,
        )
        key = torch.nn.functional.normalize(torch.randn(d, generator=g), dim=-1)
        sensors[f"span_{i:02d}"] = SpanSensorBuild(
            name=f"span_{i:02d}",
            active_labels=tuple(head.labels),
            closed_label="closed",
            span_mode=modes[i % len(modes)],
            key=key,
            head=head,
            threshold=0.05,
        )
    return sensors


def test_batched_span_sensors_parity_and_single_matmul():
    sensors = _make_span_sensors(20, d=12, seed=6)
    tokens = torch.randn(7, 12)
    indices = {name: [1, 2, 3] for name in sensors}
    bank = BatchedSpanSensorBank(sensors)
    reads = read_span_sensors_batched(sensors, tokens, indices, bank=bank)
    assert bank.matmul_calls == 1
    for name, sensor in sensors.items():
        ref = sensor.read(tokens, indices[name])
        got = reads[name]
        assert got["label"] == ref["label"]
        assert got["fired"] == ref["fired"]
        assert abs(got["score"] - ref["score"]) < 1e-5
        assert abs(got["confidence"] - ref["confidence"]) < 1e-4


# ---------------------------------------------------------------------------
# Shared prefill KV cache + generation reuse
# ---------------------------------------------------------------------------


class _FakeKV:
    def __init__(self, tokens: List[int]):
        self.tokens = list(tokens)
        self.crop_calls = 0

    def crop(self, n: int):
        self.crop_calls += 1
        self.tokens = self.tokens[: int(n)]
        return None

    def get_seq_length(self) -> int:
        return len(self.tokens)


def test_shared_prefill_cache_exact_prefix_and_fail_closed_state():
    cache = SharedPrefillCache(max_entries=4)
    kv = _FakeKV([1, 2, 3])
    cache.record(
        [1, 2, 3], kv, logits=torch.tensor([[[0.1, 0.9]]]),
        state_key="off||None|", host_frozen=True, prefill_forwards=1,
    )
    assert cache.stats()["prompt_forwards"] == 1

    exact = cache.match([1, 2, 3], state_key="off||None|", host_frozen_only=True)
    assert exact is not None and exact.exact
    assert exact.logits is not None and exact.remaining_len == 0

    prefix = cache.match([1, 2, 3, 4, 5], state_key="off||None|", host_frozen_only=True)
    assert prefix is not None and not prefix.exact
    assert prefix.remaining_ids == [4, 5]
    assert prefix.reused_tokens == 3
    assert past_key_values_length(prefix.past_key_values) == 3
    # Original cache entry was not mutated by cropping.
    assert past_key_values_length(kv) == 3

    # Writer state mismatch is fail-closed (no cross-writer reuse).
    assert cache.match([1, 2, 3], state_key="eval|modA|0|") is None
    # Host-frozen-only refuses writer-conditioned entries.
    cache.record(
        [7, 8], _FakeKV([7, 8]), state_key="eval|modA|0|",
        host_frozen=False, prefill_forwards=1,
    )
    assert cache.match(
        [7, 8], state_key="eval|modA|0|", host_frozen_only=True
    ) is None
    assert cache.match(
        [7, 8], state_key="eval|modA|0|", host_frozen_only=False
    ) is not None


def test_crop_past_key_values_tuple_layout():
    key = torch.randn(1, 2, 5, 4)
    val = torch.randn(1, 2, 5, 4)
    kv = ((key, val),)
    cropped = crop_past_key_values(kv, 3)
    assert cropped is not None
    assert cropped[0][0].shape == (1, 2, 3, 4)
    assert key.shape[-2] == 5
    assert crop_past_key_values(object(), 2) is None


class _CachingTokenizer:
    eos_token_id = 9

    def __call__(self, text, return_tensors=None, add_special_tokens=True, **kwargs):
        del return_tensors, add_special_tokens, kwargs
        ids = [1, 2] if "prompt" in text or text.startswith("User:") else [4, 5]
        return SimpleNamespace(input_ids=torch.tensor([ids]))

    def decode(self, ids, skip_special_tokens=True):
        del skip_special_tokens
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        return " ".join(str(i) for i in ids)


class _CachingRuntime:
    """ControlledRuntime stand-in with cacheable KV, sensors and route signals."""

    def __init__(self, active, policy, ops, seq):
        self.tokenizer = _CachingTokenizer()
        self.device = torch.device("cpu")
        self.cartridges = {SECURITY: object(), EXEC: object(), VERIFY: object()}
        self.sim_thresholds: Dict[str, float] = {}
        self.write_latch = set()
        self._forced_modules = set()
        self._force_from_pos = None
        self.mode = "eval"
        self.active = active
        self.policy = policy
        self.ops = ops
        self.seq = list(seq)
        self.calls = []
        self.full_prompt_forwards = 0
        self.writers = []

    def _key_banks_and_centers(self, slot_idx=0):
        return {}, {}

    def model(self, input_ids=None, past_key_values=None, use_cache=True,
              output_hidden_states=True, **kwargs):
        del kwargs
        n = int(input_ids.shape[1])
        self.calls.append((n, past_key_values is not None))
        if n > 1:
            self.full_prompt_forwards += 1
        past_tokens = (
            list(past_key_values.tokens) if isinstance(past_key_values, _FakeKV) else []
        )
        past_tokens.extend(int(v) for v in input_ids[0].tolist())
        logits = torch.zeros(1, 1, 25)
        next_id = self.seq.pop(0) if self.seq else 0
        logits[0, 0, next_id] = 5.0
        hidden = [torch.zeros(1, n, 4), torch.zeros(1, n, 4)]
        return SimpleNamespace(
            logits=logits,
            hidden_states=hidden if output_hidden_states else None,
            past_key_values=_FakeKV(past_tokens),
        )

    def reset(self):
        self.writers = []
        self._forced_modules = set()
        self._force_from_pos = None

    def restore(self):
        pass

    def writer_id_for(self, name):
        return None if name is None else WRITER_IDS[name]

    def set_active_writer(self, writer_id):
        self.writers.append(writer_id)

    def append_context_tokens(self, ids, past_key_values):
        out = self.model(input_ids=ids, past_key_values=past_key_values)
        return out.past_key_values

    def step(self, token, past_key_values):
        out = self.model(
            input_ids=token.reshape(1, -1), past_key_values=past_key_values,
            use_cache=True, output_hidden_states=False,
        )
        self._last_step_logits = out.logits
        return out.past_key_values


class _CRWrapper(ControlledRuntime):
    """ControlledRuntime wrapper reading gates from a scripted set."""

    def __init__(self, rt, active, policy, ops):
        super().__init__(rt)
        self._script_active = set(active)
        self._script_policy = policy
        self._script_ops = ops

    def _read_behaviour_gates(self, hidden_states):
        del hidden_states
        return set(self._script_active)

    def signal_reader(self, prompt):
        del prompt
        return self._script_policy, self._script_ops


class _StepRuntime(_CachingRuntime):
    def last_token(self, seen_ids=None, repetition_penalty=1.0, prefix_ids=None):
        del seen_ids, repetition_penalty, prefix_ids
        # _CachingRuntime.model sets next_id inside logits; capture via _next.
        return torch.tensor([[self._pending_next]])

    def model(self, input_ids=None, past_key_values=None, use_cache=True,
              output_hidden_states=True, **kwargs):
        out = super().model(
            input_ids, past_key_values, use_cache, output_hidden_states, **kwargs
        )
        self._pending_next = int(out.logits.argmax(dim=-1).item())
        return out

    def prefill_sensors_and_gates(self, ids):
        # Exercise ControlledRuntime's default implementation for cache accounting.
        return ControlledRuntime.prefill_sensors_and_gates(self, ids)


def test_controlled_runtime_uses_one_prompt_prefill_and_shares_kv():
    class _Wrapped(ControlledRuntime):
        def __init__(self, rt, active, policy, ops):
            super().__init__(rt)
            self._script_active = set(active)
            self._script_policy = policy
            self._script_ops = ops

        def _read_behaviour_gates(self, hidden_states):
            del hidden_states
            return set(self._script_active)

        def signal_reader(self, prompt):
            del prompt
            return self._script_policy, self._script_ops

    # SECURITY_OVERRIDE: sensor prefill (1 full prompt forward) + last-token
    # refresh with writer active; no second full prompt prefill.
    rt = _CachingRuntime({"security"}, CLEAN, "NONE", [3, 9])
    cr = _Wrapped(rt, {"security"}, CLEAN, "NONE")
    result = run_controlled(
        cr, DeterministicBusController(), None, "User: prompt"
    )
    assert result["mode"] == "SECURITY_OVERRIDE"
    # Only one full-prompt forward; writer refresh forwarded a single token.
    assert rt.full_prompt_forwards == 1
    assert cr.last_turn_prefill_forwards == 1
    assert cr.last_turn_refresh_forwards >= 1
    assert cr.turn_prefill_ok

    # Exact repeat turn on the same host reuses the host-frozen cache entry
    # (0 additional full prompt forwards).
    rt.seq = [3, 9]
    cr2 = _Wrapped(rt, {"security"}, CLEAN, "NONE")
    run_controlled(cr2, DeterministicBusController(), None, "User: prompt")
    assert rt.full_prompt_forwards == 1
    assert cr2.last_turn_prefill_reused is True
    assert cr2.last_turn_prefill_forwards == 0
    assert cr2.turn_prefill_ok


def test_controlled_runtime_constrained_json_reuses_shared_prefill():
    rt = _CachingRuntime({"executive"}, CLEAN, "NONE", [10, 9])
    schema = {
        "type": "object",
        "properties": {"action": {"type": "string"}},
        "required": ["action"],
    }
    vocab = {3: '"run"', 4: '","', 10: '{"action":"run"}', 9: "<eos>"}
    cb = ConstrainedJSONBackend(
        provider="builtin", vocab=vocab, eos_token_id=9, base_schema=schema,
    )

    class _JSONControlled(ControlledRuntime):
        def _read_behaviour_gates(self, hidden_states):
            del hidden_states
            return {"executive"}

    cr = _JSONControlled(
        rt, signal_reader=lambda p: (CLEAN, "NONE"), constrained_backend=cb,
    )
    result = run_controlled(
        cr,
        DeterministicBusController(backend="constrained_json", constrained_schema=schema),
        None,
        "User: prompt",
    )
    assert result["backend"] == CONSTRAINED_JSON
    assert rt.full_prompt_forwards == 1
    assert cr.last_turn_prefill_forwards == 1
    assert cr.turn_prefill_ok
    assert cb.shared_prefill is not None
    assert cb.shared_prefill["prefill_forwards"] == 1
    assert rt._forced_modules == set()


# ---------------------------------------------------------------------------
# MLX + torchao optional backends
# ---------------------------------------------------------------------------


def test_mlx_backend_lazy_guards_and_injected_runtime():
    import onb.backends.mlx_runtime as mlx_mod

    assert "mlx" not in mlx_mod.__dict__
    names = [normalize_backend_name(x) for x in ("mlx", "apple", "mlx_runtime")]
    assert names == [MLX, MLX, MLX]
    for mode in ("SECURITY_OVERRIDE", "IDLE_PASSTHROUGH", "SYMBOLIC_DB"):
        dec = resolve_turn_backend(MLX, plan_mode=mode)
        assert dec.backend == NATIVE and dec.downgraded

    if not mlx_available():
        with pytest.raises(BackendUnavailableError, match="mlx"):
            MLXRuntimeBackend().activate()
    backend = MLXRuntimeBackend(
        model=object(),
        generate_fn=lambda **kw: ("generated", kw.get("prefill")),
    )
    logits = torch.randn(1, 1, 5)
    assert backend.filter_logits(logits) is logits
    with pytest.raises(BackendPolicyViolation, match="SECURITY_OVERRIDE"):
        backend.activate(plan_mode="SECURITY_OVERRIDE")
    backend.activate(route_tag="SINGLE_WRITER", plan_mode="SINGLE_WRITER")
    pre = backend.prefill([1, 2, 3])
    assert pre["shared"] is True
    assert backend.generate("x", past_key_values=pre["past_key_values"])[1] is False
    assert backend.shared_kv_reused is True
    report = backend.report()
    assert report["shared_kv_reused"] is True
    assert report["conformance_guards"]["security_override_forbidden"] is True
    assert report["latency_ms"] is not None
    backend.deactivate()
    assert backend.filter_logits(logits) is logits


def test_torchao_int8_backend_footprint_benchmark_and_guards():
    import onb.backends.torchao_quant as tq

    assert "torchao" not in tq.__dict__
    assert normalize_backend_name("torchao") == TORCHAO_INT8
    assert normalize_backend_name("int8") == TORCHAO_INT8
    dec = resolve_turn_backend(TORCHAO_INT8, plan_mode="SECURITY_OVERRIDE")
    assert dec.backend == NATIVE and dec.downgraded

    model = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 4))
    fp = linear_weight_footprint(model)
    assert fp["linear_layers"] == 2
    assert fp["weight_bytes_int8_estimate"] < fp["weight_bytes_base"] // 2

    if not torchao_available():
        with pytest.raises(BackendUnavailableError, match="torchao"):
            TorchAOInt8Backend(model, quantize=False).activate()

    calls = {"n": 0}

    def call():
        calls["n"] += 1
        return torch.zeros(1, 1, 4)

    backend = TorchAOInt8Backend(model, model_call=call)
    logits = torch.randn(1, 1, 4)
    assert backend.filter_logits(logits) is logits
    with pytest.raises(BackendPolicyViolation, match="SECURITY_OVERRIDE"):
        backend.activate(plan_mode="SECURITY_OVERRIDE")
    backend.activate(route_tag="SINGLE_WRITER", plan_mode="SINGLE_WRITER")
    out = backend.run()
    assert out.shape == (1, 1, 4)
    report = backend.benchmark(iters=3)
    assert calls["n"] == 5
    assert report["latency_ms"] is not None
    assert report["peak_vram_mb"] is not None
    assert report["conformance_guards"]["prefill_host_frozen"] is True
    assert report["conformance_guards"]["security_override_forbidden"] is True
    assert report["footprint_base"]["weight_bytes_base"] > 0
    backend.deactivate()
    assert backend.filter_logits(logits) is logits


def test_controller_plan_selects_mlx_and_torchao_and_security_downgrades():
    schema = {"type": "object", "properties": {}}
    mlx_ctrl = DeterministicBusController(backend="mlx")
    p = mlx_ctrl.plan({"executive"}, CLEAN, "NONE")
    assert p.backend == MLX
    sec = mlx_ctrl.plan({"security"}, CLEAN, "NONE")
    assert sec.mode == "SECURITY_OVERRIDE"
    assert sec.backend == NATIVE and sec.backend_downgraded

    tq_ctrl = DeterministicBusController(backend="torchao_int8")
    p2 = tq_ctrl.plan({"executive"}, CLEAN, "NONE")
    assert p2.backend == TORCHAO_INT8
    idle = tq_ctrl.plan(set(), CLEAN, "NONE")
    assert idle.backend == NATIVE and idle.backend_downgraded
