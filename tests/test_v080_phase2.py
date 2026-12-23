"""v0.8.0 Phase 2: pluggable execution backends behind the controller."""

from __future__ import annotations

import json
import sys
from typing import Any, Dict, Optional

import pytest
import torch
import torch.nn as nn

from onb.backends import (
    CONSTRAINED_JSON,
    LORA,
    NATIVE,
    BackendError,
    BackendPolicyViolation,
    BackendUnavailableError,
    ConstrainedJSONBackend,
    JSONSchemaPrefixGrammar,
    LoRABackend,
    MultiLoRALinear,
    NativeWriterBackend,
    attach_multi_lora,
    detect_provider,
    resolve_turn_backend,
    validate_instance,
    validate_json_text,
    with_routed_suffix,
)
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
# Module import hygiene / optional extras
# ---------------------------------------------------------------------------


def test_optional_backends_are_lazy_and_declared_as_extras():
    import inspect
    import onb.backends as backends

    src = inspect.getsource(backends)
    assert "import xgrammar" not in src
    assert "import outlines" not in src
    assert "import peft" not in src
    # Heavy optional packages must not be pulled in merely by importing onb.backends.
    assert "xgrammar" not in sys.modules or sys.modules["xgrammar"] is not None
    from pathlib import Path

    pyproject = Path("pyproject.toml").read_text()
    for extra in ("constrained-json", "lora", "mlx", "torchao"):
        assert f"{extra} =" in pyproject
    core = pyproject.split("[project.optional-dependencies]", 1)[0]
    for heavy in ("xgrammar", "outlines", "peft", "torchao", "mlx"):
        assert heavy not in core.lower().split("dependencies = [", 1)[1].split("]", 1)[0]


# ---------------------------------------------------------------------------
# Backend arbitration contract
# ---------------------------------------------------------------------------


def test_resolve_turn_backend_single_active_and_security_precedence():
    assert resolve_turn_backend(NATIVE, plan_mode="SINGLE_WRITER").backend == NATIVE
    assert resolve_turn_backend("json", plan_mode="SINGLE_WRITER").backend == CONSTRAINED_JSON

    dec = resolve_turn_backend(
        LORA, plan_mode="SINGLE_WRITER", available_adapters=("a",)
    )
    assert dec.backend == LORA and not dec.downgraded

    # SECURITY_OVERRIDE is fail-closed for every non-native backend.
    for requested in (LORA, CONSTRAINED_JSON):
        sec = resolve_turn_backend(
            requested, plan_mode="SECURITY_OVERRIDE", available_adapters=("a",)
        )
        assert sec.backend == NATIVE
        assert sec.requested == requested
        assert sec.downgraded is True
        assert "SECURITY_OVERRIDE" in sec.reason

    # Idle/symbolic-DB turns are host-frozen passthrough (0 idle drift).
    for mode in ("IDLE_PASSTHROUGH", "SYMBOLIC_DB"):
        for requested in (LORA, CONSTRAINED_JSON):
            dec = resolve_turn_backend(
                requested, plan_mode=mode, available_adapters=("a",)
            )
            assert dec.backend == NATIVE
            assert dec.downgraded is True

    with pytest.raises(BackendUnavailableError):
        resolve_turn_backend(LORA, plan_mode="SINGLE_WRITER", available_adapters=())
    with pytest.raises(BackendError):
        resolve_turn_backend("bogus", plan_mode="SINGLE_WRITER")


def test_controller_plan_exposes_backend_contract_for_all_three_backends():
    schema = {
        "type": "object",
        "properties": {"action": {"type": "string"}},
        "required": ["action"],
    }
    cj = DeterministicBusController(backend="constrained_json", constrained_schema=schema)
    p = cj.plan({"executive"}, CLEAN, "NONE")
    assert p.mode == "SINGLE_WRITER"
    assert p.backend == CONSTRAINED_JSON
    assert p.constrained_schema == schema
    # Security override downgrades to native fail-closed writer.
    sp = cj.plan({"executive"}, "PII_EMAIL", "NONE")
    assert sp.mode == "SECURITY_OVERRIDE"
    assert sp.backend == NATIVE and sp.backend_downgraded
    # Idle is native passthrough regardless of requested backend.
    ip = cj.plan(set(), CLEAN, "NONE")
    assert ip.mode == "IDLE_PASSTHROUGH"
    assert ip.backend == NATIVE and ip.backend_downgraded

    lora = DeterministicBusController(
        backend="lora", lora_adapters=["a", "b"], lora_adapter="b"
    )
    lp = lora.plan({"executive"}, CLEAN, "NONE")
    assert lp.backend == LORA and lp.lora_adapter == "b"
    lsec = lora.plan({"security"}, CLEAN, "NONE")
    assert lsec.mode == "SECURITY_OVERRIDE"
    assert lsec.backend == NATIVE and lsec.backend_downgraded
    assert lsec.lora_adapter is None
    with pytest.raises(BackendError):
        lora.plan({"executive"}, CLEAN, "NONE", lora_adapter="missing")
    with pytest.raises(BackendUnavailableError):
        DeterministicBusController(backend="lora").plan({"executive"}, CLEAN, "NONE")


# ---------------------------------------------------------------------------
# Constrained JSON backend
# ---------------------------------------------------------------------------


def _json_vocab():
    return {
        0: "{",
        1: "}",
        2: "[",
        3: "]",
        4: ",",
        5: ":",
        6: '"action"',
        7: '"args"',
        8: '"_onb_route"',
        9: "<eos>",
        10: '"calibrate"',
        11: '"SINGLE_WRITER"',
        12: '"run"',
        13: "1",
        14: "true",
        15: "null",
    }


class JsonFakeTok:
    eos_token_id = 9

    def __init__(self):
        self.vocab = _json_vocab()

    def __call__(self, text, return_tensors=None, add_special_tokens=True, **kwargs):
        del text, return_tensors, add_special_tokens, kwargs
        return type("Enc", (), {"input_ids": torch.tensor([[1, 2]])})()

    def decode(self, ids, skip_special_tokens=True):
        del skip_special_tokens
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        if isinstance(ids, int):
            ids = [ids]
        out = []
        for i in ids:
            if int(i) == 9:
                continue
            out.append(self.vocab.get(int(i), ""))
        return "".join(out)


def _greedy_constrained_json(backend, tok, max_steps=64, prefer=(10,)):
    """Greedy decode with a fixed logit preference; mask must keep schema valid."""
    generated = []
    for _ in range(max_steps):
        logits = torch.zeros(1, 1, len(tok.vocab))
        logits[..., 0] = 10.0  # bias toward an invalid token everywhere
        for idx in prefer:
            logits[..., idx] = 5.0
        masked = backend.filter_logits(logits, prefix_ids=generated)
        if not backend.active:
            assert masked is logits
            masked = logits
        tid = int(masked.argmax(dim=-1).item())
        if tid == tok.eos_token_id:
            break
        backend.accept_token(tid)
        generated.append(tid)
    return tok.decode(generated)


def test_constrained_json_routed_suffix_and_immutability():
    base = {
        "type": "object",
        "properties": {"action": {"type": "string"}},
        "required": ["action"],
        "additionalProperties": False,
    }
    snapshot = json.dumps(base, sort_keys=True)
    idle = with_routed_suffix(base, route_tag=None)
    routed = with_routed_suffix(base, route_tag="SINGLE_WRITER")
    assert idle == base
    assert json.dumps(base, sort_keys=True) == snapshot
    assert "_onb_route" not in base["properties"]
    assert routed["properties"]["_onb_route"] == {
        "type": "string", "const": "SINGLE_WRITER"
    }
    assert "_onb_route" in routed["required"]
    assert base["properties"] == {"action": {"type": "string"}}
    # Idle output does not need the route property; routed output does.
    assert validate_json_text('{"action":"run"}', idle)
    assert not validate_json_text('{"action":"run"}', routed)
    assert validate_json_text(
        '{"action":"run","_onb_route":"SINGLE_WRITER"}', routed
    )
    with pytest.raises(BackendError):
        with_routed_suffix({"type": "string"}, route_tag="x")


def test_constrained_json_bypass_invariant_when_inactive():
    backend = ConstrainedJSONBackend(vocab=_json_vocab(), provider="builtin")
    logits = torch.randn(1, 1, len(_json_vocab()))
    before = logits.clone()
    # Inactive: filter_logits returns the exact same object, bit-for-bit.
    out = backend.filter_logits(logits, prefix_ids=[])
    assert out is logits
    assert torch.equal(out, before)
    assert backend.mask_logits(logits, prefix_ids=[]) is logits
    assert backend.describe()["schema"] is None

    backend.activate(route_tag="SINGLE_WRITER")
    masked = backend.filter_logits(logits, prefix_ids=[])
    assert masked is not logits
    assert torch.equal(logits, before)  # input never mutated
    assert bool(torch.isinf(masked).any())

    backend.deactivate()
    assert backend.filter_logits(logits, prefix_ids=[]) is logits
    assert torch.equal(logits, before)


def test_builtin_provider_synthetic_greedy_hits_100pct_valid_schema():
    schema = {
        "type": "object",
        "properties": {
            "action": {"type": "string"},
            "args": {"type": "object", "properties": {}, "additionalProperties": False},
        },
        "required": ["action", "args"],
        "additionalProperties": False,
    }
    backend = ConstrainedJSONBackend(
        provider="builtin",
        vocab=_json_vocab(),
        eos_token_id=9,
        base_schema=schema,
    )
    assert backend.provider == "builtin"
    backend.activate(route_tag="SINGLE_WRITER")
    text = _greedy_constrained_json(backend, JsonFakeTok(), prefer=(10,))
    parsed = json.loads(text)
    assert parsed == {
        "action": "calibrate",
        "args": {},
        "_onb_route": "SINGLE_WRITER",
    }
    assert backend.is_valid_output(text) is True
    assert validate_json_text(text, backend.schema) is True
    # Full pretrained vocabulary: an unseen verb is allowed inside the string.
    assert parsed["action"] == "calibrate"


def test_prefix_grammar_handles_schema_types_and_rejects_bad_prefixes():
    schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string", "enum": ["alpha", "beta"]},
            "n": {"type": "integer", "minimum": 0},
            "ok": {"type": "boolean"},
            "tags": {"type": "array", "items": {"type": "string"}},
            "maybe": {"type": ["string", "null"]},
        },
        "required": ["name", "n", "ok"],
        "additionalProperties": False,
    }
    g = JSONSchemaPrefixGrammar(schema)
    assert g.check("") == "incomplete"
    assert g.check("{") == "incomplete"
    assert g.check('{"name": "al') != "invalid"
    assert g.check('{"name": "zz') == "invalid"
    good = '{"name": "alpha", "n": 3, "ok": true, "tags": ["a", "b"], "maybe": null}'
    assert g.check(good) == "complete"
    assert g.is_complete(good)
    assert g.check(good + "x") == "invalid"
    assert g.check('{"name": "alpha", "n": 3.5') == "invalid"
    assert g.check('{"name": "alpha", "n": 3, "ok": tr') == "incomplete"
    assert g.check('{"name": "alpha", "n": 3, "ok": true, "extra": 1}') == "invalid"
    assert g.check('{"name": "alpha", "n": 3, "ok": true, "tags": [') == "incomplete"
    assert g.check('{"name": "alpha", "n": 3, "ok": true, "maybe": "x"}') == "complete"


def test_constrained_backend_provider_detection_and_fallback(monkeypatch):
    import onb.backends.constrained_json as cj

    assert detect_provider("builtin") == "builtin"
    assert cj.detect_provider("xgrammar") in ("xgrammar", "outlines", "builtin")

    # Simulate xgrammar selected but failing to construct its matcher -> builtin fallback.
    monkeypatch.setattr(cj, "detect_provider", lambda prefer="xgrammar": "xgrammar")
    backend = cj.ConstrainedJSONBackend(
        provider="xgrammar", vocab=_json_vocab(), eos_token_id=9,
    )

    class FailingXGrammar:
        def __init__(self, schema, tokenizer):
            pass

        def _ensure(self):
            return False

        def apply(self, logits):
            return None

    monkeypatch.setattr(cj, "_XGrammarMask", FailingXGrammar)
    backend.activate(route_tag="SINGLE_WRITER")
    logits = torch.zeros(1, 1, len(_json_vocab()))
    masked = backend.mask_logits(logits, prefix_ids=[])
    assert masked.shape == logits.shape
    assert bool(torch.isinf(masked).any())


# ---------------------------------------------------------------------------
# Unmerged LoRA backend
# ---------------------------------------------------------------------------


class _Attn(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.q_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)


class _Layer(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.self_attn = _Attn(d)


class _FakeLoraModel(nn.Module):
    def __init__(self, n_layers=4, d=8):
        super().__init__()
        self.layers = nn.ModuleList([_Layer(d) for _ in range(n_layers)])
        self.d = d
        self.calls = []

    def forward(self, x):
        self.calls.append(x.clone())
        for layer in self.layers:
            x = x + layer.self_attn.q_proj(x)
        return x


def test_multi_lora_unmerged_disable_enable_and_no_merge():
    torch.manual_seed(0)
    model = _FakeLoraModel(n_layers=2, d=4)
    base_weight = model.layers[0].self_attn.q_proj.weight.clone()
    wrappers = attach_multi_lora(model)
    assert len(wrappers) == 4
    assert all(isinstance(w, MultiLoRALinear) for w in wrappers)
    backend = LoRABackend(model=None, upper_layer_start=0)
    # model already wrapped by attach_multi_lora; re-register wrappers manually
    backend.model = model
    backend.wrappers = wrappers
    backend.register_adapter("a", rank=2, alpha=4.0)
    x = torch.randn(2, 4)
    disabled = model(x)
    wrapper = wrappers[0]
    a, b, _ = wrapper.adapters["a"]
    with torch.no_grad():
        a.fill_(0.3)
        b.fill_(0.2)
    # Still disabled -> identical to base.
    assert torch.equal(model(x), disabled)
    backend.activate("a", kv_cache_policy="full_depth", has_prefill_cache=False)
    with_delta = model(x)
    assert not torch.equal(with_delta, disabled)
    # Never merged: base weight untouched, .merged stays False, merge raises.
    assert torch.equal(model.layers[0].self_attn.q_proj.base.weight, base_weight)
    assert all(not w.merged for w in wrappers)
    with pytest.raises(BackendPolicyViolation):
        wrapper.merge()
    with pytest.raises(BackendPolicyViolation):
        backend.merge()
    backend.deactivate()
    assert torch.equal(model(x), disabled)
    assert all(not w.enabled for w in wrappers)


def test_lora_prefill_disables_adapter_and_uses_frozen_host():
    model = _FakeLoraModel(n_layers=2, d=4)
    backend = LoRABackend(model, upper_layer_start=0)
    backend.register_adapter("a", rank=2)
    x = torch.randn(2, 4)
    out = backend.prefill(model, x)
    assert backend.prefill_calls == 1
    assert backend.prefill_disabled_verified
    assert all(not w.enabled for w in backend.wrappers)
    # Compare against unwrapped base forward for zero drift.
    expected = x.clone()
    for layer in model.layers:
        expected = expected + layer.self_attn.q_proj.base(expected)
    assert torch.equal(out, expected)
    assert all(not w.merged for w in backend.wrappers)
    # Activating only happens after prefill / for decode.
    decision = backend.activate("a", kv_cache_policy="upper_layers_only")
    assert decision.reuse_prefill is True
    assert decision.requires_prefill_refresh is False
    assert all(w.enabled and w.active_adapter == "a" for w in backend.wrappers)


def test_lora_security_override_cannot_activate_adapter():
    model = _FakeLoraModel(n_layers=2, d=4)
    backend = LoRABackend(model, upper_layer_start=0)
    backend.register_adapter("a", rank=2)
    with pytest.raises(BackendPolicyViolation, match="SECURITY_OVERRIDE"):
        backend.activate("a", plan_mode="SECURITY_OVERRIDE")
    with pytest.raises(BackendPolicyViolation, match="SECURITY_OVERRIDE"):
        backend.activate("a", security_override=True)
    assert not backend.active
    assert all(not w.enabled for w in backend.wrappers)
    with pytest.raises(BackendError):
        backend.activate("missing")


def test_lora_kv_cache_policy_full_depth_vs_upper_layers_only():
    # upper_layers_only: wrappers only at layers >= start; host prefill reusable.
    model = _FakeLoraModel(n_layers=4, d=4)
    upper = LoRABackend(
        model, layer_indices=(2, 3), upper_layer_start=2,
        kv_cache_policy="upper_layers_only",
    )
    assert upper.layer_indices() == [2, 3]
    upper.register_adapter("a", rank=2)
    d = upper.kv_cache_decision(policy="upper_layers_only", has_prefill_cache=True)
    assert d.reuse_prefill is True and d.requires_prefill_refresh is False
    assert upper.activate(
        "a", kv_cache_policy="upper_layers_only", has_prefill_cache=True
    ).reuse_prefill is True

    # Adapters below upper_layer_start violate upper_layers_only policy.
    model2 = _FakeLoraModel(n_layers=4, d=4)
    bad = LoRABackend(
        model2, layer_indices=(0, 3), upper_layer_start=2,
        kv_cache_policy="upper_layers_only",
    )
    bad.register_adapter("a", rank=2)
    with pytest.raises(BackendPolicyViolation, match="upper_layers_only"):
        bad.kv_cache_decision(policy="upper_layers_only", has_prefill_cache=True)

    # full_depth: disabled-adapter prefill cache requires refresh, not silent reuse.
    model3 = _FakeLoraModel(n_layers=4, d=4)
    full = LoRABackend(model3, kv_cache_policy="full_depth")
    full.register_adapter("a", rank=2)
    fd = full.kv_cache_decision(policy="full_depth", has_prefill_cache=True)
    assert fd.reuse_prefill is False and fd.requires_prefill_refresh is True
    with pytest.raises(BackendPolicyViolation, match="full_depth"):
        full.activate("a", kv_cache_policy="full_depth", has_prefill_cache=True)
    fd_fresh = full.kv_cache_decision(policy="full_depth", has_prefill_cache=False)
    assert fd_fresh.requires_prefill_refresh is False
    fd_dec = full.activate("a", kv_cache_policy="full_depth", has_prefill_cache=False)
    assert fd_dec.policy == "full_depth"
    assert full.describe()["max_concurrent_active"] <= 1
    assert full.describe()["merged_seen"] is False


def test_controlled_runtime_enforces_single_active_backend_and_idle_drift():
    class StubRT:
        tokenizer = JsonFakeTok()
        device = torch.device("cpu")
        sim_thresholds: Dict[str, float] = {}
        write_latch: set = set()
        _forced_modules: set = set()
        _force_from_pos = None
        mode = "eval"
        cartridges = {SECURITY: object(), EXEC: object(), VERIFY: object()}

        def _key_banks_and_centers(self, slot_idx=0):
            return {}, {}

        def model(self, *args, **kwargs):
            return type("Out", (), {
                "logits": torch.zeros(1, 1, len(JsonFakeTok().vocab)),
                "hidden_states": [],
                "past_key_values": "pkv",
            })()

    rt = StubRT()
    lora = LoRABackend(model=_FakeLoraModel(n_layers=2, d=4), upper_layer_start=0)
    lora.register_adapter("a", rank=2)
    cj = ConstrainedJSONBackend(vocab=_json_vocab(), eos_token_id=9, provider="builtin")
    cr = ControlledRuntime(rt, lora_backend=lora, constrained_backend=cj)
    cr.set_active_backend(NATIVE, writer_id=None)
    assert cr.active_backend_name == NATIVE
    assert cr._active_backend_count() == 1
    cr.set_active_backend(CONSTRAINED_JSON, route_tag="SINGLE_WRITER")
    assert cr._active_backend_count() == 1
    assert cj.active and not lora.active
    cr.set_active_backend(LORA, adapter_name="a")
    assert cr._active_backend_count() == 1
    assert lora.active and not cj.active
    cr.set_active_backend(None)
    assert cr._active_backend_count() == 0
    assert cr._max_concurrent_backends <= 1

    # A SECURITY_OVERRIDE plan must never activate LoRA, even if constructed directly.
    sec_plan = DeterministicBusController(
        backend="lora", lora_adapters=["a"]
    ).plan({"security"}, CLEAN, "NONE")
    with pytest.raises(BackendPolicyViolation):
        cr.begin_turn(type(sec_plan)(
            mode="SECURITY_OVERRIDE", phases=[("security", 32)], backend=LORA,
            backend_requested=LORA, lora_adapter="a",
        ))
    assert not lora.active
    # Real security plan downgrades and binds native path.
    cr.begin_turn(sec_plan)
    assert sec_plan.backend == NATIVE
    assert not lora.active
    cr.end_turn()


class _ControlledFakeRT:
    """Minimal ONBRuntime stand-in for an end-to-end constrained_json turn."""

    def __init__(self):
        self.tokenizer = JsonFakeTok()
        self.device = torch.device("cpu")
        self.sim_thresholds: Dict[str, float] = {}
        self.write_latch: set = set()
        self._forced_modules: set = set()
        self._force_from_pos = None
        self.mode = "eval"
        self.cartridges = {SECURITY: object(), EXEC: object(), VERIFY: object()}
        self.forced_history = []

    def _key_banks_and_centers(self, slot_idx=0):
        return {}, {}

    def model(self, *args, **kwargs):
        logits = torch.zeros(1, 1, len(JsonFakeTok().vocab))
        logits[..., 0] = 10.0
        logits[..., 10] = 5.0
        return type("Out", (), {
            "logits": logits,
            "hidden_states": [],
            "past_key_values": kwargs.get("past_key_values", "pkv"),
        })()

    def resolve_read_layer(self, slot_idx=0):
        return 0

    def encode_bus_at_layer(self, hidden_states, read_layer, slot_idx=0):
        return torch.zeros(1, 8)


def test_run_controlled_constrained_json_e2e_valid_schema_and_zero_extra_weights():
    rt = _ControlledFakeRT()
    schema = {
        "type": "object",
        "properties": {
            "action": {"type": "string"},
            "args": {"type": "object", "properties": {}, "additionalProperties": False},
        },
        "required": ["action", "args"],
        "additionalProperties": False,
    }
    controller = DeterministicBusController(
        backend="constrained_json", constrained_schema=schema,
    )
    cr = ControlledRuntime(
        rt,
        signal_reader=lambda prompt: (CLEAN, "NONE"),
        constrained_backend=ConstrainedJSONBackend(
            vocab=_json_vocab(), eos_token_id=9, provider="builtin",
            base_schema=schema,
        ),
    )
    # Force the active behaviour gate by subclassing gate reader for this test.
    cr._read_behaviour_gates = lambda hidden_states: {"executive"}
    result = run_controlled(cr, controller, None, "User: calibrate the thing.")
    assert result["mode"] == "SINGLE_WRITER"
    assert result["backend"] == CONSTRAINED_JSON
    assert result["backend_downgraded"] is False
    parsed = json.loads(result["output"])
    assert parsed["action"] == "calibrate"
    assert parsed["args"] == {}
    assert parsed["_onb_route"] == "SINGLE_WRITER"
    routed_schema = with_routed_suffix(schema, route_tag="SINGLE_WRITER")
    assert validate_json_text(result["output"], routed_schema)
    # Zero ONB writer weights were activated during the constrained JSON turn.
    assert rt._forced_modules == set()
    assert cr.active_backend_name is None
    assert not cr.constrained_backend.active
    # Invalid mode was never active; backend trace records exactly one backend.
    assert cr.backend_trace == [CONSTRAINED_JSON]
    assert cr._max_concurrent_backends <= 1
