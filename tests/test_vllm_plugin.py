"""CPU contract suite for the out-of-tree vLLM V1 plugin (``onb.vllm_plugin``).

The local suite uses tiny dummy models and simulated vLLM V1 persistent-batch
updates so every contract is checked at $0.00 GPU spend.  Live vLLM tests at
the bottom auto-skip only when the optional ``vllm`` package or CUDA GPU is
absent (e.g. the core CPU CI environment).
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import sys
import tomllib
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import pytest
import torch
import torch.nn as nn
import yaml
from safetensors.torch import save_file

from onb.abi import validate_trace_record
from onb.backends import BackendPolicyViolation
from onb.backends.constrained_json import (
    order_preserving_schema_hash,
    order_preserving_schema_text,
)
from onb.blackboard import SQLiteGovernor
from onb.cartridge_yaml import dump_cartridge_yaml, validate_cartridge_yaml
from onb.fork import ForkContractError, build_fork_descriptor
from onb.grounding import GroundedBatch, GroundingResult
from onb.permissions import (
    ManifestSignatureError,
    generate_keypair,
    sign_manifest_dict,
)
from onb.scaffold import scaffold_bundle
from onb.tool import SymbolicTool, ToolOutcome
from onb.trace import TRACE_SCHEMA_V2, TraceRecorder
from onb.vllm_plugin import (
    BatchUpdateBuilder,
    FakeModelConfig,
    FakeSamplingParams,
    FakeTokenizer,
    FakeVllmConfig,
    LoRAResolutionError,
    MoveDirectionality,
    ONBGateway,
    ONBLogitsProcessor,
    ONBLoRAResolver,
    ONBModelPlugin,
    ONBModelWrapper,
    ONBDecodeRow,
    register_onb_models,
)
from onb.vllm_plugin.model_plugin import ONBStepBuffers, ONBForkHook

REPO_ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# Shared tiny-model / schema / vocabulary fixtures
# ---------------------------------------------------------------------------

LETTERS = list("abcdefghijklmnopqrstuvwxyz")
JSON_CHARS = ["<eos>", "{", "}", '"', ":", ",", "0", "1", "2"] + LETTERS
TOKEN_TO_ID = {tok: idx for idx, tok in enumerate(JSON_CHARS)}
TOKENIZER = FakeTokenizer(vocab=TOKEN_TO_ID, eos_token_id=0)

SCHEMA_LORA = {
    "type": "object",
    "properties": {
        "op": {"type": "string", "enum": ["eq", "neq"]},
        "a": {"type": "string", "enum": ["red", "blue"]},
        "b": {"type": "string", "enum": ["dog", "cat"]},
        "k": {"type": "integer", "minimum": 1, "maximum": 2},
    },
    "required": ["op", "a", "b", "k"],
    "additionalProperties": False,
}

SCHEMA_TEMPLATE = {
    "type": "object",
    "properties": {
        "op": {"type": "string", "enum": ["eq", "neq"]},
        "a": {"type": "string", "enum": {"$onb_slot": "entities_a"}},
        "b": {"type": "string", "enum": {"$onb_slot": "entities_b"}},
        "k": {"type": "integer", "minimum": 1, "maximum": 2},
    },
    "required": ["op", "a", "b", "k"],
    "additionalProperties": False,
}

ENTITY_SLOTS = {"entities_a": ["red", "blue"], "entities_b": ["dog", "cat"]}

SCHEMA_NMOD = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["run"]},
        "value": {"type": "integer", "minimum": 1, "maximum": 2},
    },
    "required": ["action", "value"],
    "additionalProperties": False,
}


def _processor(*, provider: Optional[str] = None) -> ONBLogitsProcessor:
    cfg = FakeVllmConfig(FakeModelConfig(eos_token_id=0, tokenizer=TOKENIZER))
    return ONBLogitsProcessor(
        cfg,
        torch.device("cpu"),
        False,
        tokenizer=TOKENIZER,
        eos_token_id=0,
        provider=provider,
    )


def _advance(proc: ONBLogitsProcessor, slot: int, token_ids: Sequence[int]) -> None:
    state = proc.state_at(slot)
    assert state is not None
    if not isinstance(state.output_ids, list):
        state.output_ids = list(state.output_ids or [])
    state.output_ids.extend(int(t) for t in token_ids)


def _allowed_strings(row: torch.Tensor) -> list[str]:
    ids = torch.isfinite(row).nonzero().flatten().tolist()
    return [JSON_CHARS[int(i)] for i in ids]


class _Attn(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)


class _Layer(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.self_attn = _Attn(d)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.self_attn.q_proj(h) + 0.1 * self.self_attn.v_proj(h)


class _TinyModel(nn.Module):
    def __init__(self, n_layers: int = 6, d: int = 4) -> None:
        super().__init__()
        self.config = type(
            "Cfg", (), {"num_hidden_layers": n_layers, "hidden_size": d}
        )()
        self.layers = nn.ModuleList([_Layer(d) for _ in range(n_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in self.layers:
            h = layer(h)
        return h


def _tiny_model_with_lora(n_layers: int = 6, d: int = 4):
    torch.manual_seed(7)
    model = _TinyModel(n_layers=n_layers, d=d)
    fork = build_fork_descriptor(
        num_layers=n_layers,
        sensor_features=("hidden_L1_L3_avg",),
    )
    from onb.backends import LoRABackend

    lora = LoRABackend(
        model=model,
        suffixes=("q_proj", "v_proj"),
        layer_indices=tuple(range(fork.modulator_start_layer, n_layers)),
        upper_layer_start=fork.modulator_start_layer,
        kv_cache_policy="upper_layers_only",
    )
    lora.register_adapter("logic_lora", rank=2, alpha=4.0)
    with torch.no_grad():
        for wrapper in lora.wrappers:
            a, b, _ = wrapper.adapters["logic_lora"]
            a.normal_(0.2)
            b.normal_(0.2)
    lora.deactivate()
    stock = copy.deepcopy(model)
    wrapper = ONBModelWrapper(
        model,
        fork=fork,
        sensor_features=("hidden_L1_L3_avg",),
        modulator=lora,
        max_tokens=32,
        hidden_size=d,
    )
    return model, stock, lora, fork, wrapper


# ---------------------------------------------------------------------------
# Signed ONB LoRA cartridge fixture
# ---------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _build_signed_lora_bundle(
    root: Path,
    *,
    bundle_id: str = "plugin_demo",
    num_layers: int = 8,
    read_layer: int = 2,
    adapter_layers: Sequence[int] = (3, 4, 5, 6, 7),
    sensor_feature: Optional[str] = "hidden_L1_L2_avg",
    base_model: str = "Qwen/Qwen2.5-1.5B-Instruct",
    legacy_v1_prefill_safe: bool = False,
    prefill_disabled: bool = True,
):
    pem, pub = generate_keypair()
    key_path = root.parent / f"{bundle_id}.pem"
    key_path.write_bytes(pem)
    scaffold_bundle(
        root,
        bundle_id=bundle_id,
        host_model=base_model,
        d_model=16,
        num_layers=num_layers,
        read_layer=read_layer,
    )
    adapter_dir = root / "adapters" / "plugin_lora"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    adapter_config = {
        "peft_type": "LORA",
        "base_model_name_or_path": base_model,
        "r": 2,
        "lora_alpha": 4.0,
        "target_modules": ["q_proj", "v_proj"],
        "layers_to_transform": [int(v) for v in adapter_layers],
        "layers_pattern": "layers",
        "inference_mode": True,
    }
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps(adapter_config, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    save_file(
        {
            "base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight": torch.zeros(2, 4),
            "base_model.model.model.layers.3.self_attn.q_proj.lora_B.weight": torch.zeros(4, 2),
        },
        str(adapter_dir / "adapter_model.safetensors"),
    )
    adapter_files = {
        "adapter_config.json": _sha256(adapter_dir / "adapter_config.json"),
        "adapter_model.safetensors": _sha256(adapter_dir / "adapter_model.safetensors"),
    }
    lora_meta = {
        "enabled_on_fire": True,
        "adapter_name": "plugin_lora",
        "path": "adapters/plugin_lora",
        "files": adapter_files,
        "peft_format": True,
        "merged": False,
        "prefill_disabled": bool(prefill_disabled),
        "kv_cache_policy": "upper_layers_only",
        "upper_layer_start": int(min(adapter_layers)),
        "layer_indices": [int(v) for v in adapter_layers],
        "rank": 2,
        "alpha": 4.0,
        "target_modules": ["q_proj", "v_proj"],
    }
    if legacy_v1_prefill_safe:
        lora_meta["legacy_v1_overlap"] = True
        lora_meta["legacy_v1_prefill_safe"] = True
    manifest_path = root / "writers" / "main_writer" / "manifest.json"
    writer_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    writer_manifest["unmerged_lora"] = lora_meta
    manifest_path.write_text(
        json.dumps(writer_manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    bundle_manifest_path = root / "bundle_manifest.json"
    bundle_manifest = json.loads(bundle_manifest_path.read_text(encoding="utf-8"))
    bundle_manifest["sensors"] = {
        f"{bundle_id}_intent": {
            "path": f"sensors/{bundle_id}_intent.pt",
            "kind": "prefill_sensor",
            **({"feature": sensor_feature} if sensor_feature else {}),
            "read_layer": int(read_layer),
        }
    }
    bundle_manifest["execution_backend"] = {"unmerged_lora": lora_meta}
    bundle_manifest_path.write_text(
        json.dumps(bundle_manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    raw = yaml.safe_load((root / "cartridge.yaml").read_text(encoding="utf-8"))
    adapter_rel_files = [
        "adapters/plugin_lora/adapter_config.json",
        "adapters/plugin_lora/adapter_model.safetensors",
    ]
    for rel in adapter_rel_files:
        if rel not in raw["required_files"]:
            raw["required_files"].append(rel)
    # Recompute all declared checksums (including modified manifests).
    for rel in list(raw["required_files"]):
        path = root / rel
        if not path.is_file():
            raise AssertionError(f"fixture missing {rel}")
        raw["checksums"][rel] = _sha256(path)
    raw["writers"]["main_writer"]["files"]["manifest.json"] = _sha256(manifest_path)
    raw["checksums"]["writers/main_writer/manifest.json"] = _sha256(manifest_path)
    spec = validate_cartridge_yaml(raw)
    signed = sign_manifest_dict(spec.to_dict(), pem, key_id="pytest-onb-plugin")
    validated = validate_cartridge_yaml(signed)
    (root / "cartridge.yaml").write_text(
        dump_cartridge_yaml(validated), encoding="utf-8"
    )
    return root, key_path, pub, adapter_dir


# ---------------------------------------------------------------------------
# 1. IDLE zero-drift in mixed batch (+ frozen-trunk / LoRA-off prefill)
# ---------------------------------------------------------------------------


def test_idle_zero_drift_mixed_batch_and_frozen_prefill():
    proc = _processor()
    builder = BatchUpdateBuilder(batch_size=3)
    builder.add(0, FakeSamplingParams(extra_args={}))
    builder.add(
        1,
        FakeSamplingParams(
            extra_args={
                "onb_cartridge": "logic_lora",
                "onb_schema_template": SCHEMA_TEMPLATE,
                "onb_entity_slots": ENTITY_SLOTS,
            }
        ),
    )
    builder.add(
        2,
        FakeSamplingParams(extra_args={"onb_override_action": "SECURITY_OVERRIDE"}),
    )
    proc.update_state(builder.build(3))
    torch.manual_seed(11)
    stock = torch.randn(3, len(JSON_CHARS))
    out = proc.apply(stock.clone())
    idle_diff = float((out[0] - stock[0]).abs().max().item())
    assert idle_diff == 0.0
    assert torch.equal(out[0], stock[0])
    # Only the IDLE row is untouched; active and override differ.
    assert not torch.equal(out[1], stock[1])
    assert not torch.equal(out[2], stock[2])

    # All-idle batch returns the exact input tensor object.
    idle_proc = _processor()
    idle_builder = BatchUpdateBuilder(batch_size=2)
    idle_builder.add(0, FakeSamplingParams(extra_args={}))
    idle_builder.add(1, FakeSamplingParams(extra_args={}))
    idle_proc.update_state(idle_builder.build(2))
    stock2 = torch.randn(2, len(JSON_CHARS))
    out2 = idle_proc.apply(stock2)
    assert out2 is stock2
    assert float((out2 - stock2).abs().max().item()) == 0.0

    # Model wrapper: prefill LoRA-OFF + mixed decode leaves IDLE/OVERRIDE exact.
    model, stock_model, lora, fork, wrapper = _tiny_model_with_lora()
    assert fork.schema == "onb.fork.v2"
    assert fork.L_fork == 3 and fork.sensor_taps == (1, 3)
    assert all(w.layer_idx > fork.L_fork for w in lora.wrappers)
    assert set(wrapper.hook.attached_layers) <= set(fork.shared_kv_layers)
    assert wrapper.buffers.cuda_graph_safe is True
    x = torch.randn(4, 4)
    stock_prefill = stock_model(x)
    prefill = wrapper.prefill(x)
    assert float((prefill - stock_prefill).abs().max().item()) == 0.0
    assert wrapper.prefill_lora_off_verified is True
    assert all(not w.enabled for w in lora.wrappers)
    # Static buffers were filled without modifying layer outputs.
    assert wrapper.buffers.filled[1] == 4 and wrapper.buffers.filled[3] == 4
    features = wrapper.sensor_features_vector()
    assert features["hidden_L1_L3_avg"].shape == (4,)
    assert "L1" in features and "L3" in features

    x2 = torch.randn(3, 4)
    stock_decode = stock_model(x2)
    plans = [
        ONBDecodeRow("idle", "IDLE_PASSTHROUGH"),
        ONBDecodeRow("active", "PHASE_SCHEDULE", "logic_lora"),
        ONBDecodeRow("override", "SECURITY_OVERRIDE"),
    ]
    mixed = wrapper.decode_mixed(x2, plans)
    assert float((mixed[0] - stock_decode[0]).abs().max().item()) == 0.0
    assert float((mixed[2] - stock_decode[2]).abs().max().item()) == 0.0
    assert float((mixed[1] - stock_decode[1]).abs().max().item()) > 0.0
    assert wrapper.last_decode_report["override_rows"] == [2]
    assert wrapper.last_decode_report["modulated_rows"] == [1]
    assert all(not w.enabled for w in lora.wrappers)

    # Arbitration at the step boundary: IDLE -> IDLE, fired -> active,
    # explicit override -> SECURITY_OVERRIDE.
    assert wrapper.arbitrate_sensors({"intent": {"fired": False, "score": 0.1}})["mode"] == "IDLE_PASSTHROUGH"
    assert wrapper.arbitrate_sensors({"intent": {"fired": True, "score": 0.9}})["mode"] == "PHASE_SCHEDULE"
    override_plan = wrapper.arbitrate_sensors(
        {"intent": {"fired": True, "score": 0.9}},
        override_action="SECURITY_OVERRIDE",
    )
    assert override_plan["mode"] == "SECURITY_OVERRIDE"
    assert override_plan["skip_layers_above_fork"] is True


# ---------------------------------------------------------------------------
# 2. SECURITY_OVERRIDE immediate EOS / zero content / skip modulation
# ---------------------------------------------------------------------------


def test_security_override_forces_eos_at_step_zero_and_skips_modulation():
    proc = _processor()
    override_params = FakeSamplingParams(
        extra_args={
            "onb_override_action": "SECURITY_OVERRIDE",
            "onb_cartridge": "logic_lora",
            "onb_schema_template": SCHEMA_LORA,
        }
    )
    builder = BatchUpdateBuilder(batch_size=2)
    builder.add(0, FakeSamplingParams(extra_args={}))
    builder.add(1, override_params)
    proc.update_state(builder.build(2))
    logits = torch.randn(2, len(JSON_CHARS))
    out = proc.apply(logits.clone())
    # Override row has only EOS finite; all content tokens are -inf.
    eos = proc.eos_token_ids[0]
    finite = torch.isfinite(out[1]).nonzero().flatten().tolist()
    assert finite == [eos]
    assert torch.argmax(out[1]).item() == eos
    # Simulate vLLM appending the sampled token at decode step 0.
    sampled = int(torch.argmax(out[1]).item())
    _advance(proc, 1, [sampled])
    summary = proc.row_states()[1]
    assert summary["mode"] == "SECURITY_OVERRIDE"
    assert summary["generated_tokens"] == 1
    assert summary["content_tokens_emitted"] == 0
    assert summary["override_forced_steps"] == 1
    assert summary["modulation_active"] is False
    # Calling apply again still forces EOS only.
    out_again = proc.apply(logits.clone())
    assert torch.isfinite(out_again[1]).nonzero().flatten().tolist() == [eos]

    # Model wrapper never activates > L_fork modulation for override rows.
    model, stock_model, lora, fork, wrapper = _tiny_model_with_lora()
    x = torch.randn(2, 4)
    wrapper.prefill(x)
    plan = wrapper.arbitrate_sensors(
        {"intent": {"fired": True, "score": 0.99}},
        override_action="SECURITY_OVERRIDE",
        request_id="blocked",
    )
    decisions = wrapper.begin_decode([plan])
    assert decisions[0]["mode"] == "SECURITY_OVERRIDE"
    assert decisions[0]["skipped"] is True
    assert decisions[0]["skip_layers_above_fork"] is True
    assert decisions[0]["modulation_active"] is False
    assert wrapper.modulator_active_rows == []
    assert wrapper._modulator_is_disabled() is True
    assert all(not w.enabled for w in lora.wrappers)
    # ComposeBackend-style activation under override is still forbidden.
    with pytest.raises(BackendPolicyViolation):
        lora.activate("logic_lora", security_override=True)
    # Mixed decode: override row uses frozen trunk output (unmodulated).
    x3 = torch.randn(2, 4)
    stock = stock_model(x3)
    decoded = wrapper.decode_mixed(
        x3,
        [
            ONBDecodeRow("blocked", "SECURITY_OVERRIDE"),
            ONBDecodeRow("idle", "IDLE_PASSTHROUGH"),
        ],
    )
    assert float((decoded[0] - stock[0]).abs().max().item()) == 0.0
    assert float((decoded[1] - stock[1]).abs().max().item()) == 0.0
    assert wrapper.skipped_override_rows == ["blocked"]


# ---------------------------------------------------------------------------
# 3. LoRA[>L_fork] + sort_keys=False XGrammar property order/entity enums
# ---------------------------------------------------------------------------


def test_lora_above_l_fork_xgrammar_property_order_and_entity_enums(tmp_path):
    pytest.importorskip("xgrammar")
    proc = _processor(provider="xgrammar")
    builder = BatchUpdateBuilder(batch_size=1)
    builder.add(
        0,
        FakeSamplingParams(
            extra_args={
                "onb_cartridge": "logic_lora",
                "onb_schema_template": SCHEMA_TEMPLATE,
                "onb_entity_slots": ENTITY_SLOTS,
            }
        ),
    )
    proc.update_state(builder.build(1))
    state = proc.state_at(0)
    assert state is not None and state.schema is not None
    assert list(state.schema["properties"].keys()) == ["op", "a", "b", "k"]
    text = order_preserving_schema_text(state.schema)
    assert text.index('"op"') < text.index('"a"') < text.index('"b"') < text.index('"k"')
    assert state.schema_hash == order_preserving_schema_hash(state.schema)
    assert state.schema["properties"]["a"]["enum"] == ["red", "blue"]
    assert state.schema["properties"]["b"]["enum"] == ["dog", "cat"]
    summary = proc.row_states()[0]
    assert summary["property_order_preserved"] is True
    assert summary["schema_contract"] == "onb.schema.v2"
    assert summary["modulation_active"] is True
    assert summary["grammar"]["provider"] == "xgrammar"

    logits = torch.zeros(1, len(JSON_CHARS))
    # First token must open the object.
    masked = proc.apply(logits.clone())
    assert _allowed_strings(masked[0]) == ["{"]
    _advance(proc, 0, [TOKEN_TO_ID["{"]])
    masked = proc.apply(logits.clone())
    assert _allowed_strings(masked[0]) == ['"']
    _advance(proc, 0, [TOKEN_TO_ID['"']])
    # sort_keys=False: next key must start with `o` (`op`), never `a`.
    masked = proc.apply(logits.clone())
    allowed = _allowed_strings(masked[0])
    assert "o" in allowed
    assert "a" not in allowed
    # Advance to `{"op":"eq","a":"` and check entity enum for `a`.
    prefix_tokens = ['o', 'p', '"', ':', '"', 'e', 'q', '"', ',', '"', 'a', '"', ':', '"']
    for tok in prefix_tokens:
        tid = TOKEN_TO_ID[tok]
        masked = proc.apply(logits.clone())
        assert tok in _allowed_strings(masked[0]), (tok, _allowed_strings(masked[0]))
        _advance(proc, 0, [tid])
    masked = proc.apply(logits.clone())
    allowed = _allowed_strings(masked[0])
    assert "r" in allowed and "b" in allowed  # red / blue
    assert "d" not in allowed and "c" not in allowed  # dog / cat belong to `b`
    # Finish `red`, then check entity enum for `b`.
    for tok in ["r", "e", "d", '"', ",", '"', "b", '"', ":", '"']:
        tid = TOKEN_TO_ID[tok]
        masked = proc.apply(logits.clone())
        assert tok in _allowed_strings(masked[0]), (tok, _allowed_strings(masked[0]))
        _advance(proc, 0, [tid])
    masked = proc.apply(logits.clone())
    allowed = _allowed_strings(masked[0])
    assert "d" in allowed and "c" in allowed  # dog / cat
    assert "r" not in allowed and "b" not in allowed  # red/blue belong to `a`
    # Complete the remaining canonical JSON and verify EOS is then allowed.
    for tok in ["d", "o", "g", '"', ",", '"', "k", '"', ":", "1", "}"]:
        tid = TOKEN_TO_ID[tok]
        masked = proc.apply(logits.clone())
        assert tok in _allowed_strings(masked[0]), (tok, _allowed_strings(masked[0]))
        _advance(proc, 0, [tid])
    masked = proc.apply(logits.clone())
    assert "<eos>" in _allowed_strings(masked[0])

    # Resolver: signed LoRA[> L_fork] cartridge resolves and validates scope.
    root, _, _, adapter_dir = _build_signed_lora_bundle(tmp_path / "bundle_ok")
    resolver = ONBLoRAResolver()
    request = resolver.resolve_lora_sync("Qwen/Qwen2.5-1.5B-Instruct", str(root))
    assert request is not None
    resolved = resolver.last_resolved
    assert resolved is not None
    assert resolved.adapter_name == "plugin_lora"
    assert resolved.lora_path == str(adapter_dir.resolve())
    assert getattr(request, "lora_path", resolved.lora_path) == str(
        adapter_dir.resolve()
    )
    assert resolved.layer_indices == (3, 4, 5, 6, 7)
    assert resolved.fork is not None and resolved.fork.L_fork == 2
    assert resolved.fork.sensor_taps == (1, 2)
    assert resolved.fork.modulator_start_layer == 3
    assert resolved.merged is False and resolved.prefill_disabled is True
    assert resolved.verification["valid"] is True
    assert resolved.verification["signed"] is True
    assert resolved.checksums_verified is True
    # Base-model mismatch fails closed.
    with pytest.raises(LoRAResolutionError):
        resolver.resolve_lora_sync("Other/Model", str(root))
    # Invalid <= L_fork overlap is rejected unless explicitly legacy prefill-safe.
    bad_root, _, _, _ = _build_signed_lora_bundle(
        tmp_path / "bundle_overlap",
        bundle_id="overlap_demo",
        read_layer=3,
        adapter_layers=(3, 4, 5, 6, 7),
        sensor_feature="hidden_L3",
    )
    with pytest.raises(ForkContractError):
        ONBLoRAResolver().resolve_lora_sync("Qwen/Qwen2.5-1.5B-Instruct", str(bad_root))
    # Constructor flag cannot bypass prefill_disabled=false fail-closed check.
    bad_prefill_root, _, _, _ = _build_signed_lora_bundle(
        tmp_path / "bundle_prefill_on",
        bundle_id="prefill_demo",
        read_layer=3,
        adapter_layers=(3, 4, 5, 6, 7),
        sensor_feature="hidden_L3",
        prefill_disabled=False,
    )
    with pytest.raises(LoRAResolutionError):
        ONBLoRAResolver(legacy_v1_overlap=True).resolve_lora_sync(
            "Qwen/Qwen2.5-1.5B-Instruct", str(bad_prefill_root)
        )
    # Explicit legacy v1 prefill-safe metadata + flag resolves.
    legacy_root, _, _, _ = _build_signed_lora_bundle(
        tmp_path / "bundle_legacy",
        bundle_id="legacy_demo",
        read_layer=2,
        adapter_layers=(2, 3, 4, 5, 6, 7),
        sensor_feature="hidden_L1_L2_avg",
        legacy_v1_prefill_safe=True,
    )
    legacy_resolver = ONBLoRAResolver()
    legacy_resolver.resolve_lora_sync(
        "Qwen/Qwen2.5-1.5B-Instruct", str(legacy_root)
    )
    legacy_resolved = legacy_resolver.last_resolved
    assert legacy_resolved is not None
    assert legacy_resolved.legacy_v1_overlap is True
    assert legacy_resolved.fork.legacy_v1_overlap is True
    assert legacy_resolved.fork.overlap_layers == (2,)


# ---------------------------------------------------------------------------
# 4. Continuous-batch scheduler reordering (update_state operations)
# ---------------------------------------------------------------------------


def test_update_state_continuous_batch_reordering_zero_leakage():
    proc = _processor(provider="xgrammar")
    nmod_params = FakeSamplingParams(
        extra_args={
            "onb_cartridge": "/models/logic.nmod",
            "onb_schema_template": SCHEMA_NMOD,
        }
    )
    lora_params = FakeSamplingParams(
        extra_args={
            "onb_cartridge": "logic_lora",
            "onb_schema_template": SCHEMA_TEMPLATE,
            "onb_entity_slots": ENTITY_SLOTS,
        }
    )
    override_params = FakeSamplingParams(
        extra_args={"onb_override_action": "SECURITY_OVERRIDE"}
    )
    idle_params = FakeSamplingParams(extra_args={})
    builder = BatchUpdateBuilder(batch_size=4)
    builder.add(0, idle_params)
    builder.add(1, nmod_params)
    builder.add(2, lora_params)
    builder.add(3, override_params)
    proc.update_state(builder.build(4))
    assert [r["mode"] for r in proc.row_states()] == [
        "IDLE",
        "ACTIVE",
        "ACTIVE",
        "SECURITY_OVERRIDE",
    ]
    hashes_initial = [r["schema_hash"] for r in proc.row_states()]
    assert hashes_initial[1] != hashes_initial[2]

    logits = torch.zeros(4, len(JSON_CHARS))
    out = proc.apply(logits.clone())
    # Distinct masks: nmod starts `action` -> 'a'; LoRA schema starts `op` -> 'o'.
    assert _allowed_strings(out[1]) == ["{"]
    assert _allowed_strings(out[2]) == ["{"]
    _advance(proc, 1, [TOKEN_TO_ID["{"]])
    _advance(proc, 2, [TOKEN_TO_ID["{"], TOKEN_TO_ID['"']])
    out = proc.apply(logits.clone())
    assert _allowed_strings(out[1]) == ['"']
    assert "o" in _allowed_strings(out[2]) and "a" not in _allowed_strings(out[2])
    _advance(proc, 1, [TOKEN_TO_ID['"']])
    out = proc.apply(logits.clone())
    assert _allowed_strings(out[1]) == ["a"]  # nmod `action`
    assert "o" in _allowed_strings(out[2]) and "a" not in _allowed_strings(out[2])

    # Phase 1: IDLE finishes and is replaced by a new nmod request at index 0;
    # rows 1 and 3 swap.  New request must not inherit old IDLE state; swapped
    # rows must carry their own grammar matchers and token history.
    b2 = BatchUpdateBuilder(batch_size=4)
    b2.add(0, nmod_params, prompt_token_ids=[5], output_token_ids=[])
    b2.move(1, 3, direction=MoveDirectionality.SWAP)
    proc.update_state(b2.build(4))
    modes = [r["mode"] for r in proc.row_states()]
    assert modes == ["ACTIVE", "SECURITY_OVERRIDE", "ACTIVE", "ACTIVE"]
    assert proc.state_at(0).schema_hash == hashes_initial[1]  # new nmod schema
    assert proc.state_at(2).schema_hash == hashes_initial[2]  # LoRA moved 2->2
    assert proc.row_states()[3]["schema_hash"] == hashes_initial[1]  # nmod moved 1->3
    out2 = proc.apply(logits.clone())
    # New index 0 nmod starts fresh at `{`.
    assert _allowed_strings(out2[0]) == ["{"]
    # Old override now at index 1 forces EOS only, not XGrammar.
    assert _allowed_strings(out2[1]) == ["<eos>"]
    # LoRA row preserved its accepted prefix and still enforces op-first.
    assert "o" in _allowed_strings(out2[2]) and "a" not in _allowed_strings(out2[2])
    # Old nmod row moved to index 3 preserved its accepted `{"` prefix and mask.
    assert _allowed_strings(out2[3]) == ["a"]

    # Phase 2: override (index 1) finishes; batch is condensed with a
    # unidirectional move 3->1 and swapped 0<->2.  No leakage between rows.
    b3 = BatchUpdateBuilder(batch_size=3)
    b3.remove(1)
    b3.move(3, 1, direction=MoveDirectionality.UNIDIRECTIONAL)
    b3.move(0, 2, direction=MoveDirectionality.SWAP)
    proc.update_state(b3.build(3))
    assert proc.batch_size == 3 and len(proc._rows) == 3
    modes = [r["mode"] for r in proc.row_states()]
    # start [E(nmod), OVERRIDE, LORA, NMOD] -> remove 1 -> condense 3->1 ->
    # [E, NMOD, LORA] -> swap 0<->2 -> [LORA, NMOD, E].
    assert modes == ["ACTIVE", "ACTIVE", "ACTIVE"]
    assert proc.state_at(0).schema_hash == hashes_initial[2]
    assert proc.state_at(1).schema_hash == hashes_initial[1]
    assert proc.state_at(2).schema_hash == hashes_initial[1]
    # Old override state is gone; no row forces EOS.
    out3 = proc.apply(logits.clone())
    assert "o" in _allowed_strings(out3[0]) and "a" not in _allowed_strings(out3[0])
    # NMOD at index1 preserved its `{"` -> `a`; replacement E at index2 is fresh `{`.
    assert _allowed_strings(out3[1]) == ["a"]
    assert _allowed_strings(out3[2]) == ["{"]
    # Advance LoRA state after update_state(None) via live output list reference.
    _advance(proc, 0, [TOKEN_TO_ID["o"], TOKEN_TO_ID["p"], TOKEN_TO_ID['"']])
    proc.update_state(None)
    out4 = proc.apply(logits.clone())
    assert _allowed_strings(out4[0]) == [":"]

    # Phase 3: add a new OVERRIDE row at index 3 extending the batch.
    b4 = BatchUpdateBuilder(batch_size=4)
    b4.add(3, override_params, prompt_token_ids=[1], output_token_ids=[])
    proc.update_state(b4.build(4))
    assert proc.batch_size == 4
    assert proc.row_states()[3]["mode"] == "SECURITY_OVERRIDE"
    out5 = proc.apply(torch.zeros(4, len(JSON_CHARS)))
    assert _allowed_strings(out5[3]) == ["<eos>"]
    assert _allowed_strings(out5[1]) == ["a"]
    assert proc.row_states()[0]["grammar"]["accepted_tokens"] >= 5
    # No state object is shared across slots.
    states = [proc.state_at(i) for i in range(4)]
    assert len({id(s) for s in states}) == 4


# ---------------------------------------------------------------------------
# 5. onb.trace.v2 spans, SQLite rollback, Ed25519 tamper rejection
# ---------------------------------------------------------------------------


class _FakeAsyncEngine:
    """Minimal AsyncLLM-style client: generate(prompt, sp, request_id)."""

    def __init__(self, replies: Sequence[str]) -> None:
        self.replies = list(replies)
        self.calls: list[dict[str, Any]] = []

    async def generate(self, prompt, sampling_params=None, request_id=None):
        self.calls.append(
            {
                "prompt": prompt,
                "sampling_params": sampling_params,
                "request_id": request_id,
            }
        )
        reply = self.replies[(len(self.calls) - 1) % len(self.replies)]

        class _Out:
            def __init__(self, text: str) -> None:
                self.text = text

        class _Req:
            def __init__(self, text: str) -> None:
                self.outputs = [_Out(text)]

        yield _Req(reply)


class _ScatterGrounding:
    schema = "onb.grounding.v1"
    pass_through = False
    is_noop = False

    def __init__(self) -> None:
        self.scatter_calls = 0
        self.gate_calls = 0

    def scatter_and_extract(self, raw_input: Any) -> GroundedBatch:
        self.scatter_calls += 1
        text = str(raw_input)
        prompts = [f"{text}\nclue 1", f"{text}\nclue 2"]
        return GroundedBatch(
            raw_input=raw_input,
            micro_tasks=tuple({"prompt": p, "clue": i} for i, p in enumerate(prompts)),
            symbols=("red",),
            metadata={"prompts": prompts},
        )

    def sanity_gate(self, decoded_outputs, raw_input, grounded_batch) -> GroundingResult:
        self.gate_calls += 1
        if isinstance(decoded_outputs, list) and len(decoded_outputs) == 2:
            return GroundingResult(
                ok=True,
                metadata={"decoded_count": len(decoded_outputs)},
            )
        return GroundingResult(
            ok=False,
            errors=(),
            metadata={"decoded_count": 0},
        )


class _EchoSolver(SymbolicTool):
    name = "echo_solver"

    def __init__(self, *, ok: bool = True) -> None:
        self.ok = ok
        self.calls: list[Any] = []

    def invoke(self, payload, *, context: Optional[Mapping[str, Any]] = None) -> ToolOutcome:
        self.calls.append(payload)
        if self.ok:
            return ToolOutcome(
                status="unique_sat",
                facts_json={"solution": {"red": 1}},
                diagnostics={"calls": len(self.calls)},
            )
        return ToolOutcome(
            status="unsat",
            blame_ids=("clue:2",),
            facts_json={"solution": {"red": 2}},
            diagnostics={"reason": "contradiction"},
        )


def test_trace_v2_gateway_rollback_and_ed25519_tamper_rejection(tmp_path):
    trace_path = tmp_path / "trace_v2.jsonl"
    trace = TraceRecorder(path=trace_path, schema=TRACE_SCHEMA_V2)
    engine = _FakeAsyncEngine(['{"clue": 1}', '{"clue": 2}'])
    grounding = _ScatterGrounding()
    tool = _EchoSolver(ok=True)
    governor = SQLiteGovernor(":memory:", max_hops=4, dedup=True, rollback_on_regress=True)
    fork = build_fork_descriptor(
        num_layers=28, sensor_features=("hidden_L12_L20_avg",)
    )
    gateway = ONBGateway(
        engine,
        grounding=grounding,
        tool=tool,
        governor=governor,
        trace=trace,
        fork=fork,
        max_hops=4,
    )
    result = asyncio.run(
        gateway.run_grounded(
            "ZebraLogic clue input",
            job_id="job_trace",
            turn_id="turn-v2",
            cartridge="logic_lora",
            schema_template=SCHEMA_LORA,
            entity_slots=ENTITY_SLOTS,
            sampling_params=FakeSamplingParams(extra_args={}),
        )
    )
    assert result.ok is True
    assert result.texts == ['{"clue": 1}', '{"clue": 2}']
    assert result.grounded is not None and len(result.grounded.micro_tasks) == 2
    assert grounding.scatter_calls == 1 and grounding.gate_calls == 1
    assert len(engine.calls) == 2  # AsyncLLM per-request batched scatter [M]
    assert result.tool_outcome is not None and result.tool_outcome.ok
    assert result.commit is not None and result.commit.committed is True
    assert result.attempt is not None and result.attempt.accepted is True
    assert result.turn_record is not None
    assert set(["grounding", "constraint", "modulator", "fork", "tool"]).issubset(
        result.spans.keys()
    )
    assert result.turn_record["route"]["mode"] == "PHASE_SCHEDULE"
    assert result.turn_record["backend_selected"] == "constrained_json"
    assert result.turn_record["security_override"] is False
    # Every emitted trace record validates against onb.trace.v2 JSON schema.
    assert trace_path.is_file()
    loaded = [
        json.loads(line)
        for line in trace_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert loaded
    for row in loaded:
        check = validate_trace_record(row)
        assert check["valid"] is True and check["v2"] is True
    span_names = {
        span["name"] for row in loaded if row.get("event") == "span" for span in [row["span"]]
    }
    assert {"grounding", "constraint", "modulator", "fork", "tool"}.issubset(span_names)

    # Non-destructive rollback on failed tool keeps committed facts/revision.
    bad_tool = _EchoSolver(ok=False)
    result_fail = asyncio.run(
        gateway.run_grounded(
            "another clue input",
            job_id="job_trace",  # same job: previous commit must survive
            turn_id="turn-v2-fail",
            tool=bad_tool,
            cartridge="logic_lora",
            schema_template=SCHEMA_LORA,
            sampling_params=FakeSamplingParams(extra_args={}),
        )
    )
    assert result_fail.ok is False
    assert result_fail.rollback is not None
    assert result_fail.rollback.facts == {"solution": {"red": 1}}
    assert governor.current_facts("job_trace") == {"solution": {"red": 1}}
    assert governor.current_revision("job_trace") == 1
    assert "rollback" in result_fail.spans
    for row in result_fail.trace_records:
        assert validate_trace_record(row)["valid"] is True

    # Override turn is traced with security_override=true and zero content path.
    result_override = asyncio.run(
        gateway.run_grounded(
            "blocked input",
            job_id="job_override",
            turn_id="turn-override",
            override_action="SECURITY_OVERRIDE",
        )
    )
    assert result_override.security_override is True
    assert result_override.turn_record["security_override"] is True
    assert result_override.turn_record["route"]["mode"] == "SECURITY_OVERRIDE"
    assert validate_trace_record(result_override.turn_record)["valid"] is True

    # Ed25519 resolver tamper rejection: valid -> tampered, unsigned, file
    # checksum mismatch, and non-ONB path fallback (returns None).
    root, _, pub, _ = _build_signed_lora_bundle(tmp_path / "signed_bundle")
    resolver = ONBLoRAResolver(trusted_public_keys=[pub])
    ok = resolver.resolve_lora_sync("Qwen/Qwen2.5-1.5B-Instruct", str(root))
    assert ok is not None
    assert resolver.last_resolved is not None
    assert resolver.last_resolved.verification["valid"] is True
    async_result = asyncio.run(
        resolver.resolve_lora("Qwen/Qwen2.5-1.5B-Instruct", f"onb:{root}")
    )
    assert async_result is not None
    assert resolver.resolve_lora_sync(
        "Qwen/Qwen2.5-1.5B-Instruct", str(tmp_path / "not_an_onb_dir")
    ) is None

    # 1) Tampered manifest payload breaks payload_sha256/signature.
    tampered = tmp_path / "tampered_bundle"
    import shutil

    shutil.copytree(root, tampered)
    raw = yaml.safe_load((tampered / "cartridge.yaml").read_text(encoding="utf-8"))
    raw["summary"] = "tampered summary"
    (tampered / "cartridge.yaml").write_text(
        yaml.safe_dump(raw, sort_keys=False), encoding="utf-8"
    )
    with pytest.raises(ManifestSignatureError):
        ONBLoRAResolver().resolve_lora_sync(
            "Qwen/Qwen2.5-1.5B-Instruct", str(tampered)
        )

    # 2) Unsigned manifest rejected fail-closed.
    unsigned = tmp_path / "unsigned_bundle"
    shutil.copytree(root, unsigned)
    raw_u = yaml.safe_load((unsigned / "cartridge.yaml").read_text(encoding="utf-8"))
    raw_u.pop("signature", None)
    (unsigned / "cartridge.yaml").write_text(
        yaml.safe_dump(raw_u, sort_keys=False), encoding="utf-8"
    )
    with pytest.raises(ManifestSignatureError):
        ONBLoRAResolver().resolve_lora_sync(
            "Qwen/Qwen2.5-1.5B-Instruct", str(unsigned)
        )

    # 3) Untrusted key rejected when trusted key set is configured.
    other_pem, other_pub = generate_keypair()
    assert other_pub != pub
    with pytest.raises(ManifestSignatureError):
        ONBLoRAResolver(trusted_public_keys=[other_pub]).resolve_lora_sync(
            "Qwen/Qwen2.5-1.5B-Instruct", str(root)
        )

    # 4) Tampered adapter file fails declared checksum verification even though
    # the manifest signature itself remains valid.
    bad_file = tmp_path / "bad_file_bundle"
    shutil.copytree(root, bad_file)
    adapter_cfg = bad_file / "adapters" / "plugin_lora" / "adapter_config.json"
    adapter_cfg.write_text(
        adapter_cfg.read_text(encoding="utf-8") + " ", encoding="utf-8"
    )
    with pytest.raises(LoRAResolutionError):
        ONBLoRAResolver().resolve_lora_sync(
            "Qwen/Qwen2.5-1.5B-Instruct", str(bad_file)
        )


# ---------------------------------------------------------------------------
# Packaging / optional dependency checks + live vLLM tests (auto-skip)
# ---------------------------------------------------------------------------


def test_pyproject_entry_points_and_optional_vllm_dependency():
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    extras = data["project"]["optional-dependencies"]
    assert "vllm" in extras
    assert any(dep.startswith("vllm") for dep in extras["vllm"])
    # Core dependencies must not pull in vllm/xgrammar/cryptography.
    core_deps = " ".join(data["project"]["dependencies"]).lower()
    for heavy in ("vllm", "xgrammar", "outlines", "cryptography"):
        assert heavy not in core_deps
    eps = data["project"]["entry-points"]
    assert eps["vllm.general_plugins"]["onb"].endswith(
        "onb.vllm_plugin.model_plugin:register_onb_models"
    )
    assert eps["vllm.logits_processors"]["onb"].endswith(
        "onb.vllm_plugin.logits_processor:ONBLogitsProcessor"
    )
    # Official vLLM registers LoRA resolvers via general_plugins, not a
    # non-standard vllm.lora.resolver entry-point group.
    assert "vllm.lora.resolver" not in eps
    # Plugin registration is re-entrant/idempotent with a fake registry.
    calls: list[tuple[str, str]] = []

    class _FakeRegistry:
        def get_supported_archs(self):
            return [arch for arch, _ in calls]

        def register_model(self, arch, class_path):
            calls.append((arch, class_path))

    plugin = ONBModelPlugin(registry=_FakeRegistry(), register_lora_resolver=False)
    first = plugin.register()
    second = plugin.register()
    assert first["model_arch"] == "ONBForCausalLM"
    assert first["newly_registered"] is True
    assert second["newly_registered"] is False
    assert calls == [("ONBForCausalLM", "onb.vllm_plugin.model_plugin:ONBForCausalLM")]
    assert register_onb_models()["schema"] == "onb.vllm.model_plugin.v1"
    # Core onb import + plugin modules work with vllm absent.
    import onb

    assert onb.__version__ == "1.1.0"
    if "vllm" not in sys.modules:
        # lazy plugin import must not force optional vllm import
        assert "onb.vllm_plugin" in sys.modules


def test_general_plugin_registers_model_and_lora_resolver(monkeypatch):
    """vllm.general_plugins registers both model and LoRAResolverRegistry."""
    import types

    model_calls: list[tuple[str, str]] = []

    class _FakeModelRegistry:
        def get_supported_archs(self):
            return [arch for arch, _ in model_calls]

        def register_model(self, arch, class_path):
            model_calls.append((arch, class_path))

    class _FakeLoraRegistry:
        def __init__(self) -> None:
            self.resolvers: dict[str, Any] = {}

        def register_resolver(self, name: str, resolver: Any) -> None:
            self.resolvers[name] = resolver

    fake_lora_registry = _FakeLoraRegistry()
    fake_vllm = types.ModuleType("vllm")
    fake_vllm.__path__ = []
    fake_lora = types.ModuleType("vllm.lora")
    fake_lora.__path__ = []
    fake_resolver_mod = types.ModuleType("vllm.lora.resolver")
    fake_resolver_mod.LoRAResolverRegistry = fake_lora_registry
    fake_vllm.lora = fake_lora
    fake_lora.resolver = fake_resolver_mod
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "vllm.lora", fake_lora)
    monkeypatch.setitem(sys.modules, "vllm.lora.resolver", fake_resolver_mod)
    monkeypatch.setenv("VLLM_ALLOW_RUNTIME_LORA_UPDATING", "True")

    plugin = ONBModelPlugin(registry=_FakeModelRegistry())
    info = plugin.register()
    assert info["model_arch"] == "ONBForCausalLM"
    assert info["lora_resolver_registered"] is True
    assert info["lora_resolver_name"] == "onb_lora_resolver"
    assert info["runtime_lora_updating_enabled"] is True
    assert model_calls == [("ONBForCausalLM", "onb.vllm_plugin.model_plugin:ONBForCausalLM")]
    resolver = fake_lora_registry.resolvers["onb_lora_resolver"]
    assert isinstance(resolver, ONBLoRAResolver)
    # Re-entrant call stays clean and keeps the resolver registered.
    info_again = register_onb_models(registry=_FakeModelRegistry())
    assert info_again["lora_resolver_registered"] is True
    assert isinstance(
        fake_lora_registry.resolvers["onb_lora_resolver"], ONBLoRAResolver
    )
    # Explicit injection works without importing vllm at all.
    injected = _FakeLoraRegistry()
    monkeypatch.setenv("VLLM_ALLOW_RUNTIME_LORA_UPDATING", "0")
    disabled = ONBModelPlugin(
        registry=_FakeModelRegistry(),
        lora_resolver_registry=injected,
    ).register()
    assert disabled["runtime_lora_updating_enabled"] is False
    assert disabled["lora_resolver_registered"] is True
    assert isinstance(injected.resolvers["onb_lora_resolver"], ONBLoRAResolver)
    # With the env explicitly disabled and no injected registry, skip cleanly.
    disabled_skip = ONBModelPlugin(registry=_FakeModelRegistry()).register()
    assert disabled_skip["lora_resolver_registered"] is False


def _require_live_vllm():
    vllm = pytest.importorskip("vllm")
    if not torch.cuda.is_available():
        pytest.skip("live vLLM GPU integration requires CUDA")
    return vllm


def test_live_vllm_plugin_entry_points_subclass_and_cpu_processor():
    vllm = _require_live_vllm()
    # Entry point class must subclass vLLM's LogitsProcessor when vllm is present.
    from onb.vllm_plugin.logits_processor import _VLLM_LogitsProcessorBase

    assert _VLLM_LogitsProcessorBase is not object
    assert issubclass(ONBLogitsProcessor, _VLLM_LogitsProcessorBase)
    # Verify the live vLLM SamplingParams accepts extra_args for custom args.
    sp = vllm.SamplingParams(max_tokens=4)
    assert hasattr(sp, "extra_args")
    # Live processor still enforces IDLE identity / override / schema contract.
    proc = _processor(provider="xgrammar")
    builder = BatchUpdateBuilder(batch_size=2)
    builder.add(0, FakeSamplingParams(extra_args={}))
    builder.add(
        1, FakeSamplingParams(extra_args={"onb_override_action": "SECURITY_OVERRIDE"})
    )
    proc.update_state(builder.build(2))
    logits = torch.randn(2, len(JSON_CHARS))
    out = proc.apply(logits.clone())
    assert float((out[0] - logits[0]).abs().max().item()) == 0.0
    assert torch.isfinite(out[1]).nonzero().flatten().tolist() == [0]


def test_live_vllm_mixed_batch_generate_smoke():
    vllm = _require_live_vllm()
    try:
        llm = vllm.LLM(
            model="Qwen/Qwen2.5-0.5B-Instruct",
            max_model_len=512,
            gpu_memory_utilization=0.55,
            enforce_eager=True,
            logits_processors=["onb.vllm_plugin.logits_processor:ONBLogitsProcessor"],
        )
    except Exception as exc:  # pragma: no cover - depends on GPU image/model cache
        pytest.skip(f"live Qwen2.5-0.5B vLLM smoke unavailable: {exc}")
    override = vllm.SamplingParams(
        max_tokens=4,
        temperature=0.0,
        extra_args={"onb_override_action": "SECURITY_OVERRIDE"},
    )
    idle = vllm.SamplingParams(max_tokens=4, temperature=0.0)
    outputs = llm.generate(["hello", "blocked"], [idle, override])
    assert len(outputs) == 2
    assert outputs[0].outputs[0].text
    # Override emits EOS immediately: zero content tokens.
    assert outputs[1].outputs[0].token_ids == ()
    assert outputs[1].outputs[0].text == ""


__all__ = []
