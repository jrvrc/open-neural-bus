"""Tests for the standardized 5-plane ONB contracts and v7.1 logic parity."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any, Dict, Mapping

import pytest
import torch
import torch.nn as nn

from onb.abi import (
    ABIValidationError,
    artifact_abi_summary,
    validate_trace_record,
)
from onb.backends import (
    BackendError,
    BackendPolicyViolation,
    ComposedBackend,
    ConstrainedJSONBackend,
    DecodeConstraint,
    DynamicXGrammar,
    DynamicXGrammarConstraint,
    LoRABackend,
    ModulatorHandle,
    NativeWriterBackend,
    SchemaTemplate,
    StaticXGrammar,
    StaticXGrammarConstraint,
    assert_property_order_preserved,
    decode_constraint_kind,
    modulator_handle_kind,
    order_preserving_schema_hash,
    order_preserving_schema_text,
)
from onb.blackboard import (
    CapabilityDenied,
    GovernorError,
    MaxHopsExceeded,
    SQLiteGovernor,
    verify_governor_capability,
)
from onb.fork import (
    FORK_SCHEMA,
    TAU_GRID,
    ForkContractError,
    ForkDescriptor,
    build_fork_descriptor,
    legacy_v1_fork_descriptor,
    resolve_tau_layers,
    sensor_taps_from_feature,
)
from onb.grounding import (
    ERROR_BOUNDS,
    ERROR_COVERAGE,
    ERROR_GROUNDING,
    GROUNDING_SCHEMA,
    GroundedBatch,
    GroundingContract,
    GroundingIssue,
    GroundingResult,
    PassThroughGrounding,
)
from onb.permissions import generate_keypair, sign_manifest_dict
from onb.sync import (
    SYNC_SCHEMA,
    SyncError,
    export_packet,
    export_signed_packet,
    import_packet,
    packet_from_json,
    packet_to_json,
    verify_packet,
)
from onb.tool import TOOL_SCHEMA, SymbolicTool, ToolOutcome
from onb.trace import (
    TRACE_SCHEMA,
    TRACE_SCHEMA_V2,
    TRACE_V2_SPANS,
    TraceRecorder,
    load_trace_records,
)
from onb.backends.constrained_json import SCHEMA_CONTRACT

from examples.logic_copilot.logic import ast_schema, translation
from examples.logic_copilot.logic.compiler import LogicSolverTool
from examples.logic_copilot.logic.controller import (
    LogicCopilotController,
    LogicSignals,
    _suspect_repair_cids,
)
from examples.logic_copilot.logic.grounding import LogicGrounding

REPO_ROOT = Path(__file__).resolve().parent.parent
BUNDLE = REPO_ROOT / "examples" / "logic_copilot"
FIXTURE = REPO_ROOT / "tests" / "fixtures" / "logic_copilot_v71_golden.json"

PROMPT = (
    "ZebraLogic puzzle with 3 positions numbered 1 to 3.\n"
    "There are 2 categories. Every category uses each of its 3 values exactly once:\n"
    "- Color: red, green, blue\n"
    "- Pet: dog, cat, fish\n"
    "Clues:\n"
    "[1] The red color is in the first house.\n"
    "[2] The dog pet is in the second house.\n"
    "[3] The blue color is in the third house.\n"
    "[4] The cat pet is in the first house.\n"
)
GOLD_NODES = [
    {"cid": 1, "op": "at_house_1_based", "a": "red", "k": 1},
    {"cid": 2, "op": "at_house_1_based", "a": "dog", "k": 2},
    {"cid": 3, "op": "at_house_1_based", "a": "blue", "k": 3},
    {"cid": 4, "op": "at_house_1_based", "a": "cat", "k": 1},
]


# ---------------------------------------------------------------------------
# README / architecture diagram
# ---------------------------------------------------------------------------


def test_architecture_diagram_and_readme_5plane_citations():
    svg = REPO_ROOT / "docs" / "onb-architecture.svg"
    png = REPO_ROOT / "docs" / "onb-architecture.png"
    assert svg.is_file() and png.is_file()
    assert "L_fork" in svg.read_text(encoding="utf-8")
    assert not (REPO_ROOT / "docs" / "arch2_lessons.svg").exists()
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "docs/onb-architecture.png" in readme
    for token in (
        "onb.fork.v2",
        "onb.grounding.v1",
        "onb.schema.v2",
        "onb.tool.v1",
        "onb.blackboard.v1",
        "onb.sync.v1",
        "onb.trace.v2",
        "hidden_L12_L20_avg",
        "0.000000%",
        "sort_keys=False",
        "Why not regex + Z3?",
        "Related Work & Prior Art",
        "arXiv:2406.04313",
        "arXiv:2609.33039",
        "arXiv:2602.04935",
        "arXiv:2504.12397",
        "arXiv:2411.15100",
        "arXiv:2601.04426",
        "arXiv:2502.01100",
        "arXiv:2305.12295",
        "arXiv:2502.15776",
        "arXiv:2611.03641",
        "arXiv:2507.01701",
        "doi:10.1145/3816713.3818808",
    ):
        assert token in readme, token


# ---------------------------------------------------------------------------
# onb.fork.v2
# ---------------------------------------------------------------------------


class _V4Attn(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.q_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)


class _V4Layer(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.self_attn = _V4Attn(d)


class _V4FakeModel(nn.Module):
    def __init__(self, n_layers: int = 28, d: int = 4):
        super().__init__()
        self.layers = nn.ModuleList([_V4Layer(d) for _ in range(n_layers)])
        self.d = d

    def forward(self, x):
        h = x
        for layer in self.layers:
            h = h + layer.self_attn.q_proj(h)
        return h


def test_fork_v2_descriptor_multilayer_tau_grid_and_inputs_embeds():
    assert sensor_taps_from_feature("hidden_L12_L20_avg") == (12, 20)
    assert sensor_taps_from_feature("hidden_L12_L20_concat") == (12, 20)
    assert sensor_taps_from_feature("hidden_L16") == (16,)
    assert sensor_taps_from_feature("bus_L16") == (16,)

    fork = build_fork_descriptor(
        num_layers=28,
        sensor_features=("hidden_L12_L20_avg",),
        canon_proj={"shape": [1536, 256]},
    )
    assert fork.schema == FORK_SCHEMA
    assert fork.sensor_taps == (12, 20)
    assert fork.L_fork == 20 and fork.sensor_max_layer == 20
    assert fork.shared_kv_layers == tuple(range(0, 21))
    assert fork.tau_grid == TAU_GRID
    assert fork.tau_layers == resolve_tau_layers(28)
    assert fork.modulator_start_layer == 21
    assert fork.adapter_start_layer == 21
    assert fork.supports_inputs_embeds is True
    assert fork.canon_proj == {"shape": [1536, 256]}
    desc = fork.to_dict()
    assert desc["schema"] == "onb.fork.v2"
    assert desc["L_fork"] == 20
    assert desc["sensor_taps"] == [12, 20]
    assert desc["tau_layers"] == [16, 20, 24, 26]
    assert desc["canon_proj"] == {"shape": [1536, 256]}
    assert desc["supports_inputs_embeds"] is True

    for n in (16, 24, 28, 32):
        resolved = resolve_tau_layers(n)
        assert resolved == tuple(min(n - 1, int(t * n)) for t in TAU_GRID)
        assert len(resolved) == 4
        assert all(0 <= v < n for v in resolved)
        assert list(resolved) == sorted(resolved)

    emb = torch.zeros(2, 5, 4)
    mask = torch.ones(2, 5, dtype=torch.long)
    kwargs = fork.model_inputs(inputs_embeds=emb, attention_mask=mask, use_cache=True)
    assert kwargs["inputs_embeds"] is emb
    assert kwargs["attention_mask"] is mask
    assert kwargs["use_cache"] is True
    assert "input_ids" not in kwargs
    ids = torch.tensor([[1, 2, 3]])
    assert fork.model_inputs(input_ids=ids)["input_ids"] is ids
    with pytest.raises(ForkContractError):
        fork.model_inputs()

    # Default invariant: modulator layers strictly > L_fork.
    with pytest.raises(ForkContractError):
        build_fork_descriptor(
            num_layers=28, sensor_taps=(12, 20), adapter_start_layer=17
        )
    good = build_fork_descriptor(
        num_layers=28, sensor_taps=(12, 20), adapter_start_layer=21
    )
    good.validate_modulator_layers([21, 22])
    with pytest.raises(ForkContractError):
        good.validate_modulator_layers([17, 21])


def test_fork_v2_legacy_v1_overlap_and_prefill_sensor_ordering():
    fork = legacy_v1_fork_descriptor(
        num_layers=28,
        adapter_start_layer=17,
        sensor_taps=(12, 20),
    )
    assert fork.L_fork == 20
    assert fork.adapter_start_layer == 17
    assert fork.legacy_v1_overlap is True
    assert fork.prefill_lora_off_required is True
    assert fork.overlap_layers == (17, 18, 19, 20)
    assert fork.to_dict()["legacy_v1_overlap"] is True

    with pytest.raises(ForkContractError):
        fork.validate_modulator_layers([17, 18, 27], prefill_lora_off_complete=False)
    with pytest.raises(ForkContractError):
        fork.validate_modulator_layers(
            [17, 18, 27],
            prefill_lora_off_complete=True,
            completed_sensor_taps=(12,),
        )
    fork.validate_modulator_layers(
        [17, 18, 27],
        prefill_lora_off_complete=True,
        completed_sensor_taps=(12, 20),
    )

    torch.manual_seed(0)
    model = _V4FakeModel(n_layers=28, d=4)
    lora = LoRABackend(
        model=model,
        suffixes=("q_proj", "v_proj"),
        layer_indices=tuple(range(17, 28)),
        upper_layer_start=17,
        kv_cache_policy="upper_layers_only",
    )
    lora.register_adapter("logic_lora", rank=2, alpha=4.0)
    with torch.no_grad():
        for wrapper in lora.wrappers:
            a, b, _ = wrapper.adapters["logic_lora"]
            a.normal_(0.1)
            b.normal_(0.1)

    class _Tok:
        eos_token_id = 0
        eos_token = "<eos>"
        pad_token_id = 0
        chat_template = ""

        def get_vocab(self):
            return {"<eos>": 0, **{f"t{i}": i for i in range(1, 32)}}

        def decode(self, ids, skip_special_tokens=False):
            return " ".join(str(i) for i in ids)

    cj = ConstrainedJSONBackend(provider="builtin", tokenizer=_Tok())
    composed = ComposedBackend(
        lora,
        cj,
        adapter_name="logic_lora",
        kv_cache_policy="upper_layers_only",
        fork=fork,
    )
    x = torch.randn(3, 4)
    base_out = model(x)

    # Decode modulation cannot activate before frozen prefill completes taps.
    composed.activate(route_tag="PHASE_SCHEDULE", schema=ast_schema.build_logic_ast_schema())
    with pytest.raises(ForkContractError):
        composed.begin_decode(has_prefill_cache=True)
    assert not composed.modulation_active
    assert all(not w.enabled for w in lora.wrappers)

    prefill_out = composed.prefill(model, x)
    assert torch.equal(prefill_out, base_out)
    assert lora.prefill_disabled_verified is True
    assert all(not w.enabled for w in lora.wrappers)
    desc = composed.describe()
    assert desc["prefill_complete"] is True
    assert desc["completed_sensor_taps"] == [12, 20]
    assert desc["fork"]["L_fork"] == 20
    assert desc["fork"]["legacy_v1_overlap"] is True

    decision = composed.begin_decode(has_prefill_cache=True)
    assert decision.reuse_prefill is True
    assert composed.modulation_active
    assert all(w.enabled and w.active_adapter == "logic_lora" for w in lora.wrappers)
    assert not torch.equal(model(x), base_out)
    composed.deactivate()
    after_out = model(x)
    assert float((after_out - base_out).abs().max().item()) == 0.0
    assert composed.describe()["merged_seen"] is False


# ---------------------------------------------------------------------------
# onb.grounding.v1
# ---------------------------------------------------------------------------


class _VlmBoundsGrounding:
    schema = GROUNDING_SCHEMA
    pass_through = False
    is_noop = False

    def __init__(self, width: int = 640, height: int = 480):
        self.width = width
        self.height = height

    def scatter_and_extract(self, raw_input: Any) -> GroundedBatch:
        return GroundedBatch(
            raw_input=raw_input,
            micro_tasks=({"task": "ground_box"},),
            symbols=("green_block",),
            metadata={"width": self.width, "height": self.height},
        )

    def sanity_gate(
        self,
        decoded_outputs: Any,
        raw_input: Any,
        grounded_batch: GroundedBatch,
    ) -> GroundingResult:
        boxes = (
            decoded_outputs.get("boxes", [])
            if isinstance(decoded_outputs, Mapping)
            else list(decoded_outputs or [])
        )
        errors = []
        for idx, box in enumerate(boxes):
            x1, y1, x2, y2 = [float(v) for v in box]
            if (
                x1 < 0 or y1 < 0 or x2 > self.width or y2 > self.height
                or x2 <= x1 or y2 <= y1
            ):
                errors.append(
                    GroundingIssue(
                        kind=ERROR_BOUNDS,
                        message="bbox outside image bounds",
                        blame_ids=(f"box:{idx}",),
                        details={"box": [x1, y1, x2, y2]},
                    )
                )
        return GroundingResult(ok=not errors, errors=tuple(errors))


def test_grounding_pass_through_logic_and_vlm_bounds():
    pass_through = PassThroughGrounding()
    assert isinstance(pass_through, GroundingContract)
    batch = pass_through.scatter_and_extract("hello")
    assert batch.metadata["pass_through"] is True
    assert batch.micro_tasks == ()
    result = pass_through.sanity_gate({"anything": 1}, "hello", batch)
    assert result.ok is True and result.errors == ()

    header = translation.parse_puzzle_header(PROMPT)
    logic = LogicGrounding()
    assert isinstance(logic, GroundingContract)
    grounded = logic.scatter_and_extract(header)
    assert len(grounded.micro_tasks) == 4
    assert grounded.micro_tasks[0]["cid"] == 1
    assert "red" in grounded.symbols
    assert grounded.metadata["header"] is header

    good = logic.sanity_gate({"constraints": GOLD_NODES}, header, grounded)
    assert good.ok is True
    assert good.errors == ()
    assert good.metadata["missing_cids"] == []
    assert good.metadata["duplicate_cids"] == []

    missing = logic.sanity_gate(
        {"constraints": [n for n in GOLD_NODES if n["cid"] != 2]},
        header,
        grounded,
    )
    assert not missing.ok
    assert ERROR_COVERAGE in missing.error_types
    assert "cid:2" in missing.blame_ids
    assert missing.metadata["missing_cids"] == [2]

    dup = logic.sanity_gate(
        {"constraints": GOLD_NODES + [dict(GOLD_NODES[0])]},
        header,
        grounded,
    )
    assert ERROR_COVERAGE in dup.error_types
    assert "cid:1" in dup.blame_ids

    bad_entity = [dict(n) for n in GOLD_NODES]
    bad_entity[0] = {"cid": 1, "op": "at_house_1_based", "a": "Zara", "k": 1}
    grounding_fail = logic.sanity_gate({"constraints": bad_entity}, header, grounded)
    assert ERROR_GROUNDING in grounding_fail.error_types
    assert "cid:1" in grounding_fail.blame_ids
    assert grounding_fail.metadata["ungrounded_cids"] == [1]

    bad_bounds = [dict(n) for n in GOLD_NODES]
    bad_bounds[0] = {"cid": 1, "op": "at_house_1_based", "a": "red", "k": 99}
    bounds_fail = logic.sanity_gate({"constraints": bad_bounds}, header, grounded)
    assert ERROR_BOUNDS in bounds_fail.error_types
    assert "cid:1" in bounds_fail.blame_ids

    vlm = _VlmBoundsGrounding()
    assert isinstance(vlm, GroundingContract)
    vlm_batch = vlm.scatter_and_extract("where is the green block?")
    ok = vlm.sanity_gate({"boxes": [[10, 10, 100, 120]]}, "x", vlm_batch)
    assert ok.ok is True
    bad = vlm.sanity_gate({"boxes": [[10, 10, 900, 120]]}, "x", vlm_batch)
    assert not bad.ok
    assert ERROR_BOUNDS in bad.error_types
    assert bad.blame_ids == ("box:0",)


# ---------------------------------------------------------------------------
# onb.schema.v2
# ---------------------------------------------------------------------------


def test_schema_template_property_order_invariant_and_cache_key():
    skeleton = {
        "type": "object",
        "additionalProperties": False,
        "required": ["op", "a", "b"],
        "properties": {
            "op": {"type": "string"},
            "a": {"$onb_slot": "entity"},
            "b": {"type": "string"},
        },
    }
    template = SchemaTemplate(skeleton, slots=("entity",), name="demo")
    assert template.schema_contract == SCHEMA_CONTRACT == "onb.schema.v2"
    assert template.property_order_invariant is True
    assert template.slots == ("entity",)
    bound = template.bind({"entity": {"type": "string", "enum": ["x", "y"]}})
    assert list(bound["properties"].keys()) == ["op", "a", "b"]
    assert bound["properties"]["a"] == {"type": "string", "enum": ["x", "y"]}
    with pytest.raises(BackendError):
        template.bind({})
    with pytest.raises(BackendError):
        SchemaTemplate(skeleton, slots=("unused",))

    # Property order changes the order-preserving cache key/hash.
    s1 = {"type": "object", "properties": {"op": {"type": "string"}, "a": {"type": "string"}}}
    s2 = {"type": "object", "properties": {"a": {"type": "string"}, "op": {"type": "string"}}}
    assert order_preserving_schema_hash(s1) != order_preserving_schema_hash(s2)
    assert '"op"' in order_preserving_schema_text(s1)
    assert order_preserving_schema_text(s1).index('"op"') < order_preserving_schema_text(s1).index('"a"')
    assert_property_order_preserved(s1, s1)
    with pytest.raises(BackendError):
        assert_property_order_preserved(s1, s2)

    # Logic translation schemas are produced through SchemaTemplate and keep
    # the trained property order ``op,a,...``.
    header = translation.parse_puzzle_header(PROMPT)
    per_clue = translation.build_single_clue_schema(header)
    assert per_clue == translation.build_single_clue_schema_template().bind({
        "variants": per_clue["$defs"]["constraint"]["anyOf"]
    })
    assert list(per_clue["$defs"]["constraint"]["anyOf"][0]["properties"].keys())[:2] == [
        "op", "a"
    ]
    compact = translation.build_translation_schema(header)
    assert compact == translation.build_translation_schema_template().bind({
        "expected": len(header.clues),
        "variants": compact["$defs"]["constraint"]["anyOf"],
    })
    assert list(compact["$defs"]["constraint"]["anyOf"][0]["properties"].keys())[:2] == [
        "cid", "op"
    ]

    class _Tok:
        eos_token_id = 0
        eos_token = "<eos>"

        def get_vocab(self):
            return {"{": 1, "}": 2}

        def decode(self, ids, skip_special_tokens=False):
            return " ".join(str(i) for i in ids)

    backend = ConstrainedJSONBackend(provider="builtin", tokenizer=_Tok(), base_schema=per_clue)
    info = backend.precompile(route_tag="PHASE_SCHEDULE", schema=per_clue)
    assert info["schema_contract"] == SCHEMA_CONTRACT
    assert info["property_order_preserved"] is True
    expected_hash = order_preserving_schema_hash(per_clue)
    assert info["order_preserving_schema_hash"] == expected_hash
    # Legacy v1 schema_hash field remains the sorted canonical hash for
    # backward compatibility; the order-preserving hash is the v2 cache key.
    import hashlib
    legacy_hash = hashlib.sha256(
        json.dumps(per_clue, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert info["schema_hash"] == legacy_hash
    assert backend.active is False


# ---------------------------------------------------------------------------
# Modulator × Constraint + direct-decode fast-path
# ---------------------------------------------------------------------------


def test_modulator_x_constraint_handles_and_direct_decode_fast_path():
    native = NativeWriterBackend(tau_taps=(16, 20, 24, 26))
    assert isinstance(native, ModulatorHandle)
    assert modulator_handle_kind(native) == "native_writer"
    assert native.scope == "full_depth"
    assert native.tau_taps == (16, 20, 24, 26)
    assert native.tau_interface()["num_taps"] == 4
    assert native.describe()["modulator_mode"] == "prefill_and_decode"

    model = _V4FakeModel(n_layers=8, d=4)
    lora = LoRABackend(
        model=model,
        suffixes=("q_proj", "v_proj"),
        layer_indices=(5, 6, 7),
        upper_layer_start=5,
        kv_cache_policy="upper_layers_only",
    )
    assert isinstance(lora, ModulatorHandle)
    assert modulator_handle_kind(lora) == "unmerged_lora"
    assert lora.scope == "upper_layers_only"
    assert lora.modulator_mode == "decode_only"
    assert "activated_lora" in lora.available_modulator_modes

    class _Tok:
        eos_token_id = 0
        eos_token = "<eos>"

        def get_vocab(self):
            return {"{": 1, "}": 2}

        def decode(self, ids, skip_special_tokens=False):
            return " ".join(str(i) for i in ids)

    cj = ConstrainedJSONBackend(provider="builtin", tokenizer=_Tok())
    schema = ast_schema.build_logic_ast_schema()
    static = StaticXGrammar(cj, schema=schema)
    dynamic = DynamicXGrammar(cj)
    assert isinstance(static, DecodeConstraint)
    assert isinstance(dynamic, DecodeConstraint)
    assert isinstance(StaticXGrammarConstraint, type)
    assert isinstance(DynamicXGrammarConstraint, type)
    assert static.constraint_kind == "static_xgrammar"
    assert dynamic.constraint_kind == "dynamic_xgrammar"
    assert decode_constraint_kind(static) == "static_xgrammar"
    assert decode_constraint_kind(dynamic) == "dynamic_xgrammar"
    assert decode_constraint_kind(cj) == "dynamic_xgrammar"
    assert decode_constraint_kind(None) == "none"
    assert static.describe()["schema_contract"] == "onb.schema.v2"

    assert ComposedBackend.should_direct_decode(tool=None, grounding=None) is True
    assert ComposedBackend.should_direct_decode(
        tool=None, grounding=PassThroughGrounding()
    ) is True
    assert ComposedBackend.should_direct_decode(tool=object(), grounding=None) is False
    assert ComposedBackend.should_direct_decode(
        tool=None, grounding=LogicGrounding()
    ) is False

    composed = ComposedBackend(
        lora,
        dynamic,
        adapter_name="logic_lora",
        name="unmerged_lora_x_xgrammar",
    )
    assert composed.modulator_handle is lora
    assert composed.decode_constraint is dynamic
    act = composed.activate(route_tag="PHASE_SCHEDULE", schema=schema)
    assert act["direct_decode_fast_path"] is True
    assert composed.direct_decode_fast_path is True
    desc = composed.describe()
    assert desc["modulator_handle"]["kind"] == "unmerged_lora"
    assert desc["modulator_handle"]["mode"] == "decode_only"
    assert desc["modulator_handle"]["scope"] == "upper_layers_only"
    assert desc["decode_constraint"]["kind"] == "dynamic_xgrammar"
    assert desc["direct_decode_fast_path"] is True
    composed.activate(route_tag="PHASE_SCHEDULE", schema=schema, tool=object())
    assert composed.direct_decode_fast_path is False
    composed.deactivate()


# ---------------------------------------------------------------------------
# onb.tool.v1
# ---------------------------------------------------------------------------


def test_logic_solver_tool_standardized_outcome():
    header = translation.parse_puzzle_header(PROMPT)
    ast, _ = translation.normalize_compact_ast({"constraints": GOLD_NODES}, header)
    tool = LogicSolverTool()
    assert isinstance(tool, SymbolicTool)
    outcome = tool.invoke(ast)
    assert isinstance(outcome, ToolOutcome)
    assert outcome.schema == TOOL_SCHEMA
    assert outcome.status == "unique_sat"
    assert outcome.ok is True
    assert outcome.blame_ids == ()
    assert len(outcome.facts_json["solution_table"]) == 3
    assert outcome.diagnostics["logic_result"]["status"] == "unique_sat"
    assert set(outcome.to_dict().keys()) == {
        "schema", "status", "blame_ids", "facts_json", "diagnostics"
    }

    bad = [dict(n) for n in GOLD_NODES]
    bad[0] = {"cid": 1, "op": "at_house_1_based", "a": "red", "k": 3}
    bad_ast, _ = translation.normalize_compact_ast({"constraints": bad}, header)
    unsat = tool.invoke(bad_ast)
    assert unsat.status == "unsat"
    assert unsat.ok is False
    assert unsat.blame_ids
    assert unsat.facts_json["unsat_core_clues"]


# ---------------------------------------------------------------------------
# onb.blackboard.v1 + onb.sync.v1
# ---------------------------------------------------------------------------


def test_blackboard_governor_tables_hops_dedup_suspect_filter_rollback():
    governor = SQLiteGovernor(":memory:", max_hops=2, dedup=True, rollback_on_regress=True)
    assert governor.table_names() == ("jobs", "attempts", "verified_facts")
    job = governor.begin_job(
        "job-1",
        kind="repair",
        max_hops=2,
        payload={"case": "demo"},
        suspect_filter=lambda cid: int(cid) in (1, 3),
    )
    assert job["job_id"] == "job-1" and job["max_hops"] == 2
    assert governor.filter_suspects([1, 2, 3], job_id="job-1") == [1, 3]
    assert governor.filter_suspects([1, 2, 3], predicate=lambda x: x > 1) == [2, 3]

    patch = [{"cid": 1, "op": "same_entity", "a": "red", "b": "dog"}]
    first = governor.record_attempt(
        "job-1", hop=1, patch=patch, scope="1", status="applied", accepted=True
    )
    assert first.duplicate is False and first.accepted is True
    duplicate = governor.record_attempt(
        "job-1", hop=1, patch=patch, scope="1", status="applied", accepted=True
    )
    assert duplicate.duplicate is True
    assert duplicate.accepted is False
    assert duplicate.status == "duplicate_rejected"
    assert governor.was_attempted("job-1", first.signature, scope="1") is True
    other_scope = governor.record_attempt(
        "job-1", hop=2, patch=patch, scope="3", status="applied", accepted=True
    )
    assert other_scope.duplicate is False
    with pytest.raises(MaxHopsExceeded):
        governor.record_attempt("job-1", hop=3, patch={"x": 1})
    with pytest.raises(GovernorError):
        governor.record_attempt("missing", hop=1, patch={})

    initial = governor.commit_facts("job-1", {"constraints": ["initial"], "status": "unsat"})
    assert initial.committed is True and initial.revision == 1
    assert governor.current_facts("job-1")["constraints"] == ["initial"]

    rejected = governor.commit_facts(
        "job-1",
        {"constraints": ["degraded"], "status": "unsat"},
        validator=lambda candidate, previous: False,
    )
    assert rejected.committed is False
    assert rejected.rolled_back is True
    assert rejected.revision == 1
    assert rejected.facts == {"constraints": ["initial"], "status": "unsat"}
    assert governor.current_facts("job-1") == {
        "constraints": ["initial"], "status": "unsat"
    }
    rolled = governor.rollback("job-1")
    assert rolled.revision == 1
    assert rolled.facts["constraints"] == ["initial"]

    committed = governor.commit_facts(
        "job-1",
        {"constraints": ["resolved"], "status": "unique_sat"},
        validator=lambda candidate, previous: candidate["status"] == "unique_sat",
    )
    assert committed.committed is True and committed.revision == 2
    assert governor.current_facts("job-1")["status"] == "unique_sat"
    attempts = governor.list_attempts("job-1")
    assert len(attempts) == 3  # duplicate still audited in the attempts table
    assert len(governor.verified_fact_revisions("job-1")) >= 2


def test_blackboard_ed25519_capability_checks():
    pem, pub = generate_keypair()
    cap = sign_manifest_dict(
        {
            "schema": "onb.capability.v1",
            "actions": ["blackboard.write", "blackboard.read"],
            "job_id": "cap-job",
        },
        pem,
        key_id="cap-test",
    )
    check = verify_governor_capability(
        cap, action="blackboard.write", trusted_public_keys=[pub]
    )
    assert check["valid"] is True
    assert check["actions"] == ["blackboard.write", "blackboard.read"]

    governor = SQLiteGovernor(
        ":memory:",
        capability=cap,
        trusted_public_keys=[pub],
    )
    assert governor.capability_verified is True
    governor.begin_job("cap-job", max_hops=1)
    governor.record_attempt("cap-job", hop=1, patch={"a": 1}, status="ok")
    governor.commit_facts("cap-job", {"x": 1})
    assert governor.current_facts("cap-job") == {"x": 1}

    tampered = copy.deepcopy(cap)
    tampered["actions"] = ["*"]
    with pytest.raises(CapabilityDenied):
        SQLiteGovernor(
            ":memory:", capability=tampered, trusted_public_keys=[pub]
        )
    with pytest.raises(CapabilityDenied):
        SQLiteGovernor(":memory:", require_capability=True)

    write_only = sign_manifest_dict(
        {"schema": "onb.capability.v1", "actions": ["blackboard.write"]},
        pem,
    )
    gov2 = SQLiteGovernor(":memory:", capability=write_only, trusted_public_keys=[pub])
    gov2.begin_job("j", max_hops=1)
    with pytest.raises(CapabilityDenied):
        gov2.current_facts("j")


def test_sync_v1_signed_packet_roundtrip_and_tamper_rejection():
    pem, pub = generate_keypair()
    source = SQLiteGovernor(":memory:", max_hops=2)
    source.begin_job("sync-job", kind="logic_repair", payload={"turn": "t1"})
    source.record_attempt(
        "sync-job", hop=1, patch={"cid": 1}, scope="1", status="unique_sat", accepted=True
    )
    source.commit_facts("sync-job", {"constraints": ["resolved"], "status": "unique_sat"})

    packet = export_packet(
        source,
        private_key=pem,
        key_id="sync-key",
        source="host-a",
        metadata={"transport": "zenoh"},
    )
    assert packet["schema"] == SYNC_SCHEMA
    assert "signature" in packet
    assert verify_packet(packet, trusted_public_keys=[pub])["valid"] is True
    text = packet_to_json(packet)
    assert packet_from_json(text)["schema"] == SYNC_SCHEMA

    target = SQLiteGovernor(":memory:", max_hops=2)
    result = import_packet(target, text, trusted_public_keys=[pub])
    assert result["schema"] == SYNC_SCHEMA
    assert result["imported"]["jobs"] == 1
    assert result["imported"]["attempts"] == 1
    assert result["imported"]["verified_facts"] >= 1
    assert target.get_job("sync-job")["kind"] == "logic_repair"
    assert len(target.list_attempts("sync-job")) == 1
    assert target.current_facts("sync-job")["status"] == "unique_sat"

    # Idempotent re-import does not duplicate rows.
    again = import_packet(target, packet, trusted_public_keys=[pub])
    assert again["imported"] == {"jobs": 0, "attempts": 0, "verified_facts": 0}

    tampered = copy.deepcopy(packet)
    tampered["jobs"][0]["status"] = "tampered"
    with pytest.raises(SyncError):
        import_packet(SQLiteGovernor(), tampered, trusted_public_keys=[pub])
    with pytest.raises(SyncError):
        verify_packet(tampered, trusted_public_keys=[pub])

    unsigned = export_packet(source)
    assert "signature" not in unsigned
    with pytest.raises(SyncError):
        import_packet(SQLiteGovernor(), unsigned, require_signature=True)
    imported_unsigned = import_packet(
        SQLiteGovernor(), unsigned, require_signature=False
    )
    assert imported_unsigned["imported"]["jobs"] == 1
    signed = export_signed_packet(source, pem, key_id="sync-key-2")
    with pytest.raises(SyncError):
        import_packet(
            SQLiteGovernor(),
            signed,
            trusted_public_keys=["0" * 64],
        )


# ---------------------------------------------------------------------------
# onb.trace.v2
# ---------------------------------------------------------------------------


def test_trace_v2_spans_validation_and_v1_compatibility(tmp_path):
    summary = artifact_abi_summary()
    assert summary["trace_schema"] == TRACE_SCHEMA == "onb.trace.v1"
    assert summary["trace_v2_schema"] == TRACE_SCHEMA_V2 == "onb.trace.v2"
    assert summary["trace_v2_spans"] == list(TRACE_V2_SPANS)

    path = tmp_path / "trace_v2.jsonl"
    rec = TraceRecorder(path=path, schema=TRACE_SCHEMA_V2)
    spans = {
        name: [{"status": "ok", "duration_ms": 1.25, "data": {"span": name}}]
        for name in TRACE_V2_SPANS
    }
    row = rec.record_turn(
        turn_id="v2-turn",
        prompt="hello",
        prompt_tokens=2,
        route={"level1": None, "level2": "logic_copilot", "mode": "PHASE_SCHEDULE"},
        backend_selected="constrained_json",
        payload="hello",
        spans=spans,
    )
    assert row["schema"] == TRACE_SCHEMA_V2
    assert set(row["spans"].keys()) == set(TRACE_V2_SPANS)
    assert validate_trace_record(row)["valid"] is True
    assert validate_trace_record(row)["v2"] is True
    with pytest.raises(ValueError):
        rec.record_turn(turn_id="bad", prompt="x", spans={"unknown": []})

    span_row = rec.emit_span(
        "tool",
        turn_id="v2-turn",
        status="ok",
        duration_ms=2.5,
        data={"tool": "logic_solver", "status": "unique_sat"},
    )
    assert span_row["event"] == "span"
    assert span_row["span"]["name"] == "tool"
    assert validate_trace_record(span_row)["valid"] is True
    with pytest.raises(ValueError):
        rec.emit_span("not_a_plane")

    loaded = load_trace_records(path)
    assert len(loaded) == 2
    assert loaded[0]["schema"] == TRACE_SCHEMA_V2

    # v1 remains the default and stays valid; spans require v2.
    v1 = TraceRecorder(path=tmp_path / "trace_v1.jsonl")
    v1_row = v1.record_turn(turn_id="v1", prompt="hello", payload="hello")
    assert v1_row["schema"] == TRACE_SCHEMA
    assert "spans" not in v1_row
    assert validate_trace_record(v1_row)["valid"] is True
    with pytest.raises(ValueError):
        v1.emit_span("tool")
    with pytest.raises(ABIValidationError):
        validate_trace_record({**v1_row, "schema": "onb.trace.v999"}, allow_legacy=True)


# ---------------------------------------------------------------------------
# Logic Copilot migration parity against golden v7.1 fixtures
# ---------------------------------------------------------------------------


def test_logic_copilot_v71_golden_fixture_parity_per_clue_and_repair():
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert fixture["schema"] == "onb.logic_copilot_v7_1_parity_fixture.v1"
    header = translation.parse_puzzle_header(fixture["prompt"])
    gold = fixture["gold_compact_constraints"]
    schema = translation.build_single_clue_schema(header)

    def per_clue_trans(prompt_text: str, schema_arg: Mapping[str, Any]) -> str:
        match = re.search(r"Clue \[(\d+)\]", str(prompt_text))
        assert match is not None
        cid = int(match.group(1))
        node = next(n for n in gold if int(n["cid"]) == cid)
        return json.dumps(
            {"constraints": [{k: v for k, v in node.items() if k != "cid"}]},
            separators=(",", ":"),
        )

    controller = LogicCopilotController(cartridge_root=BUNDLE, trace=TraceRecorder())
    oracle = controller.run(
        translation.build_single_clue_prompt(header, 1),
        LogicSignals(logic_intent_state="FIRE", logic_intent_score=0.99, sensor_fired=True),
        translator=per_clue_trans,
        puzzle_header=header,
        schema=schema,
        turn_id="fixture_per_clue",
        per_clue=True,
    )
    expected = fixture["per_clue_oracle"]
    assert oracle.status == expected["status"]
    assert oracle.initial_status == expected["initial_status"]
    assert oracle.repair_hops == expected["repair_hops"]
    assert oracle.translation_meta["final_compact_constraints"] == expected["final_compact_constraints"]
    assert controller.last_tool_outcome is not None
    assert controller.last_tool_outcome.status == "unique_sat"
    assert controller.last_grounding_result is not None
    assert controller.last_grounding_result.ok is True
    validate_trace_record(oracle.trace_record)

    # Compact unsat-repair golden case, plus blackboard job/attempt/facts checks.
    expected_repair = fixture["compact_unsat_repair"]
    bad = [dict(n) for n in gold]
    bad[0] = dict(expected_repair["initial_bad_cid_1"])
    repair_targets = []

    def repair_trans(prompt_text: str, schema_arg: Mapping[str, Any]) -> str:
        variants = schema_arg["$defs"]["constraint"]["anyOf"]
        allowed = sorted(variants[0]["properties"]["cid"]["enum"])
        repair_targets.append(allowed)
        patch = [dict(n) for n in gold if int(n["cid"]) in set(allowed)]
        return json.dumps({"constraints": patch}, separators=(",", ":"))

    controller2 = LogicCopilotController(cartridge_root=BUNDLE, trace=TraceRecorder())
    repaired = controller2.run(
        translation.build_translation_prompt(header),
        LogicSignals(logic_intent_state="FIRE", logic_intent_score=0.99, sensor_fired=True),
        translator=lambda _p, _s: {"constraints": bad},
        repair_translator=repair_trans,
        puzzle_header=header,
        schema=translation.build_translation_schema(header),
        turn_id="fixture_repair",
    )
    assert repaired.initial_status == expected_repair["initial_status"]
    assert repaired.status == expected_repair["status"]
    assert repaired.repair_hops == expected_repair["repair_hops"]
    assert repair_targets[0] == expected_repair["repair_target_cids"]
    assert [h["status"] for h in repaired.repair_history] == expected_repair[
        "repair_history_statuses"
    ]
    assert repaired.translation_meta["final_compact_constraints"] == expected_repair[
        "final_compact_constraints"
    ]
    job_id = controller2.blackboard.list_jobs()[0]["job_id"]
    attempts = controller2.blackboard.list_attempts(job_id)
    assert len(attempts) == 1 and attempts[0]["accepted"] is True
    facts = controller2.blackboard.current_facts(job_id)
    assert facts["status"] == "unique_sat"
    assert facts["constraints"] == expected_repair["final_compact_constraints"]
    validate_trace_record(repaired.trace_record)


def test_logic_suspect_filter_export_still_delegates_to_grounding():
    header = translation.parse_puzzle_header(PROMPT)
    constraints = [
        {"cid": 1, "op": "not_same_entity", "a": "red", "b": "dog"},
        {"cid": 3, "op": "at_house_1_based", "a": "blue", "k": 3},
    ]
    assert _suspect_repair_cids(header, constraints) == [1]
