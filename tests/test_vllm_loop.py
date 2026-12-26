"""CPU contract tests for the reusable vLLM V1 multi-round loop harness."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from onb.vllm_loop import (
    LOOP_SCHEMA,
    MAX_ROUNDS,
    ROLE_ACTIVE,
    ROLE_IDLE,
    ROLE_SECURITY_OVERRIDE,
    EngineConfig,
    LoopContractError,
    LoopSamplingParams,
    MultiRoundLoopHarness,
    RequestSpec,
    apply_limit,
    build_extra_args,
    build_vllm_engine,
    compile_rounds,
    load_plan,
    main as loop_main,
    run_vllm_loop,
    write_jsonl,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

ORDERED_SCHEMA = {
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


class _FakeTokenizer:
    eos_token_id = 0


class _FakeEngine:
    """Records mixed-role generate calls; mimics ONB processor semantics."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def get_tokenizer(self):
        return _FakeTokenizer()

    def generate(self, prompts, sampling_params, lora_request=None):
        self.calls.append(
            {
                "prompts": list(prompts),
                "sampling_params": list(sampling_params),
                "lora_request": (
                    list(lora_request) if lora_request is not None else None
                ),
            }
        )
        outputs = []
        for prompt, sp, lora in zip(prompts, sampling_params, lora_request or [None] * len(prompts)):
            extra = dict(getattr(sp, "extra_args", None) or {})
            if extra.get("onb_override_action") == "SECURITY_OVERRIDE":
                assert lora is None
                outputs.append({"token_ids": [0], "text": ""})
            elif "onb_schema_template" in extra:
                if extra.get("onb_cartridge") == "onb.nmod.v2":
                    assert lora is None
                else:
                    assert lora is not None
                schema_props = list(extra["onb_schema_template"]["properties"].keys())
                assert schema_props == ["op", "a", "b", "k"]
                assert extra.get("onb_schema_sort_keys") is False
                outputs.append({"token_ids": [21, 22, 23], "text": '{"op":"eq"}'})
            else:
                assert not extra
                assert lora is None
                outputs.append({"token_ids": [11, 12], "text": f"idle:{prompt}"})
        return outputs


MIXED_ITEMS = [
    {
        "item_id": "p1",
        "rounds": [
            [{"role": "IDLE", "prompt": "idle one"}],
            [{"role": "ACTIVE", "prompt": "active b", "adapter": "lora_b",
              "schema_template": ORDERED_SCHEMA}],
            [{"role": "ACTIVE", "prompt": "active a2", "adapter": "lora_a",
              "schema_template": ORDERED_SCHEMA}],
        ],
    },
    {
        "item_id": "p2",
        "rounds": [
            [{"role": "ACTIVE", "prompt": "active p2", "adapter": "lora_a",
              "schema_template": ORDERED_SCHEMA}],
            [{"role": "ACTIVE", "prompt": "active p2 b", "adapter": "lora_b",
              "schema_template": ORDERED_SCHEMA}],
            [{"role": "SECURITY_OVERRIDE", "prompt": "blocked"}],
        ],
    },
    {
        "item_id": "p3",
        "rounds": [
            [{"role": "SECURITY_OVERRIDE", "prompt": "blocked 2"}],
            [{"role": "IDLE", "prompt": "idle p3"}],
            [{"role": "IDLE", "prompt": "idle p3 again"}],
        ],
    },
]


def test_mixed_role_batching_three_rounds():
    engine = _FakeEngine()
    result = run_vllm_loop(
        engine,
        MIXED_ITEMS,
        config=EngineConfig(),
        sampling_params_factory=LoopSamplingParams,
    )

    # Exactly one generate call per round over the same resident engine.
    assert len(engine.calls) == 3
    assert result["schema"] == LOOP_SCHEMA
    assert result["rounds_executed"] == 3
    assert [r["round"] for r in result["rounds"]] == [1, 2, 3]

    # Round 1 mixed IDLE / ACTIVE+A / OVERRIDE.
    r1 = engine.calls[0]
    assert r1["prompts"] == ["idle one", "active p2", "blocked 2"]
    assert r1["lora_request"] == [None, "lora_a", None]
    r1_extras = [sp.extra_args for sp in r1["sampling_params"]]
    # IDLE unchanged: no ONB extra args.
    assert r1_extras[0] is None
    # ACTIVE routes adapter + ordered grammar flag.
    assert r1_extras[1]["onb_cartridge"] == "lora_a"
    assert r1_extras[1]["onb_schema_sort_keys"] is False
    assert list(r1_extras[1]["onb_schema_template"]["properties"].keys()) == [
        "op", "a", "b", "k"
    ]
    # SECURITY_OVERRIDE fails closed with override action and no adapter.
    assert r1_extras[2] == {"onb_override_action": "SECURITY_OVERRIDE"}

    # Round 2 has two ACTIVE requests + one IDLE.
    r2 = engine.calls[1]
    assert r2["lora_request"] == ["lora_b", "lora_b", None]
    assert r2["sampling_params"][2].extra_args is None

    # Round 3 ACTIVE adapter A + OVERRIDE + IDLE.
    r3 = engine.calls[2]
    assert r3["lora_request"] == ["lora_a", None, None]

    # Adapter switches: round1 a -> round2 b (1) -> round2 b -> round3 a (1) = 2.
    assert result["adapter_switch_count"] == 2
    assert len(result["adapter_switch_events"]) == 2

    # SECURITY_OVERRIDE emitted EOS-only / 0 content tokens.
    assert result["security_override_tokens"] == 0
    assert result["security_override_violations"] == 0
    overrides = [
        r for r in result["requests"] if r["role"] == ROLE_SECURITY_OVERRIDE
    ]
    assert len(overrides) == 2
    assert all(r["content_tokens"] == 0 for r in overrides)

    # Unambiguous token accounting over content tokens (excluding EOS).
    assert result["items_total"] == 3
    assert result["requests_total"] == 9
    assert result["idle_tokens"] == 6
    assert result["extra_tokens"] == 12
    assert result["total_tokens"] == 18
    assert result["full_run_tokens_total"] == 18
    assert result["full_run_denominator_n"] == 3
    assert result["full_run_tokens_per_item"] == pytest.approx(6.0)
    assert result["extra_tokens_per_item"] == pytest.approx(4.0)
    assert result["extra_denominator_n"] == 3
    assert result["extra_spending_items_n"] == 2
    assert result["extra_tokens_per_spending_item"] == pytest.approx(6.0)
    # EOS tokens are accounted separately, never mixed into content tokens.
    assert result["generated_tokens_including_eos"] == 20
    assert result["token_scope"]["unit"] == "content_tokens_excluding_eos"

    for key in (
        "total_tokens", "extra_tokens", "wall_clock_s", "tok_per_s",
        "idle_drift", "max_logits_abs_diff", "security_override_tokens",
        "adapter_switch_count", "rounds_executed",
    ):
        assert key in result
    assert result["wall_clock_s"] >= 0.0
    assert result["tok_per_s"] >= 0.0
    assert result["idle_drift"] == 0.0
    assert result["max_logits_abs_diff"] == 0.0
    assert result["idle_drift_measured"] is False
    # JSON serializable.
    json.loads(json.dumps(result))


def test_nmod_v2_active_cartridge_without_lora():
    engine = _FakeEngine()
    result = run_vllm_loop(
        engine,
        [
            {
                "item_id": "n1",
                "round": 1,
                "role": "ACTIVE",
                "prompt": "nmod",
                "cartridge": "onb.nmod.v2",
                "schema_template": ORDERED_SCHEMA,
            }
        ],
        sampling_params_factory=LoopSamplingParams,
    )
    assert len(engine.calls) == 1
    extras = engine.calls[0]["sampling_params"][0].extra_args
    assert extras["onb_cartridge"] == "onb.nmod.v2"
    assert extras["onb_schema_sort_keys"] is False
    assert result["extra_tokens"] == 3
    assert result["adapter_switch_count"] == 0
    assert engine.calls[0]["lora_request"] is None


def test_limit_slicing_jsonl_metrics_and_cli_dry_run(tmp_path, capsys):
    records = []
    for idx in range(5):
        item_id = f"item{idx}"
        records.append(
            {
                "item_id": item_id,
                "round": 1,
                "role": "IDLE",
                "prompt": f"idle {idx}",
            }
        )
        records.append(
            {
                "item_id": item_id,
                "round": 2,
                "role": "ACTIVE",
                "prompt": f"active {idx}",
                "adapter": "lora_a",
                "schema_template": ORDERED_SCHEMA,
            }
        )

    sliced = apply_limit(records, 2)
    assert len({r.item_id for r in sliced}) == 2
    rounds = compile_rounds(records, limit=2)
    assert [r.round for r in rounds] == [1, 2]
    assert [len(r.requests) for r in rounds] == [2, 2]

    engine = _FakeEngine()
    probe = tmp_path / "probe.jsonl"
    probe.write_text(
        json.dumps({"idle_max_abs_diff": 0.0}) + "\n"
        + json.dumps({"idle_max_abs_diff": 0.25}) + "\n",
        encoding="utf-8",
    )
    result = MultiRoundLoopHarness(
        engine,
        config=EngineConfig(),
        sampling_params_factory=LoopSamplingParams,
        probe_path=probe,
    ).run(records, limit=2)
    assert result["items_total"] == 2
    assert result["requests_total"] == 4
    assert result["rounds_executed"] == 2
    assert result["idle_tokens"] == 4
    assert result["extra_tokens"] == 6
    assert result["total_tokens"] == 10
    assert result["extra_tokens_per_item"] == pytest.approx(3.0)
    assert result["full_run_tokens_per_item"] == pytest.approx(5.0)
    assert result["extra_spending_items_n"] == 2
    assert result["extra_tokens_per_spending_item"] == pytest.approx(3.0)
    assert result["max_logits_abs_diff"] == pytest.approx(0.25)
    assert result["idle_drift"] == pytest.approx(0.25)
    assert result["idle_drift_pct"] == pytest.approx(25.0)
    assert result["idle_drift_measured"] is True

    jsonl_path = write_jsonl(tmp_path / "run.jsonl", result)
    rows = [
        json.loads(line)
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 5
    assert all(row["type"] == "request" for row in rows[:-1])
    summary = rows[-1]
    assert summary["type"] == "run_summary"
    assert summary["schema"] == LOOP_SCHEMA
    for key in (
        "total_tokens", "extra_tokens", "wall_clock_s", "tok_per_s",
        "idle_drift", "max_logits_abs_diff", "security_override_tokens",
        "adapter_switch_count", "rounds_executed", "extra_denominator_n",
        "extra_spending_items_n", "full_run_denominator_n",
    ):
        assert key in summary

    # CLI --limit slicing via dry-run (CPU, no vllm import/import).
    plan_path = tmp_path / "plan.jsonl"
    plan_path.write_text(
        "\n".join(json.dumps(rec) for rec in records) + "\n", encoding="utf-8"
    )
    out_jsonl = tmp_path / "dry.jsonl"
    rc = loop_main(
        [
            "--input", str(plan_path),
            "--limit", "2",
            "--dry-run",
            "--jsonl", str(out_jsonl),
        ]
    )
    assert rc == 0
    stdout_result = json.loads(capsys.readouterr().out)
    assert stdout_result["dry_run"] is True
    assert stdout_result["items_total"] == 2
    assert stdout_result["requests_planned"] == 4
    assert stdout_result["rounds_requested"] == 2
    dry_rows = [
        json.loads(line)
        for line in out_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert dry_rows[-1]["type"] == "run_summary"
    assert dry_rows[-1]["items_total"] == 2
    assert dry_rows[-1]["total_tokens"] == 0

    # load_plan supports JSON list and JSONL.
    list_path = tmp_path / "plan.json"
    list_path.write_text(json.dumps(records), encoding="utf-8")
    assert len(load_plan(list_path)) == len(records)
    assert len(load_plan(plan_path)) == len(records)


def test_engine_config_defaults_and_t4_override(monkeypatch):
    cfg = EngineConfig(model="Qwen/Qwen2.5-1.5B-Instruct")
    assert cfg.enforce_eager is False
    kwargs = cfg.to_vllm_kwargs(adapters_present=True)
    assert kwargs["enforce_eager"] is False
    assert kwargs["enable_lora"] is True
    assert kwargs["max_loras"] == 1
    assert kwargs["max_lora_rank"] == 16
    assert "onb.vllm_plugin.logits_processor:ONBLogitsProcessor" in kwargs[
        "logits_processors"
    ]

    # T4 (sm_75) explicit compatibility overrides.
    t4 = EngineConfig(
        model="Qwen/Qwen2.5-1.5B-Instruct",
        dtype="float16",
        enforce_eager=True,
    )
    t4_kwargs = t4.to_vllm_kwargs(adapters_present=False)
    assert t4_kwargs["dtype"] == "float16"
    assert t4_kwargs["enforce_eager"] is True
    assert "enable_lora" not in t4_kwargs

    constructed = {}

    class _FakeLLM:
        def __init__(self, **kw):
            constructed.update(kw)

    monkeypatch.setenv("VLLM_USE_V1", "1")
    engine = build_vllm_engine(
        t4,
        vllm_module=SimpleNamespace(LLM=_FakeLLM),
        adapters_present=True,
    )
    assert isinstance(engine, _FakeLLM)
    assert constructed["dtype"] == "float16"
    assert constructed["enforce_eager"] is True
    assert constructed["enable_lora"] is True


def test_contract_validation():
    with pytest.raises(LoopContractError):
        RequestSpec(role="BOGUS")
    with pytest.raises(LoopContractError):
        RequestSpec(role="ACTIVE", prompt="x")
    with pytest.raises(LoopContractError):
        RequestSpec(role="IDLE", prompt="x", round=MAX_ROUNDS + 1)
    assert apply_limit([], 0) == []
    with pytest.raises(LoopContractError):
        apply_limit([], -1)


def test_core_import_isolated_without_vllm_or_torch():
    """Core ``onb`` and the loop harness import with vllm/torch blocked."""
    code = r"""
import importlib.abc
import sys

BLOCKED = {"vllm", "torch"}

class _Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in BLOCKED:
            raise ImportError(f"blocked optional dependency: {fullname}")
        return None

sys.meta_path.insert(0, _Block())
import onb
import open_neural_bus
import onb.vllm_loop
import onb.vllm_plugin

assert onb.__version__ == "1.2.1"
assert open_neural_bus.__version__ == onb.__version__
assert "Cartridge" in onb.__all__
assert not (BLOCKED & set(sys.modules)), BLOCKED & set(sys.modules)
from onb.vllm_loop import EngineConfig, RequestSpec
assert EngineConfig().enforce_eager is False
assert RequestSpec(role="IDLE", prompt="ok").role == "IDLE"
print("ISOLATION_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert "ISOLATION_OK" in proc.stdout
