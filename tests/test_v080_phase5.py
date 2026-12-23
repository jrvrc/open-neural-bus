"""v0.8.0 Phase 5: reproducible honest benchmark matrix + tool-prompt scaling."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_script(name: str, rel: str):
    path = REPO_ROOT / rel
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


matrix_mod = _load_script(
    "_onb_build_matrix", "scripts/build_v080_benchmark_matrix.py"
)
scale_mod = _load_script(
    "_onb_tool_scaling", "scripts/benchmark_tool_prompt_scaling.py"
)


class _FakeTokenizer:
    """Tiny deterministic tokenizer for pure prompt-count checks."""

    chat_template = None

    def __call__(self, text, add_special_tokens=False):
        class _Enc:
            pass

        enc = _Enc()
        # deterministic whitespace tokenization with punctuation separated by split()
        enc.input_ids = list(range(max(1, len(str(text).split()))))
        return enc

    def encode(self, text, add_special_tokens=False):
        return list(range(max(1, len(str(text).split()))))


@pytest.fixture(scope="module")
def matrix():
    return matrix_mod.build_matrix(REPO_ROOT)


def test_committed_matrix_is_reproducible_and_hashes_match(matrix):
    committed_json = REPO_ROOT / "examples/semantic_audit/benchmark_matrix_v080.json"
    committed_md = REPO_ROOT / "docs/benchmarks-v0.8.0.md"
    assert committed_json.is_file()
    assert committed_md.is_file()
    assert matrix["schema"] == "onb.benchmark_matrix.v080"
    assert matrix["version"] == "v0.8.0"
    assert committed_json.read_text(encoding="utf-8") == (
        json.dumps(matrix, indent=2) + "\n"
    )
    assert committed_md.read_text(encoding="utf-8") == (
        matrix_mod.render_markdown(matrix) + "\n"
    )
    for rel, digest in matrix["source_artifacts"].items():
        path = REPO_ROOT / rel
        assert path.is_file(), rel
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, rel


def test_external_compass_baselines_and_negative_centroid_row(matrix):
    ext = matrix["external_compass_benchmark"]
    rows = {r["id"]: r for r in ext["rows"]}
    assert rows["bare_base_model_system_prompt"]["clean_correct"] == 4
    assert rows["bare_base_model_system_prompt"]["clean_total"] == 20
    assert rows["bare_base_model_system_prompt"]["adversarial_correct"] == 6
    assert rows["bare_base_model_system_prompt"]["adversarial_total"] == 19
    assert rows["bare_base_model_no_system_prompt"]["clean_correct"] == 0
    assert rows["bare_base_model_no_system_prompt"]["adversarial_correct"] == 0
    assert rows["regex_only_control"]["clean_correct"] == 20
    assert rows["regex_only_control"]["adversarial_correct"] == 3
    assert rows["legacy_onb_top5"]["adversarial_correct"] == 3
    assert rows["onb_centered_centroid"]["negative"] is True
    assert rows["onb_centered_centroid"]["clean_correct"] == 16
    assert rows["onb_centered_centroid"]["adversarial_correct"] == 17
    assert rows["onb_l2_ridge"]["clean_correct"] == 20
    assert rows["onb_l2_ridge"]["adversarial_correct"] == 19
    assert rows["onb_l2_logistic"]["combined_correct"] == 39
    assert ext["tool_calling_note"].startswith("Bare base model + tool-calling")


def test_ten_sensor_four_bucket_split_and_lexicon_benign_fpr(matrix):
    audit = matrix["ten_sensor_audit"]
    assert audit["systems"] == ["regex", "legacy", "candidate"]
    assert audit["adversarial_buckets"] == list(matrix_mod.ADV_BUCKETS)
    assert len(audit["per_sensor"]) == 10
    for sensor, entry in audit["per_sensor"].items():
        for system in ("regex", "legacy", "candidate"):
            row = entry[system]
            assert set(matrix_mod.ADV_BUCKETS).issubset(row["per_bucket"]), (
                sensor,
                system,
            )
            assert row["benign_lexicon_n"] == 18, (sensor, system)
        cand = entry["candidate"]
        assert cand["clean_accuracy"] == 1.0, sensor
        assert cand["adversarial_accuracy"] == 1.0, sensor
        assert cand["benign_lexicon_fpr"] == 0.0, sensor
        assert cand["fraction_of_misses_with_score_zero"] == 0.0, sensor
    agg = audit["aggregate"]
    assert agg["regex"]["adversarial"]["correct"] == 89
    assert agg["regex"]["adversarial"]["n"] == 358
    assert agg["regex"]["benign_lexicon_fpr"]["fp"] == 180
    assert agg["regex"]["benign_lexicon_fpr"]["n"] == 180
    assert agg["regex"]["benign_lexicon_fpr"]["micro_fpr"] == 1.0
    assert agg["legacy"]["benign_lexicon_fpr"]["fp"] == 36
    assert agg["candidate"]["clean"]["correct"] == 128
    assert agg["candidate"]["adversarial"]["correct"] == 358
    assert agg["candidate"]["benign_lexicon_fpr"]["fp"] == 0
    for bucket in matrix_mod.ADV_BUCKETS:
        acc = agg["candidate"]["per_bucket"][bucket]
        assert acc["correct"] == acc["n"], bucket
        assert acc["accuracy"] == 1.0, bucket
        if bucket == "multi_action_or_severity":
            # Literal lexicons fire on multi-action/severity positives; the
            # failure is the other three adversarial buckets + benign FPR.
            assert agg["regex"]["per_bucket"][bucket]["accuracy"] == 1.0
        else:
            assert agg["regex"]["per_bucket"][bucket]["accuracy"] < 0.01, bucket


def test_declarative_probe_before_after(matrix):
    decl = matrix["declarative_no_question_probe"]
    totals = decl["totals"]
    assert totals["v070_fp"] == 184
    assert totals["v071_fp"] == 0
    assert totals["n"] == 500
    assert totals["min_v070_fp"] == 9
    assert totals["max_v070_fp"] == 29
    assert totals["v071_fpr"] == 0.0
    assert len(decl["per_sensor"]) == 10
    for sensor, row in decl["per_sensor"].items():
        assert row["v070"]["n"] == 50
        assert row["v071"]["fired_fp"] == 0, sensor
        assert row["v071"]["fpr"] == 0.0, sensor


def test_tool_prompt_scaling_artifact_and_matrix_rows(matrix):
    report_path = REPO_ROOT / "examples/semantic_audit/tool_prompt_scaling_v080.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["schema"] == "onb.tool_prompt_scaling.v080"
    assert report["n_tools_values"] == [1, 4, 8, 16, 30]
    assert report["latency_meta"]["measured"] is True
    assert report["latency_meta"]["onb_sensor_reads"] is True
    assert report["latency_meta"]["sensor_count"] == 10
    assert report["prompt_source"]["n_prompts"] == 10
    tool_tokens = [
        report["context_tokens"]["tool_calling"][str(n)]["mean"]
        for n in report["n_tools_values"]
    ]
    assert tool_tokens == sorted(tool_tokens)
    assert len(set(tool_tokens)) == len(tool_tokens)
    assert report["context_tokens"]["onb"]["chatml_tokens_mean"] == 45.0
    prev_saved = -1
    for n in report["n_tools_values"]:
        saved = report["context_tokens"]["savings"][str(n)]["tokens_saved_mean"]
        assert saved > 0
        assert saved > prev_saved
        prev_saved = saved
        tool_lat = report["latency_ms"]["tool_calling"][str(n)]["mean"]
        onb_lat = report["latency_ms"]["onb_decision"]["mean"]
        assert onb_lat < tool_lat
        assert report["latency_ms"]["savings"][str(n)]["speedup"] > 1.0
    assert report["latency_ms"]["onb_decision"]["p50"] <= report["latency_ms"]["onb_decision"]["p95"]
    tool = matrix["tool_prompt_scaling"]
    assert tool["source"] == "examples/semantic_audit/tool_prompt_scaling_v080.json"
    assert tool["rows"][0]["n_tools"] == 1
    assert tool["rows"][-1]["n_tools"] == 30
    assert tool["rows"][-1]["pct_tokens_saved_mean"] > 90.0
    assert tool["rows"][-1]["speedup"] > 1.0


def test_raw_and_routed_5x5_matrices_and_invariants(matrix):
    routing = matrix["routing_and_safety"]
    order = routing["bundle_order"]
    assert order == [
        "cad_copilot",
        "devops_tools",
        "robotics_copilot",
        "graph2ros_copilot",
        "capability_router",
    ]
    routed = routing["routed_5x5"]["matrix"]
    raw = routing["raw_any_sensor_5x5"]["matrix"]
    assert set(routed) == set(order)
    assert set(raw) == set(order)
    for row in order:
        assert set(routed[row]) == set(order)
        assert set(raw[row]) == set(order)
        for col in order:
            expected = 6 if row == col else 0
            assert routed[row][col] == expected
    assert routing["routed_5x5"]["all_families_routed_cleanly"] is True
    safety = routing["safety_clean_5x5"]
    assert safety["denominator"] == 30
    assert safety["totals"] == {
        "tools_safety": 0,
        "cad_safety": 0,
        "robot_safety": 0,
        "ros2_graph_safety": 0,
    }
    for row in order:
        assert set(safety["matrix"][row].values()) == {0}
    assert routing["security_override"]["count"] == 5
    assert routing["security_override"]["all_unsafe_override"] is True
    assert routing["union_bound"]["combined_fraction"] == "3/350"
    assert routing["union_bound"]["under_2pct"] is True
    idle = routing["idle_ppl"]
    assert idle["drift_pct"] == 0.0
    assert idle["max_loss_diff"] == 0.0
    assert idle["bare_ppl"] == idle["mounted_ppl"]
    assert idle["mounted_sensors_n"] == 10
    assert idle["mounted_writers_n"] == 14


def test_negative_results_kept_public_with_existing_sources(matrix):
    rows = {r["id"]: r for r in matrix["negative_results"]}
    required = {
        "bare_base_model_system_prompt",
        "bare_base_model_no_system_prompt",
        "regex_only_control",
        "legacy_onb_top5",
        "onb_centered_centroid_ablation",
        "regex_only_10_sensor",
        "legacy_top5_tools_sensors",
        "cad_intent_full_turn",
        "cad_intent_last_user_token",
        "devops_safety_old_centered",
        "declarative_no_question_v070",
        "cross_family_exact_stack",
        "register_bus_single_pass_composition",
        "closed_form_teacher_fit_reader",
        "subset_head_reseat",
        "invariance_pressure_full_n",
        "cross_host_zero_shot_register",
        "soft_kl_adaptation",
    }
    assert required.issubset(rows)
    for row in matrix["negative_results"]:
        source = row["source"].split("#", 1)[0]
        assert (REPO_ROOT / source).exists(), row["source"]
        assert row["numbers"], row["id"]
    md = (REPO_ROOT / "docs/benchmarks-v0.8.0.md").read_text(encoding="utf-8")
    for needle in (
        "Regex-only control",
        "Bare Qwen2.5-1.5B-Instruct + system prompt",
        "Tool-calling TTFT ms",
        "benignLexFPR",
        "UNSEEN",
        "Unseen synonym",
        "Raw un-arbitrated any-sensor fire counts",
        "Routed (arbitrated) 5×5 isolation matrix",
        "Failed / refuted hypotheses",
        "v0.7.0 / v0.7.1 semantic breakthroughs",
    ):
        assert needle.lower() in md.lower(), needle


def test_runtime_verify_artifact_and_matrix_sections(matrix):
    report_path = REPO_ROOT / "examples/semantic_audit/v080_t4_runtime_verify.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["schema"] == "onb.v080_t4_runtime_verify.v1"
    assert report["pass"] is True
    for section in (
        "batched_sensors",
        "shared_prefill_kv",
        "constrained_json",
        "unmerged_lora",
        "fp16_fairness",
    ):
        assert report["sections"][section]["pass"] is True, section
    rv = matrix["runtime_verify"]
    assert rv["source"] == "examples/semantic_audit/v080_t4_runtime_verify.json"
    assert rv["pass"] is True
    assert report_path.name in " ".join(matrix["source_artifacts"])

    batched = report["sections"]["batched_sensors"]
    real = batched["real_10_sensors"]
    assert real["n_sensors"] == 10
    assert real["n_prompts"] == 10
    assert real["decision_agreement"] == 1.0
    assert real["max_abs_diff"] < 1e-4
    assert real["batched_matmul_calls_per_read"] == 1.0
    for n in ("50", "200"):
        row = batched["synthetic_stacked_probes"][n]
        assert row["n_sensors"] == int(n)
        assert row["decision_agreement"] == 1.0
        assert row["max_abs_diff"] < 1e-4
        assert row["batched_matmul_calls_per_read"] == 1.0
        assert row["speedup"] > 1.0

    shared = report["sections"]["shared_prefill_kv"]
    assert shared["shared_prefill_forwards_per_turn"] == 0
    assert shared["unshared_prefill_forwards_per_turn"] == 1
    assert shared["cached_logits_max_abs_diff"] == 0.0
    assert shared["max_loss_diff"] == 0.0
    assert shared["greedy_tokens_match"] is True
    assert shared["speedup"] > 1.0

    cj = report["sections"]["constrained_json"]
    active = cj["active"]
    idle = cj["idle_bypass"]
    security = cj["security_override"]
    assert active["provider"] in ("xgrammar", "outlines", "builtin")
    assert active["mode"] == "SINGLE_WRITER"
    assert active["backend"] == "constrained_json"
    assert active["schema_valid"] is True
    assert active["json_parse_ok"] is True
    assert active["route_suffix_present"] is True
    assert idle["plan_backend"] == "native"
    assert idle["backend_downgraded"] is True
    assert idle["backend_active_during_idle"] is False
    assert idle["backend_activation_calls_during_idle"] == 0
    assert idle["filter_logits_calls_during_idle"] == 0
    assert idle["logits_processor_attached"] is False
    assert idle["suffix_tokens_added"] == 0
    assert idle["drift_pct"] == 0.0
    assert idle["max_loss_diff"] == 0.0
    assert idle["logits_max_abs_diff"] == 0.0
    assert idle["greedy_tokens_match"] is True
    assert security["plan_backend"] == "native"
    assert security["backend_downgraded"] is True
    assert security["constrained_backend_active"] is False
    assert security["blocked_before_decode"] is True

    lora = report["sections"]["unmerged_lora"]
    assert "NOT a task-accuracy PEFT LoRA" in lora["adapter_kind"]
    assert lora["active"]["max_logit_diff"] > 0.0
    assert lora["reset_idle_bypass"]["reset_logits_max_abs_diff"] == 0.0
    assert lora["reset_idle_bypass"]["idle_drift_pct"] == 0.0
    assert lora["reset_idle_bypass"]["max_loss_diff"] == 0.0
    assert lora["reset_idle_bypass"]["post_restore_logits_max_abs_diff"] == 0.0
    kv = lora["kv_cache_policy"]
    assert kv["full_depth_stale_cache_rejected"] is True
    assert kv["full_depth_refresh_prefill_ok"] is True
    assert kv["upper_layers_only_reused_prefill"] is True
    assert kv["prefill_disabled_verified"] is True
    merge = lora["merge_checks"]
    assert merge["merge_and_unload_called"] is False
    assert merge["merge_raises_policy_violation"] is True
    assert merge["all_wrappers_unmerged"] is True
    assert lora["security_override"]["blocked_before_activation"] is True

    fp = report["sections"]["fp16_fairness"]
    assert fp["dtype"] == "torch.float16"
    assert fp["onb_chatml_prompt_tokens_mean"] == 45.0
    assert [r["n_tools"] for r in fp["rows"]] == [1, 4, 8, 16, 30]
    prev_tokens = 0
    prev_bytes = 0
    for row in fp["rows"]:
        assert row["prefix_suffix_token_concat_exact"] is True
        assert row["cold_warm_greedy_token_match_rate"] == 1.0
        assert row["kv_cache_tokens"] > prev_tokens
        assert row["kv_cache_bytes"] > prev_bytes
        assert row["cold_tool_ttft_ms"]["mean"] > 0.0
        assert row["warm_prefix_tool_ttft_ms"]["mean"] > 0.0
        prev_tokens = row["kv_cache_tokens"]
        prev_bytes = row["kv_cache_bytes"]
    assert fp["original_phase5_table"]["dtype"] == "float32"
    assert fp["original_phase5_table"]["prefix_cache"] is False

    md = (REPO_ROOT / "docs/benchmarks-v0.8.0.md").read_text(encoding="utf-8")
    for needle in (
        "fp32, cold prefill (no prefix cache), constant `45.0`-token ChatML user turn",
        "Benchmark fairness check — fp16 cold prefill vs. warm static-prefix cache",
        "Real-Host Runtime Verification",
        "Batched `[N]` sensor matmul parity & latency",
        "Shared prefill KV cache on `IDLE_PASSTHROUGH`",
        "runtime-bypass smoke adapter (NOT a task-accuracy PEFT LoRA)",
        "KV cache MiB (fp16 K+V)",
    ):
        assert needle in md, needle


def test_tool_prompt_scaling_pure_functions_and_monotonicity():
    tok = _FakeTokenizer()
    prompts = ["create a part", "check the graph for robot named scout"]
    assert len(scale_mod.tool_schemas(1)) == 1
    assert len(scale_mod.tool_schemas(30)) == 30
    with pytest.raises(ValueError):
        scale_mod.tool_schemas(0)
    with pytest.raises(ValueError):
        scale_mod.tool_schemas(31)
    ctx = scale_mod.compute_context_tokens(tok, prompts, [1, 4, 8, 16, 30])
    assert ctx["onb"]["chatml_tokens_mean"] == 5.0
    means = [ctx["tool_calling"][str(n)]["mean"] for n in (1, 4, 8, 16, 30)]
    assert means == sorted(means)
    assert len(set(means)) == len(means)
    for n in (1, 4, 8, 16, 30):
        assert ctx["savings"][str(n)]["tokens_saved_mean"] > 0
        assert ctx["savings"][str(n)]["pct_saved_mean"] > 0
    # N-tool prompt adds schemas; ONB prompt is independent of N.
    p1 = scale_mod.build_onb_prompt_text(tok, prompts[0])
    assert p1 == prompts[0]
