"""v0.8.0 Phase 1: semantic sensor defaults, hard gates, read_layer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from onb import forge as fg
from examples.cad_copilot.build_student import SpanSensorBuild, cache_s_read_bus


def _raw(**overrides):
    raw = {
        "name": "demo",
        "base_model": "Qwen/Qwen2.5-1.5B-Instruct",
        "chat_template": "auto",
        "sensors": [
            {
                "name": "cad_intent",
                "classes": {
                    "l_bracket": [
                        "Make an [SPAN]L bracket[/SPAN] please",
                        {
                            "text": "Create a [SPAN]mounting flange[/SPAN] part",
                            "split": "heldout",
                        },
                    ],
                    "NONE": ["Tell me about rust"],
                },
                "negative_labels": ["NONE"],
            }
        ],
        "writers": [
            {
                "name": "cad_executive",
                "steps": 36,
                "examples": [
                    {"text": "Draft the final [SPAN]answer[/SPAN] now", "target": "ok"}
                ],
            }
        ],
        "neutrals": {"calibration_count": 50, "eval_count": 500},
    }
    raw.update(overrides)
    return raw


def test_semantic_defaults_and_balanced_negatives():
    spec = fg.parse_spec(_raw())
    s = spec.sensors[0]
    assert s.span_mode == "last_user_token"
    assert s.calibration_strategy == "quantile_fpr"
    assert s.target_fpr == pytest.approx(0.01)
    assert s.safety_margin == pytest.approx(1.0)
    assert s.safety_margin_mode == "std"
    assert s.gate_mode == "logistic"
    assert s.read_layer == 16
    assert len(s.in_domain_negatives) >= 8
    assert all("L bracket" in t for t in s.in_domain_negatives)


def test_read_layer_configurable_top_level_and_string():
    raw = _raw(read_layer=22)
    raw["sensors"][0]["read_layer"] = "L18"
    spec = fg.parse_spec(raw)
    assert spec.read_layer == 22
    assert spec.sensors[0].read_layer == 18
    raw2 = _raw(read_layer="16")
    assert fg.parse_spec(raw2).sensors[0].read_layer == 16
    with pytest.raises(fg.ForgeSpecError, match="read_layer"):
        fg.parse_spec(_raw(read_layer=-1))


def test_read_layer_flows_through_dry_run_manifest_and_legacy_load(tmp_path: Path):
    raw = _raw()
    raw["sensors"][0]["read_layer"] = 18
    out = tmp_path / "bundle"
    report = fg.forge(raw, out_dir=out, dry_run=True)
    assert report["sensors"]["cad_intent"]["read_layer"] == 18
    assert report["sensors"]["cad_intent"]["regex_control"]["passed"] is True
    manifest = json.loads((out / "bundle_manifest.json").read_text())
    assert manifest["read_layer"] == 16
    assert manifest["sensors_meta"]["cad_intent"]["read_layer"] == 18
    loaded = SpanSensorBuild.load(out / "sensors" / "cad_intent.pt")
    assert loaded.read_layer == 18

    # v0.7.1 artifact without read_layer loads unchanged as None (slot fallback).
    data = torch.load(out / "sensors" / "cad_intent.pt", map_location="cpu", weights_only=False)
    data.pop("read_layer")
    old = tmp_path / "old.pt"
    torch.save(data, old)
    legacy = SpanSensorBuild.load(old)
    assert legacy.read_layer is None
    assert legacy.span_mode == "last_user_token"


def test_cache_s_read_bus_read_layer_and_fallback():
    class Tok:
        def __call__(self, rendered, return_tensors=None):
            del rendered, return_tensors
            return type("Enc", (), {"input_ids": torch.tensor([[1, 2]])})()

    class Model:
        def __call__(self, input_ids, output_hidden_states=True):
            del input_ids, output_hidden_states
            states = [
                torch.full((1, 2, 4), float(i)) for i in range(26)
            ]
            return type("Out", (), {"hidden_states": states})()

    class Profile:
        class _Slot:
            layer_idx = 16
        slots = {0: _Slot()}

    class Runtime:
        tokenizer = Tok()
        device = torch.device("cpu")
        model = Model()
        profile = Profile()

        def encode_bus(self, h, slot_idx):
            assert slot_idx == 0
            return h

        def format_prompt(self, p):
            return p

    rt = Runtime()
    by_slot = cache_s_read_bus(rt, ["hello"], slot_index=0)
    assert float(by_slot["hello"][0, 0]) == 16.0 + 1.0  # hidden_states[16+1]
    by_layer = cache_s_read_bus(rt, ["hello"], slot_index=0, read_layer=18)
    assert float(by_layer["hello"][0, 0]) == 18.0 + 1.0


def test_zero_calibration_hard_fails_unless_overridden(tmp_path: Path):
    raw = _raw()
    raw["sensors"][0].update({
        "span_mode": "top5", "gate_mode": "cosine",
        "calibration_strategy": "max_midpoint",
    })
    with pytest.raises(fg.ForgeBuildError, match="cal_max == 0.0"):
        fg.forge(raw, out_dir=tmp_path / "fail", dry_run=True)
    report = fg.forge(
        raw, out_dir=tmp_path / "ok", dry_run=True,
        allow_degenerate_calibration=True,
    )
    assert report["sensors"]["cad_intent"]["cal_max_zero_warning"] is True


def test_regex_only_control_gate_beats_and_fails():
    spec = fg.parse_spec(_raw())
    sensor = spec.sensors[0]
    heldout = [ex for ex in sensor.heldout_examples if ex.label in sensor.active_labels]
    assert heldout
    # Paraphrase without the literal training trigger: sensor fires -> beats regex.
    ok = fg.evaluate_regex_only_control(
        sensor, heldout, sensor_fired=[True], neutral_scores=[0.1] * 50,
        threshold=0.5, target_fpr=0.01,
    )
    assert ok["adversarial_n"] == 1
    assert ok["adversarial_regex_recall"] == 0.0
    assert ok["adversarial_sensor_recall"] == 1.0
    assert ok["passed"] is True

    failed = fg.evaluate_regex_only_control(
        sensor, heldout, sensor_fired=[False], neutral_scores=[0.1] * 50,
        threshold=0.5, target_fpr=0.01,
    )
    assert failed["passed"] is False
    assert any("Regex-Only Control" in f for f in failed["failures"])

    # Neutral FPR > 1% fails even if recall is perfect.
    high_fpr = fg.evaluate_regex_only_control(
        sensor, heldout, sensor_fired=[True], neutral_scores=[0.9] * 5 + [0.1] * 95,
        threshold=0.5, target_fpr=0.01,
    )
    assert high_fpr["passed"] is False
    assert any("neutral FPR" in f for f in high_fpr["failures"])


def test_regex_control_failure_blocks_dry_run_unless_overridden(tmp_path: Path):
    # Held-out contains only the literal training trigger; sensor "beats" regex
    # only if we simulate recall; with no adversarial set an exact tie fails.
    raw = _raw()
    raw["sensors"][0] = {
        "name": "cad_intent",
        "classes": {
            "l_bracket": [
                "Make an [SPAN]L bracket[/SPAN] please",
                {"text": "Create an [SPAN]L bracket[/SPAN] part", "split": "heldout"},
            ],
            "NONE": ["Tell me about rust"],
        },
        "negative_labels": ["NONE"],
    }
    with pytest.raises(fg.ForgeBuildError, match="Regex-Only Control"):
        fg.forge(raw, out_dir=tmp_path / "fail", dry_run=True)
    report = fg.forge(
        raw, out_dir=tmp_path / "ok", dry_run=True,
        allow_regex_control_failure=True,
    )
    assert report["sensors"]["cad_intent"]["regex_control"]["overridden"] is True


def test_duplicate_and_leakage_still_hard_fail():
    raw = _raw()
    raw["sensors"][0]["classes"]["NONE"].append("Tell me about rust")
    with pytest.raises(fg.ForgeSpecError, match="duplicate|overlap"):
        fg.parse_spec(raw)

    raw = _raw()
    raw["neutrals"]["eval"] = ["Make an L bracket please"]
    with pytest.raises(fg.ForgeSpecError, match="overlap|disjointness"):
        fg.parse_spec(raw)
