"""Tests for contextual sensor modes, forge warnings, and hard negatives."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from onb import forge as fg
from onb.sensors import (
    CONTEXTUAL_SPAN_MODES,
    PrefillSensor,
    contextual_span_pool,
    is_contextual_span_mode,
)
from examples.cad_copilot.build_student import (
    SpanMap,
    SpanSensorBuild,
    compile_span_sensor,
)
from examples.cad_copilot.dataset_gen import Example


def _raw_spec(**overrides):
    raw = {
        "name": "demo",
        "base_model": "Qwen/Qwen2.5-0.5B-Instruct",
        "chat_template": "auto",
        "sensors": [
            {
                "name": "cad_intent",
                "classes": {
                    "l_bracket": [
                        "Make an [SPAN]L bracket[/SPAN] please",
                        {
                            "text": "Create [SPAN]mounting bracket[/SPAN] part",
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


def _legacy_sensor(mode="top5"):
    head = PrefillSensor(
        weight=torch.eye(4)[:1],
        bias=torch.zeros(1),
        mu=torch.zeros(4),
        sd=torch.ones(4),
        keys=torch.zeros(1, 4),
        gate_threshold=0.5,
        labels=["A"],
        slot=mode,
    )
    return SpanSensorBuild(
        name="legacy",
        active_labels=("A",),
        closed_label="NONE",
        span_mode=mode,
        key=torch.tensor([1.0, 0.0, 0.0, 0.0]),
        head=head,
        threshold=0.5,
    )


def test_legacy_span_mode_zero_gate_and_old_artifact_loads(tmp_path: Path):
    sensor = _legacy_sensor()
    tokens = torch.randn(5, 4)
    read = sensor.read(tokens, [])
    assert read["fired"] is False
    assert read["score"] == 0.0
    assert read["label"] == "NONE"
    assert sensor.pool(tokens, []).abs().sum().item() == 0.0
    # Non-empty trigger tokens still score and can fire.
    aligned = torch.zeros(5, 4)
    aligned[2] = torch.tensor([1.0, 0.0, 0.0, 0.0])
    fired = sensor.read(aligned, [2])
    assert fired["score"] > 0.99
    assert fired["fired"] is True
    assert fired["label"] == "A"
    # Tuple token indices must index tokens (not act as a multi-dim index tuple).
    fired_tuple = sensor.read(aligned, (2,))
    assert fired_tuple["score"] == pytest.approx(fired["score"])
    assert fired_tuple["fired"] is True

    # Simulate an older 0.6.x artifact without the contextual_tail_offset key.
    path = tmp_path / "old.pt"
    torch.save({
        "kind": "onb.cad.span_sensor",
        "name": sensor.name,
        "active_labels": list(sensor.active_labels),
        "closed_label": sensor.closed_label,
        "span_mode": sensor.span_mode,
        "key": sensor.key,
        "threshold": sensor.threshold,
        "head": {
            "weight": sensor.head.weight,
            "bias": sensor.head.bias,
            "mu": sensor.head.mu,
            "sd": sensor.head.sd,
            "keys": sensor.head.keys,
            "labels": sensor.head.labels,
            "slot": sensor.head.slot,
        },
        "calibration": {},
        "metrics": {},
    }, str(path))
    loaded = SpanSensorBuild.load(path)
    assert loaded.span_mode == "top5"
    assert loaded.contextual_tail_offset == 0
    assert loaded.read(tokens, [])["score"] == 0.0


@pytest.mark.parametrize("mode", CONTEXTUAL_SPAN_MODES)
def test_contextual_mode_no_empty_span_zero_gate(mode):
    assert is_contextual_span_mode(mode)
    sensor = _legacy_sensor(mode=mode)
    tokens = torch.zeros(6, 4)
    tokens[2] = torch.tensor([1.0, 0.0, 0.0, 0.0])
    tokens[-1] = torch.tensor([1.0, 0.0, 0.0, 0.0])
    empty_read = sensor.read(tokens, [])
    indexed_read = sensor.read(tokens, [2])
    # No literal-token-index dependence: empty indices evaluate the full context.
    assert empty_read["score"] == pytest.approx(indexed_read["score"])
    assert empty_read["score"] > 0.0
    assert sensor.pool(tokens, []).abs().sum().item() > 0.0
    assert empty_read["fired"] is True


def test_last_user_token_uses_tail_offset():
    tokens = torch.tensor([
        [1.0, 0.0],
        [0.0, 1.0],
        [0.5, 0.5],
    ])
    key = torch.tensor([1.0, 0.0])
    assert contextual_span_pool(tokens, key, "last_user_token")[0].item() == pytest.approx(0.5)
    assert contextual_span_pool(tokens, key, "last_user_token", tail_offset=1)[0].item() == pytest.approx(0.0)
    assert contextual_span_pool(tokens, key, "full_turn")[0].item() == pytest.approx(0.5)
    cpool = contextual_span_pool(tokens, key, "contextual_pool")
    assert cpool.shape == (2,)
    assert cpool.abs().sum().item() > 0.0


@pytest.mark.parametrize("mode", CONTEXTUAL_SPAN_MODES)
def test_compile_span_sensor_contextual_scores_neutrals(mode, tmp_path: Path):
    torch.manual_seed(0)
    dim = 6
    # Positives carry trigger-like signal at token 1, neutrals are different but
    # non-zero context so cal_max must be a real measured score > 0.
    pos_examples = [
        Example("p1", "cad_intent", "ALPHA", "make an alpha part now", ((8, 13),)),
        Example("p2", "cad_intent", "ALPHA", "build an alpha widget now", ((9, 14),)),
    ]
    neutrals = [
        Example("n1", "cad_intent", "NONE", "explain hash maps in two sentences"),
        Example("n2", "cad_intent", "NONE", "why does sourdough fermentation matter"),
    ]
    features = {}
    spans = {}
    for i, ex in enumerate(pos_examples):
        tokens = torch.zeros(8, dim)
        tokens[:, 0] = 0.7
        tokens[2] = torch.tensor([1.0, 0.1, 0.0, 0.0, 0.0, 0.0])
        tokens += 0.01 * torch.arange(dim).float()
        features[ex.text] = tokens
        spans[ex.example_id] = SpanMap(ex.text, ex.trigger_spans, (2,))
    for ex in neutrals:
        tokens = torch.ones(8, dim) * 0.05
        tokens[:, 1] = 0.4
        tokens[:, 2] = 0.7
        features[ex.text] = tokens
        spans[ex.example_id] = SpanMap(ex.text, (), ())

    sensor = compile_span_sensor(
        "ctx",
        pos_examples,
        ("ALPHA",),
        features,
        spans,
        closed_label="NONE",
        calibration_neutrals=neutrals[:1],
        heldout_neutrals=neutrals[1:],
        span_mode=mode,
        steps=20,
    )
    assert sensor.span_mode == mode
    assert sensor.calibration["cal_max"] > 0.0
    assert sensor.calibration["heldout_n"] == 1
    # Neutral read with empty indices uses the contextual path and is not forced 0.
    neutral_read = sensor.read(features[neutrals[0].text], [])
    assert neutral_read["score"] == pytest.approx(sensor.calibration["cal_max"])
    path = Path(tmp_path / f"ctx_{mode}.pt")
    sensor.save(path)
    loaded = SpanSensorBuild.load(path)
    assert loaded.span_mode == mode
    assert loaded.read(features[neutrals[0].text], [])["score"] == pytest.approx(
        neutral_read["score"]
    )


def test_compile_span_sensor_legacy_keeps_zero_neutral_cal_max():
    dim = 4
    pos = Example("p", "cad_intent", "ALPHA", "make an alpha part now", ((8, 13),))
    pos2 = Example("p2", "cad_intent", "ALPHA", "build an alpha widget now", ((9, 14),))
    neutral = Example("n", "cad_intent", "NONE", "explain hash maps")
    features = {
        pos.text: torch.ones(5, dim),
        pos2.text: torch.ones(5, dim) * 0.5,
        neutral.text: torch.ones(5, dim),
    }
    spans = {
        pos.example_id: SpanMap(pos.text, pos.trigger_spans, (2,)),
        pos2.example_id: SpanMap(pos2.text, pos2.trigger_spans, (2,)),
        neutral.example_id: SpanMap(neutral.text, (), ()),
    }
    sensor = compile_span_sensor(
        "legacy_compile",
        [pos, pos2],
        ("ALPHA",),
        features,
        spans,
        closed_label="NONE",
        calibration_neutrals=[neutral],
        heldout_neutrals=[neutral],
        span_mode="top5",
        steps=5,
    )
    assert sensor.calibration["cal_max"] == 0.0
    assert sensor.calibration["cal_n"] == 1
    assert sensor.calibration["heldout_n"] == 1
    with pytest.raises(Exception, match="unknown span_mode"):
        compile_span_sensor(
            "bad",
            [pos, pos2],
            ("ALPHA",),
            features,
            spans,
            closed_label="NONE",
            calibration_neutrals=[],
            heldout_neutrals=[],
            span_mode="not_a_mode",
        )


def test_forge_parse_span_mode_and_rejects_unknown():
    raw = _raw_spec()
    raw["sensors"][0]["span_mode"] = "contextual_pool"
    spec = fg.parse_spec(raw)
    assert spec.sensors[0].span_mode == "contextual_pool"
    raw["sensors"][0]["span_mode"] = "not_a_mode"
    with pytest.raises(fg.ForgeSpecError, match="span_mode"):
        fg.parse_spec(raw)


def test_forge_warns_on_zero_cal_max_and_hard_negative_injection(tmp_path: Path):
    raw = _raw_spec()
    raw["neutrals"].update({
        "calibration_count": 20,
        "eval_count": 10,
        "inject_hard_negatives": True,
        "hard_negative_count": 4,
    })
    spec = fg.parse_spec(raw)
    assert spec.neutrals.inject_hard_negatives is True
    assert spec.neutrals.hard_negative_count == 4
    expanded = fg._expand_neutrals(spec)
    hard = [ex for ex in expanded.calibration if ex.category == "benign_hard_negative"]
    assert len(hard) == 4
    assert all("L bracket" in ex.text or "mounting bracket" in ex.text for ex in hard)
    assert len(expanded.eval) == 10

    # v0.8.0 semantic defaults: contextual + quantile_fpr + L2 logistic +
    # balanced auto-generated in-domain negatives + default L16 read layer.
    assert spec.sensors[0].span_mode == "last_user_token"
    assert spec.sensors[0].calibration_strategy == "quantile_fpr"
    assert spec.sensors[0].gate_mode == "logistic"
    assert spec.sensors[0].read_layer == 16
    assert len(spec.sensors[0].in_domain_negatives) >= 8

    out = tmp_path / "bundle"
    report = fg.forge(raw, out_dir=out, dry_run=True)
    assert report["sensors"]["cad_intent"]["span_mode"] == "last_user_token"
    assert report["sensors"]["cad_intent"]["cal_max_zero_warning"] is False
    assert report["neutral_counts"] == {"calibration": 20, "heldout": 10}

    # Legacy literal-gate mode now hard-fails on degenerate cal_max == 0.0
    # unless an explicit debug override is passed.
    legacy = _raw_spec()
    legacy["neutrals"].update({
        "calibration_count": 20,
        "eval_count": 10,
        "inject_hard_negatives": True,
        "hard_negative_count": 4,
    })
    legacy["sensors"][0]["span_mode"] = "top5"
    legacy["sensors"][0]["gate_mode"] = "cosine"
    legacy["sensors"][0]["calibration_strategy"] = "max_midpoint"
    with pytest.raises(fg.ForgeBuildError, match="cal_max == 0.0"):
        fg.forge(legacy, out_dir=tmp_path / "legacy_fail", dry_run=True)
    with pytest.warns(UserWarning, match="cal_max == 0.0"):
        report = fg.forge(
            legacy, out_dir=tmp_path / "legacy_override", dry_run=True,
            allow_degenerate_calibration=True,
        )
    assert any("cal_max == 0.0" in w for w in report["warnings"])
    assert report["sensors"]["cad_intent"]["cal_max_zero_warning"] is True
    assert report["sensors"]["cad_intent"]["span_mode"] == "top5"


def test_calibration_strategies_legacy_and_robust_outlier():
    from onb.sensors import calibrate_gate

    pos = [0.96, 0.97, 0.98, 0.99]
    # One calibration neutral spikes to 0.95; the remaining 199 are <= 0.70.
    cal = [0.50 + 0.001 * i for i in range(199)] + [0.95]
    cal.sort()

    legacy = calibrate_gate(pos, cal, strategy="max_midpoint")
    assert legacy["strategy"] == "max_midpoint"
    assert legacy["midpoint"] == pytest.approx((0.95 + 0.96) / 2)
    assert legacy["feasible"] is True

    # quantile_fpr uses a lower-order empirical quantile so the single 0.95
    # outlier does not set the threshold; 200+ neutrals are supported.
    robust = calibrate_gate(
        pos, cal, strategy="quantile_fpr", target_fpr=0.01, safety_margin=0.05
    )
    assert robust["strategy"] == "quantile_fpr"
    assert robust["cal_n"] == 200
    assert robust["quantile_method"] == "lower"
    assert robust["quantile_score"] < 0.75
    assert robust["midpoint"] == pytest.approx(robust["quantile_score"] + 0.05)
    assert robust["midpoint"] < 0.80
    # The legacy midpoint is dragged up by the outlier.
    assert robust["midpoint"] < legacy["midpoint"]

    # Removing the outlier does not change the lower-order quantile.
    without_outlier = calibrate_gate(
        pos, cal[:-1], strategy="quantile_fpr", target_fpr=0.01, safety_margin=0.05
    )
    assert without_outlier["quantile_score"] == pytest.approx(
        robust["quantile_score"], abs=0.01
    )

    j = calibrate_gate(pos, cal, strategy="youden_j")
    f1 = calibrate_gate(pos, cal, strategy="f1_balanced")
    assert j["strategy"] == "youden_j"
    assert f1["strategy"] == "f1_balanced"
    assert j["midpoint"] > 0.0 and f1["midpoint"] > 0.0
    assert 0.0 <= j["youden_j"] <= 1.0
    assert 0.0 <= f1["balanced_f1"] <= 1.0
    with pytest.raises(ValueError, match="unknown calibration_strategy"):
        calibrate_gate(pos, cal, strategy="bogus")
    with pytest.raises(ValueError, match="target_fpr"):
        calibrate_gate(pos, cal, strategy="quantile_fpr", target_fpr=0.0)


def test_compile_span_sensor_quantile_fpr_with_200_neutrals():
    dim = 4
    pos = [
        Example("p1", "cad_intent", "ALPHA", "make an alpha part now", ((8, 13),)),
        Example("p2", "cad_intent", "ALPHA", "build an alpha widget now", ((9, 14),)),
    ]
    neutrals = [
        Example(f"n{i}", "cad_intent", "NONE", f"neutral question number {i}")
        for i in range(201)
    ]
    features = {}
    spans = {}
    for p in pos:
        tokens = torch.zeros(6, dim)
        tokens[:, 0] = 1.0
        features[p.text] = tokens
        spans[p.example_id] = SpanMap(p.text, p.trigger_spans, (2,))
    for i, n in enumerate(neutrals):
        tokens = torch.zeros(6, dim)
        # A single outlier neutral spikes near 0.95 cosine; the others ~0.89.
        if i == 0:
            tokens[:, 0] = 0.95
            tokens[:, 1] = 0.30
        else:
            tokens[:, 0] = 0.10
            tokens[:, 1] = 0.05
        features[n.text] = tokens
        spans[n.example_id] = SpanMap(n.text, (), ())
    sensor = compile_span_sensor(
        "quantile",
        pos,
        ("ALPHA",),
        features,
        spans,
        closed_label="NONE",
        calibration_neutrals=neutrals[:200],
        heldout_neutrals=neutrals[200:],
        span_mode="last_user_token",
        steps=5,
        calibration_strategy="quantile_fpr",
        target_fpr=0.01,
        safety_margin=0.01,
    )
    assert sensor.calibration["calibration_strategy"] == "quantile_fpr"
    assert sensor.calibration["cal_n"] == 200
    assert sensor.calibration["cal_max"] == pytest.approx(0.953, abs=1e-3)
    # Two positives score ~1.0; 199 non-outlier neutrals ~0.894, outlier ~0.953.
    assert sensor.threshold < 0.91
    assert sensor.read(features[neutrals[1].text], [])["fired"] is False
    # Legacy default still produces cal_max midpoint and remains compatible.
    legacy = compile_span_sensor(
        "legacy",
        pos,
        ("ALPHA",),
        features,
        spans,
        closed_label="NONE",
        calibration_neutrals=neutrals[:200],
        heldout_neutrals=neutrals[200:],
        span_mode="last_user_token",
        steps=5,
    )
    assert legacy.calibration["strategy"] == "max_midpoint"
    assert legacy.threshold > sensor.threshold


def test_forge_parse_calibration_strategy_and_last_k():
    raw = _raw_spec()
    sensor = raw["sensors"][0]
    sensor["span_mode"] = "last_k_user_tokens"
    sensor["contextual_k"] = 4
    sensor["calibration_strategy"] = "quantile_fpr"
    sensor["target_fpr"] = 0.02
    sensor["safety_margin"] = 0.03
    spec = fg.parse_spec(raw)
    parsed = spec.sensors[0]
    assert parsed.span_mode == "last_k_user_tokens"
    assert parsed.contextual_k == 4
    assert parsed.calibration_strategy == "quantile_fpr"
    assert parsed.target_fpr == 0.02
    assert parsed.safety_margin == 0.03

    raw["sensors"][0]["calibration_strategy"] = "bogus"
    with pytest.raises(fg.ForgeSpecError, match="calibration_strategy"):
        fg.parse_spec(raw)


def test_forge_contextual_dry_run_has_no_zero_calibration_warning(tmp_path: Path):
    import warnings as _warnings

    raw = _raw_spec()
    raw["sensors"][0]["span_mode"] = "contextual_pool"
    with _warnings.catch_warnings(record=True) as caught:
        _warnings.simplefilter("always")
        report = fg.forge(raw, out_dir=tmp_path / "bundle", dry_run=True)
    assert report["sensors"]["cad_intent"]["span_mode"] == "contextual_pool"
    assert report["sensors"]["cad_intent"]["calibration"]["cal_max"] > 0.0
    assert report["sensors"]["cad_intent"]["cal_max_zero_warning"] is False
    assert not any("cal_max == 0.0" in str(w.message) for w in caught)


def test_forge_dry_run_reports_calibration_strategy_and_last_k(tmp_path: Path):
    raw = _raw_spec()
    sensor = raw["sensors"][0]
    sensor["span_mode"] = "last_k_user_tokens"
    sensor["contextual_k"] = 2
    sensor["calibration_strategy"] = "quantile_fpr"
    sensor["target_fpr"] = 0.01
    sensor["safety_margin"] = 0.01
    report = fg.forge(raw, out_dir=tmp_path / "bundle", dry_run=True)
    entry = report["sensors"]["cad_intent"]
    assert entry["span_mode"] == "last_k_user_tokens"
    assert entry["contextual_k"] == 2
    assert entry["calibration_strategy"] == "quantile_fpr"
    assert entry["calibration"]["calibration_strategy"] == "quantile_fpr"
    assert entry["cal_max_zero_warning"] is False
    loaded = SpanSensorBuild.load(tmp_path / "bundle" / "sensors" / "cad_intent.pt")
    assert loaded.contextual_k == 2
    assert loaded.threshold == pytest.approx(entry["threshold"])


def test_compile_span_sensor_in_domain_negatives_subtract_topic_direction(tmp_path: Path):
    dim = 4
    pos = [
        Example("p1", "cad_intent", "ALPHA", "make an alpha part now", ((8, 13),)),
        Example("p2", "cad_intent", "ALPHA", "build an alpha widget now", ((9, 14),)),
    ]
    neg_texts = [
        "Explain what an alpha concept means.",
        "What does an alpha term mean?",
    ]
    neutrals = [
        Example("n0", "cad_intent", "NONE", "explain an alpha concept", ()),
        Example("n1", "cad_intent", "NONE", "describe an alpha term", ()),
    ]
    # Topic direction = dim0 (shared by concepts/positives); action = dim1.
    # Last token of each prompt is placed at index 4 (tail_offset=1 from len 6).
    features = {}
    spans = {}
    for p in pos:
        tokens = torch.zeros(6, dim)
        tokens[4] = torch.tensor([1.0, 1.0, 0.0, 0.0])
        features[p.text] = tokens
        spans[p.example_id] = SpanMap(p.text, p.trigger_spans, (2,))
    for txt in neg_texts:
        tokens = torch.zeros(6, dim)
        tokens[4] = torch.tensor([1.0, 0.0, 0.0, 0.0])
        features[txt] = tokens
    for n in neutrals:
        tokens = torch.zeros(6, dim)
        tokens[4] = torch.tensor([0.8, 0.6, 0.0, 0.0])
        features[n.text] = tokens
        spans[n.example_id] = SpanMap(n.text, (), ())

    baseline = compile_span_sensor(
        "baseline",
        pos,
        ("ALPHA",),
        features,
        spans,
        closed_label="NONE",
        calibration_neutrals=neutrals,
        heldout_neutrals=[],
        span_mode="last_user_token",
        contextual_tail_offset=1,
        steps=10,
        calibration_strategy="quantile_fpr",
        target_fpr=0.01,
        safety_margin=0.0,
    )
    contrast = compile_span_sensor(
        "contrast",
        pos,
        ("ALPHA",),
        features,
        spans,
        closed_label="NONE",
        calibration_neutrals=neutrals,
        heldout_neutrals=[],
        span_mode="last_user_token",
        contextual_tail_offset=1,
        steps=10,
        calibration_strategy="quantile_fpr",
        target_fpr=0.01,
        safety_margin=0.0,
        in_domain_negatives=neg_texts,
        sensor_slot_index=1,
    )
    assert contrast.in_domain_negatives_n == len(neg_texts)
    assert contrast.sensor_slot_index == 1
    assert contrast.calibration["in_domain_negatives_n"] == len(neg_texts)
    # Baseline key aligns with shared topic direction; contrast key removes it.
    assert baseline.key[0].item() == pytest.approx(0.7071, abs=1e-3)
    assert baseline.key[1].item() == pytest.approx(0.7071, abs=1e-3)
    assert contrast.key[0].item() == pytest.approx(0.0, abs=1e-6)
    assert contrast.key[1].item() == pytest.approx(1.0, abs=1e-6)
    assert contrast.gate_center is not None
    assert contrast.gate_center[0].item() == pytest.approx(1.0, abs=1e-6)
    # Contrast calibration score drops while positive scores stay high.
    assert contrast.calibration["cal_max"] < baseline.calibration["cal_max"]
    assert contrast.calibration["task_min"] > contrast.threshold
    loaded_path = tmp_path / "contrast.pt"
    contrast.save(loaded_path)
    loaded = SpanSensorBuild.load(loaded_path)
    assert loaded.in_domain_negatives_n == len(neg_texts)
    assert loaded.sensor_slot_index == 1
    assert loaded.key.shape == contrast.key.shape
    assert loaded.gate_center is not None
    assert torch.allclose(loaded.gate_center, contrast.gate_center)
    assert loaded.score(features[pos[0].text], ()) == pytest.approx(
        contrast.score(features[pos[0].text], ())
    )


def test_forge_parse_in_domain_negatives_and_slot_index(tmp_path: Path):
    raw = _raw_spec()
    sensor = raw["sensors"][0]
    sensor["span_mode"] = "last_user_token"
    sensor["in_domain_negatives"] = [
        "Explain what a bracket concept means.",
        "What does a mounting term mean?",
    ]
    sensor["sensor_slot_index"] = 1
    spec = fg.parse_spec(raw)
    parsed = spec.sensors[0]
    assert parsed.sensor_slot_index == 1
    assert len(parsed.in_domain_negatives) == 2
    report = fg.forge(raw, out_dir=tmp_path / "bundle", dry_run=True)
    entry = report["sensors"]["cad_intent"]
    assert entry["sensor_slot_index"] == 1
    assert entry["in_domain_negatives_n"] == 2
    loaded = SpanSensorBuild.load(tmp_path / "bundle" / "sensors" / "cad_intent.pt")
    assert loaded.sensor_slot_index == 1
    assert loaded.in_domain_negatives_n == 2

    # Legacy modes cannot use in-domain negatives.
    raw["sensors"][0]["span_mode"] = "top5"
    with pytest.raises(fg.ForgeSpecError, match="in_domain_negatives"):
        fg.parse_spec(raw)

    # In-domain negatives overlapping another split are rejected.
    raw = _raw_spec()
    sensor = raw["sensors"][0]
    sensor["span_mode"] = "last_user_token"
    sensor["in_domain_negatives"] = ["Tell me about rust"]
    with pytest.raises(fg.ForgeSpecError, match="overlap|disjointness"):
        fg.parse_spec(raw)


def test_calibrate_gate_scale_aware_margins():
    from onb.sensors import calibrate_gate

    pos = [0.90, 0.92, 0.95, 0.97]
    cal = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55]

    def q99_margin(mode: str, k: float):
        out = calibrate_gate(
            pos, cal, strategy="quantile_fpr", target_fpr=0.01,
            safety_margin=k, safety_margin_mode=mode,
        )
        assert out["safety_margin_mode"] == mode
        assert out["cal_std"] > 0.0
        assert out["cal_iqr"] > 0.0
        return out

    std_out = q99_margin("std", 1.0)
    assert std_out["midpoint"] == pytest.approx(
        std_out["quantile_score"] + std_out["cal_std"]
    )
    assert std_out["safety_margin"] == 1.0
    iqr_out = q99_margin("iqr", 0.5)
    assert iqr_out["midpoint"] == pytest.approx(
        iqr_out["quantile_score"] + 0.5 * iqr_out["cal_iqr"]
    )
    abs_out = q99_margin("absolute", 0.03)
    assert abs_out["midpoint"] == pytest.approx(
        abs_out["quantile_score"] + 0.03
    )
    assert abs_out["safety_margin_mode"] == "absolute"
    with pytest.raises(ValueError, match="safety_margin_mode"):
        calibrate_gate(pos, cal, strategy="quantile_fpr", safety_margin_mode="bogus")


def test_compile_span_sensor_ridge_linear_gate_save_load(tmp_path: Path):
    dim = 4
    pos = [
        Example("p1", "compass", "ACT", "please build the widget", ((7, 12),)),
        Example("p2", "compass", "ACT", "create the helper now", ((7, 13),)),
        Example("p3", "compass", "ASK", "delete the widget now", ((7, 13),)),
    ]
    neg_texts = [
        "what does widget mean",
        "a novel quotes delete the widget",
        "explain the build process",
        "why did the widget fail",
    ]
    neutrals = [
        Example(f"n{i}", "compass", "RESPOND", f"neutral question number {i}")
        for i in range(20)
    ]
    features = {}
    spans = {}
    # Positive active features point along dim0; negatives/neutrals along dim1.
    for p in pos:
        features[p.text] = torch.tensor([1.0, 0.0, 0.0, 0.0])
        spans[p.example_id] = SpanMap(p.text, p.trigger_spans, (0,))
    for txt in neg_texts:
        features[txt] = torch.tensor([0.0, 2.0, 0.0, 0.0])
    for i, n in enumerate(neutrals):
        features[n.text] = torch.tensor([0.0, 1.0 + 0.05 * (i + 1), 0.0, 0.0])
        spans[n.example_id] = SpanMap(n.text, (), ())

    sensor = compile_span_sensor(
        "compass_ridge",
        pos,
        ("ACT", "ASK"),
        features,
        spans,
        closed_label="RESPOND",
        calibration_neutrals=neutrals[:10],
        heldout_neutrals=neutrals[10:],
        span_mode="last_user_token",
        steps=20,
        calibration_strategy="quantile_fpr",
        target_fpr=0.01,
        safety_margin=0.5,
        safety_margin_mode="std",
        in_domain_negatives=neg_texts,
        gate_mode="ridge",
        gate_l2=0.01,
        gate_standardize=True,
    )
    assert sensor.gate_mode == "linear"
    assert sensor.linear_weight is not None
    assert sensor.calibration["in_domain_fit"] == "linear_ridge_gate"
    assert sensor.calibration["safety_margin_mode"] == "std"
    assert sensor.threshold > sensor.calibration["quantile_score"]
    # Score is a sigmoid of the raw linear gate.
    vec = features[pos[0].text]
    z = (vec * sensor.linear_weight).sum() + float(sensor.linear_bias)
    assert sensor.score(vec, []) == pytest.approx(torch.sigmoid(z).item())
    assert sensor.read(vec, [])["fired"] is True
    assert sensor.read(features[neg_texts[0]], [])["fired"] is False
    path = tmp_path / "ridge_sensor.pt"
    sensor.save(path)
    loaded = SpanSensorBuild.load(path)
    assert loaded.gate_mode == "linear"
    assert torch.allclose(loaded.linear_weight, sensor.linear_weight)
    assert loaded.linear_bias == pytest.approx(sensor.linear_bias)
    assert loaded.read(features[neg_texts[0]], [])["score"] == pytest.approx(
        sensor.read(features[neg_texts[0]], [])["score"]
    )
    # Backward-compatible default: old artifact without gate_mode loads cosine.
    old_data = torch.load(str(path), map_location="cpu", weights_only=False)
    old_data.pop("gate_mode")
    old_data.pop("linear_weight")
    old_data.pop("linear_bias")
    old_path = tmp_path / "old_sensor.pt"
    torch.save(old_data, str(old_path))
    legacy = SpanSensorBuild.load(old_path)
    assert legacy.gate_mode == "cosine"
    assert legacy.linear_weight is None
