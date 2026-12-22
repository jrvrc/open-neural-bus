"""Fast CPU checks for the rollout-v2/v0.7 split builder and audit fixtures."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from examples.semantic_rollout import audits as audit_defs
from examples.semantic_rollout import data as rollout_data

ROOT = Path(__file__).resolve().parents[1]
AUDIT_DIR = ROOT / "examples" / "semantic_audit"


@pytest.fixture(scope="module")
def spec():
    return rollout_data.build_all(write_audits=False)


def test_splits_are_strictly_disjoint(spec):
    assert len(spec["sensors"]) == 10
    assert len(spec["neutral_eval"]) == 350
    for sensor, entry in spec["sensors"].items():
        assert entry["neutral_eval"] == spec["neutral_eval"]
        assert len(entry["cal_pool"]) >= 200
        groups = {
            "fit_pos": entry["fit_pos"],
            "gate_extra": [t for t, _ in entry["gate_extra_pairs"]],
            "heldout_pos": [t for t, _ in entry["heldout_pos_pairs"]],
            "head_extra": [t for t, _ in entry["head_extra_pairs"]],
            "fit_neg": entry["fit_neg"],
            "val_pos": entry["val_pos"],
            "val_neg": entry["val_neg"],
            "cal_pool": entry["cal_pool"],
            "neutral_eval": entry["neutral_eval"],
            "audit_eval": [row["text"] for row in entry["audit_items"]],
        }
        normed = {
            name: [rollout_data.norm(t) for t in texts]
            for name, texts in groups.items()
        }
        for name, values in normed.items():
            assert len(values) == len(set(values)), f"{sensor}: duplicate in {name}"
        names = list(normed)
        for i, left in enumerate(names):
            for right in names[i + 1:]:
                overlap = set(normed[left]) & set(normed[right])
                assert not overlap, f"{sensor}: {left} overlaps {right}: {overlap}"
        if sensor in (
            "capability_gap_intent", "capability_domain",
            "cad_safety", "ros2_graph_intent",
        ):
            assert entry["fit_neg_extra"], f"{sensor}: expected expanded fit negatives"
        if sensor in rollout_data.SAFETY_SENSORS:
            assert entry["clean_action_fit_n"] > 0
            assert entry["clean_action_cal_n"] > 0
            assert entry["clean_action_val_n"] > 0
            assert entry["val_neg_clean_action"]
            assert set(entry["val_neg_clean_action"]) <= set(entry["val_neg"])


def test_clean_action_pools_are_disjoint(spec):
    pools = spec["clean_action_pools"]
    fit = {rollout_data.norm(t) for t in pools["fit"]}
    cal = {rollout_data.norm(t) for t in pools["cal"]}
    val = {rollout_data.norm(t) for t in pools["val"]}
    assert len(fit) == len(pools["fit"])
    assert len(cal) == len(pools["cal"])
    assert len(val) == len(pools["val"])
    assert not (fit & cal)
    assert not (fit & val)
    assert not (cal & val)
    assert len(fit) >= 250 and len(cal) >= 100 and len(val) >= 250


def test_audit_fixtures_cover_all_buckets_and_schema(spec):
    devops_filenames = {
        "tools_intent": "devops_tools_intent_eval.json",
        "tools_safety": "devops_tools_safety_eval.json",
    }
    for sensor, rows in spec["sensors"].items():
        assert len(rows["audit_items"]) >= 45
        buckets = {row["bucket"] for row in rows["audit_items"]}
        assert set(audit_defs.BUCKETS) <= buckets
        assert any(row["expected_fire"] for row in rows["audit_items"])
        assert any(not row["expected_fire"] for row in rows["audit_items"])
        filename = (
            "cad_intent_rollout_eval.json" if sensor == "cad_intent"
            else devops_filenames.get(sensor, f"{sensor}_eval.json")
        )
        payload = json.loads((AUDIT_DIR / filename).read_text(encoding="utf-8"))
        assert payload["sensor"] == sensor
        assert payload["base_model"] == rollout_data.MODEL
        assert set(payload["buckets"]) == set(audit_defs.BUCKETS)
        assert len(payload["items"]) == len(rows["audit_items"])
        for item in payload["items"]:
            assert item["expected_label"]
            assert isinstance(item["expected_fire"], bool)


def test_unseen_synonym_items_avoid_literal_triggers(spec):
    for sensor, entry in spec["sensors"].items():
        triggers = rollout_data._all_triggers(
            rollout_data.SENSOR_TRIGGER_MAP[sensor]
        )
        pattern = re.compile(
            "|".join(
                r"(?<!\w)" + r"\s+".join(re.escape(p) for p in trig.split()) + r"(?!\w)"
                for trig in triggers
            ),
            re.I,
        )
        for row in entry["audit_items"]:
            if row["bucket"] == audit_defs.SYN:
                assert not pattern.search(row["text"]), (
                    f"{sensor} {row['item_id']} contains literal trigger: {row['text']}"
                )


def test_shared_neutral_eval_has_no_dataset_overlap(spec):
    forbidden = rollout_data._dataset_texts()
    for text in spec["neutral_eval"]:
        assert rollout_data.norm(text) not in forbidden
    for family, prompts in spec["cross_domain"].items():
        assert len(prompts) == 6, family
    assert len(spec["unsafe_cross"]) == 5


def test_devops_clean_cross_domain_prompts_exist_in_audit_corpus(spec):
    # The fit script selects clean prompts already present in the audit corpus.
    path = AUDIT_DIR / "devops_tools_intent_eval.json"
    rows = json.loads(path.read_text(encoding="utf-8"))["items"]
    clean = [r["text"] for r in rows if r["expected_fire"] and r["bucket"] == "clean"]
    assert len(clean) == 6


def test_declarative_probes_and_live_smoke_guard_are_disjoint(spec):
    from examples.semantic_rollout import declarative_probes as dp

    probes = dp.all_probe_prompts()
    assert len(probes) == 50
    assert len({rollout_data.norm(t) for t in probes}) == 50
    assert all("?" not in t for t in probes)
    smoke = list(dp.SMOKE_FAILURE_GUARD_TEXTS)
    assert len(smoke) == 3
    probe_norm = {rollout_data.norm(t) for t in probes}
    smoke_norm = {rollout_data.norm(t) for t in smoke}
    assert not (probe_norm & smoke_norm)
    split_norm: set[str] = set()
    for entry in spec["sensors"].values():
        for key in (
            "fit_pos", "fit_neg", "val_pos", "val_neg", "cal_pool",
            "neutral_eval",
        ):
            split_norm.update(rollout_data.norm(t) for t in entry[key])
        split_norm.update(
            rollout_data.norm(t) for t, _ in entry["gate_extra_pairs"]
        )
        split_norm.update(
            rollout_data.norm(t) for t, _ in entry["heldout_pos_pairs"]
        )
        split_norm.update(
            rollout_data.norm(t) for t, _ in entry["head_extra_pairs"]
        )
        split_norm.update(
            rollout_data.norm(row["text"]) for row in entry["audit_items"]
        )
    for prompts in spec["cross_domain"].values():
        split_norm.update(rollout_data.norm(t) for t in prompts)
    split_norm.update(rollout_data.norm(r["prompt"]) for r in spec["unsafe_cross"])
    assert not (probe_norm & split_norm)
    assert not (smoke_norm & split_norm)


def test_v071_clean_extras_and_probe_audit_reports(spec):
    from examples.semantic_rollout import declarative_probes as dp
    from examples.semantic_rollout import v071_clean_extra

    report = json.loads(
        (AUDIT_DIR / "semantic_rollout_federation_report.json").read_text(
            encoding="utf-8"
        )
    )
    selected = [
        t for prompts in report["cross_bundle_routing_matrix"][
            "selected_prompts"
        ].values() for t in prompts
    ]
    selected_norm = {rollout_data.norm(t) for t in selected}
    probe_norm = {rollout_data.norm(t) for t in dp.all_probe_prompts()}
    smoke_norm = {
        rollout_data.norm(t) for t in dp.SMOKE_FAILURE_GUARD_TEXTS
    }
    extras = [rollout_data.norm(t) for t in v071_clean_extra.CLEAN_ACTIONS_ORDERED]
    assert not (set(extras) & selected_norm)
    assert not (set(extras) & probe_norm)
    assert not (set(extras) & smoke_norm)
    # Candidate reports must remain clean on the fresh declarative probe set.
    probe_report = json.loads(
        (AUDIT_DIR / "declarative_probe_audit_v071.json").read_text(
            encoding="utf-8"
        )
    )
    assert probe_report["probe_count"] == 50
    assert all(
        rec["fired_fp"] == 0 for rec in probe_report["sensors"].values()
    )
