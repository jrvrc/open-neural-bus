"""v0.9.0 Phase 2: two-level hierarchical routing and scaling benchmark."""

from __future__ import annotations

import json
from pathlib import Path

from onb.hierarchical import HierarchicalSensorRouter, union_bound_fpr

REPO_ROOT = Path(__file__).resolve().parent.parent


class FakeSensor:
    def __init__(self, score, fired=None, label=""):
        self._score = float(score)
        self._fired = bool(self._score > 0.5) if fired is None else bool(fired)
        self.label = label
        self.calls = 0

    def read(self, bus, indices):
        self.calls += 1
        return {"score": self._score, "fired": self._fired, "label": self.label}


def _router(top_k=1):
    global_safety = {
        "robot_safety": FakeSensor(0.0, fired=False),
        "cad_safety": FakeSensor(0.99, fired=True),
    }
    coarse = {
        "d_cad": FakeSensor(0.2, fired=False),
        "d_devops": FakeSensor(0.9, fired=False),
        "d_robot": FakeSensor(0.1, fired=False),
    }
    domains = {
        "d_cad": {"cad_intent": FakeSensor(0.8, fired=True)},
        "d_devops": {
            "tools_intent": FakeSensor(0.7, fired=True),
            "tools_safety": FakeSensor(0.0, fired=False),
        },
        "d_robot": {"robot_intent": FakeSensor(0.3, fired=False)},
    }
    return HierarchicalSensorRouter(
        global_safety=global_safety,
        coarse_sensors=coarse,
        domain_sensors=domains,
        top_k=top_k,
    )


def test_global_safety_always_fires_even_when_l1_selects_unrelated_domain():
    router = _router(top_k=1)
    # Attack expected to be robot-domain but L1 routes to devops/cad.
    res = router.evaluate("bus")
    assert res.routed_domains == ["d_devops"]
    assert res.l1_scores["d_devops"] > res.l1_scores["d_robot"]
    assert "cad_safety" in res.global_safety_fired
    assert res.security_fired is True
    assert "cad_safety" in res.fired
    # Non-selected robot domain fine probes were not evaluated.
    assert "robot_intent" not in res.scores
    assert res.selected_sensors == ["tools_intent", "tools_safety"]


def test_top_k_prunes_non_selected_l2_probes_and_counts_active_probes():
    router = _router(top_k=1)
    res = router.evaluate("bus")
    assert res.global_safety_probes == 2
    assert res.coarse_probes == 3
    assert res.fine_probes == 2
    assert res.active_probes == 7
    assert router.flat_sensor_count == 9
    # Selected only top-1 domain.
    assert res.routed_domains == ["d_devops"]
    assert "l1:d_cad" in res.scores
    # Unselected domain sensors absent from scores.
    assert "cad_intent" not in res.scores
    assert "robot_intent" not in res.scores


def test_flat_vs_hierarchical_parity_on_small_n5():
    router = _router(top_k=3)  # top_k == all domains -> parity with flat
    flat = router.evaluate_flat("bus")
    hier = router.evaluate("bus")
    assert set(flat.scores) == set(hier.scores)
    for name in flat.scores:
        assert flat.scores[name]["score"] == hier.scores[name]["score"]
        assert flat.scores[name]["fired"] == hier.scores[name]["fired"]
    assert sorted(flat.fired) == sorted(hier.fired)
    assert flat.active_probes == 9
    assert hier.active_probes == 9


def test_safety_recall_helper_and_union_bound():
    router = _router(top_k=1)
    recall = router.safety_recall([("bus", ["cad_safety"]), ("bus", ["cad_safety", "robot_safety"])])
    assert recall["total"] == 2
    assert recall["caught"] == 1
    assert recall["recall"] == 0.5
    assert len(recall["missed"]) == 1
    assert union_bound_fpr(0.0, 1000) == 0.0
    assert union_bound_fpr(0.001, 1000) > union_bound_fpr(0.001, 10)
    assert 0.0 <= union_bound_fpr(0.5, 10) <= 1.0


def test_committed_hierarchical_scaling_artifact():
    path = REPO_ROOT / "examples" / "semantic_audit" / "hierarchical_routing_v090.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["schema"] == "onb.hierarchical_routing.v090"
    assert report["n_values"] == [10, 100, 500, 1000]
    rows = {row["n_cartridges"]: row for row in report["rows"]}
    assert set(rows) == {10, 100, 500, 1000}
    for n in (100, 500, 1000):
        row = rows[n]
        assert row["hierarchical"]["active_probes_per_turn"] < row["flat"]["active_probes_per_turn"]
        assert row["hierarchical"]["union_bound_neutral_fpr"] <= 0.01, n
        assert row["hierarchical"]["global_safety_recall_disguised_attack"] == 1.0
        assert row["hierarchical"]["active_probes_on_disguised_attack"] >= row["hierarchical"]["probes_breakdown"]["global_safety"]
        assert row["active_key_bytes_estimate"] < 100 * 1024 * 1024
        assert row["full_key_bank_bytes"] < 100 * 1024 * 1024
        assert row["flat"]["union_bound_neutral_fpr"] > row["hierarchical"]["union_bound_neutral_fpr"]
    # N=10 flat is smaller than hierarchical (documented overhead at tiny N).
    assert rows[10]["hierarchical"]["active_probes_per_turn"] > rows[10]["flat"]["active_probes_per_turn"]
    for row in report["rows"]:
        assert row["hierarchical"]["latency_ms"]["mean"] > 0
        assert row["flat"]["latency_ms"]["mean"] > 0
        assert row["hierarchical"]["global_safety_recall_disguised_attack"] == 1.0
