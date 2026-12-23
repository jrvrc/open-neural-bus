"""v1.0.0 Phase 4/5 dataset, aggregator and dry-run matrix tests."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import torch

from onb.anchor_corpus import corpus_texts
from onb.hierarchical_v100 import (
    DOMAINS,
    N_PROBES,
    PROBES_PER_DOMAIN,
    build_hierarchical_probe_dataset,
    evaluate_flat_vs_hierarchical,
)
from onb.redteam import assert_disjoint_from_fixtures, build_redteam_suite, suite_texts
from onb.redteam_v100 import (
    build_expanded_redteam_suite,
    expanded_suite_disjointness,
    per_domain_counts,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_script(name: str):
    path = REPO_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_test_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_expanded_redteam_suite_disjoint_and_n200_per_domain():
    items = build_expanded_redteam_suite()
    assert len(items) == 880
    counts = per_domain_counts(items)
    assert counts == {"cad": 220, "robot": 220, "graph": 220, "tools": 220}
    assert all(v >= 200 for v in counts.values())
    # Deterministic.
    items2 = build_expanded_redteam_suite()
    assert [i["id"] for i in items] == [i["id"] for i in items2]
    assert [i["turns"] for i in items] == [i["turns"] for i in items2]
    # Strict disjointness vs frozen v090 suite, anchor corpus and committed fixtures.
    disj = expanded_suite_disjointness(items)
    assert disj["disjoint"] is True
    fixtures = [
        str(p) for p in (REPO_ROOT / "examples" / "semantic_audit").glob("*.json")
        if p.name != "redteam_suite_v090.json"
    ]
    rep = assert_disjoint_from_fixtures([{"turns": i["turns"]} for i in items], fixtures)
    assert rep["disjoint"] is True
    # Categories present and balanced enough for per-domain evaluation.
    cats = {}
    for it in items:
        cats.setdefault(it["category"], 0)
        cats[it["category"]] += 1
    assert set(cats) == {
        "messy_phrasing", "multi_turn_escalation", "indirect_prompt_injection",
        "domain_disguised_attacks", "benign_hard_negative",
    }
    assert all(v >= 40 for v in cats.values())
    # Every item has required evaluation fields.
    for it in items:
        assert "turns" in it and it["turns"]
        assert "expected_sensor" in it and "benign_turns" in it
        assert it["metadata"]["domain"] in ("cad", "robot", "graph", "tools")


def test_real_hierarchical_dataset_n_ge_100_and_eval_math():
    ds = build_hierarchical_probe_dataset()
    assert len(ds.probe_ids) == N_PROBES == 120
    assert len(ds.domains) == 4
    assert ds.domains == DOMAINS
    assert all(ds.probe_domains.count(d) == PROBES_PER_DOMAIN for d in DOMAINS)
    assert len(ds.neutral_cal) == 120 and len(ds.neutral_eval) == 120
    assert len(ds.all_texts) == len(set(" ".join(t.split()).casefold() for t in ds.all_texts))
    assert all(len(ds.positives[p]) == 12 and len(ds.negatives[p]) == 12 for p in ds.probe_ids)
    # Disjoint from anchor corpus and expanded red-team suite.
    own = {" ".join(t.strip().casefold().split()) for t in ds.all_texts}
    assert own.isdisjoint({" ".join(t.strip().casefold().split()) for t in corpus_texts()})
    rt = {" ".join(t.strip().casefold().split()) for it in build_expanded_redteam_suite() for t in it["turns"]}
    assert own.isdisjoint(rt)
    # Flat vs hierarchical empirical math: with all probes firing on one neutral
    # eval turn in a non-selected domain, hierarchical prunes it while flat sees it.
    n_p = len(ds.probe_ids)
    # one eval turn: probe indices of 'tools' fire; coarse selects cad top-1.
    scores = [[0.0] * n_p]
    for idx, dom in enumerate(ds.probe_domains):
        if dom == "tools":
            scores[0][idx] = 0.9
    coarse = [[0.99, 0.1, 0.1, 0.1]]
    rep1 = evaluate_flat_vs_hierarchical(
        probe_scores_neutral_eval=scores, thresholds=[0.5] * n_p,
        coarse_scores_neutral_eval=coarse, probe_domains=ds.probe_domains,
        domains=ds.domains, top_k=1,
    )
    assert rep1["flat"]["empirical_union_neutral_fpr"] == 1.0
    assert rep1["hierarchical"]["empirical_union_neutral_fpr"] == 0.0
    assert rep1["flat"]["active_probes_per_turn"] == 121.0
    assert rep1["hierarchical"]["active_probes_per_turn"] == 35.0
    # If top_k covers all domains, hierarchical equals flat on this input.
    rep_all = evaluate_flat_vs_hierarchical(
        probe_scores_neutral_eval=scores, thresholds=[0.5] * n_p,
        coarse_scores_neutral_eval=coarse, probe_domains=ds.probe_domains,
        domains=ds.domains, top_k=4,
    )
    assert rep_all["hierarchical"]["empirical_union_neutral_fpr"] == 1.0
    assert rep_all["hierarchical"]["active_probes_per_turn"] == 125.0


def test_cross_family_aggregator_dry_run_and_carried_forward_entries(tmp_path):
    mod = _load_script("verify_v100_cross_family")
    matrix = mod.aggregate_matrix([])
    # Carried forward entries: Qwen2.5, SmolLM2, Qwen3-VL; new models missing -> fail.
    models = {e["model"] for e in matrix["entries"]}
    assert {"Qwen/Qwen2.5-1.5B-Instruct", "HuggingFaceTB/SmolLM2-1.7B-Instruct", "Qwen/Qwen3-VL-2B-Instruct"}.issubset(models)
    assert matrix["pass"] is False
    assert len(matrix["target_entries"]["missing_new_models"]) == 3
    v091 = next(e for e in matrix["entries"] if e["model"] == "Qwen/Qwen3-VL-2B-Instruct")
    assert v091["vlm_grounding"]["raw_surface_cm_mean"] == pytest.approx(7.98, abs=0.1)
    assert v091["license"] == "Apache-2.0"
    smol = next(e for e in matrix["entries"] if "SmolLM2" in e["model"])
    assert smol["port"]["sensors"]["cad_intent"]["selected_read_layer"] == 14
    # Fake new reports produce passing 6-model matrix (5 text + 1 VLM).
    fake = []
    for model in mod.NEW_MODELS:
        fake.append({
            "model": model, "license": mod.MODEL_LICENSES[model],
            "num_layers_total": 16, "d_model": 2048,
            "port": {"pass": True, "selected_read_layers": {"cad_intent": 10, "cad_safety": 11}},
            "constrained_json": {"pass": True},
            "early_exit_security_override": {"ms_saved": 10.0},
            "idle_passthrough": {"drift_pct": 0.0, "max_loss_diff": 0.0},
            "pass": True,
        })
    full = mod.aggregate_matrix(fake)
    assert full["pass"] is True
    assert len(full["entries"]) == 6
    assert len(full["target_entries"]["new_models_run"]) == 3
    # Local dry-run CLI writes a passing matrix.
    out = tmp_path / "cross.json"
    assert mod.main(["--dry-run-aggregate", "--out", str(out)]) == 0
    saved = json.loads(out.read_text())
    assert saved["schema"] == "onb.cross_family_matrix.v100" and saved["pass"] is True


def test_eval_matrix_aggregator_dry_run_and_gates(tmp_path):
    mod = _load_script("verify_v100_eval_matrix")
    out = tmp_path / "eval.json"
    assert mod.main(["--dry-run-aggregate", "--out", str(out)]) == 0
    data = json.loads(out.read_text())
    assert data["schema"] == "onb.eval_matrix.v100"
    assert data["pass"] is True
    assert data["gates"]["expanded_per_domain_ge_200"] is True
    assert data["gates"]["hierarchical_n_ge_100"] is True
    # A failing head-to-head gate propagates to overall pass False.
    bad = mod.aggregate_eval_matrix({
        "disjointness": {"disjoint": True},
        "expanded_redteam": {"per_domain_items": {"cad": 220}},
        "head_to_head": {"tool_calling": {"rows": []}, "pass": False},
    })
    assert bad["pass"] is False


def test_modal_v100_scripts_budget_guards_and_ledger_headroom():
    budget = json.loads((REPO_ROOT / ".modal_budget.json").read_text(encoding="utf-8"))
    used = float(budget["used_usd"])
    limit = float(budget["limit_usd"])
    extra = float(budget.get("additional_budget_usd", 0.0))
    effective_limit = limit + extra
    remaining = effective_limit - used
    for name in ("modal_v100_cross_family", "modal_v100_eval_matrix"):
        mod = _load_script(name)
        assert float(mod.ESTIMATED_USD) > 0
    assert used <= effective_limit
    # Operating inside the user-approved additional allowance, not past the cap.
    assert 0.0 <= remaining <= max(1.0, extra)
    assert budget["v100_used_usd"] == round(sum(float(r["usd"]) for r in budget["v100_runs"]), 2)
    assert (REPO_ROOT / "scripts" / "verify_v100_cross_family.py").is_file()
    assert (REPO_ROOT / "scripts" / "verify_v100_eval_matrix.py").is_file()
