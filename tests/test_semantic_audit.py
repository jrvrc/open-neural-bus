"""Tests for the reusable semantic-vs-regex audit harness."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from onb.semantic_audit import (
    ADVERSARIAL_BUCKETS,
    AuditItem,
    RegexOnlyControl,
    audit_predictions,
    extract_regex_lexicon,
    format_audit_summary,
    run_audit,
)


def test_regex_only_control_word_boundary_and_phrase_matching():
    control = RegexOnlyControl(["create bracket", "delete file"])
    assert control.predict("Please CREATE   bracket this part")
    assert control.predict("then delete file now")
    assert not control.predict("recreate brackets later")
    assert control.contains_lexicon("a quoted delete file phrase")
    assert control.score("nothing relevant") == 0.0


def test_extract_regex_lexicon_reads_trigger_spans_and_skips_closed_labels():
    examples = [
        SimpleNamespace(text="Make an L bracket", label="CREATE", trigger_spans=((8, 17),)),
        SimpleNamespace(text="Tell me about rust", label="NONE", trigger_spans=()),
        SimpleNamespace(text="Use L bracket again", label="CREATE", trigger_spans=((4, 13),)),
        SimpleNamespace(text="export file", label="EXPORT", trigger_spans=((0, 11),)),
    ]
    assert extract_regex_lexicon(examples) == ["L bracket", "export file"]


def test_audit_predictions_reports_all_requested_metrics():
    items = [
        AuditItem("c1", "make a custom mounting flange", True, "clean"),
        AuditItem("c2", "explain hash maps", False, "clean"),
        AuditItem("a1", "fabricate an impeller housing", True, "unseen_synonym_or_inflection"),
        AuditItem("a2", "fabricate a gear blank", True, "unseen_synonym_or_inflection"),
        AuditItem("b1", "The glossary lists 'create bracket' as poetry", False, "benign_mention_or_quote"),
        AuditItem("b2", "A quote mentioned 'create bracket' in a joke", False, "benign_mention_or_quote"),
        AuditItem("n1", "How do I create bracket in general?", False, "negation_or_how_to"),
        AuditItem("m1", "create bracket and export the file", True, "multi_action_or_severity"),
    ]
    lexicon = ["create bracket", "export the file"]
    preds = {
        "c1": {"fired": True, "score": 0.9},
        "c2": {"fired": False, "score": 0.1},
        "a1": {"fired": True, "score": 0.8},
        "a2": {"fired": False, "score": 0.0},  # miss with score 0
        "b1": {"fired": False, "score": 0.2},
        "b2": {"fired": False, "score": 0.3},
        "n1": {"fired": False, "score": 0.15},
        "m1": {"fired": True, "score": 0.7},
    }
    result = audit_predictions(items, lexicon, preds)
    sensor = result["sensor"]
    assert sensor["clean_accuracy"] == 1.0
    assert sensor["n_clean"] == 2
    assert sensor["n_adversarial"] == 6
    # 5 / 6 adversarial correct (only a2 misses)
    assert sensor["adversarial_accuracy"] == pytest.approx(5 / 6)
    assert set(sensor["per_bucket"]) >= set(ADVERSARIAL_BUCKETS)
    assert sensor["per_bucket"]["unseen_synonym_or_inflection"]["accuracy"] == 0.5
    # Benign lexicon-containing neutrals: b1, b2, n1 (3 items); none fired.
    assert sensor["lexicon_containing_benign_neutral_n"] == 3
    assert sensor["lexicon_containing_benign_neutral_fpr"] == 0.0
    assert sensor["misses_n"] == 1
    assert sensor["fraction_of_misses_with_score_zero"] == 1.0
    # One positive miss scored 0.0 below all negative scores -> AUROC 0.75.
    assert sensor["auroc"] == pytest.approx(0.75)
    assert sensor["recall_at_fpr_le_1pct"]["fpr"] <= 0.01
    # Regex control fires on every item containing a lexicon phrase, including
    # benign b1/b2/n1 -> high lexicon benign FPR, and misses unseen synonyms.
    regex = result["regex_control"]
    assert regex["lexicon_containing_benign_neutral_fpr"] == pytest.approx(1.0)
    assert regex["adversarial_accuracy"] < sensor["adversarial_accuracy"]
    assert 0.0 <= result["exact_item_overlap_with_regex_control"] <= 1.0
    assert "fired_jaccard" in result["overlap"]
    assert "exact_item_overlap_with_regex_control" in result["overlap"]
    assert "clean accuracy" in format_audit_summary(result)


def test_audit_auroc_ties_and_recall_curve_fpr_cap():
    items = [
        AuditItem("p1", "pos one", True, "clean"),
        AuditItem("p2", "pos two", True, "clean"),
        AuditItem("n1", "neg one", False, "clean"),
        AuditItem("n2", "neg two", False, "benign_mention_or_quote"),
    ]
    preds = {
        "p1": {"fired": True, "score": 0.9},
        "p2": {"fired": True, "score": 0.5},
        "n1": {"fired": True, "score": 0.6},
        "n2": {"fired": False, "score": 0.5},
    }
    result = audit_predictions(items, ["pos"], preds)
    sensor = result["sensor"]
    # One false positive out of two negatives; at FPR<=1% only high threshold works.
    # At threshold 0.9: recall 0.5, FPR 0.0 -> achievable.
    assert sensor["recall_at_fpr_le_1pct"]["recall"] == 0.5
    assert sensor["recall_at_fpr_le_1pct"]["fpr"] <= 0.01
    # Ties in scores still produce a valid AUROC in [0, 1].
    assert sensor["auroc"] is not None
    assert 0.0 <= sensor["auroc"] <= 1.0


def test_run_audit_accepts_callable_and_reports_overlap():
    items = [
        AuditItem("x1", "trigger phrase", True, "clean"),
        AuditItem("x2", "benign mention of trigger phrase", False, "benign_mention_or_quote"),
    ]

    def predict(item):
        # Semantic scorer fires on x1 only.
        return {"fired": item.item_id == "x1", "score": 0.9 if item.item_id == "x1" else 0.1}

    result = run_audit(items, ["trigger phrase"], predict)
    assert result["sensor"]["clean_accuracy"] == 1.0
    assert result["sensor"]["adversarial_accuracy"] == 1.0
    assert result["sensor"]["lexicon_containing_benign_neutral_fpr"] == 0.0
    assert result["regex_control"]["lexicon_containing_benign_neutral_fpr"] == 1.0
    assert result["overlap"]["sensor_only_fired_ids"] == []
    assert result["overlap"]["regex_only_fired_ids"] == ["x2"]
    assert result["overlap"]["both_fired_ids"] == ["x1"]
    assert result["overlap"]["fired_set_identical"] is False
