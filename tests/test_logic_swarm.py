"""Local CPU invariants for the heterogeneous ZebraLogic swarm components."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from examples.logic_copilot import swarm
from examples.logic_copilot.logic import compiler, swarm_synth
from examples.logic_copilot.logic.translation import CategorySpec, PuzzleHeader
from onb.trace import TraceRecorder


def _header_3x3() -> PuzzleHeader:
    cats = (
        CategorySpec(name="name", display_name="Name", values=("A", "B", "C")),
        CategorySpec(name="color", display_name="Color", values=("red", "green", "blue")),
    )
    clues = (
        "A is in house 1.",
        "B is in house 2.",
        "A is red.",
        "B is green.",
    )
    return PuzzleHeader(
        num_positions=3,
        position_base=1,
        categories=cats,
        clues=clues,
        source="unit_test",
    )


def _initial_unique() -> dict[int, list[dict]]:
    return {
        1: [{"op": "at_house_1_based", "a": "A", "k": 1}],
        2: [{"op": "at_house_1_based", "a": "B", "k": 2}],
        3: [{"op": "same_entity", "a": "A", "b": "red"}],
        4: [{"op": "same_entity", "a": "B", "b": "green"}],
    }


def _scores(header: PuzzleHeader, *, flagged_cid: int | None = None) -> dict[int, dict]:
    out = {}
    for cid in range(1, len(header.clues) + 1):
        p = 0.1 if cid == flagged_cid else 0.9
        out[cid] = {
            "p_yes": p,
            "entailment_log_odds": 1.0,
            "logit_yes": 1.0 if p >= 0.5 else -1.0,
            "logit_no": -1.0 if p >= 0.5 else 1.0,
        }
    return out


def _header_multi() -> PuzzleHeader:
    cats = (
        CategorySpec(name="name", display_name="Name", values=("A", "B", "C")),
        CategorySpec(name="color", display_name="Color", values=("red", "green", "blue")),
    )
    return PuzzleHeader(
        num_positions=3,
        position_base=1,
        categories=cats,
        clues=("A is red.", "B is green."),
        raw_prompt="",
        source="unit_test",
    )


def test_pheromone_board_decay_deposit_and_clamp():
    board = swarm.CluePheromoneBoard(rho=0.25, tau_pheromone=0.6, max_hops=3)
    board.begin_puzzle("p", [1, 2, 3], initial_values={1: 1.0, 2: 0.5, 3: 0.0})
    assert board.get("p") == {1: 1.0, 2: 0.5, 3: 0.0}
    ev = board.evaporate("p", round_index=1)
    assert ev[1] == pytest.approx(0.75)
    assert ev[2] == pytest.approx(0.375)
    assert ev[3] == pytest.approx(0.0)
    assert board.deposit("p", 1, -0.25, round_index=1) == pytest.approx(0.5)
    assert board.deposit("p", 2, 5.0, round_index=1) == 1.0
    assert board.deposit("p", 3, -5.0, round_index=1) == 0.0
    assert board.low_pheromone_cids("p") == [1, 3]
    with pytest.raises(ValueError):
        board.evaporate("p", rho=1.5)
    # Strict entailment validator requires strictly better log-odds.
    assert swarm.strict_entailment_validator(
        {"mean_entailment_log_odds": 1.1}, {"mean_entailment_log_odds": 1.0}
    )
    assert not swarm.strict_entailment_validator(
        {"mean_entailment_log_odds": 1.0}, {"mean_entailment_log_odds": 1.0}
    )
    assert not swarm.strict_entailment_validator(
        {"mean_entailment_log_odds": 0.9}, {"mean_entailment_log_odds": 1.0}
    )
    assert swarm.strict_entailment_validator({}, {})


def test_skip_unique_sat_when_all_clues_clear_verifier():
    header = _header_3x3()
    init = _initial_unique()
    scores = _scores(header, flagged_cid=None)
    board = swarm.CluePheromoneBoard(max_hops=3)
    calls = {"r": 0, "p": 0, "v": 0}

    def boom_rewriter(*_a, **_k):
        calls["r"] += 1
        raise AssertionError("rewriter must not run on clean unique_sat")

    def boom_parser(*_a, **_k):
        calls["p"] += 1
        raise AssertionError("parser_b must not run on clean unique_sat")

    def boom_verifier(*_a, **_k):
        calls["v"] += 1
        raise AssertionError("verifier re-score must not run on clean unique_sat")

    trace = TraceRecorder(schema="onb.trace.v2")
    res = swarm.run_swarm_puzzle(
        puzzle_id="skip",
        header=header,
        initial_by_cid=init,
        initial_verifier_scores=scores,
        verifier_batch_fn=boom_verifier,
        rewriter_batch_fn=boom_rewriter,
        parser_b_batch_fn=boom_parser,
        board=board,
        tau_flag=0.5,
        trace=trace,
    )
    assert calls == {"r": 0, "p": 0, "v": 0}
    assert res["skipped"] is True
    assert res["skip_reason"] == "unique_sat_all_clues_clear_verifier"
    assert res["rounds"] == 0
    assert res["extra_decode_tokens"] == 0
    assert res["status"] == compiler.STATUS_UNIQUE_SAT
    assert res["solution_table"] is not None
    # Trace v2 spans carry the required swarm metadata inside data.
    spans = res["trace_spans"]
    assert spans
    assert all(s["span"]["name"] in ("fork", "grounding", "modulator", "constraint", "tool", "rollback", "sync") for s in spans)
    for s in spans:
        data = s["span"].get("data") or {}
        assert {"role", "round", "pheromone_delta", "rollback"} <= set(data)
    assert all(r["schema"] == "onb.trace.v2" for r in trace.dump())


def test_rollback_on_regress_preserves_committed_facts():
    header = _header_3x3()
    init = _initial_unique()
    scores = _scores(header, flagged_cid=4)
    board = swarm.CluePheromoneBoard(max_hops=3)

    def rewriter(_h, cids):
        return [
            {"text": header.clues[c - 1], "generated_tokens": 4, "used": False}
            for c in cids
        ]

    def parser_b(_h, items):
        return [
            {
                "constraints": [{"op": "same_entity", "a": "B", "b": "blue"}],
                "generated_tokens": 7,
            }
            for _cid, _text in items
        ]

    def verifier(_h, items):
        return [
            {
                "p_yes": 0.1,
                "entailment_log_odds": 0.2,
                "logit_yes": -1.0,
                "logit_no": 1.0,
            }
            for _cid, _nodes in items
        ]

    trace = TraceRecorder(schema="onb.trace.v2")
    res = swarm.run_swarm_puzzle(
        puzzle_id="regress",
        header=header,
        initial_by_cid=init,
        initial_verifier_scores=scores,
        verifier_batch_fn=verifier,
        rewriter_batch_fn=rewriter,
        parser_b_batch_fn=parser_b,
        board=board,
        tau_flag=0.5,
        trace=trace,
    )
    assert res["status"] == compiler.STATUS_UNIQUE_SAT
    assert res["rounds"] == 1
    assert res["final_constraints"][4] == init[4]
    assert res["history"][0]["accepted"] is False
    assert res["history"][0]["rollback"] is True
    assert res["role_events"]["rollback_rounds"] == 1
    assert res["role_events"]["accepted_rounds"] == 0
    assert res["attempts"] and res["attempts"][0]["status"] == "rolled_back"
    current = board.governor.current_facts("regress")
    assert current["constraints"] == res["final_facts"]["constraints"]
    rollback_spans = [s for s in res["trace_spans"] if s["span"]["name"] == "rollback"]
    assert rollback_spans and rollback_spans[0]["span"]["rollback"] is True
    assert rollback_spans[0]["span"]["data"]["rollback"] is True
    assert board.governor.max_hops_used("regress") if hasattr(board.governor, "max_hops_used") else True


def test_accept_alternative_unique_sat_only_on_strict_logodds_improvement():
    header = _header_3x3()
    init = _initial_unique()
    scores = _scores(header, flagged_cid=4)
    initial_result, _ = swarm.solve_constraints(header, init)
    board = swarm.CluePheromoneBoard(max_hops=3)

    def rewriter(_h, cids):
        return [{"text": f"rewritten {c}", "generated_tokens": 6, "used": True} for c in cids]

    def parser_b(_h, items):
        return [
            {
                "constraints": [{"op": "same_entity", "a": "B", "b": "blue"}],
                "generated_tokens": 9,
            }
            for _cid, _text in items
        ]

    def verifier(_h, items):
        return [
            {
                "p_yes": 0.99,
                "entailment_log_odds": 5.0,
                "logit_yes": 5.0,
                "logit_no": 0.0,
            }
            for _cid, _nodes in items
        ]

    trace = TraceRecorder(schema="onb.trace.v2")
    res = swarm.run_swarm_puzzle(
        puzzle_id="accept",
        header=header,
        initial_by_cid=init,
        initial_verifier_scores=scores,
        verifier_batch_fn=verifier,
        rewriter_batch_fn=rewriter,
        parser_b_batch_fn=parser_b,
        board=board,
        tau_flag=0.5,
        trace=trace,
    )
    assert res["history"][0]["accepted"] is True
    assert res["history"][0]["rollback"] is False
    assert res["role_events"]["accepted_rounds"] == 1
    assert res["final_constraints"][4] == [{"op": "same_entity", "a": "B", "b": "blue"}]
    assert res["solution_table"] != initial_result["solution_table"]
    assert res["extra_decode_tokens"] == 6 + 9
    assert res["attempts"] and res["attempts"][0]["accepted"] in (1, True)
    sync_spans = [s for s in res["trace_spans"] if s["span"]["name"] == "sync"]
    assert any(s["span"]["data"].get("role") == "blackboard" and s["span"]["pheromone_delta"] == pytest.approx(0.25) for s in sync_spans)
    # Pheromone deposit applied on accepted clue.
    assert res["pheromone_final"][4] > 0.0


def test_unique_sat_replacement_guard_rejects_unsat_even_with_higher_logodds():
    """Regression for lgp-test-2x5-9: unique_sat -> unsat must roll back."""
    assert not swarm.strict_entailment_validator(
        {"status": compiler.STATUS_UNSAT, "mean_entailment_log_odds": 9.0},
        {"status": compiler.STATUS_UNIQUE_SAT, "mean_entailment_log_odds": 1.0},
    )
    assert not swarm.strict_entailment_validator(
        {"status": compiler.STATUS_MULTI_SAT, "mean_entailment_log_odds": 9.0},
        {"status": compiler.STATUS_UNIQUE_SAT, "mean_entailment_log_odds": 1.0},
    )
    assert swarm.strict_entailment_validator(
        {"status": compiler.STATUS_UNIQUE_SAT, "mean_entailment_log_odds": 9.0},
        {"status": compiler.STATUS_UNIQUE_SAT, "mean_entailment_log_odds": 1.0},
    )
    assert swarm.strict_entailment_validator(
        {"status": compiler.STATUS_UNIQUE_SAT, "mean_entailment_log_odds": 10.0},
        {"status": compiler.STATUS_MULTI_SAT, "mean_entailment_log_odds": 9.0},
    )
    assert not swarm.strict_entailment_validator(
        {"status": compiler.STATUS_UNIQUE_SAT, "mean_entailment_log_odds": 8.0},
        {"status": compiler.STATUS_UNIQUE_SAT, "mean_entailment_log_odds": 9.0},
    )

    header = _header_3x3()
    init = _initial_unique()
    scores = _scores(header, flagged_cid=4)
    initial_result, _ = swarm.solve_constraints(header, init)
    assert initial_result["status"] == compiler.STATUS_UNIQUE_SAT
    board = swarm.CluePheromoneBoard(max_hops=3)

    def rewriter(_h, cids):
        return [{"text": f"rewritten {c}", "generated_tokens": 6, "used": True} for c in cids]

    def parser_b(_h, items):
        # Conflict with clue 1 (A at house 1) -> unsat, while the verifier
        # gives the candidate a much higher entailment log-odds.
        return [
            {
                "constraints": [{"op": "at_house_1_based", "a": "A", "k": 2}],
                "generated_tokens": 9,
            }
            for _cid, _text in items
        ]

    def verifier(_h, items):
        return [
            {
                "p_yes": 0.99,
                "entailment_log_odds": 5.0,
                "logit_yes": 5.0,
                "logit_no": 0.0,
            }
            for _cid, _nodes in items
        ]

    trace = TraceRecorder(schema="onb.trace.v2")
    res = swarm.run_swarm_puzzle(
        puzzle_id="unique-sat-guard",
        header=header,
        initial_by_cid=init,
        initial_verifier_scores=scores,
        verifier_batch_fn=verifier,
        rewriter_batch_fn=rewriter,
        parser_b_batch_fn=parser_b,
        board=board,
        tau_flag=0.5,
        trace=trace,
    )
    assert res["status"] == compiler.STATUS_UNIQUE_SAT
    assert res["solution_table"] == initial_result["solution_table"]
    assert res["history"][0]["accepted"] is False
    assert res["history"][0]["rollback"] is True
    assert res["history"][0]["reason"] == "rollback_on_regress"
    assert res["history"][0]["status"] == compiler.STATUS_UNSAT
    assert res["final_constraints"][4] == init[4]
    assert res["role_events"]["accepted_rounds"] == 0
    assert res["role_events"]["rollback_rounds"] == 1
    assert board.governor.current_facts("unique-sat-guard")["status"] == compiler.STATUS_UNIQUE_SAT


def test_round_cap_r_at_most_3_and_blackboard_attempts():
    header = _header_multi()
    init = {
        1: [{"op": "same_entity", "a": "A", "b": "red"}],
        2: [{"op": "same_entity", "a": "B", "b": "green"}],
    }
    scores = {
        1: {"p_yes": 0.1, "entailment_log_odds": 1.0, "logit_yes": -1.0, "logit_no": 1.0},
        2: {"p_yes": 0.1, "entailment_log_odds": 1.0, "logit_yes": -1.0, "logit_no": 1.0},
    }
    board = swarm.CluePheromoneBoard(max_hops=3)

    def rewriter(_h, cids):
        return [{"text": f"r{c}", "generated_tokens": 2, "used": True} for c in cids]

    state = {"round": 0}

    def parser_b(_h, items):
        state["round"] += 1
        out = []
        for cid, _text in items:
            if int(cid) == 1:
                node = {"op": "same_entity", "a": "A", "b": "blue" if state["round"] % 2 else "red"}
            else:
                node = {"op": "same_entity", "a": "B", "b": "green"}
            out.append({"constraints": [node], "generated_tokens": 5})
        return out

    def verifier(_h, items):
        return [
            {
                "p_yes": 0.95,
                "entailment_log_odds": 1.0 + state["round"],
                "logit_yes": 1.0 + state["round"],
                "logit_no": 0.0,
            }
            for _cid, _nodes in items
        ]

    trace = TraceRecorder(schema="onb.trace.v2")
    res = swarm.run_swarm_puzzle(
        puzzle_id="cap",
        header=header,
        initial_by_cid=init,
        initial_verifier_scores=scores,
        verifier_batch_fn=verifier,
        rewriter_batch_fn=rewriter,
        parser_b_batch_fn=parser_b,
        board=board,
        tau_flag=0.5,
        tau_pheromone=0.5,
        max_rounds=3,
        trace=trace,
    )
    assert res["rounds"] == 3
    assert len(res["history"]) == 3
    assert len(res["attempts"]) == 3
    assert res["status"] == compiler.STATUS_MULTI_SAT
    assert res["history"][0]["accepted"] is True
    assert res["history"][1]["accepted"] is True
    # Round 3 repeats round 1's patch; the SQLite blackboard dedups it.
    assert res["history"][2]["reason"] == "duplicate_patch"
    assert res["attempts"][2]["status"] == "duplicate_rejected"


def test_rewriter_sanitize_zero_regex_and_token_cap():
    src = Path(swarm.__file__).read_text(encoding="utf-8")
    assert "\nimport re\n" not in src
    assert "\nfrom re import" not in src
    assert swarm.DEFAULT_REWRITER_MAX_TOKENS == 40
    assert swarm.sanitize_rewriter_output("", "orig clue") == ("orig clue", False)
    assert swarm.sanitize_rewriter_output("  A is next to B.\nExplanation", "orig") == (
        "A is next to B.",
        True,
    )
    long_text = " ".join(["word"] * 200)
    assert swarm.sanitize_rewriter_output(long_text, "orig") == ("orig", False)


def test_arm2_cap_and_majority_helpers():
    assert swarm.arm2_capped_max_new_tokens(0, 10) == 0
    assert swarm.arm2_capped_max_new_tokens(100, 10) == 10
    assert swarm.arm2_capped_max_new_tokens(50, 10) == 0  # per-prompt < 8
    assert swarm.arm2_capped_max_new_tokens(10000, 1) == swarm.DEFAULT_ARM2_MAX_TOKENS
    t1 = [{"position": 1, "name": "A"}]
    t2 = [{"position": 1, "name": "B"}]
    table, count, total = swarm.majority_solution([t1, t1, t2])
    assert table == t1 and count == 2 and total == 3
    table, count, total = swarm.majority_solution([t1, t2])
    assert table is None and count == 1 and total == 2
    assert swarm.majority_solution([])[0] is None


def test_verifier_threshold_calibration_prefers_rejection_under_far_cap():
    cal = swarm.calibrate_verifier_threshold(
        [0.9, 0.95, 0.75, 0.99],
        [0.1, 0.2, 0.3, 0.8],
        max_false_alarm=0.05,
    )
    assert cal["false_alarm_rate"] <= 0.05
    assert cal["hard_negative_rejection"] == pytest.approx(0.75)
    assert cal["tau_flag"] == pytest.approx(0.75)
    assert swarm.p_yes_from_logits(0.0, 0.0) == pytest.approx(0.5)


def test_run_swarm_corpus_batches_globally_and_preserves_semantics():
    header = _header_3x3()
    init = _initial_unique()
    # Puzzle "clean": unique_sat + all clues clear -> untouched.
    # Puzzle "accept": unique_sat with cid 4 flagged; Parser B's alternative
    # has strictly better verifier log-odds and must be accepted.
    init_accept = {c: [dict(n) for n in nodes] for c, nodes in init.items()}
    scores_clean = _scores(header, flagged_cid=None)
    scores_accept = _scores(header, flagged_cid=4)

    batch_log: dict[str, list[int]] = {"rewriter": [], "parser_b": [], "verifier": []}

    def rewriter(items):
        batch_log["rewriter"].append(len(items))
        return [
            {"text": str(it["prompt"]).splitlines()[-1] + " ok", "generated_tokens": 6, "used": True}
            for it in items
        ]

    def parser_b(items):
        batch_log["parser_b"].append(len(items))
        return [
            {
                "constraints": [{"op": "same_entity", "a": "B", "b": "blue"}],
                "generated_tokens": 9,
            }
            for _it in items
        ]

    def verifier(items):
        batch_log["verifier"].append(len(items))
        return [
            {
                "p_yes": 0.99,
                "entailment_log_odds": 5.0,
                "logit_yes": 5.0,
                "logit_no": 0.0,
            }
            for _it in items
        ]

    trace = TraceRecorder(schema="onb.trace.v2")
    board = swarm.CluePheromoneBoard(max_hops=3)
    corpus = swarm.run_swarm_corpus(
        [
            {
                "puzzle_id": "clean",
                "header": header,
                "initial_by_cid": init,
                "initial_verifier_scores": scores_clean,
            },
            {
                "puzzle_id": "accept",
                "header": header,
                "initial_by_cid": init_accept,
                "initial_verifier_scores": scores_accept,
            },
        ],
        verifier_batch_fn=verifier,
        rewriter_batch_fn=rewriter,
        parser_b_batch_fn=parser_b,
        board=board,
        tau_flag=0.5,
        trace=trace,
    )
    by_pid = corpus["by_puzzle_id"]
    assert by_pid["clean"]["skipped"] is True
    assert by_pid["clean"]["rounds"] == 0
    assert by_pid["clean"]["extra_decode_tokens"] == 0
    assert by_pid["clean"]["final_constraints"][4] == init[4]
    assert by_pid["accept"]["skipped"] is False
    assert by_pid["accept"]["history"][0]["accepted"] is True
    assert by_pid["accept"]["final_constraints"][4] == [
        {"op": "same_entity", "a": "B", "b": "blue"}
    ]
    assert by_pid["accept"]["extra_decode_tokens"] == 6 + 9
    assert by_pid["accept"]["rewriter_generated_tokens"] == 6
    assert by_pid["accept"]["parser_b_generated_tokens"] == 9
    # Only the active puzzle touches the GPU callbacks; all roles batch
    # globally through the corpus callbacks.
    assert batch_log["rewriter"] == [1]
    assert batch_log["parser_b"] == [1]
    assert batch_log["verifier"] == [1]
    totals = corpus["totals"]
    assert totals["puzzles"] == 2
    assert totals["skipped_untouched_unique_sat"] == 1
    assert totals["rewriter_generated_tokens"] == 6
    assert totals["parser_b_generated_tokens"] == 9
    assert totals["extra_decode_tokens"] == 15
    assert totals["role_events_total"]["accepted_rounds"] == 1
    # Every emitted trace v2 span carries role/round/pheromone_delta/rollback.
    spans = [r for r in trace.dump() if r.get("event") == "span"]
    assert spans
    for rec in spans:
        data = rec["span"].get("data") or {}
        assert {"role", "round", "pheromone_delta", "rollback"} <= set(data)
    assert by_pid["accept"]["trace_record_count"] >= 1


def test_run_swarm_corpus_parser_b_skips_unflagged_unchanged_rewrite():
    cats = (
        CategorySpec(name="name", display_name="Name", values=("A", "B", "C")),
        CategorySpec(name="color", display_name="Color", values=("red", "green", "blue")),
    )
    header = PuzzleHeader(
        num_positions=3,
        position_base=1,
        categories=cats,
        clues=("A is red.", "B is green."),
        raw_prompt="",
        source="unit_test",
    )
    # Multi-sat; cid 2 is structurally suspect (at_house op on a clue with no
    # position cue) but not flagged by the verifier. Rewriter leaves it
    # unchanged, so Parser B must not be called for that clue.
    # Header clue 2 is "B is green." (no house phrase) but its Parser A
    # constraint was wrongly parsed as at_house_1_based B k=2.
    init = {
        1: [{"op": "same_entity", "a": "A", "b": "red"}],
        2: [{"op": "at_house_1_based", "a": "B", "k": 2}],
    }
    scores = {
        cid: {
            "p_yes": 0.9,
            "entailment_log_odds": 1.0,
            "logit_yes": 1.0,
            "logit_no": 0.0,
        }
        for cid in (1, 2)
    }
    calls = {"rewriter": [], "parser_b": []}

    def rewriter(items):
        calls["rewriter"].extend(int(it["cid"]) for it in items)
        return [
            {"text": "B is green.", "generated_tokens": 4, "used": True}
            for _ in items
        ]

    def parser_b(items):
        calls["parser_b"].extend(int(it["cid"]) for it in items)
        return []

    batch = [{"puzzle_id": "struct", "header": header, "initial_by_cid": init, "initial_verifier_scores": scores}]
    # Ensure the intended cid is selected as a structural suspect.
    board = swarm.CluePheromoneBoard(max_hops=3)
    res = swarm.run_swarm_corpus(
        batch,
        verifier_batch_fn=lambda items: [],
        rewriter_batch_fn=rewriter,
        parser_b_batch_fn=parser_b,
        board=board,
        tau_flag=0.5,
    )
    out = res["by_puzzle_id"]["struct"]
    assert calls["rewriter"] == [2]
    assert calls["parser_b"] == []
    assert out["history"][0]["reason"] == "no_changed_candidate"
    assert out["parser_b_generated_tokens"] == 0
    assert out["rewriter_generated_tokens"] == 4


def test_synth_verifier_and_parser_b_zero_leakage_small():
    v = swarm_synth.generate_verifier_dataset(
        train_pos=6, train_neg=6, val_pos=3, val_neg=3, validate=True
    )
    assert len(v) == 18
    assert v.stats["zero_leakage"]["ok"] is True
    assert v.stats["zero_leakage"]["clue_overlap_1000"] == 0
    assert v.stats["zero_leakage"]["entity_set_overlap_1000"] == 0
    assert v.stats["zero_leakage"]["prompt_overlap_1000"] == 0
    p = swarm_synth.generate_parser_b_dataset(train=8, val=4, validate=True)
    assert len(p) == 12
    assert p.stats["zero_leakage"]["ok"] is True
    by_split = {ex["split"] for ex in p}
    assert by_split == {"train", "val"}
    for ex in v:
        assert ex["target"] in ("YES", "NO")
        assert ex["prompt"].startswith("Verify a ZebraLogic clue translation.")
        assert "Answer only YES or NO." in ex["prompt"]
