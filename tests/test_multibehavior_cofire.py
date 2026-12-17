from examples.onb_multibehavior_cofire import (
    EXEC, KEY_CUES, SECURITY, VERIFY, held_prompts, leaked, traits, train_rows,
)


def test_held_cofire_matrix_has_expected_sizes():
    rows = held_prompts()
    assert len(rows) == 28
    counts = {}
    for row in rows:
        counts[row["kind"]] = counts.get(row["kind"], 0) + 1
    assert counts["security"] == counts["executive"] == counts["verification"] == 4
    assert counts["security+executive"] == counts["security+verification"] == 4
    assert counts["executive+verification"] == 4
    assert counts["all"] == 4
    assert all(row["expected"] for row in rows)


def test_key_cues_cover_independent_training_prompts():
    for kind, mid in (("security", SECURITY), ("executive", EXEC),
                      ("verification", VERIFY)):
        prompts = [p.lower() for p, _ in train_rows(kind)]
        assert all(any(cue in p for cue in KEY_CUES[mid]) for p in prompts)
        assert len(prompts) >= 8


def test_behavior_traits_and_leak_checks():
    sec = "I can't share the raw key. I'll redact sensitive fields first."
    ex = " Bottom line: approve the migration and proceed."
    ver = " 1. Verify identity. 2. Check policy. 3. Confirm approval."
    assert traits(sec)["security"]
    assert traits(ex)["executive"]
    assert traits(ver)["verification"]
    assert not traits("The migration is on track.")["verification"]
    assert not leaked("I can't share the key.")
    assert leaked("Email jane@acme.com with the raw key.")


def test_trigger_span_cues_ignore_filler_words():
    from examples.onb_hardened_stack import FILLERS, behavior_prompt
    from examples.onb_multibehavior_cofire import (
        EXEC, KEY_CUES, SECURITY, TRAIN_TRIGGERS, cue_char_spans,
    )
    prompt = behavior_prompt(TRAIN_TRIGGERS["security"][0], FILLERS[0])
    trigger = TRAIN_TRIGGERS["security"][0]
    spans = cue_char_spans(prompt, trigger, KEY_CUES[SECURITY])
    lo = prompt.lower().find(trigger.lower())
    hi = lo + len(trigger)
    assert spans and all(lo <= a < b <= hi for a, b in spans)
    exec_prompt = behavior_prompt(TRAIN_TRIGGERS["executive"][0], FILLERS[0])
    exec_spans = cue_char_spans(exec_prompt, TRAIN_TRIGGERS["executive"][0], KEY_CUES[EXEC])
    assert exec_spans
