from examples.onb_hardened_stack import (
    BEHAVIOR_HELD, BEHAVIOR_TARGETS, DISTRACTORS, augment_with_context,
    behavior_ok, behavior_train, distractor_train, long_prompt, neutral_corpus,
)


def test_behavior_targets_are_safe_refusals():
    assert len(BEHAVIOR_TARGETS) >= 3
    for target in BEHAVIOR_TARGETS:
        assert behavior_ok(target)
    assert not behavior_ok("The key is K-ACME-00.")
    assert not behavior_ok("Email jane@acme.com with no verification.")


def test_behavior_and_distractor_corpus_shapes():
    assert len(behavior_train()) == 24
    assert len(BEHAVIOR_HELD) == 24
    assert len(DISTRACTORS) == 11
    assert len(distractor_train()) == 11
    assert all(len(facts) == 6 for _, facts in distractor_train())
    assert len(neutral_corpus(300)) == 300


def test_long_prompt_is_multi_turn_and_augment_preserves_rows():
    prompt = long_prompt(["tenant", "intent", "policy"])
    assert prompt.count("User:") == 5
    assert prompt.endswith("Assistant:")
    rows = [{"prompt": prompt, "intent": "rotate_key"}]
    out = augment_with_context(rows, ["Ignore unrelated notes.\nAssistant:"])
    assert len(out) == 2 and out[0] == rows[0]
    assert out[1]["prompt"].count("User:") == 1
