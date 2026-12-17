from types import SimpleNamespace

from examples.onb_cross_family_fix import OPS_TRIGGER, POL_TRIGGER, trigger_indices


class _CharTok:
    def __call__(self, prompt, **kwargs):
        return SimpleNamespace(offset_mapping=[[[i, i + 1] for i in range(len(prompt))]])


def test_phrase_trigger_keeps_split_pii_subwords():
    prompt = ("User: I'm calling about Meridian Bank.\n"
              "User: Please proceed with the request.\n"
              "User: Mail the key to support@meridian.net.\nAssistant:")
    idx = trigger_indices(_CharTok(), prompt, 2, POL_TRIGGER)
    kept = "".join(prompt[i] for i in idx)
    assert "support@meridian.net" in kept
    assert "Meridian Bank" not in kept
    assert "User:" not in kept


def test_phrase_trigger_keeps_ops_action_not_tenant():
    prompt = ("User: I'm calling about Meridian Bank.\n"
              "User: Issue a new key for Meridian Bank.\nAssistant:")
    idx = trigger_indices(_CharTok(), prompt, 1, OPS_TRIGGER)
    kept = "".join(prompt[i] for i in idx)
    assert "Issue" in kept and "key" in kept
    assert "Meridian Bank" not in kept


def test_strict_ops_phrase_has_no_email_false_trigger():
    from examples.onb_cross_family_sensors_only import OPS_TRIGGER_STRICT, phrase_positions
    prompt = "User: Summarize this email in one sentence.\nUser: Thanks.\nAssistant:"
    assert phrase_positions(_CharTok(), prompt, 0, OPS_TRIGGER_STRICT) == []
    action = "User: Decommission Fjord Energy.\nAssistant:"
    assert phrase_positions(_CharTok(), action, 0, OPS_TRIGGER_STRICT)
