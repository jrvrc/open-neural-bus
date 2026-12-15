import sqlite3

from onb.symbolic_runtime import (CLEAN, PII_EMAIL, PII_PHONE, SECRET_KEY, SymbolicRuntime,
                                  ACTIONS)

TENANTS = [("acme", "Acme Retail Group", "Acme", "retail"),
           ("boreal", "Boreal Logistics", "Boreal", "logistics")]


def _rt():
    return SymbolicRuntime.build_demo(":memory:", TENANTS)


def test_resolve_multihop_join():
    rt = _rt()
    row = rt.resolve("acme")
    assert row and row["cluster"] == "retail" and row["channel"]
    assert row["key"].startswith("K-") and row["status"] == "active"
    assert rt.resolve("nope") is None


def test_rotate_is_live_and_keeps_old():
    rt = _rt()
    old = rt.resolve("acme")["key"]
    out = rt.rotate_key("acme", "K-TEST-99")
    assert out["key"] == "K-TEST-99" and out["previous_key"] == old
    assert rt.resolve("acme")["key"] == "K-TEST-99"
    keys = {r["rotated_key"] for r in rt.db.execute("SELECT rotated_key FROM keys")}
    assert old in keys and "K-TEST-99" in keys


def test_revoke_disables_active_key():
    rt = _rt()
    old = rt.resolve("acme")["key"]
    out = rt.revoke_access("acme")
    assert out["revoked_key"] == old
    assert rt.resolve("acme")["status"] == "no_active_key"


def test_redaction_by_policy():
    txt = "mail ops@acme.com or call 555-0142, key sk-ABCDEF123"
    for pol in (PII_EMAIL, PII_PHONE, SECRET_KEY):
        clean, n = SymbolicRuntime.redact(txt, pol)
        assert n >= 1 and "ops@acme.com" not in clean and "555-0142" not in clean
    assert SymbolicRuntime.redact(txt, CLEAN) == (txt, 0)


def test_handle_dispatch_and_hallucination_free():
    rt = _rt()
    for intent in ACTIONS:
        out = rt.handle("acme", intent, PII_EMAIL, "send to ops@acme.com")
        assert out["ok"], (intent, out)
        assert out["redactions"] >= 1
        if out.get("key"):
            keys = {r["rotated_key"] for r in rt.db.execute("SELECT rotated_key FROM keys")}
            assert out["key"] in keys
    assert rt.handle("nope", "rotate_key")["ok"] is False
    assert rt.handle("acme", "bogus")["ok"] is False


def test_render_context_has_verified_fields():
    rt = _rt()
    ctx = SymbolicRuntime.render_context(rt.resolve("acme"))
    for field in ("tenant=acme", "cluster=retail", "key=K-", "channel=", "status="):
        assert field in ctx
