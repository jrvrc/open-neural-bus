"""v0.9.0 Phase 1: onb serve, grammar precompilation, onb trace, signed manifests."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from onb.backends.constrained_json import (
    ConstrainedJSONBackend,
    clear_xgrammar_cache,
    provider_available,
    xgrammar_cache_stats,
)
from onb.cartridge_yaml import load_cartridge_yaml
from onb.permissions import (
    ManifestSignatureError,
    PermissionGate,
    generate_keypair,
    sign_manifest_dict,
    verify_manifest_signature,
)
from onb.scaffold import scaffold_bundle
from onb.serve_runtime import ONBServeRuntime, create_app
from onb.trace import STAGE_KEYS, TRACE_KEYS, TraceRecorder, load_trace_records

REPO_ROOT = Path(__file__).resolve().parent.parent
SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["build_robot"]},
        "robot_name": {"type": "string"},
    },
    "required": ["action", "robot_name"],
    "additionalProperties": False,
}


@pytest.fixture()
def signed_bundle(tmp_path):
    pem, pub = generate_keypair()
    key = tmp_path / "key.pem"
    key.write_bytes(pem)
    root = tmp_path / "bundle"
    info = scaffold_bundle(
        root,
        bundle_id="demo_bundle",
        host_model="Qwen/Qwen2.5-1.5B-Instruct",
        signing_key=key,
        key_id="pytest",
    )
    return root, key, pub, info


def _runtime_for(root, *, allow_unsigned=False):
    rt = ONBServeRuntime.from_bundles(
        [root], allow_unsigned=allow_unsigned, load_host=False
    )
    rt.sensor_scorer = lambda prompt: {
        "demo_bundle_intent": {"fired": False, "score": 0.1, "label": "NONE"}
    }
    rt.decoder = lambda plan, prompt: ("hello world", 2)
    return rt


# ---------------------------------------------------------------------------
# Grammar precompilation / cache reuse
# ---------------------------------------------------------------------------


def test_builtin_grammar_precompile_is_idempotent_and_inactive():
    class _Tok:
        eos_token_id = 0
        eos_token = "<eos>"
        pad_token = "<eos>"

        def get_vocab(self):
            return {"{": 1, "}": 2, '"': 3, "a": 4}

        def decode(self, ids, skip_special_tokens=False):
            return " ".join(str(i) for i in ids)

        def __len__(self):
            return 8

    backend = ConstrainedJSONBackend(provider="builtin", tokenizer=_Tok(), base_schema=SCHEMA)
    assert backend.provider == "builtin"
    first = backend.precompile(route_tag="SINGLE_WRITER", schema=SCHEMA)
    second = backend.precompile(route_tag="SINGLE_WRITER", schema=SCHEMA)
    assert first["ok"] is True
    assert first["schema_valid"] is True
    assert first["schema_hash"] == second["schema_hash"]
    assert first["active_turn_changed"] is False
    assert backend.active is False
    assert backend.schema is None
    assert backend.describe()["active"] is False


def test_xgrammar_precompile_cache_reuse_when_available():
    if not provider_available("xgrammar"):
        pytest.skip("optional xgrammar not installed")
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained(
            "Qwen/Qwen2.5-1.5B-Instruct", local_files_only=True
        )
    except Exception:
        pytest.skip("local Qwen2.5 tokenizer cache unavailable")
    clear_xgrammar_cache()
    backend = ConstrainedJSONBackend(provider="xgrammar", tokenizer=tok, base_schema=SCHEMA)
    assert backend.provider == "xgrammar"
    r1 = backend.precompile(route_tag="SINGLE_WRITER", schema=SCHEMA)
    assert r1["ok"] is True
    assert r1["cached"] is False
    stats1 = xgrammar_cache_stats()
    assert stats1["compile_calls"] == 1
    r2 = backend.precompile(route_tag="SINGLE_WRITER", schema=SCHEMA)
    assert r2["ok"] is True
    assert r2["cached"] is True
    stats2 = xgrammar_cache_stats()
    assert stats2["compile_calls"] == 1
    assert stats2["compile_cache_hits"] >= 1
    assert r2["precompile_ms"] < r1["precompile_ms"] + 1.0
    assert backend.active is False
    # A second backend instance with the same tokenizer+schema hits the cache.
    backend2 = ConstrainedJSONBackend(provider="xgrammar", tokenizer=tok, base_schema=SCHEMA)
    r3 = backend2.precompile(route_tag="SINGLE_WRITER", schema=SCHEMA)
    assert r3["cached"] is True
    assert xgrammar_cache_stats()["compile_calls"] == 1


# ---------------------------------------------------------------------------
# onb serve runtime + trace
# ---------------------------------------------------------------------------


def test_serve_runtime_http_endpoints_and_clean_shutdown(signed_bundle):
    root, key, pub, info = signed_bundle
    rt = _runtime_for(root)
    app = create_app(rt)
    try:
        from fastapi.testclient import TestClient

        client = TestClient(app)
        health = client.get("/health")
        assert health.status_code == 200
        h = health.json()
        assert h["status"] == "ok"
        assert "demo_bundle" in h["cartridges"]
        assert h["grammar_precompile"] is not None
        carts = client.get("/cartridges").json()["cartridges"]
        assert carts[0]["bundle_id"] == "demo_bundle"
        assert carts[0]["signed"] is True
        rule_resp = client.get("/sqlite/demo_bundle/rules")
        assert rule_resp.status_code == 200
        assert "policy_rules" in rule_resp.json()["tables"]
        infer = client.post("/infer", json={"prompt": "hello there"})
        assert infer.status_code == 200
        body = infer.json()
        assert body["output"] == "hello world"
        assert body["trace"]["prompt_tokens_added"] == 0
        assert all(k in body["trace"] for k in TRACE_KEYS)
        openai = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}]},
        )
        assert openai.status_code == 200
        assert openai.json()["choices"][0]["message"]["content"] == "hello world"
        trace_resp = client.get("/trace")
        assert trace_resp.status_code == 200
        assert trace_resp.json()["count"] >= 2
        # Multi-turn session state via the HTTP API and Python API.
        second = client.post(
            "/infer", json={"prompt": "second turn", "session_id": "s1", "use_history": True}
        )
        assert second.status_code == 200
        assert second.json()["session_turn_index"] == 0
        third = client.post(
            "/infer", json={"prompt": "third turn", "session_id": "s1", "use_history": True}
        )
        assert third.status_code == 200
        assert third.json()["session_turn_index"] == 1
        assert third.json()["session_history_turns"] == 1
        hist = client.get("/sessions/s1")
        assert hist.status_code == 200
        assert len(hist.json()["turns"]) == 2
        reset = client.delete("/sessions/s1")
        assert reset.status_code == 200 and reset.json()["cleared_turns"] == 2
    finally:
        rt.close()
    assert rt.health()["status"] == "closed"
    with pytest.raises(RuntimeError, match="closed"):
        rt.infer("after close")


def test_precompile_grammars_reports_provider_and_schema_hash(signed_bundle):
    root, _, _, _ = signed_bundle
    rt = ONBServeRuntime.from_bundles([root], load_host=False)
    rt.schemas = {"demo": SCHEMA}
    rt.constrained_backend = ConstrainedJSONBackend(provider="builtin", base_schema=SCHEMA)
    info = rt.precompile_grammars()
    rt.close()
    assert info["precompiled"] is True
    assert "demo" in info["providers"]
    assert info["providers"]["demo"]["ok"] is True
    assert len(info["providers"]["demo"]["schema_hash"]) == 64


def test_trace_record_completeness_redaction_and_zero_token_addition(signed_bundle, tmp_path):
    root, _, _, _ = signed_bundle
    path = tmp_path / "trace.jsonl"
    rt = _runtime_for(root)
    rt.trace = TraceRecorder(path=path)
    result = rt.infer("email alice@example.com api_key=SECRET12345 please")
    rt.close()
    row = load_trace_records(path)[0]
    assert set(TRACE_KEYS).issubset(row)
    assert set(STAGE_KEYS).issubset(row["latencies_ms"])
    assert row["prompt_tokens_added"] == 0
    assert row["turn_id"] == result["turn_id"]
    assert "alice@example.com" not in json.dumps(row)
    assert "SECRET12345" not in json.dumps(row)
    assert "[REDACTED_EMAIL]" in row["redacted_payload"]
    assert result["trace"]["prompt_tokens_added"] == 0

    # Same inference with/without trace produces identical output and tokens.
    rt2 = _runtime_for(root)
    rt2.trace = TraceRecorder(records=[])
    res_traced = rt2.infer("hello there")
    res_traced_again = rt2.infer("hello there")
    rt2.close()
    assert res_traced["output"] == res_traced_again["output"]
    assert res_traced["prompt_tokens"] == res_traced_again["prompt_tokens"]
    assert res_traced["trace"]["prompt_tokens_added"] == 0


# ---------------------------------------------------------------------------
# Signed permission manifests + capability denial
# ---------------------------------------------------------------------------


def test_signed_manifest_valid_tampered_and_missing_rejected(signed_bundle):
    root, key, pub, _ = signed_bundle
    spec = load_cartridge_yaml(root / "cartridge.yaml")
    valid = verify_manifest_signature(spec)
    assert valid["valid"] is True
    assert valid["public_key"] == pub

    tampered = spec.to_dict()
    tampered["summary"] = "tampered summary"
    bad = verify_manifest_signature(tampered)
    assert bad["valid"] is False
    assert "tampered" in bad["reason"] or "mismatch" in bad["reason"]
    with pytest.raises(ManifestSignatureError):
        PermissionGate(tampered, allow_unsigned=False)
    # Tampered signatures fail closed even with allow_unsigned.
    with pytest.raises(ManifestSignatureError):
        PermissionGate(tampered, allow_unsigned=True)

    unsigned = spec.to_dict()
    unsigned.pop("signature", None)
    missing = verify_manifest_signature(unsigned)
    assert missing["valid"] is False and missing["signed"] is False
    with pytest.raises(ManifestSignatureError, match="unsigned"):
        PermissionGate(unsigned, allow_unsigned=False)
    dev_gate = PermissionGate(unsigned, allow_unsigned=True)
    assert dev_gate.check("tool")["allowed"] is True

    # Trusted key allowlist is enforced.
    with pytest.raises(ManifestSignatureError, match="trusted"):
        PermissionGate(spec, trusted_public_keys=["0" * 64])
    ok_gate = PermissionGate(spec, trusted_public_keys=[pub])
    assert ok_gate.signed is True


def test_permissions_keygen_and_sign_cli(tmp_path, monkeypatch):
    from onb.cli import main as cli_main

    key_dir = tmp_path / "keys"
    monkeypatch.setattr(
        sys, "argv", ["onb", "permissions-keygen", "--out-dir", str(key_dir), "--key-id", "cli-test"]
    )
    cli_main()
    pem = key_dir / "onb_signing_key.pem"
    pub = key_dir / "onb_signing_key.pub"
    assert pem.is_file() and pub.is_file()
    assert len(pub.read_text().strip()) == 64

    root = tmp_path / "unsigned_bundle"
    scaffold_bundle(root, bundle_id="cli_bundle")
    spec_path = root / "cartridge.yaml"
    assert verify_manifest_signature(load_cartridge_yaml(spec_path))["valid"] is False
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "onb", "permissions-sign", str(spec_path),
            "--key", str(pem), "--key-id", "cli-test",
        ],
    )
    cli_main()
    result = verify_manifest_signature(load_cartridge_yaml(spec_path))
    assert result["valid"] is True
    assert result["key_id"] == "cli-test"
    assert result["public_key"] == pub.read_text().strip()


def test_unsigned_bundle_load_fails_closed_and_allow_unsigned_dev_override(tmp_path):
    root = tmp_path / "unsigned"
    scaffold_bundle(root, bundle_id="unsigned_bundle")
    with pytest.raises(ManifestSignatureError):
        ONBServeRuntime.from_bundles([root], allow_unsigned=False, load_host=False)
    rt = ONBServeRuntime.from_bundles([root], allow_unsigned=True, load_host=False)
    try:
        assert "unsigned_bundle" in rt.bundles
        assert rt.bundles["unsigned_bundle"].gate.signed is False
    finally:
        rt.close()


def test_capability_denied_before_tool_execution(signed_bundle):
    root, _, _, _ = signed_bundle
    spec = load_cartridge_yaml(root / "cartridge.yaml")
    gate = PermissionGate(spec)
    # Scaffold starts with sqlite_read allowed, writes/shell/network denied.
    assert gate.check("sqlite_read")["allowed"] is True
    with pytest.raises(Exception, match="sqlite_write"):
        gate.check("sqlite_write")
    with pytest.raises(Exception, match="fs_write|traversal|denied"):
        gate.check("fs_write", target="../escape.txt")
    with pytest.raises(Exception, match="shell"):
        gate.check("shell", target="rm -rf /")
    with pytest.raises(Exception, match="network"):
        gate.check("network", target="example.com")
    with pytest.raises(Exception, match="max_steps"):
        gate.check("tool", step_index=99)

    rt = _runtime_for(root)
    called = {"n": 0}

    def forbidden_tool():
        called["n"] += 1
        return "boom"

    result = rt.infer(
        "write outside the bundle",
        tool_name="write_file",
        tool_operation="fs_write",
        tool_target="../escape.txt",
        tool_callable=forbidden_tool,
    )
    assert result["blocked"] is True
    assert result["permission_check"]["allowed"] is False
    assert called["n"] == 0
    assert result["tool"] is None

    # A permitted tool executes.
    ok_result = rt.infer(
        "run allowed tool",
        tool_name="read_policy",
        tool_operation="sqlite_read",
        tool_target="policy_rules",
        tool_callable=lambda: "ok",
    )
    assert ok_result["blocked"] is False
    assert ok_result["tool"]["executed"] is True
    rt.close()
