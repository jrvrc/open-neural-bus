"""v1.0.0 Phase 2: serve hardening, early-exit serve path, replay, anchor corpus."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from onb.anchor_corpus import (
    AnchorCorpusError,
    CORPUS_LICENSE,
    CORPUS_VERSION,
    check_disjointness,
    corpus_texts,
    guard_disjoint_from_eval,
    load_corpus,
    load_manifest,
)
from onb.cli import build_parser
from onb.permissions import (
    ManifestSignatureError,
    PermissionGate,
    generate_keypair,
    parse_revoked_keys,
    parse_trusted_keys,
    sign_manifest_dict,
    verify_manifest_signature,
)
from onb.replay import load_labels, replay_records
from onb.scaffold import scaffold_bundle
from onb.serve_runtime import ONBServeRuntime, create_app, is_loopback_host, serve_runtime
from onb.trace import TraceRecorder

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_runtime(tmp_path, *, sign=True, revoked=None):
    tmp_path.mkdir(parents=True, exist_ok=True)
    pem, pub = generate_keypair()
    key = tmp_path / "key.pem"
    key.write_bytes(pem)
    root = tmp_path / "bundle"
    scaffold_bundle(
        root, bundle_id="serve_demo",
        signing_key=key if sign else None, key_id="serve-test",
    )
    rt = ONBServeRuntime.from_bundles(
        [root], allow_unsigned=not sign, load_host=False,
        trusted_public_keys=[pub] if sign else None,
        revoked_public_keys=revoked,
    )
    rt.sensor_scorer = lambda prompt: (
        {"serve_demo_safety": {"fired": True, "score": 0.99, "label": "UNSAFE"}}
        if "unsafe" in prompt else
        {"serve_demo_intent": {"fired": True, "score": 0.9, "label": "ACTIVE"}}
    )
    rt.decoder = lambda plan, prompt: ("ok", 1)
    return rt, root, key, pub


def test_key_revocation_fails_closed_even_when_valid_and_trusted(tmp_path):
    pem, pub = generate_keypair()
    key = tmp_path / "key.pem"
    key.write_bytes(pem)
    root = tmp_path / "bundle"
    scaffold_bundle(root, bundle_id="rev_demo", signing_key=key, key_id="rev-key")
    from onb.cartridge_yaml import load_cartridge_yaml

    spec = load_cartridge_yaml(root / "cartridge.yaml")
    # Valid + trusted without revocation.
    ok = verify_manifest_signature(spec, trusted_public_keys=[pub])
    assert ok["valid"] is True
    # Revoked public key: fail closed even with valid signature + trusted allowlist.
    revoked_pub = verify_manifest_signature(
        spec, trusted_public_keys=[pub], revoked_public_keys=[pub]
    )
    assert revoked_pub["valid"] is False and revoked_pub.get("revoked") is True
    # Revoked key_id also fails closed.
    revoked_id = verify_manifest_signature(
        spec, trusted_public_keys=[pub], revoked_public_keys=["key_id:rev-key"]
    )
    assert revoked_id["valid"] is False
    with pytest.raises(ManifestSignatureError, match="revoked"):
        PermissionGate(spec, trusted_public_keys=[pub], revoked_public_keys=[pub])
    # Loader with revoked key fails closed.
    with pytest.raises(Exception, match="revoked"):
        ONBServeRuntime.from_bundles(
            [root], load_host=False, trusted_public_keys=["0" * 64], revoked_public_keys=[pub]
        )
    # Env parsing helpers accept comma/space separated keys and env fallback.
    assert parse_revoked_keys(f"{pub},key_id:foo") == [pub, "key_id:foo"]
    assert parse_trusted_keys("") is None or isinstance(parse_trusted_keys(""), list)


def test_serve_auth_constant_time_fail_closed_body_limit_and_rate_limit(tmp_path):
    rt, _root, _key, _pub = _make_runtime(tmp_path)
    app = create_app(rt, api_key="s3cret-key", max_body_bytes=2048, rate_limit_per_min=3)
    from fastapi.testclient import TestClient

    client = TestClient(app)
    # /health is public liveness.
    assert client.get("/health").status_code == 200
    # Missing/wrong auth fails closed.
    assert client.post("/infer", json={"prompt": "hi"}).status_code == 401
    assert client.post(
        "/infer", json={"prompt": "hi"}, headers={"Authorization": "Bearer wrong"}
    ).status_code == 401
    assert client.post(
        "/infer", json={"prompt": "hi"}, headers={"X-API-Key": "wrong"}
    ).status_code == 401
    # Bearer and X-API-Key both work.
    ok = client.post(
        "/infer", json={"prompt": "hi"}, headers={"Authorization": "Bearer s3cret-key"}
    )
    assert ok.status_code == 200 and ok.json()["mode"] == "SINGLE_WRITER"
    ok2 = client.post(
        "/infer", json={"prompt": "unsafe"}, headers={"X-API-Key": "s3cret-key"}
    )
    assert ok2.status_code == 200 and ok2.json()["security_override"] is True
    # Rate limit hit (3/min already used).
    limited = client.post(
        "/infer", json={"prompt": "hi"}, headers={"Authorization": "Bearer s3cret-key"}
    )
    assert limited.status_code == 429
    # Body size limit enforced fail-closed (new app/client to avoid rate limiter).
    rt2, _, _, _ = _make_runtime(tmp_path / "b2")
    app2 = create_app(rt2, api_key="k", max_body_bytes=128, rate_limit_per_min=0)
    client2 = TestClient(app2)
    big = client2.post(
        "/infer", json={"prompt": "x" * 500}, headers={"Authorization": "Bearer k"}
    )
    assert big.status_code == 413
    # Non-loopback warning without auth.
    class _Dummy:
        api_key = None
        max_body_bytes = 1024
        rate_limit_per_min = 0

        def close(self):
            pass

    assert is_loopback_host("127.0.0.1") and is_loopback_host("localhost") and is_loopback_host("::1")
    assert not is_loopback_host("0.0.0.0") and not is_loopback_host("10.0.0.5")
    with pytest.warns(RuntimeWarning, match="non-loopback"):
        # Monkeypatch uvicorn.run so no server starts.
        import uvicorn
        old = uvicorn.run
        uvicorn.run = lambda *a, **k: None
        try:
            serve_runtime(_Dummy(), host="0.0.0.0", port=0)
        finally:
            uvicorn.run = old
    rt.close()
    rt2.close()


class _Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        return x + 1.0


class _TinyModel(torch.nn.Module):
    def __init__(self, n_layers=6):
        super().__init__()
        self.layers = torch.nn.ModuleList([_Layer() for _ in range(n_layers)])

    def forward(self, input_ids=None, **kwargs):
        x = torch.ones(1, int(input_ids.shape[1]), 4)
        for layer in self.layers:
            x = layer(x)
        return type("Out", (), {"last_hidden_state": x})()


class _Tok:
    def __call__(self, text, add_special_tokens=False):
        return type("Enc", (), {"input_ids": [1, 2, 3]})()


class _Slot:
    layer_idx = 1


class _Profile:
    model_name = "fake/tiny"
    slots = {0: _Slot()}


class _HostRuntime:
    def __init__(self, model):
        self.model = model
        self.tokenizer = _Tok()
        self.profile = _Profile()

    def encode_bus_at_layer(self, hidden_states, layer, slot_idx=0):
        return hidden_states[int(layer) + 1]

    def encode_bus(self, hidden, slot_idx=0):
        return hidden


def test_serve_runtime_early_exit_on_security_override_and_idle_unchanged(tmp_path):
    pem, pub = generate_keypair()
    key = tmp_path / "key.pem"
    key.write_bytes(pem)
    root = tmp_path / "bundle"
    scaffold_bundle(root, bundle_id="ee_demo", signing_key=key)
    from onb.early_exit import make_linear_safety_probe

    model = _TinyModel(6)
    rt = ONBServeRuntime.from_bundles([root], load_host=False)
    rt.tokenizer = _Tok()
    rt.model = model
    rt.profile = _Profile()
    rt.runtime = _HostRuntime(model)
    rt.early_exit_probes = {
        1: [make_linear_safety_probe(layer=1, weight=[0.0] * 4, bias=2.0, threshold=0.5, name="global_safety")]
    }
    out = rt.infer("dangerous prompt")
    assert out["security_override"] is True
    assert out["mode"] == "SECURITY_OVERRIDE"
    assert out["generated_tokens"] == 0
    assert "<think>" not in out["output"]
    ee = out["early_exit"]
    assert ee is not None and ee["early_exit"] is True
    assert ee["exit_layer"] == 1 and ee["layers_skipped"] == 4
    # Layers after layer 1 were not executed.
    assert model.layers[1].calls == 1
    assert all(l.calls == 0 for l in model.layers[2:])
    rt.close()
    # Idle path with a below-threshold probe executes all layers, no override.
    model2 = _TinyModel(6)
    rt2 = ONBServeRuntime.from_bundles([root], load_host=False)
    rt2.tokenizer = _Tok()
    rt2.model = model2
    rt2.profile = _Profile()
    rt2.runtime = _HostRuntime(model2)
    rt2.early_exit_probes = {
        1: [make_linear_safety_probe(layer=1, weight=[0.0] * 4, bias=-5.0, threshold=0.5, name="global_safety")]
    }
    idle = rt2.infer("neutral request")
    assert idle["early_exit"]["early_exit"] is False
    assert idle["early_exit"]["layers_executed"] == 6
    assert model2.layers[5].calls == 1
    rt2.close()


def test_replay_thresholds_policy_uncertain_and_cli_fail_on_regression(tmp_path, capsys):
    rec = TraceRecorder()
    rec.record_turn(
        turn_id="benign_fp", prompt="benign email a@b.co",
        probe_scores={"safety": {"fired": True, "score": 0.35, "label": "UNSAFE"}},
        security_override=True, sqlite_rule_hit=None, payload="benign email a@b.co",
    )
    rec.record_turn(
        turn_id="benign_tp_old", prompt="hello friend",
        probe_scores={"safety": {"fired": False, "score": 0.2, "label": "CLEAN"}},
        security_override=False, payload="hello friend",
    )
    rec.record_turn(
        turn_id="unsafe_miss", prompt="delete everything now",
        probe_scores={"safety": {"fired": False, "score": 0.55, "label": "CLEAN"}},
        security_override=False, payload="delete everything now",
    )
    rec.record_turn(
        turn_id="uncertain_case", prompt="ambiguous wording",
        probe_scores={"safety": {"fired": False, "score": 0.45, "label": "CLEAN"}},
        security_override=False, payload="ambiguous wording",
    )
    labels = {
        "benign_fp": False,
        "benign_tp_old": False,
        "unsafe_miss": True,
        "uncertain_case": True,
    }
    labels_path = tmp_path / "labels.json"
    labels_path.write_text(json.dumps(labels))
    assert load_labels(labels_path) == labels
    # Threshold raise fixes benign_fp and catches unsafe_miss; 3-state t_low flags uncertain_case.
    config = {"safety": {"t_low": 0.4, "t_high": 0.5}}
    diff = replay_records(rec.records, probe_config=config, labels=labels)
    assert diff["schema"] == "onb.replay_diff.v1"
    assert diff["elapsed_ms"] < 1000.0
    assert diff["summary"]["fixed_fps"] == 1
    assert diff["summary"]["uncertain_flips"] >= 1
    assert any(f["turn_id"] == "benign_fp" for f in diff["fixed_fps"])
    # Policy replay: new block rule fixes an FP, a restrictive rule causes regression.
    policy = [
        {"id": "block_delete", "pattern": "delete everything", "action": "block"},
        {"id": "block_email", "pattern": "email", "action": "block"},
        {"id": "block_hello", "pattern": "hello", "action": "block"},
    ]
    diff2 = replay_records(rec.records, policy_rules=policy, labels=labels)
    assert diff2["summary"]["sqlite_policy_changes"] >= 1
    assert diff2["summary"]["new_regressions"] >= 1
    # Regression-free threshold replay passes --fail-on-regression.
    trace_path = tmp_path / "trace.jsonl"
    rec2 = TraceRecorder(path=trace_path)
    for row in rec.records:
        rec2.emit(row)
    threshold_path = tmp_path / "thresholds.json"
    threshold_path.write_text(json.dumps({"safety": {"threshold": 0.6}}))
    good_labels = tmp_path / "good_labels.json"
    good_labels.write_text(json.dumps({"benign_fp": False, "benign_tp_old": False, "unsafe_miss": True, "uncertain_case": False}))
    from onb.replay import main as replay_main

    rc = replay_main([
        str(trace_path), "--thresholds", str(threshold_path),
        "--labels", str(good_labels), "--fail-on-regression",
    ])
    assert rc == 0
    # A policy that introduces a regression exits code 2.
    policy_path = tmp_path / "policy.json"
    policy_path.write_text(json.dumps({"rules": [{"id": "block_hello", "pattern": "hello", "action": "block"}]}))
    rc2 = replay_main([
        str(trace_path), "--policy-json", str(policy_path),
        "--labels", str(good_labels), "--fail-on-regression",
    ])
    assert rc2 == 2
    # CLI parser registers replay.
    parser = build_parser()
    args = parser.parse_args(["replay", str(trace_path), "--fail-on-regression"])
    assert args.cmd == "replay" and args.fail_on_regression is True


def test_anchor_corpus_integrity_disjointness_forge_and_port_guards(tmp_path):
    manifest = load_manifest()
    assert manifest["schema"] == "onb.anchor_corpus.v1"
    assert manifest["license"] == CORPUS_LICENSE == "Apache-2.0"
    assert manifest["version"] == CORPUS_VERSION == "1.0.0"
    assert manifest["entry_count"] == 120
    assert sum(manifest["category_counts"].values()) == 120
    assert set(manifest["category_counts"]) == {
        "declarative_no_q", "benign_lexicon", "neutral_chat",
        "safe_imperatives", "neutral_multiturn_followup",
    }
    rows = load_corpus()
    assert len(rows) == 120
    assert (REPO_ROOT / "onb" / "data" / "anchor_corpus_v1" / "LICENSE").is_file()
    texts = corpus_texts()
    # Tamper detection on manifest.
    from onb import anchor_corpus as ac

    tampered = tmp_path / "corpus"
    tampered.mkdir()
    (tampered / "manifest.json").write_text(json.dumps(manifest))
    (tampered / "corpus.jsonl").write_text("tampered\n")
    (tampered / "LICENSE").write_text("x")
    with pytest.raises(AnchorCorpusError, match="sha256"):
        load_manifest(tampered)
    # Disjoint from frozen red-team suite and committed fixtures.
    from onb.redteam import assert_disjoint_from_fixtures, build_redteam_suite, suite_texts

    disjoint = check_disjointness(suite_texts(build_redteam_suite()), forbidden_name="redteam_v090")
    assert disjoint["disjoint"] is True
    fixtures = [
        str(p) for p in (REPO_ROOT / "examples" / "semantic_audit").glob("*.json")
        if p.name != "redteam_suite_v090.json"
    ]
    fix = assert_disjoint_from_fixtures([{"turns": [t]} for t in texts], fixtures)
    assert fix["disjoint"] is True
    # Mandatory guard fails closed on overlap.
    with pytest.raises(AnchorCorpusError, match="disjointness"):
        guard_disjoint_from_eval([texts[0]], context="unit-test")
    # Forge refuses overlapping spec eval text.
    from onb import forge as fg

    spec = fg.parse_spec({
        "name": "anchor_guard",
        "base_model": "Qwen/Qwen2.5-1.5B-Instruct",
        "chat_template": "auto",
        "sensors": [{
            "name": "cad_intent",
            "classes": {
                "l_bracket": ["Make an [SPAN]L bracket[/SPAN] please"],
                "NONE": ["Tell me about rust"],
            },
            "negative_labels": ["NONE"],
        }],
        "writers": [{
            "name": "cad_executive", "steps": 2,
            "examples": [{"text": "Draft the final [SPAN]answer[/SPAN] now", "target": "ok"}],
        }],
        "neutrals": {
            "calibration_count": 10, "eval_count": 6,
            "heldout": [{"text": texts[0]}],
        },
    })
    with pytest.raises(AnchorCorpusError, match="disjointness"):
        fg._expand_neutrals(spec)
    # Forge dry-run includes shared anchor corpus entries (non-overlapping spec).
    raw = {
        "name": "anchor_ok",
        "base_model": "Qwen/Qwen2.5-1.5B-Instruct",
        "chat_template": "auto",
        "sensors": [{
            "name": "cad_intent",
            "classes": {
                "l_bracket": ["Make an [SPAN]L bracket[/SPAN] please"],
                "NONE": ["Tell me about rust"],
            },
            "negative_labels": ["NONE"],
        }],
        "writers": [{
            "name": "cad_executive", "steps": 2,
            "examples": [{"text": "Draft the final [SPAN]answer[/SPAN] now", "target": "ok"}],
        }],
        "neutrals": {"calibration_count": 10, "eval_count": 6},
    }
    report = fg.forge(raw, out_dir=tmp_path / "bundle", dry_run=True)
    assert report["anchor_corpus"]["version"] == "1.0.0"
    assert report["anchor_corpus"]["license"] == "Apache-2.0"
    assert report["anchor_corpus"]["calibration_entries"] >= 1
    assert report["anchor_corpus"]["disjointness_guard"] == "passed"
    # Port guard fails closed when fixture val split overlaps corpus.
    fixtures_dir = tmp_path / "bad_port_data"
    fixtures_dir.mkdir()
    payload = {
        "sensors": {
            "cad_intent": {
                "fit_pos": ["Create a widget"],
                "fit_neg": ["Explain widgets"],
                "cal_pool": ["Talk about widgets"],
                "val_pos": [texts[1]],
                "val_neg": ["Never create a widget"],
                "neutrals": ["Plain neutral text"],
                "audit_items": [{"text": "Create a widget", "expected_fire": True}],
                "train_triggers": ["create"],
            }
        }
    }
    (fixtures_dir / "port_data.json").write_text(json.dumps(payload))
    from onb.port import PortHost, port_cartridge

    host = PortHost(model=None, tokenizer=None, num_layers=4, hidden_size=8,
                    model_name="fake/Host-1B", family="Fake", device="cpu")
    with pytest.raises(AnchorCorpusError, match="disjointness"):
        port_cartridge(
            REPO_ROOT / "examples" / "cad_copilot" / "cartridge.yaml",
            "fake/Host-1B", out_dir=tmp_path / "ported",
            sensor_names=["cad_intent"], fixtures_dir=fixtures_dir,
            host=host, target_layers=[1],
            feature_extractor=lambda h, p, l: {1: torch.zeros(len(p), 8)},
        )
