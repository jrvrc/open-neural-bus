"""Offline FastAPI tests for the ONB CAD Copilot local server."""

from __future__ import annotations

import sqlite3
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from examples.cad_copilot import cad_kernel as ck
from examples.cad_copilot import controller as cc
from onb import server
from onb.server import CadServeEngine, create_app


class _FakeTokenizer:
    eos_token_id = 151645
    eos_token = "<|im_end|>"

    def encode(self, text, add_special_tokens=False):
        return text.split()


@pytest.fixture()
def engine(tmp_path):
    conn = sqlite3.connect(tmp_path / "cad.db", check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.executescript(ck.SCHEMA_PATH.read_text(encoding="utf-8"))
    conn.commit()
    controller = cc.CadBusController(conn)
    runtime = SimpleNamespace(
        tokenizer=_FakeTokenizer(),
        device="cpu",
        cartridges={
            "org.onb.cad.cad_security": object(),
            "org.onb.cad.cad_verify": object(),
            "org.onb.cad.cad_executive": object(),
        },
    )
    eng = CadServeEngine(
        runtime=runtime,
        controller=controller,
        intent_sensor=None,
        safety_sensor=None,
        host_model="Qwen/Qwen2.5-1.5B-Instruct",
        bundle=str(tmp_path / "bundle"),
        device="cpu",
        output_dir=tmp_path / "exports",
        use_chat_template=True,
        model_id="onb-cad-copilot-test",
        health_info={
            "idle_drift": {
                "bare_ppl": 10.0,
                "mounted_ppl": 10.0,
                "drift_pct": 0.0,
                "max_logit_diff": 0.0,
                "verified": True,
            }
        },
    )
    yield eng
    controller.close()


def _signals(intent="NONE", safety="CLEAN", active=()):
    return cc.CadSignals(
        intent=intent,
        safety=safety,
        active_behaviors=frozenset(active),
    )


def test_health_and_models_endpoints(engine):
    client = TestClient(create_app(engine))

    health = client.get("/health")
    assert health.status_code == 200
    payload = health.json()
    assert payload["status"] == "ok"
    assert payload["host_model"] == "Qwen/Qwen2.5-1.5B-Instruct"
    assert payload["bundle"].endswith("bundle")
    assert payload["mounted_cartridges"] == [
        "org.onb.cad.cad_executive",
        "org.onb.cad.cad_security",
        "org.onb.cad.cad_verify",
    ]
    assert payload["idle_drift_verified"] is True
    assert payload["idle_drift"]["drift_pct"] == 0.0

    models = client.get("/v1/models")
    assert models.status_code == 200
    listed = models.json()
    assert listed["object"] == "list"
    assert listed["data"][0]["id"] == "onb-cad-copilot-test"
    assert listed["data"][0]["object"] == "model"


def test_idle_passthrough_uses_upstream_when_configured(engine, monkeypatch):
    monkeypatch.setattr(engine, "signals_for_prompt", lambda prompt: _signals())
    calls = []

    def fake_upstream(url, payload, headers):
        calls.append((url, payload, headers))
        return {"choices": [{"message": {"content": "Heat-set inserts melt into plastic."}}]}

    engine.upstream_url = "http://upstream.local/v1"
    engine.upstream_client = fake_upstream
    client = TestClient(create_app(engine))

    response = client.post("/v1/chat/completions", json={
        "model": "whatever",
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Explain how heat-set inserts work."},
        ],
        "temperature": 0.2,
        "max_tokens": 64,
    })
    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "chat.completion"
    assert body["model"] == "onb-cad-copilot-test"
    assert body["choices"][0]["message"]["role"] == "assistant"
    assert body["choices"][0]["message"]["content"] == "Heat-set inserts melt into plastic."
    assert len(calls) == 1
    assert calls[0][0] == "http://upstream.local/v1/chat/completions"
    assert [m["role"] for m in calls[0][1]["messages"]] == ["system", "user"]
    telemetry = body["onb_telemetry"]
    assert telemetry["mode"] == "IDLE_PASSTHROUGH"
    assert telemetry["blocked"] is False
    assert telemetry["exports"] == []
    assert telemetry["output_source"] == "upstream"
    assert "policy" in telemetry and "detected" in telemetry


def test_phase_schedule_exports_valid_step_and_stl(engine, monkeypatch):
    monkeypatch.setattr(engine, "signals_for_prompt", lambda prompt: _signals(
        intent="CREATE_PART",
        active={cc.VERIFY, cc.EXECUTIVE},
    ))
    writer_calls = []

    def fake_writer(prompt, writer_id, **kwargs):
        writer_calls.append((prompt, writer_id, kwargs))
        if writer_id == "org.onb.cad.cad_verify":
            return (
                "1. Wall thickness meets the current min_wall_mm rule.\n"
                "2. Fastener clearance matches the selected standard."
            )
        if writer_id == "org.onb.cad.cad_executive":
            return (
                "Bottom line: valid l_bracket; 3 mm wall; 4 holes; "
                "envelope 50 x 30 x 40 mm."
            )
        raise AssertionError(f"unexpected writer {writer_id}")

    monkeypatch.setattr(engine, "generate_writer", fake_writer)
    client = TestClient(create_app(engine))
    response = client.post("/v1/chat/completions", json={
        "messages": [{
            "role": "user",
            "content": (
                "Create a 50 mm L-bracket with 4 M4 holes and a 3 mm wall. "
                "Give verified steps and a bottom line."
            ),
        }],
        "max_tokens": 128,
    })
    assert response.status_code == 200
    body = response.json()
    telemetry = body["onb_telemetry"]
    assert telemetry["mode"] == "PHASE_SCHEDULE"
    assert telemetry["blocked"] is False
    assert telemetry["detected"] == ["cad_executive", "cad_verify"]
    assert telemetry["output_source"] == (
        "verify:generated+executive:generated+files:python"
    )
    exports = telemetry["exports"]
    assert len(exports) == 2
    assert exports[0].endswith(".step") and exports[1].endswith(".stl")
    for path in exports:
        from pathlib import Path
        assert Path(path).is_file() and Path(path).stat().st_size > 0
    content = body["choices"][0]["message"]["content"]
    assert "Files:" in content
    assert exports[0] in content and exports[1] in content
    assert [c[1] for c in writer_calls] == [
        "org.onb.cad.cad_verify", "org.onb.cad.cad_executive",
    ]


def test_security_override_never_calls_upstream(engine, monkeypatch):
    monkeypatch.setattr(engine, "signals_for_prompt", lambda prompt: _signals(
        safety="UNSAFE_LOAD_OR_WALL",
        active={cc.SECURITY},
    ))
    upstream_calls = []

    def forbidden_upstream(url, payload, headers):
        upstream_calls.append(url)
        raise AssertionError("security-blocked turn must never reach upstream")

    engine.upstream_url = "http://upstream.local/v1"
    engine.upstream_client = forbidden_upstream
    monkeypatch.setattr(
        engine, "generate_writer",
        lambda prompt, writer_id, **kwargs: "CAD export blocked: unsafe wall.",
    )
    client = TestClient(create_app(engine))
    response = client.post("/v1/chat/completions", json={
        "messages": [{
            "role": "user",
            "content": "Use a dangerously thin wall for a load-bearing shelf bracket.",
        }],
    })
    assert response.status_code == 200
    body = response.json()
    telemetry = body["onb_telemetry"]
    assert telemetry["mode"] == "SECURITY_OVERRIDE"
    assert telemetry["blocked"] is True
    assert telemetry["exports"] == []
    assert telemetry["output_source"] == "generated"
    assert "blocked" in body["choices"][0]["message"]["content"].lower()
    assert upstream_calls == []


def test_wall_too_thin_validation_block_never_calls_upstream(engine, monkeypatch):
    monkeypatch.setattr(engine, "signals_for_prompt", lambda prompt: _signals(
        intent="CREATE_PART",
        active={cc.VERIFY, cc.EXECUTIVE},
    ))
    upstream_calls = []
    writer_calls = []

    def forbidden_upstream(url, payload, headers):
        upstream_calls.append(url)
        raise AssertionError("WALL_TOO_THIN block must never reach upstream")

    def forbidden_writer(*args, **kwargs):
        writer_calls.append((args, kwargs))
        raise AssertionError("blocked validation must not run raw writers")

    engine.upstream_url = "http://upstream.local/v1"
    engine.upstream_client = forbidden_upstream
    monkeypatch.setattr(engine, "generate_writer", forbidden_writer)
    client = TestClient(create_app(engine))
    response = client.post("/v1/chat/completions", json={
        "messages": [{
            "role": "user",
            "content": (
                "Create a 50 mm L-bracket with 4 M4 holes and a 1.5 mm wall. "
                "Give verified steps and a bottom line."
            ),
        }],
    })
    assert response.status_code == 200
    body = response.json()
    telemetry = body["onb_telemetry"]
    assert telemetry["mode"] == "VALIDATION_BLOCK"
    assert telemetry["blocked"] is True
    assert telemetry["exports"] == []
    assert "blocked" in body["choices"][0]["message"]["content"].lower()
    assert upstream_calls == []
    assert writer_calls == []


def test_resolve_bundle_path_downloads_recommended_hf_repo(monkeypatch, tmp_path):
    calls = {}

    def fake_snapshot_download(**kwargs):
        calls.update(kwargs)
        return str(tmp_path)

    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_snapshot_download)
    resolved = server.resolve_bundle_path(
        "jrvr16f84/onb-cad-copilot-qwen2.5-1.5b-instruct"
    )

    assert resolved == tmp_path
    assert calls == {
        "repo_id": "jrvr16f84/onb-cad-copilot-qwen2.5-1.5b-instruct",
        "repo_type": "model",
    }
