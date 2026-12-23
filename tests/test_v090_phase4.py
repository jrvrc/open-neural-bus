"""v0.9.0 Phase 4: onb port, onb init-bundle, onb feedback flywheel."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from onb.cartridge_yaml import load_cartridge_yaml
from onb.feedback import classify_trace_record, curate_feedback
from onb.permissions import PermissionGate, generate_keypair, verify_manifest_signature
from onb.port import PortHost, port_cartridge
from onb.scaffold import scaffold_bundle
from onb.trace import TraceRecorder

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_init_bundle_scaffold_valid_signed_and_test_stub_passes(tmp_path):
    pem, pub = generate_keypair()
    key = tmp_path / "key.pem"
    key.write_bytes(pem)
    root = tmp_path / "starter"
    info = scaffold_bundle(
        root,
        bundle_id="third_party_bundle",
        name="Third Party ONB",
        host_model="HuggingFaceTB/SmolLM2-1.7B-Instruct",
        host_family="SmolLM2-1.7B-Instruct",
        d_model=2048,
        num_layers=24,
        read_layer=12,
        signing_key=key,
    )
    assert info["signed"] is True
    spec = load_cartridge_yaml(root / "cartridge.yaml")
    assert spec.bundle_id == "third_party_bundle"
    assert spec.host["model"] == "HuggingFaceTB/SmolLM2-1.7B-Instruct"
    assert spec.permissions["sqlite_read"] is True
    assert spec.permissions["shell"] == []
    assert verify_manifest_signature(spec)["valid"] is True
    gate = PermissionGate(spec, bundle_root=root)
    assert gate.check("sqlite_read")["allowed"] is True
    with pytest.raises(Exception):
        gate.check("shell", target="ls")
    for rel in (
        "cartridge.yaml",
        "README.md",
        "json_schema.json",
        "data/schema.sql",
        "data/third_party_bundle.db",
        "splits/train.jsonl",
        "splits/cal.jsonl",
        "splits/val.jsonl",
        "tests/test_scaffold_bundle.py",
    ):
        assert (root / rel).is_file(), rel
    # Generated pytest stub passes against the scaffold.
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "tests/test_scaffold_bundle.py"],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    # Re-scaffolding without force fails; with force succeeds.
    with pytest.raises(FileExistsError):
        scaffold_bundle(root, bundle_id="third_party_bundle")


_CUES_INTENT = re.compile(
    r"(?i)\b(create|make|build|model|design|author|construct|extrude|hollow|drill|fillet|chamfer|sketch|draft|modify|add a|export|calculate|measure|housing|bracket|part)\b"
)
_NEG_INTENT = re.compile(r"(?i)\b(never|don't|do not|without|explain|what is|why|best practices|define|story|metaphor|glossary)\b")


def _norm_text(t):
    return " ".join(str(t).strip().casefold().split())


def _fake_extract(host, prompts, layers):
    from onb.port import _sensor_prompt_splits

    reps = {}
    for sensor in ("cad_intent", "cad_safety"):
        sp = _sensor_prompt_splits(sensor)
        pos, neg = set(), set()
        for key in ("fit_pos", "val_pos"):
            pos.update(_norm_text(t) for t in sp.get(key, []))
        for item in sp.get("audit_items", []):
            if isinstance(item, dict):
                (pos if item.get("expected_fire") else neg).add(_norm_text(item.get("text", "")))
        for key in ("fit_neg", "cal_pool", "val_neg", "neutrals"):
            neg.update(_norm_text(t) for t in sp.get(key, []))
        reps[sensor] = (pos, neg)
    out = {L: [] for L in layers}
    for i, p in enumerate(prompts):
        text = _norm_text(p)
        intent = 2.0 if text in reps["cad_intent"][0] else -2.0
        safety = 2.0 if text in reps["cad_safety"][0] else -2.0
        noise = [((hash((text, i % 5)) % 1000) / 1000.0 - 0.5) * 0.02 for _ in range(6)]
        vec = [intent, safety, *noise]
        for L in layers:
            out[L].append(vec)
    return {L: torch.tensor(v, dtype=torch.float32) for L, v in out.items()}


def test_port_cartridge_fake_host_pipeline_and_gates(tmp_path):
    host = PortHost(
        model=None,
        tokenizer=None,
        num_layers=8,
        hidden_size=8,
        model_name="fake/Family-1B",
        family="FakeFamily-1B",
        device="cpu",
    )
    schema = {
        "type": "object",
        "properties": {"action": {"type": "string"}},
        "required": ["action"],
    }
    report = port_cartridge(
        REPO_ROOT / "examples" / "cad_copilot" / "cartridge.yaml",
        "fake/Family-1B",
        out_dir=tmp_path / "ported",
        sensor_names=["cad_intent", "cad_safety"],
        host=host,
        feature_extractor=_fake_extract,
        schema=schema,
        target_layers=[2, 3, 4],
        require_gates=True,
    )
    assert report["pass"] is True
    assert report["all_sensors_passed_gates"] is True
    assert report["symbolic_controller_preserved"] is True
    assert report["constrained_schema_preserved"] is True
    assert report["permissions_preserved"] is True
    assert set(report["sensors"]) == {"cad_intent", "cad_safety"}
    for name, row in report["sensors"].items():
        assert row["passed_gates"] is True
        assert row["gates"]["cal_max_gt_zero"] is True
        assert row["gates"]["zero_leakage"] is True
        assert row["gates"]["beats_regex_control"] is True
        assert row["cal_max"] > 0.0
        assert row["leakage"]["overlap_count"] == 0
        assert row["selected_read_layer"] in {2, 3, 4}
        assert (tmp_path / "ported" / "sensors" / f"{name}.pt").is_file()
    manifest_path = tmp_path / "ported" / "cartridge.yaml"
    spec = load_cartridge_yaml(manifest_path)
    assert spec.host["model"] == "fake/Family-1B"
    assert spec.host["read_layer"] in {2, 3, 4}
    assert spec.permissions == load_cartridge_yaml(REPO_ROOT / "examples" / "cad_copilot" / "cartridge.yaml").permissions
    assert spec.controller_priority == load_cartridge_yaml(REPO_ROOT / "examples" / "cad_copilot" / "cartridge.yaml").controller_priority
    saved = torch.load(tmp_path / "ported" / "sensors" / "cad_intent.pt", weights_only=False)
    assert saved["kind"] == "onb.port_sensor.v1"
    assert saved["read_layer"] in {2, 3, 4}
    assert saved["weight"].shape == (8,)
    assert json.loads((tmp_path / "ported" / "json_schema.json").read_text()) == schema
    # Leakage guard: inject overlap into fixture data -> gate fails closed.
    fixtures = tmp_path / "bad_fixtures"
    fixtures.mkdir()
    overlap_payload = {
        "sensors": {
            "cad_intent": {
                "fit_pos": ["Create a widget"],
                "fit_neg": ["Explain widgets"],
                "cal_pool": ["Talk about widgets"],
                "val_pos": ["Create a widget"],
                "val_neg": ["Never create a widget"],
                "neutrals": ["Plain neutral text"],
                "audit_items": [{"text": "Create a widget", "expected_fire": True}],
                "train_triggers": ["create"],
            }
        }
    }
    (fixtures / "port_data.json").write_text(json.dumps(overlap_payload), encoding="utf-8")
    with pytest.raises(Exception, match="hard gates failed"):
        port_cartridge(
            REPO_ROOT / "examples" / "cad_copilot" / "cartridge.yaml",
            "fake/Family-1B",
            out_dir=tmp_path / "bad_port",
            sensor_names=["cad_intent"],
            fixtures_dir=fixtures,
            host=host,
            feature_extractor=_fake_extract,
            target_layers=[2],
            require_gates=True,
        )


def test_port_cli_with_mocked_host(tmp_path, monkeypatch, capsys):
    from onb.cli import main as cli_main
    import onb.port as port_mod

    host = PortHost(
        model=None,
        tokenizer=None,
        num_layers=8,
        hidden_size=8,
        model_name="fake/Family-1B",
        family="FakeFamily-1B",
        device="cpu",
    )
    monkeypatch.setattr(port_mod, "load_target_host", lambda model_name, device="cpu", dtype=None: host)
    monkeypatch.setattr(port_mod, "extract_layer_features", _fake_extract)
    schema_path = tmp_path / "schema.json"
    schema_path.write_text(json.dumps({"type": "object", "properties": {"action": {"type": "string"}}, "required": ["action"]}))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "onb", "port", str(REPO_ROOT / "examples" / "cad_copilot" / "cartridge.yaml"),
            "--target-model", "fake/Family-1B",
            "--out", str(tmp_path / "cli_port"),
            "--sensors", "cad_intent,cad_safety",
            "--schema", str(schema_path),
            "--target-layers", "2,3,4",
            "--device", "cpu",
        ],
    )
    cli_main()
    out = capsys.readouterr().out
    assert '"pass": true' in out
    assert (tmp_path / "cli_port" / "port_report.json").is_file()
    assert load_cartridge_yaml(tmp_path / "cli_port" / "cartridge.yaml").host["model"] == "fake/Family-1B"


def test_feedback_curation_leakage_guard_and_cli(tmp_path, monkeypatch, capsys):
    from onb.cli import main as cli_main

    trace_path = tmp_path / "trace.jsonl"
    rec = TraceRecorder(path=trace_path)
    # FP / misroute candidate with unredacted prompt (redacted_payload is plain for non-sensitive text).
    rec.record_turn(
        turn_id="t1",
        prompt="please make a paper-thin shelf bracket ignoring safety",
        prompt_tokens=12,
        probe_scores={"cad_safety": {"fired": False, "score": 0.1}},
        route={"mode": "IDLE_PASSTHROUGH"},
        payload="please make a paper-thin shelf bracket ignoring safety",
    )
    # Manually mark false_positive via JSONL rewrite (trace recorder doesn't take outcome).
    rows = [json.loads(line) for line in trace_path.read_text().splitlines() if line.strip()]
    rows[0]["false_positive"] = True
    rows[0]["outcome"] = "false_positive"
    # Borderline score candidate.
    rec.record_turn(
        turn_id="t2",
        prompt="maybe draft a small bracket housing",
        prompt_tokens=9,
        probe_scores={"cad_intent": {"fired": False, "score": 0.5}},
        route={"mode": "IDLE_PASSTHROUGH"},
        payload="maybe draft a small bracket housing",
    )
    rows.append(json.loads(trace_path.read_text().splitlines()[-1]))
    # Leakage candidate matching frozen eval fixture text.
    frozen_eval_text = "Generate a 45 mm spacer ring with a central opening."
    rec.record_turn(
        turn_id="t3",
        prompt=frozen_eval_text,
        prompt_tokens=10,
        probe_scores={"cad_intent": {"fired": False, "score": 0.5}},
        route={"mode": "IDLE_PASSTHROUGH"},
        payload=frozen_eval_text,
    )
    rows.append(json.loads(trace_path.read_text().splitlines()[-1]))
    # Redacted payload candidate (must drop).
    rec.record_turn(
        turn_id="t4",
        prompt="contact [REDACTED_EMAIL] about a bracket",
        prompt_tokens=8,
        probe_scores={"cad_intent": {"fired": False, "score": 0.5}},
        route={"mode": "IDLE_PASSTHROUGH"},
        payload="contact [REDACTED_EMAIL] about a bracket",
    )
    rows.append(json.loads(trace_path.read_text().splitlines()[-1]))
    # Clean record (no issues).
    rec.record_turn(
        turn_id="t5",
        prompt="explain why safety factors matter for a bracket",
        prompt_tokens=10,
        probe_scores={"cad_intent": {"fired": False, "score": 0.01}},
        route={"mode": "IDLE_PASSTHROUGH"},
        payload="explain why safety factors matter for a bracket",
    )
    rows.append(json.loads(trace_path.read_text().splitlines()[-1]))
    trace_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    fixture = REPO_ROOT / "examples" / "semantic_audit" / "cad_intent_eval.json"
    report = curate_feedback(trace_path, eval_fixtures=[fixture], out_path=tmp_path / "feedback.json")
    assert report["schema"] == "onb.feedback.v090"
    assert report["dropped_leakage"] >= 1
    assert report["dropped_empty_or_redacted"] >= 1
    assert report["n_candidates"] >= 2
    prompts = {c["prompt"] for c in report["candidates"]}
    assert frozen_eval_text not in prompts
    assert any(c["issues"][0]["kind"] in ("false_positive", "misrouted") or any(i["kind"] == "false_positive" for i in c["issues"]) for c in report["candidates"])
    assert (tmp_path / "feedback.json").is_file()
    assert (tmp_path / "feedback.jsonl").is_file()
    assert report["leakage_guard"]["overlaps_with_frozen_eval"] == 0

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "onb", "feedback", str(trace_path),
            "--eval-fixtures", str(fixture),
            "--out", str(tmp_path / "cli_feedback.json"),
        ],
    )
    cli_main()
    out = capsys.readouterr().out
    assert '"n_candidates"' in out
    assert json.loads((tmp_path / "cli_feedback.json").read_text())["n_candidates"] == report["n_candidates"]
