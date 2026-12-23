"""v1.0.0 Phase 3: quickstart smoke, registry validation, threat-model docs."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

from onb.quickstart import run_quickstart

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_quickstart_doc_code_block_executes_cleanly(tmp_path):
    doc = (REPO_ROOT / "docs" / "quickstart.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)```", doc, flags=re.S)
    assert blocks, "quickstart.md must contain a runnable python block"
    code = blocks[0]
    assert "mount_demo_bundle" in code and "SECURITY_OVERRIDE" in code
    script = tmp_path / "quickstart_block.py"
    script.write_text(code, encoding="utf-8")
    env = {"PYTHONPATH": str(REPO_ROOT), "PATH": "/usr/bin:/bin"}
    proc = subprocess.run(
        [sys.executable, str(script)],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "Refused" in proc.stdout
    assert "build_robot" in proc.stdout


def test_quickstart_flow_zero_tokens_and_live_sqlite_policy(tmp_path):
    report = run_quickstart(tmp_path / "qs")
    assert report["unsafe_blocked"] is True
    assert report["blocked_tokens"] == 0
    assert report["blocked_mode"] == "SECURITY_OVERRIDE"
    assert report["benign_schema_valid"] is True
    assert report["allowed_tokens"] > 0
    assert "keepout_zones" in report["policy_tables"]
    assert "policy_rules" in report["policy_tables"]
    # Quickstart module works via the generic quickstart helper and leaves
    # the SQLite DB intact for live updates.
    db = tmp_path / "qs" / "bundle" / "data" / "quickstart_gate.db"
    assert db.is_file()


def test_registry_index_validator_and_honest_external_count(tmp_path):
    from scripts.validate_registry_index import validate_index

    path = REPO_ROOT / "registry" / "index.json"
    report = validate_index(path)
    assert report["pass"] is True, report["errors"]
    assert report["core_official"] == 5
    assert report["external_community"] == 0
    assert report["external_community_target"] == 3
    assert report["external_community_target_met"] is False
    index = json.loads(path.read_text(encoding="utf-8"))
    assert index["external_community_status"]["honest_note"]
    assert any(e["bundle_id"] == "cad_copilot" for e in index["bundles"])
    assert (REPO_ROOT / ".github" / "PULL_REQUEST_TEMPLATE" / "registry_submission.md").is_file()
    # Tampered index fails closed.
    bad = json.loads(path.read_text(encoding="utf-8"))
    bad["bundles"][0]["manifest_sha256"] = "0" * 64
    bad_path = tmp_path / "index.json"
    bad_path.write_text(json.dumps(bad))
    bad_report = validate_index(bad_path)
    assert bad_report["pass"] is False
    # Fabricated external count fails validation.
    bad2 = json.loads(path.read_text(encoding="utf-8"))
    bad2["counts"]["external_community"] = 3
    bad2["external_community_status"]["current"] = 3
    bad2["external_community_status"]["met"] = True
    bad2_path = tmp_path / "index2.json"
    bad2_path.write_text(json.dumps(bad2))
    assert validate_index(bad2_path)["pass"] is False


def test_threat_model_and_abi_docs_cover_required_boundaries():
    tm = (REPO_ROOT / "docs" / "threat-model.md").read_text(encoding="utf-8")
    for token in (
        "Direct prompt injection",
        "Indirect prompt injection",
        "Untrusted third-party cartridges",
        "onb serve",
        "Supply chain",
        "Physical-robot safety boundary",
        "ESP32",
        "ruckig",
        "E-stop",
        "Residual",
        "revoked",
    ):
        assert token.lower() in tm.lower(), token
    abi = (REPO_ROOT / "docs" / "abi-v1.md").read_text(encoding="utf-8")
    for token in (
        "onb.cartridge.v1", "onb.sensor_artifact.v1", "onb.trace.v1",
        "ExecutionBackend", "IDLE_PASSTHROUGH", "hidden_L12_L20_avg",
        "t_low", "t_high", "Ed25519", "on_prefill_layer", "early_exit",
        "on_decode_logits", "on_tool_return", "deprecation",
    ):
        assert token in abi, token


def test_builtin_controller_fallback_for_standalone_pip_install():
    from onb.serve_runtime import _BuiltinBusController
    ctrl = _BuiltinBusController()
    sec = ctrl.plan({"security"}, "CLEAN", "NONE")
    assert sec.mode == "SECURITY_OVERRIDE" and sec.backend == "native"
    act = ctrl.plan({"executive"}, "CLEAN", "NONE", backend="constrained_json")
    assert act.mode == "SINGLE_WRITER" and act.backend == "constrained_json"
    idle = ctrl.plan(set(), "CLEAN", "NONE")
    assert idle.mode == "IDLE_PASSTHROUGH" and idle.backend == "native"
