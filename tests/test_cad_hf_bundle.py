"""Offline tests for the published CAD bundle loader and --from-hf wiring."""

from __future__ import annotations

from pathlib import Path

import pytest

from examples.cad_copilot import hf_bundle
from examples.cad_copilot import run_cad_eval as rce


def _fake_bundle(root: Path, *, omit: str | None = None) -> Path:
    for rel in hf_bundle.REQUIRED_FILES:
        if rel == omit:
            continue
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"{}" if path.suffix == ".json" else b"stub")
    return root


def test_download_hf_bundle_defaults_and_validates(tmp_path):
    bundle = _fake_bundle(tmp_path / "bundle")
    calls = {}

    def fake_download(**kwargs):
        calls.update(kwargs)
        return bundle

    result = hf_bundle.download_hf_bundle(downloader=fake_download)

    assert result == bundle
    assert calls == {
        "repo_id": "jrvr16f84/onb-cad-copilot-qwen2.5-1.5b-instruct",
        "repo_type": "model",
    }
    assert hf_bundle.bundle_summary(result)["profile"] == "host_profile.pt"


def test_download_hf_bundle_forwards_revision_and_local_dir(tmp_path):
    bundle = _fake_bundle(tmp_path / "bundle")
    calls = {}

    def fake_download(**kwargs):
        calls.update(kwargs)
        return bundle

    hf_bundle.download_hf_bundle(
        "custom/repo",
        revision="abc123",
        local_dir=tmp_path / "pull",
        cache_dir=tmp_path / "cache",
        downloader=fake_download,
    )

    assert calls["repo_id"] == "custom/repo"
    assert calls["repo_type"] == "model"
    assert calls["revision"] == "abc123"
    assert calls["local_dir"] == str(tmp_path / "pull")
    assert calls["cache_dir"] == str(tmp_path / "cache")


def test_download_hf_bundle_rejects_incomplete_bundle(tmp_path):
    bundle = _fake_bundle(tmp_path / "bundle", omit="sensors/cad_safety.pt")

    with pytest.raises(hf_bundle.HfBundleError, match="sensors/cad_safety.pt"):
        hf_bundle.download_hf_bundle(downloader=lambda **_: bundle)


def test_from_hf_maps_bundle_paths_into_run_eval(monkeypatch, tmp_path):
    bundle = _fake_bundle(tmp_path / "bundle")
    calls = {}

    monkeypatch.setattr(
        rce,
        "download_hf_bundle",
        lambda repo_id, **kwargs: calls.update(
            {"repo_id": repo_id, **kwargs}
        ) or bundle,
    )

    def fake_run_eval(**kwargs):
        calls["run_eval"] = kwargs
        return {
            "sensor_accuracy": {
                "cad_intent": {"accuracy": 1.0},
                "cad_safety": {"accuracy": 1.0},
            },
            "writer_gates": {},
            "raw_audit": {},
            "idle_ppl": {"drift_pct": 0.0},
            "idle_logit_diff": 0.0,
            "live_mutation": {"after": {"exports": {}}},
            "cases": [],
        }

    monkeypatch.setattr(rce, "run_eval", fake_run_eval)

    assert rce.main([
        "--from-hf",
        "--device", "cpu",
        "--out-dir", str(tmp_path / "out"),
        "--report", str(tmp_path / "out" / "report.json"),
        "--results", str(tmp_path / "out" / "RESULTS.md"),
    ]) == 0

    assert calls["repo_id"] == hf_bundle.DEFAULT_HF_REPO
    run_kwargs = calls["run_eval"]
    assert run_kwargs["profile"] == str(bundle / "host_profile.pt")
    assert run_kwargs["student_dir"] == str(bundle)
    assert run_kwargs["sensor_dir"] == str(bundle / "sensors")
    assert run_kwargs["writer_dir"] == str(bundle / "writers")
