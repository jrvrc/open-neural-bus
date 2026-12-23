"""v0.8.0 Phase 4: cartridge ABI, onb install, and sequential phase queue."""

from __future__ import annotations

import copy
import json
import os
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable, Sequence

import pytest
import torch
import yaml

from onb.cartridge_yaml import (
    CartridgeSchemaError,
    dump_cartridge_yaml,
    load_cartridge_yaml,
    validate_cartridge_yaml,
)
from onb.install import InstallError, install_bundle, sha256_file
from onb.phase_queue import (
    GuardDecision,
    PhaseQueue,
    PhaseQueueError,
    PhaseStep,
    parse_phase_steps,
    run_phase_queue,
)
from onb.forge import _parse_controller
from onb.permissions import generate_keypair as _generate_test_keypair, sign_manifest_dict as _sign_test_manifest
from onb.sensors import PrefillSensor
from onb.symbolic_runtime import SymbolicRuntime
from examples.cad_copilot.build_student import SpanSensorBuild
from examples.capability_router.db import registry_db
from examples.deterministic_controller_demo import (
    CLEAN,
    EXEC,
    SECURITY,
    VERIFY,
    WRITER_IDS,
    DeterministicBusController,
    PreparedDB,
    run_controlled,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
ALL_BUNDLES = (
    "cad_copilot",
    "devops_tools",
    "robotics_copilot",
    "capability_router",
    "graph2ros_copilot",
)
_TEST_PRIVATE_PEM, _TEST_PUBLIC_HEX = _generate_test_keypair()


OFFICIAL_HOST = {
    "model": "Qwen/Qwen2.5-1.5B-Instruct",
    "family": "Qwen2.5-1.5B-Instruct",
    "canon_id": "ONB-Canon-v1",
    "d_model": 1536,
    "num_layers": 28,
    "k_kernel": 48,
    "k_bus": 256,
    "n_slots": 6,
    "read_layer": 16,
}


# ---------------------------------------------------------------------------
# Synthetic bundle builder for portable install tests
# ---------------------------------------------------------------------------


def _make_host_profile(**overrides: Any) -> SimpleNamespace:
    values = {
        "model_name": OFFICIAL_HOST["model"],
        "canon_id": OFFICIAL_HOST["canon_id"],
        "d_model": OFFICIAL_HOST["d_model"],
        "num_layers": OFFICIAL_HOST["num_layers"],
        "k_kernel": OFFICIAL_HOST["k_kernel"],
        "k_bus": OFFICIAL_HOST["k_bus"],
        "slot_layers": [16, 18, 19, 21, 22, 24],
        "slots": {i: None for i in range(OFFICIAL_HOST["n_slots"])},
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _write_span_sensor(path: Path, name: str, k_bus: int = 256, read_layer: int = 16) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    head = PrefillSensor(
        weight=torch.zeros(2, k_bus),
        bias=torch.zeros(2),
        mu=torch.zeros(k_bus),
        sd=torch.ones(k_bus),
        keys=torch.zeros(2, k_bus),
        gate_threshold=0.5,
        labels=["ACTIVE", "OTHER"],
        slot="last_user_token",
    )
    sensor = SpanSensorBuild(
        name=name,
        active_labels=("ACTIVE", "OTHER"),
        closed_label="NONE",
        span_mode="last_user_token",
        key=torch.zeros(k_bus),
        head=head,
        threshold=0.5,
        sensor_slot_index=0,
        read_layer=read_layer,
    )
    sensor.save(path)


def _build_fake_bundle(
    root: Path,
    *,
    bundle_id: str = "demo_bundle",
    storage_kind: str = "sqlite_catalog",
    tags: Sequence[str] = ("DEMO_CAP",),
    sensor_name: str = "demo_intent",
    writer_names: Sequence[str] = ("demo_writer",),
    status: str = "published",
    verified: bool = True,
    with_cartridge: bool = True,
    spec_path: Path | None = None,
    profile_overrides: dict[str, Any] | None = None,
    host_overrides: dict[str, Any] | None = None,
    schema_sql: str | None = None,
    db_tables_sql: str | None = None,
) -> tuple[Path, Any, Path]:
    root.mkdir(parents=True, exist_ok=True)
    host_values = dict(OFFICIAL_HOST)
    if host_overrides:
        host_values.update(host_overrides)
    profile = _make_host_profile(**(profile_overrides or {}))
    host_profile_path = root / "host_profile.pt"
    torch.save(profile, host_profile_path)

    bundle_manifest = root / "bundle_manifest.json"
    bundle_manifest.write_text(
        json.dumps({"schema": "onb.bundle.v1", "bundle_id": bundle_id}) + "\n",
        encoding="utf-8",
    )

    sensor_path = root / "sensors" / f"{sensor_name}.pt"
    _write_span_sensor(sensor_path, sensor_name, host_values["k_bus"], host_values["read_layer"])

    writer_files: dict[str, dict[str, str]] = {}
    writer_paths: dict[str, str] = {}
    for writer_name in writer_names:
        wdir = root / "writers" / writer_name
        wdir.mkdir(parents=True, exist_ok=True)
        module_id = f"org.onb.{writer_name}"
        manifest = wdir / "manifest.json"
        manifest.write_text(
            json.dumps({
                "module_id": module_id,
                "k_bus": host_values["k_bus"],
                "n_slots": host_values["n_slots"],
                "canon_id": host_values["canon_id"],
            }) + "\n",
            encoding="utf-8",
        )
        keys = wdir / "keys.safetensors"
        weights = wdir / "weights.safetensors"
        keys.write_bytes(b"keys-stub")
        weights.write_bytes(b"weights-stub")
        writer_paths[writer_name] = f"writers/{writer_name}"
        writer_files[writer_name] = {
            "manifest.json": sha256_file(manifest),
            "keys.safetensors": sha256_file(keys),
            "weights.safetensors": sha256_file(weights),
        }

    required: list[str] = ["host_profile.pt", "bundle_manifest.json", sensor_path.relative_to(root).as_posix()]
    for writer_name in writer_names:
        for fname in ("manifest.json", "keys.safetensors", "weights.safetensors"):
            required.append(f"writers/{writer_name}/{fname}")

    if storage_kind == "none":
        storage: dict[str, Any] = {
            "kind": "none", "db": None, "schema": None, "manifest": None,
        }
    else:
        schema_rel = "data/schema.sql"
        db_rel = f"data/{bundle_id}.db"
        schema_path = root / schema_rel
        db_path = root / db_rel
        schema_path.parent.mkdir(parents=True, exist_ok=True)
        schema_path.write_text(
            schema_sql or "CREATE TABLE demo_items (id INTEGER PRIMARY KEY, name TEXT NOT NULL);\n",
            encoding="utf-8",
        )
        conn = sqlite3.connect(db_path)
        conn.executescript(
            db_tables_sql or "CREATE TABLE demo_items (id INTEGER PRIMARY KEY, name TEXT NOT NULL);\n"
        )
        conn.commit()
        conn.close()
        required.extend([db_rel, schema_rel])
        storage = {
            "kind": storage_kind,
            "db": db_rel,
            "schema": schema_rel,
            "manifest": None,
        }

    checksums = {rel: sha256_file(root / rel) for rel in required}
    host_block = {
        "model": host_values["model"],
        "family": host_values["family"],
        "profile_sha256": sha256_file(host_profile_path),
        "canon_id": host_values["canon_id"],
        "d_model": host_values["d_model"],
        "num_layers": host_values["num_layers"],
        "k_kernel": host_values["k_kernel"],
        "k_bus": host_values["k_bus"],
        "n_slots": host_values["n_slots"],
        "read_layer": host_values["read_layer"],
    }
    data = {
        "schema": "onb.cartridge.v1",
        "abi_version": "1.0",
        "forge_schema": "onb.forge.bundle.v1",
        "controller_contract": "deterministic-bus-v1",
        "bundle_id": bundle_id,
        "name": f"onb-{bundle_id}",
        "hf_repo_id": f"demo-owner/{bundle_id.replace('_', '-')}",
        "revision": "0123456789abcdef0123456789abcdef01234567",
        "revision_tag": "v0.7.1",
        "host": host_block,
        "capability_tags": list(tags),
        "summary": "synthetic install fixture",
        "registry": {
            "bundle_id": bundle_id,
            "status": status,
            "min_score": 0.5,
            "verified": bool(verified),
        },
        "sensors": {
            sensor_name: {
                "path": sensor_path.relative_to(root).as_posix(),
                "sha256": checksums[sensor_path.relative_to(root).as_posix()],
                "kind": "span_sensor",
            }
        },
        "writers": {
            writer_name: {
                "id": f"org.onb.{writer_name}",
                "path": writer_paths[writer_name],
                "files": writer_files[writer_name],
            }
            for writer_name in writer_names
        },
        "storage": storage,
        "controller": {
            "priority": ["security", *writer_names],
            "phase_schedule": [
                {
                    "writer": writer_name,
                    "max_tokens": 8,
                    "produces": [f"artifact_{idx}"],
                    "consumes": [],
                }
                for idx, writer_name in enumerate(writer_names)
            ],
            "symbolic_hook": None,
        },
        "required_files": required,
        "checksums": checksums,
        "permissions": {
            "sqlite_read": True,
            "sqlite_write": True,
            "fs_read": [],
            "fs_write": [],
            "shell": [],
            "network": [],
            "max_steps": 8,
        },
    }
    spec = validate_cartridge_yaml(data)
    signed = _sign_test_manifest(spec.to_dict(), _TEST_PRIVATE_PEM, key_id="pytest")
    spec = validate_cartridge_yaml(signed)
    if with_cartridge:
        spec_path = root / "cartridge.yaml"
    else:
        assert spec_path is not None
        spec_path.parent.mkdir(parents=True, exist_ok=True)
    spec_path.write_text(dump_cartridge_yaml(spec), encoding="utf-8")
    return root, spec, spec_path


def _rewrite_spec_file(spec_path: Path, mutate) -> Any:
    raw = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    mutate(raw)
    raw.pop("signature", None)
    spec = validate_cartridge_yaml(raw)
    signed = _sign_test_manifest(spec.to_dict(), _TEST_PRIVATE_PEM, key_id="pytest")
    spec = validate_cartridge_yaml(signed)
    spec_path.write_text(dump_cartridge_yaml(spec), encoding="utf-8")
    return spec


# ---------------------------------------------------------------------------
# Cartridge ABI schema validation
# ---------------------------------------------------------------------------


def test_all_five_committed_cartridge_schemas_validate():
    for bundle_id in ALL_BUNDLES:
        path = REPO_ROOT / "examples" / bundle_id / "cartridge.yaml"
        assert path.is_file(), f"missing {path}"
        spec = load_cartridge_yaml(path)
        assert spec.schema == "onb.cartridge.v1"
        assert spec.bundle_id == bundle_id
        assert len(spec.revision) == 40
        assert spec.revision_tag == "v0.7.1"
        assert spec.host["profile_sha256"] == (
            "b7d453abea5cfb316c35e2bfc78dfa68abd2090862cbb1de6ec6f151717b90c1"
        )
        assert spec.sensors and spec.writers and spec.required_files
        assert spec.checksums["host_profile.pt"] == spec.host["profile_sha256"]
        assert "bundle_manifest.json" in spec.checksums
        for sensor in spec.sensors:
            assert spec.checksums[sensor.path] == sensor.sha256
        for writer in spec.writers:
            assert writer.path == f"writers/{writer.name}"
            assert "manifest.json" in writer.files
        assert spec.storage["kind"] in {
            "none", "sqlite_catalog", "sqlite_robotics",
            "sqlite_registry", "sqlite_policy",
        }
        if spec.storage["kind"] == "none":
            assert spec.storage["db"] is None and spec.storage["schema"] is None
        else:
            assert spec.storage["db"] in spec.checksums
            assert spec.storage["schema"] in spec.checksums
        assert len(spec.controller_priority) >= 2
        assert spec.phase_schedule


def test_cartridge_schema_rejects_malformed_metadata(tmp_path):
    _, spec, spec_path = _build_fake_bundle(tmp_path / "bundle")
    raw = yaml.safe_load(spec_path.read_text(encoding="utf-8"))

    def expect_error(mutate, needle: str):
        bad = copy.deepcopy(raw)
        mutate(bad)
        with pytest.raises(CartridgeSchemaError, match=needle):
            validate_cartridge_yaml(bad)

    expect_error(lambda d: d.update({"unknown_top": 1}), "unknown key")
    expect_error(lambda d: d.update({"schema": "onb.cartridge.v2"}), "schema must be")
    expect_error(lambda d: d["sensors"]["demo_intent"].update({"sha256": "bad"}), "SHA-256")
    expect_error(
        lambda d: d["sensors"]["demo_intent"].update({"path": "../escape.pt"}),
        "must not contain parent traversal",
    )
    expect_error(
        lambda d: d["writers"]["demo_writer"].update({"path": "writers/other"}),
        "must be writers/demo_writer",
    )
    expect_error(
        lambda d: d.update({"revision": "main", "revision_tag": None}),
        "pinned commit SHA",
    )
    expect_error(
        lambda d: d["storage"].update({"db": None, "schema": None}),
        "requires db and schema",
    )
    expect_error(
        lambda d: d.update({"storage": {
            "kind": "none", "db": "x.db", "schema": "x.sql", "manifest": None,
        }}),
        "must not declare db/schema",
    )
    expect_error(
        lambda d: d["controller"].update({"phase_schedule": []}),
        "non-empty list",
    )
    expect_error(
        lambda d: d["controller"]["phase_schedule"][0].update({"max_tokens": 0}),
        ">= 1",
    )
    expect_error(
        lambda d: d["checksums"].update({"host_profile.pt": "0" * 64}),
        "checksum mismatch|does not match|must include|mismatch",
    )
    # Unknown phase key fails strict schema validation.
    expect_error(
        lambda d: d["controller"]["phase_schedule"][0].update({"bogus": True}),
        "unknown key",
    )


# ---------------------------------------------------------------------------
# One-command install
# ---------------------------------------------------------------------------


def test_install_mounts_sensors_writers_storage_and_auto_registers(tmp_path):
    root, spec, _ = _build_fake_bundle(tmp_path / "bundle")
    registry_path = tmp_path / "registry.db"
    result = install_bundle(root, registry_path=registry_path)
    try:
        assert result.registered is True
        assert result.dry_run is False
        assert result.bundle_id == "demo_bundle"
        assert set(result.sensors) == {"demo_intent"}
        assert isinstance(result.sensors["demo_intent"], SpanSensorBuild)
        assert result.sensors["demo_intent"].name == "demo_intent"
        assert result.writer_module_ids == {"demo_writer": "org.onb.demo_writer"}
        assert result.storage_kind == "sqlite_catalog"
        assert result.storage_db and result.storage_db.is_file()
        assert result.sqlite_connection is not None
        row = result.sqlite_connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='demo_items'"
        ).fetchone()
        assert row is not None
        summary = result.summary()
        assert summary["host_family"] == "Qwen2.5-1.5B-Instruct"
        assert summary["registered"] is True
    finally:
        result.close()

    conn = registry_db.init_db(registry_path)
    try:
        assert registry_db.is_installed_active(conn, "demo_bundle") is True
        rec = registry_db.get_bundle(conn, "demo_bundle")
        assert rec is not None
        assert rec.hf_repo_id == "demo-owner/demo-bundle"
        assert rec.host_family == "Qwen2.5-1.5B-Instruct"
        assert rec.capability_tags == ("DEMO_CAP",)
        assert rec.status == "published"
        assert rec.verified is True
        assert rec.install_cmd == "onb install demo-owner/demo-bundle"
    finally:
        conn.close()


def test_install_accepts_storage_none_bundle(tmp_path):
    root, _, _ = _build_fake_bundle(
        tmp_path / "bundle", bundle_id="no_db", storage_kind="none",
        tags=("NO_DB",),
    )
    reg = tmp_path / "reg.db"
    result = install_bundle(root, registry_path=reg)
    try:
        assert result.storage_kind == "none"
        assert result.storage_db is None and result.storage_schema is None
        assert result.sqlite_connection is None
        assert result.registered is True
    finally:
        result.close()


def test_install_cli_dry_run_and_real_install_json(tmp_path, monkeypatch, capsys):
    root, _, _ = _build_fake_bundle(tmp_path / "bundle")
    from onb import cli as onb_cli

    dry_reg = tmp_path / "dry_registry.db"
    monkeypatch.setattr(
        sys, "argv",
        ["onb", "install", str(root), "--registry", str(dry_reg), "--dry-run", "--json"],
    )
    onb_cli.main()
    payload = json.loads(capsys.readouterr().out)
    assert payload["dry_run"] is True
    assert payload["registered"] is False
    assert not dry_reg.exists()

    real_reg = tmp_path / "real_registry.db"
    monkeypatch.setattr(
        sys, "argv",
        ["onb", "install", str(root), "--registry", str(real_reg), "--json"],
    )
    onb_cli.main()
    payload = json.loads(capsys.readouterr().out)
    assert payload["dry_run"] is False
    assert payload["registered"] is True
    assert payload["sensors"] == ["demo_intent"]
    assert payload["writers"] == {"demo_writer": "org.onb.demo_writer"}
    assert payload["storage"]["kind"] == "sqlite_catalog"
    conn = registry_db.init_db(real_reg)
    try:
        assert registry_db.is_installed_active(conn, "demo_bundle")
    finally:
        conn.close()


def test_install_external_spec_and_injected_downloader(tmp_path):
    external_spec = tmp_path / "spec" / "cartridge.yaml"
    root, spec, spec_path = _build_fake_bundle(
        tmp_path / "snapshot", with_cartridge=False, spec_path=external_spec,
    )
    reg = tmp_path / "reg.db"
    result = install_bundle(root, spec_path=spec_path, registry_path=reg)
    try:
        assert result.registered and result.revision == spec.revision
    finally:
        result.close()

    calls: list[dict[str, Any]] = []

    def fake_download(**kwargs):
        calls.append(kwargs)
        return root

    reg2 = tmp_path / "reg2.db"
    result2 = install_bundle(
        spec.hf_repo_id,
        spec_path=spec_path,
        downloader=fake_download,
        registry_path=reg2,
        repo_type="model",
    )
    try:
        assert result2.registered is True
    finally:
        result2.close()
    assert calls == [{
        "repo_id": spec.hf_repo_id,
        "repo_type": "model",
        "revision": spec.revision,
    }]

    # Repo / revision pin mismatches fail closed.
    with pytest.raises(InstallError, match="does not match cartridge.yaml hf_repo_id"):
        install_bundle("other/repo", spec_path=spec_path, downloader=fake_download)
    with pytest.raises(InstallError, match="does not match pinned cartridge.yaml revision"):
        install_bundle(spec.hf_repo_id, spec_path=spec_path, revision="f" * 40,
                       downloader=fake_download)

    # A snapshot with no cartridge.yaml and no --spec fails validation.
    with pytest.raises(InstallError, match="cartridge.yaml not found"):
        install_bundle(root, registry_path=tmp_path / "nope.db")

    def broken_download(**kwargs):
        raise RuntimeError("network down")

    with pytest.raises(InstallError, match="failed to download"):
        install_bundle(spec.hf_repo_id, spec_path=spec_path, downloader=broken_download)


def test_install_validation_failures_leave_registry_untouched(tmp_path):
    # Tampered artifact checksum.
    root, _, _ = _build_fake_bundle(tmp_path / "tampered")
    (root / "sensors" / "demo_intent.pt").write_bytes(b"tampered")
    reg = tmp_path / "reg_tampered.db"
    with pytest.raises(InstallError, match="checksum mismatch for sensors/demo_intent.pt"):
        install_bundle(root, registry_path=reg)
    assert not reg.exists()

    # Incomplete snapshot (missing writer weight).
    root2, _, _ = _build_fake_bundle(tmp_path / "incomplete")
    (root2 / "writers" / "demo_writer" / "weights.safetensors").unlink()
    reg2 = tmp_path / "reg_incomplete.db"
    with pytest.raises(InstallError, match="incomplete bundle"):
        install_bundle(root2, registry_path=reg2)
    assert not reg2.exists()

    # Host-profile field mismatch (checksum updated so compatibility check runs).
    root3, _, spec_path3 = _build_fake_bundle(tmp_path / "host_mismatch")
    bad_profile = _make_host_profile(d_model=768)
    torch.save(bad_profile, root3 / "host_profile.pt")
    new_sha = sha256_file(root3 / "host_profile.pt")
    _rewrite_spec_file(
        spec_path3,
        lambda d: (
            d["checksums"].update({"host_profile.pt": new_sha}),
            d["host"].update({"profile_sha256": new_sha}),
        ),
    )
    reg3 = tmp_path / "reg_host.db"
    with pytest.raises(InstallError, match="host profile incompatible: d_model=768"):
        install_bundle(root3, registry_path=reg3)
    assert not reg3.exists()

    # Storage schema declares a table missing from the SQLite engine.
    root4, _, spec_path4 = _build_fake_bundle(tmp_path / "bad_storage")
    schema_path = root4 / "data" / "schema.sql"
    schema_path.write_text(
        "CREATE TABLE other_table (id INTEGER PRIMARY KEY);\n", encoding="utf-8"
    )
    new_schema_sha = sha256_file(schema_path)
    _rewrite_spec_file(
        spec_path4,
        lambda d: d["checksums"].update({"data/schema.sql": new_schema_sha}),
    )
    reg4 = tmp_path / "reg_storage.db"
    with pytest.raises(InstallError, match="missing tables: other_table"):
        install_bundle(root4, registry_path=reg4)


def test_install_registry_failure_rolls_back_new_and_existing_rows(tmp_path, monkeypatch):
    root, _, spec_path = _build_fake_bundle(tmp_path / "bundle")
    reg = tmp_path / "reg.db"

    real_set_installed = registry_db.set_installed

    def boom(conn, bundle_id, active=True):
        raise RuntimeError("simulated registry write failure")

    monkeypatch.setattr(registry_db, "set_installed", boom)
    with pytest.raises(InstallError, match="failed to register demo_bundle"):
        install_bundle(root, registry_path=reg)
    conn = registry_db.init_db(reg)
    try:
        assert registry_db.get_bundle(conn, "demo_bundle") is None
        assert registry_db.is_installed_active(conn, "demo_bundle") is False
    finally:
        conn.close()

    # Pre-existing installed row is restored after a failed re-install.
    monkeypatch.setattr(registry_db, "set_installed", real_set_installed)
    result = install_bundle(root, registry_path=reg)
    result.close()
    conn = registry_db.init_db(reg)
    try:
        before = registry_db.get_bundle(conn, "demo_bundle")
        assert before is not None and before.capability_tags == ("DEMO_CAP",)
        assert registry_db.is_installed_active(conn, "demo_bundle")
    finally:
        conn.close()
    _rewrite_spec_file(
        spec_path,
        lambda d: d.update({"capability_tags": ["NEW_CAP"], "summary": "new summary"}),
    )
    monkeypatch.setattr(registry_db, "set_installed", boom)
    with pytest.raises(InstallError, match="failed to register demo_bundle"):
        install_bundle(root, registry_path=reg)
    conn = registry_db.init_db(reg)
    try:
        after = registry_db.get_bundle(conn, "demo_bundle")
        assert after is not None
        assert after.capability_tags == ("DEMO_CAP",)
        assert after.summary == "synthetic install fixture"
        assert registry_db.is_installed_active(conn, "demo_bundle") is True
    finally:
        conn.close()


def test_install_mounting_failure_unmounts_partial_writers(
    tmp_path, monkeypatch
):
    root, _, _ = _build_fake_bundle(
        tmp_path / "bundle", writer_names=("demo_a", "demo_b"),
    )
    reg = tmp_path / "reg.db"

    class FakeRuntime:
        device = "cpu"

        def __init__(self) -> None:
            self.mounted: list[str] = []
            self.unmounted: list[str] = []

        def mount(self, cartridge: Any) -> None:
            self.mounted.append(cartridge.module_id)

        def unmount(self, module_id: str) -> None:
            self.unmounted.append(module_id)
            if module_id in self.mounted:
                self.mounted.remove(module_id)

    calls = {"n": 0}

    def fake_load_nmod(path: str, device: str = "cpu"):
        calls["n"] += 1
        name = Path(path).name
        if calls["n"] == 2:
            return SimpleNamespace(module_id="org.onb.wrong")
        return SimpleNamespace(module_id=f"org.onb.{name}")

    import onb.cartridge as cartridge_mod

    monkeypatch.setattr(cartridge_mod, "load_nmod", fake_load_nmod)
    runtime = FakeRuntime()
    with pytest.raises(InstallError, match="loaded module_id"):
        install_bundle(root, registry_path=reg, target_runtime=runtime)
    assert runtime.mounted == []
    assert runtime.unmounted == ["org.onb.demo_a"]
    assert not reg.exists()

    # Successful mount path records all writer module IDs.
    calls["n"] = 0
    runtime2 = FakeRuntime()
    monkeypatch.setattr(
        cartridge_mod,
        "load_nmod",
        lambda path, device="cpu": SimpleNamespace(
            module_id=f"org.onb.{Path(path).name}"
        ),
    )
    result = install_bundle(root, registry_path=reg, target_runtime=runtime2)
    try:
        assert result.mounted_writers == [
            "org.onb.demo_a", "org.onb.demo_b",
        ]
        assert runtime2.mounted == result.mounted_writers
    finally:
        result.close()


def test_install_all_pinned_v071_bundles_when_snapshot_dir_available(tmp_path):
    pinned = Path(
        os.environ.get("ONB_PINNED_BUNDLES_DIR", "/tmp/opencode/pinned_v071")
    )
    if not pinned.is_dir():
        pytest.skip("pinned v0.7.1 snapshots not available locally")
    expected = {
        "cad_copilot": ("cad_intent", "cad_safety"),
        "devops_tools": ("tools_intent", "tools_safety"),
        "robotics_copilot": ("robot_intent", "robot_safety"),
        "capability_router": ("capability_gap_intent", "capability_domain"),
        "graph2ros_copilot": ("ros2_graph_intent", "ros2_graph_safety"),
    }
    reg = tmp_path / "registry.db"
    for bundle_id in ALL_BUNDLES:
        root = pinned / bundle_id
        if not root.is_dir():
            pytest.skip(f"pinned snapshot directory missing: {root}")
        spec_path = REPO_ROOT / "examples" / bundle_id / "cartridge.yaml"
        result = install_bundle(root, spec_path=spec_path, registry_path=reg)
        try:
            assert result.registered is True
            assert set(result.sensors) == set(expected[bundle_id])
            assert len(result.writer_module_ids) >= 2
            assert result.storage_kind != "none" or bundle_id == "devops_tools"
        finally:
            result.close()
    conn = registry_db.init_db(reg)
    try:
        for bundle_id in ALL_BUNDLES:
            assert registry_db.is_installed_active(conn, bundle_id) is True
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Sequential multi-step phase queue
# ---------------------------------------------------------------------------


class _OrderTokenizer:
    eos_token_id = 9

    def __call__(self, text, return_tensors=None, add_special_tokens=True, **kwargs):
        del return_tensors, add_special_tokens, kwargs
        ids = [1, 2]
        return SimpleNamespace(input_ids=torch.tensor([ids]))

    def decode(self, ids, skip_special_tokens=True):
        del skip_special_tokens
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        return " ".join(str(i) for i in ids)


class _QueueRuntime:
    def __init__(
        self,
        active: Iterable[str],
        policy: str,
        ops: str,
        tokens: Sequence[int],
        *,
        cartridges: Sequence[str] | None = None,
        on_step=None,
    ) -> None:
        self.tokenizer = _OrderTokenizer()
        self.device = torch.device("cpu")
        names = list(cartridges or (SECURITY, EXEC, VERIFY))
        self.cartridges = {name: object() for name in names}
        self.active = set(active)
        self.policy = policy
        self.ops = ops
        self._tokens = iter(tokens)
        self._next = None
        self._forced_modules: set[str] = set()
        self.writers: list[str | None] = []
        self.active_writers: set[str] = set()
        self.max_active_writers = 0
        self.appended: list[Any] = []
        self.restored = False
        self.steps = 0
        self.on_step = on_step

    def reset(self) -> None:
        self.writers = []

    def restore(self) -> None:
        self.restored = True

    def prefill_sensors_and_gates(self, ids):
        del ids
        self._next = next(self._tokens)
        return set(self.active), self.policy, self.ops, "pkv"

    def last_token(self, seen_ids=None, repetition_penalty=1.0, prefix_ids=None):
        del seen_ids, repetition_penalty, prefix_ids
        return torch.tensor([[self._next]])

    def set_active_writer(self, writer_id):
        self.writers.append(writer_id)
        self.active_writers = set() if writer_id is None else {writer_id}
        self.max_active_writers = max(
            self.max_active_writers, len(self.active_writers)
        )

    def writer_id_for(self, name):
        if name is None:
            return None
        return name if name in self.cartridges else WRITER_IDS.get(name)

    def prefill_with_writer(self, ids, writer_id):
        del ids
        self.set_active_writer(writer_id)
        self._forced_modules = (
            set() if writer_id is None else {writer_id}
        )
        return "pkv-writer"

    def append_context_tokens(self, ids, past_key_values):
        self.appended.append(ids.tolist() if hasattr(ids, "tolist") else ids)
        self._next = next(self._tokens)
        return past_key_values

    def step(self, token, past_key_values):
        del token
        self._forced_modules = set(self.active_writers)
        self.steps += 1
        if self.on_step is not None:
            self.on_step(self)
        self._next = next(self._tokens)
        return past_key_values


class _UnusedDB:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        self.policy = CLEAN

    def run_prepared(self, intent: str, prompt: str):
        self.calls.append((intent, prompt))
        return None

    def check_invariants(self) -> bool:
        return True


def _test_queue() -> list[dict[str, Any]]:
    return [
        {
            "writer": "org.onb.graph2ros.planner",
            "max_tokens": 2,
            "produces": ["graph_plan"],
        },
        {
            "writer": "org.onb.robot_executive",
            "max_tokens": 2,
            "consumes": ["graph_plan"],
            "produces": ["robot_actions"],
        },
    ]


def test_cross_cartridge_phase_queue_orders_steps_and_passes_artifacts():
    cartridges = ("org.onb.graph2ros.planner", "org.onb.robot_executive")
    runtime = _QueueRuntime(
        set(), CLEAN, "NONE", [11, 12, 21, 22, 9], cartridges=cartridges,
    )
    result = run_controlled(
        runtime,
        DeterministicBusController(),
        None,
        "User: update graph then robot trajectory",
        phase_queue=_test_queue(),
    )
    assert result["mode"] == "PHASE_SCHEDULE"
    assert result["queue_status"] == "completed"
    assert result["queue"]["completed_steps"] == [0, 1]
    assert result["queue"]["remaining_steps"] == []
    assert result["queue"]["rolled_back"] is False
    assert result["artifacts"] == {
        "graph_plan": "11 12",
        "robot_actions": "21 22",
    }
    assert result["writers"] == [
        "org.onb.graph2ros.planner", "org.onb.robot_executive",
    ]
    assert result["output"] == "11 12 21 22"
    non_idle = [w for w in runtime.writers if w is not None]
    assert non_idle == [
        "org.onb.graph2ros.planner",
        "org.onb.graph2ros.planner",
        "org.onb.robot_executive",
    ]
    assert runtime.max_active_writers == 1
    assert runtime._forced_modules == {"org.onb.robot_executive"}
    assert runtime.restored is True
    assert runtime.steps == 4


def test_phase_queue_mid_queue_security_mutation_blocks_with_zero_further_artifacts():
    state = {"security_active": False}

    def on_step(_runtime):
        state["security_active"] = True

    # Rollback (default): step 0's artifact is rolled back, step 1 never runs.
    runtime = _QueueRuntime(
        set(), CLEAN, "NONE", [11, 12, 21, 22, 9],
        cartridges=("org.onb.graph2ros.planner", "org.onb.robot_executive"),
        on_step=on_step,
    )
    state["security_active"] = False
    result = run_controlled(
        runtime,
        DeterministicBusController(),
        None,
        "User: multi-step ticket",
        phase_queue=_test_queue(),
        security_check=lambda: state["security_active"],
        failure_mode="rollback",
    )
    assert result["blocked"] is True
    assert result["queue_status"] == "blocked"
    assert result["block_kind"] == "security_override"
    assert result["rolled_back"] is True
    assert result["artifacts"] == {}
    assert result["writers"] == ["org.onb.graph2ros.planner"]
    assert "org.onb.robot_executive" not in runtime.writers
    assert result["queue"]["blocked_step"] == 1
    assert result["queue"]["remaining_steps"] == [1]
    assert "SECURITY_OVERRIDE" in result["reason"]
    assert runtime.max_active_writers == 1

    # Roll-forward: completed step's artifact is kept as checkpoint, no later work.
    state["security_active"] = False
    runtime2 = _QueueRuntime(
        set(), CLEAN, "NONE", [11, 12, 21, 22, 9],
        cartridges=("org.onb.graph2ros.planner", "org.onb.robot_executive"),
        on_step=on_step,
    )
    result2 = run_controlled(
        runtime2,
        DeterministicBusController(),
        None,
        "User: multi-step ticket",
        phase_queue=_test_queue(),
        security_check=lambda: state["security_active"],
        failure_mode="roll_forward",
    )
    assert result2["blocked"] is True
    assert result2["rolled_back"] is False
    assert result2["checkpoint_index"] == 0
    assert result2["artifacts"] == {"graph_plan": "11 12"}
    assert result2["output"] == "11 12"
    assert "org.onb.robot_executive" not in runtime2.writers


def test_phase_queue_mid_queue_sqlite_invariant_failure_blocks():
    state = {"invariant_ok": True}

    def on_step(_runtime):
        state["invariant_ok"] = False

    runtime = _QueueRuntime(
        set(), CLEAN, "NONE", [11, 12, 21, 22, 9],
        cartridges=("org.onb.graph2ros.planner", "org.onb.robot_executive"),
        on_step=on_step,
    )
    result = run_controlled(
        runtime,
        DeterministicBusController(),
        None,
        "User: multi-step ticket",
        phase_queue=_test_queue(),
        sqlite_check=lambda step, ctx: state["invariant_ok"],
        failure_mode="roll_forward",
    )
    assert result["blocked"] is True
    assert result["block_kind"] == "sqlite_invariant"
    assert result["artifacts"] == {"graph_plan": "11 12"}
    assert result["writers"] == ["org.onb.graph2ros.planner"]
    assert result["queue"]["remaining_steps"] == [1]


def test_prepared_db_check_invariants_detects_policy_and_db_state():
    runtime = SymbolicRuntime.build_demo(":memory:")
    db = PreparedDB(runtime, tenant="org00")
    assert db.check_invariants() is True
    db.policy = "NOT_A_POLICY"
    assert db.check_invariants() is False
    db.policy = CLEAN
    runtime.db.close()
    assert db.check_invariants() is False


def test_controller_plan_queue_initial_security_override_blocks_whole_queue():
    controller = DeterministicBusController()
    plan = controller.plan_queue(
        _test_queue(), {"security"}, CLEAN, "rotate_key",
    )
    assert plan.mode == "SECURITY_OVERRIDE"
    assert plan.queue is None
    assert plan.queue_blocked is True
    assert plan.phases == [("security", 32)]
    assert plan.redact_logs is True
    assert plan.allow_db is False

    runtime = _QueueRuntime({"security"}, CLEAN, "rotate_key", [11, 12, 9])
    db = _UnusedDB()
    result = run_controlled(
        runtime,
        controller,
        db,
        "User: rotate and summarize the key",
        phase_queue=_test_queue(),
    )
    assert result["mode"] == "SECURITY_OVERRIDE"
    assert result["log"] == "[REDACTED_BY_POLICY]"
    assert result["db_fact"] is None
    assert db.calls == []
    assert "artifacts" not in result
    assert result["writers"] == [WRITER_IDS["security"]]
    assert runtime.restored is True


def test_phase_queue_rollback_and_roll_forward_invariants():
    steps = [
        PhaseStep(writer="a", produces=("A",)),
        PhaseStep(writer="b", produces=("B",)),
        PhaseStep(writer="c", produces=("C",)),
    ]
    executed: list[str] = []

    def execute(step, context):
        executed.append(step.writer)
        if step.writer == "b":
            raise RuntimeError("boom")
        return {step.produces[0]: f"{step.writer}-value"}

    rollback_calls: list[str] = []

    def rollback_step(step, context):
        rollback_calls.append(f"step:{step.writer}")

    def rollback_callback(context):
        rollback_calls.append("callback")

    result = run_phase_queue(
        PhaseQueue(steps=tuple(steps), failure_mode="rollback"),
        execute_step=execute,
        rollback_step=rollback_step,
        rollback_callback=rollback_callback,
        initial_artifacts={"seed": 1},
    )
    assert result.status == "failed"
    assert result.rolled_back is True
    assert result.failed_step == 1
    assert result.completed_steps == [0]
    assert result.remaining_steps == [2]
    assert result.artifacts == {"seed": 1}
    assert executed == ["a", "b"]
    assert rollback_calls == ["step:b", "step:a", "callback"]

    executed2: list[str] = []

    def execute2(step, context):
        executed2.append(step.writer)
        if step.writer == "b":
            raise RuntimeError("boom")
        return {step.produces[0]: f"{step.writer}-value"}

    result2 = run_phase_queue(
        PhaseQueue(steps=tuple(steps), failure_mode="roll_forward"),
        execute_step=execute2,
        initial_artifacts={"seed": 1},
    )
    assert result2.status == "failed"
    assert result2.rolled_back is False
    assert result2.failed_step == 1
    assert result2.checkpoint_index == 0
    assert result2.remaining_steps == [2]
    assert result2.artifacts == {"seed": 1, "A": "a-value"}
    assert executed2 == ["a", "b"]


def test_phase_queue_optional_skip_timeout_abort_and_validation():
    # Optional step with missing consumed artifact is skipped; later step runs.
    steps = [
        {"writer": "a", "produces": ["A"]},
        {"writer": "b", "consumes": ["MISSING"], "produces": ["B"], "on_error": "skip"},
        {"writer": "c", "produces": ["C"]},
    ]
    result = run_phase_queue(
        steps,
        execute_step=lambda step, ctx: {step.produces[0]: step.writer},
    )
    assert result.status == "completed"
    assert result.completed_steps == [0, 2]
    assert result.skipped_steps == [1]
    assert result.artifacts == {"A": "a", "C": "c"}

    # Per-step timeout fails with rollback.
    clock = {"t": 0.0}

    def execute_slow(step, ctx):
        clock["t"] = 1.0
        return {"A": "late"}

    timed = run_phase_queue(
        [PhaseStep(writer="slow", timeout_s=0.5, produces=("A",))],
        execute_step=execute_slow,
        now=lambda: clock["t"],
    )
    assert timed.status == "failed"
    assert timed.failed_step == 0
    assert "timed out" in timed.reason
    assert timed.rolled_back is True
    assert timed.artifacts == {}

    # Optional timed-out step with on_error=skip allows the next step to run.
    clock2 = {"t": 0.0}

    def execute_skip_timeout(step, ctx):
        if step.writer == "slow":
            clock2["t"] = 2.0
            return {"A": "late"}
        return {"B": "ok"}

    skipped_timeout = run_phase_queue(
        [
            PhaseStep(writer="slow", timeout_s=0.5, on_error="skip", produces=("A",)),
            PhaseStep(writer="next", produces=("B",)),
        ],
        execute_step=execute_skip_timeout,
        now=lambda: clock2["t"],
    )
    assert skipped_timeout.status == "completed"
    assert skipped_timeout.skipped_steps == [0]
    assert skipped_timeout.completed_steps == [1]
    assert skipped_timeout.artifacts == {"B": "ok"}

    # Overall queue timeout blocks remaining steps before execution.
    clock3 = {"t": 0.0}

    def execute_queue_timeout(step, ctx):
        clock3["t"] = 2.0
        return {"A": "first"}

    qtimeout = run_phase_queue(
        PhaseQueue(
            steps=(PhaseStep(writer="a", produces=("A",)), PhaseStep(writer="b")),
            timeout_s=1.0,
            failure_mode="roll_forward",
        ),
        execute_step=execute_queue_timeout,
        now=lambda: clock3["t"],
    )
    assert qtimeout.status == "blocked"
    assert qtimeout.block_kind == "timeout"
    assert qtimeout.blocked_step == 1
    assert qtimeout.artifacts == {"A": "first"}

    # Abort event mid-queue blocks remaining steps.
    import threading

    event = threading.Event()

    def execute_abort(step, ctx):
        event.set()
        return {"A": "first"}

    aborted = run_phase_queue(
        PhaseQueue(
            steps=(PhaseStep(writer="a", produces=("A",)), PhaseStep(writer="b")),
            failure_mode="roll_forward",
        ),
        execute_step=execute_abort,
        abort_event=event,
    )
    assert aborted.status == "blocked"
    assert aborted.block_kind == "aborted"
    assert aborted.artifacts == {"A": "first"}

    # Guard can block with a typed decision.
    guarded = run_phase_queue(
        [PhaseStep(writer="a")],
        execute_step=lambda step, ctx: "unused",
        guard=lambda step, ctx: GuardDecision.block("policy rejected", "policy_violation"),
    )
    assert guarded.status == "blocked"
    assert guarded.block_kind == "policy_violation"
    assert guarded.reason == "policy rejected"

    # Validation failures.
    with pytest.raises(PhaseQueueError):
        PhaseStep(writer="a", max_tokens=0)
    with pytest.raises(PhaseQueueError):
        PhaseStep(writer="a", produces=("x",), consumes=("x",))
    with pytest.raises(PhaseQueueError):
        PhaseStep(writer="a", on_error="ignore")
    with pytest.raises(PhaseQueueError):
        PhaseStep(writer="a", timeout_s=-1)
    with pytest.raises(PhaseQueueError):
        PhaseQueue(steps=())
    with pytest.raises(PhaseQueueError):
        PhaseQueue(steps=(PhaseStep(writer="a"),), failure_mode="bogus")
    with pytest.raises(PhaseQueueError):
        PhaseQueue(
            steps=(PhaseStep(writer="a"), PhaseStep(writer="b")), max_steps=1,
        )
    with pytest.raises(PhaseQueueError):
        parse_phase_steps("not-a-sequence")

    # Legacy tuple/list rules normalize to typed steps.
    queue = PhaseQueue.from_raw([["verification", 32], ("executive", 48)])
    assert [(s.writer, s.max_tokens) for s in queue.steps] == [
        ("verification", 32), ("executive", 48),
    ]
    assert queue.to_dict()["steps"][0]["writer"] == "verification"


def test_forge_controller_parses_typed_phase_queue_and_preserves_legacy_shape():
    legacy = _parse_controller({
        "priority": ["a", "b"],
        "phase_schedule": [["a", 32], ["b", 48]],
    })
    legacy_dict = legacy.to_dict()
    assert legacy.phase_schedule == (("a", 32), ("b", 48))
    assert legacy_dict["phase_schedule"] == [["a", 32], ["b", 48]]
    assert "phase_queue" not in legacy_dict

    typed = _parse_controller({
        "priority": ["a", "b"],
        "phase_schedule": [
            {
                "writer": "a",
                "max_tokens": 32,
                "produces": ["plan"],
            },
            {
                "writer": "b",
                "max_tokens": 48,
                "consumes": ["plan"],
                "produces": ["actions"],
                "timeout_s": 5.0,
                "on_error": "rollback" if False else "abort",
            },
        ],
        "symbolic_hook": "Hook",
    })
    assert typed.phase_schedule == (("a", 32), ("b", 48))
    assert typed.symbolic_hook == "Hook"
    typed_dict = typed.to_dict()
    # Legacy phase_schedule shape is preserved for existing manifests.
    assert typed_dict["phase_schedule"] == [["a", 32], ["b", 48]]
    assert typed_dict["phase_queue"][0]["produces"] == ["plan"]
    assert typed_dict["phase_queue"][1]["consumes"] == ["plan"]
    assert typed_dict["phase_queue"][1]["timeout_s"] == 5.0
    queue = typed.to_phase_queue(failure_mode="roll_forward", max_steps=2)
    assert isinstance(queue, PhaseQueue)
    assert queue.failure_mode == "roll_forward"
    assert queue.max_steps == 2
    assert queue.steps[0].produces == ("plan",)
    assert queue.steps[1].consumes == ("plan",)
    assert queue.steps[1].timeout_s == 5.0

    # Legacy serialization stays identical to existing fixture manifests.
    assert legacy.to_dict()["phase_schedule"] == [
        ["a", 32], ["b", 48],
    ]
