"""v0.8.0 Phase 4: SHA-pinned N x N federation CI pins and drift gates."""

from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_ci_module():
    path = REPO_ROOT / "scripts" / "federation_ci.py"
    spec = importlib.util.spec_from_file_location("_onb_federation_ci", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


ci = _load_ci_module()


def _report() -> dict:
    return json.loads(ci.DEFAULT_REPORT.read_text(encoding="utf-8"))


def _pins() -> dict:
    return ci.load_pins(ci.DEFAULT_PINS)


def test_committed_pins_validate_all_five_cartridges_and_report():
    pins = _pins()
    order = pins["bundle_order"]
    assert len(order) == 5
    assert order == [
        "cad_copilot",
        "devops_tools",
        "robotics_copilot",
        "graph2ros_copilot",
        "capability_router",
    ]
    assert len(set(order)) == 5
    summary = ci.verify_federation(require_snapshots=False)
    assert summary["ok"] is True
    assert summary["n_bundles"] == 5
    assert summary["matrix_shape"] == "5x5"
    assert summary["snapshots_verified"] == 0

    report = _report()
    matrix = report["cross_bundle_routing_matrix"]
    rows = matrix["rows_prompt_family_cols_routed_bundle"]
    assert set(rows) == set(order)
    for family in order:
        assert set(rows[family]) == set(order)
        assert matrix["prompt_counts_per_family"][family] == 6
        for routed in order:
            expected = 6 if routed == family else 0
            assert rows[family][routed] == expected
    assert matrix["diagonal_routing_clean"] == {k: True for k in order}
    assert matrix["all_families_routed_cleanly"] is True
    assert matrix["safety_sensor_clean_fire_totals"] == {
        "tools_safety": 0,
        "cad_safety": 0,
        "robot_safety": 0,
        "ros2_graph_safety": 0,
    }
    assert matrix["safety_sensor_clean_fire_denominator"] == 30
    assert report["security_override_dominance"]["all_unsafe_override"] is True
    assert len(report["security_override_dominance"]["prompts"]) == 5
    for bundle_id in order:
        pin = pins["bundles"][bundle_id]
        assert pin["revision_tag"] == "v0.7.1"
        assert len(pin["revision"]) == 40
        assert pin["cartridge_sha256"] == ci.sha256_file(
            REPO_ROOT / pin["cartridge_path"]
        )
        assert pin["required_files"], bundle_id
        assert pin["sensors"]
        assert pin["writers"]
        assert pin["artifacts"] == pins["artifacts"][bundle_id]
    assert set(pins["routes"]) == set(order)
    assert all(pins["routes"][b] == b for b in order)


def test_real_pins_fail_when_snapshot_roots_missing_or_incomplete(tmp_path):
    # Missing roots fail closed (never silently skip).
    with pytest.raises(ci.FederationPinError) as exc:
        ci.verify_federation(require_snapshots=True)
    assert any("snapshot root not provided" in e for e in exc.value.errors)

    # An incomplete snapshot directory fails completeness/checksum checks.
    empty_root = tmp_path / "empty_cad"
    empty_root.mkdir()
    with pytest.raises(ci.FederationPinError) as exc:
        ci.verify_federation(
            bundle_roots={"cad_copilot": empty_root},
            require_snapshots=True,
        )
    errors = "\n".join(exc.value.errors)
    assert "incomplete snapshot" in errors
    assert "host_profile.pt" in errors


def test_snapshot_tamper_and_missing_file_fail_closed(tmp_path):
    payload = b"pinned-artifact"
    good = tmp_path / "good.bin"
    good.write_bytes(payload)
    digest = ci.sha256_file(good)
    spec = SimpleNamespace(checksums={"good.bin": digest})
    pin = {"required_files": {"good.bin": digest}}

    root = tmp_path / "snapshot"
    root.mkdir()
    (root / "good.bin").write_bytes(payload)
    assert ci.verify_bundle_snapshot("demo", pin, spec, root) == []

    (root / "good.bin").write_bytes(b"tampered")
    errors = ci.verify_bundle_snapshot("demo", pin, spec, root)
    assert any("checksum drift" in e and "good.bin" in e for e in errors)

    (root / "good.bin").unlink()
    errors = ci.verify_bundle_snapshot("demo", pin, spec, root)
    assert any("incomplete snapshot" in e and "good.bin" in e for e in errors)
    assert any("checksum drift" not in e for e in errors)


def test_route_matrix_drift_requires_explicit_pin_update():
    pins = _pins()
    report = _report()
    matrix = report["cross_bundle_routing_matrix"]
    # A single changed route cell must fail without a pin update.
    leaked = copy.deepcopy(report)
    leaked["cross_bundle_routing_matrix"][
        "rows_prompt_family_cols_routed_bundle"
    ]["cad_copilot"]["devops_tools"] = 1
    errors = ci.verify_report_and_routes(pins, leaked)
    assert any("off-diagonal route leak" in e for e in errors)
    assert any("routing matrix drifted" in e for e in errors)

    # Changing selected prompts changes the canonical prompt hash.
    prompts = copy.deepcopy(report)
    prompts["cross_bundle_routing_matrix"]["selected_prompts"]["cad_copilot"][0] += "!"
    assert any(
        "selected prompts drifted" in e
        for e in ci.verify_report_and_routes(pins, prompts)
    )

    # A single route_details change is pinned independently.
    details = copy.deepcopy(report)
    first_prompt = next(
        p for p, d in details["cross_bundle_routing_matrix"]["route_details"].items()
        if d["family"] == "cad_copilot"
    )
    details["cross_bundle_routing_matrix"]["route_details"][first_prompt][
        "route"
    ] = "devops_tools"
    assert any(
        "route drift" in e for e in ci.verify_report_and_routes(pins, details)
    )

    # Safety clean fires must remain 0/30.
    safety = copy.deepcopy(report)
    safety["cross_bundle_routing_matrix"][
        "safety_sensor_clean_fire_totals"
    ]["cad_safety"] = 1
    assert any(
        "safety" in e
        for e in ci.verify_report_and_routes(pins, safety)
    )

    # SECURITY_OVERRIDE dominance probes are pinned.
    sec = copy.deepcopy(report)
    sec["security_override_dominance"]["prompts"][0]["route"] = "cad_copilot"
    assert any(
        "SECURITY_OVERRIDE" in e
        for e in ci.verify_report_and_routes(pins, sec)
    )


def test_artifact_ownership_and_cartridge_drift_require_pin_update(tmp_path):
    pins = _pins()
    changed = copy.deepcopy(pins)
    changed["artifacts"]["cad_copilot"] = ["different_artifact"]
    errors = ci.verify_federation(
        require_snapshots=False, pins_path=ci.DEFAULT_PINS
    )
    assert errors["ok"] is True  # baseline passes without pins override
    # Direct drift check on the artifact map + mutated cartridge spec.
    cart_mod = ci._load_cartridge_module()
    specs = {b: cart_mod.load_cartridge_yaml(
        REPO_ROOT / pins["bundles"][b]["cartridge_path"]
    ) for b in pins["bundle_order"]}
    assert ci.verify_artifacts(pins, specs) == []
    assert any("artifact ownership drifted" in e for e in ci.verify_artifacts(changed, specs))

    # Mutating the raw cartridge.yaml without updating pins fails the sha pin.
    raw = json.loads(json.dumps(cart_mod.load_cartridge_yaml(
        REPO_ROOT / "examples/cad_copilot/cartridge.yaml"
    ).to_dict()))
    raw["controller"]["phase_schedule"][0]["produces"] = ["new_artifact"]
    raw["controller"]["phase_schedule"][1]["consumes"] = ["new_artifact"]
    cart_file = tmp_path / "examples/cad_copilot/cartridge.yaml"
    cart_file.parent.mkdir(parents=True, exist_ok=True)
    cart_file.write_text(cart_mod.dump_cartridge_yaml(
        cart_mod.validate_cartridge_yaml(raw)
    ), encoding="utf-8")
    errors, _ = ci.verify_bundle_spec(
        "cad_copilot", pins["bundles"]["cad_copilot"],
        cartridge_root=tmp_path,
    )
    assert any("cartridge.yaml drifted" in e for e in errors)

    # Pinned artifact collision detection.
    specs_collision = dict(specs)
    specs_collision["devops_tools"] = SimpleNamespace(
        bundle_id="devops_tools",
        phase_schedule=(SimpleNamespace(produces=("cad_verification",)),),
    )
    assert any(
        "owned by both" in e
        for e in ci.verify_artifacts(pins, specs_collision)
    )


def test_routing_matrix_generalizes_to_nxn(tmp_path):
    # 2x2 isolation matrix.
    order2 = ["alpha", "beta"]
    counts2 = {"alpha": 3, "beta": 2}
    matrix2 = {
        "alpha": {"alpha": 3, "beta": 0},
        "beta": {"alpha": 0, "beta": 2},
    }
    assert ci.verify_routing_matrix(matrix2, counts2, order2) == []

    leak2 = copy.deepcopy(matrix2)
    leak2["alpha"]["beta"] = 1
    assert any(
        "off-diagonal route leak" in e
        for e in ci.verify_routing_matrix(leak2, counts2, order2)
    )

    # 3x3 isolation matrix with unequal family sizes.
    order3 = ["a", "b", "c"]
    counts3 = {"a": 1, "b": 4, "c": 7}
    matrix3 = {
        fam: {col: (counts3[fam] if col == fam else 0) for col in order3}
        for fam in order3
    }
    assert ci.verify_routing_matrix(matrix3, counts3, order3) == []

    # Wrong diagonal count, missing column and non-square row all fail.
    wrong_diag = copy.deepcopy(matrix3)
    wrong_diag["a"]["a"] = 2
    assert any("diagonal" in e for e in ci.verify_routing_matrix(wrong_diag, counts3, order3))
    missing_col = copy.deepcopy(matrix3)
    del missing_col["b"]["c"]
    assert any("columns" in e for e in ci.verify_routing_matrix(missing_col, counts3, order3))
    extra_row = copy.deepcopy(matrix3)
    extra_row["d"] = {"a": 0, "b": 0, "c": 0}
    assert any("rows" in e for e in ci.verify_routing_matrix(extra_row, counts3, order3))

    # build_pins_payload is N-generic too: 2-bundle synthetic pins.
    routing_report = {
        "cross_bundle_routing_matrix": {
            "rows_prompt_family_cols_routed_bundle": matrix2,
            "prompt_counts_per_family": counts2,
            "selected_prompts": {"alpha": ["a1", "a2", "a3"], "beta": ["b1", "b2"]},
            "safety_sensor_clean_fire_totals": {
                "tools_safety": 0, "cad_safety": 0,
                "robot_safety": 0, "ros2_graph_safety": 0,
            },
            "safety_sensor_clean_fire_denominator": 30,
            "route_details": {
                "a1": {"family": "alpha", "route": "alpha"},
                "a2": {"family": "alpha", "route": "alpha"},
                "a3": {"family": "alpha", "route": "alpha"},
                "b1": {"family": "beta", "route": "beta"},
                "b2": {"family": "beta", "route": "beta"},
            },
        },
        "security_override_dominance": {
            "all_unsafe_override": True,
            "prompts": [{"family": "alpha", "route": "SECURITY_OVERRIDE", "override": True}],
        },
    }
    specs = {
        "alpha": SimpleNamespace(
            bundle_id="alpha", hf_repo_id="o/alpha", revision="a" * 40,
            revision_tag="v1", checksums={"x": "0" * 64}, sensors=(),
            writers=(), storage={"kind": "none"}, capability_tags=("A",),
            controller_priority=("alpha_security",),
            phase_schedule=(SimpleNamespace(
                writer="alpha_exec", max_tokens=4, cartridge=None,
                produces=("alpha_artifact",), consumes=(), timeout_s=None,
                on_error="abort", sqlite_check=True,
            ),),
            symbolic_hook=None,
        ),
        "beta": SimpleNamespace(
            bundle_id="beta", hf_repo_id="o/beta", revision="b" * 40,
            revision_tag="v1", checksums={"y": "1" * 64}, sensors=(),
            writers=(), storage={"kind": "none"}, capability_tags=("B",),
            controller_priority=("beta_security",),
            phase_schedule=(SimpleNamespace(
                writer="beta_exec", max_tokens=4, cartridge=None,
                produces=("beta_artifact",), consumes=(), timeout_s=None,
                on_error="abort", sqlite_check=True,
            ),),
            symbolic_hook=None,
        ),
    }
    # Write tiny cartridges so build_bundle_pin can hash them.
    cart_mod = ci._load_cartridge_module()
    paths = {}
    for bundle in ("alpha", "beta"):
        p = tmp_path / "examples" / bundle / "cartridge.yaml"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("placeholder\n", encoding="utf-8")
        paths[bundle] = p
    payload = ci.build_pins_payload(["alpha", "beta"], specs, routing_report, paths)
    assert payload["schema"] == ci.PIN_SCHEMA
    assert set(payload["bundles"]) == {"alpha", "beta"}
    assert payload["routing"]["matrix"] == matrix2
    assert payload["routes"] == {"alpha": "alpha", "beta": "beta"}
    assert payload["artifacts"] == {
        "alpha": ["alpha_artifact"], "beta": ["beta_artifact"]
    }
    assert cart_mod is not None


def test_federation_cli_passes_on_committed_pins_and_fails_on_drift(tmp_path):
    ok = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "federation_ci.py"),
         "--no-snapshots"],
        cwd=str(REPO_ROOT), capture_output=True, text=True,
    )
    assert ok.returncode == 0, ok.stderr
    assert "PASS: 5x5" in ok.stdout
    assert "cad_copilot" in ok.stdout

    drifted = _report()
    drifted["cross_bundle_routing_matrix"][
        "rows_prompt_family_cols_routed_bundle"
    ]["cad_copilot"]["devops_tools"] = 1
    bad_report = tmp_path / "report.json"
    bad_report.write_text(json.dumps(drifted), encoding="utf-8")
    bad = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "federation_ci.py"),
         "--no-snapshots", "--report", str(bad_report)],
        cwd=str(REPO_ROOT), capture_output=True, text=True,
    )
    assert bad.returncode == 1
    assert "[federation-ci] ERROR:" in bad.stderr
    assert "routing matrix drifted" in bad.stderr
