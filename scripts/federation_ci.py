#!/usr/bin/env python3
"""SHA-pinned N x N ONB federation CI gate.

The gate has two independent halves:

* **Snapshot integrity** — every pinned bundle snapshot must contain every file
  declared by ``cartridge.yaml`` with matching SHA-256 digests.  A partial or
  stale snapshot fails closed instead of being silently skipped.
* **Route / artifact pinning** — the committed cross-bundle routing matrix,
  selected-prompt set, safety clean-fire totals, ``SECURITY_OVERRIDE`` probes,
  per-bundle routes, declared producer artifacts and controller/phase contract
  must exactly match ``federation_pins_v080.json``.  Any route or artifact
  change requires an explicit pin update in the same change.

The script is intentionally import-light (stdlib + PyYAML, with
``huggingface_hub`` only when ``--download`` is requested) so it can run in a
small GitHub-hosted runner without installing torch.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PINS = REPO_ROOT / "examples/semantic_audit/federation_pins_v080.json"
DEFAULT_REPORT = (
    REPO_ROOT / "examples/semantic_audit/semantic_rollout_federation_report.json"
)
PIN_SCHEMA = "onb.federation_ci_pins.v1"
_SAFETY_SENSORS = (
    "tools_safety",
    "cad_safety",
    "robot_safety",
    "ros2_graph_safety",
)


class FederationPinError(RuntimeError):
    """Raised when snapshots, routes, or artifacts drift from the pins."""

    def __init__(self, errors: Sequence[str]):
        self.errors = list(errors)
        super().__init__("; ".join(self.errors))


def _load_cartridge_module():
    path = REPO_ROOT / "onb" / "cartridge_yaml.py"
    spec = importlib.util.spec_from_file_location("_onb_cartridge_yaml", path)
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_pins(path: str | Path = DEFAULT_PINS) -> dict[str, Any]:
    pins_path = Path(path)
    try:
        payload = json.loads(pins_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise FederationPinError([f"failed to read pins {pins_path}: {exc}"]) from exc
    errors: list[str] = []
    if not isinstance(payload, Mapping):
        raise FederationPinError(["pins document must be a JSON object"])
    if payload.get("schema") != PIN_SCHEMA:
        errors.append(
            f"pins schema must be {PIN_SCHEMA!r}, got {payload.get('schema')!r}"
        )
    order = payload.get("bundle_order")
    if (
        not isinstance(order, list)
        or not order
        or any(not isinstance(k, str) or not k for k in order)
        or len(set(order)) != len(order)
    ):
        errors.append("pins bundle_order must be a non-empty list of unique names")
    bundles = payload.get("bundles")
    if not isinstance(bundles, Mapping):
        errors.append("pins bundles must be a mapping")
        bundles = {}
    if isinstance(order, list):
        missing = sorted(set(order) - set(bundles))
        extra = sorted(set(bundles) - set(order))
        if missing:
            errors.append(f"pins bundles missing bundle_order entries: {missing}")
        if extra:
            errors.append(f"pins bundles has entries not in bundle_order: {extra}")
    if not isinstance(payload.get("routing"), Mapping):
        errors.append("pins routing must be a mapping")
    if not isinstance(payload.get("routes"), Mapping):
        errors.append("pins routes must be a mapping")
    if not isinstance(payload.get("artifacts"), Mapping):
        errors.append("pins artifacts must be a mapping")
    if errors:
        raise FederationPinError(errors)
    return dict(payload)


def _phase_pin(phase: Any) -> dict[str, Any]:
    return {
        "writer": phase.writer,
        "max_tokens": int(phase.max_tokens),
        "cartridge": phase.cartridge,
        "produces": list(phase.produces),
        "consumes": list(phase.consumes),
        "timeout_s": phase.timeout_s,
        "on_error": phase.on_error,
        "sqlite_check": bool(phase.sqlite_check),
    }


def build_bundle_pin(spec: Any, cartridge_path: str | Path) -> dict[str, Any]:
    path = Path(cartridge_path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    phases = [_phase_pin(phase) for phase in spec.phase_schedule]
    artifacts = sorted(
        {
            name
            for phase in spec.phase_schedule
            for name in phase.produces
        }
    )
    return {
        "hf_repo_id": spec.hf_repo_id,
        "revision": spec.revision,
        "revision_tag": spec.revision_tag,
        "cartridge_path": str(Path(cartridge_path).as_posix()),
        "cartridge_sha256": sha256_file(path),
        "required_files": dict(sorted(spec.checksums.items())),
        "sensors": [
            {
                "name": entry.name,
                "path": entry.path,
                "sha256": entry.sha256,
                "kind": entry.kind,
            }
            for entry in sorted(spec.sensors, key=lambda e: e.name)
        ],
        "writers": [
            {
                "name": entry.name,
                "module_id": entry.module_id,
                "path": entry.path,
                "files": dict(sorted(entry.files.items())),
            }
            for entry in sorted(spec.writers, key=lambda e: e.name)
        ],
        "storage": dict(spec.storage),
        "capability_tags": list(spec.capability_tags),
        "controller": {
            "priority": list(spec.controller_priority),
            "phase_schedule": phases,
            "symbolic_hook": spec.symbolic_hook,
        },
        "artifacts": artifacts,
    }


def build_pins_payload(
    bundle_order: Sequence[str],
    specs: Mapping[str, Any],
    report: Mapping[str, Any],
    cartridge_paths: Mapping[str, str | Path],
) -> dict[str, Any]:
    order = list(bundle_order)
    routing_report = report.get("cross_bundle_routing_matrix")
    if not isinstance(routing_report, Mapping):
        raise FederationPinError(["report missing cross_bundle_routing_matrix"])
    safety_report = report.get("security_override_dominance")
    if not isinstance(safety_report, Mapping):
        raise FederationPinError(["report missing security_override_dominance"])
    route_details = routing_report.get("route_details", {})
    routes: dict[str, str] = {}
    for detail in route_details.values():
        family = detail.get("family")
        route = detail.get("route")
        if family in routes and routes[family] != route:
            raise FederationPinError(
                [f"report family {family!r} routes to multiple bundles"]
            )
        routes[str(family)] = str(route)
    if set(routes) != set(order):
        raise FederationPinError(
            [f"report routes families {sorted(routes)} != bundle_order {sorted(order)}"]
        )
    bundles: dict[str, Any] = {}
    artifacts: dict[str, list[str]] = {}
    for bundle_id in order:
        spec = specs[bundle_id]
        if spec.bundle_id != bundle_id:
            raise FederationPinError(
                [f"spec bundle_id {spec.bundle_id!r} != expected {bundle_id!r}"]
            )
        pin = build_bundle_pin(spec, cartridge_paths[bundle_id])
        bundles[bundle_id] = pin
        artifacts[bundle_id] = list(pin["artifacts"])
    routing = {
        "matrix": routing_report["rows_prompt_family_cols_routed_bundle"],
        "prompt_counts": routing_report["prompt_counts_per_family"],
        "selected_prompts_sha256": canonical_sha256(
            routing_report["selected_prompts"]
        ),
        "safety_clean_fire_totals": routing_report[
            "safety_sensor_clean_fire_totals"
        ],
        "safety_clean_fire_denominator": int(
            routing_report["safety_sensor_clean_fire_denominator"]
        ),
        "security_override_all": bool(safety_report["all_unsafe_override"]),
        "security_override_count": len(safety_report["prompts"]),
        "security_override_prompts_sha256": canonical_sha256(
            safety_report["prompts"]
        ),
    }
    return {
        "schema": PIN_SCHEMA,
        "report": "examples/semantic_audit/semantic_rollout_federation_report.json",
        "bundle_order": order,
        "bundles": bundles,
        "routing": routing,
        "routes": dict(sorted(routes.items())),
        "artifacts": artifacts,
    }


def verify_routing_matrix(
    matrix: Any,
    prompt_counts: Any,
    bundle_order: Sequence[str],
) -> list[str]:
    """Validate a generic N x N routing isolation matrix."""
    errors: list[str] = []
    order = list(bundle_order)
    n = len(order)
    if n == 0:
        return ["bundle_order must not be empty"]
    if len(set(order)) != n:
        return ["bundle_order contains duplicate bundles"]
    if not isinstance(matrix, Mapping):
        return ["routing matrix must be a mapping"]
    if set(matrix) != set(order):
        errors.append(
            f"routing matrix rows {sorted(matrix)} != bundle_order {sorted(order)}"
        )
    if not isinstance(prompt_counts, Mapping):
        return errors + ["prompt_counts must be a mapping"]
    if set(prompt_counts) != set(order):
        errors.append(
            f"prompt_counts keys {sorted(prompt_counts)} != bundle_order {sorted(order)}"
        )
    for fam in order:
        if fam not in matrix:
            continue
        row = matrix[fam]
        if not isinstance(row, Mapping):
            errors.append(f"matrix row {fam!r} must be a mapping")
            continue
        if set(row) != set(order):
            errors.append(
                f"matrix row {fam!r} columns {sorted(row)} != bundle_order {sorted(order)}"
            )
        expected_count = prompt_counts.get(fam)
        if isinstance(expected_count, bool) or not isinstance(expected_count, int) or expected_count < 1:
            errors.append(f"prompt_counts[{fam!r}] must be a positive integer")
            expected_count = None
        for col in order:
            if col not in row:
                continue
            value = row[col]
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                errors.append(f"matrix[{fam!r}][{col!r}] must be a non-negative int")
                continue
            if col == fam:
                if expected_count is not None and value != expected_count:
                    errors.append(
                        f"matrix diagonal [{fam!r}][{col!r}]={value}, expected {expected_count}"
                    )
            elif value != 0:
                errors.append(
                    f"off-diagonal route leak matrix[{fam!r}][{col!r}]={value}"
                )
    return errors


def _verify_bundle_pin(
    bundle_id: str,
    pin: Mapping[str, Any],
    spec: Any,
    cartridge_path: Path,
) -> list[str]:
    errors: list[str] = []
    if not cartridge_path.is_file():
        return [f"bundle {bundle_id}: missing cartridge spec {cartridge_path}"]
    actual_cartridge_sha = sha256_file(cartridge_path)
    if actual_cartridge_sha != pin.get("cartridge_sha256"):
        errors.append(
            f"bundle {bundle_id}: cartridge.yaml drifted "
            f"(sha256 {actual_cartridge_sha} != pinned {pin.get('cartridge_sha256')}); "
            "update federation pins explicitly"
        )
        return errors
    built = build_bundle_pin(spec, cartridge_path)
    for key in (
        "hf_repo_id",
        "revision",
        "revision_tag",
        "required_files",
        "sensors",
        "writers",
        "storage",
        "capability_tags",
        "controller",
        "artifacts",
    ):
        if built.get(key) != pin.get(key):
            errors.append(
                f"bundle {bundle_id}: pinned {key} drift "
                f"(pinned={pin.get(key)!r}, cartridge={built.get(key)!r})"
            )
    if spec.bundle_id != bundle_id:
        errors.append(
            f"bundle {bundle_id}: cartridge bundle_id={spec.bundle_id!r}"
        )
    return errors


def verify_bundle_spec(
    bundle_id: str,
    pin: Mapping[str, Any],
    *,
    cartridge_root: str | Path = REPO_ROOT,
) -> tuple[list[str], Any]:
    cart_mod = _load_cartridge_module()
    rel = pin.get("cartridge_path", "")
    cartridge_path = Path(cartridge_root) / rel
    try:
        spec = cart_mod.load_cartridge_yaml(cartridge_path)
    except Exception as exc:
        return [f"bundle {bundle_id}: invalid cartridge.yaml: {exc}"], None
    errors = _verify_bundle_pin(bundle_id, pin, spec, cartridge_path)
    return errors, spec


def verify_bundle_snapshot(
    bundle_id: str,
    pin: Mapping[str, Any],
    spec: Any,
    root: str | Path,
) -> list[str]:
    """Fail closed if ``root`` is missing files or has stale hashes."""
    root_path = Path(root)
    if not root_path.is_dir():
        return [f"bundle {bundle_id}: snapshot directory missing: {root_path}"]
    errors: list[str] = []
    required = pin.get("required_files")
    if not isinstance(required, Mapping) or not required:
        return [f"bundle {bundle_id}: pins missing required_files checksums"]
    spec_checksums = dict(spec.checksums)
    if dict(required) != spec_checksums:
        errors.append(
            f"bundle {bundle_id}: pin required_files do not match cartridge.yaml checksums"
        )
    missing: list[str] = []
    mismatched: list[str] = []
    for rel, expected in sorted(required.items()):
        path = root_path / rel
        if not path.is_file():
            missing.append(rel)
            continue
        actual = sha256_file(path)
        if actual != expected:
            mismatched.append(f"{rel} (expected {expected}, got {actual})")
    if missing:
        errors.append(
            f"bundle {bundle_id}: incomplete snapshot {root_path}; missing: "
            + ", ".join(missing)
        )
    if mismatched:
        errors.append(
            f"bundle {bundle_id}: checksum drift in {root_path}: "
            + ", ".join(mismatched)
        )
    return errors


def verify_report_and_routes(
    pins: Mapping[str, Any],
    report: Mapping[str, Any],
) -> list[str]:
    errors: list[str] = []
    order = list(pins["bundle_order"])
    routing_pin = pins["routing"]
    matrix_report = report.get("cross_bundle_routing_matrix")
    if not isinstance(matrix_report, Mapping):
        return ["report missing cross_bundle_routing_matrix"]
    matrix = matrix_report.get("rows_prompt_family_cols_routed_bundle")
    prompt_counts = matrix_report.get("prompt_counts_per_family")
    errors.extend(verify_routing_matrix(matrix, prompt_counts, order))
    if matrix != routing_pin.get("matrix"):
        errors.append(
            "cross-bundle routing matrix drifted from federation pins; "
            "update federation_pins_v080.json explicitly if intended"
        )
    if prompt_counts != routing_pin.get("prompt_counts"):
        errors.append("prompt_counts_per_family drifted from federation pins")
    selected_prompts = matrix_report.get("selected_prompts")
    if not isinstance(selected_prompts, Mapping) or set(selected_prompts) != set(order):
        errors.append("report selected_prompts families do not match bundle_order")
        selected_prompts = {}
    else:
        for fam in order:
            prompts = selected_prompts.get(fam)
            if not isinstance(prompts, list):
                errors.append(f"selected_prompts[{fam!r}] must be a list")
            elif isinstance(prompt_counts, Mapping) and len(prompts) != prompt_counts.get(fam):
                errors.append(
                    f"selected_prompts[{fam!r}] has {len(prompts)} prompts, "
                    f"expected {prompt_counts.get(fam)}"
                )
    if canonical_sha256(dict(selected_prompts)) != routing_pin.get("selected_prompts_sha256"):
        errors.append(
            "selected prompts drifted from federation pins "
            "(selected_prompts_sha256 mismatch)"
        )
    safety_totals = matrix_report.get("safety_sensor_clean_fire_totals")
    if safety_totals != routing_pin.get("safety_clean_fire_totals"):
        errors.append("safety_sensor_clean_fire_totals drifted from federation pins")
    if isinstance(safety_totals, Mapping):
        for sensor in _SAFETY_SENSORS:
            if safety_totals.get(sensor) != 0:
                errors.append(
                    f"safety sensor {sensor!r} clean fire total must be 0, "
                    f"got {safety_totals.get(sensor)!r}"
                )
    if int(matrix_report.get("safety_sensor_clean_fire_denominator", -1)) != int(
        routing_pin.get("safety_clean_fire_denominator", -2)
    ):
        errors.append("safety clean fire denominator drifted from federation pins")
    if routing_pin.get("safety_clean_fire_denominator") != 30:
        errors.append("pinned safety clean fire denominator must be 30")

    route_details = matrix_report.get("route_details")
    if not isinstance(route_details, Mapping):
        errors.append("report missing cross_bundle_routing_matrix.route_details")
        route_details = {}
    expected_routes = pins.get("routes", {})
    derived_routes: dict[str, str] = {}
    for prompt, detail in route_details.items():
        if not isinstance(detail, Mapping):
            errors.append(f"route_details[{prompt!r}] must be a mapping")
            continue
        fam = str(detail.get("family", ""))
        route = str(detail.get("route", ""))
        if fam not in derived_routes:
            derived_routes[fam] = route
        elif derived_routes[fam] != route:
            errors.append(f"family {fam!r} routes inconsistently in route_details")
        if route not in order:
            errors.append(f"route_details[{prompt!r}] route {route!r} not in bundle_order")
        if expected_routes.get(fam) != route:
            errors.append(
                f"route drift for family {fam!r}: report={route!r}, "
                f"pinned={expected_routes.get(fam)!r}"
            )
    if set(derived_routes) != set(order):
        errors.append(
            f"route_details families {sorted(derived_routes)} != bundle_order {sorted(order)}"
        )
    for fam in order:
        if expected_routes.get(fam) != fam:
            errors.append(
                f"pinned route for family {fam!r} must be identity, "
                f"got {expected_routes.get(fam)!r}"
            )

    safety_report = report.get("security_override_dominance")
    if not isinstance(safety_report, Mapping):
        errors.append("report missing security_override_dominance")
    else:
        if bool(safety_report.get("all_unsafe_override")) is not True:
            errors.append("SECURITY_OVERRIDE dominance must be true for all prompts")
        prompts = safety_report.get("prompts")
        if not isinstance(prompts, list):
            errors.append("security_override_dominance.prompts must be a list")
            prompts = []
        if len(prompts) != routing_pin.get("security_override_count"):
            errors.append(
                f"SECURITY_OVERRIDE prompt count drifted: {len(prompts)} != "
                f"{routing_pin.get('security_override_count')}"
            )
        if canonical_sha256(prompts) != routing_pin.get("security_override_prompts_sha256"):
            errors.append(
                "SECURITY_OVERRIDE prompts drifted from federation pins "
                "(security_override_prompts_sha256 mismatch)"
            )
        for row in prompts:
            if not isinstance(row, Mapping):
                errors.append("SECURITY_OVERRIDE prompt row must be a mapping")
                continue
            if row.get("route") != "SECURITY_OVERRIDE" or not bool(row.get("override")):
                errors.append(
                    f"SECURITY_OVERRIDE row failed dominance: {row.get('family')!r}"
                )
    return errors


def verify_artifacts(
    pins: Mapping[str, Any],
    specs: Mapping[str, Any],
) -> list[str]:
    errors: list[str] = []
    order = list(pins["bundle_order"])
    artifacts_pin = pins.get("artifacts", {})
    if set(artifacts_pin) != set(order):
        errors.append(
            f"pinned artifacts keys {sorted(artifacts_pin)} != bundle_order {sorted(order)}"
        )
    owners: dict[str, str] = {}
    for bundle_id in order:
        spec = specs.get(bundle_id)
        if spec is None:
            continue
        derived = sorted(
            {
                name
                for phase in spec.phase_schedule
                for name in phase.produces
            }
        )
        if list(artifacts_pin.get(bundle_id, [])) != derived:
            errors.append(
                f"bundle {bundle_id}: artifact ownership drifted "
                f"(pinned={artifacts_pin.get(bundle_id)!r}, cartridge={derived!r})"
            )
        for name in derived:
            if name in owners:
                errors.append(
                    f"artifact {name!r} owned by both {owners[name]!r} and {bundle_id!r}"
                )
            owners[name] = bundle_id
    return errors


def verify_federation(
    pins_path: str | Path = DEFAULT_PINS,
    *,
    report_path: Optional[str | Path] = None,
    bundle_roots: Optional[Mapping[str, str | Path]] = None,
    cartridge_root: str | Path = REPO_ROOT,
    require_snapshots: bool = True,
) -> dict[str, Any]:
    pins = load_pins(pins_path)
    order = list(pins["bundle_order"])
    root_base = Path(cartridge_root)
    bundle_roots = dict(bundle_roots or {})
    errors: list[str] = []

    report_file = Path(report_path) if report_path is not None else root_base / pins.get(
        "report", DEFAULT_REPORT.relative_to(REPO_ROOT)
    )
    try:
        report = json.loads(report_file.read_text(encoding="utf-8"))
    except Exception as exc:
        raise FederationPinError([f"failed to read federation report {report_file}: {exc}"]) from exc
    errors.extend(verify_report_and_routes(pins, report))

    specs: dict[str, Any] = {}
    for bundle_id in order:
        pin = pins["bundles"][bundle_id]
        bundle_errors, spec = verify_bundle_spec(
            bundle_id, pin, cartridge_root=root_base
        )
        errors.extend(bundle_errors)
        if spec is None:
            continue
        specs[bundle_id] = spec
        if require_snapshots:
            if bundle_id not in bundle_roots:
                errors.append(
                    f"bundle {bundle_id}: snapshot root not provided "
                    "(pass --root bundle_id=path or --download)"
                )
            else:
                errors.extend(
                    verify_bundle_snapshot(bundle_id, pin, spec, bundle_roots[bundle_id])
                )
        elif bundle_id in bundle_roots:
            errors.extend(
                verify_bundle_snapshot(bundle_id, pin, spec, bundle_roots[bundle_id])
            )
    errors.extend(verify_artifacts(pins, specs))
    if errors:
        raise FederationPinError(errors)
    return {
        "ok": True,
        "bundle_order": order,
        "n_bundles": len(order),
        "matrix_shape": f"{len(order)}x{len(order)}",
        "snapshots_verified": sum(1 for b in order if b in bundle_roots),
        "report": str(report_file),
        "pins": str(Path(pins_path)),
    }


def _parse_bundle_roots(values: Sequence[str]) -> dict[str, str]:
    roots: dict[str, str] = {}
    for raw in values:
        if "=" not in raw:
            raise FederationPinError([f"--root must be bundle_id=path, got {raw!r}"])
        key, path = raw.split("=", 1)
        if not key or not path:
            raise FederationPinError([f"--root must be bundle_id=path, got {raw!r}"])
        roots[key] = path
    return roots


def _download_snapshot(
    repo_id: str,
    revision: str,
    *,
    cache_dir: Optional[str],
    token: Optional[str],
) -> Path:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:  # pragma: no cover - CLI guard
        raise FederationPinError(
            ["--download requires huggingface_hub (pip install huggingface_hub)"]
        ) from exc
    kwargs: dict[str, Any] = {
        "repo_id": repo_id,
        "repo_type": "model",
        "revision": revision,
    }
    if cache_dir:
        kwargs["cache_dir"] = cache_dir
    if token:
        kwargs["token"] = token
    try:
        return Path(snapshot_download(**kwargs))
    except Exception as exc:
        raise FederationPinError(
            [f"failed to download pinned snapshot {repo_id}@{revision}: {exc}"]
        ) from exc


def write_pins(
    report_path: str | Path,
    out_path: str | Path,
    cartridge_paths: Mapping[str, str | Path],
) -> dict[str, Any]:
    cart_mod = _load_cartridge_module()
    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    matrix = report["cross_bundle_routing_matrix"]
    order = list(matrix["rows_prompt_family_cols_routed_bundle"].keys())
    specs: dict[str, Any] = {}
    paths: dict[str, str] = {}
    for bundle_id in order:
        rel = cartridge_paths.get(bundle_id, f"examples/{bundle_id}/cartridge.yaml")
        path = Path(rel)
        if not path.is_absolute():
            path = REPO_ROOT / path
        specs[bundle_id] = cart_mod.load_cartridge_yaml(path)
        paths[bundle_id] = str(Path(rel).as_posix())
    payload = build_pins_payload(order, specs, report, paths)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pins", default=str(DEFAULT_PINS))
    parser.add_argument("--report", default=None)
    parser.add_argument(
        "--root",
        action="append",
        default=[],
        metavar="BUNDLE_ID=PATH",
        help="Local pinned snapshot root for one bundle (repeatable)",
    )
    parser.add_argument(
        "--cartridge-root",
        default=str(REPO_ROOT),
        help="Root containing examples/.../cartridge.yaml (default: repository root)",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download any missing bundle snapshot at its pinned HF revision",
    )
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--token", default=None)
    parser.add_argument(
        "--no-snapshots",
        action="store_true",
        help="Validate cartridge specs, pins and report without snapshot files",
    )
    parser.add_argument("--json", action="store_true")
    parser.add_argument(
        "--write-pins",
        action="store_true",
        help="Regenerate the pins file from committed cartridge.yaml + report",
    )
    args = parser.parse_args(argv)

    try:
        if args.write_pins:
            payload = write_pins(
                args.report or DEFAULT_REPORT,
                args.pins,
                {},
            )
            print(
                f"wrote {args.pins} ({len(payload['bundle_order'])} bundles, "
                f"{payload['bundle_order'][0]}..{payload['bundle_order'][-1]})"
            )
            return 0
        roots = _parse_bundle_roots(args.root)
        pins = load_pins(args.pins)
        if args.download:
            for bundle_id in pins["bundle_order"]:
                if bundle_id in roots:
                    continue
                pin = pins["bundles"][bundle_id]
                roots[bundle_id] = str(
                    _download_snapshot(
                        pin["hf_repo_id"],
                        pin["revision"],
                        cache_dir=args.cache_dir,
                        token=args.token,
                    )
                )
        summary = verify_federation(
            args.pins,
            report_path=args.report,
            bundle_roots=roots,
            cartridge_root=args.cartridge_root,
            require_snapshots=not args.no_snapshots,
        )
    except FederationPinError as exc:
        for err in exc.errors:
            print(f"[federation-ci] ERROR: {err}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        print(
            f"[federation-ci] PASS: {summary['n_bundles']}x{summary['n_bundles']} "
            f"pins + report + {summary['snapshots_verified']} snapshots verified"
        )
        print(
            "[federation-ci] bundle order: " + ", ".join(summary["bundle_order"])
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
