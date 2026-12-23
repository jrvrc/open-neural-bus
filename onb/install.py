"""One-command cartridge installer for the ``onb.cartridge.v1`` ABI.

``onb install <bundle-dir|hf_repo_id>`` validates ``cartridge.yaml`` and every
declared SHA-256 checksum, checks the host-profile compatibility hash, mounts
the prefill sensors and the bundled SQLite symbolic engine, validates the
writer manifests, and auto-registers the bundle in the capability-router
SQLite registry without any manual SQL.  The implementation is transactional:
validation failures leave the registry untouched, and registration failures
roll the registry back to its previous state.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

import torch

from .cartridge_yaml import (
    CartridgeSchemaError,
    CartridgeSpec,
    load_cartridge_yaml,
    validate_relative_path,
)
from .permissions import (
    PermissionDenied,
    normalize_permissions,
    require_valid_manifest,
)

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_REGISTRY_PATH = Path.home() / ".onb" / "registry.db"
_CREATE_TABLE_RE = re.compile(
    r"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?[\"`\[]?([A-Za-z_][A-Za-z0-9_]*)",
    re.IGNORECASE,
)


class InstallError(RuntimeError):
    """Raised when a bundle cannot be validated, mounted, or registered."""


@dataclass
class InstallResult:
    bundle_id: str
    name: str
    hf_repo_id: str
    revision: str
    revision_tag: Optional[str]
    root: Path
    spec: CartridgeSpec
    host_profile: Any
    sensors: dict[str, Any]
    writer_paths: dict[str, Path]
    writer_module_ids: dict[str, str]
    storage_kind: str
    storage_db: Optional[Path]
    storage_schema: Optional[Path]
    sqlite_connection: Optional[sqlite3.Connection]
    registry_path: Optional[Path]
    registered: bool
    dry_run: bool
    mounted_writers: list[str] = field(default_factory=list)
    manifest_signed: bool = False
    signature_verified: bool = False
    permissions: Mapping[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        return {
            "bundle_id": self.bundle_id,
            "name": self.name,
            "hf_repo_id": self.hf_repo_id,
            "revision": self.revision,
            "revision_tag": self.revision_tag,
            "root": str(self.root),
            "host_model": str(getattr(self.host_profile, "model_name", "")),
            "host_family": str(self.spec.host["family"]),
            "profile_sha256": self.spec.host["profile_sha256"],
            "sensors": sorted(self.sensors),
            "writers": dict(self.writer_module_ids),
            "writer_paths": {k: str(v) for k, v in self.writer_paths.items()},
            "storage": {
                "kind": self.storage_kind,
                "db": str(self.storage_db) if self.storage_db else None,
                "schema": str(self.storage_schema) if self.storage_schema else None,
            },
            "registry_path": str(self.registry_path) if self.registry_path else None,
            "registered": bool(self.registered),
            "dry_run": bool(self.dry_run),
            "mounted_writers": list(self.mounted_writers),
            "manifest_signed": bool(self.manifest_signed),
            "signature_verified": bool(self.signature_verified),
            "permissions": dict(self.permissions),
        }

    def close(self) -> None:
        if self.sqlite_connection is not None:
            try:
                self.sqlite_connection.close()
            except Exception:
                pass
            self.sqlite_connection = None


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _default_registry_path(registry_path: str | Path | None) -> Path:
    if registry_path is not None:
        return Path(registry_path).expanduser()
    env = os.environ.get("ONB_REGISTRY_DB")
    if env:
        return Path(env).expanduser()
    return DEFAULT_REGISTRY_PATH


def _snapshot_download(**kwargs: Any) -> str:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:  # pragma: no cover - optional dependency guard
        raise InstallError(
            "huggingface_hub is required for remote installs; "
            "pip install huggingface_hub"
        ) from exc
    return snapshot_download(**kwargs)


def _profiles_compatible(profile_a: Any, profile_b: Any) -> bool:
    for attr in (
        "model_name", "canon_id", "d_model", "num_layers",
        "k_kernel", "k_bus", "slot_layers",
    ):
        if getattr(profile_a, attr, None) != getattr(profile_b, attr, None):
            return False
    slots_a = getattr(profile_a, "slots", {})
    slots_b = getattr(profile_b, "slots", {})
    if set(slots_a) != set(slots_b):
        return False
    for slot_idx, basis_a in slots_a.items():
        basis_b = slots_b[slot_idx]
        if getattr(basis_a, "layer_idx", None) != getattr(basis_b, "layer_idx", None):
            return False
        for tensor_name in ("Q_kernel", "Q_bus", "mu_bus", "R_align"):
            ta = getattr(basis_a, tensor_name)
            tb = getattr(basis_b, tensor_name)
            if ta.shape != tb.shape or not torch.allclose(
                ta.float(), tb.float(), atol=1e-6
            ):
                return False
    return True


def _validate_host_profile(
    spec: CartridgeSpec,
    root: Path,
    *,
    expected_host_profile: Any = None,
) -> Any:
    profile_path = root / "host_profile.pt"
    actual_sha = sha256_file(profile_path)
    expected_sha = spec.host["profile_sha256"]
    if actual_sha != expected_sha:
        raise InstallError(
            f"host_profile.pt SHA-256 mismatch: expected {expected_sha}, got {actual_sha}"
        )
    try:
        profile = torch.load(profile_path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise InstallError(f"failed to load host_profile.pt: {exc}") from exc

    host = spec.host
    checks = {
        "model_name": host["model"],
        "canon_id": host["canon_id"],
        "d_model": host["d_model"],
        "num_layers": host["num_layers"],
        "k_kernel": host["k_kernel"],
        "k_bus": host["k_bus"],
    }
    for attr, expected in checks.items():
        actual = getattr(profile, attr, None)
        if actual != expected:
            raise InstallError(
                f"host profile incompatible: {attr}={actual!r}, expected {expected!r}"
            )
    n_slots = len(getattr(profile, "slots", {}) or {})
    if n_slots != host["n_slots"]:
        raise InstallError(
            f"host profile incompatible: n_slots={n_slots}, expected {host['n_slots']}"
        )
    if not isinstance(getattr(profile, "slot_layers", None), (list, tuple)):
        raise InstallError("host profile has no slot_layers")
    read_layer = int(host["read_layer"])
    if read_layer < 0 or read_layer >= int(host["num_layers"]):
        raise InstallError(
            f"read_layer={read_layer} out of range for num_layers={host['num_layers']}"
        )
    if expected_host_profile is not None and not _profiles_compatible(
        profile, expected_host_profile
    ):
        raise InstallError("host profile does not match the active host")
    return profile


def _validate_files(root: Path, spec: CartridgeSpec) -> None:
    missing: list[str] = []
    for rel in spec.required_files:
        path = root / validate_relative_path(rel, f"required_files[{rel}]")
        if not path.is_file():
            missing.append(rel)
    if missing:
        raise InstallError(
            f"incomplete bundle at {root}: missing {', '.join(sorted(missing))}"
        )
    for rel, expected in spec.checksums.items():
        path = root / rel
        actual = sha256_file(path)
        if actual != expected:
            raise InstallError(
                f"checksum mismatch for {rel}: expected {expected}, got {actual}"
            )


def _load_sensor_artifact(path: Path, name: str) -> Any:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise InstallError(f"failed to load sensor {name}: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise InstallError(f"sensor {name} artifact must be a mapping")
    kind = str(payload.get("kind", ""))
    if "head" in payload:
        try:
            from examples.cad_copilot.build_student import SpanSensorBuild
        except Exception:
            SpanSensorBuild = None  # type: ignore[assignment]
        if SpanSensorBuild is not None:
            try:
                sensor = SpanSensorBuild.load(path)
            except Exception as exc:
                raise InstallError(f"failed to load span sensor {name}: {exc}") from exc
        else:  # pragma: no cover - package-only fallback
            head = payload["head"]
            from .sensors import PrefillSensor

            sensor = type("LoadedSpanSensor", (), {})()
            sensor.name = str(payload.get("name", name))
            sensor.active_labels = tuple(payload.get("active_labels", ()))
            sensor.closed_label = str(payload.get("closed_label", "NONE"))
            sensor.span_mode = str(payload.get("span_mode", "top5"))
            sensor.key = payload["key"]
            sensor.threshold = float(payload.get("threshold", 0.0))
            sensor.head = PrefillSensor(
                weight=head["weight"], bias=head["bias"], mu=head["mu"],
                sd=head["sd"], keys=head["keys"],
                gate_threshold=float(payload.get("threshold", 0.0)),
                labels=list(head["labels"]), slot=head["slot"],
            )
            sensor.read_layer = payload.get("read_layer")
            sensor.sensor_slot_index = int(payload.get("sensor_slot_index", 0))
            sensor.calibration = dict(payload.get("calibration", {}))
            sensor.metrics = dict(payload.get("metrics", {}))
        if getattr(sensor, "name", name) != name:
            raise InstallError(
                f"sensor artifact name {getattr(sensor, 'name', None)!r} "
                f"does not match cartridge.yaml key {name!r}"
            )
        return sensor
    if kind == "onb.prefill_sensor" or "weight" in payload:
        from .sensors import PrefillSensor

        try:
            return PrefillSensor.load(str(path))
        except Exception as exc:
            raise InstallError(f"failed to load prefill sensor {name}: {exc}") from exc
    raise InstallError(f"unsupported sensor artifact kind for {name}: {kind!r}")


def _validate_sensor_compat(sensor: Any, spec: CartridgeSpec, profile: Any, name: str) -> None:
    head = getattr(sensor, "head", sensor)
    weight = getattr(head, "weight", None)
    if not isinstance(weight, torch.Tensor) or weight.dim() != 2:
        raise InstallError(f"sensor {name}: invalid head weight shape")
    if int(weight.shape[1]) != int(spec.host["k_bus"]):
        raise InstallError(
            f"sensor {name}: feature dim {weight.shape[1]} != host k_bus "
            f"{spec.host['k_bus']}"
        )
    key = getattr(sensor, "key", None)
    if isinstance(key, torch.Tensor) and int(key.numel()) != int(spec.host["k_bus"]):
        raise InstallError(
            f"sensor {name}: key dim {key.numel()} != host k_bus {spec.host['k_bus']}"
        )
    slot_index = int(getattr(sensor, "sensor_slot_index", 0))
    if slot_index < 0 or slot_index >= len(getattr(profile, "slots", {}) or {}):
        raise InstallError(
            f"sensor {name}: sensor_slot_index={slot_index} out of range"
        )
    sensor_read_layer = getattr(sensor, "read_layer", None)
    if sensor_read_layer is not None and int(sensor_read_layer) != int(
        spec.host["read_layer"]
    ):
        raise InstallError(
            f"sensor {name}: read_layer={sensor_read_layer} != cartridge "
            f"read_layer={spec.host['read_layer']}"
        )


def _load_sensors(root: Path, spec: CartridgeSpec, profile: Any) -> dict[str, Any]:
    sensors: dict[str, Any] = {}
    for entry in spec.sensors:
        path = root / entry.path
        sensor = _load_sensor_artifact(path, entry.name)
        _validate_sensor_compat(sensor, spec, profile, entry.name)
        sensors[entry.name] = sensor
    return sensors


def _validate_writers(root: Path, spec: CartridgeSpec, profile: Any) -> tuple[dict[str, Path], dict[str, str]]:
    writer_paths: dict[str, Path] = {}
    module_ids: dict[str, str] = {}
    for entry in spec.writers:
        writer_dir = root / entry.path
        manifest_path = writer_dir / "manifest.json"
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise InstallError(
                f"invalid writer manifest for {entry.name}: {exc}"
            ) from exc
        if not isinstance(manifest, Mapping):
            raise InstallError(f"writer {entry.name}: manifest must be a mapping")
        module_id = str(manifest.get("module_id", ""))
        if module_id != entry.module_id:
            raise InstallError(
                f"writer {entry.name}: expected module_id {entry.module_id!r}, "
                f"got {module_id!r}"
            )
        if manifest.get("k_bus") is not None and int(manifest["k_bus"]) != int(spec.host["k_bus"]):
            raise InstallError(
                f"writer {entry.name}: k_bus={manifest.get('k_bus')} != host k_bus "
                f"{spec.host['k_bus']}"
            )
        if manifest.get("n_slots") is not None and int(manifest["n_slots"]) != int(spec.host["n_slots"]):
            raise InstallError(
                f"writer {entry.name}: n_slots={manifest.get('n_slots')} != host "
                f"n_slots {spec.host['n_slots']}"
            )
        canon = manifest.get("canon_id")
        host_canon = getattr(profile, "canon_id", None)
        if canon and host_canon and str(canon) != str(host_canon):
            raise InstallError(
                f"writer {entry.name}: canon_id={canon!r} != host canon_id={host_canon!r}"
            )
        writer_paths[entry.name] = writer_dir
        module_ids[entry.name] = module_id
    return writer_paths, module_ids


def _validate_storage(root: Path, spec: CartridgeSpec) -> tuple[Optional[Path], Optional[Path], Optional[sqlite3.Connection]]:
    storage = spec.storage
    if storage["kind"] == "none":
        return None, None, None
    db_path = root / storage["db"]
    schema_path = root / storage["schema"]
    if not db_path.is_file() or not schema_path.is_file():
        raise InstallError("bundle storage database/schema are missing")
    try:
        schema_sql = schema_path.read_text(encoding="utf-8")
    except Exception as exc:
        raise InstallError(f"failed to read schema {storage['schema']}: {exc}") from exc
    if not schema_sql.strip():
        raise InstallError(f"storage schema {storage['schema']} is empty")
    # Validate schema syntax and table definitions.
    mem = sqlite3.connect(":memory:")
    try:
        mem.executescript(schema_sql)
        expected_tables = {
            m.group(1).lower() for m in _CREATE_TABLE_RE.finditer(schema_sql)
        }
    except sqlite3.Error as exc:
        raise InstallError(f"invalid storage schema {storage['schema']}: {exc}") from exc
    finally:
        mem.close()
    try:
        conn = sqlite3.connect(
            f"file:{db_path}?mode=ro", uri=True, check_same_thread=False
        )
        conn.row_factory = sqlite3.Row
        integrity = conn.execute("PRAGMA integrity_check").fetchone()
        if integrity is None or str(integrity[0]).lower() != "ok":
            raise InstallError(f"SQLite integrity check failed for {storage['db']}")
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type IN ('table', 'view')"
        ).fetchall()
        present = {str(row[0]).lower() for row in rows}
    except sqlite3.Error as exc:
        raise InstallError(f"failed to open SQLite engine {storage['db']}: {exc}") from exc
    missing_tables = sorted(expected_tables - present)
    if missing_tables:
        conn.close()
        raise InstallError(
            f"SQLite engine {storage['db']} missing tables: {', '.join(missing_tables)}"
        )
    manifest_rel = storage.get("manifest")
    if manifest_rel:
        manifest_path = root / manifest_rel
        try:
            json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            conn.close()
            raise InstallError(f"invalid storage manifest {manifest_rel}: {exc}") from exc
    return db_path, schema_path, conn


def _registry_module():
    try:
        from examples.capability_router.db import registry_db
    except Exception as exc:  # pragma: no cover - repo-only integration guard
        raise InstallError(
            "capability-router registry module is unavailable; run from the "
            "open-neural-bus repository or install its examples package"
        ) from exc
    return registry_db


def _register_bundle(
    spec: CartridgeSpec,
    registry_path: Path,
) -> tuple[Path, dict[str, Any]]:
    rdb = _registry_module()
    try:
        registry_path.parent.mkdir(parents=True, exist_ok=True)
        conn = rdb.init_db(registry_path)
    except Exception as exc:
        raise InstallError(f"failed to open capability registry {registry_path}: {exc}") from exc
    bundle_id = spec.bundle_id
    old_bundle = rdb.get_bundle(conn, bundle_id)
    old_installed = conn.execute(
        "SELECT active, installed_at FROM installed_bundles WHERE bundle_id = ?",
        (bundle_id,),
    ).fetchone()
    try:
        rdb.upsert_bundle(
            conn,
            bundle_id,
            hf_repo_id=spec.hf_repo_id,
            host_family=str(spec.host["family"]),
            capability_tags=list(spec.capability_tags),
            summary=spec.summary,
            install_cmd=f"onb install {spec.hf_repo_id}",
            min_score=float(spec.registry.get("min_score", 0.5)),
            status=str(spec.registry.get("status", "published")),
            verified=bool(spec.registry.get("verified", True)),
        )
        rdb.set_installed(conn, bundle_id, active=True)
        record = rdb.get_bundle(conn, bundle_id)
        if not rdb.is_installed_active(conn, bundle_id):
            raise InstallError(f"registry did not mark {bundle_id} installed")
        payload = {
            "bundle_id": bundle_id,
            "capability_tags": list(record.capability_tags if record else spec.capability_tags),
            "active": True,
            "hf_repo_id": record.hf_repo_id if record else spec.hf_repo_id,
        }
        return registry_path, payload
    except Exception as exc:
        # Roll back any partial registry mutation.
        try:
            conn.execute("DELETE FROM installed_bundles WHERE bundle_id = ?", (bundle_id,))
            if old_bundle is None:
                conn.execute("DELETE FROM bundles WHERE bundle_id = ?", (bundle_id,))
            else:
                rdb.upsert_bundle(
                    conn,
                    old_bundle.bundle_id,
                    hf_repo_id=old_bundle.hf_repo_id,
                    host_family=old_bundle.host_family,
                    capability_tags=list(old_bundle.capability_tags),
                    summary=old_bundle.summary,
                    install_cmd=old_bundle.install_cmd,
                    min_score=old_bundle.min_score,
                    status=old_bundle.status,
                    verified=old_bundle.verified,
                )
            if old_installed is not None:
                conn.execute(
                    "INSERT INTO installed_bundles(bundle_id, active, installed_at) "
                    "VALUES (?, ?, ?)",
                    (bundle_id, int(old_installed["active"]), old_installed["installed_at"]),
                )
            conn.commit()
        except Exception:
            pass
        finally:
            try:
                conn.close()
            except Exception:
                pass
        if isinstance(exc, InstallError):
            raise
        raise InstallError(f"failed to register {bundle_id} in {registry_path}: {exc}") from exc
    finally:
        if "payload" in locals():
            try:
                conn.close()
            except Exception:
                pass


def _resolve_bundle_root(
    source: str | Path,
    *,
    revision: Optional[str],
    spec_path: Optional[str | Path],
    downloader: Optional[Callable[..., str | Path]],
    repo_type: str,
    local_dir: Optional[str | Path],
    cache_dir: Optional[str | Path],
    token: Optional[str],
) -> tuple[Path, Optional[CartridgeSpec]]:
    path = Path(source).expanduser()
    preloaded_spec: Optional[CartridgeSpec] = None
    if spec_path is not None:
        try:
            preloaded_spec = load_cartridge_yaml(spec_path)
        except CartridgeSchemaError as exc:
            raise InstallError(str(exc)) from exc
    if path.is_dir():
        return path, preloaded_spec
    if path.exists():
        raise InstallError(f"bundle source is not a directory: {source}")

    repo_id = str(source).strip()
    if preloaded_spec is not None:
        if preloaded_spec.hf_repo_id != repo_id:
            raise InstallError(
                f"source repo {repo_id!r} does not match cartridge.yaml "
                f"hf_repo_id {preloaded_spec.hf_repo_id!r}"
            )
        pinned = revision or preloaded_spec.revision
        if revision is not None and revision != preloaded_spec.revision:
            raise InstallError(
                f"revision override {revision!r} does not match pinned "
                f"cartridge.yaml revision {preloaded_spec.revision!r}"
            )
        revision = pinned
    kwargs: dict[str, Any] = {"repo_id": repo_id, "repo_type": repo_type}
    if revision:
        kwargs["revision"] = revision
    if local_dir is not None:
        kwargs["local_dir"] = str(local_dir)
    if cache_dir is not None:
        kwargs["cache_dir"] = str(cache_dir)
    if token:
        kwargs["token"] = token
    download = downloader or _snapshot_download
    try:
        downloaded = Path(download(**kwargs))
    except Exception as exc:
        raise InstallError(f"failed to download {repo_id}: {exc}") from exc
    if not downloaded.is_dir():
        raise InstallError(f"downloader returned a non-directory: {downloaded}")
    return downloaded, preloaded_spec


def install_bundle(
    source: str | Path,
    *,
    revision: Optional[str] = None,
    spec_path: str | Path | None = None,
    registry_path: str | Path | None = None,
    downloader: Optional[Callable[..., str | Path]] = None,
    repo_type: str = "model",
    local_dir: Optional[str | Path] = None,
    cache_dir: Optional[str | Path] = None,
    token: Optional[str] = None,
    expected_host_profile: Any = None,
    target_runtime: Any = None,
    dry_run: bool = False,
    allow_unsigned: bool = False,
    trusted_public_keys: Optional[Any] = None,
) -> InstallResult:
    """Validate, mount, and register one ONB cartridge bundle.

    ``source`` may be a local bundle directory or a Hugging Face repo id.  A
    remote snapshot must contain ``cartridge.yaml`` unless ``spec_path`` points
    at a pinned local spec (in which case the source repo and revision must
    match the spec).  ``downloader`` is injectable for offline tests.
    """
    root, preloaded_spec = _resolve_bundle_root(
        source,
        revision=revision,
        spec_path=spec_path,
        downloader=downloader,
        repo_type=repo_type,
        local_dir=local_dir,
        cache_dir=cache_dir,
        token=token,
    )
    if preloaded_spec is not None:
        spec = preloaded_spec
    else:
        try:
            spec = load_cartridge_yaml(root)
        except CartridgeSchemaError as exc:
            raise InstallError(str(exc)) from exc
        if revision is not None and revision != spec.revision:
            raise InstallError(
                f"revision {revision!r} does not match pinned cartridge.yaml "
                f"revision {spec.revision!r}"
            )

    # Fail-closed signed permission manifest check before touching files.
    try:
        signature_info = require_valid_manifest(
            spec,
            allow_unsigned=bool(allow_unsigned),
            trusted_public_keys=trusted_public_keys,
        )
    except PermissionDenied as exc:
        raise InstallError(f"signed permission manifest rejected: {exc}") from exc
    manifest_permissions = normalize_permissions(getattr(spec, "permissions", {}) or {})

    try:
        _validate_files(root, spec)
        profile = _validate_host_profile(
            spec, root, expected_host_profile=expected_host_profile
        )
        sensors = _load_sensors(root, spec, profile)
        writer_paths, module_ids = _validate_writers(root, spec, profile)
        storage_db, storage_schema, storage_conn = _validate_storage(root, spec)
    except InstallError:
        raise
    except Exception as exc:
        raise InstallError(f"validation failed for {spec.bundle_id}: {exc}") from exc

    mounted_writers: list[str] = []
    if target_runtime is not None:
        unmount = getattr(target_runtime, "unmount", None)
        try:
            from .cartridge import load_nmod

            device = getattr(target_runtime, "device", "cpu")
            for name, writer_dir in writer_paths.items():
                cartridge = load_nmod(str(writer_dir), device=device)
                if cartridge.module_id != module_ids[name]:
                    raise InstallError(
                        f"writer {name}: loaded module_id {cartridge.module_id!r} "
                        f"!= expected {module_ids[name]!r}"
                    )
                target_runtime.mount(cartridge)
                mounted_writers.append(cartridge.module_id)
        except InstallError:
            if callable(unmount):
                for module_id in reversed(mounted_writers):
                    try:
                        unmount(module_id)
                    except Exception:
                        pass
            if storage_conn is not None:
                storage_conn.close()
            raise
        except Exception as exc:
            if callable(unmount):
                for module_id in reversed(mounted_writers):
                    try:
                        unmount(module_id)
                    except Exception:
                        pass
            if storage_conn is not None:
                storage_conn.close()
            raise InstallError(f"failed to mount writers: {exc}") from exc

    resolved_registry = _default_registry_path(registry_path)
    registered = False
    registration_payload: dict[str, Any] = {}
    if not dry_run:
        try:
            resolved_registry, registration_payload = _register_bundle(
                spec, resolved_registry
            )
            registered = True
        except InstallError:
            if storage_conn is not None:
                storage_conn.close()
            raise
        except Exception as exc:
            if storage_conn is not None:
                storage_conn.close()
            raise InstallError(f"registration failed: {exc}") from exc

    result = InstallResult(
        bundle_id=spec.bundle_id,
        name=spec.name,
        hf_repo_id=spec.hf_repo_id,
        revision=spec.revision,
        revision_tag=spec.revision_tag,
        root=root,
        spec=spec,
        host_profile=profile,
        sensors=sensors,
        writer_paths=writer_paths,
        writer_module_ids=module_ids,
        storage_kind=str(spec.storage["kind"]),
        storage_db=storage_db,
        storage_schema=storage_schema,
        sqlite_connection=storage_conn,
        registry_path=resolved_registry,
        registered=registered,
        dry_run=bool(dry_run),
        mounted_writers=mounted_writers,
        manifest_signed=bool(signature_info.get("signed")),
        signature_verified=bool(signature_info.get("valid")),
        permissions=manifest_permissions,
    )
    if dry_run:
        result.close()
    return result


def install_cli(
    source: str,
    *,
    revision: Optional[str] = None,
    spec_path: Optional[str] = None,
    registry_path: Optional[str] = None,
    repo_type: str = "model",
    local_dir: Optional[str] = None,
    cache_dir: Optional[str] = None,
    token: Optional[str] = None,
    dry_run: bool = False,
    json_output: bool = False,
    allow_unsigned: bool = False,
    trusted_public_keys: Optional[Any] = None,
) -> dict[str, Any]:
    result = install_bundle(
        source,
        revision=revision,
        spec_path=spec_path,
        registry_path=registry_path,
        repo_type=repo_type,
        local_dir=local_dir,
        cache_dir=cache_dir,
        token=token,
        dry_run=dry_run,
        allow_unsigned=allow_unsigned,
        trusted_public_keys=trusted_public_keys,
    )
    try:
        summary = result.summary()
    finally:
        result.close()
    if json_output:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        status = "dry-run (not registered)" if dry_run else "installed + registered"
        print(f"{summary['bundle_id']}: {status}")
        print(f"  root: {summary['root']}")
        print(f"  host: {summary['host_model']} ({summary['profile_sha256'][:12]}...)")
        print(f"  sensors: {', '.join(summary['sensors'])}")
        print(f"  writers: {', '.join(summary['writers'].values())}")
        print(
            f"  storage: {summary['storage']['kind']}"
            + (f" ({summary['storage']['db']})" if summary["storage"]["db"] else "")
        )
        print(f"  registry: {summary['registry_path']}")
        print(
            "  manifest: "
            + ("signed + verified" if summary.get("signature_verified") else "unsigned (dev override)")
        )
    return summary
