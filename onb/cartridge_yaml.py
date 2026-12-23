"""Declarative ONB cartridge ABI (``onb.cartridge.v1``).

``cartridge.yaml`` is the single, signed-checkable description of a bundled
cartridge: host compatibility, sensors, writers, SQLite engine, controller
schedule, required files and SHA-256 checksums.  The schema is intentionally
strict (unknown top-level keys, absolute/parent paths and malformed digests are
rejected) so ``onb install`` fails closed before touching a registry.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import yaml

try:  # package import
    from .permissions import normalize_permissions, validate_signature_block
except ImportError:  # pragma: no cover - standalone script import (federation CI)
    import importlib.util as _ilu

    _perm_path = Path(__file__).with_name("permissions.py")
    _perm_spec = _ilu.spec_from_file_location("_onb_permissions", _perm_path)
    _perm_mod = _ilu.module_from_spec(_perm_spec)
    import sys as _sys
    _sys.modules[_perm_spec.name] = _perm_mod
    assert _perm_spec.loader is not None
    _perm_spec.loader.exec_module(_perm_mod)
    normalize_permissions = _perm_mod.normalize_permissions
    validate_signature_block = _perm_mod.validate_signature_block

CARTRIDGE_SCHEMA = "onb.cartridge.v1"
FORGE_BUNDLE_SCHEMA = "onb.forge.bundle.v1"
SUPPORTED_BUNDLE_SCHEMAS = frozenset({
    FORGE_BUNDLE_SCHEMA, "onb.hf.bundle.v1",
})
CONTROLLER_CONTRACT = "deterministic-bus-v1"
DEFAULT_ABI_VERSION = "1.0"
SUPPORTED_ABI_VERSIONS = frozenset({"1.0", CARTRIDGE_SCHEMA})

OFFICIAL_HOST_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
OFFICIAL_HOST_FAMILY = "Qwen2.5-1.5B-Instruct"
OFFICIAL_HOST_PROFILE_SHA256 = (
    "b7d453abea5cfb316c35e2bfc78dfa68abd2090862cbb1de6ec6f151717b90c1"
)

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_SHA_LIKE_RE = re.compile(r"^[0-9a-f]{7,64}$")
_DRIVE_RE = re.compile(r"^[A-Za-z]:[\\/]")

_TOP_LEVEL_KEYS = frozenset({
    "schema",
    "abi_version",
    "forge_schema",
    "controller_contract",
    "bundle_id",
    "name",
    "hf_repo_id",
    "revision",
    "revision_tag",
    "host",
    "capability_tags",
    "summary",
    "registry",
    "sensors",
    "writers",
    "storage",
    "controller",
    "required_files",
    "checksums",
    "permissions",
    "signature",
})
_HOST_KEYS = frozenset({
    "model",
    "family",
    "profile_sha256",
    "canon_id",
    "d_model",
    "num_layers",
    "k_kernel",
    "k_bus",
    "n_slots",
    "read_layer",
})
_REGISTRY_KEYS = frozenset({
    "bundle_id",
    "status",
    "min_score",
    "verified",
})
_SENSOR_KEYS = frozenset({"path", "sha256", "kind"})
_WRITER_KEYS = frozenset({"id", "path", "files"})
_STORAGE_KEYS = frozenset({"kind", "db", "schema", "manifest"})
_CONTROLLER_KEYS = frozenset({"priority", "phase_schedule", "symbolic_hook"})
_PHASE_KEYS = frozenset({
    "writer",
    "max_tokens",
    "cartridge",
    "produces",
    "consumes",
    "timeout_s",
    "on_error",
    "sqlite_check",
})
_ON_ERROR_VALUES = frozenset({"abort", "skip"})
_REGISTRY_STATUSES = frozenset({"published", "planned", "deprecated"})


class CartridgeSchemaError(ValueError):
    """Raised when a ``cartridge.yaml`` document violates the v1 ABI."""


@dataclass(frozen=True)
class PhaseSpec:
    writer: Optional[str]
    max_tokens: int
    cartridge: Optional[str] = None
    produces: tuple[str, ...] = ()
    consumes: tuple[str, ...] = ()
    timeout_s: Optional[float] = None
    on_error: str = "abort"
    sqlite_check: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "writer": self.writer,
            "max_tokens": int(self.max_tokens),
            "cartridge": self.cartridge,
            "produces": list(self.produces),
            "consumes": list(self.consumes),
            "timeout_s": self.timeout_s,
            "on_error": self.on_error,
            "sqlite_check": bool(self.sqlite_check),
        }


@dataclass(frozen=True)
class SensorSpecEntry:
    name: str
    path: str
    sha256: str
    kind: Optional[str] = None


@dataclass(frozen=True)
class WriterSpecEntry:
    name: str
    module_id: str
    path: str
    files: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class CartridgeSpec:
    schema: str
    abi_version: str
    forge_schema: str
    controller_contract: str
    bundle_id: str
    name: str
    hf_repo_id: str
    revision: str
    revision_tag: Optional[str]
    host: Mapping[str, Any]
    capability_tags: tuple[str, ...]
    summary: str
    registry: Mapping[str, Any]
    sensors: tuple[SensorSpecEntry, ...]
    writers: tuple[WriterSpecEntry, ...]
    storage: Mapping[str, Any]
    controller_priority: tuple[str, ...]
    phase_schedule: tuple[PhaseSpec, ...]
    symbolic_hook: Any
    required_files: tuple[str, ...]
    checksums: Mapping[str, str]
    permissions: Mapping[str, Any] = field(default_factory=dict)
    signature: Optional[Mapping[str, Any]] = None

    @property
    def sensor_map(self) -> dict[str, SensorSpecEntry]:
        return {entry.name: entry for entry in self.sensors}

    @property
    def writer_map(self) -> dict[str, WriterSpecEntry]:
        return {entry.name: entry for entry in self.writers}

    def source_revision(self) -> str:
        return self.revision

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "abi_version": self.abi_version,
            "forge_schema": self.forge_schema,
            "controller_contract": self.controller_contract,
            "bundle_id": self.bundle_id,
            "name": self.name,
            "hf_repo_id": self.hf_repo_id,
            "revision": self.revision,
            "revision_tag": self.revision_tag,
            "host": dict(self.host),
            "capability_tags": list(self.capability_tags),
            "summary": self.summary,
            "registry": dict(self.registry),
            "sensors": {
                entry.name: {
                    "path": entry.path,
                    "sha256": entry.sha256,
                    **({"kind": entry.kind} if entry.kind else {}),
                }
                for entry in self.sensors
            },
            "writers": {
                entry.name: {
                    "id": entry.module_id,
                    "path": entry.path,
                    "files": dict(entry.files),
                }
                for entry in self.writers
            },
            "storage": dict(self.storage),
            "controller": {
                "priority": list(self.controller_priority),
                "phase_schedule": [phase.to_dict() for phase in self.phase_schedule],
                "symbolic_hook": self.symbolic_hook,
            },
            "required_files": list(self.required_files),
            "checksums": dict(self.checksums),
            **({"permissions": dict(self.permissions)} if self.permissions else {}),
            **({"signature": dict(self.signature)} if self.signature else {}),
        }


def _fail(message: str) -> None:
    raise CartridgeSchemaError(message)


def _require_mapping(value: Any, field_name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        _fail(f"{field_name} must be a mapping")
    return value


def _validate_keys(mapping: Mapping[str, Any], allowed: frozenset[str], field_name: str) -> None:
    unknown = sorted(set(map(str, mapping.keys())) - allowed)
    if unknown:
        _fail(f"{field_name}: unknown key(s): {', '.join(unknown)}")


def _require_str(value: Any, field_name: str, *, non_empty: bool = True) -> str:
    if not isinstance(value, str):
        _fail(f"{field_name} must be a string")
    text = value.strip()
    if non_empty and not text:
        _fail(f"{field_name} must be non-empty")
    return text


def _require_int(value: Any, field_name: str, *, minimum: Optional[int] = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        _fail(f"{field_name} must be an integer")
    if minimum is not None and value < minimum:
        _fail(f"{field_name} must be >= {minimum}")
    return int(value)


def _require_number(value: Any, field_name: str, *, minimum: Optional[float] = None,
                    maximum: Optional[float] = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(f"{field_name} must be a number")
    out = float(value)
    if minimum is not None and out < minimum:
        _fail(f"{field_name} must be >= {minimum}")
    if maximum is not None and out > maximum:
        _fail(f"{field_name} must be <= {maximum}")
    return out


def _require_sha256(value: Any, field_name: str) -> str:
    text = _require_str(value, field_name).lower()
    if not _HEX64_RE.match(text):
        _fail(f"{field_name} must be a 64-character lowercase hex SHA-256 digest")
    return text


def validate_relative_path(value: Any, field_name: str) -> str:
    """Validate that ``value`` is a safe root-relative POSIX-style path."""
    text = _require_str(value, field_name)
    if text.startswith(("/", "\\", "~/", "~\\")) or _DRIVE_RE.match(text):
        _fail(f"{field_name} must be a relative path, got {text!r}")
    normalized = text.replace("\\", "/")
    parts = [part for part in normalized.split("/") if part not in ("", ".")]
    if not parts or any(part == ".." for part in parts):
        _fail(f"{field_name} must not contain parent traversal: {text!r}")
    if any(part.startswith(".") for part in parts if part not in (".gitattributes",)):
        # Reject hidden cache/control paths in declarative metadata.
        _fail(f"{field_name} must not reference hidden paths: {text!r}")
    return "/".join(parts)


def _parse_string_list(value: Any, field_name: str, *, allow_empty: bool = True) -> tuple[str, ...]:
    if value is None:
        items: Sequence[Any] = ()
    elif isinstance(value, str):
        items = (value,)
    elif isinstance(value, (list, tuple)):
        items = value
    else:
        _fail(f"{field_name} must be a list of strings")
    out: list[str] = []
    for idx, item in enumerate(items):
        text = _require_str(item, f"{field_name}[{idx}]")
        if text not in out:
            out.append(text)
    if not allow_empty and not out:
        _fail(f"{field_name} must not be empty")
    return tuple(out)


def _parse_phase(raw: Any, index: int) -> PhaseSpec:
    field_name = f"controller.phase_schedule[{index}]"
    mapping = _require_mapping(raw, field_name)
    _validate_keys(mapping, _PHASE_KEYS, field_name)
    if "writer" not in mapping:
        _fail(f"{field_name}: writer is required")
    writer_raw = mapping.get("writer")
    writer = None if writer_raw is None else _require_str(writer_raw, f"{field_name}.writer")
    max_tokens = _require_int(
        mapping.get("max_tokens", 32), f"{field_name}.max_tokens", minimum=1
    )
    cartridge_raw = mapping.get("cartridge")
    cartridge = (
        None
        if cartridge_raw is None
        else _require_str(cartridge_raw, f"{field_name}.cartridge")
    )
    produces = _parse_string_list(mapping.get("produces"), f"{field_name}.produces")
    consumes = _parse_string_list(mapping.get("consumes"), f"{field_name}.consumes")
    timeout_raw = mapping.get("timeout_s")
    timeout = (
        None
        if timeout_raw is None
        else _require_number(timeout_raw, f"{field_name}.timeout_s", minimum=0.0)
    )
    on_error = _require_str(
        mapping.get("on_error", "abort"), f"{field_name}.on_error"
    ).lower()
    if on_error not in _ON_ERROR_VALUES:
        _fail(f"{field_name}.on_error must be one of {sorted(_ON_ERROR_VALUES)}")
    sqlite_check = mapping.get("sqlite_check", True)
    if not isinstance(sqlite_check, bool):
        _fail(f"{field_name}.sqlite_check must be a boolean")
    return PhaseSpec(
        writer=writer,
        max_tokens=max_tokens,
        cartridge=cartridge,
        produces=produces,
        consumes=consumes,
        timeout_s=timeout,
        on_error=on_error,
        sqlite_check=sqlite_check,
    )


def validate_cartridge_yaml(data: Mapping[str, Any]) -> CartridgeSpec:
    """Validate a parsed ``cartridge.yaml`` mapping and return a typed spec."""
    mapping = _require_mapping(data, "cartridge")
    _validate_keys(mapping, _TOP_LEVEL_KEYS, "cartridge")

    schema = _require_str(mapping.get("schema"), "schema")
    if schema != CARTRIDGE_SCHEMA:
        _fail(f"schema must be {CARTRIDGE_SCHEMA!r}, got {schema!r}")
    abi_version = _require_str(mapping.get("abi_version", DEFAULT_ABI_VERSION), "abi_version")
    if abi_version not in SUPPORTED_ABI_VERSIONS:
        _fail(
            f"unsupported abi_version {abi_version!r}; supported: "
            f"{sorted(SUPPORTED_ABI_VERSIONS)}"
        )
    forge_schema = _require_str(
        mapping.get("forge_schema", FORGE_BUNDLE_SCHEMA), "forge_schema"
    )
    if forge_schema not in SUPPORTED_BUNDLE_SCHEMAS:
        _fail(
            f"forge_schema must be one of {sorted(SUPPORTED_BUNDLE_SCHEMAS)}, "
            f"got {forge_schema!r}"
        )
    controller_contract = _require_str(
        mapping.get("controller_contract", CONTROLLER_CONTRACT), "controller_contract"
    )
    if controller_contract != CONTROLLER_CONTRACT:
        _fail(f"controller_contract must be {CONTROLLER_CONTRACT!r}")

    bundle_id = _require_str(mapping.get("bundle_id"), "bundle_id")
    if not re.match(r"^[A-Za-z0-9_.-]+$", bundle_id):
        _fail(f"bundle_id contains unsafe characters: {bundle_id!r}")
    name = _require_str(mapping.get("name"), "name")
    hf_repo_id = _require_str(mapping.get("hf_repo_id"), "hf_repo_id")
    if not _REPO_RE.match(hf_repo_id):
        _fail(f"hf_repo_id must be an owner/repo id, got {hf_repo_id!r}")
    revision = _require_str(mapping.get("revision"), "revision")
    revision_tag_raw = mapping.get("revision_tag")
    revision_tag = (
        None
        if revision_tag_raw is None
        else _require_str(revision_tag_raw, "revision_tag")
    )
    if not revision_tag and not _SHA_LIKE_RE.match(revision):
        # A branch name is allowed only when a tag is pinned alongside it.
        _fail(
            "revision must be a pinned commit SHA or accompanied by an explicit revision_tag"
        )

    host_raw = _require_mapping(mapping.get("host"), "host")
    _validate_keys(host_raw, _HOST_KEYS, "host")
    host = {
        "model": _require_str(host_raw.get("model"), "host.model"),
        "family": _require_str(host_raw.get("family"), "host.family"),
        "profile_sha256": _require_sha256(
            host_raw.get("profile_sha256"), "host.profile_sha256"
        ),
        "canon_id": _require_str(host_raw.get("canon_id"), "host.canon_id"),
        "d_model": _require_int(host_raw.get("d_model"), "host.d_model", minimum=1),
        "num_layers": _require_int(host_raw.get("num_layers"), "host.num_layers", minimum=1),
        "k_kernel": _require_int(host_raw.get("k_kernel"), "host.k_kernel", minimum=1),
        "k_bus": _require_int(host_raw.get("k_bus"), "host.k_bus", minimum=1),
        "n_slots": _require_int(host_raw.get("n_slots"), "host.n_slots", minimum=1),
        "read_layer": _require_int(host_raw.get("read_layer"), "host.read_layer", minimum=0),
    }
    if host["k_bus"] > host["d_model"]:
        _fail("host.k_bus must be <= host.d_model")
    if host["k_kernel"] > host["d_model"]:
        _fail("host.k_kernel must be <= host.d_model")
    if host["read_layer"] >= host["num_layers"]:
        _fail("host.read_layer must be < host.num_layers")

    capability_tags = _parse_string_list(
        mapping.get("capability_tags"), "capability_tags", allow_empty=False
    )
    summary = _require_str(mapping.get("summary", ""), "summary", non_empty=False)

    registry_raw = _require_mapping(mapping.get("registry"), "registry")
    _validate_keys(registry_raw, _REGISTRY_KEYS, "registry")
    registry_bundle_id = _require_str(registry_raw.get("bundle_id"), "registry.bundle_id")
    if registry_bundle_id != bundle_id:
        _fail("registry.bundle_id must match bundle_id")
    status = _require_str(registry_raw.get("status"), "registry.status").lower()
    if status not in _REGISTRY_STATUSES:
        _fail(f"registry.status must be one of {sorted(_REGISTRY_STATUSES)}")
    registry = {
        "bundle_id": registry_bundle_id,
        "status": status,
        "min_score": _require_number(
            registry_raw.get("min_score", 0.5), "registry.min_score", minimum=0.0,
            maximum=1.0,
        ),
        "verified": bool(registry_raw.get("verified", status == "published")),
    }

    sensors_raw = _require_mapping(mapping.get("sensors"), "sensors")
    if not sensors_raw:
        _fail("sensors must declare at least one sensor")
    sensors: list[SensorSpecEntry] = []
    for sensor_name, sensor_raw in sensors_raw.items():
        key = _require_str(sensor_name, "sensors key")
        field_name = f"sensors.{key}"
        entry = _require_mapping(sensor_raw, field_name)
        _validate_keys(entry, _SENSOR_KEYS, field_name)
        path = validate_relative_path(entry.get("path"), f"{field_name}.path")
        if not path.startswith("sensors/") or not path.endswith(".pt"):
            _fail(f"{field_name}.path must be sensors/<name>.pt")
        kind_raw = entry.get("kind")
        kind = None if kind_raw is None else _require_str(kind_raw, f"{field_name}.kind")
        sensors.append(
            SensorSpecEntry(
                name=key,
                path=path,
                sha256=_require_sha256(entry.get("sha256"), f"{field_name}.sha256"),
                kind=kind,
            )
        )

    writers_raw = _require_mapping(mapping.get("writers"), "writers")
    if not writers_raw:
        _fail("writers must declare at least one writer")
    writers: list[WriterSpecEntry] = []
    for writer_name, writer_raw in writers_raw.items():
        key = _require_str(writer_name, "writers key")
        field_name = f"writers.{key}"
        entry = _require_mapping(writer_raw, field_name)
        _validate_keys(entry, _WRITER_KEYS, field_name)
        module_id = _require_str(entry.get("id"), f"{field_name}.id")
        path = validate_relative_path(entry.get("path"), f"{field_name}.path")
        if path != f"writers/{key}":
            _fail(f"{field_name}.path must be writers/{key}")
        files_raw = _require_mapping(entry.get("files"), f"{field_name}.files")
        if "manifest.json" not in files_raw:
            _fail(f"{field_name}.files must include manifest.json")
        files = {
            _require_str(rel, f"{field_name}.files key"): _require_sha256(
                digest, f"{field_name}.files.{rel}"
            )
            for rel, digest in files_raw.items()
        }
        writers.append(
            WriterSpecEntry(name=key, module_id=module_id, path=path, files=files)
        )

    storage_raw = _require_mapping(mapping.get("storage"), "storage")
    _validate_keys(storage_raw, _STORAGE_KEYS, "storage")
    storage_kind = _require_str(storage_raw.get("kind"), "storage.kind")
    has_db = storage_raw.get("db") is not None
    has_schema = storage_raw.get("schema") is not None
    if has_db != has_schema:
        _fail("storage.db and storage.schema must be provided together")
    if storage_kind == "none":
        if has_db or has_schema:
            _fail("storage kind 'none' must not declare db/schema paths")
        storage = {"kind": "none", "db": None, "schema": None, "manifest": None}
    else:
        if not has_db:
            _fail(f"storage kind {storage_kind!r} requires db and schema paths")
        storage = {
            "kind": storage_kind,
            "db": validate_relative_path(storage_raw.get("db"), "storage.db"),
            "schema": validate_relative_path(storage_raw.get("schema"), "storage.schema"),
            "manifest": (
                None
                if storage_raw.get("manifest") is None
                else validate_relative_path(storage_raw.get("manifest"), "storage.manifest")
            ),
        }

    controller_raw = _require_mapping(mapping.get("controller"), "controller")
    _validate_keys(controller_raw, _CONTROLLER_KEYS, "controller")
    controller_priority = _parse_string_list(
        controller_raw.get("priority"), "controller.priority", allow_empty=False
    )
    phases_raw = controller_raw.get("phase_schedule")
    if not isinstance(phases_raw, (list, tuple)) or not phases_raw:
        _fail("controller.phase_schedule must be a non-empty list")
    phase_schedule = tuple(
        _parse_phase(item, idx) for idx, item in enumerate(phases_raw)
    )
    symbolic_hook = controller_raw.get("symbolic_hook")
    if symbolic_hook is not None and not isinstance(symbolic_hook, str):
        _fail("controller.symbolic_hook must be a string or null")

    required_files = tuple(
        validate_relative_path(rel, f"required_files[{idx}]")
        for idx, rel in enumerate(
            _parse_string_list(mapping.get("required_files"), "required_files",
                               allow_empty=False)
        )
    )
    if len(set(required_files)) != len(required_files):
        _fail("required_files contains duplicates")

    checksums_raw = _require_mapping(mapping.get("checksums"), "checksums")
    if not checksums_raw:
        _fail("checksums must not be empty")
    checksums: dict[str, str] = {}
    for rel, digest in checksums_raw.items():
        rel_path = validate_relative_path(rel, f"checksums key {rel!r}")
        checksums[rel_path] = _require_sha256(digest, f"checksums[{rel_path}]")

    missing_checksums = [rel for rel in required_files if rel not in checksums]
    if missing_checksums:
        _fail(
            "required_files missing from checksums: " + ", ".join(missing_checksums)
        )
    storage_required = [
        rel for rel in (storage.get("db"), storage.get("schema"), storage.get("manifest"))
        if rel
    ]
    for rel in ("host_profile.pt", "bundle_manifest.json", *storage_required):
        if rel not in checksums:
            _fail(f"checksums must include {rel}")
        if rel not in required_files:
            _fail(f"required_files must include {rel}")
    if checksums["host_profile.pt"] != host["profile_sha256"]:
        _fail(
            "checksums[host_profile.pt] does not match host.profile_sha256"
        )
    for sensor in sensors:
        if sensor.path not in required_files or sensor.path not in checksums:
            _fail(f"sensor {sensor.name} path must be listed in required_files/checksums")
        if checksums[sensor.path] != sensor.sha256:
            _fail(f"sensor {sensor.name} sha256 does not match checksums entry")
    for writer in writers:
        for rel, digest in writer.files.items():
            full = f"{writer.path}/{rel}"
            if full not in required_files or full not in checksums:
                _fail(f"writer {writer.name} file {rel} must be in required_files/checksums")
            if checksums[full] != digest:
                _fail(f"writer {writer.name} file {rel} checksum mismatch")

    permissions_raw = mapping.get("permissions")
    try:
        permissions = (
            normalize_permissions(permissions_raw)
            if permissions_raw is not None else {}
        )
        signature = validate_signature_block(mapping.get("signature"))
    except Exception as exc:
        if isinstance(exc, CartridgeSchemaError):
            raise
        _fail(f"manifest permissions/signature invalid: {exc}")

    return CartridgeSpec(
        schema=schema,
        abi_version=abi_version,
        forge_schema=forge_schema,
        controller_contract=controller_contract,
        bundle_id=bundle_id,
        name=name,
        hf_repo_id=hf_repo_id,
        revision=revision,
        revision_tag=revision_tag,
        host=host,
        capability_tags=capability_tags,
        summary=summary,
        registry=registry,
        sensors=tuple(sensors),
        writers=tuple(writers),
        storage=storage,
        controller_priority=controller_priority,
        phase_schedule=phase_schedule,
        symbolic_hook=symbolic_hook,
        required_files=required_files,
        checksums=checksums,
        permissions=permissions,
        signature=signature,
    )


def load_cartridge_yaml(source: str | Path | Mapping[str, Any]) -> CartridgeSpec:
    """Load and validate a ``cartridge.yaml`` file (or an in-memory mapping)."""
    if isinstance(source, Mapping):
        return validate_cartridge_yaml(source)
    path = Path(source)
    if path.is_dir():
        path = path / "cartridge.yaml"
    if not path.is_file():
        raise CartridgeSchemaError(f"cartridge.yaml not found at {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise CartridgeSchemaError(f"invalid YAML in {path}: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise CartridgeSchemaError("cartridge.yaml root must be a mapping")
    return validate_cartridge_yaml(raw)


def dump_cartridge_yaml(spec: CartridgeSpec) -> str:
    """Serialize a validated spec as deterministic, human-readable YAML."""
    return yaml.safe_dump(spec.to_dict(), sort_keys=False, allow_unicode=True)
