"""Frozen ONB ABI v1 helpers (schemas, artifact envelopes, compatibility)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from .backends.base import BACKEND_NAMES, TURN_MODES
from .cartridge_yaml import CARTRIDGE_SCHEMA, CONTROLLER_CONTRACT, validate_cartridge_yaml
from .permissions import DEFAULT_PERMISSIONS, normalize_permissions, validate_signature_block
from .trace import (
    LEGACY_TRACE_SCHEMAS,
    STAGE_KEYS,
    TRACE_KEYS,
    TRACE_SCHEMA,
    TRACE_SCHEMA_V2,
    TRACE_V2_SPANS,
)

ABI_VERSION = "1.0.0"
ABI_DIR = Path(__file__).resolve().parent.parent / "specs" / "abi-v1"
SCHEMA_FILES = {
    "cartridge": "cartridge.schema.json",
    "sensor_artifact": "sensor_artifact.schema.json",
    "trace_event": "trace_event.schema.json",
    "trace_event_v2": "trace_event_v2.schema.json",
    "permission_manifest": "permission_manifest.schema.json",
    "backend_protocol": "backend_protocol.schema.json",
}
SENSOR_ARTIFACT_SCHEMA = "onb.sensor_artifact.v1"
_MULTI_LAYER_TAPS = {
    "hidden_L12_L20_avg": ("mean", [12, 20]),
    "hidden_L12_L20_concat": ("concat", [12, 20]),
    "bus_L16": ("single_layer", [16]),
    "hidden_L16": ("single_layer", [16]),
    "last_user_token": ("single_layer", None),
}


class ABIValidationError(ValueError):
    """Raised when an artifact/manifest violates the frozen v1 ABI."""


def load_schema(kind: str) -> dict[str, Any]:
    key = str(kind)
    if key in SCHEMA_FILES:
        name = SCHEMA_FILES[key]
    elif key.endswith(".json") and Path(key).is_file():
        return json.loads(Path(key).read_text(encoding="utf-8"))
    else:
        raise KeyError(f"unknown ABI schema {kind!r}")
    return json.loads((ABI_DIR / name).read_text(encoding="utf-8"))


def validate_against_schema(instance: Any, kind: str) -> dict[str, Any]:
    """Validate an instance against a frozen JSON Schema (jsonschema if present)."""
    schema = load_schema(kind)
    try:
        import jsonschema  # type: ignore

        jsonschema.validate(instance=instance, schema=schema)
        return {"valid": True, "schema": kind, "validator": "jsonschema"}
    except ImportError:
        if not isinstance(instance, Mapping):
            raise ABIValidationError(f"{kind}: instance must be a mapping")
        missing = [k for k in schema.get("required", []) if k not in instance]
        if missing:
            raise ABIValidationError(f"{kind}: missing required keys {missing}")
        return {"valid": True, "schema": kind, "validator": "structural"}
    except Exception as exc:
        raise ABIValidationError(f"{kind}: {exc}") from exc


def validate_cartridge_manifest(raw_or_spec: Any) -> dict[str, Any]:
    """Round-trip validate a cartridge manifest against the frozen v1 schema."""
    data = raw_or_spec.to_dict() if hasattr(raw_or_spec, "to_dict") else dict(raw_or_spec)
    validate_against_schema(data, "cartridge")
    spec = validate_cartridge_yaml(data)
    if spec.schema != CARTRIDGE_SCHEMA or spec.controller_contract != CONTROLLER_CONTRACT:
        raise ABIValidationError("cartridge schema/controller contract mismatch")
    return {"valid": True, "spec": spec, "to_dict": spec.to_dict()}


def sensor_artifact_envelope(
    *,
    name: str,
    kind: str,
    feature: str,
    read_layers: Optional[Sequence[int]] = None,
    read_layer: Optional[int] = None,
    threshold: float,
    t_low: Optional[float] = None,
    t_high: Optional[float] = None,
    tail_offset: Optional[int] = None,
    active_labels: Optional[Sequence[str]] = None,
    closed_label: Optional[str] = None,
    calibration: Optional[Mapping[str, Any]] = None,
    metrics: Optional[Mapping[str, Any]] = None,
    host_model: Optional[str] = None,
    host_family: Optional[str] = None,
    host_profile_sha256: Optional[str] = None,
    artifact_sha256: Optional[str] = None,
) -> dict[str, Any]:
    """Build and validate the portable ABI metadata envelope for a sensor."""
    layers: list[int]
    if read_layers:
        layers = [int(v) for v in read_layers]
    elif read_layer is not None:
        layers = [int(read_layer)]
    else:
        layers = [16]
    tap_kind, default_layers = _MULTI_LAYER_TAPS.get(feature, ("single_layer", None))
    if default_layers is not None and not read_layers and read_layer is None:
        layers = list(default_layers)
    three: dict[str, Any] = {}
    if t_low is not None or t_high is not None:
        low = float(t_low if t_low is not None else threshold)
        high = float(t_high if t_high is not None else threshold)
        if low > high:
            raise ABIValidationError("t_low must be <= t_high")
        three = {
            "t_low": low,
            "t_high": high,
            "states": ["IDLE", "UNCERTAIN", "FIRE"],
        }
    envelope: dict[str, Any] = {
        "schema": SENSOR_ARTIFACT_SCHEMA,
        "artifact_version": "1.0",
        "name": str(name),
        "kind": str(kind),
        "feature": str(feature),
        "read_layers": layers,
        "tap": {
            "kind": tap_kind,
            "layers": layers,
            **({"tail_offset": int(tail_offset)} if tail_offset is not None else {}),
            **({"feature_template": feature} if feature.startswith("hidden_L") else {}),
        },
        "threshold": float(threshold),
    }
    if t_low is not None or t_high is not None:
        envelope["t_low"] = float(three["t_low"])
        envelope["t_high"] = float(three["t_high"])
        envelope["three_state"] = three
    if active_labels is not None:
        envelope["active_labels"] = [str(x) for x in active_labels]
    if closed_label is not None:
        envelope["closed_label"] = str(closed_label)
    if calibration:
        envelope["calibration"] = dict(calibration)
    if metrics:
        envelope["metrics"] = dict(metrics)
    if host_model:
        envelope["host_model"] = str(host_model)
    if host_family:
        envelope["host_family"] = str(host_family)
    if host_profile_sha256:
        envelope["host_profile_sha256"] = str(host_profile_sha256)
    if artifact_sha256:
        envelope["artifact_sha256"] = str(artifact_sha256)
    validate_against_schema(envelope, "sensor_artifact")
    return envelope


def envelope_from_torch_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Create a sensor ABI envelope from a legacy/current .pt artifact dict."""
    kind_map = {
        "onb.cad.span_sensor": "span_sensor",
        "onb.port_sensor.v1": "port_sensor_v1",
        "onb.global_safety_probe.v090": "global_safety_probe",
    }
    kind = kind_map.get(str(payload.get("kind")), str(payload.get("kind") or "span_sensor"))
    feature = payload.get("feature", "last_user_token")
    if payload.get("kind") == "onb.global_safety_probe.v090":
        feature = "hidden_L12_L20_avg" if "L12_L20" in str(feature) else str(feature)
    layers = payload.get("layers") or payload.get("read_layers")
    read_layer = payload.get("read_layer")
    calibration = payload.get("calibration") or {}
    threshold = payload.get("threshold", calibration.get("midpoint", 0.5))
    return sensor_artifact_envelope(
        name=str(payload.get("name") or payload.get("kind") or "sensor"),
        kind=kind,
        feature=str(feature),
        read_layers=layers,
        read_layer=read_layer,
        threshold=float(threshold),
        t_low=payload.get("threshold_low", payload.get("t_low")),
        t_high=payload.get("threshold", payload.get("t_high")) if payload.get("threshold_low") is not None else payload.get("t_high"),
        tail_offset=payload.get("contextual_tail_offset"),
        active_labels=payload.get("active_labels"),
        closed_label=payload.get("closed_label"),
        calibration=calibration,
        metrics=payload.get("metrics"),
        host_model=payload.get("host_model"),
        host_family=payload.get("host_family"),
    )


def validate_trace_record(record: Mapping[str, Any], *, allow_legacy: bool = True) -> dict[str, Any]:
    data = dict(record)
    schema = str(data.get("schema", ""))
    if schema == TRACE_SCHEMA_V2:
        validate_against_schema(data, "trace_event_v2")
        return {
            "valid": True,
            "schema": schema,
            "legacy": False,
            "v2": True,
        }
    if schema != TRACE_SCHEMA and not (allow_legacy and schema in LEGACY_TRACE_SCHEMAS):
        raise ABIValidationError(
            f"trace schema {schema!r} is not {TRACE_SCHEMA!r}, "
            f"{TRACE_SCHEMA_V2!r}, or a supported legacy schema"
        )
    # Validate using the canonical v1 schema by temporarily presenting v1.
    check = dict(data)
    check["schema"] = TRACE_SCHEMA
    # Legacy records may omit route.fired_sensors; allowed by schema.
    validate_against_schema(check, "trace_event")
    return {"valid": True, "schema": schema, "legacy": schema in LEGACY_TRACE_SCHEMAS}


def validate_backend_decision(decision: Mapping[str, Any]) -> dict[str, Any]:
    data = dict(decision)
    if hasattr(decision, "__dict__") and "backend" in data:
        pass
    data.setdefault("downgraded", False)
    data.setdefault("reason", None)
    data["idle_passthrough_bypass_invariant"] = True
    data["max_active_backends"] = 1
    validate_against_schema(data, "backend_protocol")
    if data["backend"] not in BACKEND_NAMES or data["plan_mode"] not in TURN_MODES:
        raise ABIValidationError("unknown backend or plan mode")
    if data["plan_mode"] in ("IDLE_PASSTHROUGH", "SYMBOLIC_DB") and data["backend"] != "native":
        raise ABIValidationError("IDLE_PASSTHROUGH/SYMBOLIC_DB must resolve to native bypass")
    if data["plan_mode"] == "SECURITY_OVERRIDE" and data["backend"] != "native":
        raise ABIValidationError("SECURITY_OVERRIDE must resolve to native fail-closed writer")
    return {"valid": True, "backend": data["backend"]}


def validate_permission_manifest(manifest: Mapping[str, Any]) -> dict[str, Any]:
    raw = dict(manifest)
    perms = normalize_permissions(raw.get("permissions", DEFAULT_PERMISSIONS))
    sig_raw = raw.get("signature") if "signature" in raw else raw
    out: dict[str, Any] = {"permissions": perms}
    if isinstance(sig_raw, Mapping) and sig_raw.get("algorithm") is not None:
        block = validate_signature_block(sig_raw)
        if block:
            out.update(block)
    else:
        raise ABIValidationError("permission manifest requires an ed25519 signature block")
    for extra in ("revoked_public_keys", "trusted_public_keys"):
        if extra in raw:
            out[extra] = list(raw[extra])
    validate_against_schema(out, "permission_manifest")
    return {"valid": True, "permissions": perms}


def artifact_abi_summary() -> dict[str, Any]:
    return {
        "abi_version": ABI_VERSION,
        "cartridge_schema": CARTRIDGE_SCHEMA,
        "trace_schema": TRACE_SCHEMA,
        "trace_v2_schema": TRACE_SCHEMA_V2,
        "trace_v2_spans": list(TRACE_V2_SPANS),
        "legacy_trace_schemas": list(LEGACY_TRACE_SCHEMAS),
        "sensor_artifact_schema": SENSOR_ARTIFACT_SCHEMA,
        "schemas": sorted(SCHEMA_FILES.values()),
        "trace_keys": list(TRACE_KEYS),
        "trace_stage_keys": list(STAGE_KEYS),
    }


__all__ = [
    "ABI_VERSION",
    "ABI_DIR",
    "SENSOR_ARTIFACT_SCHEMA",
    "ABIValidationError",
    "load_schema",
    "validate_against_schema",
    "validate_cartridge_manifest",
    "sensor_artifact_envelope",
    "envelope_from_torch_payload",
    "validate_trace_record",
    "validate_backend_decision",
    "validate_permission_manifest",
    "artifact_abi_summary",
]
