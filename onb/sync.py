"""Signed JSON blackboard replication packets (``onb.sync.v1``).

Optional multi-node replication for :class:`onb.blackboard.SQLiteGovernor`
state over ROS 2, Zenoh, HTTP or any byte transport.  Packets are plain JSON
and signed with the existing Ed25519 manifest utilities; import verifies the
signature over the full payload before merging idempotently into a local
governor.
"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Union

from .blackboard import SQLiteGovernor
from .permissions import (
    PermissionDenied,
    sign_manifest_dict,
    verify_manifest_signature,
)

SYNC_SCHEMA = "onb.sync.v1"


class SyncError(RuntimeError):
    """Raised when a signed blackboard packet is malformed or unauthenticated."""


def export_packet(
    governor: SQLiteGovernor,
    *,
    private_key: Optional[Union[bytes, str, Path]] = None,
    key_id: Optional[str] = None,
    job_id: Optional[str] = None,
    source: str = "onb",
    metadata: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Export a portable blackboard packet, optionally signed with Ed25519."""
    snapshot = governor.snapshot(job_id=job_id)
    payload: dict[str, Any] = {
        "schema": SYNC_SCHEMA,
        "packet_id": uuid.uuid4().hex,
        "created_at": time.time(),
        "source": str(source),
        "metadata": dict(metadata or {}),
        "jobs": snapshot.get("jobs", []),
        "attempts": snapshot.get("attempts", []),
        "verified_facts": snapshot.get("verified_facts", []),
    }
    if private_key is not None:
        return sign_manifest_dict(payload, private_key, key_id=key_id)
    return payload


def export_signed_packet(
    governor: SQLiteGovernor,
    private_key: Union[bytes, str, Path],
    **kwargs: Any,
) -> dict[str, Any]:
    """Export a packet and require a signed result."""
    if private_key is None:
        raise SyncError("export_signed_packet requires an Ed25519 private key")
    return export_packet(governor, private_key=private_key, **kwargs)


def verify_packet(
    packet: Mapping[str, Any],
    *,
    trusted_public_keys: Optional[Iterable[str]] = None,
    revoked_public_keys: Optional[Iterable[str]] = None,
    require_signature: bool = True,
) -> dict[str, Any]:
    """Verify schema and Ed25519 signature of a blackboard packet."""
    if not isinstance(packet, Mapping):
        raise SyncError("blackboard packet must be a mapping")
    if str(packet.get("schema")) != SYNC_SCHEMA:
        raise SyncError(
            f"packet schema {packet.get('schema')!r} is not {SYNC_SCHEMA!r}"
        )
    result = verify_manifest_signature(
        packet,
        trusted_public_keys=trusted_public_keys,
        revoked_public_keys=revoked_public_keys,
    )
    if require_signature:
        if not result.get("signed"):
            raise SyncError(f"packet signature rejected: {result.get('reason', 'unsigned')}")
        if not result.get("valid"):
            raise SyncError(f"packet signature rejected: {result.get('reason', 'invalid')}")
    elif result.get("signed") and not result.get("valid"):
        raise SyncError(f"packet signature invalid: {result.get('reason', 'invalid')}")
    return dict(result)


def import_packet(
    governor: SQLiteGovernor,
    packet_or_json: Union[Mapping[str, Any], str, bytes, Path],
    *,
    trusted_public_keys: Optional[Iterable[str]] = None,
    revoked_public_keys: Optional[Iterable[str]] = None,
    require_signature: bool = True,
) -> dict[str, Any]:
    """Verify and merge a signed blackboard packet into ``governor``."""
    if isinstance(packet_or_json, Path):
        raw = packet_or_json.read_text(encoding="utf-8")
        packet = packet_from_json(raw)
    elif isinstance(packet_or_json, bytes):
        packet = packet_from_json(packet_or_json.decode("utf-8"))
    elif isinstance(packet_or_json, str):
        packet = packet_from_json(packet_or_json)
    elif isinstance(packet_or_json, Mapping):
        packet = dict(packet_or_json)
    else:
        raise SyncError(
            f"unsupported packet input type {type(packet_or_json).__name__}"
        )
    verification = verify_packet(
        packet,
        trusted_public_keys=trusted_public_keys,
        revoked_public_keys=revoked_public_keys,
        require_signature=require_signature,
    )
    imported = governor.import_snapshot(packet)
    return {
        "imported": imported,
        "verification": verification,
        "packet_id": packet.get("packet_id"),
        "schema": SYNC_SCHEMA,
    }


def packet_to_json(packet: Mapping[str, Any], *, indent: Optional[int] = None) -> str:
    if indent is None:
        return json.dumps(dict(packet), sort_keys=True, separators=(",", ":"))
    return json.dumps(dict(packet), sort_keys=True, indent=int(indent))


def packet_from_json(text: Union[str, bytes]) -> dict[str, Any]:
    try:
        data = json.loads(text)
    except Exception as exc:
        raise SyncError(f"invalid blackboard packet JSON: {exc}") from exc
    if not isinstance(data, Mapping):
        raise SyncError("blackboard packet JSON must decode to an object")
    return dict(data)


def replicate_packet(
    source: SQLiteGovernor,
    target: SQLiteGovernor,
    *,
    private_key: Optional[Union[bytes, str, Path]] = None,
    key_id: Optional[str] = None,
    trusted_public_keys: Optional[Iterable[str]] = None,
    job_id: Optional[str] = None,
) -> dict[str, Any]:
    """Convenience helper: export from ``source`` and import into ``target``."""
    packet = export_packet(
        source,
        private_key=private_key,
        key_id=key_id,
        job_id=job_id,
    )
    return import_packet(
        target,
        packet,
        trusted_public_keys=trusted_public_keys,
        require_signature=private_key is not None,
    )


__all__ = [
    "SYNC_SCHEMA",
    "SyncError",
    "export_packet",
    "export_signed_packet",
    "verify_packet",
    "import_packet",
    "packet_to_json",
    "packet_from_json",
    "replicate_packet",
]
