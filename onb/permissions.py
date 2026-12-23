"""Signed capability permission manifests for ONB cartridges (v0.9.0).

A ``cartridge.yaml`` may declare an explicit capability allowlist and an
Ed25519 signature over the canonical manifest (all top-level fields except
``signature``).  Verification and capability checks are fail-closed by default:
unsigned or tampered manifests are rejected unless an explicit development
``allow_unsigned=True`` flag is passed, and tampered signatures are rejected
even in development mode.

The optional ``cryptography`` extra supplies Ed25519 primitives; it is imported
lazily so core CPU installs and tests stay lightweight.  This module also
contains the key-generation and signing helpers used by the ``onb
permissions-keygen`` / ``onb permissions-sign`` CLI commands.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence, Set

PERMISSION_KEYS = frozenset({
    "sqlite_read",
    "sqlite_write",
    "fs_read",
    "fs_write",
    "shell",
    "network",
    "max_steps",
})
SIGNATURE_KEYS = frozenset({
    "algorithm",
    "public_key",
    "signature",
    "payload_sha256",
    "key_id",
})
DEFAULT_PERMISSIONS: dict[str, Any] = {
    "sqlite_read": False,
    "sqlite_write": False,
    "fs_read": [],
    "fs_write": [],
    "shell": [],
    "network": [],
    "max_steps": 1,
}


class PermissionDenied(RuntimeError):
    """Raised when a signed manifest or capability permission check fails."""


class ManifestSignatureError(PermissionDenied):
    """Raised when a manifest signature is missing, malformed, or invalid."""


def _as_string_list(value: Any, field_name: str) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        items: Sequence[Any] = (value,)
    elif isinstance(value, (list, tuple)):
        items = value
    else:
        raise PermissionDenied(f"permissions.{field_name} must be a list of strings")
    out: list[str] = []
    for idx, item in enumerate(items):
        if not isinstance(item, str) or not item.strip():
            raise PermissionDenied(
                f"permissions.{field_name}[{idx}] must be a non-empty string"
            )
        text = item.strip()
        if text not in out:
            out.append(text)
    return out


def normalize_permissions(raw: Any) -> dict[str, Any]:
    """Validate and normalize a ``permissions`` mapping (strict keys)."""
    if raw is None:
        return dict(DEFAULT_PERMISSIONS)
    if not isinstance(raw, Mapping):
        raise PermissionDenied("permissions must be a mapping")
    unknown = sorted(set(map(str, raw.keys())) - PERMISSION_KEYS)
    if unknown:
        raise PermissionDenied(
            "permissions: unknown key(s): " + ", ".join(unknown)
        )
    for key in ("sqlite_read", "sqlite_write"):
        value = raw.get(key, DEFAULT_PERMISSIONS[key])
        if not isinstance(value, bool):
            raise PermissionDenied(f"permissions.{key} must be a boolean")
    max_steps = raw.get("max_steps", DEFAULT_PERMISSIONS["max_steps"])
    if isinstance(max_steps, bool) or not isinstance(max_steps, int):
        raise PermissionDenied("permissions.max_steps must be an integer")
    if max_steps < 0:
        raise PermissionDenied("permissions.max_steps must be >= 0")
    normalized = {
        "sqlite_read": bool(raw.get("sqlite_read", False)),
        "sqlite_write": bool(raw.get("sqlite_write", False)),
        "fs_read": _as_string_list(raw.get("fs_read"), "fs_read"),
        "fs_write": _as_string_list(raw.get("fs_write"), "fs_write"),
        "shell": _as_string_list(raw.get("shell"), "shell"),
        "network": _as_string_list(raw.get("network"), "network"),
        "max_steps": int(max_steps),
    }
    return normalized


def validate_signature_block(raw: Any) -> Optional[dict[str, Any]]:
    """Validate the shape of a ``signature`` mapping (crypto check is separate)."""
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise PermissionDenied("signature must be a mapping")
    unknown = sorted(set(map(str, raw.keys())) - SIGNATURE_KEYS)
    if unknown:
        raise PermissionDenied("signature: unknown key(s): " + ", ".join(unknown))
    algorithm = str(raw.get("algorithm", "ed25519")).strip().lower()
    if algorithm != "ed25519":
        raise PermissionDenied(f"signature.algorithm must be 'ed25519', got {algorithm!r}")
    for key in ("public_key", "signature", "payload_sha256"):
        value = raw.get(key)
        if not isinstance(value, str) or not value.strip():
            raise PermissionDenied(f"signature.{key} must be a non-empty hex string")
    public_key = str(raw["public_key"]).strip().lower()
    signature = str(raw["signature"]).strip().lower()
    payload_sha = str(raw["payload_sha256"]).strip().lower()
    if len(public_key) != 64:
        raise PermissionDenied("signature.public_key must be 32-byte hex (64 chars)")
    if len(signature) != 128:
        raise PermissionDenied("signature.signature must be 64-byte hex (128 chars)")
    if len(payload_sha) != 64:
        raise PermissionDenied("signature.payload_sha256 must be 64-char hex")
    for name, value in (("public_key", public_key), ("signature", signature), ("payload_sha256", payload_sha)):
        try:
            bytes.fromhex(value)
        except ValueError as exc:
            raise PermissionDenied(f"signature.{name} must be hex") from exc
    out: dict[str, Any] = {
        "algorithm": "ed25519",
        "public_key": public_key,
        "signature": signature,
        "payload_sha256": payload_sha,
    }
    key_id = raw.get("key_id")
    if key_id is not None:
        if not isinstance(key_id, str) or not key_id.strip():
            raise PermissionDenied("signature.key_id must be a non-empty string")
        out["key_id"] = key_id.strip()
    return out


def manifest_payload_bytes(spec_or_dict: Any) -> bytes:
    """Canonical JSON bytes signed by the manifest (excludes ``signature``)."""
    if hasattr(spec_or_dict, "to_dict"):
        data = spec_or_dict.to_dict()
    elif isinstance(spec_or_dict, Mapping):
        data = dict(spec_or_dict)
    else:
        raise TypeError("manifest must be a CartridgeSpec or mapping")
    data = {k: v for k, v in data.items() if k != "signature"}
    return json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")


def payload_sha256(spec_or_dict: Any) -> str:
    return hashlib.sha256(manifest_payload_bytes(spec_or_dict)).hexdigest()


def _require_cryptography():
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import (  # type: ignore
            Ed25519PrivateKey,
            Ed25519PublicKey,
        )
        from cryptography.hazmat.primitives import serialization  # type: ignore
    except Exception as exc:  # pragma: no cover - optional extra guard
        raise PermissionDenied(
            "Ed25519 signature verification requires the optional cryptography "
            "extra: pip install 'open-neural-bus[permissions]'"
        ) from exc
    return Ed25519PrivateKey, Ed25519PublicKey, serialization


def generate_keypair() -> tuple[bytes, str]:
    """Generate an Ed25519 keypair as (PKCS8 private PEM bytes, public hex)."""
    Ed25519PrivateKey, _Ed25519PublicKey, serialization = _require_cryptography()
    private_key = Ed25519PrivateKey.generate()
    private_pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    public_hex = private_key.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    ).hex()
    return private_pem, public_hex


def load_private_key(key: bytes | str | Path) -> Any:
    Ed25519PrivateKey, _Ed25519PublicKey, serialization = _require_cryptography()
    if isinstance(key, Path) or (isinstance(key, str) and "BEGIN" not in key):
        data = Path(key).read_bytes()
    elif isinstance(key, str):
        data = key.encode("utf-8")
    else:
        data = bytes(key)
    return serialization.load_pem_private_key(data, password=None)


def sign_manifest_dict(
    data: Mapping[str, Any],
    private_key: bytes | str | Path,
    *,
    key_id: Optional[str] = None,
) -> dict[str, Any]:
    """Return a copy of ``data`` with a valid Ed25519 ``signature`` block."""
    _Ed25519PrivateKey, _Ed25519PublicKey, serialization = _require_cryptography()
    key_obj = load_private_key(private_key)
    payload = manifest_payload_bytes({k: v for k, v in data.items() if k != "signature"})
    sig = key_obj.sign(payload)
    public_hex = key_obj.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    ).hex()
    out = dict(data)
    block: dict[str, Any] = {
        "algorithm": "ed25519",
        "public_key": public_hex,
        "signature": sig.hex(),
        "payload_sha256": hashlib.sha256(payload).hexdigest(),
    }
    if key_id:
        block["key_id"] = str(key_id)
    out["signature"] = block
    return out


def verify_manifest_signature(
    spec_or_dict: Any,
    *,
    trusted_public_keys: Optional[Iterable[str]] = None,
    revoked_public_keys: Optional[Iterable[str]] = None,
) -> dict[str, Any]:
    """Verify a manifest's Ed25519 signature without mutating it.

    ``revoked_public_keys`` is fail-closed: a revoked key is rejected even when
    the Ed25519 signature itself is cryptographically valid and even when the
    key is also present in ``trusted_public_keys``.
    """
    data = spec_or_dict.to_dict() if hasattr(spec_or_dict, "to_dict") else dict(spec_or_dict)
    block_raw = data.get("signature")
    if not block_raw:
        return {
            "valid": False,
            "signed": False,
            "reason": "manifest is unsigned",
            "public_key": None,
            "payload_sha256": payload_sha256(data),
        }
    try:
        block = validate_signature_block(block_raw)
    except PermissionDenied as exc:
        return {
            "valid": False,
            "signed": True,
            "reason": str(exc),
            "public_key": None,
            "payload_sha256": payload_sha256(data),
        }
    assert block is not None
    payload = manifest_payload_bytes(data)
    digest = hashlib.sha256(payload).hexdigest()
    if digest != block["payload_sha256"]:
        return {
            "valid": False,
            "signed": True,
            "reason": "payload_sha256 mismatch (manifest tampered)",
            "public_key": block["public_key"],
            "payload_sha256": digest,
        }
    if is_key_revoked(
        public_key=block["public_key"],
        key_id=block.get("key_id"),
        revoked_public_keys=revoked_public_keys,
    ):
        return {
            "valid": False,
            "signed": True,
            "reason": "public key is revoked",
            "public_key": block["public_key"],
            "payload_sha256": digest,
            "revoked": True,
        }
    if trusted_public_keys is not None:
        trusted = {str(k).strip().lower() for k in trusted_public_keys if str(k).strip()}
        if trusted and block["public_key"] not in trusted:
            return {
                "valid": False,
                "signed": True,
                "reason": "public key is not in the trusted key set",
                "public_key": block["public_key"],
                "payload_sha256": digest,
            }
    try:
        _Ed25519PrivateKey, Ed25519PublicKey, _serialization = _require_cryptography()
        public_key = Ed25519PublicKey.from_public_bytes(
            bytes.fromhex(block["public_key"])
        )
        public_key.verify(
            bytes.fromhex(block["signature"]),
            payload,
        )
    except PermissionDenied as exc:
        return {
            "valid": False,
            "signed": True,
            "reason": str(exc),
            "public_key": block["public_key"],
            "payload_sha256": digest,
        }
    except Exception as exc:
        return {
            "valid": False,
            "signed": True,
            "reason": f"invalid signature: {exc}",
            "public_key": block["public_key"],
            "payload_sha256": digest,
        }
    return {
        "valid": True,
        "signed": True,
        "reason": "ok",
        "public_key": block["public_key"],
        "key_id": block.get("key_id"),
        "payload_sha256": digest,
    }


def require_valid_manifest(
    spec_or_dict: Any,
    *,
    allow_unsigned: bool = False,
    trusted_public_keys: Optional[Iterable[str]] = None,
    revoked_public_keys: Optional[Iterable[str]] = None,
) -> dict[str, Any]:
    """Fail closed unless the manifest signature is valid (or explicitly dev-unsigned)."""
    result = verify_manifest_signature(
        spec_or_dict,
        trusted_public_keys=trusted_public_keys,
        revoked_public_keys=revoked_public_keys,
    )
    if result["valid"]:
        return result
    if not result.get("signed") and allow_unsigned:
        return {
            **result,
            "valid": True,
            "reason": "unsigned manifest allowed by development override (--allow-unsigned)",
            "allow_unsigned": True,
        }
    if result.get("signed"):
        raise ManifestSignatureError(
            f"manifest signature rejected: {result['reason']}"
        )
    raise ManifestSignatureError(
        "manifest is unsigned; sign it with `onb permissions-sign` or pass "
        "--allow-unsigned for development"
    )


def _normalize_target_path(target: Optional[str], bundle_root: Optional[str | Path]) -> str:
    if target is None:
        return ""
    raw = str(target).replace("\\", "/")
    if raw.startswith("/") and bundle_root is not None:
        try:
            raw = Path(raw).resolve().relative_to(Path(bundle_root).resolve()).as_posix()
        except Exception as exc:
            raise PermissionDenied(
                f"filesystem target escapes the bundle root: {target!r}"
            ) from exc
    parts = [p for p in raw.split("/") if p not in ("", ".")]
    if any(p == ".." for p in parts):
        raise PermissionDenied(f"path traversal denied: {target!r}")
    return "/".join(parts)


def _match_allowlist(target: str, allowlist: Sequence[str]) -> bool:
    if not target:
        return False
    for entry in allowlist:
        raw = str(entry).replace("\\", "/")
        if raw == "*":
            return True
        if raw.endswith("/"):
            if target == raw.rstrip("/") or target.startswith(raw):
                return True
        elif target == raw or target.startswith(raw.rstrip("/") + "/"):
            return True
        elif target.startswith(raw):
            # Prefix match for glob-like entries such as "output*".
            if "*" in raw:
                import fnmatch

                if fnmatch.fnmatch(target, raw):
                    return True
    return False


@dataclass
class PermissionGate:
    """Verified signed-manifest capability arbiter."""

    spec: Any
    allow_unsigned: bool = False
    trusted_public_keys: Optional[Iterable[str]] = None
    revoked_public_keys: Optional[Iterable[str]] = None
    bundle_root: Optional[str | Path] = None

    def __post_init__(self) -> None:
        self.verification = require_valid_manifest(
            self.spec,
            allow_unsigned=self.allow_unsigned,
            trusted_public_keys=self.trusted_public_keys,
            revoked_public_keys=self.revoked_public_keys,
        )
        if hasattr(self.spec, "permissions"):
            self.permissions = normalize_permissions(self.spec.permissions)
        elif isinstance(self.spec, Mapping):
            self.permissions = normalize_permissions(self.spec.get("permissions"))
        else:  # pragma: no cover - defensive
            self.permissions = dict(DEFAULT_PERMISSIONS)

    @property
    def signed(self) -> bool:
        return bool(self.verification.get("signed"))

    def check(
        self,
        operation: str,
        *,
        target: Optional[str] = None,
        step_index: int = 0,
    ) -> dict[str, Any]:
        """Authorize one capability use, raising :class:`PermissionDenied`."""
        op = str(operation).strip().lower()
        perms = self.permissions
        if step_index >= int(perms["max_steps"]):
            raise PermissionDenied(
                f"permissions.max_steps={perms['max_steps']} exceeded at step {step_index}"
            )
        if op == "sqlite_read":
            if not perms["sqlite_read"]:
                raise PermissionDenied("sqlite_read is not permitted")
        elif op == "sqlite_write":
            if not perms["sqlite_write"]:
                raise PermissionDenied("sqlite_write is not permitted")
        elif op in ("fs_read", "fs_write"):
            normalized = _normalize_target_path(target, self.bundle_root)
            if not _match_allowlist(normalized, perms[op]):
                raise PermissionDenied(
                    f"{op} denied for {normalized or '<empty>'!r} "
                    f"(allowlist={perms[op]})"
                )
            target = normalized
        elif op == "shell":
            cmd = str(target or "").strip()
            if not cmd:
                raise PermissionDenied("shell command is empty")
            allowed = False
            for entry in perms["shell"]:
                if entry == "*" or cmd == entry or cmd.startswith(entry + " ") or cmd.startswith(entry):
                    allowed = True
                    break
            if not allowed:
                raise PermissionDenied(
                    f"shell command denied: {cmd!r} (allowlist={perms['shell']})"
                )
        elif op == "network":
            host = str(target or "").strip().lower()
            if "://" in host:
                from urllib.parse import urlparse

                host = urlparse(host).hostname or host
            host = host.split("/", 1)[0].split(":", 1)[0]
            allowed = False
            for entry in perms["network"]:
                item = str(entry).strip().lower()
                if item == "*" or host == item:
                    allowed = True
                    break
                if item.startswith("*.") and host.endswith(item[1:]):
                    allowed = True
                    break
            if not allowed:
                raise PermissionDenied(
                    f"network access denied for {host or '<empty>'!r} "
                    f"(allowlist={perms['network']})"
                )
            target = host
        elif op in ("tool", "writer", "cartridge", "backend"):
            # max_steps already checked; signature and manifest validity are the gate.
            pass
        else:
            raise PermissionDenied(f"unknown permission operation: {operation!r}")
        return {
            "allowed": True,
            "operation": op,
            "target": target,
            "signed": self.signed,
            "reason": self.verification.get("reason", "ok"),
        }


def _parse_key_tokens(raw: Optional[str], env_name: str) -> Optional[list[str]]:
    if not raw:
        env = os.environ.get(env_name)
        if env:
            raw = env
    if not raw:
        return None
    out: list[str] = []
    for part in str(raw).replace(",", " ").split():
        token = part.strip().lower()
        if not token:
            continue
        # Accept hex public keys (or key ids prefixed with key_id:...); keep
        # arbitrary key labels for allowlist/revocation lookups on key_id.
        if token.startswith("file:"):
            path = Path(part.strip()[5:])
            if path.is_file():
                for line in path.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if line and not line.startswith("#"):
                        out.append(line.lower())
            continue
        if token not in out:
            out.append(token)
    return out or None


def parse_trusted_keys(raw: Optional[str]) -> Optional[list[str]]:
    return _parse_key_tokens(raw, "ONB_TRUSTED_PUBLIC_KEYS")


def parse_revoked_keys(raw: Optional[str]) -> Optional[list[str]]:
    return _parse_key_tokens(raw, "ONB_REVOKED_PUBLIC_KEYS")


def _key_identity_list(values: Optional[Iterable[str]]) -> set[str]:
    return {str(v).strip().lower() for v in (values or []) if str(v).strip()}


def is_key_revoked(
    *,
    public_key: Optional[str],
    key_id: Optional[str],
    revoked_public_keys: Optional[Iterable[str]],
) -> bool:
    revoked = _key_identity_list(revoked_public_keys)
    if not revoked:
        return False
    if public_key and str(public_key).strip().lower() in revoked:
        return True
    if key_id and str(key_id).strip().lower() in revoked:
        return True
    if key_id and f"key_id:{str(key_id).strip().lower()}" in revoked:
        return True
    return False
