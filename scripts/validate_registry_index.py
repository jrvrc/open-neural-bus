#!/usr/bin/env python3
"""Validate ``registry/index.json`` (v1.0.0) without network access.

Checks:
- registry schema/version and minimal required keys;
- unique bundle ids/repo ids, pinned full 40-hex revisions, allowed licenses;
- signed Ed25519 manifest block shape (public key/key id) and permission manifest;
- official core entries match the checked-in ``manifest_path`` SHA-256, revision,
  license and bundle id exactly;
- honest external-community count vs the >=3 target (never fabricated).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
ALLOWED_LICENSES = {"Apache-2.0", "MIT", "BSD-2-Clause", "BSD-3-Clause"}
REQUIRED_ENTRY_KEYS = (
    "bundle_id", "name", "hf_repo_id", "revision", "revision_tag",
    "host_model", "license", "schema", "manifest_path", "manifest_sha256",
    "public_key", "permissions", "status", "source", "verified",
)


def validate_index(index_path: str | Path = REPO_ROOT / "registry" / "index.json") -> dict[str, Any]:
    path = Path(index_path)
    errors: list[str] = []
    if not path.is_file():
        return {"pass": False, "errors": [f"index not found: {path}"]}
    index = json.loads(path.read_text(encoding="utf-8"))
    if index.get("schema") != "onb.registry.v1":
        errors.append(f"unexpected schema: {index.get('schema')!r}")
    if index.get("version") != "1.0.0":
        errors.append(f"unexpected version: {index.get('version')!r}")
    policy = index.get("submission_policy") or {}
    if not policy.get("requires_signed_manifest"):
        errors.append("submission_policy.requires_signed_manifest must be true")
    if policy.get("abi_version") != "1.0":
        errors.append("submission_policy.abi_version must be '1.0'")
    license_allow = set(policy.get("license_allowlist") or [])
    if not license_allow or not license_allow.issubset(ALLOWED_LICENSES):
        errors.append("submission_policy.license_allowlist must be a non-empty subset of allowed licenses")

    bundles = list(index.get("bundles") or [])
    seen_ids: set[str] = set()
    seen_repos: set[str] = set()
    core_count = 0
    external_count = 0
    for idx, entry in enumerate(bundles):
        prefix = f"bundles[{idx}]"
        if not isinstance(entry, dict):
            errors.append(f"{prefix}: must be an object")
            continue
        missing = [k for k in REQUIRED_ENTRY_KEYS if k not in entry]
        if missing:
            errors.append(f"{prefix}: missing keys {missing}")
            continue
        bid = str(entry["bundle_id"])
        repo = str(entry["hf_repo_id"])
        if bid in seen_ids:
            errors.append(f"{prefix}: duplicate bundle_id {bid!r}")
        if repo in seen_repos:
            errors.append(f"{prefix}: duplicate hf_repo_id {repo!r}")
        seen_ids.add(bid)
        seen_repos.add(repo)
        rev = str(entry["revision"])
        if len(rev) != 40 or any(c not in "0123456789abcdef" for c in rev):
            errors.append(f"{prefix}: revision must be pinned 40-char lowercase hex")
        sha = str(entry["manifest_sha256"])
        if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
            errors.append(f"{prefix}: manifest_sha256 must be 64-char lowercase hex")
        pub = str(entry["public_key"] or "")
        if len(pub) != 64 or any(c not in "0123456789abcdef" for c in pub):
            errors.append(f"{prefix}: public_key must be 64-char lowercase hex")
        if entry["license"] not in ALLOWED_LICENSES:
            errors.append(f"{prefix}: license {entry['license']!r} not allowed")
        if not isinstance(entry["permissions"], dict):
            errors.append(f"{prefix}: permissions must be an object")
        if entry["schema"] != "onb.cartridge.v1":
            errors.append(f"{prefix}: schema must be onb.cartridge.v1")
        if entry["source"] == "core":
            core_count += 1
            if entry["status"] != "official_core":
                errors.append(f"{prefix}: core bundle must have status official_core")
            if not entry["verified"]:
                errors.append(f"{prefix}: core bundle must be verified")
            manifest_path = Path(entry["manifest_path"])
            if not manifest_path.is_absolute():
                manifest_path = REPO_ROOT / manifest_path
            if not manifest_path.is_file():
                errors.append(f"{prefix}: manifest_path missing: {manifest_path}")
            else:
                actual_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
                if actual_sha != sha:
                    errors.append(
                        f"{prefix}: manifest_sha256 mismatch for {manifest_path} "
                        f"(index={sha}, actual={actual_sha})"
                    )
                # Import cartridge loader lazily; validate manifest shape/pin match.
                try:
                    sys.path.insert(0, str(REPO_ROOT))
                    from onb.cartridge_yaml import load_cartridge_yaml

                    spec = load_cartridge_yaml(manifest_path)
                    if spec.bundle_id != bid:
                        errors.append(f"{prefix}: manifest bundle_id {spec.bundle_id!r} != {bid!r}")
                    if spec.revision != rev:
                        errors.append(f"{prefix}: manifest revision {spec.revision!r} != {rev!r}")
                    if spec.hf_repo_id != repo:
                        errors.append(f"{prefix}: manifest hf_repo_id {spec.hf_repo_id!r} != {repo!r}")
                    sig = spec.signature or {}
                    if sig.get("public_key") != pub:
                        errors.append(f"{prefix}: manifest public_key mismatch")
                    if not sig.get("signature"):
                        errors.append(f"{prefix}: manifest missing Ed25519 signature")
                    if (spec.permissions or {}) != entry["permissions"]:
                        errors.append(f"{prefix}: manifest permissions mismatch")
                except Exception as exc:
                    errors.append(f"{prefix}: manifest validation failed: {exc}")
        elif entry["source"] == "external":
            external_count += 1
        else:
            errors.append(f"{prefix}: source must be core or external")

    counts = index.get("counts") or {}
    if int(counts.get("core_official", -1)) != core_count:
        errors.append(f"counts.core_official {counts.get('core_official')} != actual {core_count}")
    if int(counts.get("external_community", -1)) != external_count:
        errors.append(
            f"counts.external_community {counts.get('external_community')} != actual {external_count}"
        )
    if int(counts.get("total", -1)) != len(bundles):
        errors.append(f"counts.total {counts.get('total')} != actual {len(bundles)}")
    status = index.get("external_community_status") or {}
    target = int(index.get("external_community_target", 3))
    if int(status.get("current", -1)) != external_count:
        errors.append("external_community_status.current does not match actual external count")
    if bool(status.get("met")) != (external_count >= target):
        errors.append("external_community_status.met must honestly reflect current >= target")
    if status.get("met") is False and not status.get("honest_note"):
        errors.append("external_community_status must include honest_note when target unmet")
    if core_count < 5:
        errors.append(f"expected >=5 official core bundles, found {core_count}")
    return {
        "schema": "onb.registry_validation.v1",
        "pass": len(errors) == 0,
        "errors": errors,
        "core_official": core_count,
        "external_community": external_count,
        "external_community_target": target,
        "external_community_target_met": external_count >= target,
        "total": len(bundles),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", nargs="?", default=str(REPO_ROOT / "registry" / "index.json"))
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    report = validate_index(args.index)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(
            f"registry: {'PASS' if report['pass'] else 'FAIL'} | "
            f"core={report.get('core_official')} external={report.get('external_community')} "
            f"target_met={report.get('external_community_target_met')}"
        )
        for err in report.get("errors", []):
            print(f"  - {err}")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
