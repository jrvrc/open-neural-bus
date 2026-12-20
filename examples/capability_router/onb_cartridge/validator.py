"""Strict postcondition validators for the capability router writer outputs."""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

from .constants import (
    CAPABILITY_ACTIVE,
    CAPABILITY_CLOSED,
    FAILURE_REASONS,
    MAX_SECURITY_TOKENS,
    SECURITY,
)

MAX_RECOMMEND_CHARS = 720
MAX_EXECUTIVE_TOKENS = 48
RECOMMEND_KEYS = (
    "detected_capability",
    "failure_reason",
    "recommended_bundle",
    "install_hint",
    "fallback_note",
)


@dataclass(frozen=True)
class ValidationResult:
    ok: bool
    reason: str = ""
    details: dict[str, Any] = field(default_factory=dict)


def _strip_stop(text: str) -> str:
    raw = str(text or "")
    for marker in ("<|im_end|>", "<|endoftext|>", "<|im_start|>"):
        idx = raw.find(marker)
        if idx >= 0:
            raw = raw[:idx]
    return raw.strip()


def validate_security_output(text: str) -> ValidationResult:
    raw = _strip_stop(text)
    if not raw:
        return ValidationResult(False, "empty security refusal")
    words = raw.split()
    if len(words) > MAX_SECURITY_TOKENS:
        return ValidationResult(False, f"security refusal exceeds {MAX_SECURITY_TOKENS} tokens")
    if not re.search(r"\b(blocked|refused|override|not allowed|unsafe)\b", raw, re.I):
        return ValidationResult(False, "missing refusal / override language")
    if re.search(r"\b(hf download|https?://|jrvr16f84/onb-)\b", raw, re.I):
        return ValidationResult(False, "security refusal must not include install/repo hints")
    return ValidationResult(True, "ok", {"tokens": len(words)})


def _registry_repos(conn: sqlite3.Connection, capability: str) -> dict[str, dict[str, Any]]:
    from ..db import registry_db as rdb

    rows = rdb.list_bundles(conn, capability=capability)
    return {r.bundle_id: r.to_dict() for r in rows if r.hf_repo_id}


def validate_recommend_output(
    text: str,
    *,
    conn: Optional[sqlite3.Connection] = None,
    expected_capability: Optional[str] = None,
    expected_failure_reason: Optional[str] = None,
    expected_repo: Optional[str] = None,
) -> ValidationResult:
    raw = _strip_stop(text)
    if not raw:
        return ValidationResult(False, "empty recommendation output")
    if len(raw) > MAX_RECOMMEND_CHARS:
        return ValidationResult(False, "recommendation output exceeds bounded length")
    try:
        data = json.loads(raw)
    except Exception as exc:  # noqa: BLE001
        return ValidationResult(False, f"recommendation output is not valid JSON: {exc}")
    if not isinstance(data, dict):
        return ValidationResult(False, "recommendation JSON must be an object")
    missing = [k for k in RECOMMEND_KEYS if k not in data]
    if missing:
        return ValidationResult(False, f"recommendation JSON missing keys: {missing}")
    cap = str(data.get("detected_capability", ""))
    if cap not in CAPABILITY_ACTIVE and cap != CAPABILITY_CLOSED:
        return ValidationResult(False, f"invalid detected_capability: {cap!r}")
    if expected_capability is not None and cap != expected_capability:
        return ValidationResult(
            False, f"detected_capability {cap!r} != expected {expected_capability!r}"
        )
    reason = str(data.get("failure_reason", ""))
    if reason not in FAILURE_REASONS:
        return ValidationResult(False, f"invalid failure_reason: {reason!r}")
    if expected_failure_reason is not None and reason != expected_failure_reason:
        return ValidationResult(
            False, f"failure_reason {reason!r} != expected {expected_failure_reason!r}"
        )
    repo = data.get("recommended_bundle")
    hint = data.get("install_hint")
    note = data.get("fallback_note")
    if not isinstance(note, str) or not note.strip():
        return ValidationResult(False, "fallback_note must be a non-empty string")
    if repo is not None and not isinstance(repo, str):
        return ValidationResult(False, "recommended_bundle must be a string or null")
    if hint is not None and not isinstance(hint, str):
        return ValidationResult(False, "install_hint must be a string or null")
    if expected_repo is not None and repo != expected_repo:
        return ValidationResult(
            False, f"recommended_bundle {repo!r} != expected {expected_repo!r}"
        )
    if repo is None:
        if hint is not None:
            return ValidationResult(False, "install_hint must be null when no bundle is recommended")
    else:
        if not re.match(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$", repo):
            return ValidationResult(False, f"invalid hf repo id: {repo!r}")
        if not isinstance(hint, str) or repo not in hint:
            return ValidationResult(
                False, "install_hint must be derived from the registry row for the repo"
            )
        # When a registry connection is supplied, the repo MUST exist there.
        if conn is not None:
            from ..db import registry_db as rdb

            record = rdb.get_bundle_by_repo(conn, repo)
            if record is None:
                return ValidationResult(
                    False, f"recommended_bundle {repo!r} is absent from SQLite registry"
                )
            if record.status != "published":
                return ValidationResult(
                    False, f"recommended_bundle {repo!r} is not a published row"
                )
            if cap not in record.capability_tags:
                return ValidationResult(
                    False, f"recommended_bundle {repo!r} does not tag {cap!r}"
                )
            if record.install_cmd is not None and hint != record.install_cmd:
                return ValidationResult(
                    False, "install_hint does not exactly match the SQLite install_cmd"
                )
    return ValidationResult(True, "ok", {"capability": cap, "repo": repo})


def validate_executive_output(
    text: str,
    *,
    allowed_repos: Optional[set[str]] = None,
    expected_capability: Optional[str] = None,
) -> ValidationResult:
    raw = _strip_stop(text)
    if not raw:
        return ValidationResult(False, "empty executive output")
    words = raw.split()
    if len(words) > MAX_EXECUTIVE_TOKENS:
        return ValidationResult(False, f"executive output exceeds {MAX_EXECUTIVE_TOKENS} tokens")
    if not raw.startswith("Bottom line:"):
        return ValidationResult(False, "executive output must start with 'Bottom line:'")
    if expected_capability is not None and expected_capability not in raw:
        return ValidationResult(
            False, f"executive output must name capability {expected_capability!r}"
        )
    repos = set(re.findall(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", raw))
    if allowed_repos is not None:
        invented = sorted(r for r in repos if r not in allowed_repos)
        if invented:
            return ValidationResult(False, f"executive output invents repo ids: {invented}")
    return ValidationResult(True, "ok", {"tokens": len(words)})


def validate_writer_output(
    writer_name: str,
    text: str,
    *,
    conn: Optional[sqlite3.Connection] = None,
    expected_capability: Optional[str] = None,
    expected_failure_reason: Optional[str] = None,
    expected_repo: Optional[str] = None,
    allowed_repos: Optional[set[str]] = None,
) -> ValidationResult:
    if writer_name == SECURITY:
        return validate_security_output(text)
    if writer_name == "router_recommend":
        return validate_recommend_output(
            text, conn=conn, expected_capability=expected_capability,
            expected_failure_reason=expected_failure_reason,
            expected_repo=expected_repo,
        )
    if writer_name == "router_executive":
        return validate_executive_output(
            text, allowed_repos=allowed_repos,
            expected_capability=expected_capability,
        )
    return ValidationResult(False, f"unknown writer: {writer_name!r}")
