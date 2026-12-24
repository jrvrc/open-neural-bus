"""Reusable SQLite Blackboard & Rollback Governor (``onb.blackboard.v1``).

The governor captures the non-destructive retry/rollback state machine used by
symbolic repair loops:

* ``jobs`` — one bounded repair/reasoning job with ``max_hops``;
* ``attempts`` — every proposed patch (duplicate signatures are deduped and
  rejected patches remain auditable);
* ``verified_facts`` — revisioned snapshots of committed facts; a candidate
  that fails the rollback rule never overwrites the last committed revision.

Optional Ed25519 capability manifests gate blackboard mutations/reads.  The
signed JSON replication packet format lives in :mod:`onb.sync`.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

from .permissions import PermissionDenied, verify_manifest_signature

BLACKBOARD_SCHEMA = "onb.blackboard.v1"
TABLES = ("jobs", "attempts", "verified_facts")
DEFAULT_MAX_HOPS = 2


class GovernorError(RuntimeError):
    """Base error for SQLite blackboard governor failures."""


class MaxHopsExceeded(GovernorError):
    """Raised when an attempt exceeds the job's ``max_hops`` ceiling."""


class CapabilityDenied(PermissionDenied):
    """Raised when a signed Ed25519 capability is missing/invalid/unauthorized."""


@dataclass
class GovernorConfig:
    max_hops: int = DEFAULT_MAX_HOPS
    dedup: bool = True
    rollback_on_regress: bool = True
    suspect_filter: Optional[Callable[[Any], bool]] = None


@dataclass(frozen=True)
class AttemptRecord:
    job_id: str
    hop: int
    scope: str
    signature: str
    duplicate: bool
    accepted: bool
    status: str
    attempt_id: Optional[int] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "hop": int(self.hop),
            "scope": self.scope,
            "signature": self.signature,
            "duplicate": bool(self.duplicate),
            "accepted": bool(self.accepted),
            "status": self.status,
            "attempt_id": self.attempt_id,
        }


@dataclass(frozen=True)
class CommitResult:
    job_id: str
    committed: bool
    rolled_back: bool
    revision: int
    facts: Mapping[str, Any] = field(default_factory=dict)
    reason: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "committed": bool(self.committed),
            "rolled_back": bool(self.rolled_back),
            "revision": int(self.revision),
            "facts": dict(self.facts),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class RollbackResult:
    job_id: str
    revision: int
    facts: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "revision": int(self.revision),
            "facts": dict(self.facts),
        }


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open',
    payload_json TEXT NOT NULL DEFAULT '{}',
    max_hops INTEGER NOT NULL DEFAULT 2,
    hops_used INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS attempts (
    attempt_id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL,
    hop INTEGER NOT NULL,
    scope TEXT NOT NULL DEFAULT 'global',
    signature TEXT NOT NULL,
    target_ids_json TEXT NOT NULL DEFAULT '[]',
    patch_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'proposed',
    accepted INTEGER NOT NULL DEFAULT 0 CHECK (accepted IN (0, 1)),
    diagnostic_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    FOREIGN KEY(job_id) REFERENCES jobs(job_id)
);
CREATE INDEX IF NOT EXISTS idx_attempts_job_scope_sig
    ON attempts(job_id, scope, signature);
CREATE TABLE IF NOT EXISTS verified_facts (
    fact_id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL,
    revision INTEGER NOT NULL,
    fact_key TEXT NOT NULL,
    value_json TEXT NOT NULL,
    committed INTEGER NOT NULL DEFAULT 1 CHECK (committed IN (0, 1)),
    created_at TEXT NOT NULL,
    FOREIGN KEY(job_id) REFERENCES jobs(job_id)
);
CREATE INDEX IF NOT EXISTS idx_verified_facts_job_rev
    ON verified_facts(job_id, revision);
"""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_default(value: Any) -> Any:
    if isinstance(value, (set, frozenset, tuple)):
        return list(value)
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return value.to_dict()
    return str(value)


def _to_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=_json_default)


def _from_json(text: Any, default: Any) -> Any:
    if text is None:
        return default
    if isinstance(text, (dict, list, int, float, bool)):
        return text
    try:
        return json.loads(str(text))
    except Exception:
        return default


def canonical_patch_signature(patch: Any) -> str:
    """Deterministic duplicate-patch signature (order-preserving payload)."""
    if isinstance(patch, str):
        return patch
    return _to_json(patch)


def verify_governor_capability(
    capability: Mapping[str, Any],
    *,
    action: Optional[str] = None,
    trusted_public_keys: Optional[Iterable[str]] = None,
    revoked_public_keys: Optional[Iterable[str]] = None,
) -> dict[str, Any]:
    """Verify a signed Ed25519 blackboard capability manifest.

    A capability payload contains at least ``actions`` (or ``action``) and is
    signed with :func:`onb.permissions.sign_manifest_dict`.  Verification is
    fail-closed and reports ``valid``/``reason``.
    """
    if not isinstance(capability, Mapping):
        return {
            "valid": False,
            "signed": False,
            "reason": "capability must be a mapping",
            "actions": [],
        }
    result = verify_manifest_signature(
        capability,
        trusted_public_keys=trusted_public_keys,
        revoked_public_keys=revoked_public_keys,
    )
    raw_actions = capability.get("actions")
    if raw_actions is None:
        single = capability.get("action")
        raw_actions = [single] if single is not None else []
    if isinstance(raw_actions, str):
        raw_actions = [raw_actions]
    actions = [str(a) for a in (raw_actions or []) if str(a).strip()]
    out = dict(result)
    out["actions"] = actions
    if not actions:
        out["valid"] = False
        out["reason"] = "capability declares no actions"
        return out
    if result.get("valid") and action is not None:
        required = str(action)
        allowed = (
            required in actions
            or "*" in actions
            or ("blackboard" in actions and required.startswith("blackboard."))
        )
        if not allowed:
            out["valid"] = False
            out["reason"] = f"capability does not allow action {required!r}"
    return out


class SQLiteGovernor:
    """SQLite-backed jobs/attempts/verified_facts governor (``onb.blackboard.v1``)."""

    schema = BLACKBOARD_SCHEMA

    def __init__(
        self,
        path: str | Path = ":memory:",
        *,
        config: Optional[GovernorConfig] = None,
        max_hops: Optional[int] = None,
        dedup: Optional[bool] = None,
        rollback_on_regress: Optional[bool] = None,
        suspect_filter: Optional[Callable[[Any], bool]] = None,
        capability: Optional[Mapping[str, Any]] = None,
        require_capability: bool = False,
        trusted_public_keys: Optional[Iterable[str]] = None,
        revoked_public_keys: Optional[Iterable[str]] = None,
        connection: Optional[sqlite3.Connection] = None,
    ) -> None:
        cfg = config or GovernorConfig()
        effective_max = int(cfg.max_hops if max_hops is None else max_hops)
        if effective_max < 0:
            raise GovernorError("max_hops must be >= 0")
        self.config = GovernorConfig(
            max_hops=effective_max,
            dedup=bool(cfg.dedup if dedup is None else dedup),
            rollback_on_regress=bool(
                cfg.rollback_on_regress
                if rollback_on_regress is None
                else rollback_on_regress
            ),
            suspect_filter=(
                cfg.suspect_filter if suspect_filter is None else suspect_filter
            ),
        )
        self.path = str(path)
        self._owns_connection = connection is None
        if connection is not None:
            self._conn = connection
        else:
            if self.path != ":memory:":
                Path(self.path).expanduser().parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(self.path)
        self._conn.row_factory = sqlite3.Row
        self._capability: Optional[dict[str, Any]] = None
        self._capability_actions: list[str] = []
        self._require_capability = bool(require_capability)
        self._job_suspect_filters: dict[str, Optional[Callable[[Any], bool]]] = {}
        if capability is not None:
            check = verify_governor_capability(
                capability,
                trusted_public_keys=trusted_public_keys,
                revoked_public_keys=revoked_public_keys,
            )
            if not check.get("valid"):
                raise CapabilityDenied(
                    f"blackboard capability rejected: {check.get('reason')}"
                )
            self._capability = dict(capability)
            self._capability_actions = list(check.get("actions") or [])
        elif self._require_capability:
            raise CapabilityDenied(
                "SQLiteGovernor requires a signed Ed25519 capability manifest"
            )
        self._conn.executescript(_SCHEMA_SQL)
        self._conn.commit()

    # ------------------------------------------------------------ capability
    @property
    def capability_verified(self) -> bool:
        return bool(self._capability is not None)

    @property
    def capability_actions(self) -> tuple[str, ...]:
        return tuple(self._capability_actions)

    def _require_action(self, action: str) -> None:
        if self._capability is None:
            if self._require_capability:
                raise CapabilityDenied(
                    "SQLiteGovernor requires a signed Ed25519 capability manifest"
                )
            return
        required = str(action)
        allowed = (
            required in self._capability_actions
            or "*" in self._capability_actions
            or (
                "blackboard" in self._capability_actions
                and required.startswith("blackboard.")
            )
        )
        if not allowed:
            raise CapabilityDenied(
                f"blackboard capability does not allow action {required!r}"
            )

    # --------------------------------------------------------------- helpers
    @property
    def connection(self) -> sqlite3.Connection:
        return self._conn

    def table_names(self) -> tuple[str, ...]:
        rows = self._conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        ).fetchall()
        names = {str(r[0]) for r in rows}
        return tuple(t for t in TABLES if t in names)

    def _job_row(self, job_id: str) -> sqlite3.Row:
        row = self._conn.execute(
            "SELECT * FROM jobs WHERE job_id = ?", (str(job_id),)
        ).fetchone()
        if row is None:
            raise GovernorError(f"unknown blackboard job {job_id!r}")
        return row

    @staticmethod
    def _decode_job(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "job_id": str(row["job_id"]),
            "kind": str(row["kind"]),
            "status": str(row["status"]),
            "payload": _from_json(row["payload_json"], {}),
            "max_hops": int(row["max_hops"]),
            "hops_used": int(row["hops_used"]),
            "created_at": str(row["created_at"]),
            "updated_at": str(row["updated_at"]),
        }

    # ----------------------------------------------------------------- jobs
    def begin_job(
        self,
        job_id: str,
        *,
        kind: str = "job",
        payload: Optional[Mapping[str, Any]] = None,
        max_hops: Optional[int] = None,
        suspect_filter: Optional[Callable[[Any], bool]] = None,
    ) -> dict[str, Any]:
        self._require_action("blackboard.write")
        jid = str(job_id)
        existing = self._conn.execute(
            "SELECT job_id FROM jobs WHERE job_id = ?", (jid,)
        ).fetchone()
        if existing is not None:
            raise GovernorError(f"blackboard job {jid!r} already exists")
        effective_max = int(
            self.config.max_hops if max_hops is None else max_hops
        )
        if effective_max < 0:
            raise GovernorError("max_hops must be >= 0")
        now = _utc_now()
        self._conn.execute(
            """
            INSERT INTO jobs(job_id, kind, status, payload_json, max_hops, hops_used,
                             created_at, updated_at)
            VALUES (?, ?, 'open', ?, ?, 0, ?, ?)
            """,
            (jid, str(kind), _to_json(dict(payload or {})), effective_max, now, now),
        )
        self._conn.commit()
        self._job_suspect_filters[jid] = (
            suspect_filter if suspect_filter is not None else self.config.suspect_filter
        )
        return self.get_job(jid)

    def get_job(self, job_id: str) -> dict[str, Any]:
        row = self._job_row(job_id)
        return self._decode_job(row)

    def list_jobs(self) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM jobs ORDER BY created_at, job_id"
        ).fetchall()
        return [self._decode_job(r) for r in rows]

    def finish_job(self, job_id: str, *, status: str = "done") -> dict[str, Any]:
        self._require_action("blackboard.write")
        self._job_row(job_id)
        self._conn.execute(
            "UPDATE jobs SET status = ?, updated_at = ? WHERE job_id = ?",
            (str(status), _utc_now(), str(job_id)),
        )
        self._conn.commit()
        return self.get_job(job_id)

    # ------------------------------------------------------------- attempts
    def was_attempted(
        self,
        job_id: str,
        signature: str,
        *,
        scope: str = "global",
    ) -> bool:
        self._job_row(job_id)
        row = self._conn.execute(
            "SELECT 1 FROM attempts WHERE job_id = ? AND scope = ? AND signature = ? LIMIT 1",
            (str(job_id), str(scope), str(signature)),
        ).fetchone()
        return row is not None

    def record_attempt(
        self,
        job_id: str,
        *,
        hop: int,
        patch: Any = None,
        signature: Optional[str] = None,
        scope: str = "global",
        status: str = "proposed",
        accepted: bool = False,
        diagnostic: Optional[Mapping[str, Any]] = None,
        target_ids: Sequence[Any] = (),
        dedup: Optional[bool] = None,
    ) -> AttemptRecord:
        self._require_action("blackboard.write")
        row = self._job_row(job_id)
        hop_int = int(hop)
        max_hops = int(row["max_hops"])
        if hop_int < 1:
            raise GovernorError("attempt hop must be >= 1")
        if hop_int > max_hops:
            raise MaxHopsExceeded(
                f"hop {hop_int} exceeds max_hops={max_hops} for job {job_id!r}"
            )
        sig = str(signature) if signature is not None else canonical_patch_signature(patch)
        scope_s = str(scope or "global")
        use_dedup = bool(self.config.dedup if dedup is None else dedup)
        duplicate = self.was_attempted(job_id, sig, scope=scope_s)
        final_status = str(status or "proposed")
        final_accepted = bool(accepted)
        if duplicate and use_dedup:
            final_accepted = False
            if final_status in ("proposed", "applied", "accepted"):
                final_status = "duplicate_rejected"
        now = _utc_now()
        cur = self._conn.execute(
            """
            INSERT INTO attempts(job_id, hop, scope, signature, target_ids_json,
                                 patch_json, status, accepted, diagnostic_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(job_id),
                hop_int,
                scope_s,
                sig,
                _to_json(list(target_ids or ())),
                _to_json(patch if patch is not None else {}),
                final_status,
                1 if final_accepted else 0,
                _to_json(dict(diagnostic or {})),
                now,
            ),
        )
        self._conn.execute(
            """
            UPDATE jobs
               SET hops_used = MAX(hops_used, ?), updated_at = ?
             WHERE job_id = ?
            """,
            (hop_int, now, str(job_id)),
        )
        self._conn.commit()
        return AttemptRecord(
            job_id=str(job_id),
            hop=hop_int,
            scope=scope_s,
            signature=sig,
            duplicate=bool(duplicate and use_dedup),
            accepted=final_accepted,
            status=final_status,
            attempt_id=int(cur.lastrowid) if cur.lastrowid is not None else None,
        )

    def list_attempts(
        self,
        job_id: str,
        *,
        scope: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        self._job_row(job_id)
        sql = "SELECT * FROM attempts WHERE job_id = ?"
        args: list[Any] = [str(job_id)]
        if scope is not None:
            sql += " AND scope = ?"
            args.append(str(scope))
        sql += " ORDER BY attempt_id"
        if limit is not None:
            sql += " LIMIT ?"
            args.append(int(limit))
        rows = self._conn.execute(sql, args).fetchall()
        out = []
        for row in rows:
            out.append({
                "attempt_id": int(row["attempt_id"]),
                "job_id": str(row["job_id"]),
                "hop": int(row["hop"]),
                "scope": str(row["scope"]),
                "signature": str(row["signature"]),
                "target_ids": _from_json(row["target_ids_json"], []),
                "patch": _from_json(row["patch_json"], {}),
                "status": str(row["status"]),
                "accepted": bool(row["accepted"]),
                "diagnostic": _from_json(row["diagnostic_json"], {}),
                "created_at": str(row["created_at"]),
            })
        return out

    # -------------------------------------------------------- suspect filter
    def filter_suspects(
        self,
        target_ids: Sequence[Any],
        predicate: Optional[Callable[[Any], bool]] = None,
        *,
        job_id: Optional[str] = None,
    ) -> list[Any]:
        """Apply the configured/per-job ``suspect_filter`` to candidate ids."""
        pred = predicate
        if pred is None and job_id is not None:
            pred = self._job_suspect_filters.get(str(job_id))
        if pred is None:
            pred = self.config.suspect_filter
        if pred is None:
            return list(target_ids)
        return [item for item in target_ids if bool(pred(item))]

    # -------------------------------------------------------- verified facts
    def _current_facts_internal(self, job_id: str) -> tuple[int, dict[str, Any]]:
        row = self._conn.execute(
            "SELECT MAX(revision) AS rev FROM verified_facts WHERE job_id = ?",
            (str(job_id),),
        ).fetchone()
        rev = int(row["rev"]) if row is not None and row["rev"] is not None else 0
        if rev <= 0:
            return 0, {}
        rows = self._conn.execute(
            """
            SELECT fact_key, value_json FROM verified_facts
             WHERE job_id = ? AND revision = ?
             ORDER BY fact_key
            """,
            (str(job_id), rev),
        ).fetchall()
        facts: dict[str, Any] = {}
        for r in rows:
            key = str(r["fact_key"])
            if key == "__blob__":
                blob = _from_json(r["value_json"], {})
                if isinstance(blob, dict):
                    facts.update(blob)
            else:
                facts[key] = _from_json(r["value_json"], None)
        return rev, facts

    def current_facts(self, job_id: str) -> dict[str, Any]:
        self._require_action("blackboard.read")
        self._job_row(job_id)
        return self._current_facts_internal(job_id)[1]

    def current_revision(self, job_id: str) -> int:
        self._require_action("blackboard.read")
        self._job_row(job_id)
        return self._current_facts_internal(job_id)[0]

    def commit_facts(
        self,
        job_id: str,
        facts: Mapping[str, Any],
        *,
        status: str = "verified",
        validator: Optional[Callable[[Mapping[str, Any], Mapping[str, Any]], bool]] = None,
    ) -> CommitResult:
        """Commit a verified fact snapshot with optional rollback-on-regress rule.

        If ``rollback_on_regress`` is enabled and ``validator(candidate,
        previous)`` returns False, the candidate is rejected, no new revision
        is written, and the previous committed facts remain authoritative.
        """
        self._require_action("blackboard.write")
        self._job_row(job_id)
        candidate = dict(facts or {})
        prev_rev, previous = self._current_facts_internal(job_id)
        if (
            self.config.rollback_on_regress
            and validator is not None
            and prev_rev > 0
        ):
            try:
                ok = bool(validator(candidate, previous))
            except Exception:
                ok = False
            if not ok:
                self._conn.execute(
                    "UPDATE jobs SET status = 'rolled_back', updated_at = ? WHERE job_id = ?",
                    (_utc_now(), str(job_id)),
                )
                self._conn.commit()
                return CommitResult(
                    job_id=str(job_id),
                    committed=False,
                    rolled_back=True,
                    revision=prev_rev,
                    facts=previous,
                    reason="rollback_on_regress",
                )
        next_rev = prev_rev + 1
        now = _utc_now()
        if candidate:
            rows = [
                (str(job_id), next_rev, str(k), _to_json(v), 1, now)
                for k, v in sorted(candidate.items(), key=lambda kv: str(kv[0]))
            ]
        else:
            rows = [(str(job_id), next_rev, "__blob__", "{}", 1, now)]
        self._conn.executemany(
            """
            INSERT INTO verified_facts(job_id, revision, fact_key, value_json,
                                       committed, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        self._conn.execute(
            "UPDATE jobs SET status = ?, updated_at = ? WHERE job_id = ?",
            (str(status), now, str(job_id)),
        )
        self._conn.commit()
        return CommitResult(
            job_id=str(job_id),
            committed=True,
            rolled_back=False,
            revision=next_rev,
            facts=candidate,
            reason=None,
        )

    def rollback(self, job_id: str) -> RollbackResult:
        """Non-destructively restore/inspect the last committed facts."""
        self._require_action("blackboard.write")
        self._job_row(job_id)
        rev, facts = self._current_facts_internal(job_id)
        self._conn.execute(
            "UPDATE jobs SET status = 'rolled_back', updated_at = ? WHERE job_id = ?",
            (_utc_now(), str(job_id)),
        )
        self._conn.commit()
        return RollbackResult(job_id=str(job_id), revision=rev, facts=facts)

    def verified_fact_revisions(self, job_id: str) -> list[dict[str, Any]]:
        self._require_action("blackboard.read")
        self._job_row(job_id)
        rows = self._conn.execute(
            """
            SELECT revision, fact_key, value_json, committed, created_at
              FROM verified_facts WHERE job_id = ?
             ORDER BY revision, fact_key
            """,
            (str(job_id),),
        ).fetchall()
        return [
            {
                "revision": int(r["revision"]),
                "key": str(r["fact_key"]),
                "value": _from_json(r["value_json"], None),
                "committed": bool(r["committed"]),
                "created_at": str(r["created_at"]),
            }
            for r in rows
        ]

    # --------------------------------------------------------------- sync API
    def snapshot(self, job_id: Optional[str] = None) -> dict[str, Any]:
        """Return a JSON-serializable snapshot for :mod:`onb.sync` packets."""
        self._require_action("blackboard.read")
        if job_id is None:
            jobs = self.list_jobs()
            job_ids = [j["job_id"] for j in jobs]
        else:
            jobs = [self.get_job(job_id)]
            job_ids = [str(job_id)]
        attempts: list[dict[str, Any]] = []
        facts: list[dict[str, Any]] = []
        for jid in job_ids:
            attempts.extend(self.list_attempts(jid))
            for row in self.verified_fact_revisions(jid):
                facts.append({"job_id": jid, **row})
        # Strip local-only ids so packets are portable across governors.
        portable_attempts = [
            {k: v for k, v in row.items() if k != "attempt_id"}
            for row in attempts
        ]
        return {
            "schema": BLACKBOARD_SCHEMA,
            "jobs": jobs,
            "attempts": portable_attempts,
            "verified_facts": facts,
        }

    def import_snapshot(self, state: Mapping[str, Any]) -> dict[str, int]:
        """Merge a remote blackboard snapshot idempotently and non-destructively."""
        self._require_action("blackboard.write")
        jobs = list(state.get("jobs") or [])
        attempts = list(state.get("attempts") or [])
        facts = list(state.get("verified_facts") or [])
        counts = {"jobs": 0, "attempts": 0, "verified_facts": 0}
        now = _utc_now()
        for row in jobs:
            if not isinstance(row, Mapping) or not row.get("job_id"):
                continue
            jid = str(row["job_id"])
            exists = self._conn.execute(
                "SELECT 1 FROM jobs WHERE job_id = ?", (jid,)
            ).fetchone()
            if exists is not None:
                continue
            self._conn.execute(
                """
                INSERT INTO jobs(job_id, kind, status, payload_json, max_hops,
                                 hops_used, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    jid,
                    str(row.get("kind", "job")),
                    str(row.get("status", "open")),
                    _to_json(row.get("payload", {})),
                    int(row.get("max_hops", self.config.max_hops)),
                    int(row.get("hops_used", 0)),
                    str(row.get("created_at") or now),
                    str(row.get("updated_at") or now),
                ),
            )
            counts["jobs"] += 1
        for row in attempts:
            if not isinstance(row, Mapping) or not row.get("job_id"):
                continue
            jid = str(row["job_id"])
            hop = int(row.get("hop", 1))
            scope = str(row.get("scope", "global"))
            sig = str(row.get("signature", ""))
            status = str(row.get("status", "proposed"))
            exists = self._conn.execute(
                """
                SELECT 1 FROM attempts
                 WHERE job_id = ? AND hop = ? AND scope = ? AND signature = ? AND status = ?
                 LIMIT 1
                """,
                (jid, hop, scope, sig, status),
            ).fetchone()
            if exists is not None:
                continue
            if self._conn.execute("SELECT 1 FROM jobs WHERE job_id = ?", (jid,)).fetchone() is None:
                continue
            self._conn.execute(
                """
                INSERT INTO attempts(job_id, hop, scope, signature, target_ids_json,
                                     patch_json, status, accepted, diagnostic_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    jid,
                    hop,
                    scope,
                    sig,
                    _to_json(row.get("target_ids", [])),
                    _to_json(row.get("patch", {})),
                    status,
                    1 if row.get("accepted") else 0,
                    _to_json(row.get("diagnostic", {})),
                    str(row.get("created_at") or now),
                ),
            )
            self._conn.execute(
                "UPDATE jobs SET hops_used = MAX(hops_used, ?) WHERE job_id = ?",
                (hop, jid),
            )
            counts["attempts"] += 1
        for row in facts:
            if not isinstance(row, Mapping) or not row.get("job_id"):
                continue
            jid = str(row["job_id"])
            rev = int(row.get("revision", 0))
            key = str(row.get("key", ""))
            if rev <= 0 or not key:
                continue
            exists = self._conn.execute(
                """
                SELECT 1 FROM verified_facts
                 WHERE job_id = ? AND revision = ? AND fact_key = ?
                 LIMIT 1
                """,
                (jid, rev, key),
            ).fetchone()
            if exists is not None:
                continue
            if self._conn.execute("SELECT 1 FROM jobs WHERE job_id = ?", (jid,)).fetchone() is None:
                continue
            self._conn.execute(
                """
                INSERT INTO verified_facts(job_id, revision, fact_key, value_json,
                                           committed, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    jid,
                    rev,
                    key,
                    _to_json(row.get("value")),
                    1 if row.get("committed", True) else 0,
                    str(row.get("created_at") or now),
                ),
            )
            counts["verified_facts"] += 1
        self._conn.commit()
        return counts

    def close(self) -> None:
        if self._owns_connection:
            try:
                self._conn.close()
            except Exception:
                pass

    def __enter__(self) -> "SQLiteGovernor":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


__all__ = [
    "BLACKBOARD_SCHEMA",
    "TABLES",
    "DEFAULT_MAX_HOPS",
    "GovernorError",
    "MaxHopsExceeded",
    "CapabilityDenied",
    "GovernorConfig",
    "AttemptRecord",
    "CommitResult",
    "RollbackResult",
    "SQLiteGovernor",
    "canonical_patch_signature",
    "verify_governor_capability",
]
