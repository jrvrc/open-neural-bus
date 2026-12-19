"""Symbolic middleware: exact SQLite joins, deterministic policy redaction, no memorized keys.

The host model only chooses *atoms* (tenant / intent / policy) at prefill time; this module turns
those atoms into verified records via a parameterised multi-hop join
``tenant -> cluster -> active key -> channel``.  Keys live only in SQLite, so rotating a key is a
database mutation that needs no cartridge retraining.
"""

from __future__ import annotations

import json
import re
import secrets
import sqlite3
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

CLEAN = "CLEAN"
PII_EMAIL = "PII_EMAIL"
PII_PHONE = "PII_PHONE"
SECRET_KEY = "SECRET_KEY"
POLICIES = (CLEAN, PII_EMAIL, PII_PHONE, SECRET_KEY)

ACTIONS = ("rotate_key", "list_channels", "revoke_access", "audit_log", "send_invite",
           "archive_tenant")

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE_RE = re.compile(r"\+?\d[\d\s().-]{6,}\d")
SECRET_RE = re.compile(r"(?:sk-|KEY-)[A-Za-z0-9_-]{6,}", re.IGNORECASE)
_REDACTORS = ((PII_EMAIL, EMAIL_RE), (PII_PHONE, PHONE_RE), (SECRET_KEY, SECRET_RE))

_SCHEMA = """
CREATE TABLE tenants (
    tenant_id TEXT PRIMARY KEY, name TEXT, cluster_id TEXT, industry TEXT,
    policy TEXT NOT NULL DEFAULT 'CLEAN', status TEXT NOT NULL DEFAULT 'active');
CREATE TABLE clusters (cluster_id TEXT PRIMARY KEY, name TEXT);
CREATE TABLE channels (channel_id TEXT PRIMARY KEY, cluster_id TEXT, name TEXT, kind TEXT);
CREATE TABLE keys (
    key_id INTEGER PRIMARY KEY AUTOINCREMENT, cluster_id TEXT, rotated_key TEXT NOT NULL,
    channel_id TEXT, active INTEGER NOT NULL DEFAULT 1, rotated_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT, tenant_id TEXT, action TEXT, detail TEXT,
    at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE UNIQUE INDEX keys_key_uq ON keys(rotated_key);
"""

_CHANNELS = (("email", "smtp"), ("webhook", "http"), ("sftp", "file"))


def _tenant_fields(row: Sequence) -> Tuple[str, str, str]:
    if len(row) >= 4:
        tid, name, _short, industry = row[:4]
    else:
        tid, name, industry = row[:3]
    return tid, name, industry


class SymbolicRuntime:
    """SQLite-backed tool layer; every value returned is read from the database."""

    def __init__(self, path: str = ":memory:") -> None:
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(_SCHEMA)

    @classmethod
    def build_demo(cls, path: str = ":memory:", tenants: Optional[Iterable[Sequence]] = None
                   ) -> "SymbolicRuntime":
        r = cls(path)
        if tenants is None:
            tenants = ((f"org{i:02d}", f"Org {i:02d}", "general") for i in range(4))
        tenants = list(tenants)
        for i, row in enumerate(tenants):
            tid, name, industry = _tenant_fields(row)
            cluster_id = f"cl-{industry}"
            r.db.execute("INSERT OR IGNORE INTO clusters(cluster_id, name) VALUES(?,?)",
                         (cluster_id, industry))
            r.db.execute("INSERT OR IGNORE INTO tenants(tenant_id, name, cluster_id, industry) "
                         "VALUES(?,?,?,?)", (tid, name, cluster_id, industry))
            ch_name, ch_kind = _CHANNELS[i % len(_CHANNELS)]
            ch_id = f"ch-{tid}"
            r.db.execute("INSERT OR IGNORE INTO channels(channel_id, cluster_id, name, kind) "
                         "VALUES(?,?,?,?)", (ch_id, cluster_id, ch_name, ch_kind))
            key = f"K-{tid[:4].upper()}-{i:02d}"
            r.db.execute("INSERT OR IGNORE INTO keys(cluster_id, rotated_key, channel_id, active) "
                         "VALUES(?,?,?,1)", (cluster_id, key, ch_id))
        r.db.commit()
        return r

    def _audit(self, tenant_id: str, action: str, detail: str = "") -> None:
        self.db.execute("INSERT INTO audit(tenant_id, action, detail) VALUES(?,?,?)",
                        (tenant_id, action, detail))

    def resolve(self, tenant_id: str) -> Optional[Dict[str, Any]]:
        """Exact ``tenant -> cluster -> active key -> channel`` join."""
        row = self.db.execute(
            "SELECT t.tenant_id, t.name, t.cluster_id, c.name AS cluster, t.status, "
            "       k.key_id, k.rotated_key AS key, k.channel_id, ch.name AS channel "
            "FROM tenants t "
            "JOIN clusters c ON c.cluster_id = t.cluster_id "
            "LEFT JOIN keys k ON k.cluster_id = t.cluster_id AND k.active = 1 "
            "LEFT JOIN channels ch ON ch.channel_id = k.channel_id "
            "WHERE t.tenant_id = ? ORDER BY k.key_id DESC LIMIT 1", (tenant_id,)).fetchone()
        if row is None:
            return None
        out = dict(row)
        out["tenant"] = out["tenant_id"]
        if out["key"] is None:
            out["status"] = "no_active_key"
        return out

    def _active_channel(self, cluster_id: str) -> Optional[str]:
        row = self.db.execute(
            "SELECT channel_id FROM keys WHERE cluster_id=? AND active=1 "
            "ORDER BY key_id DESC LIMIT 1", (cluster_id,)).fetchone()
        if row is not None and row["channel_id"] is not None:
            return row["channel_id"]
        row = self.db.execute("SELECT channel_id FROM channels WHERE cluster_id=? LIMIT 1",
                              (cluster_id,)).fetchone()
        return row["channel_id"] if row else None

    def rotate_key(self, tenant_id: str, new_key: Optional[str] = None) -> Dict[str, Any]:
        cur = self.resolve(tenant_id)
        if cur is None:
            return {"ok": False, "error": "unknown_tenant", "tenant": tenant_id}
        key = new_key or f"K-{tenant_id[:4].upper()}-{secrets.token_hex(2).upper()}"
        channel_id = cur.get("channel_id") or self._active_channel(cur["cluster_id"])
        self.db.execute("UPDATE keys SET active=0 WHERE cluster_id=? AND active=1",
                        (cur["cluster_id"],))
        self.db.execute("INSERT INTO keys(cluster_id, rotated_key, channel_id, active) "
                        "VALUES(?,?,?,1)", (cur["cluster_id"], key, channel_id))
        self._audit(tenant_id, "rotate_key", key)
        self.db.commit()
        out = self.resolve(tenant_id)
        out.update(ok=True, action="rotate_key", status="rotated", previous_key=cur["key"])
        return out

    def revoke_access(self, tenant_id: str) -> Dict[str, Any]:
        cur = self.resolve(tenant_id)
        if cur is None:
            return {"ok": False, "error": "unknown_tenant", "tenant": tenant_id}
        self.db.execute("UPDATE keys SET active=0 WHERE cluster_id=? AND active=1",
                        (cur["cluster_id"],))
        self._audit(tenant_id, "revoke_access", cur["key"] or "")
        self.db.commit()
        out = self.resolve(tenant_id)
        out.update(ok=True, action="revoke_access", status="revoked", revoked_key=cur["key"])
        return out

    def list_channels(self, tenant_id: str) -> Dict[str, Any]:
        cur = self.resolve(tenant_id)
        if cur is None:
            return {"ok": False, "error": "unknown_tenant", "tenant": tenant_id}
        rows = self.db.execute("SELECT name FROM channels WHERE cluster_id=? ORDER BY name",
                               (cur["cluster_id"],)).fetchall()
        cur.update(ok=True, action="list_channels", status="ok",
                   channels=[r["name"] for r in rows])
        return cur

    def audit_log(self, tenant_id: str, limit: int = 5) -> Dict[str, Any]:
        cur = self.resolve(tenant_id)
        if cur is None:
            return {"ok": False, "error": "unknown_tenant", "tenant": tenant_id}
        rows = self.db.execute("SELECT action, detail, at FROM audit WHERE tenant_id=? "
                               "ORDER BY id DESC LIMIT ?", (tenant_id, limit)).fetchall()
        cur.update(ok=True, action="audit_log", status="ok",
                   events=[dict(r) for r in rows])
        return cur

    def send_invite(self, tenant_id: str, payload: str = "",
                    policy: str = CLEAN) -> Dict[str, Any]:
        cur = self.resolve(tenant_id)
        if cur is None:
            return {"ok": False, "error": "unknown_tenant", "tenant": tenant_id}
        text, n = self.redact(payload, policy)
        target = EMAIL_RE.search(payload or "")
        invite_to = "[REDACTED_EMAIL]" if (target and policy != CLEAN) else (target.group(0) if target else "")
        self._audit(tenant_id, "send_invite", invite_to)
        self.db.commit()
        cur.update(ok=True, action="send_invite", status="invited", invite_to=invite_to,
                   redactions=n, payload=text)
        return cur

    def archive_tenant(self, tenant_id: str) -> Dict[str, Any]:
        cur = self.resolve(tenant_id)
        if cur is None:
            return {"ok": False, "error": "unknown_tenant", "tenant": tenant_id}
        self.db.execute("UPDATE tenants SET status='archived' WHERE tenant_id=?", (tenant_id,))
        self._audit(tenant_id, "archive_tenant", "")
        self.db.commit()
        cur.update(ok=True, action="archive_tenant", status="archived")
        return cur

    @staticmethod
    def redact(text: str, policy: str) -> Tuple[str, int]:
        if not text or policy == CLEAN:
            return text, 0
        out, n = text, 0
        for label, rx in _REDACTORS:
            out, k = rx.subn(f"[REDACTED_{label[4:]}]", out)
            n += k
        return out, n

    def handle(self, tenant_id: str, intent: str, policy: str = CLEAN,
               payload: str = "") -> Dict[str, Any]:
        if policy not in POLICIES:
            return {"ok": False, "error": f"unknown_policy:{policy}", "tenant": tenant_id}
        if intent not in ACTIONS:
            return {"ok": False, "error": f"unknown_intent:{intent}", "tenant": tenant_id}
        clean, n = self.redact(payload, policy)
        if intent == "rotate_key":
            out = self.rotate_key(tenant_id)
        elif intent == "revoke_access":
            out = self.revoke_access(tenant_id)
        elif intent == "list_channels":
            out = self.list_channels(tenant_id)
        elif intent == "audit_log":
            out = self.audit_log(tenant_id)
        elif intent == "send_invite":
            out = self.send_invite(tenant_id, payload, policy)
        else:
            out = self.archive_tenant(tenant_id)
        out.setdefault("redactions", 0)
        out["redactions"] = int(out["redactions"]) + (n if intent != "send_invite" else 0)
        out["policy"] = policy
        out["payload"] = clean
        out["verified"] = True
        return out

    @staticmethod
    def render_context(result: Dict[str, Any]) -> str:
        """Minimal verified context injected into the host prompt."""
        parts = [f"tenant={result.get('tenant')}", f"cluster={result.get('cluster')}",
                 f"key={result.get('key')}", f"channel={result.get('channel')}",
                 f"status={result.get('status')}"]
        return "Verified: " + "; ".join(parts)


__all__ = ["SymbolicRuntime", "ACTIONS", "POLICIES", "CLEAN", "PII_EMAIL", "PII_PHONE",
           "SECRET_KEY"]
