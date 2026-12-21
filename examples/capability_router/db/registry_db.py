"""Live-mutable SQLite bundle registry for the ONB capability router.

The registry is the single source of truth for bundle recommendations.  A
published row must carry an ``hf_repo_id``; planned placeholders keep
``hf_repo_id`` and ``install_cmd`` NULL so the router can emit a structured
"no published bundle yet" response instead of inventing a URL.  Installing or
toggling a row in ``installed_bundles`` immediately suppresses (or restores)
recommendations without retraining any cartridge.
"""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

SCHEMA_PATH = Path(__file__).with_name("schema.sql")

HOST_FAMILY = "Qwen2.5-1.5B-Instruct"
HF_COLLECTION = "jrvr16f84/open-neural-bus-onb-federated-cartridges"

SEED_BUNDLES: tuple[dict[str, Any], ...] = (
    {
        "bundle_id": "cad_copilot",
        "hf_repo_id": "jrvr16f84/onb-cad-copilot-qwen2.5-1.5b-instruct",
        "host_family": HOST_FAMILY,
        "capability_tags": ["EXACT_CAD_GEOMETRY"],
        "summary": (
            "Exact parametric CAD geometry, STEP/STL export, and tolerance "
            "verification for Qwen2.5-1.5B-Instruct."
        ),
        "install_cmd": "hf download jrvr16f84/onb-cad-copilot-qwen2.5-1.5b-instruct",
        "min_score": 0.5,
        "status": "published",
        "verified": 1,
    },
    {
        "bundle_id": "devops_tools",
        "hf_repo_id": "jrvr16f84/onb-devops-tools-qwen2.5-1.5b-instruct",
        "host_family": HOST_FAMILY,
        "capability_tags": [
            "UNIT_SYMBOLIC_MATH", "DIAGRAM_CODEGEN", "SHELL_VALIDATION",
        ],
        "summary": (
            "Exact unit/symbolic math, Graphviz diagram generation, and "
            "validated shell workflows for Qwen2.5-1.5B-Instruct."
        ),
        "install_cmd": "hf download jrvr16f84/onb-devops-tools-qwen2.5-1.5b-instruct",
        "min_score": 0.5,
        "status": "published",
        "verified": 1,
    },
    {
        "bundle_id": "robotics_copilot",
        "hf_repo_id": "jrvr16f84/onb-robotics-copilot-qwen2.5-1.5b-instruct",
        "host_family": HOST_FAMILY,
        "capability_tags": ["ROBOTICS_3D_KINEMATICS"],
        "summary": (
            "Validated 3D robotics kinematics, trajectory planning, and "
            "MuJoCo execution for Qwen2.5-1.5B-Instruct."
        ),
        "install_cmd": "hf download jrvr16f84/onb-robotics-copilot-qwen2.5-1.5b-instruct",
        "min_score": 0.5,
        "status": "published",
        "verified": 1,
    },
    {
        "bundle_id": "graph2ros_copilot",
        "hf_repo_id": "jrvr16f84/onb-graph2ros-qwen2.5-1.5b-instruct",
        "host_family": HOST_FAMILY,
        "capability_tags": ["ROS2_ROBOT_SPEC"],
        "summary": (
            "Validated ROS 2 robot graph design, patching, and graph2ros "
            "artifact compilation for Qwen2.5-1.5B-Instruct."
        ),
        "install_cmd": "hf download jrvr16f84/onb-graph2ros-qwen2.5-1.5b-instruct",
        "min_score": 0.5,
        "status": "published",
        "verified": 1,
    },
    {
        "bundle_id": "sql_tabular_planned",
        "hf_repo_id": None,
        "host_family": HOST_FAMILY,
        "capability_tags": ["EXACT_SQL_TABULAR"],
        "summary": "Planned exact SQL and tabular analysis bundle; not published yet.",
        "install_cmd": None,
        "min_score": 0.5,
        "status": "planned",
        "verified": 0,
    },
    {
        "bundle_id": "multimodal_vision_planned",
        "hf_repo_id": None,
        "host_family": HOST_FAMILY,
        "capability_tags": ["MULTIMODAL_VISION"],
        "summary": "Planned multimodal vision bundle; not published yet.",
        "install_cmd": None,
        "min_score": 0.5,
        "status": "planned",
        "verified": 0,
    },
)

VALID_STATUSES = frozenset({"published", "planned", "deprecated"})
_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")


class RegistryError(ValueError):
    """Raised when a registry operation receives an invalid row or state."""


@dataclass(frozen=True)
class BundleRecord:
    bundle_id: str
    hf_repo_id: Optional[str]
    host_family: str
    capability_tags: tuple[str, ...]
    summary: str
    install_cmd: Optional[str]
    min_score: float
    status: str
    verified: bool
    updated_at: str = ""

    @property
    def install_hint(self) -> Optional[str]:
        return self.install_cmd

    def supports(self, capability: str) -> bool:
        return capability in self.capability_tags

    def to_dict(self) -> dict[str, Any]:
        return {
            "bundle_id": self.bundle_id,
            "hf_repo_id": self.hf_repo_id,
            "host_family": self.host_family,
            "capability_tags": list(self.capability_tags),
            "summary": self.summary,
            "install_cmd": self.install_cmd,
            "min_score": float(self.min_score),
            "status": self.status,
            "verified": bool(self.verified),
            "updated_at": self.updated_at,
        }


def _serialize_tags(tags: Any) -> str:
    if tags is None:
        items: list[str] = []
    elif isinstance(tags, str):
        text = tags.strip()
        if not text:
            items = []
        else:
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                parsed = [p.strip() for p in text.split(",") if p.strip()]
            items = [str(t) for t in parsed] if isinstance(parsed, list) else [text]
    elif isinstance(tags, Mapping):
        items = [str(k) for k, v in tags.items() if v]
    elif isinstance(tags, Iterable):
        items = [str(t) for t in tags if str(t).strip()]
    else:
        raise RegistryError(f"invalid capability_tags: {tags!r}")
    cleaned: list[str] = []
    for item in items:
        tag = item.strip()
        if tag and tag not in cleaned:
            cleaned.append(tag)
    return json.dumps(cleaned, separators=(",", ":"))


def parse_tags(raw: Any) -> tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, (list, tuple)):
        return tuple(str(t).strip() for t in raw if str(t).strip())
    text = str(raw).strip()
    if not text:
        return ()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = [part.strip() for part in text.split(",") if part.strip()]
    if isinstance(parsed, str):
        return (parsed,)
    if isinstance(parsed, list):
        return tuple(str(t).strip() for t in parsed if str(t).strip())
    raise RegistryError(f"invalid capability_tags JSON: {raw!r}")


def init_db(path: str | Path = ":memory:") -> sqlite3.Connection:
    """Open or create the registry database and apply the idempotent schema."""
    if str(path) != ":memory:":
        Path(path).expanduser().parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
    conn.commit()
    return conn


connect = init_db


def _row_to_record(row: sqlite3.Row) -> BundleRecord:
    return BundleRecord(
        bundle_id=str(row["bundle_id"]),
        hf_repo_id=str(row["hf_repo_id"]) if row["hf_repo_id"] is not None else None,
        host_family=str(row["host_family"]),
        capability_tags=parse_tags(row["capability_tags"]),
        summary=str(row["summary"] or ""),
        install_cmd=str(row["install_cmd"]) if row["install_cmd"] is not None else None,
        min_score=float(row["min_score"]),
        status=str(row["status"]),
        verified=bool(row["verified"]),
        updated_at=str(row["updated_at"] or ""),
    )


def _validate_repo_id(repo_id: str) -> str:
    repo = str(repo_id).strip()
    if not repo or not _REPO_RE.match(repo):
        raise RegistryError(f"invalid Hugging Face repo id: {repo_id!r}")
    return repo


def _default_install_cmd(repo_id: str) -> str:
    return f"hf download {repo_id}"


def upsert_bundle(
    conn: sqlite3.Connection,
    bundle_id: str,
    *,
    hf_repo_id: Optional[str] = None,
    host_family: str = HOST_FAMILY,
    capability_tags: Any = (),
    summary: str = "",
    install_cmd: Optional[str] = None,
    min_score: float = 0.5,
    status: str = "published",
    verified: Optional[bool] = None,
) -> BundleRecord:
    """Insert or update one bundle row and commit immediately."""
    bid = str(bundle_id).strip()
    if not bid:
        raise RegistryError("bundle_id is required")
    status_s = str(status).strip().lower()
    if status_s not in VALID_STATUSES:
        raise RegistryError(f"invalid bundle status: {status!r}")
    host = str(host_family or HOST_FAMILY).strip()
    if not host:
        raise RegistryError("host_family is required")
    try:
        score = float(min_score)
    except (TypeError, ValueError) as exc:
        raise RegistryError(f"invalid min_score: {min_score!r}") from exc
    if not (0.0 <= score <= 1.0):
        raise RegistryError("min_score must be in [0, 1]")
    repo = None
    if hf_repo_id is not None and str(hf_repo_id).strip():
        repo = _validate_repo_id(str(hf_repo_id))
    if status_s == "published" and repo is None:
        raise RegistryError("published bundles require a non-empty hf_repo_id")
    install = str(install_cmd).strip() if install_cmd is not None else None
    if install == "":
        install = None
    if status_s == "published" and install is None and repo is not None:
        install = _default_install_cmd(repo)
    if status_s != "published" and repo is None:
        install = None
    verified_flag = (
        int(bool(verified)) if verified is not None
        else int(status_s == "published")
    )
    tags_json = _serialize_tags(capability_tags)
    conn.execute(
        """
        INSERT INTO bundles(
            bundle_id, hf_repo_id, host_family, capability_tags, summary,
            install_cmd, min_score, status, verified, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
        ON CONFLICT(bundle_id) DO UPDATE SET
            hf_repo_id=excluded.hf_repo_id,
            host_family=excluded.host_family,
            capability_tags=excluded.capability_tags,
            summary=excluded.summary,
            install_cmd=excluded.install_cmd,
            min_score=excluded.min_score,
            status=excluded.status,
            verified=excluded.verified,
            updated_at=CURRENT_TIMESTAMP
        """,
        (
            bid, repo, host, tags_json, str(summary or ""), install,
            score, status_s, verified_flag,
        ),
    )
    conn.commit()
    record = get_bundle(conn, bid)
    assert record is not None
    return record


def get_bundle(conn: sqlite3.Connection, bundle_id: str) -> Optional[BundleRecord]:
    row = conn.execute(
        "SELECT * FROM bundles WHERE bundle_id = ?", (str(bundle_id),)
    ).fetchone()
    return _row_to_record(row) if row is not None else None


def get_bundle_by_repo(
    conn: sqlite3.Connection, hf_repo_id: str
) -> Optional[BundleRecord]:
    row = conn.execute(
        "SELECT * FROM bundles WHERE hf_repo_id = ?", (str(hf_repo_id),)
    ).fetchone()
    return _row_to_record(row) if row is not None else None


def list_bundles(
    conn: sqlite3.Connection,
    *,
    host_family: Optional[str] = None,
    status: Optional[str] = None,
    capability: Optional[str] = None,
) -> list[BundleRecord]:
    clauses: list[str] = []
    params: list[Any] = []
    if host_family is not None:
        clauses.append("host_family = ?")
        params.append(str(host_family))
    if status is not None:
        clauses.append("status = ?")
        params.append(str(status))
    sql = "SELECT * FROM bundles"
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    sql += " ORDER BY bundle_id"
    rows = conn.execute(sql, params).fetchall()
    records = [_row_to_record(r) for r in rows]
    if capability is not None:
        records = [r for r in records if capability in r.capability_tags]
    return records


def list_published_bundles(
    conn: sqlite3.Connection, host_family: str = HOST_FAMILY
) -> list[BundleRecord]:
    return list_bundles(conn, host_family=host_family, status="published")


def list_installed(
    conn: sqlite3.Connection, *, active_only: bool = False
) -> list[dict[str, Any]]:
    sql = """
        SELECT i.bundle_id, i.active, i.installed_at,
               b.hf_repo_id, b.host_family, b.capability_tags, b.status
        FROM installed_bundles i
        LEFT JOIN bundles b ON b.bundle_id = i.bundle_id
    """
    if active_only:
        sql += " WHERE i.active = 1"
    sql += " ORDER BY i.bundle_id"
    out: list[dict[str, Any]] = []
    for row in conn.execute(sql).fetchall():
        out.append({
            "bundle_id": str(row["bundle_id"]),
            "active": bool(row["active"]),
            "installed_at": str(row["installed_at"] or ""),
            "hf_repo_id": row["hf_repo_id"],
            "host_family": row["host_family"],
            "capability_tags": list(parse_tags(row["capability_tags"])),
            "status": row["status"],
        })
    return out


def set_installed(
    conn: sqlite3.Connection, bundle_id: str, active: bool = True
) -> dict[str, Any]:
    """Install (or toggle) a bundle row in ``installed_bundles`` immediately."""
    record = get_bundle(conn, bundle_id)
    if record is None:
        raise RegistryError(f"unknown bundle_id: {bundle_id!r}")
    conn.execute(
        """
        INSERT INTO installed_bundles(bundle_id, active, installed_at)
        VALUES (?, ?, CURRENT_TIMESTAMP)
        ON CONFLICT(bundle_id) DO UPDATE SET
            active=excluded.active,
            installed_at=CURRENT_TIMESTAMP
        """,
        (str(bundle_id), int(bool(active))),
    )
    conn.commit()
    return {
        "bundle_id": record.bundle_id,
        "hf_repo_id": record.hf_repo_id,
        "active": bool(active),
        "capability_tags": list(record.capability_tags),
    }


def set_bundle_active(
    conn: sqlite3.Connection, bundle_id: str, active: bool
) -> dict[str, Any]:
    """Toggle ``installed_bundles.active`` for an existing installed row."""
    row = conn.execute(
        "SELECT bundle_id FROM installed_bundles WHERE bundle_id = ?",
        (str(bundle_id),),
    ).fetchone()
    if row is None:
        raise RegistryError(f"bundle is not installed: {bundle_id!r}")
    conn.execute(
        "UPDATE installed_bundles SET active = ? WHERE bundle_id = ?",
        (int(bool(active)), str(bundle_id)),
    )
    conn.commit()
    rec = get_bundle(conn, bundle_id)
    return {
        "bundle_id": str(bundle_id),
        "hf_repo_id": rec.hf_repo_id if rec else None,
        "active": bool(active),
        "capability_tags": list(rec.capability_tags) if rec else [],
    }


install_bundle = set_installed
toggle_installed = set_bundle_active


def uninstall_bundle(conn: sqlite3.Connection, bundle_id: str) -> bool:
    cur = conn.execute(
        "DELETE FROM installed_bundles WHERE bundle_id = ?", (str(bundle_id),)
    )
    conn.commit()
    return cur.rowcount > 0


def is_installed_active(conn: sqlite3.Connection, bundle_id: str) -> bool:
    row = conn.execute(
        "SELECT active FROM installed_bundles WHERE bundle_id = ?",
        (str(bundle_id),),
    ).fetchone()
    return bool(row is not None and int(row["active"]) == 1)


def _active_installed_ids(conn: sqlite3.Connection) -> set[str]:
    rows = conn.execute(
        "SELECT bundle_id FROM installed_bundles WHERE active = 1"
    ).fetchall()
    return {str(r["bundle_id"]) for r in rows}


def mounted_bundle_for_capability(
    conn: sqlite3.Connection,
    capability: str,
    *,
    host_family: str = HOST_FAMILY,
) -> Optional[BundleRecord]:
    """Return the installed active bundle serving a capability, if any."""
    active = _active_installed_ids(conn)
    if not active:
        return None
    for record in list_bundles(conn, host_family=host_family, status="published"):
        if record.bundle_id in active and record.supports(capability):
            return record
    # Fall back to any host-matching row (e.g. a locally installed row whose
    # status was changed live) as long as it is active.
    for record in list_bundles(conn, host_family=host_family):
        if record.bundle_id in active and record.supports(capability):
            return record
    return None


def recommend_bundle(
    conn: sqlite3.Connection,
    capability: str,
    *,
    host_family: str = HOST_FAMILY,
    min_score: Optional[float] = None,
    exclude_installed: bool = True,
) -> Optional[BundleRecord]:
    """Query published, host-matching, non-installed bundles for a capability."""
    active = _active_installed_ids(conn) if exclude_installed else set()
    candidates: list[BundleRecord] = []
    for record in list_bundles(
        conn, host_family=host_family, status="published", capability=capability
    ):
        if not record.hf_repo_id or not record.verified:
            continue
        if record.bundle_id in active:
            continue
        if min_score is not None and record.min_score > float(min_score):
            continue
        candidates.append(record)
    if not candidates:
        return None
    candidates.sort(key=lambda r: (r.min_score, r.bundle_id))
    return candidates[0]


recommend = recommend_bundle


def planned_bundles_for_capability(
    conn: sqlite3.Connection,
    capability: str,
    *,
    host_family: str = HOST_FAMILY,
) -> list[BundleRecord]:
    return [
        r for r in list_bundles(
            conn, host_family=host_family, status="planned", capability=capability
        )
        if r.hf_repo_id is None
    ]


def log_gap_event(
    conn: sqlite3.Connection,
    *,
    session_id: str = "default",
    capability: str,
    reason_code: str,
    failure_reason: Optional[str] = None,
    bundle_id: Optional[str] = None,
    recommended_repo: Optional[str] = None,
    suppressed_by_installed: bool = False,
) -> int:
    cur = conn.execute(
        """
        INSERT INTO gap_events(
            session_id, capability, reason_code, failure_reason, bundle_id,
            recommended_repo, suppressed_by_installed
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            str(session_id), str(capability), str(reason_code),
            failure_reason, bundle_id, recommended_repo,
            int(bool(suppressed_by_installed)),
        ),
    )
    conn.commit()
    return int(cur.lastrowid)


def list_gap_events(
    conn: sqlite3.Connection, *, session_id: Optional[str] = None
) -> list[dict[str, Any]]:
    if session_id is None:
        rows = conn.execute(
            "SELECT * FROM gap_events ORDER BY event_id"
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM gap_events WHERE session_id = ? ORDER BY event_id",
            (str(session_id),),
        ).fetchall()
    return [dict(r) for r in rows]


def export_manifest(conn: sqlite3.Connection) -> dict[str, Any]:
    return {
        "schema": "onb.capability_router.registry_manifest.v1",
        "host_family": HOST_FAMILY,
        "bundles": [r.to_dict() for r in list_bundles(conn)],
        "installed": list_installed(conn),
    }


def load_manifest(source: str | Path | Mapping[str, Any] | Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if isinstance(source, (str, Path)):
        data = json.loads(Path(source).expanduser().read_text(encoding="utf-8"))
    elif isinstance(source, Mapping):
        data = dict(source)
    elif isinstance(source, Sequence):
        data = {"bundles": list(source)}
    else:
        raise RegistryError(f"unsupported manifest source: {type(source).__name__}")
    if "bundles" in data:
        bundles = data.get("bundles") or []
    else:
        bundles = [data]
    if not isinstance(bundles, list):
        raise RegistryError("manifest bundles must be a list")
    return {"bundles": bundles, "installed": data.get("installed", [])}


def sync_from_manifest(
    conn: sqlite3.Connection,
    manifest: str | Path | Mapping[str, Any] | Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Refresh/upsert registry rows from a local JSON manifest."""
    data = load_manifest(manifest)
    upserted: list[str] = []
    for item in data["bundles"]:
        if not isinstance(item, Mapping):
            raise RegistryError("manifest bundle entries must be mappings")
        bundle_id = str(item.get("bundle_id", "")).strip()
        if not bundle_id:
            raise RegistryError("manifest bundle entry missing bundle_id")
        record = upsert_bundle(
            conn,
            bundle_id,
            hf_repo_id=item.get("hf_repo_id"),
            host_family=str(item.get("host_family", HOST_FAMILY)),
            capability_tags=item.get("capability_tags", ()),
            summary=str(item.get("summary", "")),
            install_cmd=item.get("install_cmd"),
            min_score=float(item.get("min_score", 0.5)),
            status=str(item.get("status", "published")),
            verified=item.get("verified"),
        )
        upserted.append(record.bundle_id)
    for item in data.get("installed", []) or []:
        if not isinstance(item, Mapping):
            continue
        bid = str(item.get("bundle_id", "")).strip()
        if bid and get_bundle(conn, bid) is not None:
            set_installed(conn, bid, active=bool(item.get("active", True)))
    return {
        "ok": True,
        "upserted": len(upserted),
        "bundle_ids": sorted(upserted),
    }


def _extract_collection_items(collection: Any) -> list[Any]:
    if isinstance(collection, Mapping):
        items = collection.get("items", [])
    else:
        items = getattr(collection, "items", []) or []
    if isinstance(items, Mapping):
        items = list(items.values())
    return list(items or [])


def _collection_item_fields(item: Any) -> tuple[Optional[str], dict[str, Any], Optional[str]]:
    if isinstance(item, Mapping):
        repo_id = item.get("item_id") or item.get("repo_id") or item.get("id")
        meta = item.get("metadata") or item.get("meta") or {}
        note = item.get("note")
    else:
        repo_id = getattr(item, "item_id", None) or getattr(item, "repo_id", None)
        meta = getattr(item, "metadata", None) or getattr(item, "meta", None) or {}
        note = getattr(item, "note", None)
    meta_dict: dict[str, Any] = dict(meta) if isinstance(meta, Mapping) else {}
    if isinstance(note, str) and note.strip().startswith("{"):
        try:
            parsed = json.loads(note)
            if isinstance(parsed, Mapping):
                meta_dict = {**parsed, **meta_dict}
        except json.JSONDecodeError:
            pass
    return (
        str(repo_id) if repo_id is not None else None,
        meta_dict,
        str(note) if note is not None else None,
    )


def _slug_from_repo(repo_id: str) -> str:
    tail = repo_id.split("/")[-1]
    slug = re.sub(r"^onb-", "", tail)
    slug = re.sub(r"-qwen2\.5-1\.5b-instruct$", "", slug)
    slug = re.sub(r"[^A-Za-z0-9]+", "_", slug).strip("_")
    return slug or "bundle"


def _default_hf_api(*, token: Optional[str] = None) -> Any:
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:  # pragma: no cover - optional dependency guard
        raise RegistryError(
            "huggingface_hub is required for HF Collection sync; "
            "install with `pip install huggingface_hub`"
        ) from exc
    return HfApi(token=token)


def sync_from_hf_collection(
    conn: sqlite3.Connection,
    collection_slug: str = HF_COLLECTION,
    *,
    api: Any = None,
    token: Optional[str] = None,
    host_family: str = HOST_FAMILY,
) -> dict[str, Any]:
    """Refresh/upsert registry rows from HF Collection metadata."""
    client = api if api is not None else _default_hf_api(token=token)
    collection = client.get_collection(collection_slug)
    upserted: list[str] = []
    for item in _extract_collection_items(collection):
        repo_id, meta, _note = _collection_item_fields(item)
        if not repo_id or "/" not in repo_id:
            continue
        existing = get_bundle_by_repo(conn, repo_id)
        if existing is not None:
            updated = upsert_bundle(
                conn,
                existing.bundle_id,
                hf_repo_id=repo_id,
                host_family=str(meta.get("host_family", existing.host_family)),
                capability_tags=meta.get("capability_tags", existing.capability_tags),
                summary=str(meta.get("summary", existing.summary)),
                install_cmd=meta.get("install_cmd", existing.install_cmd),
                min_score=float(meta.get("min_score", existing.min_score)),
                status=str(meta.get("status", "published")),
                verified=bool(meta.get("verified", True)),
            )
            upserted.append(updated.bundle_id)
            continue
        bundle_id = str(meta.get("bundle_id") or _slug_from_repo(repo_id))
        # Unknown collection members without capability metadata are recorded
        # as published but untagged; they cannot be recommended for any tag.
        tags = meta.get("capability_tags", ())
        updated = upsert_bundle(
            conn,
            bundle_id,
            hf_repo_id=repo_id,
            host_family=str(meta.get("host_family", host_family)),
            capability_tags=tags,
            summary=str(meta.get("summary", f"Published ONB bundle {repo_id}.")),
            install_cmd=meta.get("install_cmd"),
            min_score=float(meta.get("min_score", 0.5)),
            status=str(meta.get("status", "published")),
            verified=bool(meta.get("verified", True)),
        )
        upserted.append(updated.bundle_id)
    return {
        "ok": True,
        "collection": collection_slug,
        "upserted": len(upserted),
        "bundle_ids": sorted(set(upserted)),
    }


def sync_from_hf_manifest(
    conn: sqlite3.Connection,
    repo_id: str = HF_COLLECTION,
    *,
    filename: str = "registry_manifest.json",
    repo_type: str = "dataset",
    revision: Optional[str] = None,
    api: Any = None,
    token: Optional[str] = None,
) -> dict[str, Any]:
    """Download a registry manifest JSON from the Hub and upsert it."""
    if api is not None and hasattr(api, "hf_hub_download"):
        path = api.hf_hub_download(
            repo_id=repo_id, filename=filename, repo_type=repo_type,
            revision=revision, token=token,
        )
    else:
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:  # pragma: no cover
            raise RegistryError("huggingface_hub is required for HF manifest sync") from exc
        path = hf_hub_download(
            repo_id=repo_id, filename=filename, repo_type=repo_type,
            revision=revision, token=token,
        )
    result = sync_from_manifest(conn, path)
    result["repo_id"] = repo_id
    result["filename"] = filename
    return result


def registry_summary(conn: sqlite3.Connection) -> dict[str, Any]:
    return {
        "host_family": HOST_FAMILY,
        "total_bundles": len(list_bundles(conn)),
        "published": [r.bundle_id for r in list_bundles(conn, status="published")],
        "planned": [r.bundle_id for r in list_bundles(conn, status="planned")],
        "installed_active": [
            r["bundle_id"] for r in list_installed(conn, active_only=True)
        ],
    }
