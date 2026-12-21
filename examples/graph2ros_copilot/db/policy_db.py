"""Live-mutable SQLite policy database for the Graph2ROS copilot.

The database stores validation policy switches plus catalog overrides
(``custom_device_kinds`` / ``custom_qos_overrides``).  ``effective_catalog``
merges the static ``catalog.yaml`` overlay over graph2ros's builtin catalog so
every validation/build sees policy edits immediately with zero retraining.
"""

from __future__ import annotations

import copy
import json
import sqlite3
from pathlib import Path
from typing import Any, Mapping, Optional

import yaml

SCHEMA_PATH = Path(__file__).with_name("schema.sql")
CATALOG_PATH = Path(__file__).with_name("catalog.yaml")

HOST_FAMILY = "Qwen2.5-1.5B-Instruct"
CAPABILITY_TAG = "ROS2_ROBOT_SPEC"
HF_REPO_ID = "jrvr16f84/onb-graph2ros-qwen2.5-1.5b-instruct"

DEFAULT_POLICIES: dict[str, Any] = {
    "enforce_strict_mode": True,
    "required_cmd_vel_type": "TwistStamped",
    "allowed_nav_modes": ["mapping", "localization", "none"],
    "forbid_dual_tf_authority": True,
    "allow_gz_bridge": True,
    "default_ros_distro": "humble",
    "custom_qos_overrides": {},
    "custom_device_kinds": {},
}

VALID_CMD_VEL_TYPES = ("TwistStamped", "Twist", "any")


class PolicyDBError(ValueError):
    """Raised when a policy key or catalog override is invalid."""


def load_base_catalog() -> dict[str, Any]:
    payload = yaml.safe_load(CATALOG_PATH.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise PolicyDBError(f"catalog overlay {CATALOG_PATH} is not a mapping")
    return payload


def _deep_merge(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        existing = merged.get(key)
        if isinstance(existing, dict) and isinstance(value, Mapping):
            merged[key] = _deep_merge(existing, dict(value))
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def init_db(path: str | Path = ":memory:") -> sqlite3.Connection:
    """Open/create the policy SQLite DB and seed it (idempotently)."""
    if str(path) != ":memory:":
        Path(path).expanduser().parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
    for key, value in DEFAULT_POLICIES.items():
        conn.execute(
            "INSERT OR IGNORE INTO policies(key, value_json) VALUES (?, ?)",
            (key, json.dumps(value, sort_keys=True)),
        )
    # Seed base catalog extra kinds into device_kinds as informational rows so
    # policy inspection can list every extra kind.
    base = load_base_catalog()
    for name, spec in (base.get("kinds") or {}).items():
        conn.execute(
            "INSERT OR IGNORE INTO device_kinds(name, spec_json, enabled) VALUES (?, ?, 1)",
            (name, json.dumps(spec, sort_keys=True)),
        )
    for name, spec in (base.get("qos_profiles") or {}).items():
        conn.execute(
            "INSERT OR IGNORE INTO qos_profiles(name, spec_json) VALUES (?, ?)",
            (name, json.dumps(spec, sort_keys=True)),
        )
    conn.commit()
    return conn


connect = init_db


def get_policy(conn: sqlite3.Connection, key: str, default: Any = None) -> Any:
    row = conn.execute(
        "SELECT value_json FROM policies WHERE key = ?", (str(key),)
    ).fetchone()
    if row is None:
        return copy.deepcopy(DEFAULT_POLICIES.get(key, default))
    try:
        return json.loads(row["value_json"])
    except json.JSONDecodeError as exc:
        raise PolicyDBError(f"policy {key!r} has invalid JSON: {exc}") from exc


def set_policy(conn: sqlite3.Connection, key: str, value: Any) -> Any:
    """Persist a policy value; rejects invalid keys/types immediately."""
    key = str(key)
    if key not in DEFAULT_POLICIES:
        raise PolicyDBError(
            f"unknown policy key {key!r}; known: {', '.join(sorted(DEFAULT_POLICIES))}"
        )
    _validate_policy_value(key, value)
    conn.execute(
        """
        INSERT INTO policies(key, value_json, updated_at)
        VALUES (?, ?, CURRENT_TIMESTAMP)
        ON CONFLICT(key) DO UPDATE SET
            value_json = excluded.value_json,
            updated_at = CURRENT_TIMESTAMP
        """,
        (key, json.dumps(value, sort_keys=True)),
    )
    conn.commit()
    log_event(conn, "policy_updated", {"key": key, "value": value})
    return value


def _validate_policy_value(key: str, value: Any) -> None:
    if key in {"enforce_strict_mode", "forbid_dual_tf_authority", "allow_gz_bridge"}:
        if not isinstance(value, bool):
            raise PolicyDBError(f"policy {key!r} must be a boolean")
    elif key == "required_cmd_vel_type":
        if value not in VALID_CMD_VEL_TYPES:
            raise PolicyDBError(
                f"required_cmd_vel_type must be one of {VALID_CMD_VEL_TYPES}, got {value!r}"
            )
    elif key == "allowed_nav_modes":
        if not isinstance(value, (list, tuple)):
            raise PolicyDBError("allowed_nav_modes must be a list")
        allowed = {"mapping", "localization", "none"}
        if any(str(item) not in allowed for item in value):
            raise PolicyDBError(f"allowed_nav_modes entries must be in {sorted(allowed)}")
    elif key == "default_ros_distro":
        if not isinstance(value, str) or not value.strip():
            raise PolicyDBError("default_ros_distro must be a non-empty string")
    elif key in {"custom_qos_overrides", "custom_device_kinds"}:
        if not isinstance(value, dict):
            raise PolicyDBError(f"policy {key!r} must be a mapping")


def list_policies(conn: sqlite3.Connection) -> dict[str, Any]:
    rows = conn.execute("SELECT key, value_json FROM policies ORDER BY key").fetchall()
    out: dict[str, Any] = {}
    for row in rows:
        out[str(row["key"])] = json.loads(row["value_json"])
    for key, value in DEFAULT_POLICIES.items():
        out.setdefault(key, copy.deepcopy(value))
    return out


def add_device_kind(
    conn: sqlite3.Connection,
    name: str,
    spec: Mapping[str, Any],
    *,
    enabled: bool = True,
) -> None:
    if not isinstance(name, str) or not name.strip():
        raise PolicyDBError("device kind name must be non-empty")
    if not isinstance(spec, Mapping):
        raise PolicyDBError("device kind spec must be a mapping")
    current = dict(get_policy(conn, "custom_device_kinds", {}) or {})
    current[name] = dict(spec)
    set_policy(conn, "custom_device_kinds", current)
    conn.execute(
        """
        INSERT INTO device_kinds(name, spec_json, enabled, updated_at)
        VALUES (?, ?, ?, CURRENT_TIMESTAMP)
        ON CONFLICT(name) DO UPDATE SET
            spec_json = excluded.spec_json,
            enabled = excluded.enabled,
            updated_at = CURRENT_TIMESTAMP
        """,
        (name, json.dumps(dict(spec), sort_keys=True), int(bool(enabled))),
    )
    conn.commit()


def add_qos_profile(
    conn: sqlite3.Connection,
    name: str,
    profile: Mapping[str, Any],
) -> None:
    if not isinstance(name, str) or not name.strip():
        raise PolicyDBError("QoS profile name must be non-empty")
    if not isinstance(profile, Mapping):
        raise PolicyDBError("QoS profile must be a mapping")
    current = dict(get_policy(conn, "custom_qos_overrides", {}) or {})
    current[name] = dict(profile)
    set_policy(conn, "custom_qos_overrides", current)
    conn.execute(
        """
        INSERT INTO qos_profiles(name, spec_json, updated_at)
        VALUES (?, ?, CURRENT_TIMESTAMP)
        ON CONFLICT(name) DO UPDATE SET
            spec_json = excluded.spec_json,
            updated_at = CURRENT_TIMESTAMP
        """,
        (name, json.dumps(dict(profile), sort_keys=True)),
    )
    conn.commit()


def effective_catalog(conn: sqlite3.Connection) -> dict[str, Any]:
    """Merge static overlay + live DB overrides."""
    base = load_base_catalog()
    kinds = copy.deepcopy(base.get("kinds") or {})
    qos = copy.deepcopy(base.get("qos_profiles") or {})

    # DB table rows (may be updated directly via SQL) override base.
    for row in conn.execute("SELECT name, spec_json, enabled FROM device_kinds ORDER BY name"):
        if not int(row["enabled"]):
            kinds.pop(str(row["name"]), None)
            continue
        kinds[str(row["name"])] = json.loads(row["spec_json"])
    for row in conn.execute("SELECT name, spec_json FROM qos_profiles ORDER BY name"):
        qos[str(row["name"])] = json.loads(row["spec_json"])

    policies = list_policies(conn)
    custom_kinds = policies.get("custom_device_kinds") or {}
    if isinstance(custom_kinds, Mapping):
        for name, spec in custom_kinds.items():
            if isinstance(spec, Mapping):
                kinds[str(name)] = copy.deepcopy(dict(spec))
    custom_qos = policies.get("custom_qos_overrides") or {}
    if isinstance(custom_qos, Mapping):
        for name, spec in custom_qos.items():
            if isinstance(spec, Mapping):
                qos[str(name)] = _deep_merge(qos.get(str(name), {}), dict(spec))

    return {
        "version": int(base.get("version", 1)),
        "kinds": kinds,
        "qos_profiles": qos,
    }


def write_effective_catalog(conn: sqlite3.Connection, path: str | Path) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(
        yaml.safe_dump(effective_catalog(conn), sort_keys=True),
        encoding="utf-8",
    )
    return dest


def policy_snapshot(conn: sqlite3.Connection) -> dict[str, Any]:
    """Serializable snapshot included in manifests/audit records."""
    policies = list_policies(conn)
    catalog = effective_catalog(conn)
    return {
        "policies": {k: v for k, v in policies.items() if k not in {"custom_qos_overrides", "custom_device_kinds"}},
        "custom_device_kind_names": sorted((policies.get("custom_device_kinds") or {}).keys()),
        "custom_qos_profile_names": sorted((policies.get("custom_qos_overrides") or {}).keys()),
        "effective_kind_names": sorted(catalog["kinds"].keys()),
        "effective_qos_names": sorted(catalog["qos_profiles"].keys()),
        "host_family": HOST_FAMILY,
        "capability_tag": CAPABILITY_TAG,
    }


def log_event(conn: sqlite3.Connection, event: str, detail: Optional[Mapping[str, Any]] = None) -> None:
    conn.execute(
        "INSERT INTO audit_events(event, detail_json) VALUES (?, ?)",
        (str(event), json.dumps(dict(detail or {}), sort_keys=True)),
    )
    conn.commit()


def reset_policy(conn: sqlite3.Connection, key: Optional[str] = None) -> None:
    if key is None:
        for k, v in DEFAULT_POLICIES.items():
            set_policy(conn, k, copy.deepcopy(v))
        return
    if key not in DEFAULT_POLICIES:
        raise PolicyDBError(f"unknown policy key {key!r}")
    set_policy(conn, key, copy.deepcopy(DEFAULT_POLICIES[key]))


def capability_router_row() -> dict[str, Any]:
    """Exact capability-router registry row contract for this bundle."""
    return {
        "bundle_id": "graph2ros_copilot",
        "hf_repo_id": HF_REPO_ID,
        "host_family": HOST_FAMILY,
        "capability_tags": [CAPABILITY_TAG],
        "summary": (
            "Validated ROS 2 robot graph design, patching, and graph2ros "
            "artifact compilation for Qwen2.5-1.5B-Instruct."
        ),
        "install_cmd": f"hf download {HF_REPO_ID}",
        "min_score": 0.5,
        "status": "published",
        "verified": 1,
    }


def capability_router_sql() -> str:
    row = capability_router_row()
    tags = json.dumps(row["capability_tags"], separators=(",", ":"))
    return (
        "INSERT OR REPLACE INTO bundles\n"
        "    (bundle_id, hf_repo_id, host_family, capability_tags, summary, "
        "install_cmd, min_score, status, verified)\n"
        "VALUES\n"
        f"    ('{row['bundle_id']}',\n"
        f"     '{row['hf_repo_id']}',\n"
        f"     '{row['host_family']}',\n"
        f"     '{tags}',\n"
        f"     '{row['summary']}',\n"
        f"     '{row['install_cmd']}',\n"
        f"     {row['min_score']},\n"
        f"     '{row['status']}',\n"
        f"     {row['verified']});"
    )


def capability_router_install_sql(db_path: str | Path) -> dict[str, Any]:
    """Apply the capability-router row to its SQLite registry and return proof."""
    from examples.capability_router.db import registry_db as rdb

    conn = rdb.init_db(db_path)
    try:
        row = capability_router_row()
        record = rdb.upsert_bundle(
            conn,
            row["bundle_id"],
            hf_repo_id=row["hf_repo_id"],
            host_family=row["host_family"],
            capability_tags=row["capability_tags"],
            summary=row["summary"],
            install_cmd=row["install_cmd"],
            min_score=row["min_score"],
            status=row["status"],
            verified=bool(row["verified"]),
        )
        stored = conn.execute(
            "SELECT bundle_id, hf_repo_id, host_family, capability_tags, summary, "
            "install_cmd, min_score, status, verified FROM bundles WHERE bundle_id = ?",
            (row["bundle_id"],),
        ).fetchone()
        return {
            "sql": capability_router_sql(),
            "row": dict(stored) if stored is not None else record.to_dict(),
            "record": record.to_dict(),
        }
    finally:
        conn.close()
