"""SQLite policy envelope + deterministic DoS guards for the Z3 solver.

Hard ceilings are immutable in Python; the SQLite policy database may only
tighten them for a deployment.  All caps are checked *before* Z3 is imported /
instantiated by the compiler.

Default envelope (frozen for v1):

* ``max_solver_timeout_ms = 500``
* ``max_domain_size = 12`` (num_positions / values per category)
* ``max_categories = 10``
* ``max_entities = 120`` (total ``(category, value)`` variables)
* ``max_clauses = 128``
* ``max_nesting_depth = 2``
* ``allowed_logic = "QF_LIA"`` only (quantifier-free linear integer arithmetic)
"""

from __future__ import annotations

import copy
import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .ast_schema import (
    COMBINATOR_OPS,
    ATOMIC_OPS,
    SCHEMA_MAX_CATEGORIES,
    SCHEMA_MAX_CLAUSES,
    SCHEMA_MAX_CLUE_CHARS,
    SCHEMA_MAX_DOMAIN_SIZE,
    SCHEMA_MAX_NESTING_DEPTH,
    SUPPORTED_OPS,
)

SCHEMA_PATH = Path(__file__).resolve().parent.parent / "policy" / "schema.sql"
DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "policy" / "policy.db"

HARD_LIMITS: Dict[str, Any] = {
    "max_solver_timeout_ms": 500,
    "max_domain_size": SCHEMA_MAX_DOMAIN_SIZE,
    "max_categories": SCHEMA_MAX_CATEGORIES,
    "max_entities": 120,
    "max_clauses": SCHEMA_MAX_CLAUSES,
    "max_nesting_depth": SCHEMA_MAX_NESTING_DEPTH,
    "max_source_clue_chars": SCHEMA_MAX_CLUE_CHARS,
    "max_repair_hops": 2,
    "allowed_logic": "QF_LIA",
    "allow_quantifiers": False,
    "allow_nonlinear": False,
    "allow_unbounded_strings": False,
}

DEFAULT_POLICIES: Dict[str, Any] = {
    "max_solver_timeout_ms": 500,
    "max_domain_size": 12,
    "max_categories": 10,
    "max_entities": 120,
    "max_clauses": 128,
    "max_nesting_depth": 2,
    "max_source_clue_chars": 400,
    "max_repair_hops": 2,
    "allowed_logic": "QF_LIA",
    "allow_quantifiers": False,
    "allow_nonlinear": False,
    "allow_unbounded_strings": False,
}

_INT_POLICY_KEYS = (
    "max_solver_timeout_ms",
    "max_domain_size",
    "max_categories",
    "max_entities",
    "max_clauses",
    "max_nesting_depth",
    "max_source_clue_chars",
    "max_repair_hops",
)
_BOOL_POLICY_KEYS = (
    "allow_quantifiers",
    "allow_nonlinear",
    "allow_unbounded_strings",
)

# Operators that are explicitly outside QF_LIA; rejected with a clear reason
# before any Z3 AST is built.
FORBIDDEN_OPS: Tuple[str, ...] = (
    "forall", "exists", "ForAll", "Exists",
    "mul", "multiply", "square", "pow", "nonlinear", "div", "mod",
    "string_concat", "str_concat", "regex", "contains",
    "array_select", "bv_mul", "real_div",
)


class PolicyError(ValueError):
    """Raised when a SQLite policy row is malformed or exceeds hard limits."""


@dataclass(frozen=True)
class LogicPolicy:
    max_solver_timeout_ms: int
    max_domain_size: int
    max_categories: int
    max_entities: int
    max_clauses: int
    max_nesting_depth: int
    max_source_clue_chars: int
    max_repair_hops: int
    allowed_logic: str
    allow_quantifiers: bool
    allow_nonlinear: bool
    allow_unbounded_strings: bool
    enabled_ops: Tuple[str, ...]
    source_db: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "max_solver_timeout_ms": int(self.max_solver_timeout_ms),
            "max_domain_size": int(self.max_domain_size),
            "max_categories": int(self.max_categories),
            "max_entities": int(self.max_entities),
            "max_clauses": int(self.max_clauses),
            "max_nesting_depth": int(self.max_nesting_depth),
            "max_source_clue_chars": int(self.max_source_clue_chars),
            "max_repair_hops": int(self.max_repair_hops),
            "allowed_logic": str(self.allowed_logic),
            "allow_quantifiers": bool(self.allow_quantifiers),
            "allow_nonlinear": bool(self.allow_nonlinear),
            "allow_unbounded_strings": bool(self.allow_unbounded_strings),
            "enabled_ops": list(self.enabled_ops),
        }


@dataclass(frozen=True)
class PolicyViolation:
    code: str
    message: str
    details: Mapping[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "details": dict(self.details),
        }


def _coerce_policy_value(key: str, value: Any) -> Any:
    if key in _INT_POLICY_KEYS:
        if isinstance(value, bool) or not isinstance(value, int):
            raise PolicyError(f"policy {key!r} must be an integer")
        if value < 0:
            raise PolicyError(f"policy {key!r} must be >= 0")
        if key == "max_solver_timeout_ms" and value < 1:
            raise PolicyError("max_solver_timeout_ms must be >= 1")
        return int(value)
    if key in _BOOL_POLICY_KEYS:
        if not isinstance(value, bool):
            raise PolicyError(f"policy {key!r} must be a boolean")
        return bool(value)
    if key == "allowed_logic":
        text = str(value).strip()
        if text != "QF_LIA":
            raise PolicyError("allowed_logic must remain 'QF_LIA' for v1")
        return text
    raise PolicyError(f"unknown policy key {key!r}")


def init_db(path: str | Path = ":memory:") -> sqlite3.Connection:
    """Open/create the policy DB and idempotently seed defaults + allowed ops."""
    raw = str(path)
    if raw != ":memory:":
        Path(raw).expanduser().parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(raw)
    conn.row_factory = sqlite3.Row
    schema_text = (
        SCHEMA_PATH.read_text(encoding="utf-8")
        if SCHEMA_PATH.is_file()
        else _FALLBACK_SCHEMA
    )
    conn.executescript(schema_text)
    for key, value in DEFAULT_POLICIES.items():
        conn.execute(
            "INSERT OR IGNORE INTO policies(key, value_json) VALUES (?, ?)",
            (key, json.dumps(value)),
        )
    for op in SUPPORTED_OPS:
        conn.execute(
            "INSERT OR IGNORE INTO allowed_ops(op, enabled, note) VALUES (?, 1, ?)",
            (op, "atomic" if op in ATOMIC_OPS else "combinator"),
        )
    conn.commit()
    return conn


_FALLBACK_SCHEMA = """
CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS policies (key TEXT PRIMARY KEY, value_json TEXT NOT NULL, updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS allowed_ops (op TEXT PRIMARY KEY, enabled INTEGER NOT NULL DEFAULT 1 CHECK (enabled IN (0, 1)), note TEXT NOT NULL DEFAULT '');
CREATE TABLE IF NOT EXISTS audit_events (event_id INTEGER PRIMARY KEY AUTOINCREMENT, event TEXT NOT NULL, detail_json TEXT NOT NULL DEFAULT '{}', created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
"""


def connect(path: str | Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    return init_db(path)


def get_policy_value(conn: sqlite3.Connection, key: str, default: Any = None) -> Any:
    row = conn.execute(
        "SELECT value_json FROM policies WHERE key = ?", (str(key),)
    ).fetchone()
    if row is None:
        return copy.deepcopy(DEFAULT_POLICIES.get(key, default))
    try:
        return json.loads(row["value_json"])
    except json.JSONDecodeError as exc:
        raise PolicyError(f"policy {key!r} has invalid JSON: {exc}") from exc


def set_policy(conn: sqlite3.Connection, key: str, value: Any) -> Any:
    key = str(key)
    if key not in DEFAULT_POLICIES:
        raise PolicyError(f"unknown policy key {key!r}")
    coerced = _coerce_policy_value(key, value)
    conn.execute(
        """
        INSERT INTO policies(key, value_json, updated_at)
        VALUES (?, ?, CURRENT_TIMESTAMP)
        ON CONFLICT(key) DO UPDATE SET
            value_json = excluded.value_json,
            updated_at = CURRENT_TIMESTAMP
        """,
        (key, json.dumps(coerced)),
    )
    conn.commit()
    return coerced


def set_op_enabled(conn: sqlite3.Connection, op: str, enabled: bool) -> None:
    if op not in SUPPORTED_OPS:
        raise PolicyError(f"unknown operator {op!r}")
    conn.execute(
        """
        INSERT INTO allowed_ops(op, enabled, note) VALUES (?, ?, 'live policy')
        ON CONFLICT(op) DO UPDATE SET enabled = excluded.enabled
        """,
        (op, 1 if enabled else 0),
    )
    conn.commit()


def _enabled_ops(conn: sqlite3.Connection) -> Tuple[str, ...]:
    rows = conn.execute(
        "SELECT op FROM allowed_ops WHERE enabled = 1 ORDER BY op"
    ).fetchall()
    present = [str(r["op"]) for r in rows]
    if not present:
        return tuple(SUPPORTED_OPS)
    return tuple(op for op in SUPPORTED_OPS if op in set(present))


def effective_policy(conn: Optional[sqlite3.Connection] = None) -> LogicPolicy:
    """Read live SQLite policy values and clamp to immutable hard ceilings.

    The database can only make the solver *more* conservative.  Any attempt to
    raise a cap above :data:`HARD_LIMITS` is clamped; malformed values fail
    closed by falling back to the stricter default.
    """
    owns = conn is None
    if conn is None:
        if DEFAULT_DB_PATH.is_file():
            conn = sqlite3.connect(f"file:{DEFAULT_DB_PATH}?mode=ro", uri=True)
            conn.row_factory = sqlite3.Row
        else:
            conn = init_db(":memory:")
    try:
        values: Dict[str, Any] = {}
        for key, default in DEFAULT_POLICIES.items():
            try:
                raw = get_policy_value(conn, key, default)
                values[key] = _coerce_policy_value(key, raw)
            except PolicyError:
                values[key] = copy.deepcopy(default)
        # Clamp every numeric cap to the immutable hard ceiling, then to 1 for
        # timeout so a DB cannot set a zero/negative timeout by bypassing JSON.
        for key in ("max_domain_size", "max_categories", "max_entities",
                    "max_clauses", "max_nesting_depth", "max_source_clue_chars"):
            values[key] = max(1, min(int(values[key]), int(HARD_LIMITS[key])))
        values["max_solver_timeout_ms"] = max(
            1, min(int(values["max_solver_timeout_ms"]), int(HARD_LIMITS["max_solver_timeout_ms"]))
        )
        # Repair hops may be disabled (0) but never exceed the hard ceiling.
        values["max_repair_hops"] = max(
            0, min(int(values["max_repair_hops"]), int(HARD_LIMITS["max_repair_hops"]))
        )
        # v1 fails closed: quantifiers/nonlinear/unbounded strings are never
        # allowed even if a DB row flips the flag.
        values["allowed_logic"] = "QF_LIA"
        values["allow_quantifiers"] = False
        values["allow_nonlinear"] = False
        values["allow_unbounded_strings"] = False
        return LogicPolicy(
            max_solver_timeout_ms=int(values["max_solver_timeout_ms"]),
            max_domain_size=int(values["max_domain_size"]),
            max_categories=int(values["max_categories"]),
            max_entities=int(values["max_entities"]),
            max_clauses=int(values["max_clauses"]),
            max_nesting_depth=int(values["max_nesting_depth"]),
            max_source_clue_chars=int(values["max_source_clue_chars"]),
            max_repair_hops=int(values["max_repair_hops"]),
            allowed_logic="QF_LIA",
            allow_quantifiers=False,
            allow_nonlinear=False,
            allow_unbounded_strings=False,
            enabled_ops=_enabled_ops(conn),
            source_db=str(DEFAULT_DB_PATH) if owns and DEFAULT_DB_PATH.is_file() else None,
        )
    finally:
        if owns:
            conn.close()


def validate_ast_policy(ast: Mapping[str, Any], policy: LogicPolicy) -> Optional[PolicyViolation]:
    """Check deterministic hard caps on an AST *before* Z3 compilation.

    Returns ``None`` when compliant or a :class:`PolicyViolation`.
    """
    if not isinstance(ast, Mapping):
        return None  # shape validation reports validation_error

    n_pos = ast.get("num_positions")
    if isinstance(n_pos, int) and not isinstance(n_pos, bool):
        if n_pos > policy.max_domain_size:
            return PolicyViolation(
                "domain_too_large",
                f"num_positions={n_pos} exceeds max_domain_size={policy.max_domain_size}",
                {"num_positions": n_pos, "max_domain_size": policy.max_domain_size},
            )

    categories = ast.get("categories")
    if isinstance(categories, list):
        if len(categories) > policy.max_categories:
            return PolicyViolation(
                "too_many_categories",
                f"categories={len(categories)} exceeds max_categories={policy.max_categories}",
                {"categories": len(categories), "max_categories": policy.max_categories},
            )
        entity_count = 0
        for cat in categories:
            if isinstance(cat, Mapping) and isinstance(cat.get("values"), list):
                entity_count += len(cat["values"])
        if entity_count > policy.max_entities:
            return PolicyViolation(
                "too_many_entities",
                f"entities={entity_count} exceeds max_entities={policy.max_entities}",
                {"entities": entity_count, "max_entities": policy.max_entities},
            )

    constraints = ast.get("constraints")
    if isinstance(constraints, list):
        if len(constraints) > policy.max_clauses:
            return PolicyViolation(
                "too_many_clauses",
                f"constraints={len(constraints)} exceeds max_clauses={policy.max_clauses}",
                {"clauses": len(constraints), "max_clauses": policy.max_clauses},
            )
        enabled = set(policy.enabled_ops)
        max_depth = policy.max_nesting_depth
        max_chars = policy.max_source_clue_chars

        def walk(node: Any, depth: int) -> Optional[PolicyViolation]:
            if not isinstance(node, Mapping):
                return None
            # Explicitly reject quantification/nonlinear/string extensions even
            # if a caller bypasses the JSON schema.
            for forbidden_key in ("quantifier", "forall", "exists", "ForAll", "Exists",
                                  "nonlinear", "unbounded_string", "string_constraints"):
                if forbidden_key in node:
                    return PolicyViolation(
                        "forbidden_extension",
                        f"forbidden {forbidden_key!r} field; only quantifier-free linear integer arithmetic (QF_LIA) is allowed",
                        {"field": forbidden_key},
                    )
            op = node.get("op")
            if isinstance(op, str):
                if op in FORBIDDEN_OPS or op.lower() in {o.lower() for o in FORBIDDEN_OPS}:
                    return PolicyViolation(
                        "forbidden_operator",
                        f"operator {op!r} is outside QF_LIA and is rejected",
                        {"op": op},
                    )
                if op not in SUPPORTED_OPS:
                    return PolicyViolation(
                        "unsupported_operator",
                        f"operator {op!r} is not in the Phase-1 QF_LIA operator set",
                        {"op": op, "supported": list(SUPPORTED_OPS)},
                    )
                if op not in enabled:
                    return PolicyViolation(
                        "operator_disabled_by_policy",
                        f"operator {op!r} is disabled in the live SQLite policy",
                        {"op": op},
                    )
            clue = node.get("source_clue")
            if isinstance(clue, str) and len(clue) > max_chars:
                return PolicyViolation(
                    "source_clue_too_long",
                    f"source_clue length={len(clue)} exceeds max_source_clue_chars={max_chars}",
                    {"length": len(clue), "max_source_clue_chars": max_chars},
                )
            if op in COMBINATOR_OPS:
                if depth + 1 > max_depth:
                    return PolicyViolation(
                        "nesting_depth_exceeded",
                        f"combinator nesting depth exceeds max_nesting_depth={max_depth}",
                        {"depth": depth + 1, "max_nesting_depth": max_depth},
                    )
                args = node.get("args")
                if isinstance(args, list):
                    for arg in args:
                        violation = walk(arg, depth + 1)
                        if violation is not None:
                            return violation
            return None

        for clause in constraints:
            violation = walk(clause, 0)
            if violation is not None:
                return violation
    return None


def policy_summary(conn: Optional[sqlite3.Connection] = None) -> Dict[str, Any]:
    policy = effective_policy(conn)
    out = policy.to_dict()
    out["hard_limits"] = copy.deepcopy(HARD_LIMITS)
    return out


__all__ = [
    "SCHEMA_PATH",
    "DEFAULT_DB_PATH",
    "HARD_LIMITS",
    "DEFAULT_POLICIES",
    "FORBIDDEN_OPS",
    "PolicyError",
    "LogicPolicy",
    "PolicyViolation",
    "init_db",
    "connect",
    "get_policy_value",
    "set_policy",
    "set_op_enabled",
    "effective_policy",
    "validate_ast_policy",
    "policy_summary",
]
