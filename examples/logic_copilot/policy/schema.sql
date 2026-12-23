-- ONB Logic Copilot: SQLite policy envelope for deterministic Z3 DoS guards.
-- Every solve reads the live policy rows before invoking z3-solver.  Values
-- are clamped to immutable hard ceilings in logic/policy.py.

CREATE TABLE IF NOT EXISTS metadata (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS policies (
    key        TEXT PRIMARY KEY,
    value_json TEXT NOT NULL,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- Atomic/combinator operators enabled for the solver.  Missing/disabled rows
-- cause deterministic policy_rejected responses before Z3 compilation.
CREATE TABLE IF NOT EXISTS allowed_ops (
    op      TEXT PRIMARY KEY,
    enabled INTEGER NOT NULL DEFAULT 1 CHECK (enabled IN (0, 1)),
    note    TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS audit_events (
    event_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    event       TEXT NOT NULL,
    detail_json TEXT NOT NULL DEFAULT '{}',
    created_at  TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

INSERT OR IGNORE INTO metadata(key, value) VALUES
    ('schema_version', '1'),
    ('policy_engine', 'logic_copilot_policy_db'),
    ('logic_fragment', 'QF_LIA'),
    ('host_family', 'Qwen2.5-1.5B-Instruct');
