-- ONB Capability Router: live-mutable bundle registry.
-- Published rows are authoritative: the router never invents an hf_repo_id or
-- install command that is not stored in this SQLite database. Mutating a row or
-- toggling installed_bundles.active changes the next recommendation immediately
-- with zero neural retraining.

PRAGMA foreign_keys = ON;
PRAGMA user_version = 1;

CREATE TABLE IF NOT EXISTS metadata (
    key        TEXT PRIMARY KEY,
    value      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS bundles (
    bundle_id       TEXT PRIMARY KEY,
    hf_repo_id      TEXT UNIQUE,
    host_family     TEXT NOT NULL,
    capability_tags TEXT NOT NULL,
    summary         TEXT NOT NULL DEFAULT '',
    install_cmd     TEXT,
    min_score       REAL NOT NULL DEFAULT 0.5 CHECK (min_score >= 0.0 AND min_score <= 1.0),
    status          TEXT NOT NULL DEFAULT 'published'
                    CHECK (status IN ('published', 'planned', 'deprecated')),
    verified        INTEGER NOT NULL DEFAULT 0 CHECK (verified IN (0, 1)),
    updated_at      TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CHECK (status != 'published' OR (hf_repo_id IS NOT NULL AND length(trim(hf_repo_id)) > 0))
);

CREATE TABLE IF NOT EXISTS installed_bundles (
    bundle_id    TEXT PRIMARY KEY,
    active       INTEGER NOT NULL DEFAULT 1 CHECK (active IN (0, 1)),
    installed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (bundle_id) REFERENCES bundles(bundle_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS gap_events (
    event_id            INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id          TEXT NOT NULL DEFAULT 'default',
    capability          TEXT NOT NULL,
    reason_code         TEXT NOT NULL,
    failure_reason      TEXT,
    bundle_id           TEXT,
    recommended_repo    TEXT,
    suppressed_by_installed INTEGER NOT NULL DEFAULT 0 CHECK (suppressed_by_installed IN (0, 1)),
    created_at          TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

INSERT OR IGNORE INTO metadata(key, value) VALUES
    ('schema_version', '1'),
    ('host_family', 'Qwen2.5-1.5B-Instruct'),
    ('registry_kind', 'onb_capability_registry');

-- Published seed bundles (exact IDs and capability tags).
INSERT OR IGNORE INTO bundles
    (bundle_id, hf_repo_id, host_family, capability_tags, summary, install_cmd, min_score, status, verified)
VALUES
    (
        'cad_copilot',
        'jrvr16f84/onb-cad-copilot-qwen2.5-1.5b-instruct',
        'Qwen2.5-1.5B-Instruct',
        '["EXACT_CAD_GEOMETRY"]',
        'Exact parametric CAD geometry, STEP/STL export, and tolerance verification for Qwen2.5-1.5B-Instruct.',
        'hf download jrvr16f84/onb-cad-copilot-qwen2.5-1.5b-instruct',
        0.5,
        'published',
        1
    ),
    (
        'devops_tools',
        'jrvr16f84/onb-devops-tools-qwen2.5-1.5b-instruct',
        'Qwen2.5-1.5B-Instruct',
        '["UNIT_SYMBOLIC_MATH", "DIAGRAM_CODEGEN", "SHELL_VALIDATION"]',
        'Exact unit/symbolic math, Graphviz diagram generation, and validated shell workflows for Qwen2.5-1.5B-Instruct.',
        'hf download jrvr16f84/onb-devops-tools-qwen2.5-1.5b-instruct',
        0.5,
        'published',
        1
    ),
    (
        'robotics_copilot',
        'jrvr16f84/onb-robotics-copilot-qwen2.5-1.5b-instruct',
        'Qwen2.5-1.5B-Instruct',
        '["ROBOTICS_3D_KINEMATICS"]',
        'Validated 3D robotics kinematics, trajectory planning, and MuJoCo execution for Qwen2.5-1.5B-Instruct.',
        'hf download jrvr16f84/onb-robotics-copilot-qwen2.5-1.5b-instruct',
        0.5,
        'published',
        1
    ),
    (
        'graph2ros_copilot',
        'jrvr16f84/onb-graph2ros-qwen2.5-1.5b-instruct',
        'Qwen2.5-1.5B-Instruct',
        '["ROS2_ROBOT_SPEC"]',
        'Validated ROS 2 robot graph design, patching, and graph2ros artifact compilation for Qwen2.5-1.5B-Instruct.',
        'hf download jrvr16f84/onb-graph2ros-qwen2.5-1.5b-instruct',
        0.5,
        'published',
        1
    );

-- Planned placeholders: no hf_repo_id and no install command until published.
INSERT OR IGNORE INTO bundles
    (bundle_id, hf_repo_id, host_family, capability_tags, summary, install_cmd, min_score, status, verified)
VALUES
    (
        'sql_tabular_planned',
        NULL,
        'Qwen2.5-1.5B-Instruct',
        '["EXACT_SQL_TABULAR"]',
        'Planned exact SQL and tabular analysis bundle; not published yet.',
        NULL,
        0.5,
        'planned',
        0
    ),
    (
        'multimodal_vision_planned',
        NULL,
        'Qwen2.5-1.5B-Instruct',
        '["MULTIMODAL_VISION"]',
        'Planned multimodal vision bundle; not published yet.',
        NULL,
        0.5,
        'planned',
        0
    );
