-- Teacher-compiled parametric CAD catalog (Phase 1).
-- Values are millimetres unless a unit is stored explicitly.

PRAGMA foreign_keys = ON;
PRAGMA user_version = 1;

CREATE TABLE IF NOT EXISTS metadata (
    key        TEXT PRIMARY KEY,
    value      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS cad_parts (
    part_id         TEXT PRIMARY KEY,
    family          TEXT NOT NULL UNIQUE,
    display_name    TEXT NOT NULL,
    description     TEXT NOT NULL,
    defaults_json   TEXT NOT NULL,
    param_spec_json TEXT NOT NULL,
    audited         INTEGER NOT NULL DEFAULT 1 CHECK (audited IN (0, 1)),
    version         TEXT NOT NULL DEFAULT '1.0.0',
    created_at      TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS fastener_standards (
    fastener_size       TEXT PRIMARY KEY,
    nominal_d_mm        REAL NOT NULL CHECK (nominal_d_mm > 0),
    clearance_hole_d_mm REAL NOT NULL CHECK (clearance_hole_d_mm > nominal_d_mm),
    head_clearance_d_mm REAL NOT NULL CHECK (head_clearance_d_mm > 0),
    head_height_mm      REAL NOT NULL CHECK (head_height_mm > 0)
);

CREATE TABLE IF NOT EXISTS design_rules (
    rule_key    TEXT PRIMARY KEY,
    value       REAL NOT NULL CHECK (value > 0),
    unit        TEXT NOT NULL,
    description TEXT NOT NULL
);

INSERT OR IGNORE INTO metadata(key, value) VALUES
    ('schema_version', '1'),
    ('units', 'mm'),
    ('teacher_compiled', '1');

INSERT OR IGNORE INTO cad_parts
    (part_id, family, display_name, description, defaults_json, param_spec_json, audited, version)
VALUES
    (
        'l_bracket',
        'l_bracket',
        'L-Bracket',
        'Right-angle bracket with a horizontal mounting base and vertical leg.',
        '{"width": 30.0, "height": 40.0, "length": 60.0, "thickness": 4.0, "hole_count": 4, "fastener_size": "M4", "fillet_r": 1.0}',
        '{"width": {"unit": "mm", "min": 5.0}, "height": {"unit": "mm", "min": 5.0}, "length": {"unit": "mm", "min": 5.0}, "thickness": {"unit": "mm", "min": 0.1}, "hole_count": {"type": "int", "min": 0}, "fastener_size": {"type": "enum", "values": ["M3", "M4", "M5", "M6", "M8"]}, "fillet_r": {"unit": "mm", "min": 0.0}}',
        1,
        '1.0.0'
    ),
    (
        'mounting_plate',
        'mounting_plate',
        'Mounting Plate',
        'Flat plate with a regular fastener hole pattern.',
        '{"length": 80.0, "width": 60.0, "thickness": 4.0, "hole_pattern": "2x2", "fastener_size": "M4"}',
        '{"length": {"unit": "mm", "min": 5.0}, "width": {"unit": "mm", "min": 5.0}, "thickness": {"unit": "mm", "min": 0.1}, "hole_pattern": {"type": "string", "pattern": "COLSxROWS"}, "fastener_size": {"type": "enum", "values": ["M3", "M4", "M5", "M6", "M8"]}}',
        1,
        '1.0.0'
    ),
    (
        'u_channel',
        'u_channel',
        'U-Channel',
        'Open channel with a base and two vertical side walls.',
        '{"width": 40.0, "height": 30.0, "length": 80.0, "wall_thickness": 3.0}',
        '{"width": {"unit": "mm", "min": 5.0}, "height": {"unit": "mm", "min": 5.0}, "length": {"unit": "mm", "min": 5.0}, "wall_thickness": {"unit": "mm", "min": 0.1}}',
        1,
        '1.0.0'
    ),
    (
        'flange_collar',
        'flange_collar',
        'Flange Collar',
        'Annular collar with a bolt circle for clamped connections.',
        '{"outer_d": 80.0, "inner_d": 30.0, "height": 12.0, "bolt_circle_d": 55.0, "bolt_count": 4, "fastener_size": "M4"}',
        '{"outer_d": {"unit": "mm", "min": 5.0}, "inner_d": {"unit": "mm", "min": 0.1}, "height": {"unit": "mm", "min": 1.0}, "bolt_circle_d": {"unit": "mm", "min": 0.0}, "bolt_count": {"type": "int", "min": 0}, "fastener_size": {"type": "enum", "values": ["M3", "M4", "M5", "M6", "M8"]}}',
        1,
        '1.0.0'
    ),
    (
        'enclosure_box',
        'enclosure_box',
        'Enclosure Box',
        'Open-top enclosure with a controlled bottom and side wall thickness.',
        '{"inner_l": 60.0, "inner_w": 40.0, "inner_h": 30.0, "wall_thickness": 3.0, "lid_clearance": 0.5}',
        '{"inner_l": {"unit": "mm", "min": 5.0}, "inner_w": {"unit": "mm", "min": 5.0}, "inner_h": {"unit": "mm", "min": 5.0}, "wall_thickness": {"unit": "mm", "min": 0.1}, "lid_clearance": {"unit": "mm", "min": 0.0}}',
        1,
        '1.0.0'
    ),
    (
        'spacer_bushing',
        'spacer_bushing',
        'Spacer Bushing',
        'Cylindrical spacer with a through bore and optional edge chamfers.',
        '{"outer_d": 16.0, "inner_d": 8.0, "length": 12.0, "chamfer": 0.5}',
        '{"outer_d": {"unit": "mm", "min": 1.0}, "inner_d": {"unit": "mm", "min": 0.1}, "length": {"unit": "mm", "min": 1.0}, "chamfer": {"unit": "mm", "min": 0.0}}',
        1,
        '1.0.0'
    );

INSERT OR IGNORE INTO fastener_standards
    (fastener_size, nominal_d_mm, clearance_hole_d_mm, head_clearance_d_mm, head_height_mm)
VALUES
    ('M3', 3.0, 3.4, 6.0, 3.0),
    ('M4', 4.0, 4.5, 8.0, 4.0),
    ('M5', 5.0, 5.5, 10.0, 5.0),
    ('M6', 6.0, 6.6, 12.0, 6.0),
    ('M8', 8.0, 9.0, 16.0, 8.0);

INSERT OR IGNORE INTO design_rules (rule_key, value, unit, description) VALUES
    ('min_wall_mm', 2.0, 'mm', 'Minimum printable/load-bearing wall thickness.'),
    ('min_edge_factor', 1.5, 'ratio', 'Minimum hole-centre to edge distance as a multiple of hole diameter.'),
    ('max_part_mm', 300.0, 'mm', 'Maximum allowed bounding-box dimension.');
