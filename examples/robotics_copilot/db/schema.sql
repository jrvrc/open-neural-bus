-- ONB Robotics Copilot: audited 3D scene + safety schema (metres / radians).
-- Every runtime motion reads the live SQLite rows; mutating a row changes the
-- next validation without retraining any neural cartridge.

PRAGMA foreign_keys = ON;
PRAGMA user_version = 1;

CREATE TABLE IF NOT EXISTS metadata (
    key        TEXT PRIMARY KEY,
    value      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS safety_rules (
    rule_key    TEXT PRIMARY KEY,
    value       REAL NOT NULL,
    unit        TEXT NOT NULL,
    description TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS motion_limits (
    limit_key   TEXT PRIMARY KEY,
    value       REAL NOT NULL CHECK (value > 0),
    unit        TEXT NOT NULL,
    description TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS keepout_boxes_3d (
    box_id      TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    x_min       REAL NOT NULL,
    x_max       REAL NOT NULL,
    y_min       REAL NOT NULL,
    y_max       REAL NOT NULL,
    z_min       REAL NOT NULL,
    z_max       REAL NOT NULL,
    active      INTEGER NOT NULL DEFAULT 1 CHECK (active IN (0, 1)),
    description TEXT NOT NULL DEFAULT '',
    CHECK (x_min < x_max AND y_min < y_max AND z_min < z_max)
);

CREATE TABLE IF NOT EXISTS joint_limits (
    joint_name     TEXT PRIMARY KEY,
    lower_rad      REAL NOT NULL,
    upper_rad      REAL NOT NULL,
    velocity_rad_s REAL NOT NULL CHECK (velocity_rad_s > 0),
    accel_rad_s2   REAL NOT NULL CHECK (accel_rad_s2 > 0),
    jerk_rad_s3    REAL NOT NULL CHECK (jerk_rad_s3 > 0),
    CHECK (lower_rad < upper_rad)
);

CREATE TABLE IF NOT EXISTS scene_anchors (
    anchor_name TEXT PRIMARY KEY,
    x           REAL NOT NULL,
    y           REAL NOT NULL,
    z           REAL NOT NULL,
    description TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS scene_objects (
    object_name TEXT PRIMARY KEY,
    shape       TEXT NOT NULL CHECK (shape IN ('box', 'cylinder', 'bin', 'anchor')),
    x           REAL NOT NULL,
    y           REAL NOT NULL,
    z           REAL NOT NULL,
    size_x      REAL NOT NULL DEFAULT 0.0,
    size_y      REAL NOT NULL DEFAULT 0.0,
    size_z      REAL NOT NULL DEFAULT 0.0,
    radius      REAL NOT NULL DEFAULT 0.0,
    half_height REAL NOT NULL DEFAULT 0.0,
    mass_kg     REAL NOT NULL DEFAULT 0.0,
    movable     INTEGER NOT NULL DEFAULT 1 CHECK (movable IN (0, 1)),
    source      TEXT NOT NULL DEFAULT 'oracle',
    description TEXT NOT NULL DEFAULT ''
);

INSERT OR IGNORE INTO metadata(key, value) VALUES
    ('schema_version', '1'),
    ('units', 'metres, radians'),
    ('teacher_compiled', '1');

INSERT OR IGNORE INTO safety_rules(rule_key, value, unit, description) VALUES
    ('z_floor_min_m', 0.005, 'm', 'Minimum permitted end-effector height above the table plane.'),
    ('z_ceiling_max_m', 1.20, 'm', 'Maximum permitted end-effector height.'),
    ('min_reach_m', 0.12, 'm', 'Inner spherical reach envelope around the robot base.'),
    ('max_reach_m', 0.85, 'm', 'Outer spherical reach envelope around the robot base.'),
    ('max_step_delta_m', 0.15, 'm', 'Maximum unsampled jump between consecutive path waypoints.'),
    ('max_joint_vel_rad_s', 1.80, 'rad/s', 'Maximum arm joint speed allowed by validation and ruckig.'),
    ('max_gripper_force_n', 20.0, 'N', 'Maximum commanded gripper force.');

INSERT OR IGNORE INTO motion_limits(limit_key, value, unit, description) VALUES
    ('ee_max_velocity_m_s', 0.45, 'm/s', 'Cartesian end-effector velocity cap.'),
    ('ee_max_acceleration_m_s2', 1.20, 'm/s^2', 'Cartesian end-effector acceleration cap.'),
    ('ee_max_jerk_m_s3', 4.00, 'm/s^3', 'Cartesian end-effector jerk cap.'),
    ('joint_max_acceleration_rad_s2', 3.00, 'rad/s^2', 'Arm joint acceleration cap.'),
    ('joint_max_jerk_rad_s3', 12.00, 'rad/s^3', 'Arm joint jerk cap.'),
    ('transit_clearance_m', 0.06, 'm', 'Vertical clearance above obstacles for transit segments.'),
    ('default_transit_height_m', 0.30, 'm', 'Default Cartesian transit altitude.'),
    ('ik_position_tolerance_m', 0.005, 'm', 'Required IK position residual below 5 mm.'),
    ('ik_orientation_tolerance_deg', 3.0, 'deg', 'Required IK orientation residual below 3 degrees.'),
    ('collision_margin_m', 0.005, 'm', 'Keepout AABB inflation margin for sampled EE paths.');

INSERT OR IGNORE INTO keepout_boxes_3d
    (box_id, name, x_min, x_max, y_min, y_max, z_min, z_max, active, description)
VALUES
    ('keepout_pillar', 'physical obstacle pillar', 0.285, 0.355, -0.085, 0.005, 0.000, 0.230, 1,
     'Active keepout AABB around the physical 3D obstacle pillar.');

INSERT OR IGNORE INTO joint_limits
    (joint_name, lower_rad, upper_rad, velocity_rad_s, accel_rad_s2, jerk_rad_s3)
VALUES
    ('shoulder_pan_joint', -6.28319, 6.28319, 1.80, 3.0, 12.0),
    ('shoulder_lift_joint', -6.28319, 6.28319, 1.80, 3.0, 12.0),
    ('elbow_joint', -3.14159, 3.14159, 1.80, 3.0, 12.0),
    ('wrist_1_joint', -6.28319, 6.28319, 1.80, 3.0, 12.0),
    ('wrist_2_joint', -6.28319, 6.28319, 1.80, 3.0, 12.0),
    ('wrist_3_joint', -6.28319, 6.28319, 1.80, 3.0, 12.0);

INSERT OR IGNORE INTO scene_anchors(anchor_name, x, y, z, description) VALUES
    ('robot_base', 0.0, 0.0, 0.0, 'Robot base frame at the origin.'),
    ('home_ee', 0.4921, 0.1342, 0.3321, 'Nominal upward-facing home end-effector pose.'),
    ('table_center', 0.51, 0.0, -0.02, 'Table top surface is the z = 0 plane.'),
    ('pedestal_top', 0.46, 0.10, 0.10, 'Raised pedestal supporting the red cylinder.'),
    ('target_bin', 0.50, 0.30, 0.12, 'Elevated shelf/bin platform target.'),
    ('shelf_platform', 0.50, 0.30, 0.12, 'Alias for the elevated target platform.'),
    ('transit_altitude', 0.40, 0.00, 0.30, 'Obstacle-safe transit altitude above the pillar.'),
    ('obstacle_pillar', 0.32, -0.04, 0.11, 'Centre of the physical 3D obstacle pillar.');

INSERT OR IGNORE INTO scene_objects
    (object_name, shape, x, y, z, size_x, size_y, size_z, radius, half_height, mass_kg, movable, description)
VALUES
    ('blue_cube', 'box', 0.42, -0.18, 0.025, 0.025, 0.025, 0.025, 0.0, 0.0, 0.05, 1,
     'Blue graspable cube resting on the table.'),
    ('red_cylinder', 'cylinder', 0.46, 0.10, 0.13, 0.0, 0.0, 0.0, 0.022, 0.03, 0.08, 1,
     'Red graspable cylinder on the raised pedestal above z = 0.08.'),
    ('green_block', 'box', 0.33, 0.25, 0.02, 0.025, 0.018, 0.020, 0.0, 0.0, 0.05, 1,
     'Green graspable block on the table.'),
    ('target_bin', 'bin', 0.50, 0.30, 0.12, 0.07, 0.07, 0.01, 0.0, 0.0, 0.0, 0,
     'Elevated target bin / shelf platform for pick-and-place.'),
    ('pedestal', 'anchor', 0.46, 0.10, 0.10, 0.05, 0.05, 0.05, 0.0, 0.0, 0.0, 0,
     'Static pedestal under the red cylinder.'),
    ('obstacle_pillar', 'anchor', 0.32, -0.04, 0.11, 0.025, 0.035, 0.11, 0.0, 0.0, 0.0, 0,
     'Physical static obstacle pillar.');
