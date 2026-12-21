"""Live policy evaluation for canonical robot specs.

The SQLite policy database is the single source of truth: every build/patch/
validate request evaluates these rules live, so mutating a row changes
accept/reject behavior immediately with zero neural retraining.
"""

from __future__ import annotations

import sqlite3
from typing import Any, Mapping, Sequence

from ..db import policy_db as pdb
from . import spec as spec_mod


def _node_attr(compiled: Mapping[str, Any], node_name: str, attr: str) -> Any:
    for node in compiled.get("nodes") or []:
        if node.get("name") == node_name:
            return (node.get("attrs") or {}).get(attr)
    return None


def check_policy(
    conn: sqlite3.Connection,
    spec: Mapping[str, Any],
    *,
    compiled: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Return policy violations for a normalized robot spec."""
    normalized = spec_mod.normalize_spec(
        dict(spec),
        default_ros_distro=str(pdb.get_policy(conn, "default_ros_distro", "humble")),
    )
    if compiled is None:
        from . import dot_compiler as dc

        compiled = dc.compile_spec(normalized)
    violations: list[dict[str, Any]] = []

    def add(key: str, code: str, message: str) -> None:
        violations.append(
            {"policy": key, "code": code, "message": message}
        )

    required_vel = str(pdb.get_policy(conn, "required_cmd_vel_type", "any"))
    if required_vel == "TwistStamped" and not normalized["stamped_vel"]:
        add(
            "required_cmd_vel_type",
            "policy_cmd_vel_type",
            "policy requires geometry_msgs/msg/TwistStamped but spec sets stamped_vel=false",
        )
    elif required_vel == "Twist" and normalized["stamped_vel"]:
        add(
            "required_cmd_vel_type",
            "policy_cmd_vel_type",
            "policy requires geometry_msgs/msg/Twist but spec uses TwistStamped",
        )

    allowed_modes = list(pdb.get_policy(conn, "allowed_nav_modes", ["mapping", "localization", "none"]))
    if normalized["nav_mode"] not in allowed_modes:
        add(
            "allowed_nav_modes",
            "policy_nav_mode",
            f"nav_mode {normalized['nav_mode']!r} is not allowed by live policy {allowed_modes}",
        )

    allow_gz = bool(pdb.get_policy(conn, "allow_gz_bridge", True))
    if normalized["gz_bridge"] and not allow_gz:
        add(
            "allow_gz_bridge",
            "policy_gz_bridge_disabled",
            "gz_bridge=true is rejected while live policy allow_gz_bridge=false",
        )

    if bool(pdb.get_policy(conn, "forbid_dual_tf_authority", True)):
        names = {str(n.get("name")) for n in compiled.get("nodes") or []}
        if "slam_toolbox" in names and "amcl" in names:
            add(
                "forbid_dual_tf_authority",
                "policy_dual_tf_authority",
                "slam_toolbox and amcl cannot both publish map->odom TF",
            )
        controllers = [
            str(n.get("name"))
            for n in compiled.get("nodes") or []
            if "controller_type" in (n.get("attrs") or {})
            or str((n.get("attrs") or {}).get("enable_odom_tf", "")).lower() == "true"
        ]
        for node_name in controllers:
            value = _node_attr(compiled, node_name, "enable_odom_tf")
            if str(value).lower() == "true" and "ekf_odom" in names:
                add(
                    "forbid_dual_tf_authority",
                    "policy_dual_tf_authority",
                    f"{node_name} enables odom TF while ekf_odom also publishes odometry TF",
                )

    # Validate that the spec claims no unknown archetype/sensor; normalization
    # already raised for malformed specs.  Custom kinds/QoS profiles are
    # enforced by graph2ros itself through the effective catalog.
    return violations


def apply_effective_catalog(
    conn: sqlite3.Connection,
    catalog_path: str | Any,
) -> Any:
    return pdb.write_effective_catalog(conn, catalog_path)


def policy_summary(conn: sqlite3.Connection) -> dict[str, Any]:
    snap = pdb.policy_snapshot(conn)
    snap["strict_validation"] = bool(pdb.get_policy(conn, "enforce_strict_mode", True))
    return snap


def summarize_violations(violations: Sequence[Mapping[str, Any]]) -> str:
    return "; ".join(str(v.get("message")) for v in violations) or "policy compliant"
