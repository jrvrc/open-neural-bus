"""Federation/export compatibility checks for the Graph2ROS copilot bundle.

The bundle uses isolated writer module IDs under ``org.onb.graph2ros.*`` (no
collision with the CAD, DevOps-tools, robotics, or capability-router bundles),
keeps every manifest path relative-only, and ships a live SQLite policy DB that
is read on every validation/build turn.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Mapping, Optional

import torch

from onb.cartridge import Cartridge, load_nmod

from .db import policy_db as pdb
from .onb_cartridge.constants import (
    CAPABILITY_TAG,
    HOST_FAMILY,
    INTENT_ACTIVE,
    INTENT_CLOSED,
    SAFETY_ACTIVE,
    SAFETY_CLOSED,
    WRITER_IDS,
)
from .onb_cartridge.hf_bundle import (
    POLICY_TABLES,
    REQUIRED_FILES,
    validate_hf_bundle,
)

# Sibling bundle writer module IDs (checked for collision only).
CAD_WRITER_IDS: dict[str, str] = {
    "cad_security": "org.onb.cad.cad_security",
    "cad_verify": "org.onb.cad.cad_verify",
    "cad_executive": "org.onb.cad.cad_executive",
}
TOOLS_WRITER_IDS: dict[str, str] = {
    "tools_security": "org.onb.tools_security",
    "tools_executive": "org.onb.tools_executive",
}
ROBOTICS_WRITER_IDS: dict[str, str] = {
    "robot_security": "org.onb.robot_security",
    "robot_planner": "org.onb.robot_planner",
    "robot_executive": "org.onb.robot_executive",
}
ROUTER_WRITER_IDS: dict[str, str] = {
    "router_security": "org.onb.router_security",
    "router_recommend": "org.onb.router_recommend",
    "router_executive": "org.onb.router_executive",
}
EXISTING_BUNDLE_WRITER_IDS: dict[str, str] = {
    **CAD_WRITER_IDS,
    **TOOLS_WRITER_IDS,
    **ROBOTICS_WRITER_IDS,
    **ROUTER_WRITER_IDS,
}


class FederationCompatibilityError(RuntimeError):
    pass


def profiles_compatible(profile_a: Any, profile_b: Any) -> bool:
    """Return True when two HostProfile objects describe the same frozen host."""
    for attr in (
        "model_name", "canon_id", "d_model", "num_layers", "k_kernel",
        "k_bus", "slot_layers",
    ):
        if getattr(profile_a, attr, None) != getattr(profile_b, attr, None):
            return False
    slots_a = getattr(profile_a, "slots", {}) or {}
    slots_b = getattr(profile_b, "slots", {}) or {}
    if set(slots_a) != set(slots_b):
        return False
    for slot_idx, basis_a in slots_a.items():
        basis_b = slots_b[slot_idx]
        if getattr(basis_a, "layer_idx", None) != getattr(basis_b, "layer_idx", None):
            return False
        for tensor_name in ("Q_kernel", "Q_bus", "mu_bus", "R_align"):
            ta = getattr(basis_a, tensor_name)
            tb = getattr(basis_b, tensor_name)
            if ta.shape != tb.shape or not torch.allclose(
                ta.float(), tb.float(), atol=1e-6
            ):
                return False
    return True


def validate_namespace_isolation() -> dict[str, Any]:
    ours = set(WRITER_IDS.values())
    theirs = set(EXISTING_BUNDLE_WRITER_IDS.values())
    overlap = sorted(ours & theirs)
    if overlap:
        raise FederationCompatibilityError(
            f"graph2ros writer IDs collide with existing bundles: {overlap}"
        )
    if len(ours) != len(WRITER_IDS):
        raise FederationCompatibilityError("duplicate graph2ros writer module IDs")
    sibling_ids = list(EXISTING_BUNDLE_WRITER_IDS.values())
    if len(set(sibling_ids)) != len(sibling_ids):
        raise FederationCompatibilityError("duplicate sibling writer module IDs")
    return {
        "ok": True,
        "graph2ros_writer_ids": sorted(ours),
        "existing_writer_ids": sorted(theirs),
        "overlap": overlap,
    }


def _parse_optional_lines(value: Any, *, context: str) -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            _parse_optional_lines(child, context=f"{context}.{key}")
    elif isinstance(value, (list, tuple)):
        for i, child in enumerate(value):
            _parse_optional_lines(child, context=f"{context}[{i}]")
    elif isinstance(value, str):
        if value.startswith(("http://", "https://")):
            raise FederationCompatibilityError(
                f"bundle manifest path {context} must be relative, got URL"
            )
        p = Path(value)
        if p.is_absolute() or ".." in p.parts:
            raise FederationCompatibilityError(
                f"bundle manifest path {context}={value!r} is not relative"
            )


def load_graph2ros_artifacts(root: str | Path) -> dict[str, Any]:
    """Validate bundle layout and load every sensor/writer artifact."""
    from .onb_cartridge.sensors import SpanSensorBuild

    paths = validate_hf_bundle(root)
    sensors = {
        "ros2_graph_intent": SpanSensorBuild.load(
            paths["sensor_dir"] / "ros2_graph_intent.pt"
        ),
        "ros2_graph_safety": SpanSensorBuild.load(
            paths["sensor_dir"] / "ros2_graph_safety.pt"
        ),
    }
    if sensors["ros2_graph_intent"].active_labels != (INTENT_ACTIVE,):
        raise FederationCompatibilityError(
            "ros2_graph_intent active labels must be (ROS2_GRAPH_ACTION,)"
        )
    if sensors["ros2_graph_intent"].closed_label != INTENT_CLOSED:
        raise FederationCompatibilityError(
            "ros2_graph_intent closed label must be CONCEPTUAL_QA"
        )
    if sensors["ros2_graph_safety"].active_labels != tuple(SAFETY_ACTIVE):
        raise FederationCompatibilityError(
            "ros2_graph_safety active labels do not match SAFETY_ACTIVE"
        )
    if sensors["ros2_graph_safety"].closed_label != SAFETY_CLOSED:
        raise FederationCompatibilityError("ros2_graph_safety closed label must be CLEAN")

    writers: dict[str, Cartridge] = {}
    for name, expected_id in WRITER_IDS.items():
        cart = load_nmod(str(paths["writer_dir"] / expected_id), device="cpu")
        if cart.module_id != expected_id:
            raise FederationCompatibilityError(
                f"writer {name}: expected {expected_id!r}, got {cart.module_id!r}"
            )
        writers[name] = cart
    profile = torch.load(paths["profile"], map_location="cpu", weights_only=False)
    policy_manifest = json.loads(
        paths["policy_manifest"].read_text(encoding="utf-8")
    )
    return {
        "paths": paths,
        "sensors": sensors,
        "writers": writers,
        "profile": profile,
        "policy_manifest": policy_manifest,
    }


def mount_graph2ros_writers(runtime: Any, root: str | Path) -> dict[str, str]:
    """Mount the three single-active Graph2ROS writers onto a shared runtime."""
    loaded = load_graph2ros_artifacts(root)
    mounted: dict[str, str] = {}
    device = getattr(runtime, "device", "cpu")
    existing_ids: set[str] = set()
    cartridges = getattr(runtime, "cartridges", None)
    if isinstance(cartridges, Mapping):
        existing_ids.update(str(k) for k in cartridges)
    for name, cart in loaded["writers"].items():
        if cart.module_id in existing_ids:
            raise FederationCompatibilityError(
                f"writer module_id collision on runtime: {cart.module_id!r}"
            )
        if device != "cpu":
            cart = load_nmod(
                str(loaded["paths"]["writer_dir"] / cart.module_id),
                device=device,
            )
        runtime.mount(cart)
        mounted[name] = cart.module_id
        existing_ids.add(cart.module_id)
    return mounted


def validate_policy_bundle(policy_root: str | Path) -> dict[str, Any]:
    """Validate the shipped SQLite policy DB and manifest snapshot."""
    root = Path(policy_root)
    if root.is_file() or root.suffix == ".db":
        db_path = root if root.is_file() else root
        manifest_path = root.parent / "policy_manifest.json"
    else:
        db_path = root / "policy.db"
        manifest_path = root / "policy_manifest.json"
    if not db_path.is_file():
        raise FederationCompatibilityError(f"missing policy database: {db_path}")
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        tables = {
            row[0] for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        missing = sorted(POLICY_TABLES - tables)
        if missing:
            raise FederationCompatibilityError(
                f"policy database missing tables: {missing}"
            )
        snapshot = pdb.policy_snapshot(conn)
        meta = dict(conn.execute("SELECT key, value FROM metadata").fetchall())
        if meta.get("host_family") != HOST_FAMILY:
            raise FederationCompatibilityError("policy database host_family mismatch")
        if snapshot.get("host_family") != HOST_FAMILY:
            raise FederationCompatibilityError("policy snapshot host_family mismatch")
        if snapshot.get("capability_tag") != CAPABILITY_TAG:
            raise FederationCompatibilityError("policy snapshot capability_tag mismatch")
        expected_keys = set(pdb.DEFAULT_POLICIES)
        present = set(pdb.list_policies(conn))
        missing_keys = sorted(expected_keys - present)
        if missing_keys:
            raise FederationCompatibilityError(
                f"policy database missing policy keys: {missing_keys}"
            )
        manifest: dict[str, Any] = {}
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("host_family") != HOST_FAMILY:
                raise FederationCompatibilityError("policy manifest host_family mismatch")
            if manifest.get("capability_tag") != CAPABILITY_TAG:
                raise FederationCompatibilityError("policy manifest capability_tag mismatch")
            if manifest.get("source_of_truth") != "policy/policy.db":
                raise FederationCompatibilityError(
                    "policy manifest must point to policy/policy.db as source of truth"
                )
            row = manifest.get("capability_router_row") or {}
            expected_row = pdb.capability_router_row()
            for key, value in expected_row.items():
                if row.get(key) != value:
                    raise FederationCompatibilityError(
                        f"policy manifest capability-router row mismatch on {key!r}"
                    )
        row_contract = pdb.capability_router_row()
        if CAPABILITY_TAG not in row_contract["capability_tags"]:
            raise FederationCompatibilityError("capability-router row lacks ROS2_ROBOT_SPEC")
        return {
            "ok": True,
            "db_path": str(db_path),
            "manifest_path": str(manifest_path) if manifest_path.is_file() else None,
            "policy_snapshot": snapshot,
            "source_of_truth": "policy/policy.db",
            "capability_router_row": row_contract,
            "capability_router_sql": pdb.capability_router_sql(),
        }
    finally:
        conn.close()


def federation_compatibility_report(
    bundle_root: str | Path,
    *,
    other_profiles: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    loaded = load_graph2ros_artifacts(bundle_root)
    profile = loaded["profile"]
    namespace = validate_namespace_isolation()
    profile_checks: dict[str, bool] = {}
    for name, other in (other_profiles or {}).items():
        if other is None:
            profile_checks[str(name)] = bool(profiles_compatible(profile, profile))
            continue
        try:
            profile_checks[str(name)] = bool(profiles_compatible(profile, other))
        except Exception:
            profile_checks[str(name)] = False
    if not profile_checks.get("self", True):
        profile_checks["self"] = bool(profiles_compatible(profile, profile))
    if any(not ok for ok in profile_checks.values()):
        raise FederationCompatibilityError(
            f"host profile incompatibility: {profile_checks}"
        )
    manifest = json.loads(
        loaded["paths"]["manifest"].read_text(encoding="utf-8")
    )
    files = manifest.get("files", {})
    for key, rel in (files.get("policy") or {}).items():
        if not isinstance(rel, str):
            continue
        p = Path(rel)
        if p.is_absolute() or ".." in p.parts:
            raise FederationCompatibilityError(
                f"non-relative policy manifest path {key}={rel!r}"
            )
    _parse_optional_lines(files, context="files")
    policy = validate_policy_bundle(loaded["paths"]["policy_dir"])
    return {
        "ok": True,
        "bundle_files": list(REQUIRED_FILES),
        "namespace": namespace,
        "profile_checks": profile_checks or {"self": True},
        "profile_model_name": getattr(profile, "model_name", None),
        "loaded_writers": sorted(
            cart.module_id for cart in loaded["writers"].values()
        ),
        "loaded_sensors": sorted(loaded["sensors"]),
        "policy": policy,
        "capability_tag": CAPABILITY_TAG,
        "writer_ids": dict(WRITER_IDS),
    }
