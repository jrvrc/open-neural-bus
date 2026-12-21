"""Federation/export compatibility checks for the capability router bundle.

The router bundle uses the same ONB writer namespace contract as the CAD,
DevOps, and robotics bundles (``org.onb.router_*``), hosts all artifacts under
relative paths, and stores a standard ``host_profile.pt`` compatible with the
frozen Qwen2.5-1.5B-Instruct host used by the sibling bundles.  The registry
SQLite database is shared live state; federation suppression prevents the
router from recommending an already-installed active bundle.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Optional

import torch

from onb.cartridge import Cartridge, load_nmod

from .db import registry_db as rdb
from .onb_cartridge.constants import (
    CAPABILITY_ACTIVE,
    CAPABILITY_CLOSED,
    GAP_ACTIVE,
    GAP_CLOSED,
    HOST_FAMILY,
    WRITER_IDS,
)
from .onb_cartridge.hf_bundle import (
    HfBundleError,
    REQUIRED_FILES,
    validate_hf_bundle,
)

# Existing bundle writer module IDs (never modified, only checked for collision).
# Kept as lightweight constants so router-only installs do not import the
# CAD/DevOps optional stacks.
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
EXISTING_BUNDLE_WRITER_IDS: dict[str, str] = {
    **CAD_WRITER_IDS,
    **TOOLS_WRITER_IDS,
    **ROBOTICS_WRITER_IDS,
}

# Expected seed registry contract (exact sibling HF repos).
EXPECTED_PUBLISHED_REPOS: dict[str, str] = {
    "cad_copilot": "jrvr16f84/onb-cad-copilot-qwen2.5-1.5b-instruct",
    "devops_tools": "jrvr16f84/onb-devops-tools-qwen2.5-1.5b-instruct",
    "robotics_copilot": "jrvr16f84/onb-robotics-copilot-qwen2.5-1.5b-instruct",
    "graph2ros_copilot": "jrvr16f84/onb-graph2ros-qwen2.5-1.5b-instruct",
}


def profiles_compatible(profile_a: Any, profile_b: Any) -> bool:
    """Return True when two HostProfile objects describe the same frozen host."""
    for attr in (
        "model_name", "canon_id", "d_model", "num_layers", "k_kernel",
        "k_bus", "slot_layers",
    ):
        if getattr(profile_a, attr, None) != getattr(profile_b, attr, None):
            return False
    for slot_idx, basis_a in profile_a.slots.items():
        basis_b = profile_b.slots[slot_idx]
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


class FederationCompatibilityError(RuntimeError):
    pass


def validate_namespace_isolation() -> dict[str, Any]:
    ours = set(WRITER_IDS.values())
    theirs = set(EXISTING_BUNDLE_WRITER_IDS.values())
    overlap = sorted(ours & theirs)
    if overlap:
        raise FederationCompatibilityError(
            f"router writer IDs collide with existing bundles: {overlap}"
        )
    if len(ours) != len(WRITER_IDS):
        raise FederationCompatibilityError("duplicate router writer module IDs")
    # Sibling bundles must not collide among themselves either.
    sibling_ids = list(EXISTING_BUNDLE_WRITER_IDS.values())
    if len(set(sibling_ids)) != len(sibling_ids):
        raise FederationCompatibilityError("duplicate sibling writer module IDs")
    return {
        "ok": True,
        "capability_router_writer_ids": sorted(ours),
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


def load_capability_router_artifacts(root: str | Path) -> dict[str, Any]:
    """Validate bundle layout and load every sensor/writer artifact."""
    from .onb_cartridge.sensors import SpanSensorBuild

    paths = validate_hf_bundle(root)
    sensors = {
        "capability_gap_intent": SpanSensorBuild.load(
            paths["sensor_dir"] / "capability_gap_intent.pt"
        ),
        "capability_domain": SpanSensorBuild.load(
            paths["sensor_dir"] / "capability_domain.pt"
        ),
    }
    if sensors["capability_gap_intent"].active_labels != (GAP_ACTIVE,):
        raise FederationCompatibilityError(
            "capability_gap_intent active labels must be (CAPABILITY_GAP,)"
        )
    if sensors["capability_gap_intent"].closed_label != GAP_CLOSED:
        raise FederationCompatibilityError(
            "capability_gap_intent closed label must be NO_GAP"
        )
    if sensors["capability_domain"].active_labels != tuple(CAPABILITY_ACTIVE):
        raise FederationCompatibilityError(
            "capability_domain sensor labels do not match the canonical capabilities"
        )
    if sensors["capability_domain"].closed_label != CAPABILITY_CLOSED:
        raise FederationCompatibilityError(
            "capability_domain closed label must be NONE_GENERAL"
        )

    writers: dict[str, Cartridge] = {}
    for name, expected_id in WRITER_IDS.items():
        cart = load_nmod(str(paths["writer_dir"] / name), device="cpu")
        if cart.module_id != expected_id:
            raise FederationCompatibilityError(
                f"writer {name}: expected {expected_id!r}, got {cart.module_id!r}"
            )
        writers[name] = cart
    profile = torch.load(paths["profile"], map_location="cpu", weights_only=False)
    registry_manifest = json.loads(
        paths["registry_manifest"].read_text(encoding="utf-8")
    )
    return {
        "paths": paths,
        "sensors": sensors,
        "writers": writers,
        "profile": profile,
        "registry_manifest": registry_manifest,
    }


def mount_capability_router_writers(runtime: Any, root: str | Path) -> dict[str, str]:
    """Mount the three single-active router writers onto a shared runtime."""
    loaded = load_capability_router_artifacts(root)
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
                str(loaded["paths"]["writer_dir"] / name), device=device
            )
        runtime.mount(cart)
        mounted[name] = cart.module_id
        existing_ids.add(cart.module_id)
    return mounted


def validate_registry_bundle(
    registry_root: str | Path,
    *,
    require_seed_rows: bool = True,
) -> dict[str, Any]:
    """Validate the shipped SQLite registry and manifest snapshot."""
    root = Path(registry_root)
    db_path = root if root.is_file() else root / "registry.db"
    manifest_path = root.parent / "registry_manifest.json" if root.is_file() else root / "registry_manifest.json"
    if not db_path.is_file():
        raise FederationCompatibilityError(f"missing registry database: {db_path}")
    conn = rdb.init_db(db_path)
    try:
        rows = rdb.list_bundles(conn)
        by_id = {r.bundle_id: r for r in rows}
        published = [
            r for r in rows
            if r.status == "published" and r.host_family == HOST_FAMILY
        ]
        for repo in published:
            if not repo.hf_repo_id:
                raise FederationCompatibilityError(
                    f"published bundle {repo.bundle_id!r} has no hf_repo_id"
                )
        for record in rows:
            if record.status == "planned":
                if record.hf_repo_id is not None or record.install_cmd is not None:
                    raise FederationCompatibilityError(
                        f"planned bundle {record.bundle_id!r} must not carry repo/install"
                    )
        if require_seed_rows:
            for bid, expected_repo in EXPECTED_PUBLISHED_REPOS.items():
                record = by_id.get(bid)
                if record is None:
                    raise FederationCompatibilityError(
                        f"registry missing seed bundle {bid!r}"
                    )
                if record.hf_repo_id != expected_repo:
                    raise FederationCompatibilityError(
                        f"registry {bid!r} repo {record.hf_repo_id!r} != {expected_repo!r}"
                    )
                if record.status != "published" or not record.verified:
                    raise FederationCompatibilityError(
                        f"registry {bid!r} must be published and verified"
                    )
        manifest = {}
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("host_family") != HOST_FAMILY:
                raise FederationCompatibilityError(
                    "registry manifest host_family mismatch"
                )
            if not isinstance(manifest.get("bundles"), list):
                raise FederationCompatibilityError("registry manifest lacks bundles list")
        summary = rdb.registry_summary(conn)
        return {
            "ok": True,
            "db_path": str(db_path),
            "manifest_path": str(manifest_path) if manifest_path.is_file() else None,
            "summary": summary,
            "published_repos": {
                r.bundle_id: r.hf_repo_id for r in published
            },
            "planned": summary["planned"],
            "installed_active": summary["installed_active"],
        }
    finally:
        conn.close()


def federation_compatibility_report(
    router_root: str | Path,
    *,
    other_profiles: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    loaded = load_capability_router_artifacts(router_root)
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
    for key, rel in (
        files.get("registry") or {}
    ).items():
        if not isinstance(rel, str):
            continue
        p = Path(rel)
        if p.is_absolute() or ".." in p.parts:
            raise FederationCompatibilityError(
                f"non-relative registry manifest path {key}={rel!r}"
            )
    _parse_optional_lines(files, context="files")
    registry = validate_registry_bundle(loaded["paths"]["registry_dir"])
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
        "registry": registry,
        "supported_capabilities": list(CAPABILITY_ACTIVE),
        "sibling_repos": dict(EXPECTED_PUBLISHED_REPOS),
    }
