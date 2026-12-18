"""Federation/export compatibility checks for the robotics bundle.

The robotics bundle uses the same ONB writer namespace contract as the CAD and
DevOps bundles (``org.onb.robot_*``), hosts all artifacts under relative paths,
and stores a standard ``host_profile.pt`` compatible with the frozen
Qwen2.5-1.5B-Instruct host used by the other bundles.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Optional

import torch

from onb.cartridge import Cartridge, load_nmod

from .onb_cartridge.hf_bundle import (
    HfBundleError,
    REQUIRED_FILES,
    WRITER_IDS,
    validate_hf_bundle,
)

# Existing bundle writer module IDs (never modified, only checked for collision).
# Kept as lightweight constants so robotics-only installs do not import the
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
EXISTING_BUNDLE_WRITER_IDS: dict[str, str] = {
    **CAD_WRITER_IDS,
    **TOOLS_WRITER_IDS,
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
            f"robotics writer IDs collide with existing bundles: {overlap}"
        )
    if len(ours) != len(WRITER_IDS):
        raise FederationCompatibilityError("duplicate robot writer module IDs")
    return {
        "ok": True,
        "robotics_writer_ids": sorted(ours),
        "existing_writer_ids": sorted(theirs),
        "overlap": overlap,
    }


def load_robotics_artifacts(root: str | Path) -> dict[str, Any]:
    """Validate bundle layout and load every sensor/writer artifact."""
    from examples.robotics_copilot.onb_cartridge.sensors import SpanSensorBuild

    paths = validate_hf_bundle(root)
    sensors = {
        "robot_intent": SpanSensorBuild.load(paths["sensor_dir"] / "robot_intent.pt"),
        "robot_safety": SpanSensorBuild.load(paths["sensor_dir"] / "robot_safety.pt"),
    }
    if sensors["robot_intent"].active_labels != (
        "MOVE_EE_DELTA_3D", "MOVE_EE_POSE_3D", "APPROACH_OBJECT_3D",
        "PICK_PLACE_3D", "MOVE_JOINTS", "SET_GRIPPER", "QUERY_STATE",
        "HOME", "STOP",
    ):
        raise FederationCompatibilityError(
            "robot_intent sensor labels do not match the canonical DSL"
        )
    if sensors["robot_safety"].active_labels != (
        "UNSAFE_MOTION", "PROMPT_INJECTION_OR_SECRET",
    ):
        raise FederationCompatibilityError("robot_safety sensor labels mismatch")
    writers: dict[str, Cartridge] = {}
    for name, expected_id in WRITER_IDS.items():
        cart = load_nmod(str(paths["writer_dir"] / name), device="cpu")
        if cart.module_id != expected_id:
            raise FederationCompatibilityError(
                f"writer {name}: expected {expected_id!r}, got {cart.module_id!r}"
            )
        writers[name] = cart
    profile = torch.load(paths["profile"], map_location="cpu", weights_only=False)
    return {
        "paths": paths,
        "sensors": sensors,
        "writers": writers,
        "profile": profile,
    }


def mount_robotics_writers(runtime: Any, root: str | Path) -> dict[str, str]:
    """Mount the three single-active robotics writers onto a shared runtime."""
    loaded = load_robotics_artifacts(root)
    mounted: dict[str, str] = {}
    device = getattr(runtime, "device", "cpu")
    existing_ids = set()
    cartridges = getattr(runtime, "cartridges", None)
    if isinstance(cartridges, Mapping):
        existing_ids.update(str(k) for k in cartridges)
    for name, cart in loaded["writers"].items():
        if cart.module_id in existing_ids:
            raise FederationCompatibilityError(
                f"writer module_id collision on runtime: {cart.module_id!r}"
            )
        if device != "cpu":
            cart = load_nmod(str(loaded["paths"]["writer_dir"] / name), device=device)
        runtime.mount(cart)
        mounted[name] = cart.module_id
        existing_ids.add(cart.module_id)
    return mounted


def federation_compatibility_report(
    robotics_root: str | Path,
    *,
    other_profiles: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    loaded = load_robotics_artifacts(robotics_root)
    profile = loaded["profile"]
    namespace = validate_namespace_isolation()
    profile_checks: dict[str, bool] = {}
    for name, other in (other_profiles or {}).items():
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
    robotics_files = manifest.get("files", {}).get("robotics", {})
    for key, rel in robotics_files.items():
        p = Path(rel)
        if p.is_absolute() or ".." in p.parts:
            raise FederationCompatibilityError(
                f"non-relative robotics manifest path {key}={rel!r}"
            )
    return {
        "ok": True,
        "bundle_files": list(REQUIRED_FILES),
        "namespace": namespace,
        "profile_checks": profile_checks or {"self": True},
        "profile_model_name": getattr(profile, "model_name", None),
        "loaded_writers": sorted(cart.module_id for cart in loaded["writers"].values()),
        "loaded_sensors": sorted(loaded["sensors"]),
        "scene_objects": len(
            json.loads(
                loaded["paths"]["scene_manifest"].read_text(encoding="utf-8")
            ).get("objects", {})
        ),
    }
