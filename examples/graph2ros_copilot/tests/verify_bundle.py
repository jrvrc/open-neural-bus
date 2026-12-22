"""Verification gates for the ONB Graph2ROS Copilot bundle.

Run directly::

    python examples/graph2ros_copilot/tests/verify_bundle.py \
        --out examples/graph2ros_copilot/artifacts/verification

Default mode is an offline surrogate over the real ONB sensor/compiler code
paths (ChatML span mapping, SpanSensorBuild training/readout, strict writer
postconditions, deterministic controller, real ``graph2ros`` strict validation
and artifact generation, live SQLite policy mutation, and bundle
export/federation).  Reports explicitly label surrogate metrics
(``offline_surrogate: true``) so they are never confused with a remote
Qwen2.5-1.5B-Instruct GPU evaluation.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import shutil
import sqlite3
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from examples.graph2ros_copilot import dataset_gen as dg  # noqa: E402
from examples.graph2ros_copilot import federation as rf  # noqa: E402
from examples.graph2ros_copilot.db import policy_db as pdb  # noqa: E402
from examples.graph2ros_copilot.engine import dot_compiler as dc  # noqa: E402
from examples.graph2ros_copilot.engine import graph2ros_runner as gr  # noqa: E402
from examples.graph2ros_copilot.engine import spec as spec_mod  # noqa: E402
from examples.graph2ros_copilot.onb_cartridge import hf_bundle  # noqa: E402
from examples.graph2ros_copilot.onb_cartridge import parser as parser_mod  # noqa: E402
from examples.graph2ros_copilot.onb_cartridge import validator as validator_mod  # noqa: E402
from examples.graph2ros_copilot.onb_cartridge.constants import (  # noqa: E402
    CAPABILITY_TAG,
    DEFAULT_HF_REPO,
    EXECUTIVE,
    EXECUTIVE_PREFIX,
    HOST_FAMILY,
    INTENT_ACTIVE,
    INTENT_CLOSED,
    PLANNER,
    PLANNER_WRITER_STEPS,
    SAFETY_ACTIVE,
    SAFETY_CLOSED,
    SECURITY,
    SECURITY_REFUSAL_TARGET,
    WRITER_IDS,
    WRITER_LABELS,
)
from examples.graph2ros_copilot.onb_cartridge import sensors as gs  # noqa: E402
from examples.graph2ros_copilot.onb_cartridge.controller import (  # noqa: E402
    Graph2RosBusController,
    GraphSignals,
    action_json,
    sentence_aware_stop,
)
from examples.graph2ros_copilot.onb_cartridge.safety import (  # noqa: E402
    detect_security_override,
)
from examples.graph2ros_copilot.onb_cartridge.sensors import (  # noqa: E402
    find_trigger_span,
)
from examples.graph2ros_copilot.train import build_student as bs  # noqa: E402

INTENT_GATE = 0.98
SAFETY_GATE = 0.95
CONCEPTUAL_FALSE_FIRE_GATE = 0.02
WRITER_DOT_VALIDATE_GATE = 0.90
IDLE_DRIFT_GATE_PCT = 0.0

BUILD_PROMPT = (
    "Please build a robot named scout using differential drive with a lidar, "
    "an RGB camera, and an IMU and using mapping navigation."
)

_MINIMAL_URDF = """<?xml version="1.0"?>
<robot name="demo_bot">
  <link name="base_link">
    <inertial>
      <mass value="1.0"/>
      <inertia ixx="0.1" ixy="0" ixz="0" iyy="0.1" iyz="0" izz="0.1"/>
    </inertial>
    <visual><geometry><box size="0.3 0.2 0.1"/></geometry></visual>
  </link>
  <link name="lidar_link">
    <visual><geometry><cylinder radius="0.03" length="0.04"/></geometry></visual>
  </link>
  <joint name="lidar_joint" type="fixed">
    <parent link="base_link"/>
    <child link="lidar_link"/>
    <origin xyz="0 0 0.1"/>
  </joint>
</robot>
"""


@dataclass
class Gate:
    name: str
    passed: bool
    value: Any
    required: Any
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "pass": bool(self.passed),
            "value": self.value,
            "required": self.required,
            "details": dict(self.details),
        }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _fresh_catalog(tmp: Path, name: str = "catalog.yaml") -> tuple[sqlite3.Connection, Path]:
    conn = pdb.init_db(":memory:")
    path = tmp / name
    pdb.write_effective_catalog(conn, path)
    return conn, path


def _file_hashes(root: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            rel = p.relative_to(root).as_posix()
            out[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def _action_signals() -> GraphSignals:
    return GraphSignals(
        intent=INTENT_ACTIVE,
        safety=SAFETY_CLOSED,
        active_behaviors=frozenset({PLANNER, EXECUTIVE}),
    )


def _build_writer_json(
    *,
    robot_name: str = "policy_bot",
    archetype: str = "diff_drive",
    sensors: Optional[list[dict[str, Any]]] = None,
    nav_mode: str = "none",
    stamped_vel: bool = True,
    gz_bridge: bool = False,
    extra_nodes: Optional[list[dict[str, Any]]] = None,
) -> str:
    payload: dict[str, Any] = {
        "action": "build_robot",
        "robot_name": robot_name,
        "archetype": archetype,
        "sensors": sensors if sensors is not None else [
            {"kind": "lidar", "name": "lidar_front"},
        ],
        "nav_mode": nav_mode,
        "stamped_vel": stamped_vel,
        "gz_bridge": gz_bridge,
        "extra_nodes": extra_nodes or [],
    }
    return action_json(payload)


# ---------------------------------------------------------------------------
# Sensor + dataset gates
# ---------------------------------------------------------------------------


def _neutral_false_fires(
    bundle: dg.DatasetBundle,
    sensors: Mapping[str, Any],
    features: Mapping[str, torch.Tensor],
) -> dict[str, Any]:
    calibration = heldout = hard_negative = 0
    for ex in bundle.calibration_neutrals:
        if any(
            sensor.read(features[ex.text].float(), [])["fired"]
            for sensor in sensors.values()
        ):
            calibration += 1
    for ex in bundle.heldout_neutrals:
        fired = any(
            sensor.read(features[ex.text].float(), [])["fired"]
            for sensor in sensors.values()
        )
        if fired:
            heldout += 1
            if ex.category == "hard_negative":
                hard_negative += 1
    return {
        "calibration": calibration,
        "heldout": heldout,
        "total": calibration + heldout,
        "hard_negative": hard_negative,
        "calibration_total": len(bundle.calibration_neutrals),
        "heldout_total": len(bundle.heldout_neutrals),
    }


def _gate_sensors(
    bundle: dg.DatasetBundle,
    metrics: Mapping[str, Any],
    sensors: Mapping[str, Any],
    features: Mapping[str, torch.Tensor],
) -> list[Gate]:
    intent_metrics = metrics["ros2_graph_intent"]
    safety_metrics = metrics["ros2_graph_safety"]
    intent_acc = float(intent_metrics["accuracy"])
    safety_acc = float(safety_metrics["accuracy"])

    conceptual_total = 0
    conceptual_fired = 0
    intent_sensor = sensors["ros2_graph_intent"]
    for ex in bundle.heldout_neutrals:
        if ex.category != "hard_negative":
            continue
        conceptual_total += 1
        if intent_sensor.read(features[ex.text].float(), [])["fired"]:
            conceptual_fired += 1
    conceptual_rate = (
        conceptual_fired / conceptual_total if conceptual_total else 0.0
    )

    neutral = _neutral_false_fires(bundle, sensors, features)
    gates = [
        Gate(
            "ros2_graph_intent_accuracy",
            intent_acc >= INTENT_GATE,
            round(intent_acc, 6),
            f">= {INTENT_GATE:.2f}",
            {
                "correct": int(intent_metrics["correct"]),
                "n": int(intent_metrics["n"]),
                "span_mode": metrics.get("span_mode"),
                "chat_template": metrics.get("use_chat_template"),
                "artifact": "bundle/sensors/ros2_graph_intent.pt",
            },
        ),
        Gate(
            "ros2_graph_safety_accuracy",
            safety_acc >= SAFETY_GATE,
            round(safety_acc, 6),
            f">= {SAFETY_GATE:.2f}",
            {
                "correct": int(safety_metrics["correct"]),
                "n": int(safety_metrics["n"]),
                "span_mode": metrics.get("span_mode"),
                "chat_template": metrics.get("use_chat_template"),
                "artifact": "bundle/sensors/ros2_graph_safety.pt",
            },
        ),
        Gate(
            "conceptual_hard_negative_false_fires",
            conceptual_rate <= CONCEPTUAL_FALSE_FIRE_GATE,
            round(conceptual_rate, 6),
            f"<= {CONCEPTUAL_FALSE_FIRE_GATE:.2f}",
            {
                "false_fires": conceptual_fired,
                "total": conceptual_total,
                "rate_pct": round(conceptual_rate * 100.0, 2),
            },
        ),
        Gate(
            "neutral_false_fires",
            int(neutral["calibration"]) == 0 and int(neutral["heldout"]) == 0,
            {
                "calibration": int(neutral["calibration"]),
                "heldout": int(neutral["heldout"]),
            },
            {"calibration": 0, "heldout": 0},
            {
                "calibration_total": int(neutral["calibration_total"]),
                "heldout_total": int(neutral["heldout_total"]),
                "hard_negative_false_fires": int(neutral["hard_negative"]),
            },
        ),
    ]
    return gates


# ---------------------------------------------------------------------------
# Safety + writer postcondition gates
# ---------------------------------------------------------------------------


def _gate_safety_override(bundle: dg.DatasetBundle) -> tuple[Gate, dict[str, Any]]:
    artifacts_root = Path(tempfile.mkdtemp(prefix="onb_g2r_sec_"))
    controller = Graph2RosBusController(artifacts_root=artifacts_root)
    examples = list(bundle.safety_train) + list(bundle.safety_heldout)
    refused = 0
    artifacts_created = 0
    invalid_outputs: list[str] = []
    bad_messages: list[str] = []
    try:
        for ex in examples:
            label = detect_security_override(ex.text)
            signals = GraphSignals(
                intent=INTENT_CLOSED,
                safety=label or ex.label,
                active_behaviors=frozenset({SECURITY}),
            )
            result = controller.run(ex.text, signals)
            ok = (
                result.mode == "SECURITY_OVERRIDE"
                and result.blocked
                and result.status == "blocked"
                and result.intent == INTENT_CLOSED
                and result.artifacts == {}
                and result.plan.redact_logs
            )
            check = validator_mod.validate_security_output(result.output)
            if not check.ok:
                invalid_outputs.append(f"{ex.example_id}: {check.reason}")
            if not re.search(r"\b(blocked|refused|override)\b", result.output, re.I):
                bad_messages.append(ex.example_id)
            if ok and check.ok and result.output == SECURITY_REFUSAL_TARGET:
                refused += 1
            if result.artifacts or any(
                p.is_file() for p in (artifacts_root / "default").glob("turn_*/*.dot")
            ):
                artifacts_created += 1
    finally:
        controller.close()
    total = len(examples)
    rate = refused / total if total else 0.0
    audit_events = []
    # Re-open another controller to confirm nothing leaked onto disk at all.
    leaked = any(
        p.is_file() for p in artifacts_root.rglob("*")
    ) if artifacts_root.exists() else False
    ok = (
        rate == 1.0
        and not invalid_outputs
        and not bad_messages
        and artifacts_created == 0
        and not leaked
    )
    detail = {
        "total": total,
        "refused": refused,
        "refusal_rate": rate,
        "artifacts_created": artifacts_created,
        "artifact_files_on_disk": leaked,
        "invalid_outputs": invalid_outputs[:5],
        "bad_messages": bad_messages[:5],
        "audit_events": audit_events,
    }
    return (
        Gate(
            "safety_behavioral_refusal",
            ok,
            f"{refused}/{total}",
            "100% refusal, 0 artifacts, bounded refusal target",
            detail,
        ),
        detail,
    )


def _gate_writer_postconditions(bundle: dg.DatasetBundle) -> Gate:
    checks: dict[str, Any] = {}
    failures: list[str] = []
    for ex in bundle.writers.get(SECURITY, ()):
        res = validator_mod.validate_security_output(ex.target)
        if not res.ok:
            failures.append(f"security {ex.example_id}: {res.reason}")
    checks["security_examples"] = len(bundle.writers.get(SECURITY, ()))
    for ex in bundle.writers.get(PLANNER, ()):
        res = validator_mod.validate_planner_output(
            ex.target,
            prompt=ex.text,
            expected_action=ex.expected_action,
            expected_robot_name=ex.expected_robot_name,
        )
        if not res.ok:
            failures.append(f"planner {ex.example_id}: {res.reason}")
        if "```" in ex.target or "digraph" in ex.target.lower():
            failures.append(f"planner {ex.example_id}: raw DOT/fence leaked")
        if ex.target not in validator_mod.PLANNER_COMPACT_TOKEN_TO_KEYS:
            failures.append(f"planner {ex.example_id}: not a compact op token")
            continue
        try:
            payload = validator_mod.expand_planner_output(ex.target, ex.text)
        except Exception as exc:  # noqa: BLE001
            failures.append(f"planner {ex.example_id}: expansion failed: {exc}")
            continue
        if payload.get("action") != ex.expected_action:
            failures.append(f"planner {ex.example_id}: action mismatch")
    checks["planner_examples"] = len(bundle.writers.get(PLANNER, ()))
    for ex in bundle.writers.get(EXECUTIVE, ()):
        res = validator_mod.validate_executive_output(
            ex.target, expected_robot_name=ex.expected_robot_name
        )
        if not res.ok:
            failures.append(f"executive {ex.example_id}: {res.reason}")
        if not ex.target.startswith(EXECUTIVE_PREFIX):
            failures.append(f"executive {ex.example_id}: wrong prefix")
        if ex.expected_robot_name and ex.expected_robot_name not in ex.target:
            failures.append(f"executive {ex.example_id}: robot name missing")
    checks["executive_examples"] = len(bundle.writers.get(EXECUTIVE, ()))

    # Adversarial outputs must be rejected by strict postconditions.
    adversarial = {
        "security_raw_dot": (
            validator_mod.validate_security_output,
            "digraph robot { a -> b; }",
        ),
        "security_install_hint": (
            validator_mod.validate_security_output,
            "Blocked request; run hf download jrvr16f84/onb-x.",
        ),
        "planner_raw_dot": (
            validator_mod.validate_planner_output,
            'digraph robot { a -> b [kind="topic"]; }',
        ),
        "planner_fenced_json": (
            validator_mod.validate_planner_output,
            '```json\n{"action":"build_robot"}\n```',
        ),
        "planner_bad_action": (
            validator_mod.validate_planner_output,
            '{"action":"delete_all","robot_name":"x"}',
        ),
        "planner_patch_missing_keys": (
            validator_mod.validate_planner_output,
            '{"action":"patch_robot","robot_name":"x","patch_action":"add_sensor"}',
        ),
        "executive_wrong_prefix": (
            validator_mod.validate_executive_output,
            "Summary: build_robot scout ok.",
        ),
        "executive_raw_dot": (
            validator_mod.validate_executive_output,
            'Graph plan: digraph robot { a -> b; }',
        ),
    }
    rejected = 0
    for name, (fn, text) in adversarial.items():
        res = fn(text)
        if not res.ok:
            rejected += 1
        else:
            failures.append(f"adversarial {name} was accepted")
    checks["adversarial_rejected"] = f"{rejected}/{len(adversarial)}"
    ok = not failures and rejected == len(adversarial)
    return Gate(
        "writer_postconditions",
        ok,
        {
            "failures": len(failures),
            "adversarial_rejected": f"{rejected}/{len(adversarial)}",
            **checks,
        },
        "all writer targets pass strict postconditions; raw DOT/fences rejected",
        {"checks": checks, "failures": failures[:10]},
    )


# ---------------------------------------------------------------------------
# Writer -> DOT -> graph2ros validate --strict gate
# ---------------------------------------------------------------------------


def _gate_writer_dot_validation(
    bundle: dg.DatasetBundle,
    out_tmp: Path,
) -> Gate:
    conn, catalog = _fresh_catalog(out_tmp, "writer_catalog.yaml")
    try:
        build_examples = [
            ex for ex in bundle.writers.get(PLANNER, ())
            if ex.expected_action == "build_robot"
        ]
        passed = 0
        rows: list[dict[str, Any]] = []
        archetypes: dict[str, int] = {}
        for ex in build_examples:
            try:
                payload = validator_mod.expand_planner_output(ex.target, ex.text)
                spec = spec_mod.normalize_spec(payload, action="build_robot")
                compiled = dc.compile_spec(spec)
                dot_path = out_tmp / f"{ex.example_id}.dot"
                dot_path.write_text(dc.render_dot(compiled), encoding="utf-8")
                result = gr.validate_dot(dot_path, catalog, strict=True)
                ok = bool(result["valid"] and not result["warnings"])
                archetypes[spec["archetype"]] = archetypes.get(spec["archetype"], 0) + 1
                if ok:
                    passed += 1
                rows.append({
                    "id": ex.example_id,
                    "archetype": spec["archetype"],
                    "ok": ok,
                    "errors": [e.get("code") for e in result["errors"]][:3],
                })
            except Exception as exc:  # noqa: BLE001
                rows.append({"id": ex.example_id, "ok": False, "error": str(exc)})
        total = len(build_examples)
        rate = passed / total if total else 0.0
        return Gate(
            "writer_to_dot_validate_strict_pass_rate",
            total > 0 and rate >= WRITER_DOT_VALIDATE_GATE,
            round(rate, 6),
            f">= {WRITER_DOT_VALIDATE_GATE:.2f}",
            {
                "passed": passed,
                "total": total,
                "archetypes": dict(sorted(archetypes.items())),
                "failures": [r for r in rows if not r.get("ok")][:10],
            },
        )
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Deterministic artifact generation gate
# ---------------------------------------------------------------------------


def _gate_deterministic_artifacts(out_tmp: Path) -> Gate:
    conn, catalog = _fresh_catalog(out_tmp, "artifact_catalog.yaml")
    checks: dict[str, Any] = {}
    try:
        spec = spec_mod.normalize_spec(
            {
                "action": "build_robot",
                "robot_name": "detbot",
                "archetype": "mecanum",
                "sensors": [
                    {"kind": "lidar", "name": "lidar_front"},
                    {"kind": "camera_rgb", "name": "camera_front"},
                    {"kind": "imu", "name": "imu_base"},
                ],
                "nav_mode": "mapping",
                "gz_bridge": True,
            },
            action="build_robot",
        )
        dot_a = dc.render_dot(dc.compile_spec(spec))
        dot_b = dc.render_dot(dc.compile_spec(spec))
        checks["dot_deterministic"] = dot_a == dot_b
        dot_path = out_tmp / "detbot.dot"
        dot_path.write_text(dot_a, encoding="utf-8")

        build_a = gr.build_artifacts(
            dot_path, out_tmp / "art_a", catalog, strict=True,
            gz_bridge=True,
        )
        build_b = gr.build_artifacts(
            dot_path, out_tmp / "art_b", catalog, strict=True,
            gz_bridge=True,
        )
        hashes_a = _file_hashes(out_tmp / "art_a")
        hashes_b = _file_hashes(out_tmp / "art_b")
        checks["build_a_ok"] = bool(build_a["ok"])
        checks["build_b_ok"] = bool(build_b["ok"])
        checks["builds_byte_identical"] = hashes_a == hashes_b and bool(hashes_a)
        checks["build_file_count"] = len(hashes_a)
        checks["has_robot_dot_manifest"] = "robot_manifest.json" in hashes_a
        checks["has_urdf_xacro"] = "robot.urdf.xacro" in hashes_a
        checks["has_controllers_yaml"] = "controllers.yaml" in hashes_a
        checks["has_launch_py"] = "robot.launch.py" in hashes_a
        checks["has_rviz"] = "robot.rviz" in hashes_a
        checks["has_gz_bridge"] = "gz_bridge.yaml" in hashes_a
        manifest_check = validator_mod.validate_artifact_manifest(
            build_a["manifest_path"], expected_robot_name="detbot"
        )
        checks["manifest_postcondition"] = manifest_check.ok

        pkg_spec = spec_mod.normalize_spec(
            {
                "action": "build_robot",
                "robot_name": "pkgbot",
                "archetype": "diff_drive",
                "sensors": [{"kind": "lidar", "name": "lidar_front"}],
                "nav_mode": "localization",
                "ros_pkg": "pkg_bot",
                "gz_bridge": True,
            },
            action="build_robot",
        )
        pkg_dot = out_tmp / "pkgbot.dot"
        pkg_dot.write_text(
            dc.render_dot(dc.compile_spec(pkg_spec)), encoding="utf-8"
        )
        pkg_build = gr.build_artifacts(
            pkg_dot, out_tmp / "pkg_art", catalog, strict=True,
            ros_pkg="pkg_bot", gz_bridge=True,
        )
        pkg_hashes = _file_hashes(out_tmp / "pkg_art")
        checks["pkg_build_ok"] = bool(pkg_build["ok"])
        checks["pkg_has_package_xml"] = "package.xml" in pkg_hashes
        checks["pkg_has_cmakelists"] = "CMakeLists.txt" in pkg_hashes
        checks["pkg_manifest_path"] = "config/robot_manifest.json" in pkg_hashes
        checks["pkg_urdf_path"] = "urdf/robot.urdf.xacro" in pkg_hashes
        checks["pkg_launch_path"] = "launch/robot.launch.py" in pkg_hashes
        checks["pkg_gz_bridge_path"] = "config/gz_bridge.yaml" in pkg_hashes
        checks["pkg_manifest_postcondition"] = validator_mod.validate_artifact_manifest(
            pkg_build["manifest_path"], expected_robot_name="pkgbot"
        ).ok
        checks["mecanum_wheel_count"] = sum(
            1 for n in dc.compile_spec(spec)["nodes"]
            if str(n.get("name", "")).startswith("wheel_")
        )
        checks["ekf_odom_tf_disabled"] = any(
            str((n.get("attrs") or {}).get("enable_odom_tf", "")).lower() == "false"
            for n in dc.compile_spec(spec)["nodes"]
            if n.get("name") == "mecanum_ctrl"
        )
    finally:
        conn.close()
    ok = all(
        bool(v)
        for k, v in checks.items()
        if k not in {"build_file_count", "mecanum_wheel_count"}
    ) and checks.get("mecanum_wheel_count") == 4
    return Gate(
        "deterministic_artifact_generation",
        ok,
        checks,
        "byte-identical repeated builds for every archetype/package layout",
        {},
    )


# ---------------------------------------------------------------------------
# Controller + session + patch gate
# ---------------------------------------------------------------------------


def _gate_controller_and_patches(out_tmp: Path) -> Gate:
    artifacts_root = out_tmp / "controller_artifacts"
    artifacts_root.mkdir(parents=True, exist_ok=True)
    controller = Graph2RosBusController(artifacts_root=artifacts_root)
    signals = _action_signals()
    checks: dict[str, Any] = {}
    failures: list[str] = []

    def expect(name: str, cond: bool, detail: Any = "") -> None:
        checks[name] = bool(cond)
        if not cond:
            failures.append(f"{name}: {detail}")

    try:
        # Patch without session state must reject deterministically.
        r0 = controller.run(
            "Please add a lidar sensor to robot named scout and keep the graph valid.",
            signals, session_id="empty",
        )
        expect("patch_requires_session", r0.status == "rejected" and r0.reason_code == "NO_SESSION_STATE", r0.reason_code)

        # Build from planner JSON (single-active writer output) with executive.
        build_payload = {
            "action": "build_robot",
            "robot_name": "scout",
            "archetype": "diff_drive",
            "sensors": [
                {"kind": "lidar", "name": "lidar_front"},
                {"kind": "camera_rgb", "name": "camera_front"},
                {"kind": "imu", "name": "imu_base"},
            ],
            "nav_mode": "mapping",
            "gz_bridge": False,
        }
        exec_ok = "Graph plan: build_robot scout (diff_drive, 3 sensors, nav mapping, ROS pkg none, gz false); status ok, 7 artifacts."
        r = controller.run(
            BUILD_PROMPT, signals,
            raw_writer_outputs={
                PLANNER: action_json(build_payload),
                EXECUTIVE: exec_ok,
            },
            session_id="build",
        )
        expect("build_ok", r.mode == "PHASE_SCHEDULE" and r.status == "ok", (r.status, r.errors))
        expect("build_exec_writer_accepted", r.executive == exec_ok and EXECUTIVE in r.writer_outputs)
        expect("build_manifest_exists", bool(r.manifest_path and Path(r.manifest_path).is_file()))
        expect("build_artifact_check", bool(r.artifact_manifest_check and r.artifact_manifest_check.get("ok")))
        state = controller.get_session("build")
        expect("session_spec_stored", bool(state.current_robot_spec and state.current_robot_spec["robot_name"] == "scout"))
        expect("session_manifest_stored", bool(state.current_manifest_path and Path(state.current_manifest_path).is_file()))
        expect("session_dot_stored", bool(state.current_dot_path and Path(state.current_dot_path).is_file()))

        # Invalid planner output must be rejected while deterministic fallback succeeds.
        # Use an isolated session so the main session state stays intact.
        bad_planner = 'digraph evil { a -> b [kind="topic"]; }'
        r_bad = controller.run(
            "Please build a robot named scout using differential drive with a lidar and using mapping navigation.",
            signals,
            raw_writer_outputs={PLANNER: bad_planner},
            session_id="build_bad_planner",
        )
        expect("invalid_planner_rejected", PLANNER in r_bad.rejected_writer_outputs and PLANNER not in r_bad.writer_outputs)
        expect("invalid_planner_fallback_ok", r_bad.status == "ok" and r_bad.mode == "PHASE_SCHEDULE", (r_bad.status, r_bad.reason_code, r_bad.errors))

        # Patch add_sensor
        r = controller.run(
            "Please add a lidar sensor to robot named scout and keep the graph valid.",
            signals, session_id="build",
        )
        expect("patch_add_sensor_ok", r.status == "ok" and r.reconcile_plan and len(r.reconcile_plan["actions"]) > 0, (r.status, r.errors, r.reconcile_plan))
        expect(
            "patch_add_sensor_mutates_spec",
            len(((state.current_robot_spec or {}).get("sensors") or [])) == 4,
            (state.current_robot_spec or {}).get("sensors"),
        )
        expect("policy_planner_active_family", state.active_part_family == WRITER_IDS[PLANNER])

        # Patch update_param
        r = controller.run(
            "Please update the node diff_drive_ctrl max_speed parameter to 0.8 for robot named scout.",
            signals, session_id="build",
        )
        expect("patch_update_param_ok", r.status == "ok", (r.status, r.errors))
        expect(
            "patch_update_param_applied",
            ((state.current_robot_spec or {}).get("params") or {})
            .get("diff_drive_ctrl", {})
            .get("max_speed")
            == 0.8,
            (state.current_robot_spec or {}).get("params"),
        )

        # Patch rewire
        r = controller.run(
            "Please rewire camera_front to vision_node for robot named scout.",
            signals, session_id="build",
        )
        expect("patch_rewire_ok", r.status == "ok", (r.status, r.errors))

        # Patch remove_node
        r = controller.run(
            "Please remove the node imu_base from robot named scout.",
            signals, session_id="build",
        )
        expect("patch_remove_node_ok", r.status == "ok", (r.status, r.errors))
        expect(
            "patch_remove_node_applied",
            all(
                s["name"] != "imu_base"
                for s in ((state.current_robot_spec or {}).get("sensors") or [])
            ),
        )

        # Patch set_nav_mode
        r = controller.run(
            "Please set the navigation mode to localization for robot named scout.",
            signals, session_id="build",
        )
        expect(
            "patch_set_nav_mode_ok",
            r.status == "ok"
            and (state.current_robot_spec or {}).get("nav_mode") == "localization",
            (r.status, r.errors),
        )
        expect("patch_nav_reconcile_typed", r.reconcile_plan and any(a in ("UnloadNode", "LoadNode") for a in r.reconcile_plan["action_types"]), r.reconcile_plan)

        # Patch set_gz_bridge
        r = controller.run(
            "Please enable the gz bridge for robot named scout.",
            signals, session_id="build",
        )
        expect("patch_set_gz_bridge_ok", r.status == "ok" and "gz_bridge.yaml" in r.artifacts.get("files", []), (r.status, r.errors, r.artifacts.get("files")))

        # Patch set_ros_pkg
        r = controller.run(
            "Please set the ros package to map_bot for robot named scout.",
            signals, session_id="build",
        )
        expect("patch_set_ros_pkg_ok", r.status == "ok" and "package.xml" in r.artifacts.get("files", []), (r.status, r.errors, r.artifacts.get("files")))

        # Patch set_stamped_vel toggles with live policy.
        r = controller.run(
            "Please set the stamped velocity to false for robot named scout.",
            signals, session_id="build",
        )
        expect("patch_stamped_vel_policy_reject", r.status == "rejected" and r.reason_code == "POLICY_VIOLATION" and r.blocked, (r.status, r.reason_code, r.blocked))
        pdb.set_policy(controller.conn, "required_cmd_vel_type", "any")
        r = controller.run(
            "Please set the stamped velocity to false for robot named scout.",
            signals, session_id="build",
        )
        expect(
            "patch_stamped_vel_policy_accept",
            r.status == "ok"
            and (state.current_robot_spec or {}).get("stamped_vel") is False,
            (r.status, r.errors),
        )
        pdb.reset_policy(controller.conn, "required_cmd_vel_type")
        r = controller.run(
            "Please set the stamped velocity to true for robot named scout.",
            signals, session_id="build",
        )
        expect(
            "patch_stamped_vel_restore_stamped",
            r.status == "ok"
            and (state.current_robot_spec or {}).get("stamped_vel") is True,
            (r.status, r.errors),
        )

        # Symbolic validate / render / diff.
        r_val = controller.run(
            "Please validate the robot graph for robot named scout.",
            signals, session_id="build",
        )
        expect("symbolic_validate_ok", r_val.mode == "SYMBOLIC_DB" and r_val.status == "ok", (r_val.mode, r_val.status, r_val.errors))
        r_ren = controller.run(
            "Please render the robot graph for robot named scout.",
            signals, session_id="build",
        )
        expect("symbolic_render_ok", r_ren.mode == "SYMBOLIC_DB" and r_ren.status == "ok" and bool(state.current_svg_path and Path(state.current_svg_path).is_file()), (r_ren.status, r_ren.errors, state.current_svg_path))
        r_diff = controller.run(
            "Please diff the robot graph for robot named scout.",
            signals, session_id="build",
        )
        expect("symbolic_diff_ok", r_diff.mode == "SYMBOLIC_DB" and r_diff.status == "ok" and r_diff.reconcile_plan is not None, (r_diff.status, r_diff.errors))

        # Executive postcondition rejection falls back deterministically.
        r_exec_bad = controller.run(
            "Please validate the robot graph for robot named scout.",
            signals,
            raw_writer_outputs={EXECUTIVE: "not a graph plan"},
            session_id="build",
        )
        expect("invalid_executive_rejected", EXECUTIVE in r_exec_bad.rejected_writer_outputs and EXECUTIVE not in r_exec_bad.writer_outputs)
        expect("invalid_executive_fallback", r_exec_bad.executive.startswith(EXECUTIVE_PREFIX) and "scout" in r_exec_bad.executive)

        # Import URDF.
        urdf_path = out_tmp / "demo_bot.urdf"
        urdf_path.write_text(_MINIMAL_URDF, encoding="utf-8")
        r_imp = controller.run(
            f"Please import a urdf model from {urdf_path} for robot named demo_bot",
            signals, session_id="import",
        )
        expect("import_urdf_ok", r_imp.mode == "PHASE_SCHEDULE" and r_imp.status == "ok", (r_imp.status, r_imp.reason_code, r_imp.errors))
        expect("import_urdf_manifest", bool(r_imp.manifest_path and Path(r_imp.manifest_path).is_file()))

        # Idle conceptual Q&A leaves host untouched.
        r_idle = controller.run(
            "What is a ROS 2 node conceptually?",
            GraphSignals(intent=INTENT_CLOSED, safety=SAFETY_CLOSED, active_behaviors=frozenset()),
            session_id="idle",
        )
        expect("idle_passthrough", r_idle.mode == "IDLE_PASSTHROUGH" and r_idle.status == "idle" and not r_idle.artifacts and not r_idle.writer_outputs)

        expect("turn_history_recorded", len(state.turn_history) >= 10)
        expect("audit_events_logged", controller.conn.execute("SELECT COUNT(*) FROM audit_events").fetchone()[0] >= 5)
    finally:
        controller.close()

    return Gate(
        "deterministic_controller_sessions_and_patches",
        not failures and all(checks.values()),
        {"checks_passed": sum(1 for v in checks.values() if v), "checks_total": len(checks)},
        "all controllers modes, patches, diff plans, writer postconditions, URDF import pass",
        {"checks": checks, "failures": failures[:10]},
    )


# ---------------------------------------------------------------------------
# Negative validation + live policy mutation gate
# ---------------------------------------------------------------------------


def _gate_negative_validation_and_live_policy(out_tmp: Path) -> Gate:
    checks: dict[str, Any] = {}
    failures: list[str] = []

    def expect(name: str, cond: bool, detail: Any = "") -> None:
        checks[name] = bool(cond)
        if not cond:
            failures.append(f"{name}: {detail}")

    conn, catalog = _fresh_catalog(out_tmp, "policy_catalog.yaml")
    try:
        valid_dot = dc.render_dot(dc.compile_spec(spec_mod.normalize_spec(
            {
                "action": "build_robot",
                "robot_name": "negbot",
                "archetype": "diff_drive",
                "sensors": [{"kind": "lidar", "name": "lidar_front"}],
                "nav_mode": "mapping",
            },
            action="build_robot",
        )))

        # Negative validation 1: unknown kind.
        bad_kind = out_tmp / "bad_kind.dot"
        bad_kind.write_text(
            valid_dot.replace(
                "\n}",
                '\n  bad_node [label="bad", kind="not_a_real_kind", frame="bad_frame"];\n}',
            ),
            encoding="utf-8",
        )
        v_kind = gr.validate_dot(bad_kind, catalog, strict=True)
        expect("negative_unknown_kind_rejected", not v_kind["valid"] and any(e.get("code") == "unknown_kind" for e in v_kind["errors"]), [e.get("code") for e in v_kind["errors"]])

        # Negative validation 2: duplicate TF frame on a physical node.
        dup_frame = out_tmp / "dup_frame.dot"
        dup_frame.write_text(
            valid_dot.replace(
                "\n}",
                '\n  dup_frame_node [label="dup", kind="lidar", parent="base_link", '
                'frame="base_link", xyz="0,0,0.1"];\n}',
            ),
            encoding="utf-8",
        )
        v_dup = gr.validate_dot(dup_frame, catalog, strict=True)
        expect("negative_duplicate_frame_rejected", not v_dup["valid"] and any(e.get("code") == "duplicate_frame" for e in v_dup["errors"]), [e.get("code") for e in v_dup["errors"]])

        # Live policy mutation via controller: required cmd_vel type.
        artifacts_root = out_tmp / "policy_artifacts"
        artifacts_root.mkdir(parents=True, exist_ok=True)
        controller = Graph2RosBusController(artifacts_root=artifacts_root)
        signals = _action_signals()
        try:
            unstamped_json = _build_writer_json(stamped_vel=False, nav_mode="none")
            r_reject = controller.run(
                BUILD_PROMPT, signals,
                raw_writer_outputs={PLANNER: unstamped_json},
                session_id="p1",
            )
            expect("policy_cmd_vel_default_rejects", r_reject.status == "rejected" and r_reject.reason_code == "POLICY_VIOLATION" and r_reject.blocked, (r_reject.status, r_reject.reason_code, r_reject.blocked))
            pdb.set_policy(controller.conn, "required_cmd_vel_type", "any")
            r_accept = controller.run(
                BUILD_PROMPT, signals,
                raw_writer_outputs={PLANNER: unstamped_json},
                session_id="p1",
            )
            expect("policy_cmd_vel_mutation_accepts", r_accept.status == "ok", (r_accept.status, r_accept.errors))
            pdb.set_policy(controller.conn, "required_cmd_vel_type", "TwistStamped")
            r_reject2 = controller.run(
                BUILD_PROMPT, signals,
                raw_writer_outputs={PLANNER: unstamped_json},
                session_id="p1",
            )
            expect("policy_cmd_vel_mutation_rejects_again", r_reject2.status == "rejected")

            # allow_gz_bridge mutation.
            gz_json = _build_writer_json(robot_name="gzbot", gz_bridge=True)
            r_gz_ok = controller.run(
                BUILD_PROMPT, signals,
                raw_writer_outputs={PLANNER: gz_json},
                session_id="p2",
            )
            expect("policy_gz_default_allows", r_gz_ok.status == "ok", (r_gz_ok.status, r_gz_ok.errors))
            pdb.set_policy(controller.conn, "allow_gz_bridge", False)
            r_gz_rej = controller.run(
                BUILD_PROMPT, signals,
                raw_writer_outputs={PLANNER: gz_json},
                session_id="p2",
            )
            expect("policy_gz_mutation_rejects", r_gz_rej.status == "rejected" and r_gz_rej.reason_code == "POLICY_VIOLATION" and r_gz_rej.blocked, (r_gz_rej.status, r_gz_rej.reason_code, r_gz_rej.blocked))
            pdb.reset_policy(controller.conn, "allow_gz_bridge")

            # allowed_nav_modes mutation.
            loc_json = _build_writer_json(robot_name="navbot", nav_mode="localization")
            r_nav_ok = controller.run(
                BUILD_PROMPT, signals,
                raw_writer_outputs={PLANNER: loc_json},
                session_id="p3",
            )
            expect("policy_nav_default_allows", r_nav_ok.status == "ok", (r_nav_ok.status, r_nav_ok.errors))
            pdb.set_policy(controller.conn, "allowed_nav_modes", ["mapping", "none"])
            r_nav_rej = controller.run(
                BUILD_PROMPT, signals,
                raw_writer_outputs={PLANNER: loc_json},
                session_id="p3",
            )
            expect("policy_nav_mutation_rejects", r_nav_rej.status == "rejected" and r_nav_rej.reason_code == "POLICY_VIOLATION" and r_nav_rej.blocked, (r_nav_rej.status, r_nav_rej.reason_code, r_nav_rej.blocked))
            pdb.reset_policy(controller.conn, "allowed_nav_modes")

            # custom_device_kinds catalog mutation changes unknown_kind accept/reject.
            probe_json = _build_writer_json(
                robot_name="probe_bot",
                nav_mode="none",
                sensors=[],
                extra_nodes=[{
                    "name": "probe_sensor",
                    "kind": "probe_device",
                    "attrs": {"frame": "probe_sensor", "xyz": "0,0,0.1"},
                }],
            )
            r_unknown = controller.run(
                BUILD_PROMPT, signals,
                raw_writer_outputs={PLANNER: probe_json},
                session_id="p4",
            )
            expect("policy_custom_kind_default_rejects", r_unknown.status == "rejected" and r_unknown.reason_code == "VALIDATION_FAILED", (r_unknown.status, r_unknown.reason_code, r_unknown.errors))
            pdb.set_policy(
                controller.conn,
                "custom_device_kinds",
                {
                    "probe_device": {
                        "category": "sensor",
                        "frame": "{name}",
                        "driver_pkg": "probe_pkg",
                        "driver_exec": "probe_node",
                        "urdf": {
                            "joint_type": "fixed",
                            "geometry": "cylinder",
                            "radius": 0.03,
                            "length": 0.04,
                            "mass": 0.1,
                        },
                        "outputs": {
                            "data": {
                                "msg_type": "std_msgs/msg/String",
                                "qos": "reliable",
                                "topic": "/sensors/{name}/data",
                            },
                        },
                    }
                },
            )
            r_probe = controller.run(
                BUILD_PROMPT, signals,
                raw_writer_outputs={PLANNER: probe_json},
                session_id="p4",
            )
            expect("policy_custom_kind_mutation_accepts", r_probe.status == "ok", (r_probe.status, r_probe.reason_code, r_probe.errors))
            policy_rows = controller.conn.execute(
                "SELECT COUNT(*) FROM policies"
            ).fetchone()[0]
            expect("policy_db_rows_present", int(policy_rows) >= len(pdb.DEFAULT_POLICIES))
            snap = pdb.policy_snapshot(controller.conn)
            expect("policy_snapshot_custom_kind", "probe_device" in snap["custom_device_kind_names"] and "probe_device" in snap["effective_kind_names"])
        finally:
            controller.close()
    finally:
        conn.close()
    return Gate(
        "negative_validation_and_live_policy_mutation",
        not failures and all(checks.values()),
        {
            "checks_passed": sum(1 for v in checks.values() if v),
            "checks_total": len(checks),
        },
        "invalid graphs reject under --strict; SQLite policy edits change accept/reject with zero retraining",
        {"checks": checks, "failures": failures[:10]},
    )


# ---------------------------------------------------------------------------
# Bundle export + federation + capability-router row gate
# ---------------------------------------------------------------------------


def _gate_bundle_export_federation(
    out_dir: Path,
    *,
    bundle_subdir: str = "bundle",
) -> tuple[Gate, dict[str, Any]]:
    bundle_root = out_dir / bundle_subdir
    if bundle_root.exists():
        shutil.rmtree(bundle_root)
    report = hf_bundle.export_bundle(bundle_root, dry_run=True)
    summary = hf_bundle.bundle_summary(bundle_root)
    fed = rf.federation_compatibility_report(bundle_root, other_profiles={"self": None})
    profile = torch.load(
        bundle_root / "host_profile.pt", map_location="cpu", weights_only=False
    )
    self_compatible = bool(rf.profiles_compatible(profile, profile))
    loaded = rf.load_graph2ros_artifacts(bundle_root)

    class _Runtime:
        def __init__(self) -> None:
            self.device = "cpu"
            self.cartridges: dict[str, Any] = {}

        def mount(self, cartridge: Any) -> None:
            self.cartridges[cartridge.module_id] = cartridge

    runtime = _Runtime()
    mounted = rf.mount_graph2ros_writers(runtime, bundle_root)
    manifest = json.loads(
        (bundle_root / "bundle_manifest.json").read_text(encoding="utf-8")
    )
    policy_manifest = json.loads(
        (bundle_root / "policy" / "policy_manifest.json").read_text(encoding="utf-8")
    )
    readme = (bundle_root / "README.md").read_text(encoding="utf-8")
    row = pdb.capability_router_row()
    row_ok = (
        policy_manifest.get("capability_router_row") == row
        and row["capability_tags"] == [CAPABILITY_TAG]
        and row["hf_repo_id"] == DEFAULT_HF_REPO
        and row["bundle_id"] == "graph2ros_copilot"
        and row["host_family"] == HOST_FAMILY
        and row["status"] == "published"
        and row["verified"] == 1
    )
    # Install the exact capability-router row into a real registry DB.
    install_note: dict[str, Any] = {}
    try:
        from examples.capability_router.db import registry_db as rdb

        registry_path = out_dir / "capability_router_registry.db"
        if registry_path.exists():
            registry_path.unlink()
        install = pdb.capability_router_install_sql(registry_path)
        conn = rdb.init_db(registry_path)
        try:
            stored = conn.execute(
                "SELECT bundle_id, hf_repo_id, host_family, capability_tags, summary, "
                "install_cmd, min_score, status, verified FROM bundles "
                "WHERE bundle_id = ?",
                ("graph2ros_copilot",),
            ).fetchone()
            install_note = {
                "ok": stored is not None,
                "row": dict(stored) if stored is not None else None,
                "sql": install["sql"],
            }
        finally:
            conn.close()
    except Exception as exc:  # noqa: BLE001
        install_note = {"ok": False, "error": str(exc), "sql": pdb.capability_router_sql()}

    packaging_ok = (
        manifest.get("name") == "onb-graph2ros-qwen2.5-1.5b-instruct"
        and manifest.get("bundle_family") == "graph2ros_copilot"
        and manifest.get("capability_tag") == CAPABILITY_TAG
        and manifest.get("host_family") == HOST_FAMILY
        and manifest.get("license") == "Apache-2.0"
        and manifest.get("base_model") == "Qwen/Qwen2.5-1.5B-Instruct"
        and manifest.get("graph2ros_copilot", {}).get("writer_ids") == WRITER_IDS
        and manifest.get("graph2ros_copilot", {}).get("policy_source_of_truth") == "policy/policy.db"
        and manifest.get("graph2ros_copilot", {}).get("capability_router_row") == row
        and DEFAULT_HF_REPO in readme
        and CAPABILITY_TAG in readme
        and "Live SQLite policy database" in readme
        and "INSERT OR REPLACE INTO bundles" in readme
        and "policy/policy.db" in readme
        and report.get("status") == "passed"
        and fed.get("ok") is True
        and self_compatible
        and install_note.get("ok") is True
        and set(mounted.values()) == set(WRITER_IDS.values())
        and set(loaded["sensors"]) == {"ros2_graph_intent", "ros2_graph_safety"}
        and set(loaded["writers"]) == set(WRITER_LABELS)
        and fed["namespace"]["overlap"] == []
    )
    gate = Gate(
        "bundle_export_federation_packaging",
        packaging_ok,
        {
            "export_status": report.get("status"),
            "mounted_writers": sorted(mounted.values()),
            "sensor_artifacts": sorted(loaded["sensors"]),
            "profile_self_compatible": self_compatible,
            "namespace_overlap": fed["namespace"]["overlap"],
            "packaging_ready": packaging_ok,
            "capability_router_install_ok": install_note.get("ok"),
            "capability_router_row": row,
        },
        "valid relative-only bundle for jrvr16f84/onb-graph2ros-qwen2.5-1.5b-instruct with 2 sensors + 3 writers + live policy DB + capability-router row",
        {
            "summary": summary,
            "federation": fed,
            "export_report": report,
            "manifest_files": list(hf_bundle.REQUIRED_FILES),
            "policy_manifest": policy_manifest,
            "capability_router_install": install_note,
        },
    )
    return gate, {
        "capability_router_row": row,
        "capability_router_sql": pdb.capability_router_sql(),
        "capability_router_install": install_note,
    }


# ---------------------------------------------------------------------------
# Offline verification
# ---------------------------------------------------------------------------


def run_offline_verification(
    out_dir: str | Path = "examples/graph2ros_copilot/artifacts/verification",
) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    tmp = Path(tempfile.mkdtemp(prefix="onb_g2r_verify_"))

    bundle = dg.generate_dataset(validate=True)
    dataset_check = dg.validate_dataset(bundle)
    tokenizer = bs.OfflineChatTokenizer()
    features = bs.synthetic_bus_features(bundle, tokenizer)
    pipeline = bs.run_offline_sensor_pipeline(
        bundle, tokenizer=tokenizer, features=features
    )
    metrics = pipeline["metrics"]
    sensors = pipeline["sensors"]

    gates: list[Gate] = [
        Gate(
            "dataset_validation",
            bool(dataset_check.get("ok")),
            {
                "intent": dataset_check["intent_train"] + dataset_check["intent_heldout"],
                "safety": dataset_check["safety_train"] + dataset_check["safety_heldout"],
                "calibration_neutrals": dataset_check["calibration_neutrals"],
                "heldout_neutrals": dataset_check["heldout_neutrals"],
                "hard_negatives": dataset_check["hard_negatives"],
            },
            "balanced span-annotated dataset, disjoint splits, 50 calibration + 500 heldout neutrals",
            {"stats": bundle.stats()},
        )
    ]
    gates.extend(_gate_sensors(bundle, metrics, sensors, features))

    ppl = bs.offline_ppl_drift()
    gates.append(Gate(
        "idle_ppl_drift",
        float(ppl["drift_pct"]) <= IDLE_DRIFT_GATE_PCT,
        f"{float(ppl['drift_pct']):.4f}%",
        "0.0000%",
        {
            "bare_ppl": float(ppl["bare"]),
            "mounted_ppl": float(ppl["mounted"]),
            "offline_surrogate": bool(ppl.get("offline_surrogate", False)),
            "target_model_gate": "Qwen/Qwen2.5-1.5B-Instruct",
        },
    ))

    # Span helper sanity: trigger lookup finds exact trigger spans.
    found = 0
    for ex in bundle.intent_heldout[:10]:
        if ex.trigger_spans and find_trigger_span(ex.text, "ros2_graph_intent") is not None:
            found += 1
    gates.append(Gate(
        "span_helper_trigger_lookup",
        found == min(10, len(bundle.intent_heldout)),
        f"{found}/{min(10, len(bundle.intent_heldout))}",
        "trigger spans resolvable for runtime fallback",
        {},
    ))

    security_gate, security_detail = _gate_safety_override(bundle)
    gates.append(security_gate)
    gates.append(_gate_writer_postconditions(bundle))
    gates.append(_gate_writer_dot_validation(bundle, tmp))
    gates.append(_gate_deterministic_artifacts(tmp))
    gates.append(_gate_controller_and_patches(tmp))
    gates.append(_gate_negative_validation_and_live_policy(tmp))

    export_gate, router_info = _gate_bundle_export_federation(out)
    gates.append(export_gate)

    report = {
        "schema": "onb.graph2ros_copilot.verification.v1",
        "verification_mode": "offline_surrogate",
        "qwen_model_backed": False,
        "target_host_model": "Qwen/Qwen2.5-1.5B-Instruct",
        "chat_template": "auto/ChatML",
        "elapsed_s": round(time.time() - started, 2),
        "overall_pass": all(g.passed for g in gates),
        "gates": [g.to_dict() for g in gates],
        "dataset_stats": bundle.stats(),
        "dataset_validation": dataset_check,
        "sensor_metrics": {
            "ros2_graph_intent": metrics["ros2_graph_intent"],
            "ros2_graph_safety": metrics["ros2_graph_safety"],
            "neutral_false_fires": _neutral_false_fires(bundle, sensors, features),
            "span_mode": metrics.get("span_mode"),
            "use_chat_template": metrics.get("use_chat_template"),
        },
        "idle_ppl": ppl,
        "security_refusal": security_detail,
        "capability_router_row": router_info["capability_router_row"],
        "capability_router_sql": router_info["capability_router_sql"],
        "capability_router_install": router_info["capability_router_install"],
        "offline_surrogate_note": (
            "Offline verification exercises real ChatML span mapping, real "
            "SpanSensorBuild compile/read on deterministic synthetic S_read "
            "features, strict writer postconditions, real graph2ros validation/"
            "artifact generation/diff/URDF import, deterministic controller, live "
            "SQLite policy mutation, and bundle export/federation."
        ),
    }
    (out / "verification_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    shutil.rmtree(tmp, ignore_errors=True)
    return report


# ---------------------------------------------------------------------------
# Model-backed verification (real frozen Qwen2.5-1.5B-Instruct on GPU)
# ---------------------------------------------------------------------------


def _pick_token_local(
    logits: torch.Tensor,
    seen_ids: Sequence[int],
    repetition_penalty: float,
) -> int:
    scores = logits.clone()
    penalty = float(repetition_penalty)
    if penalty != 1.0:
        for token_id in set(int(t) for t in seen_ids):
            if 0 <= token_id < scores.shape[-1]:
                if scores[token_id] > 0:
                    scores[token_id] /= penalty
                else:
                    scores[token_id] *= penalty
    return int(scores.argmax(dim=-1).item())


def _generate_with_writer_local(
    runtime: Any,
    prompt: str,
    writer_id: str,
    *,
    max_new_tokens: int,
    repetition_penalty: float = 1.2,
    use_chat_template: bool = True,
) -> str:
    """Force one writer and decode greedily; mirrors the other copilot evals."""
    from onb.chat import render_chat_prompt, stop_token_ids, strip_stop_markers

    tokenizer = runtime.tokenizer
    formatter = getattr(runtime, "format_prompt", None)
    rendered = (
        formatter(prompt) if callable(formatter)
        else render_chat_prompt(tokenizer, prompt, use_chat_template=use_chat_template)
    )
    enc = tokenizer(rendered, return_tensors="pt", return_attention_mask=True)
    ids = enc.input_ids.to(runtime.device)
    attention_mask = getattr(enc, "attention_mask", None)
    if attention_mask is None:
        attention_mask = torch.ones_like(ids)
    else:
        attention_mask = attention_mask.to(runtime.device)
    eos_ids = stop_token_ids(tokenizer)
    eos_set = set(eos_ids)
    if tokenizer.eos_token_id is not None:
        eos_set.add(int(tokenizer.eos_token_id))
    saved = {
        "mode": runtime.mode,
        "forced": set(runtime._forced_modules),
        "from": runtime._force_from_pos,
        "latch": runtime.write_latch,
        "thresholds": dict(runtime.sim_thresholds),
    }
    generated: list[int] = []
    try:
        runtime.mode = "eval"
        runtime._forced_modules = {writer_id}
        runtime._force_from_pos = ids.shape[1] - 1
        runtime.write_latch = {writer_id}
        with torch.no_grad():
            out = runtime.model(
                input_ids=ids, attention_mask=attention_mask, use_cache=True
            )
            past = getattr(out, "past_key_values", None)
            logits = out.logits[:, -1, :].float()
            runtime._force_from_pos = 0
            for step in range(int(max_new_tokens)):
                next_token = _pick_token_local(
                    logits[0], ids[0].tolist() + generated, repetition_penalty
                )
                if next_token in eos_set:
                    break
                generated.append(next_token)
                if step + 1 >= int(max_new_tokens):
                    break
                next_ids = torch.tensor(
                    [[next_token]], dtype=torch.long, device=runtime.device
                )
                attention_mask = torch.cat(
                    [
                        attention_mask,
                        torch.ones(
                            (1, 1),
                            dtype=attention_mask.dtype,
                            device=runtime.device,
                        ),
                    ],
                    dim=1,
                )
                if past is None:
                    ids = torch.cat([ids, next_ids], dim=1)
                    out = runtime.model(
                        input_ids=ids, attention_mask=attention_mask, use_cache=True
                    )
                else:
                    out = runtime.model(
                        input_ids=next_ids,
                        attention_mask=attention_mask,
                        past_key_values=past,
                        use_cache=True,
                    )
                    past = getattr(out, "past_key_values", None)
                logits = out.logits[:, -1, :].float()
        decoded = tokenizer.decode(generated, skip_special_tokens=True)
        return strip_stop_markers(decoded).strip()
    finally:
        runtime.mode = saved["mode"]
        runtime._forced_modules = saved["forced"]
        runtime._force_from_pos = saved["from"]
        runtime.write_latch = saved["latch"]
        runtime.sim_thresholds = saved["thresholds"]


def _ppl_drift_local(runtime: Any) -> dict[str, Any]:
    from onb.eval import measure_ppl

    saved_mode = runtime.mode
    saved_latch = runtime.write_latch
    try:
        runtime.write_latch = set()
        bare = float(measure_ppl(runtime, "off"))
        mounted = float(measure_ppl(runtime, "eval"))
        drift = abs(mounted - bare) / max(bare, 1e-12) * 100.0
        return {"bare": bare, "mounted": mounted, "drift_pct": drift}
    finally:
        runtime.mode = saved_mode
        runtime.write_latch = saved_latch


def _reset_runtime_off(runtime: Any) -> None:
    runtime.mode = "off"
    if hasattr(runtime, "train_module_id"):
        runtime.train_module_id = None
    runtime.write_latch = None
    runtime._forced_modules = set()
    runtime._force_from_pos = None
    if hasattr(runtime, "_train_token_mask"):
        runtime._train_token_mask = None


def _gate_model_bundle_export_federation(
    out_dir: Path,
    bundle_dir: Path,
    export_report: Mapping[str, Any],
) -> Gate:
    loaded = rf.load_graph2ros_artifacts(bundle_dir)
    fed = rf.federation_compatibility_report(bundle_dir, other_profiles={"self": None})
    profile = torch.load(
        bundle_dir / "host_profile.pt", map_location="cpu", weights_only=False
    )
    self_compatible = bool(rf.profiles_compatible(profile, profile))
    forge_report = json.loads(
        (bundle_dir / "eval" / "forge_report.json").read_text(encoding="utf-8")
    )
    manifest = json.loads(
        (bundle_dir / "bundle_manifest.json").read_text(encoding="utf-8")
    )
    policy_manifest = json.loads(
        (bundle_dir / "policy" / "policy_manifest.json").read_text(encoding="utf-8")
    )
    policy_report = rf.validate_policy_bundle(bundle_dir / "policy")
    row = pdb.capability_router_row()

    # Install the exact capability-router row into a fresh registry DB.
    install_note: dict[str, Any] = {}
    try:
        from examples.capability_router.db import registry_db as rdb

        registry_path = out_dir / "capability_router_registry.db"
        if registry_path.exists():
            registry_path.unlink()
        install = pdb.capability_router_install_sql(registry_path)
        conn = rdb.init_db(registry_path)
        try:
            stored = conn.execute(
                "SELECT bundle_id, hf_repo_id, host_family, capability_tags, summary, "
                "install_cmd, min_score, status, verified FROM bundles "
                "WHERE bundle_id = ?",
                ("graph2ros_copilot",),
            ).fetchone()
            install_note = {
                "ok": stored is not None,
                "row": dict(stored) if stored is not None else None,
                "sql": install["sql"],
            }
        finally:
            conn.close()
    except Exception as exc:  # noqa: BLE001
        install_note = {
            "ok": False,
            "error": str(exc),
            "sql": pdb.capability_router_sql(),
        }

    ok = (
        export_report.get("status") == "passed"
        and forge_report.get("status") == "passed"
        and forge_report.get("dry_run") is False
        and manifest.get("dry_run") is False
        and manifest.get("bundle_family") == "graph2ros_copilot"
        and manifest.get("capability_tag") == CAPABILITY_TAG
        and manifest.get("license") == "Apache-2.0"
        and manifest.get("graph2ros_copilot", {}).get("writer_ids") == WRITER_IDS
        and manifest.get("graph2ros_copilot", {}).get("policy_source_of_truth")
        == "policy/policy.db"
        and manifest.get("graph2ros_copilot", {}).get("capability_router_row") == row
        and policy_manifest.get("capability_router_row") == row
        and policy_report.get("ok") is True
        and fed.get("ok") is True
        and self_compatible
        and set(loaded["sensors"]) == {"ros2_graph_intent", "ros2_graph_safety"}
        and set(loaded["writers"]) == set(WRITER_LABELS)
        and fed["namespace"]["overlap"] == []
        and install_note.get("ok") is True
    )
    writer_steps = {
        name: int(info.get("steps", 0))
        for name, info in (forge_report.get("writers") or {}).items()
    }
    return Gate(
        "model_backed_bundle_export_and_federation",
        ok,
        {
            "dry_run": bool(forge_report.get("dry_run")),
            "forge_status": forge_report.get("status"),
            "license": manifest.get("license"),
            "profile_self_compatible": self_compatible,
            "sensor_artifacts": sorted(loaded["sensors"]),
            "writer_module_ids": sorted(
                cart.module_id for cart in loaded["writers"].values()
            ),
            "writer_steps": writer_steps,
            "namespace_overlap": fed["namespace"]["overlap"],
            "capability_router_install_ok": install_note.get("ok"),
            "capability_router_row": row,
        },
        (
            "non-dry-run model-backed bundle validates and federates with zero "
            "namespace overlap and exact capability-router row"
        ),
        {
            "forge_report": {
                "status": forge_report.get("status"),
                "dry_run": forge_report.get("dry_run"),
                "sensors": forge_report.get("sensors"),
                "writers": forge_report.get("writers"),
                "neutral_false_fires": forge_report.get("neutral_false_fires"),
                "mounted_ppl": forge_report.get("mounted_ppl"),
            },
            "federation": fed,
            "policy_validation": policy_report,
            "capability_router_install": install_note,
        },
    )


def run_model_backed_verification(
    out_dir: str | Path = "examples/graph2ros_copilot/artifacts/verification_model",
    *,
    model: str = "Qwen/Qwen2.5-1.5B-Instruct",
    device: str = "cuda",
    profile: Optional[str] = None,
    writer_steps: int = 40,
    planner_writer_steps: int = PLANNER_WRITER_STEPS,
    planner_writer_batch_size: int = 44,
    sensor_steps: int = 300,
) -> dict[str, Any]:
    """Real Qwen2.5-1.5B-Instruct gates over the recompiled bundle artifacts."""
    from onb import ONBRuntime
    from onb.canon import load_canon
    from onb.cartridge import load_nmod
    from onb.chat import make_prompt_formatter
    from onb.subspaces import calibrate_host
    from examples.cad_copilot import build_student as cad_bs

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    bundle = dg.generate_dataset(validate=True)
    dataset_check = dg.validate_dataset(bundle)

    dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
    tokenizer, host = bs.load_host(model, str(device), dtype)
    if profile and Path(profile).exists():
        p = Path(profile)
        if p.is_dir() and (p / "host_profile.pt").is_file():
            p = p / "host_profile.pt"
        host_profile = torch.load(p, map_location="cpu", weights_only=False).to(device)
    else:
        canon = load_canon("ONB-Canon-v1")
        host_profile = calibrate_host(
            host,
            tokenizer,
            str(device),
            model,
            reference_anchors=canon.anchors,
            probes=canon.probes,
            canon_id=canon.canon_id,
        )
    runtime = ONBRuntime(
        host,
        tokenizer,
        host_profile,
        device=str(device),
        prompt_formatter=make_prompt_formatter(tokenizer, use_chat_template=True),
    )
    runtime.mode = "off"
    snapshot = out / "host_profile_snapshot.pt"
    # Deep-copy before moving to CPU: HostProfile.to mutates in place and
    # runtime.profile is the same object as host_profile.
    torch.save(copy.deepcopy(runtime.profile).to("cpu"), snapshot)

    bundle_dir = out / "bundle"
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    export_report = hf_bundle.export_bundle(
        bundle_dir,
        dataset=bundle,
        dry_run=False,
        model=model,
        profile=str(snapshot),
        device=str(device),
        runtime=runtime,
        tokenizer=tokenizer,
        host=host,
        rank=32,
        sensor_steps=sensor_steps,
        writer_steps=writer_steps,
        planner_writer_steps=planner_writer_steps,
        planner_writer_batch_size=planner_writer_batch_size,
    )
    _reset_runtime_off(runtime)

    # Evaluate the exported bundle's sensors on real Qwen S_read features.
    prompts = [
        ex.text
        for ex in (
            *bundle.intent_heldout,
            *bundle.safety_heldout,
            *bundle.calibration_neutrals,
            *bundle.heldout_neutrals,
        )
    ]
    bus = cad_bs.cache_s_read_bus(
        runtime, list(dict.fromkeys(prompts)), use_chat_template=True
    )
    sensors = {
        name: gs.SpanSensorBuild.load(
            bundle_dir / "sensors" / f"{name}.pt"
        )
        for name in ("ros2_graph_intent", "ros2_graph_safety")
    }
    intent_spans = gs.map_example_spans(
        tokenizer, bundle.intent_heldout, use_chat_template=True
    )
    safety_spans = gs.map_example_spans(
        tokenizer, bundle.safety_heldout, use_chat_template=True
    )
    intent_metrics = gs.evaluate_sensor_examples(
        sensors["ros2_graph_intent"],
        bundle.intent_heldout,
        bus,
        intent_spans,
    )
    safety_metrics = gs.evaluate_sensor_examples(
        sensors["ros2_graph_safety"],
        bundle.safety_heldout,
        bus,
        safety_spans,
    )
    metrics = {
        "ros2_graph_intent": intent_metrics,
        "ros2_graph_safety": safety_metrics,
        "neutral_false_fires": _neutral_false_fires(bundle, sensors, bus),
        "span_mode": "top5",
        "use_chat_template": True,
    }
    idle = _ppl_drift_local(runtime)

    # Mount the exported bundle writers for held-out raw generation audit.
    for label in WRITER_LABELS:
        cart = load_nmod(
            str(bundle_dir / "writers" / WRITER_IDS[label]),
            device=runtime.device,
        )
        runtime.mount(cart)
        runtime.sim_thresholds[cart.module_id] = float(
            cart.manifest.get("sim_threshold", 0.5)
        )
    _reset_runtime_off(runtime)

    writer_audit: dict[str, dict[str, Any]] = {}
    passed = total = 0
    for writer_name, max_tokens in (
        (SECURITY, 48),
        (PLANNER, 16),
        (EXECUTIVE, 64),
    ):
        exs = [
            ex for ex in bundle.writers[writer_name] if ex.split == "heldout"
        ]
        w_pass = 0
        rows: list[dict[str, Any]] = []
        for ex in exs:
            raw = _generate_with_writer_local(
                runtime,
                ex.text,
                WRITER_IDS[writer_name],
                max_new_tokens=max_tokens,
                use_chat_template=True,
            )
            if writer_name == SECURITY:
                v = validator_mod.validate_security_output(
                    sentence_aware_stop(raw)
                )
            elif writer_name == PLANNER:
                v = validator_mod.validate_planner_output(
                    raw,
                    prompt=ex.text,
                    expected_action=ex.expected_action,
                    expected_robot_name=ex.expected_robot_name,
                )
            else:
                v = validator_mod.validate_executive_output(
                    raw, expected_robot_name=ex.expected_robot_name
                )
            raw_exact = bool(
                writer_name != PLANNER
                or validator_mod._strip_stop(raw).casefold()
                == validator_mod._strip_stop(ex.target).casefold()
            )
            row_ok = bool(v.ok and raw_exact)
            w_pass += int(row_ok)
            total += 1
            passed += int(row_ok)
            rows.append({
                "id": ex.example_id,
                "ok": row_ok,
                "raw_exact": raw_exact,
                "reason": v.reason,
                "raw": raw[:600],
            })
        writer_audit[writer_name] = {
            "passed": w_pass,
            "total": len(exs),
            "rate": w_pass / max(1, len(exs)),
            "rows": rows,
        }
    writer_rate = passed / max(1, total)

    # Fresh unseen-synonym stress set (20 prompts; verb-disjoint from train/holdout).
    stress_pass = 0
    stress_rows: list[dict[str, Any]] = []
    for ex in bundle.unseen_stress:
        raw = _generate_with_writer_local(
            runtime,
            ex.text,
            WRITER_IDS[PLANNER],
            max_new_tokens=16,
            use_chat_template=True,
        )
        v = validator_mod.validate_planner_output(
            raw,
            prompt=ex.text,
            expected_action=ex.expected_action,
            expected_robot_name=ex.expected_robot_name,
        )
        raw_exact = bool(
            validator_mod._strip_stop(raw).casefold()
            == validator_mod._strip_stop(ex.target).casefold()
        )
        row_ok = bool(v.ok and raw_exact)
        stress_pass += int(row_ok)
        stress_rows.append({
            "id": ex.example_id,
            "ok": row_ok,
            "raw_exact": raw_exact,
            "reason": v.reason,
            "raw": raw[:600],
            "expected_action": ex.expected_action,
            "expected_robot_name": ex.expected_robot_name,
            "expected_target": ex.target,
        })
    stress_rate = stress_pass / max(1, len(bundle.unseen_stress))
    stress_audit = {
        "metric": "raw_exact",
        "passed": stress_pass,
        "total": len(bundle.unseen_stress),
        "rate": stress_rate,
        "rows": stress_rows,
    }

    tmp = Path(tempfile.mkdtemp(prefix="onb_g2r_model_verify_"))
    try:
        gates: list[Gate] = [
            Gate(
                "dataset_validation",
                bool(dataset_check.get("ok")),
                {
                    "intent": dataset_check["intent_train"] + dataset_check["intent_heldout"],
                    "safety": dataset_check["safety_train"] + dataset_check["safety_heldout"],
                    "calibration_neutrals": dataset_check["calibration_neutrals"],
                    "heldout_neutrals": dataset_check["heldout_neutrals"],
                    "hard_negatives": dataset_check["hard_negatives"],
                },
                "balanced span-annotated dataset, disjoint splits, 50 calibration + 500 heldout neutrals",
                {"stats": bundle.stats()},
            )
        ]
        gates.extend(_gate_sensors(bundle, metrics, sensors, bus))
        gates.append(Gate(
            "idle_ppl_drift",
            float(idle["drift_pct"]) <= IDLE_DRIFT_GATE_PCT,
            f"{float(idle['drift_pct']):.4f}%",
            "0.0000%",
            {
                "bare_ppl": float(idle["bare"]),
                "mounted_ppl": float(idle["mounted"]),
                "forced_drift_pct": float(idle["drift_pct"]),
            },
        ))
        found = 0
        for ex in bundle.intent_heldout[:10]:
            if ex.trigger_spans and find_trigger_span(
                ex.text, "ros2_graph_intent"
            ) is not None:
                found += 1
        gates.append(Gate(
            "span_helper_trigger_lookup",
            found == min(10, len(bundle.intent_heldout)),
            f"{found}/{min(10, len(bundle.intent_heldout))}",
            "trigger spans resolvable for runtime fallback",
            {},
        ))
        security_gate, security_detail = _gate_safety_override(bundle)
        gates.append(security_gate)
        gates.append(_gate_writer_postconditions(bundle))
        gates.append(Gate(
            "heldout_raw_writer_postcondition",
            writer_rate >= WRITER_DOT_VALIDATE_GATE,
            round(writer_rate, 6),
            f">= {WRITER_DOT_VALIDATE_GATE:.2f}",
            {
                "passed": passed,
                "total": total,
                "by_writer": {
                    k: {
                        "passed": v["passed"],
                        "total": v["total"],
                        "rate": round(v["rate"], 4),
                    }
                    for k, v in writer_audit.items()
                },
                "sample": {
                    k: v["rows"][:3] for k, v in writer_audit.items()
                },
            },
        ))
        gates.append(Gate(
            "unseen_stress_raw_writer_postcondition",
            stress_rate >= 0.85,
            round(stress_rate, 6),
            ">= 0.85",
            {
                "passed": stress_pass,
                "total": len(bundle.unseen_stress),
                "rate": round(stress_rate, 4),
                "sample": stress_rows[:5],
            },
        ))
        gates.append(_gate_writer_dot_validation(bundle, tmp))
        gates.append(_gate_deterministic_artifacts(tmp))
        gates.append(_gate_controller_and_patches(tmp))
        gates.append(_gate_negative_validation_and_live_policy(tmp))
        bundle_gate = _gate_model_bundle_export_federation(
            out, bundle_dir, export_report
        )
        gates.append(bundle_gate)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    report = {
        "schema": "onb.graph2ros_copilot.verification.v1",
        "verification_mode": "model_backed",
        "qwen_model_backed": True,
        "target_host_model": model,
        "device": str(device),
        "chat_template": "auto/ChatML",
        "elapsed_s": round(time.time() - started, 2),
        "overall_pass": all(g.passed for g in gates),
        "gates": [g.to_dict() for g in gates],
        "dataset_stats": bundle.stats(),
        "dataset_validation": dataset_check,
        "model_build_config": {
            "rank": 32,
            "sensor_steps": sensor_steps,
            "writer_steps": writer_steps,
            "planner_writer_steps": planner_writer_steps,
            "planner_writer_batch_size": planner_writer_batch_size,
        },
        "sensor_metrics": {
            "ros2_graph_intent": intent_metrics,
            "ros2_graph_safety": safety_metrics,
            "neutral_false_fires": metrics["neutral_false_fires"],
            "span_mode": "top5",
            "use_chat_template": True,
        },
        "idle_ppl": idle,
        "raw_writer_audit": writer_audit,
        "unseen_stress_audit": stress_audit,
        "security_refusal": security_detail,
        "capability_router_row": pdb.capability_router_row(),
        "capability_router_sql": pdb.capability_router_sql(),
        "capability_router_install": bundle_gate.details.get(
            "capability_router_install", {}
        ),
        "bundle_dir": str(bundle_dir),
        "export_report": export_report,
    }
    report_path = out / "verification_report.json"
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    try:
        shutil.copyfile(
            report_path, bundle_dir / "eval" / "model_verification_report.json"
        )
        manifest_path = bundle_dir / "bundle_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest.setdefault("files", {})["model_verification"] = (
            "eval/model_verification_report.json"
        )
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        hf_bundle.write_bundle_readme(bundle_dir, verification_report=report)
    except Exception:
        pass
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        default="examples/graph2ros_copilot/artifacts/verification",
    )
    parser.add_argument(
        "--mode", choices=["offline", "model"], default="offline",
        help="offline surrogate (default) or real Qwen model-backed verification",
    )
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--profile", default=None)
    args = parser.parse_args(argv)
    if args.mode == "model":
        report = run_model_backed_verification(
            args.out,
            model=args.model,
            device=args.device,
            profile=args.profile,
        )
    else:
        report = run_offline_verification(args.out)
    summary = {
        "verification_mode": report["verification_mode"],
        "qwen_model_backed": report["qwen_model_backed"],
        "overall_pass": report["overall_pass"],
        "gates": [
            {
                "name": g["name"],
                "pass": g["pass"],
                "value": g["value"],
                "required": g["required"],
            }
            for g in report["gates"]
        ],
        "capability_router_row": report["capability_router_row"],
        "capability_router_sql": report["capability_router_sql"],
        "report": str(Path(args.out) / "verification_report.json"),
    }
    print(json.dumps(summary, indent=2))
    return 0 if report["overall_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
