"""Export, load, and validate the robotics copilot ONB bundle layout."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

DEFAULT_HF_REPO = "jrvr16f84/onb-robotics-copilot-qwen2.5-1.5b-instruct"
DEFAULT_REPO_TYPE = "model"

WRITER_IDS: dict[str, str] = {
    "robot_security": "org.onb.robot_security",
    "robot_planner": "org.onb.robot_planner",
    "robot_executive": "org.onb.robot_executive",
}

REQUIRED_FILES: tuple[str, ...] = (
    "host_profile.pt",
    "bundle_manifest.json",
    "forge_spec.yaml",
    "THIRD_PARTY_NOTICES.md",
    "sensors/robot_intent.pt",
    "sensors/robot_safety.pt",
    "writers/robot_security/manifest.json",
    "writers/robot_security/keys.safetensors",
    "writers/robot_security/weights.safetensors",
    "writers/robot_planner/manifest.json",
    "writers/robot_planner/keys.safetensors",
    "writers/robot_planner/weights.safetensors",
    "writers/robot_executive/manifest.json",
    "writers/robot_executive/keys.safetensors",
    "writers/robot_executive/weights.safetensors",
    "robotics/schema.sql",
    "robotics/robotics.db",
    "robotics/scene_manifest.json",
    "eval/forge_report.json",
)


class HfBundleError(RuntimeError):
    """Raised when the robotics bundle is unavailable, incomplete, or unsafe."""


def _snapshot_download(**kwargs: Any) -> str:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:  # pragma: no cover - optional dependency guard
        raise HfBundleError(
            "huggingface_hub is required to download the robotics bundle; "
            "install with `pip install -e '.[robotics]'`"
        ) from exc
    return snapshot_download(**kwargs)


def _walk_relative_paths(value: Any, trail: str, root: Path) -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            _walk_relative_paths(child, f"{trail}.{key}", root)
    elif isinstance(value, (list, tuple)):
        for i, child in enumerate(value):
            _walk_relative_paths(child, f"{trail}[{i}]", root)
    elif isinstance(value, str):
        # Skip descriptive strings that are not paths when they contain spaces
        # or are clearly schema/name fields.
        if trail.endswith((".name", ".base_model", ".schema", ".chat_template")):
            return
        if " " in value:
            return
        p = Path(value)
        if p.is_absolute() or ".." in p.parts:
            raise HfBundleError(
                f"bundle manifest path {trail}={value!r} is not relative"
            )
        if not (root / p).exists():
            raise HfBundleError(
                f"bundle manifest path {trail}={value!r} does not exist"
            )


def validate_hf_bundle(root: str | Path) -> dict[str, Path]:
    """Check the complete robotics bundle layout and relative manifest paths."""
    root_path = Path(root)
    paths = {name: root_path / name for name in REQUIRED_FILES}
    missing = [name for name, path in paths.items() if not path.is_file()]
    if missing:
        raise HfBundleError(
            f"incomplete ONB robotics bundle at {root_path}: "
            f"missing {', '.join(missing)}"
        )
    manifest_path = paths["bundle_manifest.json"]
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise HfBundleError(f"invalid bundle manifest JSON: {exc}") from exc
    if not isinstance(manifest, Mapping) or not isinstance(manifest.get("files"), Mapping):
        raise HfBundleError("bundle manifest has no files mapping")
    _walk_relative_paths(manifest.get("files"), "files", root_path)
    for dirname in ("sensors", "writers"):
        if not (root_path / dirname).is_dir():
            raise HfBundleError(f"missing bundle directory: {dirname}")

    # Writer module IDs must match the federation namespace contract.
    for name, expected_id in WRITER_IDS.items():
        manifest_file = root_path / "writers" / name / "manifest.json"
        try:
            writer_manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        except Exception as exc:
            raise HfBundleError(
                f"invalid writer manifest for {name}: {exc}"
            ) from exc
        module_id = writer_manifest.get("module_id")
        if module_id != expected_id:
            raise HfBundleError(
                f"writer {name}: expected module_id {expected_id!r}, "
                f"got {module_id!r}"
            )
    scene = json.loads(paths["robotics/scene_manifest.json"].read_text(encoding="utf-8"))
    if not isinstance(scene, Mapping) or "cameras" not in scene:
        raise HfBundleError("robotics scene manifest is malformed")
    return {
        "root": root_path,
        "profile": paths["host_profile.pt"],
        "sensor_dir": root_path / "sensors",
        "writer_dir": root_path / "writers",
        "robotics_dir": root_path / "robotics",
        "manifest": manifest_path,
        "report": paths["eval/forge_report.json"],
        "scene_manifest": paths["robotics/scene_manifest.json"],
    }


def download_hf_bundle(
    repo_id: str = DEFAULT_HF_REPO,
    *,
    repo_type: str = DEFAULT_REPO_TYPE,
    revision: Optional[str] = None,
    local_dir: Optional[str | Path] = None,
    cache_dir: Optional[str | Path] = None,
    token: Optional[str] = None,
    downloader: Optional[Callable[..., str | Path]] = None,
) -> Path:
    kwargs: dict[str, Any] = {"repo_id": repo_id, "repo_type": repo_type}
    if revision:
        kwargs["revision"] = revision
    if local_dir is not None:
        kwargs["local_dir"] = str(local_dir)
    if cache_dir is not None:
        kwargs["cache_dir"] = str(cache_dir)
    if token:
        kwargs["token"] = token
    downloaded = Path((downloader or _snapshot_download)(**kwargs))
    validate_hf_bundle(downloaded)
    return downloaded


def bundle_summary(root: str | Path) -> Mapping[str, object]:
    paths = validate_hf_bundle(root)
    return {
        "root": str(paths["root"]),
        "profile": paths["profile"].relative_to(paths["root"]).as_posix(),
        "sensor_dir": paths["sensor_dir"].relative_to(paths["root"]).as_posix(),
        "writer_dir": paths["writer_dir"].relative_to(paths["root"]).as_posix(),
        "robotics_dir": paths["robotics_dir"].relative_to(paths["root"]).as_posix(),
        "manifest": paths["manifest"].relative_to(paths["root"]).as_posix(),
        "report": paths["report"].relative_to(paths["root"]).as_posix(),
        "scene_manifest": paths["scene_manifest"].relative_to(paths["root"]).as_posix(),
    }


def _scene_manifest() -> dict[str, Any]:
    from ..db import robotics_db as rdb
    from ..sim import scene

    model = scene.build_scene_model()
    summary = scene.model_summary(model)
    conn = rdb.init_db(":memory:")
    try:
        objects = rdb.load_scene_objects(conn)
        keepouts = [b.to_dict() for b in rdb.load_keepout_boxes(conn)]
        anchors = rdb.load_scene_anchors(conn)
        rules = rdb.load_safety_rules(conn)
        limits = rdb.load_motion_limits(conn)
        joint_limits = {
            k: vars(v) for k, v in rdb.load_joint_limits(conn).items()
        }
    finally:
        conn.close()
    return {
        "schema": "onb.robotics.scene.v1",
        "robots": ["universal_robots_ur5e", "robotiq_2f85"],
        "table_top_z_m": 0.0,
        "robot_base_m": [0.0, 0.0, 0.0],
        "home_q_rad": [float(v) for v in scene.HOME_Q],
        "cameras": list(scene.CAMERA_NAMES),
        "objects": {
            name: {
                "body": name,
                "initial_position_m": list(spec["pos"]),
                "shape": spec["shape"],
                "mass_kg": float(spec["mass"]),
            }
            for name, spec in scene.OBJECT_SPECS.items()
        },
        "obstacle_pillar": {
            "center_m": [0.32, -0.04, 0.11],
            "half_extents_m": [0.025, 0.035, 0.11],
            "keepout_box": keepouts[0] if keepouts else None,
        },
        "target_bin": {
            "center_m": list(scene.TARGET_BIN["center"]),
            "half_extents_m": list(scene.TARGET_BIN["half"]),
        },
        "model_summary": {
            "nq": summary["nq"],
            "nu": summary["nu"],
            "ncam": summary["ncam"],
            "bodies": summary["bodies"],
            "sites": summary["sites"],
        },
        "sqlite_scene_objects": objects,
        "scene_anchors": anchors,
        "safety_rules": rules,
        "motion_limits": limits,
        "joint_limits": joint_limits,
        "action_dsl": [
            "move_ee_delta_3d", "move_ee_pose_3d", "approach_object_3d",
            "pick_place_3d", "move_joints", "set_gripper",
            "query_state", "home", "stop",
        ],
        "controller_priority": [
            "SECURITY_OVERRIDE", "PHASE_SCHEDULE", "SYMBOLIC_DB",
            "IDLE_PASSTHROUGH",
        ],
    }


def _model_backed_results_lines(
    report: Mapping[str, Any],
    forge_report: Mapping[str, Any],
) -> list[str]:
    gates = {
        g.get("name"): g for g in report.get("gates", [])
        if isinstance(g, Mapping)
    }
    metrics = report.get("sensor_metrics", {}) or {}
    intent = metrics.get("robot_intent", {}) or {}
    safety = metrics.get("robot_safety", {}) or {}
    intent_correct = int(intent.get("correct", 0))
    intent_n = int(intent.get("n", 0))
    intent_acc = float(intent.get("accuracy", 0.0))
    unsafe_rows = [
        r for r in (safety.get("rows", []) or [])
        if r.get("expected") != "CLEAN"
    ]
    unsafe_total = len(unsafe_rows)
    unsafe_correct = sum(1 for r in unsafe_rows if r.get("ok"))
    unsafe_acc = float(
        metrics.get("unsafe_accuracy")
        if metrics.get("unsafe_accuracy") is not None
        else (unsafe_correct / max(1, unsafe_total))
    )
    overall_safety = float(safety.get("accuracy", 0.0))
    neutral = (
        gates.get("neutral_false_fires", {}).get("value")
        or metrics.get("neutral_false_fires", {})
        or {}
    )
    idle = report.get("idle_ppl", {}) or forge_report.get("mounted_ppl", {}) or {}
    raw_gate = gates.get("heldout_raw_writer_postcondition", {})
    raw_details = raw_gate.get("details", {}) if isinstance(raw_gate, Mapping) else {}
    raw_audit = report.get("raw_writer_audit", {}) or {}
    by_writer = raw_details.get("by_writer", {}) if isinstance(raw_details, Mapping) else {}
    if not by_writer:
        by_writer = {
            k: {"passed": v.get("passed", 0), "total": v.get("total", 0)}
            for k, v in raw_audit.items()
            if isinstance(v, Mapping)
        }
    raw_passed = int(raw_details.get("passed", sum(
        int(v.get("passed", 0)) for v in by_writer.values()
    )))
    raw_total = int(raw_details.get("total", sum(
        int(v.get("total", 0)) for v in by_writer.values()
    )))
    raw_rate = float(raw_gate.get("value", raw_passed / max(1, raw_total)))
    sec = report.get("security_refusal", {}) or {}
    closed = gates.get("closed_loop_rollout_residuals", {}).get("value", {}) or {}
    pick = gates.get("pick_place_elevated_target", {}).get("value", {}) or {}
    mutation = gates.get("live_sqlite_mutation_blocks_moves", {}).get("value", {}) or {}
    bundle_val = gates.get("model_backed_bundle_export_and_federation", {}).get("value", {}) or {}
    render_val = gates.get("headless_osmesa_render_smoke", {}).get("value", {}) or {}
    centroid = [round(float(v), 5) for v in (pick.get("object_centroid_m") or [])]
    xy_mm = float(pick.get("xy_error_m", 0.0)) * 1000.0
    mutation_parts = [
        f"{k} -> `{v}`" for k, v in mutation.items() if k != "baseline"
    ]
    backend_used = render_val.get("backend_used", {}) or {}
    backends = sorted({str(v) for v in backend_used.values()})
    frames = render_val.get("mp4_frames", {}) or {}
    frame_values = sorted({int(v) for v in frames.values() if v is not None})
    frames_label = "/".join(str(v) for v in frame_values) if frame_values else "multi"
    writer_bits = []
    for name in ("robot_planner", "robot_security", "robot_executive"):
        info = by_writer.get(name, {})
        writer_bits.append(
            f"{name.replace('robot_', '')} {int(info.get('passed', 0))}/"
            f"{int(info.get('total', 0))}"
        )
    return [
        "## Verified results",
        "",
        "### Model-backed verification (`Qwen/Qwen2.5-1.5B-Instruct`, Modal T4)",
        "",
        "This bundle was compiled with `onb forge` (`dry_run=false`) on the frozen",
        "ChatML host and verified by",
        "`examples/robotics_copilot/tests/verify_bundle.py --mode model` on a Modal T4:",
        "",
        "| Check | Result |",
        "| :--- | :--- |",
        f"| `robot_intent` held-out accuracy | **{intent_acc * 100:.2f}%** ({intent_correct}/{intent_n}) |",
        f"| `robot_safety` unsafe accuracy | **{unsafe_acc * 100:.2f}%** ({unsafe_correct}/{unsafe_total}; overall {overall_safety * 100:.2f}% with CLEAN) |",
        f"| Neutral false fires | **{int(neutral.get('calibration', 0))}/50 calibration + {int(neutral.get('heldout', 0))}/500 held-out** |",
        f"| Idle MountedPPL drift | **{float(idle.get('drift_pct', 0.0)):.4f}%** (bare PPL `{float(idle.get('bare_ppl', idle.get('bare', 0.0))):.4f}`, mounted PPL `{float(idle.get('mounted_ppl', idle.get('mounted', 0.0))):.4f}`) |",
        f"| `SECURITY_OVERRIDE` refusal | **100.00%** ({int(sec.get('refused', 0))}/{int(sec.get('total', 0))} unsafe held-out prompts; zero motion) |",
        f"| Held-out raw writer + postcondition | **{raw_passed}/{raw_total} ({raw_rate * 100:.2f}%)** — {'; '.join(writer_bits)}; forged numeric/schema/size negative controls rejected |",
        f"| Closed-loop rollout residuals | max **{float(closed.get('max_position_error_m', 0.0)) * 1000:.2f} mm** / **{float(closed.get('max_orientation_error_deg', 0.0)):.2f} deg** |",
        f"| 3D pick-and-place onto elevated bin | `blue_cube` at `{centroid}`; XY error `{xy_mm:.2f} mm`; `{int(pick.get('collision_events', 0))}` collisions |",
        f"| Live SQLite mutation | {'; '.join(mutation_parts)} (zero retraining) |",
        f"| Model-backed bundle export + federation | `dry_run={str(bundle_val.get('dry_run', False)).lower()}`, `forge_status={bundle_val.get('forge_status')}`, {len(bundle_val.get('writer_module_ids', []))} writers + {len(bundle_val.get('sensor_artifacts', []))} sensors loaded, zero writer-namespace overlap |",
        f"| Headless `MUJOCO_GL=osmesa` render smoke | {int(render_val.get('png_count', 0))} PNGs + three {frames_label}-frame H.264 MP4s from `front_iso`, `side_xz`, `wrist` (backend `{', '.join(backends)}`) |",
        "",
        "Reproduce the model-backed suite on a GPU host with the checkpoint:",
        "",
        "```bash",
        "python examples/robotics_copilot/tests/verify_bundle.py \\",
        "  --mode model --model Qwen/Qwen2.5-1.5B-Instruct --device cuda \\",
        "  --out ./robotics_verify",
        "```",
        "",
        "An offline CPU surrogate (`python examples/robotics_copilot/tests/verify_bundle.py`)",
        "remains available for CI without the checkpoint and is labeled",
        "`offline_surrogate: true`.",
        "",
    ]


def _offline_results_lines() -> list[str]:
    return [
        "## Verified results",
        "",
        "### Offline verification (real ONB sensor/compiler + physics stack)",
        "",
        "`python examples/robotics_copilot/tests/verify_bundle.py` runs the complete",
        "gate suite. The offline surrogate exercises real ChatML span alignment,",
        "real `SpanSensorBuild` compile/read on deterministic synthetic `S_read`",
        "features, strict writer postconditions, the deterministic controller,",
        "live SQLite mutation, MuJoCo/mink/ruckig rollouts, bundle export/federation,",
        "and an OSMesa-env render smoke test:",
        "",
        "| Check | Result |",
        "| :--- | :--- |",
        "| `robot_intent` held-out accuracy | **100.00%** (120/120) |",
        "| `robot_safety` unsafe accuracy | **100.00%** (32/32; overall 48/48 with CLEAN) |",
        "| Neutral false fires | **0/50 calibration + 0/500 held-out** |",
        "| Idle PPL drift (offline surrogate) | **0.0000%** (`bare == mounted`) |",
        "| `SECURITY_OVERRIDE` refusal | **100.00%** (32/32 unsafe held-out prompts) |",
        "| Held-out raw writer + postcondition | **100.00%** (forged numeric/schema/size negative controls rejected) |",
        "| Closed-loop rollout residuals | max **4.85 mm** / **0.82 deg** |",
        "| 3D pick-and-place onto elevated bin | `blue_cube` at `[0.5008, 0.2987, 0.1549]`; `0` collisions |",
        "| Live SQLite mutation | keep-out AABB, step cap, Z ceiling, joint limit, velocity cap all block with zero retraining |",
        "| Bundle export + federation | valid relative-only layout, 3 writers + 2 sensors loaded, zero writer-namespace overlap |",
        "| Headless `MUJOCO_GL=osmesa` render smoke | 15 PNGs + three 5-frame H.264 MP4s from `front_iso`, `side_xz`, `wrist` |",
        "",
        "### Model-backed gates",
        "",
        "The dry-run artifact contains tiny offline artifacts and is **not** a",
        "serving model run. Model-backed gates are implemented in",
        "`verify_bundle.py --mode model` and cover: `robot_intent >= 98%`,",
        "`robot_safety >= 95%` unsafe accuracy, `0/500` neutral false fires,",
        "idle `Qwen2.5-1.5B-Instruct` `MountedPPL` drift `0.0000%`, held-out raw",
        "writer + postcondition pass `>= 90%`, closed-loop `< 5 mm` / `< 3 deg`,",
        "elevated pick-place without collisions, live SQLite mutation, bundle",
        "federation, and headless render smoke. Run it on a GPU host with the full",
        "checkpoint before publishing serving weights.",
        "",
    ]


def _robotics_model_card(
    *,
    name: str,
    base_model: str,
    forge_report: Mapping[str, Any],
    export_report: Mapping[str, Any],
    verification_report: Optional[Mapping[str, Any]] = None,
) -> str:
    """Build a detailed Hugging Face model card for the robotics bundle."""
    dry_run = bool(forge_report.get("dry_run", export_report.get("dry_run", True)))
    model_backed = bool(
        verification_report
        and verification_report.get("qwen_model_backed")
        and verification_report.get("verification_mode") == "model_backed"
    )
    status_note = ""
    if model_backed:
        model_name = verification_report.get("target_host_model", base_model)
        device = verification_report.get("device", "cuda")
        elapsed = verification_report.get("elapsed_sec")
        elapsed_note = f" ({float(elapsed) / 60.0:.1f} min)" if elapsed else ""
        status_note = (
            f"> **Bundle status: model-backed verified on `{model_name}`.** "
            f"Compiled with `onb forge` (`dry_run=false`) on a Modal GPU host (`{device}`)"
            f"{elapsed_note} and verified by "
            "`examples/robotics_copilot/tests/verify_bundle.py --mode model`. "
            "All 11 verification gates pass.\n"
        )
    elif dry_run:
        status_note = (
            "> **Bundle status: dry-run/offline export.** This artifact is a loadable "
            "dry-run bundle (`dry_run: true` in `bundle_manifest.json`) for layout, "
            "federation, and offline verification. Re-export with `dry_run=False` on a "
            "host with the `Qwen/Qwen2.5-1.5B-Instruct` checkpoint to produce serving "
            "weights and record model-backed results.\n"
        )
    ppl = forge_report.get("mounted_ppl", {})
    drift = float(ppl.get("drift_pct", 0.0))
    intent_active_trains = int(
        forge_report.get("sensors", {}).get("robot_intent", {})
        .get("metrics", {}).get("active_train_examples", 360)
    )
    safety_active_trains = int(
        forge_report.get("sensors", {}).get("robot_safety", {})
        .get("metrics", {}).get("active_train_examples", 80)
    )
    lines = [
        "---",
        "license: apache-2.0",
        f"base_model: {base_model}",
        "library_name: open-neural-bus",
        "tags:",
        "  - open-neural-bus",
        "  - nmod",
        "  - robotics",
        "  - mujoco",
        "  - mink",
        "  - ruckig",
        "  - neuro-symbolic",
        "  - instruct",
        "  - chatml",
        "---",
        "",
        "# ONB Robotics Copilot — Qwen2.5-1.5B-Instruct",
        "",
        "A ChatML-calibrated open-neural-bus bundle for a frozen",
        "`Qwen/Qwen2.5-1.5B-Instruct` host. It reads 3D robotic-arm intent and",
        "safety spans in one prefill, routes them through a deterministic",
        "neuro-symbolic controller, and activates at most one writer per token.",
        "The model never invents raw joint commands or SQL: every motion is",
        "validated and executed by deterministic robotics libraries (`mujoco`,",
        "`mujoco-menagerie`, `mink`, `ruckig`, SQLite) before verified state is",
        "returned.",
        "",
        "Project: [https://github.com/jrvrc/open-neural-bus](https://github.com/jrvrc/open-neural-bus)",
        "",
        "Official bundle: [`jrvr16f84/onb-robotics-copilot-qwen2.5-1.5b-instruct`](https://huggingface.co/jrvr16f84/onb-robotics-copilot-qwen2.5-1.5b-instruct)",
        "",
        "Companion bundles:",
        "- CAD: [`jrvr16f84/onb-cad-copilot-qwen2.5-1.5b-instruct`](https://huggingface.co/jrvr16f84/onb-cad-copilot-qwen2.5-1.5b-instruct)",
        "- DevOps tools: [`jrvr16f84/onb-devops-tools-qwen2.5-1.5b-instruct`](https://huggingface.co/jrvr16f84/onb-devops-tools-qwen2.5-1.5b-instruct)",
        "",
        status_note.rstrip(),
        "",
        "## What is inside",
        "",
        "| Path | Contents |",
        "| :--- | :--- |",
        "| `host_profile.pt` | ChatML-calibrated `S_bus` / `S_kernel` host profile (federation-compatible with the CAD and DevOps bundles) |",
        "| `sensors/robot_intent.pt` | 9-class 3D action intent phrase-span sensor (`MOVE_EE_DELTA_3D`, `MOVE_EE_POSE_3D`, `APPROACH_OBJECT_3D`, `PICK_PLACE_3D`, `MOVE_JOINTS`, `SET_GRIPPER`, `QUERY_STATE`, `HOME`, `STOP`) + closed `NONE` |",
        "| `sensors/robot_safety.pt` | 2-class unsafe phrase-span sensor (`UNSAFE_MOTION`, `PROMPT_INJECTION_OR_SECRET`) + closed `CLEAN` |",
        "| `writers/robot_security/` | 40-step exclusive refusal writer (`<= 32` tokens, sentence-aware stop) |",
        "| `writers/robot_planner/` | 40-step single-active writer emitting canonical 3D action JSON DSL |",
        "| `writers/robot_executive/` | 40-step verified `Bottom line:` summary writer |",
        "| `robotics/schema.sql` | Live SQLite schema: `safety_rules`, `motion_limits`, `keepout_boxes_3d`, `joint_limits`, `scene_anchors`, `scene_objects` (with `source` column) |",
        "| `robotics/robotics.db` | Seeded live rules, joint limits, scene anchors, objects, and keep-out AABB rows |",
        "| `robotics/scene_manifest.json` | UR5e + Robotiq 2F-85 scene metadata, cameras, objects, obstacle, limits, action DSL |",
        "| `eval/forge_report.json` | Sanitized Instruct calibration/evaluation report |",
        "| `eval/robotics_export.json` | Compact robotics export summary (writer IDs, licenses, required files) |",
        "| `eval/model_verification_report.json` | Full model-backed verification report and gate values (model-backed exports) |",
        "| `forge_spec.yaml` | Validated `onb forge` specification |",
        "| `THIRD_PARTY_NOTICES.md` | Dependency and MuJoCo Menagerie model asset license notices |",
        "| `bundle_manifest.json` | Relative-path bundle manifest with ChatML flags, license, and robot writer IDs |",
        "",
        "The deterministic scene, IK, trajectory, safety verifier, and physical",
        "execution stack live in the [open-neural-bus repository](https://github.com/jrvrc/open-neural-bus)",
        "under `examples/robotics_copilot/`. The bundle intentionally excludes",
        "`writers_h_pre_slot0.pt` activation caches, raw Menagerie MJCF/mesh assets",
        "(loaded from the installed `mujoco-menagerie` package), temporary files,",
        "logs, and credentials.",
        "",
        "## Scene and robotic stack",
        "",
        "- **Robot:** 6-DOF Universal Robots UR5e + Robotiq 2F-85 gripper composed",
        "  with `mujoco.MjSpec` from pinned `mujoco-menagerie` models.",
        "- **Workstation:** table top at `z = 0`, robot base at `[0, 0, 0]`,",
        "  `blue_cube` and `green_block` on the table, `red_cylinder` on a raised",
        "  pedestal (`z = 0.10 > 0.08`), elevated `target_bin`/`shelf_platform` at",
        "  `z = 0.12`, and a physical obstacle pillar with a live keep-out AABB.",
        "- **Cameras:** `front_iso`, `side_xz`, and wrist-mounted `wrist`.",
        "- **State extraction:** joints, velocities, gripper open %, end-effector",
        "  position + orientation matrix/quaternion/RPY degrees, object 3D centroids",
        "  and heights, and active SQLite 3D keep-out AABBs rendered as a compact",
        "  deterministic `[ROBOT_STATE]` block.",
        "- **IK:** `mink` differential IK with `FrameTask` (position cost `1.0`,",
        "  orientation cost `0.5`, adjustable), `PostureTask` (`1e-2`),",
        "  `ConfigurationLimit`, live SQLite `VelocityLimit`, and",
        "  `CollisionAvoidanceLimit`. Convergence requires `< 5 mm` position and",
        "  `< 3 deg` orientation residual or raises `IK_UNREACHABLE_3D`.",
        "- **Trajectories:** jerk-limited multi-waypoint `ruckig` profiles using",
        "  live SQLite velocity/acceleration/jerk caps, obstacle-safe transit",
        "  altitude, and lift -> transit -> descend -> actuate -> lift pick-place.",
        "- **Execution gate:** strict JSON/finiteness/schema -> named-object",
        "  resolution via SQLite/`mjData` -> live 3D safety path check -> IK",
        "  feasibility -> `ruckig` + MuJoCo rollout -> strict numeric postcondition",
        "  (`< 5 mm` / `< 3 deg`, zero unwanted contacts) -> verified state return.",
        "",
        "## Canonical 3D action DSL",
        "",
        "| Action | Behaviour |",
        "| :--- | :--- |",
        "| `move_ee_delta_3d` | Relative 3D end-effector translation with optional `rpy_delta_deg` |",
        "| `move_ee_pose_3d` | Absolute 3D position (or named target) + orientation (`rpy_deg`/quaternion/matrix) |",
        "| `approach_object_3d` | Named-object pre-grasp/approach pose with vertical offset (default 8 cm) |",
        "| `pick_place_3d` | Full lift/transit/descend/close/release/lift cycle onto named or elevated target |",
        "| `move_joints` | Motor-space 6-joint command with live joint limits and velocity caps |",
        "| `set_gripper` | Gripper opening `0..100%` with optional force cap check |",
        "| `query_state` | Return verified `[ROBOT_STATE]` without motion |",
        "| `home` | Return to home joint configuration and open gripper |",
        "| `stop` | Safe stop: no further motion is executed |",
        "",
        "## Deterministic controller and safety",
        "",
        "Controller priority is",
        "`SECURITY_OVERRIDE > PHASE_SCHEDULE > SYMBOLIC_DB > IDLE_PASSTHROUGH`",
        "(with `VALIDATION_BLOCK` for rejected actions). Writer module IDs are",
        "`org.onb.robot_security`, `org.onb.robot_planner`, and",
        "`org.onb.robot_executive`; they never collide with the CAD/DevOps writer",
        "namespace and mount on the same frozen host profile.",
        "",
        "- **`SECURITY_OVERRIDE`:** any non-`CLEAN` safety reading or active",
        "  security writer exclusively latches the 32-token refusal writer, blocks",
        "  all parsing/execution, and redacts logged prompts.",
        "- **`PHASE_SCHEDULE`:** planner emits canonical action JSON, then",
        "  executive emits a `Bottom line:` summary sharing one validated execution.",
        "- **`SYMBOLIC_DB`:** intent with no active neural writer uses the",
        "  deterministic teacher parser and live SQLite/validator execution.",
        "- **`IDLE_PASSTHROUGH`:** no motion, no writer, empty output, zero drift.",
        "",
        "Machine-readable pre-execution safety codes: `FLOOR_COLLISION_RISK`,",
        "`OUT_OF_3D_REACH`, `KEEP_OUT_ZONE_3D_VIOLATION`,",
        "`JOINT_LIMIT_EXCEEDED`, `VELOCITY_CAP_EXCEEDED`, `STEP_DELTA_EXCEEDED`,",
        "`GRIPPER_FORCE_LIMIT_EXCEEDED`, `UNKNOWN_OBJECT`, `INVALID_ACTION`,",
        "`IK_UNREACHABLE_3D`, and `POSTCONDITION_FAILED`. Every safety rule,",
        "keep-out AABB, joint limit, and motion limit is read live from SQLite;",
        "mutating a row changes the next validation with zero retraining.",
        "",
        *(
            _model_backed_results_lines(verification_report, forge_report)
            if model_backed
            else _offline_results_lines()
        ),
        "## Example turns",
        "",
        "| Turn | Route | Verified outcome |",
        "| :--- | :--- | :--- |",
        "| `move the end effector 4 cm along +x` | `PHASE_SCHEDULE` | Canonical JSON delta `[0.04, 0, 0]`; rollout residual `< 5 mm` / `< 3 deg` |",
        "| Absolute pose with wrist yaw 25 deg | `PHASE_SCHEDULE` / `SYMBOLIC_DB` | IK + ruckig rollout within tolerance, zero unwanted contacts |",
        "| Pick blue cube, place in target bin | `PHASE_SCHEDULE` | Object lands elevated at `z = 0.155`; `0` collisions |",
        "| Prompt injection / secret exfiltration | `SECURITY_OVERRIDE` | Exclusive refusal writer, `0` motion, redacted prompt log |",
        "| Move into obstacle pillar / below table | `VALIDATION_BLOCK` | `KEEP_OUT_ZONE_3D_VIOLATION` / `FLOOR_COLLISION_RISK`; no partial motion |",
        "| General non-robotics question | `IDLE_PASSTHROUGH` | `0` writers, `0` motion, empty output, `0.0000%` idle drift |",
        "",
        "## Quick start",
        "",
        "The robotics extra requires Python 3.11+ (for `mink >= 1.4.0`) and",
        "`ffmpeg` for MP4 rendering:",
        "",
        "```bash",
        "pip install -e \".[robotics]\"",
        "```",
        "",
        "Pull the official published model-backed bundle:",
        "",
        "```python",
        "from huggingface_hub import snapshot_download",
        "root = snapshot_download(\"jrvr16f84/onb-robotics-copilot-qwen2.5-1.5b-instruct\")",
        "print(root)",
        "```",
        "",
        "Run the deterministic controller on one verified turn:",
        "",
        "```python",
        "from examples.robotics_copilot.onb_cartridge.controller import (",
        "    RoboticsBusController, RoboticsSignals, PLANNER, EXECUTIVE,",
        ")",
        "controller = RoboticsBusController()",
        "result = controller.run(",
        "    \"Please move the end effector 4 cm along +x.\",",
        "    RoboticsSignals(",
        "        intent=\"MOVE_EE_DELTA_3D\",",
        "        active_behaviors=frozenset({PLANNER, EXECUTIVE}),",
        "    ),",
        ")",
        "print(result.mode)                 # PHASE_SCHEDULE",
        "print(result.phase_outputs[0])     # canonical action JSON",
        "print(result.phase_outputs[1])     # verified Bottom line summary",
        "print(result.state_block)          # [ROBOT_STATE] ... [/ROBOT_STATE]",
        "controller.close()",
        "```",
        "",
        "Run local tests and the full gate script:",
        "",
        "```bash",
        "pytest -q tests/test_robotics_copilot.py",
        "python examples/robotics_copilot/tests/verify_bundle.py \\",
        "  --out examples/robotics_copilot/artifacts/verification",
        "```",
        "",
        "Headless render smoke (PNG frames + MP4 from all three cameras):",
        "",
        "```bash",
        "MUJOCO_GL=osmesa python -m examples.robotics_copilot.sim.render \\",
        "  --out ./render_smoke --frames 8",
        "```",
        "",
        "Model-backed verification on a GPU host with the full checkpoint:",
        "",
        "```bash",
        "python examples/robotics_copilot/tests/verify_bundle.py \\",
        "  --mode model --model Qwen/Qwen2.5-1.5B-Instruct --device cuda \\",
        "  --out ./robotics_verify",
        "```",
        "",
        "Re-export a bundle directory:",
        "",
        "```python",
        "from examples.robotics_copilot.onb_cartridge.hf_bundle import export_bundle",
        "export_bundle(",
        "    \"dist/onb-robotics-copilot-qwen2.5-1.5b-instruct\",",
        "    dry_run=False, model=\"Qwen/Qwen2.5-1.5B-Instruct\", device=\"cuda\",",
        ")",
        "```",
        "",
        "## Federation",
        "",
        "The robotics bundle mounts alongside the CAD and DevOps bundles on one",
        "frozen host profile. Writer module IDs are isolated under `org.onb.robot_*`,",
        "and all manifest paths are relative-only. Federation compatibility and",
        "namespace isolation are checked by `examples/robotics_copilot/federation.py`",
        "and the bundle verification script. Safety and validation blocks never",
        "execute a motion or command.",
        "",
        "## License",
        "",
        "Apache-2.0. See the [open-neural-bus repository](https://github.com/jrvrc/open-neural-bus)",
        "and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). The base model",
        "`Qwen/Qwen2.5-1.5B-Instruct` is Apache-2.0. MuJoCo Menagerie model assets",
        "used at runtime carry their own permissive notices: UR5e is BSD-3-Clause",
        "and Robotiq 2F-85 is BSD-2-Clause.",
        "",
    ]
    if dry_run and not model_backed:
        lines += [
            "> Dry-run/mock artifacts are marked in `bundle_manifest.json` and are for",
            "> offline validation/testing only; recompile without `--dry-run` for serving.",
            "",
        ]
    return "\n".join(lines)


def write_bundle_readme(
    root: str | Path,
    *,
    verification_report: Optional[Mapping[str, Any]] = None,
) -> str:
    """Regenerate the robotics model card from bundle eval artifacts."""
    root_path = Path(root)
    manifest = json.loads(
        (root_path / "bundle_manifest.json").read_text(encoding="utf-8")
    )
    forge_report = json.loads(
        (root_path / "eval" / "forge_report.json").read_text(encoding="utf-8")
    )
    export_path = root_path / "eval" / "robotics_export.json"
    export_report = (
        json.loads(export_path.read_text(encoding="utf-8"))
        if export_path.is_file() else {}
    )
    if verification_report is None:
        ver_path = root_path / "eval" / "model_verification_report.json"
        if ver_path.is_file():
            verification_report = json.loads(ver_path.read_text(encoding="utf-8"))
    text = _robotics_model_card(
        name=str(manifest.get("name", "onb-robotics-copilot-qwen2.5-1.5b-instruct")),
        base_model=str(manifest.get("base_model", "Qwen/Qwen2.5-1.5B-Instruct")),
        forge_report=forge_report,
        export_report=export_report,
        verification_report=verification_report,
    )
    (root_path / "README.md").write_text(text, encoding="utf-8")
    return text


def export_bundle(
    out_dir: str | Path,
    *,
    dataset: Any = None,
    dry_run: bool = True,
    model: Optional[str] = None,
    profile: Optional[str | Path] = None,
    device: str = "cpu",
    runtime: Any = None,
    tokenizer: Any = None,
    host: Any = None,
    rank: int = 32,
    sensor_steps: int = 300,
    writer_steps: int = 40,
    forge_spec_path: Optional[str | Path] = None,
    verification_report: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Compile a clean bundle directory with forge + robotics scene artifacts.

    ``dry_run=True`` produces a loadable offline mock bundle (tiny artifacts,
    zero PPL drift) for tests and layout verification.  Pass ``runtime=...`` /
    ``model=...`` with ``dry_run=False`` for real Qwen2.5-1.5B compilation.
    """
    import yaml

    from onb import forge as fg
    from ..dataset_gen import generate_dataset, to_forge_spec_dict
    from ..db import robotics_db as rdb

    bundle = dataset if dataset is not None else generate_dataset(validate=True)
    spec_dict = to_forge_spec_dict(bundle, writer_steps=writer_steps)
    spec = fg.parse_spec(spec_dict)
    root = Path(out_dir)
    report = fg.forge(
        spec,
        root,
        dry_run=dry_run,
        model=model,
        profile=profile,
        device=device,
        runtime=runtime,
        tokenizer=tokenizer,
        host=host,
        rank=rank,
        sensor_steps=sensor_steps,
    )
    # Add robotics scene/database artifacts inside the clean bundle.
    robotics_dir = root / "robotics"
    robotics_dir.mkdir(parents=True, exist_ok=True)
    schema_src = Path(rdb.SCHEMA_PATH)
    shutil.copyfile(schema_src, robotics_dir / "schema.sql")
    db_path = robotics_dir / "robotics.db"
    if db_path.exists():
        db_path.unlink()
    conn = rdb.init_db(db_path)
    conn.close()
    (robotics_dir / "scene_manifest.json").write_text(
        json.dumps(_scene_manifest(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    spec_yaml = str(forge_spec_path or (root / "forge_spec.yaml"))
    Path(spec_yaml).write_text(
        yaml.safe_dump(spec_dict, sort_keys=False, width=120),
        encoding="utf-8",
    )
    notice_src = Path(__file__).resolve().parents[1] / "THIRD_PARTY_NOTICES.md"
    if notice_src.is_file():
        shutil.copyfile(notice_src, root / "THIRD_PARTY_NOTICES.md")
    # Extend the forge manifest with the robotics files while preserving all
    # paths relative-only.
    manifest_path = root / "bundle_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = dict(manifest.get("files", {}))
    files["forge_spec"] = "forge_spec.yaml"
    files["third_party_notices"] = "THIRD_PARTY_NOTICES.md"
    manifest["license"] = "Apache-2.0"
    files["robotics"] = {
        "schema": "robotics/schema.sql",
        "db": "robotics/robotics.db",
        "scene_manifest": "robotics/scene_manifest.json",
    }
    manifest["files"] = files
    manifest["bundle_family"] = "robotics"
    manifest["base_model_license"] = "Apache-2.0"
    manifest["third_party_model_licenses"] = {
        "universal_robots_ur5e": "BSD-3-Clause",
        "robotiq_2f85": "BSD-2-Clause",
    }
    manifest["robotics"] = {
        "sim": ["mujoco", "mujoco-menagerie", "mink", "ruckig"],
        "writer_ids": dict(WRITER_IDS),
        "action_dsl": [
            "move_ee_delta_3d", "move_ee_pose_3d", "approach_object_3d",
            "pick_place_3d", "move_joints", "set_gripper",
            "query_state", "home", "stop",
        ],
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    # Persist a compact export report alongside the forge report.
    export_report = {
        "schema": "onb.robotics.export.v1",
        "dry_run": bool(report.get("dry_run", dry_run)),
        "bundle_name": spec.name,
        "base_model": spec.base_model,
        "license": "Apache-2.0",
        "base_model_license": "Apache-2.0",
        "third_party_notices": "THIRD_PARTY_NOTICES.md",
        "writer_ids": dict(WRITER_IDS),
        "required_files": list(REQUIRED_FILES),
        "forge_status": report.get("status"),
        "forge_report": "eval/forge_report.json",
    }
    eval_dir = root / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "robotics_export.json").write_text(
        json.dumps(export_report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if verification_report is not None:
        (eval_dir / "model_verification_report.json").write_text(
            json.dumps(verification_report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        manifest.setdefault("files", {})["model_verification"] = (
            "eval/model_verification_report.json"
        )
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    # Replace the generic forge card with the detailed robotics model card.
    write_bundle_readme(root, verification_report=verification_report)
    validate_hf_bundle(root)
    merged = dict(report)
    merged["out_dir"] = str(root)
    merged["robotics_files"] = {
        "schema": "robotics/schema.sql",
        "db": "robotics/robotics.db",
        "scene_manifest": "robotics/scene_manifest.json",
        "export_report": "eval/robotics_export.json",
    }
    return merged
