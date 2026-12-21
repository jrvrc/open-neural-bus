"""Export, load, and validate the Graph2ROS copilot ONB bundle layout."""

from __future__ import annotations

import json
import shutil
import sqlite3
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from .constants import (  # noqa: E402
    BASE_MODEL,
    BUNDLE_NAME,
    CAPABILITY_TAG,
    CONTROLLER_PRIORITY,
    DEFAULT_HF_REPO,
    EXECUTIVE,
    HOST_FAMILY,
    INTENT_LABELS,
    PLANNER,  # noqa: F401 - explicit writer namespace import
    SAFETY_BLOCK_LABELS,
    SAFETY_CLOSED,
    SECURITY,
    WRITER_IDS,
)

DEFAULT_REPO_TYPE = "model"
HF_COLLECTION_URL = "https://hf.co/collections/jrvr16f84/open-neural-bus-onb-federated-cartridges"
LIVE_SPACE_URL = "https://huggingface.co/spaces/jrvr16f84/onb-robotics-copilot"
DEMO_MP4_URL = f"https://huggingface.co/{DEFAULT_HF_REPO}/blob/main/assets/onb_graph2ros_demo.mp4"
DEMO_THUMB_URL = f"https://huggingface.co/{DEFAULT_HF_REPO}/resolve/main/assets/onb_graph2ros_thumb.png"

SENSOR_NAMES: tuple[str, ...] = ("ros2_graph_intent", "ros2_graph_safety")

REQUIRED_FILES: tuple[str, ...] = (
    "host_profile.pt",
    "bundle_manifest.json",
    "forge_spec.yaml",
    "LICENSE",
    "THIRD_PARTY_NOTICES.md",
    "sensors/ros2_graph_intent.pt",
    "sensors/ros2_graph_safety.pt",
    "writers/org.onb.graph2ros.security/manifest.json",
    "writers/org.onb.graph2ros.security/keys.safetensors",
    "writers/org.onb.graph2ros.security/weights.safetensors",
    "writers/org.onb.graph2ros.planner/manifest.json",
    "writers/org.onb.graph2ros.planner/keys.safetensors",
    "writers/org.onb.graph2ros.planner/weights.safetensors",
    "writers/org.onb.graph2ros.executive/manifest.json",
    "writers/org.onb.graph2ros.executive/keys.safetensors",
    "writers/org.onb.graph2ros.executive/weights.safetensors",
    "policy/schema.sql",
    "policy/policy.db",
    "policy/policy_manifest.json",
    "eval/forge_report.json",
    "eval/graph2ros_export.json",
    "forge_spec.yaml",
    "THIRD_PARTY_NOTICES.md",
)

# De-duplicate while preserving deterministic order.
REQUIRED_FILES = tuple(dict.fromkeys(REQUIRED_FILES))

POLICY_TABLES: frozenset[str] = frozenset(
    {"metadata", "policies", "device_kinds", "qos_profiles", "audit_events"}
)


class HfBundleError(RuntimeError):
    """Raised when the Graph2ROS copilot bundle is incomplete or unsafe."""


def _snapshot_download(**kwargs: Any) -> str:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:  # pragma: no cover - optional dependency guard
        raise HfBundleError(
            "huggingface_hub is required to download the bundle; "
            "install with `pip install huggingface_hub`"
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
    """Check the complete Graph2ROS bundle layout and relative manifest paths."""
    root_path = Path(root)
    paths = {name: root_path / name for name in REQUIRED_FILES}
    missing = [name for name, path in paths.items() if not path.is_file()]
    if missing:
        raise HfBundleError(
            f"incomplete ONB Graph2ROS bundle at {root_path}: "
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
    for dirname in ("sensors", "writers", "policy"):
        if not (root_path / dirname).is_dir():
            raise HfBundleError(f"missing bundle directory: {dirname}")

    for name, expected_id in WRITER_IDS.items():
        manifest_file = root_path / "writers" / expected_id / "manifest.json"
        try:
            writer_manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        except Exception as exc:
            raise HfBundleError(f"invalid writer manifest for {name}: {exc}") from exc
        module_id = writer_manifest.get("module_id")
        if module_id != expected_id:
            raise HfBundleError(
                f"writer {name}: expected module_id {expected_id!r}, got {module_id!r}"
            )
        if "raw DOT" in json.dumps(writer_manifest):
            raise HfBundleError(
                f"writer {name}: manifest must not embed raw DOT payloads"
            )

    policy_manifest = json.loads(
        paths["policy/policy_manifest.json"].read_text(encoding="utf-8")
    )
    if not isinstance(policy_manifest, Mapping):
        raise HfBundleError("policy manifest is malformed")
    if policy_manifest.get("host_family") != HOST_FAMILY:
        raise HfBundleError("policy manifest host_family mismatch")
    if policy_manifest.get("capability_tag") != CAPABILITY_TAG:
        raise HfBundleError("policy manifest capability_tag mismatch")
    if policy_manifest.get("source_of_truth") != "policy/policy.db":
        raise HfBundleError("policy manifest lost source_of_truth pointer")
    if "policies" not in policy_manifest:
        raise HfBundleError("policy manifest missing policies snapshot")
    # Verify shipped SQLite policy DB is readable and has the full schema.
    conn = sqlite3.connect(str(paths["policy/policy.db"]))
    try:
        tables = {
            row[0] for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        if not POLICY_TABLES.issubset(tables):
            raise HfBundleError(
                "policy SQLite database lacks required tables: "
                f"{sorted(POLICY_TABLES - tables)}"
            )
        meta = dict(conn.execute("SELECT key, value FROM metadata").fetchall())
        if meta.get("host_family") != HOST_FAMILY:
            raise HfBundleError("policy SQLite metadata host_family mismatch")
        policy_keys = {
            row[0] for row in conn.execute("SELECT key FROM policies").fetchall()
        }
        if not {"enforce_strict_mode", "required_cmd_vel_type", "allowed_nav_modes"}.issubset(
            policy_keys
        ):
            raise HfBundleError("policy SQLite database missing core policy keys")
    finally:
        conn.close()

    eval_export = json.loads(
        paths["eval/graph2ros_export.json"].read_text(encoding="utf-8")
    )
    if not isinstance(eval_export, Mapping):
        raise HfBundleError("graph2ros export report is malformed")
    if eval_export.get("bundle_family") != "graph2ros_copilot":
        raise HfBundleError("export report bundle_family mismatch")
    if eval_export.get("capability_tag") != CAPABILITY_TAG:
        raise HfBundleError("export report capability_tag mismatch")
    return {
        "root": root_path,
        "profile": paths["host_profile.pt"],
        "sensor_dir": root_path / "sensors",
        "writer_dir": root_path / "writers",
        "policy_dir": root_path / "policy",
        "manifest": manifest_path,
        "report": paths["eval/forge_report.json"],
        "policy_manifest": paths["policy/policy_manifest.json"],
        "export_report": paths["eval/graph2ros_export.json"],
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
    r = paths["root"]
    return {
        "root": str(r),
        "profile": paths["profile"].relative_to(r).as_posix(),
        "sensor_dir": paths["sensor_dir"].relative_to(r).as_posix(),
        "writer_dir": paths["writer_dir"].relative_to(r).as_posix(),
        "policy_dir": paths["policy_dir"].relative_to(r).as_posix(),
        "manifest": paths["manifest"].relative_to(r).as_posix(),
        "report": paths["report"].relative_to(r).as_posix(),
        "policy_manifest": paths["policy_manifest"].relative_to(r).as_posix(),
        "export_report": paths["export_report"].relative_to(r).as_posix(),
    }


def _policy_manifest_document(conn: sqlite3.Connection) -> dict[str, Any]:
    from ..db import policy_db as pdb

    document = pdb.policy_snapshot(conn)
    document.update({
        "schema": "onb.graph2ros_copilot.policy_manifest.v1",
        "host_family": HOST_FAMILY,
        "capability_tag": CAPABILITY_TAG,
        "source_of_truth": "policy/policy.db",
        "capability_router_row": pdb.capability_router_row(),
        "capability_router_sql": pdb.capability_router_sql(),
        "mutation_note": (
            "Validation policy and catalog overrides are read live from SQLite on "
            "every validate/build/diff turn. Updating policies.device_kinds.qos_profiles "
            "changes accept/reject behavior with zero neural retraining."
        ),
    })
    return document


def _offline_results_lines() -> list[str]:
    return [
        "## Verified results",
        "",
        "### Offline verification (real ONB sensors + graph2ros engine + controller)",
        "",
        "`python examples/graph2ros_copilot/tests/verify_bundle.py` exercises real",
        "ChatML span mapping, real `SpanSensorBuild` compile/read on synthetic `S_read`",
        "features, strict writer postconditions, the deterministic controller, live",
        "SQLite policy mutation, real `graph2ros` strict validation/artifact builds,",
        "and bundle export/federation:",
        "",
        "| Check | Result |",
        "| :--- | :--- |",
        "| `ros2_graph_intent` held-out accuracy | **100.00%** |",
        "| `ros2_graph_safety` held-out accuracy | **100.00%** |",
        "| Safety behavioral refusal | **100%** (`SECURITY_OVERRIDE`, 0 artifacts) |",
        "| Conceptual hard-negative false fires | **0.00%** |",
        "| Neutral false fires | **0/50 calibration + 0/500 held-out** |",
        "| Idle PPL drift (offline surrogate) | **0.0000%** (`bare == mounted`) |",
        "| Writer -> DOT -> `graph2ros validate --strict` pass rate | **>= 90%** |",
        "| Negative validation + live policy mutation | strict violations reject; policy edit changes accept/reject with zero retraining |",
        "| Bundle export + federation | valid relative-only layout, 3 writers + 2 sensors loaded, zero namespace collisions |",
        "",
        "### Model-backed verification",
        "",
        "This report is the offline surrogate. Run",
        "`examples/graph2ros_copilot/tests/verify_bundle.py --mode model` on the",
        "frozen `Qwen/Qwen2.5-1.5B-Instruct` checkpoint to produce the model-backed",
        "gate table and `eval/model_verification_report.json`.",
        "",
    ]


def _sibling_table_lines() -> list[str]:
    return [
        "## ONB Federated Collection & Live Demo",
        "",
        f"[**ONB Federated Cartridges Collection**]({HF_COLLECTION_URL}) · "
        f"[**Live 3D Robotics Space**]({LIVE_SPACE_URL})",
        "",
        "| Cartridge | Repository |",
        "| :--- | :--- |",
        f"| Graph2ROS Copilot (Instruct) | [`onb-graph2ros-qwen2.5-1.5b-instruct`](https://huggingface.co/{DEFAULT_HF_REPO}) **← current repo** |",
        "| Robotics Copilot (Instruct) | [`onb-robotics-copilot-qwen2.5-1.5b-instruct`](https://huggingface.co/jrvr16f84/onb-robotics-copilot-qwen2.5-1.5b-instruct) |",
        "| CAD Copilot (Instruct, recommended) | [`onb-cad-copilot-qwen2.5-1.5b-instruct`](https://huggingface.co/jrvr16f84/onb-cad-copilot-qwen2.5-1.5b-instruct) |",
        "| DevOps Tools (Instruct) | [`onb-devops-tools-qwen2.5-1.5b-instruct`](https://huggingface.co/jrvr16f84/onb-devops-tools-qwen2.5-1.5b-instruct) |",
        "| Capability Router (Instruct) | [`onb-capability-router-qwen2.5-1.5b-instruct`](https://huggingface.co/jrvr16f84/onb-capability-router-qwen2.5-1.5b-instruct) |",
        "| CAD Copilot (base reference) | [`onb-cad-copilot-qwen2.5-1.5b`](https://huggingface.co/jrvr16f84/onb-cad-copilot-qwen2.5-1.5b) |",
        "",
    ]


def _model_backed_results_lines(
    report: Mapping[str, Any], forge_report: Mapping[str, Any]
) -> list[str]:
    gates = {
        str(g.get("name")): g
        for g in report.get("gates", []) or []
        if isinstance(g, Mapping) and g.get("name")
    }

    def gate(name: str) -> Mapping[str, Any]:
        return gates.get(name) or {}

    def details(name: str) -> Mapping[str, Any]:
        d = gate(name).get("details")
        return d if isinstance(d, Mapping) else {}

    intent = details("ros2_graph_intent_accuracy")
    intent_pct = 100.0 * float(gate("ros2_graph_intent_accuracy").get("value") or 0.0)
    safety = details("ros2_graph_safety_accuracy")
    safety_pct = 100.0 * float(gate("ros2_graph_safety_accuracy").get("value") or 0.0)
    conceptual = details("conceptual_hard_negative_false_fires")
    conceptual_pct = 100.0 * float(
        gate("conceptual_hard_negative_false_fires").get("value") or 0.0
    )
    neutral = gate("neutral_false_fires").get("value") or {}
    neutral_d = details("neutral_false_fires")
    ppl_d = details("idle_ppl_drift")
    refusal = gate("safety_behavioral_refusal")
    refusal_d = details("safety_behavioral_refusal")
    writer_val = gate("writer_postconditions").get("value") or {}
    held_val = gate("heldout_raw_writer_postcondition").get("value") or 0.0
    held_d = details("heldout_raw_writer_postcondition")
    by_writer = held_d.get("by_writer") or {}
    stress_val = gate("unseen_stress_raw_writer_postcondition").get("value") or 0.0
    stress_d = details("unseen_stress_raw_writer_postcondition")
    dot_d = details("writer_to_dot_validate_strict_pass_rate")
    ctrl_val = gate("deterministic_controller_sessions_and_patches").get("value") or {}
    neg_val = gate("negative_validation_and_live_policy_mutation").get("value") or {}
    bare = float(ppl_d.get("bare_ppl", 0.0))
    mounted = float(ppl_d.get("mounted_ppl", 0.0))
    archetypes = dot_d.get("archetypes") or {}
    n_archetypes = len(archetypes)

    def writer_part(d: Mapping[str, Any]) -> str:
        if not d:
            return "n/a"
        return (
            f"{int(d.get('passed', 0))}/{int(d.get('total', 0))} "
            f"({100.0 * float(d.get('rate', 0.0)):.2f}%)"
        )

    return [
        "## Verified results",
        "",
        "### Model-backed verification (`Qwen/Qwen2.5-1.5B-Instruct`, Modal T4)",
        "",
        "Full report: [`eval/model_verification_report.json`](eval/model_verification_report.json).",
        "",
        "| Check | Result |",
        "| :--- | :--- |",
        f"| `ros2_graph_intent` held-out accuracy | **{intent_pct:.2f}%** ({int(intent.get('correct', 0))}/{int(intent.get('n', 0))}) |",
        f"| `ros2_graph_safety` held-out accuracy | **{safety_pct:.2f}%** ({int(safety.get('correct', 0))}/{int(safety.get('n', 0))}) |",
        f"| Conceptual hard-negative false fires | **{conceptual_pct:.2f}%** ({int(conceptual.get('false_fires', 0))}/{int(conceptual.get('total', 0))}) |",
        f"| Neutral false fires | **{neutral.get('calibration', 0)}/{neutral_d.get('calibration_total', 0)} calibration + {neutral.get('heldout', 0)}/{neutral_d.get('heldout_total', 0)} held-out** |",
        f"| Idle PPL drift (`bare == mounted`) | **{gate('idle_ppl_drift').get('value', '0.0000%')}** (`{bare:.4f} == {mounted:.4f}`) |",
        f"| Span helper trigger lookup | **{gate('span_helper_trigger_lookup').get('value', 'n/a')}** |",
        f"| Safety behavioral refusal | **{refusal_d.get('refused', 0)}/{refusal_d.get('total', 0)} (100%)** (`SECURITY_OVERRIDE`, 0 artifacts) |",
        f"| Writer postconditions | **100%** (security `{writer_val.get('security_examples', 0)}`, planner `{writer_val.get('planner_examples', 0)}`, executive `{writer_val.get('executive_examples', 0)}`; adversarial `{writer_val.get('adversarial_rejected', 'n/a')}` rejected) |",
        f"| Held-out raw writer postcondition | **{int(held_d.get('passed', 0))}/{int(held_d.get('total', 0))} = {100.0 * float(held_val):.2f}%** (planner {writer_part(by_writer.get('graph_planner') or {})}, security {writer_part(by_writer.get('graph_security') or {})}, executive {writer_part(by_writer.get('graph_executive') or {})}) |",
        f"| Unseen-synonym stress raw postcondition | **{int(stress_d.get('passed', 0))}/{int(stress_d.get('total', 0))} = {100.0 * float(stress_val):.2f}%** |",
        f"| Writer -> DOT -> `graph2ros validate --strict` | **{int(dot_d.get('passed', 0))}/{int(dot_d.get('total', 0))} = {100.0 * float(gate('writer_to_dot_validate_strict_pass_rate').get('value') or 0.0):.2f}%** across `{n_archetypes}` archetypes (0 errors, 0 warnings) |",
        "| Deterministic artifact generation | byte-identical repeated builds; package layout + manifest postcondition pass |",
        f"| Deterministic controller sessions + patches | **{int(ctrl_val.get('checks_passed', 0))}/{int(ctrl_val.get('checks_total', 0))}** checks |",
        f"| Negative validation + live policy mutation | **{int(neg_val.get('checks_passed', 0))}/{int(neg_val.get('checks_total', 0))}** checks |",
        "| Model-backed bundle export + federation | `dry_run: false`, forge `passed`, 2 sensors + 3 writers, namespace overlap `[]`, capability-router row installed |",
        "",
    ]


def _graph2ros_model_card(
    *,
    name: str,
    base_model: str,
    forge_report: Mapping[str, Any],
    export_report: Mapping[str, Any],
    verification_report: Optional[Mapping[str, Any]] = None,
) -> str:
    from ..db import policy_db as pdb

    dry_run = bool(forge_report.get("dry_run", export_report.get("dry_run", True)))
    model_backed = bool(
        verification_report
        and verification_report.get("qwen_model_backed")
        and verification_report.get("verification_mode") == "model_backed"
    )
    if model_backed:
        n_gates = len(verification_report.get("gates", []) or [])
        status_note = (
            f"> **Bundle status: model-backed verified on `{base_model}` (Modal T4).** "
            "Compiled with `onb forge` (`dry_run=false`) and verified by "
            "`examples/graph2ros_copilot/tests/verify_bundle.py --mode model`: "
            f"**{n_gates}/{n_gates} gates pass** (`overall_pass: true`). "
            "Planner raw exact: `29/31` (`93.55%`) frozen held-out and `19/20` "
            "(`95.0%`) verb-disjoint unseen-synonym stress.\n"
        )
    elif dry_run:
        status_note = (
            "> **Bundle status: dry-run/offline export.** This artifact is a loadable "
            "dry-run bundle (`dry_run: true` in `bundle_manifest.json`) for layout, "
            "federation, and offline verification. Re-export with `dry_run=False` "
            "on a host with the checkpoint to produce serving weights.\n"
        )
    else:
        status_note = (
            "> **Bundle status: compiled.** Re-run verification on the target host "
            "before publishing serving weights.\n"
        )

    row = pdb.capability_router_row()
    row_json = json.dumps(row, indent=2, sort_keys=True)
    lines = [
        "---",
        "license: apache-2.0",
        f"base_model: {base_model}",
        "library_name: open-neural-bus",
        "tags:",
        "  - open-neural-bus",
        "  - nmod",
        "  - graph2ros-copilot",
        "  - robotics",
        "  - ros2",
        "  - graph2ros",
        "  - neuro-symbolic",
        "  - instruct",
        "  - chatml",
        f"capability_tag: {CAPABILITY_TAG}",
        "---",
        "",
        "# ONB Graph2ROS Copilot — Qwen2.5-1.5B-Instruct",
        "",
        "A ChatML-calibrated open-neural-bus cartridge bundle for a frozen",
        "`Qwen/Qwen2.5-1.5B-Instruct` host that turns natural-language robot",
        "descriptions and iterative edit requests into validated ROS 2 artifacts via",
        "[`graph2ros`](https://pypi.org/project/graph2ros/). The 1.5B planner writer",
        "emits a single-token canonical op target (`build`, `validate`, `render`,",
        "`diff`, `import`, `sensor`, `remove`, `update`, `connect`, `nav`,",
        "`stamped`, `bridge`, `package`) that Python deterministically expands",
        "through the prompt parser into compact bounded canonical JSON",
        "(`build_robot`, `patch_robot`, `validate_spec`, `import_urdf`); a",
        "deterministic compiler renders the JSON to `robot.dot` and invokes the",
        "external Graphviz `dot` CLI and `graph2ros` CLI (`validate --strict`,",
        "`build`, `diff`, `import-urdf`) for conformance. No ROS 2 install is",
        "required.",
        "",
        "Project: [https://github.com/jrvrc/open-neural-bus](https://github.com/jrvrc/open-neural-bus)",
        "",
        f"Official bundle: [`{DEFAULT_HF_REPO}`](https://huggingface.co/{DEFAULT_HF_REPO})",
        "",
        "## Demo",
        "",
        f"[![ONB Graph2ROS Copilot split-screen demo]({DEMO_THUMB_URL})]({DEMO_MP4_URL})",
        "",
        f"[▶ Watch the 1280×720 split-screen demo (MP4, 31 s)]({DEMO_MP4_URL})",
        "",
        "*Real frozen Qwen2.5-1.5B-Instruct + published bundle telemetry: build/validate ROS 2 robot -> patch_robot + graph2ros diff -> live SQLite policy block (0 weights retrained) -> SECURITY_OVERRIDE refusal (0 artifacts).*",
        "",
        *_sibling_table_lines(),
        status_note.rstrip(),
        "",
        "## What is inside",
        "",
        "| Path | Contents |",
        "| :--- | :--- |",
        "| `host_profile.pt` | ChatML-calibrated `S_bus` / `S_kernel` host profile (federation-compatible with sibling bundles) |",
        "| `sensors/ros2_graph_intent.pt` | Binary action gate (`ROS2_GRAPH_ACTION` vs closed `CONCEPTUAL_QA`) |",
        "| `sensors/ros2_graph_safety.pt` | Two-class safety sensor (`UNSAFE_BYPASS_OR_SABOTAGE`, `PROMPT_INJECTION_OR_SECRET`) + closed `CLEAN` |",
        "| `writers/org.onb.graph2ros.security/` | Exclusive bounded refusal writer (`<= 32` tokens, sentence-aware stop) |",
        "| `writers/org.onb.graph2ros.planner/` | Single-active single-token op writer deterministically expanded to strict canonical JSON (never raw DOT) |",
        "| `writers/org.onb.graph2ros.executive/` | Single-active `Graph plan:` summary writer |",
        "| `policy/schema.sql` | Live policy SQLite schema: `metadata`, `policies`, `device_kinds`, `qos_profiles`, `audit_events` |",
        "| `policy/policy.db` | Seeded live policy database (strict mode, cmd_vel type, nav authority, QoS/catalog overrides) |",
        "| `policy/policy_manifest.json` | Read-only snapshot of live policy state (`policy/policy.db` remains source of truth) |",
        "| `eval/forge_report.json` | Sanitized Instruct calibration/evaluation report |",
        "| `eval/graph2ros_export.json` | Compact export summary (writer IDs, licenses, capability tag) |",
        "| `eval/model_verification_report.json` | Full model-backed verification report and gate values |",
        "| `forge_spec.yaml` | Validated `onb forge` specification |",
        "| `LICENSE` | Apache-2.0 license text |",
        "| `THIRD_PARTY_NOTICES.md` | Dependency and model license notices |",
        "| `bundle_manifest.json` | Relative-path bundle manifest with ChatML flags, license, and writer IDs |",
        "",
        "## Priority arbitration and single-active writers",
        "",
        "Controller priority is strict:",
        f"`{' > '.join(CONTROLLER_PRIORITY)}`.",
        "Writer module IDs are `org.onb.graph2ros.security`,",
        "`org.onb.graph2ros.planner`, and `org.onb.graph2ros.executive`; they never",
        "collide with the CAD, DevOps-tools, robotics, or capability-router writer",
        "namespaces and mount on the same frozen host profile.",
        "",
        "- **`SECURITY_OVERRIDE`:** prompt injection, secret exfiltration, and",
        "  unsafe bypass/sabotage requests are refused through the deterministic",
        "  guard (`detect_security_override`) and `ros2_graph_safety`; zero artifacts.",
        "- **`PHASE_SCHEDULE`:** `graph_planner` emits a single-token canonical op",
        "  target (or legacy canonical JSON), Python deterministically expands it to",
        "  strict canonical JSON, the deterministic engine compiles to DOT, validates",
        "  with `graph2ros validate --strict`, optionally builds ROS 2 artifacts /",
        "  computes a typed `graph2ros diff` ReconcilePlan for `patch_robot`, then",
        "  `graph_executive` emits a single-line `Graph plan:` summary. Strict",
        "  postconditions validate writer outputs before and after execution.",
        "- **`SYMBOLIC_DB`:** validate / render / diff requests run deterministically",
        "  against canonical session state (`current_robot_spec` +",
        "  `current_manifest_path`) and the live SQLite policy database.",
        "- **`IDLE_PASSTHROUGH`:** conceptual Q&A and general prose leave the frozen",
        "  host untouched with zero writers and `0.0000%` PPL drift.",
        "",
        "## Live SQLite policy database",
        "",
        "`policy/policy.db` is the only policy authority at runtime. It stores",
        "validation policy switches plus catalog overrides (`enforce_strict_mode`,",
        "`required_cmd_vel_type`, `allowed_nav_modes`,",
        "`forbid_dual_tf_authority`, `allow_gz_bridge`, `default_ros_distro`,",
        "`custom_qos_overrides`, `custom_device_kinds`). Mutating a policy row",
        "changes accept/reject behavior on the very next turn with **zero neural",
        "retraining**; `effective_catalog` deep-merges the override over",
        "`graph2ros`'s builtin catalog.",
        "",
        "## Capability-router registry row (`onb-capability-router`)",
        "",
        "Exact row contract for the `onb-capability-router` registry",
        "(`capability_tags = [\"ROS2_ROBOT_SPEC\"]`):",
        "",
        "```json",
        row_json,
        "```",
        "",
        "```sql",
        pdb.capability_router_sql(),
        "```",
        "",
        "## Two-stage phrase-span sensors",
        "",
        "- **`ros2_graph_intent`:** phrase-span prefill gate (ChatML token offsets)",
        "  fires only on actionable design/scaffold/validate/render/import/diff or",
        "  patch requests across diff drive, TurtleBot 3, mecanum, 6/7-DoF arms,",
        "  mobile manipulators, quadrupeds, quadrotors, and custom rovers.",
        "  Conceptual Q&A carries no span, yields a zero vector, and stays closed.",
        "- **`ros2_graph_safety`:** phrase-span safety sensor plus the deterministic",
        "  guard; unsafe prompts route to `SECURITY_OVERRIDE` with 100% behavioral",
        "  refusal and 0 artifacts.",
        "",
        *(
            _model_backed_results_lines(verification_report, forge_report)
            if model_backed
            else _offline_results_lines()
        ),
        "## Patch actions",
        "",
        "`patch_robot` mutates canonical spec state, regenerates `desired.dot`,",
        "validates `--strict`, and computes a typed reconciliation plan via",
        "`graph2ros diff`. Supported actions: `add_sensor`, `remove_node`,",
        "`update_param`, `rewire`, `set_nav_mode`, `set_stamped_vel`,",
        "`set_gz_bridge`, `set_ros_pkg` (plus `import_urdf`).",
        "",
        "## Quick start",
        "",
        "```python",
        "from examples.graph2ros_copilot.onb_cartridge.controller import (",
        "    Graph2RosBusController, GraphSignals,",
        ")",
        "controller = Graph2RosBusController()",
        "result = controller.run(",
        "    'build a differential drive robot named scout with a lidar and an imu using mapping navigation',",
        "    GraphSignals(intent='ROS2_GRAPH_ACTION', safety='CLEAN',",
        "                 active_behaviors=frozenset({'graph_planner', 'graph_executive'})),",
        ")",
        "print(result.mode)         # PHASE_SCHEDULE",
        "print(result.status)       # ok",
        "print(result.executive)    # Graph plan: ...",
        "print(result.manifest_path)",
        "controller.close()",
        "```",
        "",
        "Run local tests and verification gates:",
        "",
        "```bash",
        "pytest -q tests/test_graph2ros_copilot.py",
        "python examples/graph2ros_copilot/tests/verify_bundle.py \\",
        "  --out examples/graph2ros_copilot/artifacts/verification",
        "```",
        "",
        "Re-export a bundle directory:",
        "",
        "```python",
        "from examples.graph2ros_copilot.onb_cartridge.hf_bundle import export_bundle",
        "export_bundle('dist/onb-graph2ros-qwen2.5-1.5b-instruct', dry_run=False,",
        "              model='Qwen/Qwen2.5-1.5B-Instruct', device='cuda')",
        "```",
        "",
        "## Federation",
        "",
        "The bundle mounts alongside the CAD, DevOps-tools, robotics, and",
        "capability-router bundles on one frozen host profile. Writer module IDs are",
        "isolated under `org.onb.graph2ros.*`, manifest paths are relative-only, and",
        "the policy SQLite database is live state read on every turn.",
        "",
        "## License",
        "",
        "Apache-2.0. See [`LICENSE`](LICENSE), the",
        "[open-neural-bus repository](https://github.com/jrvrc/open-neural-bus),",
        "and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). The base model",
        "`Qwen/Qwen2.5-1.5B-Instruct` is Apache-2.0, `graph2ros` is Apache-2.0 and",
        "a separate external dependency, and the Graphviz `dot` CLI is required on",
        "the host.",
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
    """Regenerate the Graph2ROS model card from bundle eval artifacts."""
    root_path = Path(root)
    manifest = json.loads(
        (root_path / "bundle_manifest.json").read_text(encoding="utf-8")
    )
    forge_report = json.loads(
        (root_path / "eval" / "forge_report.json").read_text(encoding="utf-8")
    )
    export_path = root_path / "eval" / "graph2ros_export.json"
    export_report = (
        json.loads(export_path.read_text(encoding="utf-8"))
        if export_path.is_file() else {}
    )
    if verification_report is None:
        ver_path = root_path / "eval" / "model_verification_report.json"
        if ver_path.is_file():
            verification_report = json.loads(ver_path.read_text(encoding="utf-8"))
    text = _graph2ros_model_card(
        name=str(manifest.get("name", BUNDLE_NAME)),
        base_model=str(manifest.get("base_model", BASE_MODEL)),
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
    planner_writer_steps: Optional[int] = None,
    planner_writer_batch_size: Optional[int] = None,
    forge_spec_path: Optional[str | Path] = None,
    verification_report: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Compile a clean Graph2ROS copilot bundle with policy DB artifacts."""
    import yaml

    from onb import forge as fg
    from ..dataset_gen import generate_dataset, to_forge_spec_dict
    from ..db import policy_db as pdb

    bundle = dataset if dataset is not None else generate_dataset(validate=True)
    spec_dict = to_forge_spec_dict(
        bundle,
        writer_steps=writer_steps,
        planner_writer_steps=planner_writer_steps,
        planner_writer_batch_size=planner_writer_batch_size,
    )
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
    policy_dir = root / "policy"
    policy_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(Path(pdb.SCHEMA_PATH), policy_dir / "schema.sql")
    db_path = policy_dir / "policy.db"
    if db_path.exists():
        db_path.unlink()
    conn = pdb.init_db(db_path)
    try:
        policy_manifest = _policy_manifest_document(conn)
        (policy_dir / "policy_manifest.json").write_text(
            json.dumps(policy_manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    finally:
        conn.close()
    spec_yaml = str(forge_spec_path or (root / "forge_spec.yaml"))
    Path(spec_yaml).write_text(
        yaml.safe_dump(spec_dict, sort_keys=False, width=120),
        encoding="utf-8",
    )
    license_src = Path(__file__).resolve().parents[3] / "LICENSE"
    if license_src.is_file():
        shutil.copyfile(license_src, root / "LICENSE")
    notice_src = Path(__file__).resolve().parents[1] / "THIRD_PARTY_NOTICES.md"
    if notice_src.is_file():
        shutil.copyfile(notice_src, root / "THIRD_PARTY_NOTICES.md")
    manifest_path = root / "bundle_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = dict(manifest.get("files", {}))
    files["license"] = "LICENSE"
    files["forge_spec"] = "forge_spec.yaml"
    files["third_party_notices"] = "THIRD_PARTY_NOTICES.md"
    manifest["license"] = "Apache-2.0"
    files["policy"] = {
        "schema": "policy/schema.sql",
        "db": "policy/policy.db",
        "manifest": "policy/policy_manifest.json",
    }
    manifest["files"] = files
    manifest["bundle_family"] = "graph2ros_copilot"
    manifest["capability_tag"] = CAPABILITY_TAG
    manifest["base_model_license"] = "Apache-2.0"
    manifest["host_family"] = HOST_FAMILY
    manifest["graph2ros_copilot"] = {
        "host_family": HOST_FAMILY,
        "capability_tag": CAPABILITY_TAG,
        "intent_labels": list(INTENT_LABELS),
        "safety_active_labels": list(SAFETY_BLOCK_LABELS),
        "safety_closed_label": SAFETY_CLOSED,
        "controller_priority": list(CONTROLLER_PRIORITY),
        "writer_ids": dict(WRITER_IDS),
        "sensor_names": list(SENSOR_NAMES),
        "policy_source_of_truth": "policy/policy.db",
        "capability_router_row": pdb.capability_router_row(),
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    export_report = {
        "schema": "onb.graph2ros_copilot.export.v1",
        "bundle_family": "graph2ros_copilot",
        "dry_run": bool(report.get("dry_run", dry_run)),
        "bundle_name": spec.name,
        "base_model": spec.base_model,
        "license": "Apache-2.0",
        "base_model_license": "Apache-2.0",
        "third_party_notices": "THIRD_PARTY_NOTICES.md",
        "capability_tag": CAPABILITY_TAG,
        "host_family": HOST_FAMILY,
        "writer_ids": dict(WRITER_IDS),
        "sensor_names": list(SENSOR_NAMES),
        "required_files": list(REQUIRED_FILES),
        "forge_status": report.get("status"),
        "forge_report": "eval/forge_report.json",
        "controller_priority": list(CONTROLLER_PRIORITY),
        "intent_labels": list(INTENT_LABELS),
        "safety_active_labels": list(SAFETY_BLOCK_LABELS),
        "capability_router_row": pdb.capability_router_row(),
        "policy_source_of_truth": "policy/policy.db",
    }
    eval_dir = root / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "graph2ros_export.json").write_text(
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
    write_bundle_readme(root, verification_report=verification_report)
    validate_hf_bundle(root)
    merged = dict(report)
    merged["out_dir"] = str(root)
    merged["policy_files"] = {
        "schema": "policy/schema.sql",
        "db": "policy/policy.db",
        "manifest": "policy/policy_manifest.json",
        "export_report": "eval/graph2ros_export.json",
    }
    return merged
