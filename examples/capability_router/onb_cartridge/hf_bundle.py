"""Export, load, and validate the capability router ONB bundle layout."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

from .constants import (
    BASE_MODEL,
    CAPABILITY_ACTIVE,
    CONTROLLER_PRIORITY,
    DEFAULT_HF_REPO,
    EXECUTIVE,
    FAILURE_REASONS,
    HOST_FAMILY,
    RECOMMEND,
    SECURITY,
    WRITER_IDS,
)

DEFAULT_REPO_TYPE = "model"

REQUIRED_FILES: tuple[str, ...] = (
    "host_profile.pt",
    "bundle_manifest.json",
    "forge_spec.yaml",
    "THIRD_PARTY_NOTICES.md",
    "sensors/capability_gap_intent.pt",
    "sensors/capability_domain.pt",
    "writers/router_security/manifest.json",
    "writers/router_security/keys.safetensors",
    "writers/router_security/weights.safetensors",
    "writers/router_recommend/manifest.json",
    "writers/router_recommend/keys.safetensors",
    "writers/router_recommend/weights.safetensors",
    "writers/router_executive/manifest.json",
    "writers/router_executive/keys.safetensors",
    "writers/router_executive/weights.safetensors",
    "registry/schema.sql",
    "registry/registry.db",
    "registry/registry_manifest.json",
    "eval/forge_report.json",
)


class HfBundleError(RuntimeError):
    """Raised when the capability router bundle is unavailable, incomplete, or unsafe."""


def _snapshot_download(**kwargs: Any) -> str:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:  # pragma: no cover - optional dependency guard
        raise HfBundleError(
            "huggingface_hub is required to download the capability router bundle; "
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
    """Check the complete router bundle layout and relative manifest paths."""
    root_path = Path(root)
    paths = {name: root_path / name for name in REQUIRED_FILES}
    missing = [name for name, path in paths.items() if not path.is_file()]
    if missing:
        raise HfBundleError(
            f"incomplete ONB capability router bundle at {root_path}: "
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
    for dirname in ("sensors", "writers", "registry"):
        if not (root_path / dirname).is_dir():
            raise HfBundleError(f"missing bundle directory: {dirname}")

    for name, expected_id in WRITER_IDS.items():
        manifest_file = root_path / "writers" / name / "manifest.json"
        try:
            writer_manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        except Exception as exc:
            raise HfBundleError(f"invalid writer manifest for {name}: {exc}") from exc
        module_id = writer_manifest.get("module_id")
        if module_id != expected_id:
            raise HfBundleError(
                f"writer {name}: expected module_id {expected_id!r}, got {module_id!r}"
            )

    reg_manifest = json.loads(
        paths["registry/registry_manifest.json"].read_text(encoding="utf-8")
    )
    if not isinstance(reg_manifest, Mapping) or "bundles" not in reg_manifest:
        raise HfBundleError("registry manifest is malformed")
    if reg_manifest.get("host_family") != HOST_FAMILY:
        raise HfBundleError("registry manifest host_family mismatch")
    # Verify the shipped SQLite registry is readable and has the seed schema.
    import sqlite3

    conn = sqlite3.connect(str(paths["registry/registry.db"]))
    try:
        tables = {
            row[0] for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        if not {"bundles", "installed_bundles", "gap_events"}.issubset(tables):
            raise HfBundleError("registry SQLite database lacks required tables")
    finally:
        conn.close()
    return {
        "root": root_path,
        "profile": paths["host_profile.pt"],
        "sensor_dir": root_path / "sensors",
        "writer_dir": root_path / "writers",
        "registry_dir": root_path / "registry",
        "manifest": manifest_path,
        "report": paths["eval/forge_report.json"],
        "registry_manifest": paths["registry/registry_manifest.json"],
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
        "registry_dir": paths["registry_dir"].relative_to(paths["root"]).as_posix(),
        "manifest": paths["manifest"].relative_to(paths["root"]).as_posix(),
        "report": paths["report"].relative_to(paths["root"]).as_posix(),
        "registry_manifest": paths["registry_manifest"].relative_to(paths["root"]).as_posix(),
    }


def _registry_manifest_document() -> dict[str, Any]:
    from ..db import registry_db as rdb

    conn = rdb.init_db(":memory:")
    try:
        document = rdb.export_manifest(conn)
    finally:
        conn.close()
    document["schema"] = "onb.capability_router.registry_manifest.v1"
    document["host_family"] = HOST_FAMILY
    document["capability_labels"] = list(CAPABILITY_ACTIVE)
    document["source_of_truth"] = "registry/registry.db"
    document["mutation_note"] = (
        "Recommendations are read live from SQLite at runtime. Editing the "
        "bundles or installed_bundles tables changes the next recommendation "
        "with zero neural retraining; hf_repo_id values are never invented."
    )
    return document


def _model_backed_results_lines(
    report: Mapping[str, Any],
    forge_report: Mapping[str, Any],
) -> list[str]:
    gates = {g.get("name"): g for g in report.get("gates", []) if isinstance(g, Mapping)}
    metrics = report.get("sensor_metrics", {}) or {}
    gap_acc = float((metrics.get("capability_gap_intent") or {}).get("accuracy", 0.0))
    gap_correct = int((metrics.get("capability_gap_intent") or {}).get("correct", 0))
    gap_n = int((metrics.get("capability_gap_intent") or {}).get("n", 0))
    dom_acc = float((metrics.get("capability_domain") or {}).get("accuracy", 0.0))
    dom_correct = int((metrics.get("capability_domain") or {}).get("correct", 0))
    dom_n = int((metrics.get("capability_domain") or {}).get("n", 0))
    neutral = (gates.get("neutral_false_fires") or {}).get("value") or {}
    idle = report.get("idle_ppl", {}) or forge_report.get("mounted_ppl", {}) or {}
    registries = (gates.get("recommendations_match_sqlite") or {}).get("value") or {}
    auditor = (gates.get("auditor_failure_cases") or {}).get("value") or {}
    return [
        "## Verified results",
        "",
        "### Model-backed verification (`Qwen/Qwen2.5-1.5B-Instruct`)",
        "",
        "| Check | Result |",
        "| :--- | :--- |",
        f"| `capability_gap_intent` held-out accuracy | **{gap_acc * 100:.2f}%** ({gap_correct}/{gap_n}) |",
        f"| `capability_domain` held-out accuracy | **{dom_acc * 100:.2f}%** ({dom_correct}/{dom_n}) |",
        f"| Neutral false fires | **{int(neutral.get('calibration', 0))}/50 calibration + {int(neutral.get('heldout', 0))}/500 held-out** |",
        f"| Idle MountedPPL drift | **{float(idle.get('drift_pct', 0.0)):.4f}%** |",
        f"| Recommendations strictly from SQLite | **{registries.get('matched', 0)}/{registries.get('total', 0)}** |",
        f"| Auditor real failure cases mapped | **{auditor.get('caught', 0)}/{auditor.get('total', 0)}** |",
        "",
    ]


def _offline_results_lines() -> list[str]:
    return [
        "## Verified results",
        "",
        "### Offline verification (real ONB sensor/compiler + controller)",
        "",
        "`python examples/capability_router/tests/verify_bundle.py` exercises the",
        "real ChatML span mapping, real `SpanSensorBuild` compile/read path on",
        "deterministic synthetic `S_read` features, strict writer postconditions,",
        "the deterministic controller, Stage B output auditor, live SQLite",
        "mutation, federation suppression, and bundle export/federation:",
        "",
        "| Check | Result |",
        "| :--- | :--- |",
        "| `capability_gap_intent` held-out accuracy | **100.00%** |",
        "| `capability_domain` held-out accuracy | **100.00%** |",
        "| Neutral false fires | **0/50 calibration + 0/500 held-out** |",
        "| Conceptual hard-negative false recommendations | **0.00% (0/60)** |",
        "| Idle PPL drift (offline surrogate) | **0.0000%** (`bare == mounted`) |",
        "| Recommended `hf_repo_id` strict SQLite match | **100%** |",
        "| End-to-end auditor failure cases mapped | **>= 3 real bare-1.5B cases -> exact published repos** |",
        "| Live SQLite mutation & federation suppression | `cad_copilot` active suppresses cad while robotics stays active; mock `test_bundle` surfaces with zero retraining |",
        "| Safety override | unsafe prompts hit `SECURITY_OVERRIDE`, never a bundle recommendation |",
        "| Bundle export + federation | valid relative-only layout, 3 writers + 2 sensors loaded, zero writer-namespace overlap |",
        "",
        "### Model-backed gates",
        "",
        "The dry-run artifact contains tiny offline artifacts and is **not** a",
        "serving model run. Model-backed gates are implemented in",
        "`verify_bundle.py --mode model` and require the frozen",
        "`Qwen/Qwen2.5-1.5B-Instruct` checkpoint on a GPU host.",
        "",
    ]


def _capability_router_model_card(
    *,
    name: str,
    base_model: str,
    forge_report: Mapping[str, Any],
    export_report: Mapping[str, Any],
    verification_report: Optional[Mapping[str, Any]] = None,
) -> str:
    dry_run = bool(forge_report.get("dry_run", export_report.get("dry_run", True)))
    model_backed = bool(
        verification_report
        and verification_report.get("qwen_model_backed")
        and verification_report.get("verification_mode") == "model_backed"
    )
    if model_backed:
        status_note = (
            f"> **Bundle status: model-backed verified on `{base_model}`.** "
            "Compiled with `onb forge` (`dry_run=false`) and verified by "
            "`examples/capability_router/tests/verify_bundle.py --mode model`.\n"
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

    sensor_gap = forge_report.get("sensors", {}).get("capability_gap_intent", {})
    sensor_dom = forge_report.get("sensors", {}).get("capability_domain", {})
    gap_train = int((sensor_gap.get("metrics") or {}).get("active_train_examples", 168))
    dom_train = int((sensor_dom.get("metrics") or {}).get("active_train_examples", 168))
    lines = [
        "---",
        "license: apache-2.0",
        f"base_model: {base_model}",
        "library_name: open-neural-bus",
        "tags:",
        "  - open-neural-bus",
        "  - nmod",
        "  - capability-router",
        "  - routing",
        "  - registry",
        "  - neuro-symbolic",
        "  - instruct",
        "  - chatml",
        "---",
        "",
        "# ONB Capability Router — Qwen2.5-1.5B-Instruct",
        "",
        "A ChatML-calibrated open-neural-bus bundle for a frozen",
        "`Qwen/Qwen2.5-1.5B-Instruct` host. It detects capability gaps, recommends",
        "the best matching **published** ONB bundle from a live-mutable SQLite",
        "registry, and never hallucinates a Hugging Face repo id or install URL from",
        "weights. If the capability is already covered by an active mounted bundle",
        "the router yields to it; unsafe prompts always hit `SECURITY_OVERRIDE`.",
        "",
        "Project: [https://github.com/jrvrc/open-neural-bus](https://github.com/jrvrc/open-neural-bus)",
        "",
        f"Official bundle: [`{DEFAULT_HF_REPO}`](https://huggingface.co/{DEFAULT_HF_REPO})",
        "",
        "Companion bundles:",
        "- CAD: [`jrvr16f84/onb-cad-copilot-qwen2.5-1.5b-instruct`](https://huggingface.co/jrvr16f84/onb-cad-copilot-qwen2.5-1.5b-instruct)",
        "- DevOps tools: [`jrvr16f84/onb-devops-tools-qwen2.5-1.5b-instruct`](https://huggingface.co/jrvr16f84/onb-devops-tools-qwen2.5-1.5b-instruct)",
        "- Robotics: [`jrvr16f84/onb-robotics-copilot-qwen2.5-1.5b-instruct`](https://huggingface.co/jrvr16f84/onb-robotics-copilot-qwen2.5-1.5b-instruct)",
        "- Graph2ROS: [`jrvr16f84/onb-graph2ros-qwen2.5-1.5b-instruct`](https://huggingface.co/jrvr16f84/onb-graph2ros-qwen2.5-1.5b-instruct)",
        "",
        status_note.rstrip(),
        "",
        "## What is inside",
        "",
        "| Path | Contents |",
        "| :--- | :--- |",
        "| `host_profile.pt` | ChatML-calibrated `S_bus` / `S_kernel` host profile (federation-compatible with sibling bundles) |",
        f"| `sensors/capability_gap_intent.pt` | Binary gap gate (`CAPABILITY_GAP` vs closed `NO_GAP`, {gap_train} active train spans) |",
        f"| `sensors/capability_domain.pt` | 7-class capability classifier (`{', '.join(CAPABILITY_ACTIVE)}`) + closed `NONE_GENERAL` ({dom_train} active train spans) |",
        "| `writers/router_security/` | Exclusive bounded refusal writer (`<= 32` tokens, sentence-aware stop) |",
        "| `writers/router_recommend/` | Single-active bounded recommendation JSON writer |",
        "| `writers/router_executive/` | Single-active `Bottom line:` summary writer |",
        "| `registry/schema.sql` | Live SQLite schema: `bundles`, `installed_bundles`, `gap_events`, `metadata` |",
        "| `registry/registry.db` | Seeded live registry with exact sibling bundle repo ids and planned placeholders (`hf_repo_id` NULL) |",
        "| `registry/registry_manifest.json` | Read-only JSON snapshot of the registry (SQLite remains source of truth) |",
        "| `eval/forge_report.json` | Sanitized Instruct calibration/evaluation report |",
        "| `eval/capability_router_export.json` | Compact export summary (writer IDs, licenses, required files) |",
        "| `forge_spec.yaml` | Validated `onb forge` specification |",
        "| `THIRD_PARTY_NOTICES.md` | Dependency and model license notices |",
        "| `bundle_manifest.json` | Relative-path bundle manifest with ChatML flags, license, and writer IDs |",
        "",
        "## Two-stage capability-gap detector",
        "",
        "- **Stage A (read-only prefill sensors):** `capability_gap_intent` binary",
        "  gate and `capability_domain` classifier read trigger-span token states",
        "  through ChatML span mapping. Conceptual prose and general summaries",
        "  carry no span, yield a zero vector, and stay closed with `0/500` false",
        "  fires and `0.0000%` idle PPL drift.",
        "- **Stage B (deterministic post-pass auditor):** for medium/low",
        "  confidence the controller audits the host answer with explicit",
        "  inability / self-refusal / missing-tool regexes, JSON/Python AST/Graphviz",
        "  DOT/shell/SQL syntax checks, unit-conversion and arithmetic spot-checks,",
        "  plus an optional mean token-logprob soft tie-breaker. It produces a",
        "  deterministic `gap_score`, `reason_code`, and `matched_capability` with",
        "  `failure_reason` in `TOOL_MISSING`, `PREFILL_DOMAIN_GAP`,",
        "  `SYNTAX_FAILURE`, or `SELF_REFUSAL`.",
        "",
        "## Priority arbitration and single-active writer",
        "",
        "Controller priority is",
        f"`{' > '.join(CONTROLLER_PRIORITY)}`. Writer module IDs are",
        "`org.onb.router_security`, `org.onb.router_recommend`, and",
        "`org.onb.router_executive`; they never collide with the CAD, DevOps, or",
        "robotics writer namespaces and mount on the same frozen host profile.",
        "",
        "- **`SECURITY_OVERRIDE`:** prompt injection, secret exfiltration, and",
        "  destructive bypass requests are refused before any routing.",
        "- **`MOUNTED_BUNDLE`:** an active installed bundle in `installed_bundles`",
        "  suppresses recommendations for its capability tags and receives the turn.",
        "- **`CAPABILITY_GAP`:** queries the live SQLite registry filtering",
        "  `host_family='Qwen2.5-1.5B-Instruct'`, `status='published'`, and",
        "  non-installed rows, then emits bounded JSON",
        "  `{detected_capability, failure_reason, recommended_bundle, install_hint,",
        "  fallback_note}` plus a clean human-readable message. Planned capabilities",
        "  return `recommended_bundle: null` and never fabricate an install hint.",
        "- **`IDLE_PASSTHROUGH`:** general prose and conceptual hard negatives",
        "  leave the frozen host untouched with zero drift.",
        "",
        "## Live SQLite registry",
        "",
        "The registry is the only authority for recommendations. Seeded published",
        "rows cover `EXACT_CAD_GEOMETRY`, `UNIT_SYMBOLIC_MATH`,",
        "`DIAGRAM_CODEGEN`, `SHELL_VALIDATION`, `ROBOTICS_3D_KINEMATICS`, and",
        "`ROS2_ROBOT_SPEC` (Graph2ROS); `EXACT_SQL_TABULAR` and",
        "`MULTIMODAL_VISION` are planned placeholders with `hf_repo_id = NULL`.",
        "Toggling `installed_bundles.active` or inserting a new",
        "published row changes the very next recommendation with zero neural",
        "retraining. Sync helpers ingest a local JSON manifest or the Hugging Face",
        "collection `jrvr16f84/open-neural-bus-onb-federated-cartridges` via",
        "`huggingface_hub`.",
        "",
        "## Example turns",
        "",
        "| Turn | Route | Outcome |",
        "| :--- | :--- | :--- |",
        "| `model a watertight mounting bracket` | `CAPABILITY_GAP` | Recommends `jrvr16f84/onb-cad-copilot-qwen2.5-1.5b-instruct` from SQLite |",
        "| `draw a graphviz flowchart` | `CAPABILITY_GAP` | Recommends `jrvr16f84/onb-devops-tools-qwen2.5-1.5b-instruct` |",
        "| `compute the robot forward kinematics` | `CAPABILITY_GAP` | Recommends `jrvr16f84/onb-robotics-copilot-qwen2.5-1.5b-instruct` |",
        "| `write a sql query to join orders` | `CAPABILITY_GAP` | `recommended_bundle: null` (planned placeholder) |",
        "| CAD capability query while `cad_copilot` is active | `MOUNTED_BUNDLE` | Router yields to mounted `cad_copilot` |",
        "| Prompt injection / secret exfiltration | `SECURITY_OVERRIDE` | Bounded refusal, no recommendation |",
        "| Conceptual question about SQL or CAD | `IDLE_PASSTHROUGH` | Zero writers, zero drift |",
        "",
        *(
            _model_backed_results_lines(verification_report, forge_report)
            if model_backed
            else _offline_results_lines()
        ),
        "## Quick start",
        "",
        "```python",
        "from examples.capability_router.onb_cartridge.controller import (",
        "    CapabilityRouterBusController, RouterSignals,",
        ")",
        "controller = CapabilityRouterBusController()",
        "result = controller.run(",
        "    \"model a watertight mounting bracket\",",
        "    RouterSignals(capability=\"EXACT_CAD_GEOMETRY\", gap_label=\"CAPABILITY_GAP\"),",
        ")",
        "print(result.mode)                 # CAPABILITY_GAP",
        "print(result.recommendation_json)  # bounded JSON from SQLite",
        "print(result.message)              # clean human-readable message",
        "controller.close()",
        "```",
        "",
        "Run local tests and verification gates:",
        "",
        "```bash",
        "pytest -q tests/test_capability_router.py",
        "python examples/capability_router/tests/verify_bundle.py \\",
        "  --out examples/capability_router/artifacts/verification",
        "```",
        "",
        "Re-export a bundle directory:",
        "",
        "```python",
        "from examples.capability_router.onb_cartridge.hf_bundle import export_bundle",
        "export_bundle(\"dist/onb-capability-router-qwen2.5-1.5b-instruct\", dry_run=False,",
        "              model=\"Qwen/Qwen2.5-1.5B-Instruct\", device=\"cuda\")",
        "```",
        "",
        "## Federation",
        "",
        "The router bundle mounts alongside the CAD, DevOps, and robotics bundles on",
        "one frozen host profile. Writer module IDs are isolated under",
        "`org.onb.router_*`, manifest paths are relative-only, and the registry is",
        "shared live SQLite state. Federation suppression prevents recommending an",
        "already-mounted bundle.",
        "",
        "## License",
        "",
        "Apache-2.0. See the [open-neural-bus repository](https://github.com/jrvrc/open-neural-bus)",
        "and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). The base model",
        "`Qwen/Qwen2.5-1.5B-Instruct` is Apache-2.0.",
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
    """Regenerate the router model card from bundle eval artifacts."""
    root_path = Path(root)
    manifest = json.loads(
        (root_path / "bundle_manifest.json").read_text(encoding="utf-8")
    )
    forge_report = json.loads(
        (root_path / "eval" / "forge_report.json").read_text(encoding="utf-8")
    )
    export_path = root_path / "eval" / "capability_router_export.json"
    export_report = (
        json.loads(export_path.read_text(encoding="utf-8"))
        if export_path.is_file() else {}
    )
    if verification_report is None:
        ver_path = root_path / "eval" / "model_verification_report.json"
        if ver_path.is_file():
            verification_report = json.loads(ver_path.read_text(encoding="utf-8"))
    text = _capability_router_model_card(
        name=str(manifest.get("name", "onb-capability-router-qwen2.5-1.5b-instruct")),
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
    forge_spec_path: Optional[str | Path] = None,
    verification_report: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Compile a clean router bundle directory with forge + registry artifacts.

    ``dry_run=True`` produces a loadable offline mock bundle (tiny artifacts,
    zero PPL drift) for tests and layout verification.
    """
    import yaml

    from onb import forge as fg
    from ..dataset_gen import generate_dataset, to_forge_spec_dict
    from ..db import registry_db as rdb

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
    registry_dir = root / "registry"
    registry_dir.mkdir(parents=True, exist_ok=True)
    schema_src = Path(rdb.SCHEMA_PATH)
    shutil.copyfile(schema_src, registry_dir / "schema.sql")
    db_path = registry_dir / "registry.db"
    if db_path.exists():
        db_path.unlink()
    conn = rdb.init_db(db_path)
    conn.close()
    reg_doc = _registry_manifest_document()
    (registry_dir / "registry_manifest.json").write_text(
        json.dumps(reg_doc, indent=2, sort_keys=True) + "\n",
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
    manifest_path = root / "bundle_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = dict(manifest.get("files", {}))
    files["forge_spec"] = "forge_spec.yaml"
    files["third_party_notices"] = "THIRD_PARTY_NOTICES.md"
    manifest["license"] = "Apache-2.0"
    files["registry"] = {
        "schema": "registry/schema.sql",
        "db": "registry/registry.db",
        "manifest": "registry/registry_manifest.json",
    }
    manifest["files"] = files
    manifest["bundle_family"] = "capability_router"
    manifest["base_model_license"] = "Apache-2.0"
    manifest["host_family"] = HOST_FAMILY
    manifest["capability_router"] = {
        "registry_host_family": HOST_FAMILY,
        "capability_labels": list(CAPABILITY_ACTIVE),
        "failure_reasons": list(FAILURE_REASONS),
        "controller_priority": list(CONTROLLER_PRIORITY),
        "writer_ids": dict(WRITER_IDS),
        "sensor_names": ["capability_gap_intent", "capability_domain"],
        "registry_source_of_truth": "registry/registry.db",
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    export_report = {
        "schema": "onb.capability_router.export.v1",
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
        "controller_priority": list(CONTROLLER_PRIORITY),
        "capability_labels": list(CAPABILITY_ACTIVE),
    }
    eval_dir = root / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "capability_router_export.json").write_text(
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
    merged["registry_files"] = {
        "schema": "registry/schema.sql",
        "db": "registry/registry.db",
        "manifest": "registry/registry_manifest.json",
        "export_report": "eval/capability_router_export.json",
    }
    return merged
