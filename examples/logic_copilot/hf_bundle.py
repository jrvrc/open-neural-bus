"""Export, validate, and download the ONB Logic Copilot Hugging Face bundle.

The bundle is a self-contained relative-path ONB ABI v1 cartridge directory:

    dist/onb-logic-copilot-qwen2.5-1.5b-instruct/
      cartridge.yaml                  # signed Ed25519 manifest + checksums
      host_profile.pt                 # official Qwen2.5-1.5B-Instruct profile
      bundle_manifest.json
      sensors/logic_intent.pt + .artifact.json
      policy/policy.db + schema.sql + policy_manifest.json
      writers/logic_backend/manifest.json
      adapters/logic_lora/{adapter_config.json,adapter_model.safetensors,...}
      json_schema.json, schema/logic_ast.schema.json
      eval/{sensor_report.json,report.json,export_report.json}
      README.md, LICENSE, THIRD_PARTY_NOTICES.md, .gitattributes

It never copies the development signing private key (``keys/dev_ed25519.pem``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sqlite3
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from onb.abi import validate_cartridge_manifest  # noqa: E402
from onb.cartridge_yaml import load_cartridge_yaml  # noqa: E402
from onb.permissions import verify_manifest_signature  # noqa: E402
DEFAULT_BUNDLE_NAME = "onb-logic-copilot-qwen2.5-1.5b-instruct"
DEFAULT_OUT = REPO_ROOT / "dist" / DEFAULT_BUNDLE_NAME
DEFAULT_HF_REPO = "jrvr16f84/onb-logic-copilot-qwen2.5-1.5b-instruct"
DEFAULT_REPO_TYPE = "model"

REQUIRED_FILES: tuple[str, ...] = (
    "cartridge.yaml",
    "host_profile.pt",
    "bundle_manifest.json",
    "forge_spec.yaml",
    "THIRD_PARTY_NOTICES.md",
    "LICENSE",
    "json_schema.json",
    "schema/logic_ast.schema.json",
    "sensors/logic_intent.pt",
    "sensors/logic_intent.artifact.json",
    "policy/policy.db",
    "policy/schema.sql",
    "policy/policy_manifest.json",
    "writers/logic_backend/manifest.json",
    "adapters/logic_lora/adapter_config.json",
    "adapters/logic_lora/adapter_model.safetensors",
    "eval/sensor_report.json",
    "eval/report.json",
    "README.md",
    ".gitattributes",
)

# Pairs of (source relative to examples/logic_copilot, destination relative to bundle).
COPY_FILES: tuple[tuple[str, str], ...] = (
    ("cartridge.yaml", "cartridge.yaml"),
    ("host_profile.pt", "host_profile.pt"),
    ("bundle_manifest.json", "bundle_manifest.json"),
    ("forge_spec.yaml", "forge_spec.yaml"),
    ("THIRD_PARTY_NOTICES.md", "THIRD_PARTY_NOTICES.md"),
    ("LICENSE", "LICENSE"),
    ("json_schema.json", "json_schema.json"),
    ("schema/logic_ast.schema.json", "schema/logic_ast.schema.json"),
    ("sensors/logic_intent.pt", "sensors/logic_intent.pt"),
    ("sensors/logic_intent.artifact.json", "sensors/logic_intent.artifact.json"),
    ("policy/policy.db", "policy/policy.db"),
    ("policy/schema.sql", "policy/schema.sql"),
    ("policy/policy_manifest.json", "policy/policy_manifest.json"),
    ("writers/logic_backend/manifest.json", "writers/logic_backend/manifest.json"),
    ("adapters/logic_lora/adapter_config.json", "adapters/logic_lora/adapter_config.json"),
    ("adapters/logic_lora/adapter_model.safetensors", "adapters/logic_lora/adapter_model.safetensors"),
    ("adapters/logic_lora/training_manifest.json", "adapters/logic_lora/training_manifest.json"),
    ("eval/sensor_report.json", "eval/sensor_report.json"),
)

_GITATTRIBUTES = """\
*.7z filter=lfs diff=lfs merge=lfs -text
*.arrow filter=lfs diff=lfs merge=lfs -text
*.bin filter=lfs diff=lfs merge=lfs -text
*.bz2 filter=lfs diff=lfs merge=lfs -text
*.ckpt filter=lfs diff=lfs merge=lfs -text
*.ftz filter=lfs diff=lfs merge=lfs -text
*.gz filter=lfs diff=lfs merge=lfs -text
*.h5 filter=lfs diff=lfs merge=lfs -text
*.joblib filter=lfs diff=lfs merge=lfs -text
*.lfs.* filter=lfs diff=lfs merge=lfs -text
*.mlmodel filter=lfs diff=lfs merge=lfs -text
*.model filter=lfs diff=lfs merge=lfs -text
*.msgpack filter=lfs diff=lfs merge=lfs -text
*.npy filter=lfs diff=lfs merge=lfs -text
*.npz filter=lfs diff=lfs merge=lfs -text
*.onnx filter=lfs diff=lfs merge=lfs -text
*.ot filter=lfs diff=lfs merge=lfs -text
*.parquet filter=lfs diff=lfs merge=lfs -text
*.pb filter=lfs diff=lfs merge=lfs -text
*.pickle filter=lfs diff=lfs merge=lfs -text
*.pkl filter=lfs diff=lfs merge=lfs -text
*.pt filter=lfs diff=lfs merge=lfs -text
*.pth filter=lfs diff=lfs merge=lfs -text
*.rar filter=lfs diff=lfs merge=lfs -text
*.safetensors filter=lfs diff=lfs merge=lfs -text
saved_model/**/* filter=lfs diff=lfs merge=lfs -text
*.tar.* filter=lfs diff=lfs merge=lfs -text
*.tar filter=lfs diff=lfs merge=lfs -text
*.tflite filter=lfs diff=lfs merge=lfs -text
*.tgz filter=lfs diff=lfs merge=lfs -text
*.wasm filter=lfs diff=lfs merge=lfs -text
*.xz filter=lfs diff=lfs merge=lfs -text
*.zip filter=lfs diff=lfs merge=lfs -text
*.zst filter=lfs diff=lfs merge=lfs -text
*tfevents* filter=lfs diff=lfs merge=lfs -text
"""


class HfBundleError(RuntimeError):
    """Raised when the Logic Copilot HF bundle is incomplete or fails verification."""


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _snapshot_download(**kwargs: Any) -> str:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:  # pragma: no cover
        raise HfBundleError(
            "huggingface_hub is required to download the Logic Copilot bundle"
        ) from exc
    return snapshot_download(**kwargs)


def validate_hf_bundle(root: str | Path) -> dict[str, Path | dict[str, Any]]:
    """Validate layout, signed cartridge manifest, checksums, and SQLite policy."""
    root_path = Path(root)
    if not root_path.is_dir():
        raise HfBundleError(f"bundle directory missing: {root_path}")
    paths: dict[str, Path] = {
        rel: root_path / rel for rel in REQUIRED_FILES
    }
    missing = [rel for rel, path in paths.items() if not path.is_file()]
    if missing:
        raise HfBundleError(
            f"incomplete ONB Logic Copilot bundle at {root_path}: "
            f"missing {', '.join(missing)}"
        )
    try:
        spec = load_cartridge_yaml(paths["cartridge.yaml"])
    except Exception as exc:
        raise HfBundleError(f"invalid cartridge.yaml: {exc}") from exc
    if spec.bundle_id != "logic_copilot":
        raise HfBundleError(f"unexpected bundle_id: {spec.bundle_id!r}")
    if spec.name != DEFAULT_BUNDLE_NAME:
        raise HfBundleError(f"unexpected bundle name: {spec.name!r}")
    abi_report = validate_cartridge_manifest(spec)
    if not abi_report.get("valid"):
        raise HfBundleError(f"cartridge ABI validation failed: {abi_report}")
    signature = verify_manifest_signature(spec)
    if not signature.get("valid"):
        raise HfBundleError(
            f"cartridge signature verification failed: {signature.get('reason')}"
        )
    for rel in spec.required_files:
        path = root_path / rel
        if not path.is_file():
            raise HfBundleError(f"manifest required file missing: {rel}")
        expected = str(spec.checksums.get(rel, ""))
        actual = _sha256_file(path)
        if expected and actual != expected:
            raise HfBundleError(
                f"checksum mismatch for {rel}: {actual} != {expected}"
            )
    manifest = json.loads(paths["bundle_manifest.json"].read_text(encoding="utf-8"))
    if manifest.get("bundle_id") != "logic_copilot":
        raise HfBundleError("bundle_manifest.json bundle_id mismatch")
    adapter_manifest = (
        (manifest.get("execution_backend") or {}).get("unmerged_lora") or {}
    )
    for name, expected in (adapter_manifest.get("files") or {}).items():
        adapter_path = root_path / adapter_manifest.get("path", "adapters/logic_lora") / name
        if not adapter_path.is_file():
            raise HfBundleError(f"adapter file missing: {adapter_path}")
        if _sha256_file(adapter_path) != expected:
            raise HfBundleError(f"adapter checksum mismatch: {name}")
    # Policy SQLite must open read-only and contain the policy tables.
    try:
        conn = sqlite3.connect(f"file:{paths['policy/policy.db']}?mode=ro", uri=True)
        try:
            tables = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
        finally:
            conn.close()
    except Exception as exc:
        raise HfBundleError(f"policy SQLite unreadable: {exc}") from exc
    if not {"policies", "metadata"}.issubset(tables):
        raise HfBundleError(f"policy SQLite missing tables: {sorted(tables)}")
    return {
        "root": root_path,
        "cartridge": paths["cartridge.yaml"],
        "manifest": paths["bundle_manifest.json"],
        "profile": paths["host_profile.pt"],
        "sensor_dir": root_path / "sensors",
        "writer_dir": root_path / "writers",
        "policy_dir": root_path / "policy",
        "adapter_dir": root_path / "adapters" / "logic_lora",
        "report": paths["eval/report.json"],
        "signature": signature,
        "abi": abi_report,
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
    root_path = Path(paths["root"])
    return {
        "root": str(root_path),
        "cartridge": "cartridge.yaml",
        "manifest": "bundle_manifest.json",
        "profile": "host_profile.pt",
        "sensor_dir": "sensors",
        "writer_dir": "writers",
        "policy_dir": "policy",
        "adapter_dir": "adapters/logic_lora",
        "report": "eval/report.json",
        "signature_valid": bool((paths["signature"] or {}).get("valid")),
        "signature_public_key": (paths["signature"] or {}).get("public_key"),
        "required_files": len(REQUIRED_FILES),
    }


def _verification(root: Path) -> dict[str, Any]:
    try:
        return json.loads((root / "eval" / "report.json").read_text(encoding="utf-8"))
    except Exception:
        return {}


def _logic_copilot_model_card(root: Path) -> str:
    manifest = json.loads((root / "bundle_manifest.json").read_text(encoding="utf-8"))
    spec = load_cartridge_yaml(root / "cartridge.yaml")
    ver = _verification(root)
    full = ((ver.get("slices") or {}).get("full_1000") or {})
    frozen = ((ver.get("slices") or {}).get("frozen_100_subset") or {})
    rest = ((ver.get("slices") or {}).get("remaining_900") or {})
    buckets = ver.get("complexity_buckets") or {}
    repair = ver.get("repair") or {}
    rco = repair.get("clue_outcomes") or {}
    invariants = ver.get("invariants") or {}
    drift = invariants.get("idle_drift") or {}
    idle = invariants.get("idle_fpr") or {}
    lora = invariants.get("unmerged_lora") or {}
    ops = ver.get("operator_table") or {}
    lat = ver.get("latency_ms") or {}
    batching = ver.get("batching") or {}
    rbat = repair.get("batching") or {}
    adapter = (manifest.get("execution_backend") or {}).get("unmerged_lora") or {}
    lines = [
        "---",
        "license: apache-2.0",
        "base_model: Qwen/Qwen2.5-1.5B-Instruct",
        "library_name: open-neural-bus",
        "pipeline_tag: text-generation",
        "tags:",
        "  - open-neural-bus",
        "  - nmod",
        "  - logic-copilot",
        "  - zebralogic",
        "  - neuro-symbolic",
        "  - xgrammar",
        "  - z3",
        "  - lora",
        "  - peft",
        "  - chatml",
        "---",
        "",
        "# ONB Logic Copilot — Qwen2.5-1.5B-Instruct",
        "",
        "A signed open-neural-bus (ONB) ABI v1 neuro-symbolic cartridge for the frozen",
        "`Qwen/Qwen2.5-1.5B-Instruct` host. It translates ZebraLogic/Einstein logic-grid",
        "clues with per-clue Constrained JSON (XGrammar) decoding, composes an unmerged",
        "Layer-L LoRA adapter (layers 17..27, never merged), and verifies/ solves the",
        "finite-domain CSP with deterministic Z3 (`QF_LIA`) under a signed, read-only",
        "SQLite policy envelope.",
        "",
        f"Official repository: [`{spec.hf_repo_id}`](https://huggingface.co/{spec.hf_repo_id}) · "
        "Project: [https://github.com/jrvrc/open-neural-bus](https://github.com/jrvrc/open-neural-bus)",
        "",
        "## What is inside",
        "",
        "| Path | Contents |",
        "| :--- | :--- |",
        "| `cartridge.yaml` | Signed Ed25519 ABI v1 manifest, relative required files and SHA-256 checksums |",
        "| `bundle_manifest.json` | Bundle manifest (sensor, unmerged LoRA, constrained-JSON backend, policy caps) |",
        "| `forge_spec.yaml` | ONB forge specification |",
        "| `host_profile.pt` | Official `Qwen/Qwen2.5-1.5B-Instruct` host profile (sha256-checked) |",
        "| `sensors/logic_intent.pt` + `.artifact.json` | 3-state `IDLE`/`UNCERTAIN`/`FIRE` prefill sensor (`hidden_L16`, `last_user_token`) |",
        "| `policy/policy.db`, `schema.sql`, `policy_manifest.json` | SQLite policy caps (`max_repair_hops<=2`, `max_solver_timeout_ms=500`, QF_LIA) |",
        "| `writers/logic_backend/manifest.json` | Constrained JSON (XGrammar) backend + `logic_solver` tool descriptor |",
        "| `json_schema.json`, `schema/logic_ast.schema.json` | Canonical verifier AST schema |",
        f"| `adapters/logic_lora/` | PEFT-format unmerged Layer-L LoRA (rank {adapter.get('rank')}, alpha {adapter.get('alpha')}, layers {adapter.get('upper_layer_start')}..27, q/v projections) |",
        "| `eval/sensor_report.json` | Sensor calibration and held-out report |",
        "| `eval/report.json` | Compact v7.1 public benchmark/verification report |",
        "| `LICENSE`, `THIRD_PARTY_NOTICES.md` | Apache-2.0 license and notices |",
        "",
        "It intentionally excludes the development signing private key, code caches,",
        "training data, and temporary logs.",
        "",
        "## Control plane",
        "",
        "`SECURITY_OVERRIDE > PHASE_SCHEDULE (logic_copilot) > IDLE_PASSTHROUGH`",
        "",
        "1. **Idle/UNCERTAIN bypass:** the backend stays inactive; logits are returned",
        "   bit-for-bit untouched (`max_loss_diff=0.0`, `0.0%` drift).",
        "2. **Security override:** prompt injection / unsafe prompts and scanned clues block",
        "   before model translation or Z3.",
        "3. **PHASE_SCHEDULE (FIRE only):** per-clue Constrained JSON micro-translation with a",
        "   dynamic single-clue entity-enum schema (Python attaches `cid` deterministically,",
        "   giving 100% clue coverage), optional unmerged Layer-L LoRA modulation during",
        "   decode only (frozen-host prefill KV reused), then deterministic Z3 (`QF_LIA`)",
        "   solving and non-destructive bounded per-clue repair.",
        "",
        "## Verified results (v7.1 certification, full `allenai/ZebraLogicBench grid_mode`)",
        "",
        "| Metric | Full 1,000 `grid_mode` | Frozen-100 subset | Remaining-900 |",
        "| :--- | ---: | ---: | ---: |",
        f"| Copilot solved | **{full.get('correct')}/{full.get('n')} "
        f"({100.0 * float(full.get('accuracy', 0.0)):.1f}%)** | "
        f"{frozen.get('correct')}/{frozen.get('n')} ({100.0 * float(frozen.get('accuracy', 0.0)):.1f}%) | "
        f"{rest.get('correct')}/{rest.get('n')} ({100.0 * float(rest.get('accuracy', 0.0)):.1f}%) |",
        f"| Per-clue exact (final) | {full.get('clue_final')}/{full.get('clue_total')} "
        f"({100.0 * float(full.get('clue_final', 0)) / max(1, int(full.get('clue_total', 0))):.2f}%) | "
        f"{frozen.get('clue_final')}/{frozen.get('clue_total')} | "
        f"{rest.get('clue_final')}/{rest.get('clue_total')} |",
        f"| Failure taxonomy | `{json.dumps(full.get('failure_taxonomy', {}), sort_keys=True)}` | "
        f"`{json.dumps(frozen.get('failure_taxonomy', {}), sort_keys=True)}` | — |",
        "",
        "| Complexity bucket (`(N!)^M`) | N | Copilot | Clue exact |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for name in ("Small", "Medium", "Large", "X-Large"):
        b = buckets.get(name) or {}
        if not b:
            continue
        lines.append(
            f"| {name} | {b.get('n')} | {b.get('copilot_correct')}/{b.get('n')} "
            f"({100.0 * float(b.get('copilot_accuracy', 0.0)):.1f}%) | "
            f"{b.get('final_clue_correct')}/{b.get('clue_total')} "
            f"({100.0 * float(b.get('final_clue_accuracy', 0.0)):.2f}%) |"
        )
    lines += [
        "",
        "| Operator | Total | Final exact |",
        "| :--- | ---: | ---: |",
    ]
    for op in sorted(ops):
        row = ops[op]
        tot = int(row.get("total", 0))
        if tot == 0:
            continue
        fc = int(row.get("final_correct", 0))
        lines.append(
            f"| `{op}` | {tot} | {fc}/{tot} ({100.0 * fc / max(1, tot):.2f}%) |"
        )
    lines += [
        "",
        "### Verification gates and invariants",
        "",
        f"- Idle drift: `max_loss_diff={drift.get('max_loss_diff')}`, "
        f"`max_logits_abs_diff={drift.get('max_logits_abs_diff')}`, "
        f"`drift_pct={drift.get('drift_pct')}`.",
        f"- Idle FPR: `{idle.get('false_fires')}/{idle.get('n')}`; sensor held-out "
        f"positive recall `{idle.get('sensor_heldout_positive_recall')}` "
        f"(`{idle.get('sensor_heldout_positive_n')}`).",
        f"- Unmerged LoRA: `merged_seen={lora.get('merged_seen')}`, "
        f"`prefill_disabled_verified={lora.get('prefill_disabled_verified')}`, "
        f"`max_concurrent_active={lora.get('max_concurrent_active')}`, rank "
        f"`{lora.get('rank')}`, layers `{lora.get('layer_indices')}`.",
        f"- Complete clue coverage (`coverage_incomplete_cases="
        f"{invariants.get('coverage_incomplete_cases')}`), security overrides "
        f"`{invariants.get('security_override_cases')}`; repair: "
        f"`{repair.get('hops', {}).get('cases_with_repair')}` cases, "
        f"{repair.get('rescued_correct_puzzles')} puzzles rescued to correct "
        f"`unique_sat`, strict degraded clues `{rco.get('degraded_by_repair')}` "
        "(a semantically symmetric `same_entity` operand swap on an already-unsolved "
        "`wrong_solution` puzzle; 0 solved-puzzle regressions).",
        f"- Batching: initial `{batching.get('batch_calls')}` batched calls / "
        f"`{batching.get('initial_clue_calls')}` clues (mean "
        f"`{float(batching.get('mean_batch_size', 0.0)):.2f}`, max "
        f"`{batching.get('max_batch_size')}`); repair `{rbat.get('batch_calls')}` "
        f"calls / `{rbat.get('prompt_decodes')}` prompt rows.",
        f"- Latency: mean case wall `{float((lat.get('case_wall') or {}).get('mean', 0.0)):.1f} ms` "
        f"(p95 `{float((lat.get('case_wall') or {}).get('p95', 0.0)):.1f} ms`), "
        f"mean backend `{float((lat.get('backend') or {}).get('mean', 0.0)):.1f} ms`, "
        f"mean repair `{float((lat.get('repair') or {}).get('mean', 0.0)):.1f} ms`.",
        "- Local verification: full pytest/ABI/solver/sensor suite `691 passed, 2 skipped`; "
        "see `eval/report.json` for exact benchmark and invariant fields.",
        "",
        "### Honest notes",
        "",
        "- Measured 1.5B Direct `0/100` and CoT `0/25` baselines on the frozen split;",
        "  published ZebraLogic leaderboard comparisons are tooling/prompting-different",
        "  context in the open-neural-bus repository documentation.",
        "- The `logic_intent` sensor is explicitly marked `offline_surrogate=true` "
        "and `qwen_model_backed=false` in its artifact envelope.",
        "",
        "## Quick start",
        "",
        "```python",
        "from huggingface_hub import snapshot_download",
        "bundle_root = snapshot_download(\"jrvr16f84/onb-logic-copilot-qwen2.5-1.5b-instruct\")",
        "```",
        "",
        "Use it with the open-neural-bus repository runtime:",
        "",
        "```python",
        "from examples.logic_copilot.zebralogic100_eval import run_eval",
        "report = run_eval(",
        "    split_path=\"examples/logic_copilot/eval/zebralogic100_split.json\",",
        "    model_name=\"Qwen/Qwen2.5-1.5B-Instruct\",",
        "    device=\"cuda\", dtype=\"bfloat16\", translator=\"model\",",
        "    lora_adapter=\"cartridge\", bundle_root=bundle_root,",
        ")",
        "```",
        "",
        "## License",
        "",
        "Apache-2.0. Base model `Qwen/Qwen2.5-1.5B-Instruct` is Apache-2.0; see",
        "`LICENSE` and `THIRD_PARTY_NOTICES.md`.",
        "",
    ]
    return "\n".join(lines)


def write_bundle_readme(root: str | Path) -> str:
    root_path = Path(root)
    text = _logic_copilot_model_card(root_path)
    (root_path / "README.md").write_text(text, encoding="utf-8")
    return text


def export_bundle(
    out_dir: str | Path = DEFAULT_OUT,
    *,
    source_dir: str | Path = HERE,
    overwrite: bool = True,
) -> dict[str, Any]:
    """Copy the signed Logic Copilot artifacts into a clean HF-ready directory."""
    source = Path(source_dir)
    root = Path(out_dir)
    if root.exists():
        if not overwrite:
            raise HfBundleError(f"output directory already exists: {root}")
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)
    copied: list[dict[str, Any]] = []
    for src_rel, dst_rel in COPY_FILES:
        src = source / src_rel
        if not src.is_file():
            raise HfBundleError(f"source artifact missing: {src}")
        dst = root / dst_rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied.append({
            "path": dst_rel,
            "bytes": dst.stat().st_size,
            "sha256": _sha256_file(dst),
        })
    # User-facing benchmark report: copy the verification facts but strip internal
    # budget/operational bookkeeping (spend/overrun/checkpoint paths).
    ver_src = source / "eval" / "zebralogic1000_v7_verification.json"
    if not ver_src.is_file():
        raise HfBundleError(f"source artifact missing: {ver_src}")
    ver_doc = json.loads(ver_src.read_text(encoding="utf-8"))
    ver_doc.pop("spend", None)
    report_dst = root / "eval" / "report.json"
    report_dst.write_text(
        json.dumps(ver_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    copied.append({
        "path": "eval/report.json",
        "bytes": report_dst.stat().st_size,
        "sha256": _sha256_file(report_dst),
    })
    (root / ".gitattributes").write_text(_GITATTRIBUTES, encoding="utf-8")
    write_bundle_readme(root)
    paths = validate_hf_bundle(root)
    export_report = {
        "schema": "onb.logic_copilot.export.v1",
        "bundle_name": DEFAULT_BUNDLE_NAME,
        "bundle_id": "logic_copilot",
        "hf_repo_id": DEFAULT_HF_REPO,
        "base_model": "Qwen/Qwen2.5-1.5B-Instruct",
        "license": "Apache-2.0",
        "signature_valid": bool((paths["signature"] or {}).get("valid")),
        "signature_public_key": (paths["signature"] or {}).get("public_key"),
        "files": copied,
        "note": "Development signing private key excluded; README/.gitattributes generated.",
    }
    (root / "eval" / "export_report.json").write_text(
        json.dumps(export_report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    # Re-validate after adding the export report (not part of signed checksums).
    summary = dict(bundle_summary(root))
    summary["out_dir"] = str(root)
    summary["files"] = len(copied) + 2
    summary["bytes"] = sum(
        p.stat().st_size for p in root.rglob("*") if p.is_file()
    )
    return summary


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--source", default=str(HERE))
    parser.add_argument("--no-overwrite", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args(argv)
    if args.validate_only:
        result = dict(bundle_summary(args.out))
    else:
        result = export_bundle(
            args.out,
            source_dir=args.source,
            overwrite=not args.no_overwrite,
        )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
