#!/usr/bin/env python3
"""Reproducibly build and sign the ``onb-logic-copilot`` ABI v1 cartridge.

Outputs under ``examples/logic_copilot/``:
- ``json_schema.json`` + ``schema/logic_ast.schema.json`` (XGrammar AST schema)
- ``sensors/logic_intent.pt`` + ABI v1 artifact envelope
- ``policy/policy.db`` + ``policy/policy_manifest.json``
- ``writers/logic_backend/manifest.json`` (Constrained JSON backend descriptor)
- ``bundle_manifest.json`` + ``forge_spec.yaml`` + ``cartridge.yaml`` (signed)
- ``eval/sensor_report.json``

Run from the repository root:
    python examples/logic_copilot/build_bundle.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sqlite3
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from onb.abi import validate_cartridge_manifest  # noqa: E402
from onb.cartridge_yaml import load_cartridge_yaml  # noqa: E402
from onb.permissions import (  # noqa: E402
    generate_keypair,
    load_private_key,
    sign_manifest_dict,
    verify_manifest_signature,
)

from examples.logic_copilot.logic import ast_schema, policy as logic_policy  # noqa: E402
from examples.logic_copilot.logic.dataset_gen import (  # noqa: E402
    BASE_MODEL,
    BUNDLE_ID,
    BUNDLE_NAME,
    DEFAULT_HF_REPO,
    HOST_FAMILY,
    generate_dataset,
)
from examples.logic_copilot.train.build_sensor import build_sensor  # noqa: E402

HERE = Path(__file__).resolve().parent
DEFAULT_HOST_PROFILE = HERE / "host_profile.pt"
DIST_HOST_PROFILES = (
    ROOT / "dist" / "onb-capability-router-candidate-v2" / "host_profile.pt",
    ROOT / "dist" / "onb-cad-copilot-candidate-v2" / "host_profile.pt",
)
DEV_KEY_PATH = HERE / "keys" / "dev_ed25519.pem"
OFFICIAL_HOST_PROFILE_SHA = (
    "b7d453abea5cfb316c35e2bfc78dfa68abd2090862cbb1de6ec6f151717b90c1"
)
KEY_ID = "onb-logic-copilot-dev"
ADAPTER_REL_DIR = "adapters/logic_lora"
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _adapter_info() -> Optional[Dict[str, Any]]:
    adapter_dir = HERE / ADAPTER_REL_DIR
    if not adapter_dir.is_dir():
        return None
    files = {}
    for name in ADAPTER_FILES:
        path = adapter_dir / name
        if not path.is_file():
            return None
        files[name] = sha256_file(path)
    config: Dict[str, Any] = {}
    cfg_path = adapter_dir / "adapter_config.json"
    try:
        config = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        config = {}
    layers = config.get("layers_to_transform")
    if not isinstance(layers, list):
        layers = list(range(17, 28))
    return {
        "enabled_on_fire": True,
        "adapter_name": "logic_lora",
        "path": ADAPTER_REL_DIR,
        "files": files,
        "peft_format": True,
        "merged": False,
        "prefill_disabled": True,
        "composition": "unmerged_lora_x_xgrammar",
        "kv_cache_policy": "upper_layers_only",
        "freeze_through": 16,
        "upper_layer_start": 17,
        "layer_indices": [int(i) for i in layers],
        "rank": config.get("r"),
        "alpha": config.get("lora_alpha"),
        "target_modules": list(config.get("target_modules") or ["q_proj", "v_proj"]),
    }


def ensure_host_profile() -> Path:
    target = DEFAULT_HOST_PROFILE
    if target.is_file() and sha256_file(target) == OFFICIAL_HOST_PROFILE_SHA:
        return target
    for candidate in DIST_HOST_PROFILES:
        if candidate.is_file() and sha256_file(candidate) == OFFICIAL_HOST_PROFILE_SHA:
            shutil.copy2(candidate, target)
            return target
    raise FileNotFoundError(
        "official Qwen2.5-1.5B-Instruct host_profile.pt (sha256 "
        f"{OFFICIAL_HOST_PROFILE_SHA}) not found; place it at {target}"
    )


def ensure_signing_key() -> Path:
    if DEV_KEY_PATH.is_file():
        return DEV_KEY_PATH
    pem, public_hex = generate_keypair()
    DEV_KEY_PATH.parent.mkdir(parents=True, exist_ok=True)
    DEV_KEY_PATH.write_bytes(pem)
    (DEV_KEY_PATH.parent / "dev_ed25519.pub").write_text(public_hex + "\n", encoding="utf-8")
    return DEV_KEY_PATH


def write_policy_bundle() -> Dict[str, Any]:
    policy_dir = HERE / "policy"
    policy_dir.mkdir(parents=True, exist_ok=True)
    db_path = policy_dir / "policy.db"
    if db_path.exists():
        db_path.unlink()
    conn = logic_policy.init_db(db_path)
    try:
        summary = logic_policy.policy_summary(conn)
    finally:
        conn.close()
    manifest = {
        "schema": "onb.logic_policy_manifest.v1",
        "bundle_id": BUNDLE_ID,
        "db": "policy/policy.db",
        "schema_sql": "policy/schema.sql",
        "policies": logic_policy.DEFAULT_POLICIES,
        "hard_limits": logic_policy.HARD_LIMITS,
        "allowed_ops": list(ast_schema.SUPPORTED_OPS),
        "forbidden_ops": list(logic_policy.FORBIDDEN_OPS),
        "logic_fragment": "QF_LIA",
        "db_sha256": sha256_file(db_path),
    }
    (policy_dir / "policy_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def write_schema_files() -> None:
    ast_schema.write_schema(HERE / "json_schema.json")
    ast_schema.write_schema(HERE / "schema" / "logic_ast.schema.json")


def write_writer_descriptor() -> None:
    writer_dir = HERE / "writers" / "logic_backend"
    writer_dir.mkdir(parents=True, exist_ok=True)
    adapter = _adapter_info()
    descriptor = {
        "onb_spec": "1.0.0",
        "module_id": "org.onb.logic.constrained_json",
        "kind": "constrained_json",
        "backend": "constrained_json",
        "provider": "xgrammar",
        "tool": "logic_solver",
        "schema_file": "json_schema.json",
        "has_native_weights": False,
        "notes": (
            "Logic Copilot has no merged native writer weights: active PHASE_SCHEDULE "
            "turns decode per-clue Constrained JSON ASTs with an optional unmerged "
            "LoRA modulator (layers 17..27, prefill-disabled) composed with the "
            "dynamic XGrammar constraint mask, executed by the deterministic "
            "Python/Z3 logic_solver tool under the signed permission manifest."
        ),
        "unmerged_lora": adapter or {
            "enabled_on_fire": False,
            "reason": "adapter artifact not present at bundle build time",
        },
    }
    (writer_dir / "manifest.json").write_text(
        json.dumps(descriptor, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def write_forge_spec() -> None:
    train_examples = [
        "Solve this [SPAN]logic puzzle[/SPAN] with three houses and distinct colors.",
        "Use the [SPAN]clues[/SPAN] to determine the unique arrangement of four positions.",
        "ZebraLogic: assign three distinct pets and drinks to [SPAN]three houses[/SPAN] in a row.",
        "Einstein riddle with [SPAN]four houses[/SPAN]: deduce every attribute from the clues.",
        "Find the unique assignment for this [SPAN]constraint satisfaction puzzle[/SPAN] with five slots.",
        "Complete this [SPAN]logic grid[/SPAN] using every positional clue exactly once.",
    ]
    heldout_examples = [
        "Deduce the unique placement in this [SPAN]constraint puzzle[/SPAN] with four rooms.",
        "Given these clues about [SPAN]five houses in a row[/SPAN], find the one valid arrangement.",
    ]
    spec = {
        "name": BUNDLE_NAME,
        "base_model": BASE_MODEL,
        "chat_template": "auto",
        "writer_steps": 1,
        "sensor_steps": 250,
        "sensors": [
            {
                "name": "logic_intent",
                "span_mode": "last_user_token",
                "classes": {
                    "CONSTRAINT_PUZZLE": {
                        "train": train_examples,
                        "heldout": heldout_examples,
                    }
                },
                "negative_labels": ["NOT_LOGIC"],
            }
        ],
        "writers": [
            {
                "name": "org.onb.logic.constrained_json",
                "steps": 1,
                "examples": [
                    {
                        "text": "Logic request: Solve this [SPAN]logic puzzle[/SPAN] with three houses.",
                        "target": "{\"_onb_route\":\"PHASE_SCHEDULE\"}<|im_end|>",
                        "split": "train",
                    }
                ],
            }
        ],
    }
    (HERE / "forge_spec.yaml").write_text(
        yaml.safe_dump(spec, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )


def write_bundle_manifest(sensor_report: Mapping[str, Any]) -> None:
    document = {
        "schema": "onb.logic_copilot.bundle_manifest.v1",
        "bundle_id": BUNDLE_ID,
        "name": BUNDLE_NAME,
        "host_family": HOST_FAMILY,
        "base_model": BASE_MODEL,
        "license": "Apache-2.0",
        "sensors": {
            "logic_intent": {
                "path": "sensors/logic_intent.pt",
                "envelope": "sensors/logic_intent.artifact.json",
                "kind": "prefill_sensor",
                "feature": "hidden_L16",
                "read_layer": 16,
                "t_low": sensor_report["thresholds"]["t_low"],
                "t_high": sensor_report["thresholds"]["t_high"],
                "offline_surrogate": bool(sensor_report.get("offline_surrogate")),
            }
        },
        "execution_backend": {
            "kind": "constrained_json",
            "provider": "xgrammar",
            "schema": "json_schema.json",
            "tool": "logic_solver",
            "allowed_tools": ["logic_solver"],
            "denied_capabilities": ["fs_read", "fs_write", "shell", "network"],
            **(
                {"unmerged_lora": _adapter_info()}
                if _adapter_info() is not None else {}
            ),
        },
        "controller": {
            "priority": ["SECURITY_OVERRIDE", "PHASE_SCHEDULE", "IDLE_PASSTHROUGH"],
            "symbolic_hook": "logic_solver",
        },
        "policy": {
            "db": "policy/policy.db",
            "schema": "policy/schema.sql",
            "manifest": "policy/policy_manifest.json",
            "max_solver_timeout_ms": 500,
            "max_domain_size": 12,
            "max_categories": 10,
            "max_clauses": 128,
            "logic_fragment": "QF_LIA",
        },
    }
    (HERE / "bundle_manifest.json").write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def write_cartridge_yaml() -> Dict[str, Any]:
    adapter = _adapter_info()
    required_files = [
        "host_profile.pt",
        "bundle_manifest.json",
        "sensors/logic_intent.pt",
        "sensors/logic_intent.artifact.json",
        "json_schema.json",
        "writers/logic_backend/manifest.json",
        "policy/policy.db",
        "policy/schema.sql",
        "policy/policy_manifest.json",
        "forge_spec.yaml",
        "THIRD_PARTY_NOTICES.md",
        "eval/sensor_report.json",
    ]
    if adapter is not None:
        required_files.extend(
            f"{ADAPTER_REL_DIR}/{name}" for name in ADAPTER_FILES
        )
    checksums = {rel: sha256_file(HERE / rel) for rel in required_files}
    sensor_sha = checksums["sensors/logic_intent.pt"]
    writer_sha = checksums["writers/logic_backend/manifest.json"]
    data: Dict[str, Any] = {
        "schema": "onb.cartridge.v1",
        "abi_version": "1.0",
        "forge_schema": "onb.forge.bundle.v1",
        "controller_contract": "deterministic-bus-v1",
        "bundle_id": BUNDLE_ID,
        "name": BUNDLE_NAME,
        "hf_repo_id": DEFAULT_HF_REPO,
        "revision": "36bdc1f",
        "revision_tag": "v1.0.0-logic-copilot",
        "host": {
            "model": BASE_MODEL,
            "family": HOST_FAMILY,
            "profile_sha256": OFFICIAL_HOST_PROFILE_SHA,
            "canon_id": "ONB-Canon-v1",
            "d_model": 1536,
            "num_layers": 28,
            "k_kernel": 48,
            "k_bus": 256,
            "n_slots": 6,
            "read_layer": 16,
        },
        "capability_tags": [
            "FINITE_DOMAIN_CSP_Z3",
            "LOGIC_COPILOT",
            *(["UNMERGED_LORA_XGRAMMAR"] if adapter is not None else []),
        ],
        "summary": (
            "Neuro-symbolic ZebraLogic/Einstein constraint copilot: 3-state "
            "logic_intent prefill sensor arbitrates per-clue Constrained JSON "
            "(XGrammar) translation with an optional unmerged Layer-L LoRA "
            "modulator into a policy-capped deterministic Z3 (QF_LIA) verifier."
        ),
        "registry": {
            "bundle_id": BUNDLE_ID,
            "status": "published",
            "min_score": 0.5,
            "verified": True,
        },
        "sensors": {
            "logic_intent": {
                "path": "sensors/logic_intent.pt",
                "sha256": sensor_sha,
                "kind": "prefill_sensor",
            }
        },
        "writers": {
            "logic_backend": {
                "id": "org.onb.logic.constrained_json",
                "path": "writers/logic_backend",
                "files": {"manifest.json": writer_sha},
            }
        },
        "storage": {
            "kind": "sqlite_policy",
            "db": "policy/policy.db",
            "schema": "policy/schema.sql",
            "manifest": "policy/policy_manifest.json",
        },
        "controller": {
            "priority": ["SECURITY_OVERRIDE", "PHASE_SCHEDULE", "IDLE_PASSTHROUGH"],
            "phase_schedule": [
                {
                    "writer": "logic_backend",
                    "max_tokens": 1024,
                    "cartridge": None,
                    "produces": ["logic_ast", "logic_result"],
                    "consumes": [],
                    "timeout_s": 10.0,
                    "on_error": "abort",
                    "sqlite_check": True,
                }
            ],
            "symbolic_hook": "logic_solver",
        },
        "required_files": required_files,
        "checksums": checksums,
        "permissions": {
            "sqlite_read": True,
            "sqlite_write": False,
            "fs_read": [],
            "fs_write": [],
            "shell": [],
            "network": [],
            "max_steps": 4,
        },
    }
    key_path = ensure_signing_key()
    signed = sign_manifest_dict(data, key_path, key_id=KEY_ID)
    text = yaml.safe_dump(signed, sort_keys=False, allow_unicode=True)
    (HERE / "cartridge.yaml").write_text(text, encoding="utf-8")
    spec = load_cartridge_yaml(HERE / "cartridge.yaml")
    report = validate_cartridge_manifest(spec)
    verification = verify_manifest_signature(spec)
    if not report.get("valid") or not verification.get("valid"):
        raise RuntimeError(f"cartridge manifest verification failed: {report} {verification}")
    return {
        "signed": True,
        "public_key": verification.get("public_key"),
        "payload_sha256": verification.get("payload_sha256"),
        "bundle_id": spec.bundle_id,
        "required_files": len(required_files),
        "unmerged_lora_wired": adapter is not None,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sensor-steps", type=int, default=250)
    args = parser.parse_args(argv)
    ensure_host_profile()
    write_schema_files()
    write_policy_bundle()
    write_writer_descriptor()
    sensor_report = build_sensor(out_dir=HERE, steps=args.sensor_steps)
    write_forge_spec()
    write_bundle_manifest(sensor_report)
    license_text = ROOT / "LICENSE"
    if license_text.is_file():
        shutil.copy2(license_text, HERE / "LICENSE")
    if not (HERE / "THIRD_PARTY_NOTICES.md").is_file():
        raise FileNotFoundError("THIRD_PARTY_NOTICES.md missing")
    manifest_report = write_cartridge_yaml()
    print(json.dumps({
        "bundle_id": BUNDLE_ID,
        "sensor_thresholds": sensor_report["thresholds"],
        "sensor_metrics": {
            "val_recall": sensor_report["metrics"]["val"]["recall_fire"],
            "heldout_recall": sensor_report["metrics"]["heldout_positives"]["recall_fire"],
            "heldout_neutral_fire_rate": sensor_report["metrics"]["heldout_neutrals"]["fire_rate"],
        },
        "manifest": manifest_report,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
