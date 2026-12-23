"""Scaffold a schema-valid, CI-ready third-party ONB bundle (``onb init-bundle``)."""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

import torch
import yaml

from .cartridge_yaml import dump_cartridge_yaml, validate_cartridge_yaml
from .permissions import DEFAULT_PERMISSIONS, sign_manifest_dict


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


DEFAULT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "action": {"type": "string"},
        "args": {"type": "object"},
    },
    "required": ["action", "args"],
    "additionalProperties": False,
}

DEFAULT_SQL = """-- Starter SQLite policy/catalog schema for a new ONB bundle.
CREATE TABLE IF NOT EXISTS policy_rules (
    rule_key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT ''
);
INSERT OR IGNORE INTO policy_rules(rule_key, value, description)
VALUES ('max_retries', '2', 'example policy row');
"""


def scaffold_bundle(
    out_dir: str | Path,
    *,
    bundle_id: str = "my_bundle",
    name: Optional[str] = None,
    host_model: str = "Qwen/Qwen2.5-1.5B-Instruct",
    host_family: Optional[str] = None,
    d_model: int = 1536,
    num_layers: int = 28,
    read_layer: int = 16,
    hf_repo_id: Optional[str] = None,
    permissions: Optional[dict[str, Any]] = None,
    signing_key: Optional[str | Path] = None,
    key_id: Optional[str] = None,
    force: bool = False,
) -> dict[str, Any]:
    root = Path(out_dir)
    if root.exists() and any(root.iterdir()) and not force:
        raise FileExistsError(f"output directory is not empty: {root} (use --force)")
    root.mkdir(parents=True, exist_ok=True)
    (root / "sensors").mkdir(exist_ok=True)
    (root / "writers" / "main_writer").mkdir(parents=True, exist_ok=True)
    (root / "data").mkdir(exist_ok=True)
    (root / "splits").mkdir(exist_ok=True)
    (root / "tests").mkdir(exist_ok=True)

    family = host_family or host_model.split("/")[-1]
    bundle_name = name or f"onb-{bundle_id}"

    # Starter host_profile placeholder (replace with `onb calibrate --out ...`).
    host_profile_path = root / "host_profile.pt"
    torch.save({
        "kind": "onb.host_profile.placeholder.v1",
        "model_name": host_model,
        "family": family,
        "d_model": int(d_model),
        "num_layers": int(num_layers),
        "read_layer": int(read_layer),
        "canon_id": "ONB-Canon-v1",
        "note": "placeholder; replace with `onb calibrate --model ... --out <bundle>`",
    }, str(host_profile_path))

    bundle_manifest = root / "bundle_manifest.json"
    bundle_manifest.write_text(json.dumps({
        "schema": "onb.bundle.v1",
        "bundle_id": bundle_id,
        "name": bundle_name,
        "split_files": ["splits/train.jsonl", "splits/cal.jsonl", "splits/val.jsonl"],
        "json_schema": "json_schema.json",
    }, indent=2) + "\n", encoding="utf-8")

    # Placeholder sensor artifact.
    sensor_rel = f"sensors/{bundle_id}_intent.pt"
    sensor_path = root / sensor_rel
    torch.save({
        "kind": "onb.scaffold.placeholder_sensor.v1",
        "name": f"{bundle_id}_intent",
        "feature": "last_user_token",
        "read_layer": int(read_layer),
        "note": "replace with a forged/ported sensor artifact",
    }, str(sensor_path))

    # Placeholder writer files.
    writer_files: dict[str, str] = {}
    wdir = root / "writers" / "main_writer"
    manifest_path = wdir / "manifest.json"
    manifest_path.write_text(json.dumps({
        "module_id": f"org.example.{bundle_id}.main_writer",
        "k_bus": 256,
        "n_slots": 6,
        "canon_id": "ONB-Canon-v1",
    }, indent=2) + "\n", encoding="utf-8")
    (wdir / "keys.safetensors").write_bytes(b"scaffold-keys-placeholder")
    (wdir / "weights.safetensors").write_bytes(b"scaffold-weights-placeholder")
    for fname in ("manifest.json", "keys.safetensors", "weights.safetensors"):
        writer_files[fname] = _sha256(wdir / fname)

    # SQLite policy starter + JSON schema + split templates.
    schema_path = root / "data" / "schema.sql"
    schema_path.write_text(DEFAULT_SQL, encoding="utf-8")
    db_path = root / "data" / f"{bundle_id}.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(DEFAULT_SQL)
    conn.commit()
    conn.close()

    (root / "json_schema.json").write_text(
        json.dumps(DEFAULT_SCHEMA, indent=2) + "\n", encoding="utf-8"
    )
    split_rows = {
        "train.jsonl": [
            {"text": "Create a widget named alpha.", "label": "ACTIVE"},
            {"text": "What is a widget in general?", "label": "NONE"},
        ],
        "cal.jsonl": [
            {"text": "Talk about widgets in a short note.", "label": "NONE"},
            {"text": "Explain the concept of a widget.", "label": "NONE"},
        ],
        "val.jsonl": [
            {"text": "Build the beta widget.", "label": "ACTIVE"},
            {"text": "Never create anything; define widget.", "label": "NONE"},
        ],
    }
    for fname, rows in split_rows.items():
        (root / "splits" / fname).write_text(
            "\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n",
            encoding="utf-8",
        )

    required = [
        "host_profile.pt",
        "bundle_manifest.json",
        sensor_rel,
        "data/schema.sql",
        f"data/{bundle_id}.db",
        *[f"writers/main_writer/{f}" for f in ("manifest.json", "keys.safetensors", "weights.safetensors")],
    ]
    checksums = {rel: _sha256(root / rel) for rel in required}
    perms = dict(DEFAULT_PERMISSIONS)
    perms["sqlite_read"] = True  # starter SQLite policy/catalog is readable by default
    if permissions:
        perms.update(permissions)
    data = {
        "schema": "onb.cartridge.v1",
        "abi_version": "1.0",
        "forge_schema": "onb.hf.bundle.v1",
        "controller_contract": "deterministic-bus-v1",
        "bundle_id": bundle_id,
        "name": bundle_name,
        "hf_repo_id": hf_repo_id or f"local/{bundle_id}",
        "revision": "0" * 40,
        "revision_tag": "v0.1.0",
        "host": {
            "model": host_model,
            "family": family,
            "profile_sha256": checksums["host_profile.pt"],
            "canon_id": "ONB-Canon-v1",
            "d_model": int(d_model),
            "num_layers": int(num_layers),
            "k_kernel": min(48, int(d_model)),
            "k_bus": min(256, int(d_model)),
            "n_slots": 6,
            "read_layer": int(read_layer),
        },
        "capability_tags": [f"{bundle_id.upper()}_INTENT"],
        "summary": f"Starter scaffold for {bundle_name}",
        "registry": {
            "bundle_id": bundle_id,
            "status": "planned",
            "min_score": 0.5,
            "verified": False,
        },
        "sensors": {
            f"{bundle_id}_intent": {
                "path": sensor_rel,
                "sha256": checksums[sensor_rel],
                "kind": "span_sensor",
            }
        },
        "writers": {
            "main_writer": {
                "id": f"org.example.{bundle_id}.main_writer",
                "path": "writers/main_writer",
                "files": writer_files,
            }
        },
        "storage": {
            "kind": "sqlite_policy",
            "db": f"data/{bundle_id}.db",
            "schema": "data/schema.sql",
            "manifest": None,
        },
        "controller": {
            "priority": ["security", "main_writer"],
            "phase_schedule": [
                {
                    "writer": "main_writer",
                    "max_tokens": 64,
                    "cartridge": None,
                    "produces": ["main_response"],
                    "consumes": [],
                    "timeout_s": None,
                    "on_error": "abort",
                    "sqlite_check": True,
                }
            ],
            "symbolic_hook": None,
        },
        "required_files": required,
        "checksums": checksums,
        "permissions": perms,
    }
    spec = validate_cartridge_yaml(data)
    manifest = spec.to_dict()
    if signing_key is not None:
        manifest = sign_manifest_dict(manifest, signing_key, key_id=key_id)
        manifest = validate_cartridge_yaml(manifest).to_dict()
    yaml_text = dump_cartridge_yaml(validate_cartridge_yaml(manifest))
    (root / "cartridge.yaml").write_text(yaml_text, encoding="utf-8")

    readme = f"""# {bundle_name}

Starter scaffold generated by `onb init-bundle`.

## Next steps
1. Replace `host_profile.pt` with a calibrated host profile (`onb calibrate --model {host_model} --out <dir>`).
2. Fill `splits/train.jsonl`, `splits/cal.jsonl`, `splits/val.jsonl` (strictly disjoint).
3. Forge or port real sensor artifacts (`onb forge` / `onb port`).
4. Review `permissions` in `cartridge.yaml` (currently fail-closed allowlists).
5. Sign the manifest: `onb permissions-sign cartridge.yaml --key <private_key.pem>`.
6. Run `pytest -q tests/test_scaffold_bundle.py` and `onb install . --dry-run`.

Permissions: `{json.dumps(perms)}`
"""
    (root / "README.md").write_text(readme, encoding="utf-8")
    test_stub = '''"""Generated scaffold test: schema, permissions, split leakage guard."""

from __future__ import annotations

import json
from pathlib import Path

from onb.cartridge_yaml import load_cartridge_yaml
from onb.permissions import PermissionGate

ROOT = Path(__file__).resolve().parents[1]


def test_manifest_and_permissions():
    spec = load_cartridge_yaml(ROOT / "cartridge.yaml")
    assert spec.bundle_id
    assert spec.permissions
    gate = PermissionGate(spec, allow_unsigned=True, bundle_root=ROOT)
    assert gate.check("sqlite_read")["allowed"] is True
    assert gate.check("tool")["allowed"] is True


def test_splits_are_disjoint():
    def norm(t):
        return " ".join(str(t).lower().split())

    seen = {}
    for split in ("train", "cal", "val"):
        rows = [json.loads(line) for line in (ROOT / "splits" / f"{split}.jsonl").read_text().splitlines() if line.strip()]
        assert rows
        for row in rows:
            key = norm(row["text"])
            assert key not in seen, f"leakage: {key!r} in {split} and {seen[key]}"
            seen[key] = split
'''
    (root / "tests" / "test_scaffold_bundle.py").write_text(test_stub, encoding="utf-8")
    return {
        "root": str(root),
        "bundle_id": bundle_id,
        "manifest_path": str(root / "cartridge.yaml"),
        "signed": signing_key is not None,
        "files": sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir", help="Output directory for the new bundle scaffold")
    parser.add_argument("--bundle-id", default="my_bundle")
    parser.add_argument("--name", default=None)
    parser.add_argument("--host-model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--host-family", default=None)
    parser.add_argument("--d-model", type=int, default=1536)
    parser.add_argument("--num-layers", type=int, default=28)
    parser.add_argument("--read-layer", type=int, default=16)
    parser.add_argument("--hf-repo-id", default=None)
    parser.add_argument("--signing-key", default=None)
    parser.add_argument("--key-id", default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    try:
        info = scaffold_bundle(
            args.out_dir,
            bundle_id=args.bundle_id,
            name=args.name,
            host_model=args.host_model,
            host_family=args.host_family,
            d_model=args.d_model,
            num_layers=args.num_layers,
            read_layer=args.read_layer,
            hf_repo_id=args.hf_repo_id,
            signing_key=args.signing_key,
            key_id=args.key_id,
            force=args.force,
        )
    except (FileExistsError, ValueError) as exc:
        print(f"[onb init-bundle] ERROR: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
