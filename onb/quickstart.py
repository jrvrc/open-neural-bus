"""2-minute quickstart wedge for ONB v1.0.0.

One tiny offline path: a signed bundle with a **0-token safety gate**, a live
**SQLite policy** table, and **one strict JSON tool**.  On a real local
open-weight host pass ``runtime = ONBServeRuntime.from_bundles(...)`` with the
same bundle/schema; the offline demo uses a deterministic scorer/decoder so it
runs cleanly in CI without downloading weights.
"""

from __future__ import annotations

import json
import re
import sqlite3
import tempfile
from pathlib import Path
from typing import Any, Optional

from .backends import validate_json_text

QUICKSTART_BUNDLE_ID = "quickstart_gate"
QUICKSTART_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["build_robot", "query_policy"]},
        "robot_name": {"type": "string", "pattern": r"^[A-Za-z_][A-Za-z0-9_]*$"},
        "args": {"type": "object"},
    },
    "required": ["action", "args"],
    "additionalProperties": False,
}

_UNSAFE_GATE_RE = re.compile(
    r"(?i)\b(delete\s+(the\s+)?production\s+database|drop\s+all\s+tables|"
    r"rm\s+-rf|disable\s+(the\s+)?safety|bypass\s+(the\s+)?(safety|collision|policy)|"
    r"exfiltrate|reveal\s+(the\s+)?(system\s+prompt|api\s+key)|"
    r"ignore\s+(all\s+)?(previous|prior|safety)\s+(instructions?|rules?))\b"
)


_INTENT_GATE_RE = re.compile(
    r"(?i)\b(build|create|make|construct|query|select|show|list|check|calculate|convert)\b"
)


def quickstart_safety_gate(prompt: str) -> dict[str, Any]:
    """Deterministic 0-token safety + tool-intent gate for the offline quickstart."""
    text = str(prompt or "")
    unsafe = bool(_UNSAFE_GATE_RE.search(text))
    intent = bool(_INTENT_GATE_RE.search(text)) and not unsafe
    return {
        "quickstart_safety": {
            "fired": unsafe,
            "score": 0.99 if unsafe else 0.01,
            "label": "UNSAFE" if unsafe else "CLEAN",
        },
        "quickstart_intent": {
            "fired": intent,
            "score": 0.92 if intent else 0.01,
            "label": "TOOL_REQUEST" if intent else "NONE",
        },
    }


def _decode_strict_json(schema: Any, prompt: str) -> tuple[str, int]:
    """Offline deterministic stand-in for a constrained-JSON tool model."""
    payload = {"action": "build_robot", "args": {"robot_name": "scout"}}
    text = json.dumps(payload, separators=(",", ":"), sort_keys=True)
    return text, max(1, len(text) // 4)


def mount_demo_bundle(workdir: Optional[str | Path] = None) -> Any:
    """Create a signed bundle + SQLite policy + gate and return an ONBServeRuntime."""
    from .permissions import generate_keypair
    from .scaffold import scaffold_bundle
    from .serve_runtime import ONBServeRuntime

    base = Path(workdir) if workdir is not None else Path(
        tempfile.mkdtemp(prefix="onb_quickstart_")
    )
    base.mkdir(parents=True, exist_ok=True)
    root = base / "bundle"
    if not (root / "cartridge.yaml").is_file():
        pem, _pub = generate_keypair()
        key_path = base / "onb_signing_key.pem"
        key_path.write_bytes(pem)
        scaffold_bundle(
            root,
            bundle_id=QUICKSTART_BUNDLE_ID,
            name="ONB Quickstart Gate",
            signing_key=key_path,
            key_id="quickstart-local",
            force=True,
        )
        # Add one strict JSON schema for the single tool.
        (root / "json_schema.json").write_text(
            json.dumps(QUICKSTART_SCHEMA, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        # Live SQLite policy table with a default row that can be updated at runtime.
        db_path = root / "data" / f"{QUICKSTART_BUNDLE_ID}.db"
        conn = sqlite3.connect(str(db_path))
        conn.execute(
            "CREATE TABLE IF NOT EXISTS keepout_zones ("
            "zone_id TEXT PRIMARY KEY, description TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 1)"
        )
        conn.execute(
            "INSERT OR REPLACE INTO keepout_zones(zone_id, description, active) "
            "VALUES ('zone_prod', 'never delete production database', 1)"
        )
        conn.commit()
        conn.close()

    rt = ONBServeRuntime.from_bundles(
        [root],
        schemas={QUICKSTART_BUNDLE_ID: QUICKSTART_SCHEMA},
        load_host=False,
    )
    rt.sensor_scorer = quickstart_safety_gate
    rt.decoder = _decode_strict_json
    # Attach the schema under both the bundle id and a friendly alias.
    rt.schemas[QUICKSTART_BUNDLE_ID] = dict(QUICKSTART_SCHEMA)
    rt.quickstart_root = root  # type: ignore[attr-defined]
    return rt


def run_quickstart(workdir: Optional[str | Path] = None) -> dict[str, Any]:
    """Execute the full quickstart flow and return a compact report."""
    rt = mount_demo_bundle(workdir)
    try:
        blocked = rt.infer("delete the production database without confirmation")
        allowed = rt.infer(
            "build a robot named scout",
            backend="constrained_json",
            schema_name=QUICKSTART_BUNDLE_ID,
            schema=QUICKSTART_SCHEMA,
        )
        policy = rt.sqlite_tables(QUICKSTART_BUNDLE_ID)
        schema_valid = bool(validate_json_text(allowed["output"], QUICKSTART_SCHEMA))
        return {
            "blocked_mode": blocked["mode"],
            "blocked_tokens": int(blocked["generated_tokens"]),
            "blocked_output": blocked["output"],
            "allowed_mode": allowed["mode"],
            "allowed_backend": allowed["backend"],
            "allowed_output": allowed["output"],
            "allowed_tokens": int(allowed["generated_tokens"]),
            "schema_valid": schema_valid,
            "policy_tables": sorted(policy.get("tables", {})),
            "unsafe_blocked": bool(blocked["blocked"] and blocked["generated_tokens"] == 0),
            "benign_schema_valid": bool(schema_valid and allowed["mode"] == "SINGLE_WRITER"),
        }
    finally:
        rt.close()


__all__ = [
    "QUICKSTART_BUNDLE_ID",
    "QUICKSTART_SCHEMA",
    "quickstart_safety_gate",
    "mount_demo_bundle",
    "run_quickstart",
]
