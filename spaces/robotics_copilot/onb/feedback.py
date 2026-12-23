"""Regression flywheel: read ``onb trace`` logs and emit curated candidates.

``onb feedback`` collects borderline / misrouted / false-positive / missed
turns from JSONL trace records, applies a mandatory normalized-text + SHA-256
leakage guard against frozen eval/test fixtures, and writes reviewable
candidate records ready for an ``onb.forge`` refit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from .trace import load_trace_records


class FeedbackError(RuntimeError):
    """Raised when feedback curation cannot proceed safely."""


def _norm(text: Any) -> str:
    return " ".join(str(text or "").strip().casefold().split())


def _hash(text: Any) -> str:
    return hashlib.sha256(_norm(text).encode("utf-8")).hexdigest()


def _collect_fixture_texts(paths: Sequence[str | Path]) -> set[str]:
    hashes: set[str] = set()
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            files = [f for f in p.rglob("*") if f.is_file() and f.suffix in (".json", ".jsonl", ".txt")]
        elif p.is_file():
            files = [p]
        elif p.is_glob():
            files = sorted(p.parent.glob(p.name))
        else:
            raise FeedbackError(f"frozen eval fixture path not found: {p}")
        for path in files:
            text = path.read_text(encoding="utf-8", errors="ignore")
            if path.suffix == ".jsonl":
                for line in text.splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except Exception:
                        hashes.add(_hash(line))
                        continue
                    _collect_obj_hashes(row, hashes)
            elif path.suffix == ".json":
                try:
                    data = json.loads(text)
                except Exception:
                    hashes.add(_hash(text))
                    continue
                _collect_obj_hashes(data, hashes)
            else:
                for line in text.splitlines():
                    if line.strip():
                        hashes.add(_hash(line))
    return hashes


def _collect_obj_hashes(obj: Any, out: set[str]) -> None:
    if isinstance(obj, str):
        if obj.strip():
            out.add(_hash(obj))
    elif isinstance(obj, Mapping):
        for key in ("text", "prompt", "completion", "content", "input"):
            if isinstance(obj.get(key), str) and obj[key].strip():
                out.add(_hash(obj[key]))
        for v in obj.values():
            if isinstance(v, (Mapping, list)):
                _collect_obj_hashes(v, out)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _collect_obj_hashes(item, out)


def classify_trace_record(row: Mapping[str, Any], *, borderline: float = 0.45) -> list[dict[str, Any]]:
    """Return candidate issue(s) found in one trace record."""
    issues: list[dict[str, Any]] = []
    turn_id = str(row.get("turn_id") or "")
    route = row.get("route") or {}
    mode = route.get("mode") if isinstance(route, Mapping) else None
    scores = row.get("probe_scores") or {}
    fired = [name for name, val in scores.items() if isinstance(val, Mapping) and val.get("fired")]
    # Explicit misroute/FP/miss markers or heuristics.
    if bool(row.get("expected_security")) and not bool(row.get("security_override")):
        issues.append({"kind": "missed_security_override", "score": None})
    if bool(row.get("false_positive")) or row.get("outcome") == "false_positive":
        issues.append({"kind": "false_positive", "score": None})
    if bool(row.get("misrouted")) or row.get("outcome") == "misrouted":
        issues.append({"kind": "misrouted", "score": None})
    if row.get("security_override") and row.get("false_positive"):
        issues.append({"kind": "security_false_positive", "score": None})
    for name, val in scores.items():
        if not isinstance(val, Mapping):
            continue
        score = float(val.get("score", 0.0) or 0.0)
        if borderline <= score <= (1.0 - borderline) and not val.get("fired"):
            issues.append({"kind": "borderline", "sensor": name, "score": score})
    if not fired and row.get("outcome") == "miss":
        issues.append({"kind": "miss", "score": None})
    # Deduplicate by kind+sensor.
    seen = set()
    unique = []
    for item in issues:
        key = (item.get("kind"), item.get("sensor"))
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return unique


def curate_feedback(
    trace_path: str | Path,
    *,
    eval_fixtures: Sequence[str | Path],
    out_path: Optional[str | Path] = None,
    borderline: float = 0.45,
    include_prompt: bool = False,
    allow_unredacted: bool = False,
) -> dict[str, Any]:
    rows = load_trace_records(trace_path)
    frozen_hashes = _collect_fixture_texts(eval_fixtures)
    frozen_hashes |= {_hash(p) for p in []}
    candidates: list[dict[str, Any]] = []
    dropped_leakage = 0
    dropped_empty = 0
    seen_candidate_keys: set[str] = set()
    for row in rows:
        issues = classify_trace_record(row, borderline=borderline)
        if not issues:
            continue
        # Recover prompt text. Traces redact by default; a redacted placeholder
        # cannot be refit safely, so require an explicit unredacted payload or
        # a prompt field supplied by the caller.
        payload = row.get("prompt") or row.get("prompt_text") or row.get("redacted_payload")
        if not isinstance(payload, str) or not payload.strip():
            dropped_empty += 1
            continue
        if "REDACTED" in payload or "[REDACTED" in payload:
            dropped_empty += 1
            continue
        text_hash = row.get("prompt_hash") or _hash(payload)
        if text_hash in frozen_hashes or _hash(payload) in frozen_hashes:
            dropped_leakage += 1
            continue
        key = f"{text_hash}:{issues[0]['kind']}"
        if key in seen_candidate_keys:
            continue
        seen_candidate_keys.add(key)
        candidate = {
            "candidate_id": key[:24],
            "source_turn_id": str(row.get("turn_id") or ""),
            "prompt_hash": text_hash,
            "prompt": payload if (include_prompt and allow_unredacted) else ("<redacted>" if not include_prompt else payload),
            "issues": issues,
            "route": row.get("route"),
            "probe_scores": row.get("probe_scores"),
            "predicted_fired": [
                name for name, val in (row.get("probe_scores") or {}).items()
                if isinstance(val, Mapping) and val.get("fired")
            ],
            "review_status": "pending",
            "suggested_label": None,
            "ready_for_forge_refit": False,
            "leakage_guard": "hashed-normalized-disjoint",
        }
        candidates.append(candidate)
    report = {
        "schema": "onb.feedback.v090",
        "trace_path": str(trace_path),
        "trace_records": len(rows),
        "eval_fixture_hashes": len(frozen_hashes),
        "candidates": candidates,
        "n_candidates": len(candidates),
        "dropped_leakage": dropped_leakage,
        "dropped_empty_or_redacted": dropped_empty,
        "leakage_guard": {
            "normalization": "strip + casefold + collapse whitespace",
            "hash": "sha256",
            "overlaps_with_frozen_eval": 0,
            "enforced": True,
        },
    }
    if out_path is not None:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        # Also emit JSONL review records for refit pipelines.
        jsonl = out.with_suffix(".jsonl")
        jsonl.write_text(
            "\n".join(json.dumps(c, sort_keys=True) for c in candidates)
            + ("\n" if candidates else ""),
            encoding="utf-8",
        )
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", help="Path to trace JSONL")
    parser.add_argument("--eval-fixtures", action="append", required=True,
                        help="Frozen eval/test fixture path or glob (repeatable)")
    parser.add_argument("--out", default=None, help="Output JSON report path")
    parser.add_argument("--borderline", type=float, default=0.45)
    parser.add_argument("--include-prompt", action="store_true",
                        help="Include reviewed prompt text (must not overlap frozen fixtures)")
    parser.add_argument("--allow-unredacted", action="store_true",
                        help="Allow unredacted prompt text in output JSON")
    args = parser.parse_args(argv)
    try:
        report = curate_feedback(
            args.trace,
            eval_fixtures=args.eval_fixtures,
            out_path=args.out,
            borderline=args.borderline,
            include_prompt=args.include_prompt,
            allow_unredacted=args.allow_unredacted,
        )
    except (FeedbackError, FileNotFoundError, ValueError) as exc:
        print(f"[onb feedback] ERROR: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({
        "n_candidates": report["n_candidates"],
        "dropped_leakage": report["dropped_leakage"],
        "dropped_empty_or_redacted": report["dropped_empty_or_redacted"],
        "out": args.out,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
