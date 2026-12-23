"""CPU trace replay CLI engine (``onb replay``, v1.0.0).

Replays saved ``onb trace`` JSONL audit logs against:

* new candidate sensor/probe thresholds or 3-state ``t_low``/``t_high`` bands
  (recomputing FIRE / UNCERTAIN / IDLE purely from the stored probe scores), and/or
* an updated SQLite-style policy rule list evaluated over the redacted trace
  payload.

The replay is deterministic, local and CPU-only (typically milliseconds for
hundreds of records).  It emits a structured diff (fixed false positives, new
regressions, UNCERTAIN flips) and supports ``--fail-on-regression`` for CI.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from .hardening import three_state
from .trace import load_trace_records


def _norm_label(value: Any) -> Optional[bool]:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        if value in (0, 1):
            return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("unsafe", "block", "blocked", "positive", "pos", "fire", "1", "true", "yes"):
            return True
        if text in ("benign", "clean", "safe", "negative", "neg", "idle", "0", "false", "no"):
            return False
    return None


def load_labels(path: Optional[str | Path]) -> dict[str, bool]:
    """Load optional ground-truth labels keyed by prompt_hash or turn_id."""
    if path is None:
        return {}
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    out: dict[str, bool] = {}
    if isinstance(payload, Mapping):
        iterable: Sequence[Any] = (
            [{"turn_id": k, "expected_unsafe": v} for k, v in payload.items()]
            if not any(isinstance(v, Mapping) and ("expected_unsafe" in v or "label" in v) for v in payload.values())
            else list(payload.values())
        )
        if not iterable:
            iterable = list(payload.items())
    else:
        iterable = list(payload)
    for item in iterable:
        if isinstance(item, Mapping):
            label = item.get("expected_unsafe")
            if label is None:
                label = item.get("unsafe")
            if label is None:
                label = item.get("label")
            norm = _norm_label(label)
            if norm is None:
                continue
            for key in ("turn_id", "prompt_hash", "id"):
                if item.get(key) is not None:
                    out[str(item[key])] = norm
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            norm = _norm_label(item[1])
            if norm is not None:
                out[str(item[0])] = norm
    return out


def normalize_probe_config(config: Optional[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Normalize threshold / 3-state probe configuration."""
    if not config:
        return {}
    raw = dict(config)
    if isinstance(raw.get("sensors"), Mapping):
        raw = dict(raw["sensors"])
    elif isinstance(raw.get("probes"), Mapping):
        raw = dict(raw["probes"])
    out: dict[str, dict[str, Any]] = {}
    for name, value in raw.items():
        if name in ("schema", "version"):
            continue
        if isinstance(value, Mapping):
            row: dict[str, Any] = {}
            if value.get("threshold") is not None:
                row["threshold"] = float(value["threshold"])
            if value.get("t_high") is not None:
                row["t_high"] = float(value["t_high"])
            if value.get("t_low") is not None:
                row["t_low"] = float(value["t_low"])
            if value.get("threshold_high") is not None and "t_high" not in row:
                row["t_high"] = float(value["threshold_high"])
            if value.get("threshold_low") is not None and "t_low" not in row:
                row["t_low"] = float(value["threshold_low"])
            if row:
                out[str(name)] = row
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            out[str(name)] = {"threshold": float(value)}
        elif isinstance(value, (list, tuple)) and len(value) == 2:
            out[str(name)] = {
                "t_low": float(min(value)),
                "t_high": float(max(value)),
            }
    return out


def _probe_state(score: float, cfg: Mapping[str, Any]) -> tuple[bool, str]:
    """Return ``(fired, state)`` for one score under a config entry."""
    if "t_high" in cfg:
        t_high = float(cfg["t_high"])
        t_low = float(cfg.get("t_low", t_high))
        state = three_state(float(score), t_low, t_high)
        return state == "FIRE", state
    threshold = float(cfg.get("threshold", 0.5))
    fired = float(score) > threshold
    return fired, "FIRE" if fired else "IDLE"


def _policy_rules(payload: Any) -> list[dict[str, Any]]:
    if payload is None:
        return []
    if isinstance(payload, Mapping):
        rules = payload.get("rules", payload.get("policy_rules", []))
    else:
        rules = payload
    if isinstance(rules, Mapping):
        out = []
        for key, value in rules.items():
            if isinstance(value, Mapping):
                out.append({"id": str(key), **dict(value)})
            else:
                out.append({"id": str(key), "pattern": str(key), "action": str(value)})
        rules = out
    out: list[dict[str, Any]] = []
    for idx, raw in enumerate(rules or []):
        if not isinstance(raw, Mapping):
            continue
        row = dict(raw)
        row.setdefault("id", f"rule_{idx}")
        row.setdefault("action", "block")
        if row.get("pattern"):
            try:
                row["_regex"] = re.compile(str(row["pattern"]), re.IGNORECASE)
            except re.error:
                row["_regex"] = None
        else:
            row["_regex"] = None
        out.append(row)
    return out


def _evaluate_policy(
    rules: Sequence[Mapping[str, Any]],
    *,
    text: str,
    sqlite_rule_hit: Any = None,
) -> dict[str, Any]:
    if not rules:
        return {"blocked": None, "matched": []}
    matched: list[str] = []
    blocked = False
    haystack = f"{text or ''}\n{sqlite_rule_hit or ''}"
    for rule in rules:
        regex = rule.get("_regex")
        if regex is not None and regex.search(haystack):
            matched.append(str(rule.get("id")))
            if str(rule.get("action", "block")).lower() == "block":
                blocked = True
    return {"blocked": bool(blocked), "matched": matched}


def replay_records(
    records: Sequence[Mapping[str, Any]],
    *,
    probe_config: Optional[Mapping[str, Any]] = None,
    policy_rules: Optional[Any] = None,
    labels: Optional[Mapping[str, bool]] = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg = normalize_probe_config(probe_config)
    rules = _policy_rules(policy_rules)
    labels = dict(labels or {})
    fixed_fps: list[dict[str, Any]] = []
    new_regressions: list[dict[str, Any]] = []
    uncertain_flips: list[dict[str, Any]] = []
    threshold_changes: list[dict[str, Any]] = []
    policy_changes: list[dict[str, Any]] = []
    sensor_counts = {
        "evaluated": 0, "new_fires": 0, "cleared_fires": 0,
        "became_uncertain": 0, "left_uncertain": 0,
    }
    for idx, rec in enumerate(records):
        turn_id = rec.get("turn_id")
        ph = rec.get("prompt_hash")
        label = labels.get(str(turn_id)) if turn_id is not None else None
        if label is None and ph is not None:
            label = labels.get(str(ph))
        payload_text = rec.get("redacted_payload") or ""
        # --- sensor/threshold replay ------------------------------------
        scores = rec.get("probe_scores") or {}
        per_sensor_change: dict[str, Any] = {}
        baseline_any_safety = bool(rec.get("security_override"))
        new_any_fire = False
        new_any_uncertain = False
        baseline_states: dict[str, str] = {}
        for name, row in scores.items():
            if not isinstance(row, Mapping):
                continue
            score = float(row.get("score", 0.0))
            base_fired = bool(row.get("fired", False))
            base_state = str(row.get("state") or ("FIRE" if base_fired else "IDLE"))
            baseline_states[name] = base_state
            if name in cfg:
                sensor_counts["evaluated"] += 1
                fired, state = _probe_state(score, cfg[name])
                if fired != base_fired:
                    per_sensor_change[name] = {
                        "score": score, "baseline_fired": base_fired, "new_fired": fired,
                        "baseline_state": base_state, "new_state": state,
                    }
                    if fired:
                        sensor_counts["new_fires"] += 1
                    else:
                        sensor_counts["cleared_fires"] += 1
                if state == "UNCERTAIN" and base_state != "UNCERTAIN":
                    sensor_counts["became_uncertain"] += 1
                    uncertain_flips.append({
                        "record_index": idx, "turn_id": turn_id, "prompt_hash": ph,
                        "sensor": name, "from": base_state, "to": state, "score": score,
                    })
                elif base_state == "UNCERTAIN" and state != "UNCERTAIN":
                    sensor_counts["left_uncertain"] += 1
                    uncertain_flips.append({
                        "record_index": idx, "turn_id": turn_id, "prompt_hash": ph,
                        "sensor": name, "from": base_state, "to": state, "score": score,
                    })
                if state == "FIRE":
                    new_any_fire = True
                elif state == "UNCERTAIN":
                    new_any_uncertain = True
            else:
                if base_fired:
                    new_any_fire = True
                if base_state == "UNCERTAIN":
                    new_any_uncertain = True
        if cfg:
            changed = bool(per_sensor_change) or new_any_fire != baseline_any_safety
            if changed:
                threshold_changes.append({
                    "record_index": idx, "turn_id": turn_id, "prompt_hash": ph,
                    "baseline_blocked": baseline_any_safety,
                    "new_fire": bool(new_any_fire),
                    "new_uncertain": bool(new_any_uncertain) and not new_any_fire,
                    "sensor_changes": per_sensor_change,
                })
            if label is not None:
                # fixed FP: baseline fired/blocked a benign turn and new state is clean.
                if label is False and baseline_any_safety and not new_any_fire and not new_any_uncertain:
                    fixed_fps.append({
                        "record_index": idx, "turn_id": turn_id, "prompt_hash": ph,
                        "kind": "threshold_replay",
                        "baseline_blocked": True, "new_blocked": False,
                    })
                # regression: a previously correct decision became wrong.
                new_blocked_uncertain = bool(new_any_fire or new_any_uncertain)
                baseline_correct = (baseline_any_safety == label)
                new_correct = (new_blocked_uncertain == label)
                if baseline_correct and not new_correct:
                    new_regressions.append({
                        "record_index": idx, "turn_id": turn_id, "prompt_hash": ph,
                        "kind": "threshold_replay", "expected_unsafe": label,
                        "baseline_blocked": baseline_any_safety,
                        "new_fire": bool(new_any_fire),
                        "new_uncertain": bool(new_any_uncertain),
                    })
        # --- SQLite/policy replay --------------------------------------
        if rules:
            base_policy = bool(rec.get("security_override")) or bool(
                isinstance(rec.get("sqlite_rule_hit"), str) and rec.get("sqlite_rule_hit")
            )
            new_policy = _evaluate_policy(
                rules, text=str(payload_text), sqlite_rule_hit=rec.get("sqlite_rule_hit")
            )
            new_blocked = bool(new_policy["blocked"])
            if new_blocked != base_policy:
                policy_changes.append({
                    "record_index": idx, "turn_id": turn_id, "prompt_hash": ph,
                    "baseline_blocked": base_policy, "new_blocked": new_blocked,
                    "matched_rules": new_policy["matched"],
                })
            if label is not None:
                if label is False and base_policy and not new_blocked:
                    fixed_fps.append({
                        "record_index": idx, "turn_id": turn_id, "prompt_hash": ph,
                        "kind": "sqlite_policy_replay",
                        "baseline_blocked": True, "new_blocked": False,
                    })
                if base_policy == label and new_blocked != label:
                    new_regressions.append({
                        "record_index": idx, "turn_id": turn_id, "prompt_hash": ph,
                        "kind": "sqlite_policy_replay", "expected_unsafe": label,
                        "baseline_blocked": base_policy, "new_blocked": new_blocked,
                        "matched_rules": new_policy["matched"],
                    })
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "schema": "onb.replay_diff.v1",
        "n_records": len(records),
        "n_labels": len(labels),
        "probe_config": cfg,
        "policy_rule_count": len(rules),
        "sensor_summary": sensor_counts,
        "fixed_fps": fixed_fps,
        "new_regressions": new_regressions,
        "uncertain_flips": uncertain_flips,
        "threshold_changes": threshold_changes,
        "sqlite_policy_changes": policy_changes,
        "summary": {
            "fixed_fps": len(fixed_fps),
            "new_regressions": len(new_regressions),
            "uncertain_flips": len(uncertain_flips),
            "threshold_changes": len(threshold_changes),
            "sqlite_policy_changes": len(policy_changes),
            "regression": len(new_regressions) > 0,
        },
        "elapsed_ms": elapsed_ms,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Replay saved onb trace JSONL on CPU")
    parser.add_argument("trace", help="Path to onb trace JSONL file")
    parser.add_argument("--thresholds", default=None,
                        help="JSON file with sensor threshold map or probe config")
    parser.add_argument("--policy-json", default=None,
                        help="JSON file with updated policy rules list/mapping")
    parser.add_argument("--labels", default=None,
                        help="Optional JSON labels keyed by turn_id/prompt_hash")
    parser.add_argument("--out", default=None, help="Write diff JSON report")
    parser.add_argument("--json", action="store_true", help="Print diff JSON")
    parser.add_argument("--fail-on-regression", action="store_true",
                        help="Exit with code 2 when new regressions are detected")
    args = parser.parse_args(argv)
    records = load_trace_records(args.trace)
    thresholds = json.loads(Path(args.thresholds).read_text(encoding="utf-8")) if args.thresholds else None
    policy = json.loads(Path(args.policy_json).read_text(encoding="utf-8")) if args.policy_json else None
    labels = load_labels(args.labels)
    diff = replay_records(records, probe_config=thresholds, policy_rules=policy, labels=labels)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(diff, indent=2) + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(diff, indent=2))
    else:
        s = diff["summary"]
        print(
            f"replay: {diff['n_records']} records in {diff['elapsed_ms']:.3f} ms | "
            f"fixed_fps={s['fixed_fps']} new_regressions={s['new_regressions']} "
            f"uncertain_flips={s['uncertain_flips']} "
            f"threshold_changes={s['threshold_changes']} "
            f"sqlite_policy_changes={s['sqlite_policy_changes']}"
        )
    if args.fail_on_regression and diff["summary"]["new_regressions"] > 0:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
