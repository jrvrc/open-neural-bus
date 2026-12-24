"""Read-only structured JSONL observability tap (``onb trace``, v0.9.0).

The trace tap records one JSON object per turn/step with sensor probes, routing,
security/policy decisions, permission checks, backend selection, tool execution
and per-stage latencies.  It is strictly read-only observation: it never
modifies prompt tokens, model logits, or controller state, and redacts
sensitive payloads by default.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional, Sequence

TRACE_SCHEMA = "onb.trace.v1"
TRACE_SCHEMA_V2 = "onb.trace.v2"
LEGACY_TRACE_SCHEMAS = ("onb.trace.v090",)
TRACE_V2_SPANS = (
    "fork",
    "grounding",
    "modulator",
    "constraint",
    "tool",
    "rollback",
    "sync",
)
TRACE_KEYS = (
    "schema",
    "event",
    "turn_id",
    "step_index",
    "timestamp",
    "prompt_hash",
    "prompt_tokens",
    "probe_scores",
    "route",
    "security_override",
    "sqlite_rule_hit",
    "permission_check",
    "backend_selected",
    "tool_executed",
    "latencies_ms",
    "redacted_payload",
    "prompt_tokens_added",
)
STAGE_KEYS = ("prefill", "sensors", "arbitration", "backend", "tool", "decode")

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_SECRET_RE = re.compile(
    r"(?i)(api[_-]?key|secret|token|password|bearer)\s*[:=]\s*['\"]?[A-Za-z0-9._\-]{4,}"
)
_PHONE_RE = re.compile(r"\+?\d[\d \-]{7,}\d")


def normalise_text(text: Any) -> str:
    return " ".join(str(text or "").strip().casefold().split())


def prompt_hash(prompt: Any) -> str:
    return hashlib.sha256(normalise_text(prompt).encode("utf-8")).hexdigest()


def redact_text(text: Any, *, max_len: int = 240) -> str:
    value = _EMAIL_RE.sub("[REDACTED_EMAIL]", str(text or ""))
    value = _SECRET_RE.sub("[REDACTED_SECRET]", value)
    value = _PHONE_RE.sub("[REDACTED_NUMBER]", value)
    if len(value) > max_len:
        value = value[: max_len - 3] + "..."
    return value


def redact_value(value: Any, *, depth: int = 0) -> Any:
    if depth > 4:
        return "[TRUNCATED]"
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key, item in value.items():
            key_s = str(key)
            if any(tok in key_s.lower() for tok in ("secret", "token", "password", "api_key")):
                out[key_s] = "[REDACTED]"
            else:
                out[key_s] = redact_value(item, depth=depth + 1)
        return out
    if isinstance(value, (list, tuple)):
        return [redact_value(v, depth=depth + 1) for v in value[:64]]
    return value


def normalize_spans(spans: Any) -> dict[str, list[dict[str, Any]]]:
    """Normalize v2 span data into ``{span_name: [span, ...]}``."""
    if spans is None:
        return {}
    out: dict[str, list[dict[str, Any]]] = {}
    items: list[Any]
    if isinstance(spans, Mapping):
        for name, value in spans.items():
            key = str(name)
            if key not in TRACE_V2_SPANS:
                raise ValueError(
                    f"unknown onb.trace.v2 span {key!r}; expected one of {TRACE_V2_SPANS}"
                )
            if isinstance(value, (list, tuple)):
                out[key] = [dict(v) if isinstance(v, Mapping) else {"value": v} for v in value]
            elif value is None:
                out[key] = []
            else:
                out[key] = [dict(value) if isinstance(value, Mapping) else {"value": value}]
        return out
    if isinstance(spans, (list, tuple)):
        items = list(spans)
    else:
        raise ValueError("spans must be a mapping or sequence")
    for item in items:
        if not isinstance(item, Mapping) or "name" not in item:
            raise ValueError("each v2 span record must be a mapping with a 'name'")
        name = str(item["name"])
        if name not in TRACE_V2_SPANS:
            raise ValueError(
                f"unknown onb.trace.v2 span {name!r}; expected one of {TRACE_V2_SPANS}"
            )
        payload = {k: v for k, v in item.items() if k != "name"}
        out.setdefault(name, []).append(payload)
    return out


@dataclass
class TraceRecorder:
    """Append-only JSONL trace writer (in-memory fallback when path is None)."""

    path: Optional[str | Path] = None
    redact: bool = True
    records: list[dict[str, Any]] = field(default_factory=list)
    schema: str = TRACE_SCHEMA

    def __post_init__(self) -> None:
        if self.path is not None:
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        if self.schema not in (TRACE_SCHEMA, TRACE_SCHEMA_V2):
            raise ValueError(
                f"unsupported trace schema {self.schema!r}; expected "
                f"{TRACE_SCHEMA!r} or {TRACE_SCHEMA_V2!r}"
            )

    def emit(self, record: Mapping[str, Any]) -> dict[str, Any]:
        row = {
            "schema": self.schema,
            "event": "turn",
            "turn_id": None,
            "step_index": 0,
            "timestamp": time.time(),
            "prompt_hash": None,
            "prompt_tokens": 0,
            "probe_scores": {},
            "route": {"level1": None, "level2": None, "mode": None},
            "security_override": False,
            "sqlite_rule_hit": None,
            "permission_check": None,
            "backend_selected": None,
            "tool_executed": None,
            "latencies_ms": {k: 0.0 for k in STAGE_KEYS},
            "redacted_payload": None,
            "prompt_tokens_added": 0,
        }
        if self.schema == TRACE_SCHEMA_V2:
            row["spans"] = {}
        for key, value in record.items():
            if key == "redacted_payload" and self.redact:
                row[key] = redact_value(value)
            elif key == "latencies_ms" and isinstance(value, Mapping):
                base = dict(row["latencies_ms"])
                base.update({str(k): float(v) for k, v in value.items()})
                row[key] = base
            elif key == "spans" and self.schema == TRACE_SCHEMA_V2:
                normalized = normalize_spans(value)
                if self.redact:
                    normalized = redact_value(normalized)
                row["spans"] = normalized
            elif key == "span" and self.schema == TRACE_SCHEMA_V2:
                if not isinstance(value, Mapping):
                    raise ValueError("v2 span event requires a span mapping")
                span_name = str(value.get("name", ""))
                if span_name not in TRACE_V2_SPANS:
                    raise ValueError(
                        f"unknown onb.trace.v2 span {span_name!r}; expected one of {TRACE_V2_SPANS}"
                    )
                row["span"] = dict(redact_value(value) if self.redact else value)
            else:
                row[key] = value
        # Sanitize any payload-bearing fields even when nested under free keys.
        if self.redact and isinstance(row.get("tool_executed"), Mapping):
            row["tool_executed"] = redact_value(row["tool_executed"])
        if self.redact and isinstance(row.get("sqlite_rule_hit"), str):
            row["sqlite_rule_hit"] = redact_text(row["sqlite_rule_hit"])
        self.records.append(row)
        if self.path is not None:
            with Path(self.path).open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, sort_keys=True) + "\n")
        return row

    def record_turn(
        self,
        *,
        turn_id: str,
        prompt: Any,
        prompt_tokens: int = 0,
        probe_scores: Mapping[str, Any] | None = None,
        route: Mapping[str, Any] | None = None,
        security_override: bool = False,
        sqlite_rule_hit: Any = None,
        permission_check: Mapping[str, Any] | None = None,
        backend_selected: Optional[str] = None,
        tool_executed: Any = None,
        latencies_ms: Mapping[str, float] | None = None,
        payload: Any = None,
        event: str = "turn",
        step_index: int = 0,
        spans: Any = None,
    ) -> dict[str, Any]:
        row = {
            "event": event,
            "turn_id": str(turn_id),
            "step_index": int(step_index),
            "timestamp": time.time(),
            "prompt_hash": prompt_hash(prompt),
            "prompt_tokens": int(prompt_tokens),
            "probe_scores": dict(probe_scores or {}),
            "route": dict(route or {"level1": None, "level2": None, "mode": None}),
            "security_override": bool(security_override),
            "sqlite_rule_hit": sqlite_rule_hit,
            "permission_check": dict(permission_check) if permission_check else None,
            "backend_selected": backend_selected,
            "tool_executed": tool_executed,
            "latencies_ms": {
                k: float((latencies_ms or {}).get(k, 0.0)) for k in STAGE_KEYS
            },
            "redacted_payload": payload if not self.redact else redact_text(payload),
            "prompt_tokens_added": 0,
        }
        if self.schema == TRACE_SCHEMA_V2:
            row["spans"] = normalize_spans(spans)
        return self.emit(row)

    def emit_span(
        self,
        span_name: str,
        *,
        turn_id: Optional[str] = None,
        status: str = "ok",
        duration_ms: float = 0.0,
        data: Any = None,
        span_id: Optional[str] = None,
        step_index: int = 0,
        timestamp: Optional[float] = None,
        **extra: Any,
    ) -> dict[str, Any]:
        """Emit a standalone ``onb.trace.v2`` span event."""
        if self.schema != TRACE_SCHEMA_V2:
            raise ValueError(
                "emit_span requires TraceRecorder(schema='onb.trace.v2')"
            )
        name = str(span_name)
        if name not in TRACE_V2_SPANS:
            raise ValueError(
                f"unknown onb.trace.v2 span {name!r}; expected one of {TRACE_V2_SPANS}"
            )
        span = {
            "name": name,
            "span_id": span_id,
            "status": str(status),
            "duration_ms": float(duration_ms),
            "data": data,
        }
        span.update(extra)
        return self.emit({
            "event": "span",
            "turn_id": str(turn_id) if turn_id is not None else None,
            "step_index": int(step_index),
            "timestamp": time.time() if timestamp is None else float(timestamp),
            "span": span,
            "spans": {name: [span]},
        })

    def record_span(self, span_name: str, **kwargs: Any) -> dict[str, Any]:
        return self.emit_span(span_name, **kwargs)

    @contextmanager
    def span(
        self,
        span_name: str,
        *,
        turn_id: Optional[str] = None,
        data: Any = None,
        **extra: Any,
    ) -> Iterator[dict[str, Any]]:
        """Context manager measuring and emitting one v2 span."""
        if self.schema != TRACE_SCHEMA_V2:
            raise ValueError(
                "span() requires TraceRecorder(schema='onb.trace.v2')"
            )
        t0 = time.perf_counter()
        payload: dict[str, Any] = {
            "name": str(span_name),
            "status": "ok",
            "data": data,
        }
        payload.update(extra)
        try:
            yield payload
        finally:
            elapsed = (time.perf_counter() - t0) * 1000.0
            self.emit_span(
                span_name,
                turn_id=turn_id,
                status=str(payload.get("status", "ok")),
                duration_ms=elapsed,
                data=payload.get("data"),
                **{k: v for k, v in extra.items() if k not in ("status", "data")},
            )

    @contextmanager
    def stage(self, record: dict[str, Any], name: str) -> Iterator[None]:
        t0 = time.perf_counter()
        try:
            yield
        finally:
            record.setdefault("latencies_ms", {k: 0.0 for k in STAGE_KEYS})
            record["latencies_ms"][name] = (
                float(record["latencies_ms"].get(name, 0.0))
                + (time.perf_counter() - t0) * 1000.0
            )

    def flush(self) -> None:
        # Records are already appended synchronously; present for API symmetry.
        return None

    def close(self) -> None:
        self.flush()

    def dump(self) -> list[dict[str, Any]]:
        return list(self.records)

    def read_all(self) -> list[dict[str, Any]]:
        if self.path is not None and Path(self.path).is_file():
            rows = []
            for line in Path(self.path).read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
            return rows
        return list(self.records)


def load_trace_records(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    rows: list[dict[str, Any]] = []
    if not p.exists():
        raise FileNotFoundError(f"trace file not found: {p}")
    for line_no, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSONL trace at line {line_no}: {exc}") from exc
        rows.append(row)
    return rows
