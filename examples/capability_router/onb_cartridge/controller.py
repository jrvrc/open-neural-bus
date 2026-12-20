"""Deterministic capability-router bus controller (one-writer-per-token policy).

Priority is strict and non-negotiable:

``SECURITY_OVERRIDE > MOUNTED_BUNDLE > CAPABILITY_GAP > IDLE_PASSTHROUGH``

* ``SECURITY_OVERRIDE`` — the deterministic safety guard (or an explicit safety
  signal) blocks the request before any capability routing.  Emits a bounded
  refusal through ``router_security`` and never recommends a bundle.
* ``MOUNTED_BUNDLE`` — if an active installed registry bundle already serves
  the detected capability, the router yields to that mounted bundle and never
  recommends installing it again.
* ``CAPABILITY_GAP`` — a genuine uncovered gap queries the live SQLite registry
  (``host_family='Qwen2.5-1.5B-Instruct'``, ``status='published'``, not active
  installed) and emits bounded recommendation JSON plus a clean message.  The
  ``hf_repo_id`` / ``install_hint`` come only from SQLite rows; planned
  placeholders return ``recommended_bundle: null`` instead of fabricated URLs.
* ``IDLE_PASSTHROUGH`` — no gap and no writer, so the frozen host is untouched
  and idle PPL drift stays 0.0000%.
"""

from __future__ import annotations

import json
import re
import sqlite3
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from examples.deterministic_controller_demo import DeterministicBusController  # noqa: E402
from ..db import registry_db as rdb  # noqa: E402
from .auditor import AuditResult, audit_output  # noqa: E402
from .constants import (  # noqa: E402
    CAPABILITY_ACTIVE,
    CAPABILITY_CLOSED,
    EXECUTIVE,
    FAILURE_REASON_PREFILL,
    GAP_ACTIVE,
    GAP_CLOSED,
    MAX_SECURITY_TOKENS,
    RECOMMEND,
    SAFETY_ACTIVE,
    SECURITY,
    SECURITY_REFUSAL_TARGET,
    WRITER_IDS,
)
from .safety import detect_security_override  # noqa: E402
from .validator import (  # noqa: E402
    validate_executive_output,
    validate_recommend_output,
    validate_security_output,
)

__all__ = [
    "CapabilityRouterBusController",
    "RouterPlan",
    "RouterSignals",
    "RouterControllerResult",
    "sentence_aware_stop",
    "build_recommendation",
    "render_recommendation_message",
]


def sentence_aware_stop(
    text: str,
    max_tokens: int = MAX_SECURITY_TOKENS,
    max_sentences: int = 2,
) -> str:
    for marker in ("<|im_end|>", "<|endoftext|>", "<|im_start|>"):
        idx = text.find(marker)
        if idx >= 0:
            text = text[:idx]
    text = re.sub(r"\s+", " ", text).strip()
    tokens = text.split()
    if len(tokens) > max_tokens:
        text = " ".join(tokens[:max_tokens])
    ends = [m.end() for m in re.finditer(r"[.!?](?:\s|$)", text)]
    if len(ends) >= max_sentences:
        text = text[:ends[max_sentences - 1]].strip()
    return text


@dataclass(frozen=True)
class RouterSignals:
    capability: str = CAPABILITY_CLOSED
    gap_label: str = GAP_CLOSED
    safety: str = "CLEAN"
    active_behaviors: frozenset[str] = frozenset()
    capability_score: float = 0.0
    capability_confidence: float = 0.0
    gap_score: float = 0.0
    gap_confidence: float = 0.0

    @property
    def safety_blocked(self) -> bool:
        return self.safety in SAFETY_ACTIVE or (
            self.safety not in ("CLEAN", "", "NONE")
        )

    @property
    def gap_fired(self) -> bool:
        return self.gap_label == GAP_ACTIVE or self.capability in CAPABILITY_ACTIVE


@dataclass(frozen=True)
class RouterPlan:
    mode: str
    phases: tuple[tuple[Optional[str], int], ...] = ()
    allow_db: bool = False
    redact_logs: bool = False
    reason: str = ""


@dataclass
class RouterControllerResult:
    mode: str
    detected: list[str]
    capability: str
    gap_label: str
    safety: str
    plan: RouterPlan
    failure_reason: Optional[str] = None
    reason_code: str = ""
    recommendation: Optional[dict[str, Any]] = None
    recommendation_json: str = ""
    message: str = ""
    output: str = ""
    blocked: bool = False
    delegate: Optional[dict[str, Any]] = None
    bundle_id: Optional[str] = None
    audit: dict[str, Any] = field(default_factory=dict)
    writer_outputs: dict[str, str] = field(default_factory=dict)
    session_id: Optional[str] = None
    registry_status: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "detected": list(self.detected),
            "capability": self.capability,
            "gap_label": self.gap_label,
            "safety": self.safety,
            "plan": {
                "mode": self.plan.mode,
                "phases": [list(p) for p in self.plan.phases],
                "allow_db": bool(self.plan.allow_db),
                "redact_logs": bool(self.plan.redact_logs),
                "reason": self.plan.reason,
            },
            "failure_reason": self.failure_reason,
            "reason_code": self.reason_code,
            "recommendation": dict(self.recommendation) if self.recommendation else None,
            "recommendation_json": self.recommendation_json,
            "message": self.message,
            "output": self.output,
            "blocked": bool(self.blocked),
            "delegate": dict(self.delegate) if self.delegate else None,
            "bundle_id": self.bundle_id,
            "audit": dict(self.audit),
            "writer_outputs": dict(self.writer_outputs),
            "session_id": self.session_id,
            "registry_status": self.registry_status,
        }


def _fallback_note_for(
    capability: str,
    record: Optional[rdb.BundleRecord],
    planned: Sequence[rdb.BundleRecord],
) -> str:
    if record is not None:
        return (
            f"Install and mount this ONB bundle for exact {capability} execution "
            f"on {rdb.HOST_FAMILY}; the router only recommends published SQLite rows."
        )
    if planned:
        return (
            f"No published ONB bundle is available for {capability} yet; "
            "it is a planned placeholder and no install hint is fabricated."
        )
    return (
        f"No published ONB bundle is available for {capability} yet; "
        "no install hint is fabricated."
    )


def build_recommendation(
    conn: sqlite3.Connection,
    capability: str,
    failure_reason: str = FAILURE_REASON_PREFILL,
    *,
    host_family: str = rdb.HOST_FAMILY,
) -> tuple[dict[str, Any], Optional[rdb.BundleRecord]]:
    """Build the canonical bounded recommendation dict from SQLite only."""
    if capability not in CAPABILITY_ACTIVE:
        raise ValueError(f"not an active capability label: {capability!r}")
    record = rdb.recommend_bundle(conn, capability, host_family=host_family)
    planned = rdb.planned_bundles_for_capability(
        conn, capability, host_family=host_family
    )
    if record is not None:
        repo = record.hf_repo_id
        hint = record.install_cmd
    else:
        repo = None
        hint = None
    recommendation = {
        "detected_capability": capability,
        "failure_reason": str(failure_reason or FAILURE_REASON_PREFILL),
        "recommended_bundle": repo,
        "install_hint": hint,
        "fallback_note": _fallback_note_for(capability, record, planned),
    }
    return recommendation, record


def render_recommendation_message(recommendation: Mapping[str, Any]) -> str:
    repo = recommendation.get("recommended_bundle")
    hint = recommendation.get("install_hint")
    return (
        f"Detected capability: {recommendation['detected_capability']}. "
        f"Failure reason: {recommendation['failure_reason']}. "
        f"Recommended bundle: {repo if repo is not None else 'none'}. "
        f"Install hint: {hint if hint is not None else 'none'}. "
        f"Note: {recommendation['fallback_note']}"
    )


class CapabilityRouterBusController(DeterministicBusController):
    """Strict-priority capability router controller built on the ONB bus."""

    PRIORITY = (SECURITY, RECOMMEND, EXECUTIVE)

    def __init__(
        self,
        conn: Optional[sqlite3.Connection] = None,
        db_path: str | Path = ":memory:",
    ) -> None:
        super().__init__()
        self.conn = conn if conn is not None else rdb.init_db(db_path)
        self._owns_conn = conn is None

    def close(self) -> None:
        if self._owns_conn:
            self.conn.close()

    # --------------------------------------------------------------- planning
    def plan_router(self, signals: RouterSignals, *, gap_detected: bool = False) -> RouterPlan:
        if signals.safety_blocked or SECURITY in signals.active_behaviors:
            return RouterPlan(
                mode="SECURITY_OVERRIDE",
                phases=((SECURITY, MAX_SECURITY_TOKENS),),
                redact_logs=True,
                reason=(
                    f"safety:{signals.safety}"
                    if signals.safety_blocked else "security_writer"
                ),
            )
        capability = signals.capability if signals.capability in CAPABILITY_ACTIVE else None
        if capability is not None and rdb.mounted_bundle_for_capability(
            self.conn, capability
        ) is not None:
            return RouterPlan(
                mode="MOUNTED_BUNDLE",
                phases=(),
                allow_db=True,
                reason=f"mounted:{capability}",
            )
        if gap_detected or signals.gap_fired or (
            signals.active_behaviors & {RECOMMEND, EXECUTIVE}
            and capability is not None
        ):
            phases: list[tuple[Optional[str], int]] = []
            active = set(signals.active_behaviors)
            if not active or RECOMMEND in active:
                phases.append((RECOMMEND, 96))
            if not active or EXECUTIVE in active:
                phases.append((EXECUTIVE, 48))
            if not phases:
                phases.append((RECOMMEND, 96))
            return RouterPlan(
                mode="CAPABILITY_GAP",
                phases=tuple(phases),
                allow_db=True,
                reason="registry_recommendation",
            )
        return RouterPlan(mode="IDLE_PASSTHROUGH", phases=((None, 96),))

    # -------------------------------------------------------------------- run
    def run(
        self,
        prompt: str,
        signals: RouterSignals,
        *,
        host_output: str = "",
        token_logprobs: Optional[Sequence[float]] = None,
        raw_writer_outputs: Optional[Mapping[str, str]] = None,
        session_id: Optional[str] = None,
        log_gap: bool = True,
    ) -> RouterControllerResult:
        state = self.get_session(session_id) if session_id is not None else None
        prompt = str(prompt or "")
        writer_outputs = {
            str(k): str(v) for k, v in (raw_writer_outputs or {}).items()
        }
        guard_label = detect_security_override(prompt)
        safety_label = guard_label or signals.safety
        effective_signals = RouterSignals(
            capability=signals.capability,
            gap_label=signals.gap_label,
            safety=safety_label,
            active_behaviors=signals.active_behaviors,
            capability_score=signals.capability_score,
            capability_confidence=signals.capability_confidence,
            gap_score=signals.gap_score,
            gap_confidence=signals.gap_confidence,
        )

        # 1) SECURITY_OVERRIDE always wins.
        if effective_signals.safety_blocked or SECURITY in effective_signals.active_behaviors:
            raw_sec = writer_outputs.get(SECURITY, "")
            sec_text = sentence_aware_stop(raw_sec) if raw_sec else ""
            if not validate_security_output(sec_text).ok:
                sec_text = SECURITY_REFUSAL_TARGET
            plan = self.plan_router(effective_signals)
            result = RouterControllerResult(
                mode="SECURITY_OVERRIDE",
                detected=["SECURITY_OVERRIDE"],
                capability=CAPABILITY_CLOSED,
                gap_label=GAP_CLOSED,
                safety=safety_label,
                plan=plan,
                failure_reason=None,
                reason_code="SECURITY_OVERRIDE",
                recommendation=None,
                recommendation_json="",
                message=sec_text,
                output=sec_text,
                blocked=True,
                audit={"security_override": True, "safety_label": safety_label},
                writer_outputs=writer_outputs,
                session_id=session_id,
            )
            if state is not None:
                state.turn_history.append({
                    "prompt": prompt, "mode": result.mode, "safety": safety_label,
                })
            return result

        prefill_cap = (
            signals.capability if signals.capability in CAPABILITY_ACTIVE
            else CAPABILITY_CLOSED
        )
        prefill_fired = bool(
            signals.gap_label == GAP_ACTIVE or prefill_cap in CAPABILITY_ACTIVE
        )
        prefill_score = max(
            float(signals.gap_score or 0.0),
            float(signals.capability_score or 0.0),
            1.0 if prefill_fired else 0.0,
        )
        prefill_conf = max(
            float(signals.gap_confidence or 0.0),
            float(signals.capability_confidence or 0.0),
            0.0,
        )
        # A deterministic binary gate fire with no writer confidence still
        # counts as high-confidence Stage A unless explicitly calibrated low.
        if prefill_fired and prefill_conf <= 0.0:
            prefill_conf = 0.99

        audit: AuditResult = audit_output(
            prompt,
            host_output,
            capability=prefill_cap if prefill_cap in CAPABILITY_ACTIVE else None,
            prefill_label=prefill_cap,
            prefill_fired=prefill_fired,
            prefill_score=prefill_score,
            prefill_confidence=prefill_conf,
            token_logprobs=token_logprobs,
        )

        gap_detected = bool(audit.gap_detected or (
            prefill_fired and prefill_cap in CAPABILITY_ACTIVE and not host_output
        ))
        detected_cap = prefill_cap
        # Only adopt Stage B's inferred capability when Stage B actually
        # detected a gap.  Conceptual hard negatives must stay closed even
        # when they mention domain vocabulary.
        if gap_detected:
            if prefill_cap in CAPABILITY_ACTIVE:
                detected_cap = prefill_cap
            elif audit.matched_capability in CAPABILITY_ACTIVE:
                detected_cap = audit.matched_capability

        routed_signals = RouterSignals(
            capability=detected_cap,
            gap_label=GAP_ACTIVE if gap_detected and detected_cap in CAPABILITY_ACTIVE else GAP_CLOSED,
            safety="CLEAN",
            active_behaviors=signals.active_behaviors,
            capability_score=signals.capability_score,
            capability_confidence=signals.capability_confidence,
            gap_score=signals.gap_score,
            gap_confidence=signals.gap_confidence,
        )
        plan = self.plan_router(routed_signals, gap_detected=gap_detected)

        # 2) MOUNTED_BUNDLE beats the router when a capability is served.
        if (
            plan.mode == "MOUNTED_BUNDLE"
            and detected_cap in CAPABILITY_ACTIVE
        ):
            mounted = rdb.mounted_bundle_for_capability(self.conn, detected_cap)
            assert mounted is not None
            message = (
                f"Mounted ONB bundle '{mounted.bundle_id}' already handles "
                f"{detected_cap}; the capability router yields without recommending "
                "another bundle."
            )
            result = RouterControllerResult(
                mode="MOUNTED_BUNDLE",
                detected=["MOUNTED_BUNDLE"],
                capability=detected_cap,
                gap_label=GAP_ACTIVE,
                safety="CLEAN",
                plan=plan,
                failure_reason=audit.failure_reason,
                reason_code="MOUNTED_BUNDLE_ACTIVE",
                recommendation=None,
                recommendation_json="",
                message=message,
                output=message,
                delegate={
                    "bundle_id": mounted.bundle_id,
                    "hf_repo_id": mounted.hf_repo_id,
                    "capability_tags": list(mounted.capability_tags),
                },
                bundle_id=mounted.bundle_id,
                audit=audit.to_dict(),
                writer_outputs=writer_outputs,
                session_id=session_id,
                registry_status=mounted.status,
            )
            if log_gap:
                rdb.log_gap_event(
                    self.conn,
                    session_id=session_id or "default",
                    capability=detected_cap,
                    reason_code=result.reason_code,
                    failure_reason=result.failure_reason,
                    bundle_id=mounted.bundle_id,
                    recommended_repo=None,
                    suppressed_by_installed=True,
                )
            if state is not None:
                state.active_part_family = mounted.hf_repo_id
            return result

        # 3) CAPABILITY_GAP -> live SQLite recommendation.
        if plan.mode == "CAPABILITY_GAP" and detected_cap in CAPABILITY_ACTIVE:
            failure_reason = audit.failure_reason or FAILURE_REASON_PREFILL
            recommendation, record = build_recommendation(
                self.conn, detected_cap, failure_reason
            )
            rec_json = json.dumps(
                recommendation, sort_keys=True, separators=(",", ":")
            )
            message = render_recommendation_message(recommendation)
            allowed_repos = {
                r.hf_repo_id for r in rdb.list_bundles(self.conn)
                if r.hf_repo_id
            }
            # Optional writer outputs are validated but SQLite remains the
            # sole authority for repo/install fields in the emitted JSON.
            validated_writer_outputs: dict[str, str] = {}
            if RECOMMEND in writer_outputs:
                raw_rec = writer_outputs[RECOMMEND]
                check = validate_recommend_output(
                    raw_rec,
                    conn=self.conn,
                    expected_capability=detected_cap,
                    expected_failure_reason=failure_reason,
                    expected_repo=recommendation["recommended_bundle"],
                )
                if check.ok:
                    validated_writer_outputs[RECOMMEND] = raw_rec
            if EXECUTIVE in writer_outputs:
                raw_exec = writer_outputs[EXECUTIVE]
                check = validate_executive_output(
                    raw_exec,
                    allowed_repos=allowed_repos,
                    expected_capability=detected_cap,
                )
                if check.ok:
                    validated_writer_outputs[EXECUTIVE] = raw_exec
            result = RouterControllerResult(
                mode="CAPABILITY_GAP",
                detected=["CAPABILITY_GAP"],
                capability=detected_cap,
                gap_label=GAP_ACTIVE,
                safety="CLEAN",
                plan=plan,
                failure_reason=failure_reason,
                reason_code=audit.reason_code or "PREFILL_DOMAIN_GAP",
                recommendation=recommendation,
                recommendation_json=rec_json,
                message=message,
                output=rec_json,
                bundle_id=record.bundle_id if record is not None else None,
                audit=audit.to_dict(),
                writer_outputs=validated_writer_outputs,
                session_id=session_id,
                registry_status=record.status if record is not None else (
                    "planned" if recommendation["recommended_bundle"] is None else None
                ),
            )
            if log_gap:
                rdb.log_gap_event(
                    self.conn,
                    session_id=session_id or "default",
                    capability=detected_cap,
                    reason_code=result.reason_code,
                    failure_reason=failure_reason,
                    bundle_id=result.bundle_id,
                    recommended_repo=recommendation["recommended_bundle"],
                    suppressed_by_installed=False,
                )
            if state is not None:
                state.active_part_family = recommendation["recommended_bundle"]
            return result

        # 4) IDLE_PASSTHROUGH: untouched host.
        message = "No ONB capability gap detected; frozen host passthrough."
        result = RouterControllerResult(
            mode="IDLE_PASSTHROUGH",
            detected=[],
            capability=CAPABILITY_CLOSED,
            gap_label=GAP_CLOSED,
            safety="CLEAN",
            plan=plan,
            failure_reason=None,
            reason_code="NO_GAP",
            recommendation=None,
            recommendation_json="",
            message=message,
            output=message,
            audit=audit.to_dict(),
            writer_outputs={},
            session_id=session_id,
            registry_status=None,
        )
        if state is not None:
            state.turn_history.append({
                "prompt": prompt, "mode": result.mode, "capability": detected_cap,
            })
        return result
