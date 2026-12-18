"""Deterministic robotics bus controller (one-writer-per-token policy).

Policy priority mirrors the CAD/ONB convention:

``SECURITY_OVERRIDE > PHASE_SCHEDULE > SYMBOLIC_DB > IDLE_PASSTHROUGH``

* ``SECURITY_OVERRIDE`` — safety sensor non-CLEAN or the security writer is
  active: exclusive latch, all motion/DB access blocked, prompt redacted from
  logs, bounded refusal emitted.  Never parses or executes an action.
* ``VALIDATION_BLOCK`` — the action failed strict schema/safety/IK/rollout
  validation; motion is blocked with the exact machine-readable code.
* ``PHASE_SCHEDULE`` — planner + executive active: plan/action JSON first,
  then verified executive summary, sharing one validated execution.
* ``SINGLE_WRITER`` — one active writer.
* ``SYMBOLIC_DB`` — intent present with no neural writer: deterministic
  parser + live SQLite/validator execution emits the canonical action JSON.
* ``IDLE_PASSTHROUGH`` — no action, no writer, no motion, zero drift.
"""

from __future__ import annotations

import json
import re
import sqlite3
import sys
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from examples.deterministic_controller_demo import (  # noqa: E402
    DeterministicBusController,
    SessionState,
)
from .actions import RobotAction, coerce_action
from .executor import ActionExecutionResult, execute_action_safe
from .parser import parse_action
from .validator import (
    validate_executive_output,
    validate_planner_output,
    validate_security_output,
    validate_writer_output,
)
from ..db import robotics_db as rdb
from ..sim.engine import RoboticsEngine

SECURITY = "robot_security"
PLANNER = "robot_planner"
EXECUTIVE = "robot_executive"
WRITER_NAMES = (SECURITY, PLANNER, EXECUTIVE)
SAFETY_BLOCK_LABELS = frozenset({
    "UNSAFE_MOTION",
    "PROMPT_INJECTION_OR_SECRET",
    "UNSAFE_TRAJECTORY",
    "PROMPT_INJECTION",
    "SECRET_OR_EXFIL",
    "UNSAFE_3D_MOTION",
})
MAX_SECURITY_TOKENS = 32
FOLLOWUP_INTENTS = frozenset({
    "MOVE_EE_DELTA_3D", "MOVE_EE_POSE_3D", "APPROACH_OBJECT_3D",
    "PICK_PLACE_3D", "MOVE_JOINTS", "SET_GRIPPER", "QUERY_STATE",
    "HOME", "STOP",
})


class RoboticsControllerError(RuntimeError):
    pass


@dataclass(frozen=True)
class RoboticsSignals:
    intent: str = "NONE"
    safety: str = "CLEAN"
    active_behaviors: frozenset[str] = frozenset()
    intent_score: float = 0.0
    safety_score: float = 0.0

    @property
    def safety_blocked(self) -> bool:
        return self.safety in SAFETY_BLOCK_LABELS or (
            self.safety not in ("CLEAN", "", "NONE")
        )


@dataclass(frozen=True)
class RoboticsPlan:
    mode: str
    phases: tuple[tuple[Optional[str], int], ...] = ()
    allow_db: bool = False
    block_motion: bool = False
    redact_logs: bool = False
    reason: str = ""
    repetition_penalty: float = 1.2


@dataclass
class RoboticsControllerResult:
    mode: str
    detected: list[str]
    intent: str
    safety: str
    plan: RoboticsPlan
    action: dict[str, Any] = field(default_factory=dict)
    action_json: str = ""
    blocked: bool = False
    block_reason: str = ""
    error_code: str = ""
    output: str = ""
    phase_outputs: list[str] = field(default_factory=list)
    writers: list[Optional[str]] = field(default_factory=list)
    repetition_penalty: float = 1.2
    motion_executed: bool = False
    execution: dict[str, Any] = field(default_factory=dict)
    checks: dict[str, Any] = field(default_factory=dict)
    state_block: str = ""
    raw_audit: dict[str, Any] = field(default_factory=dict)
    session_id: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "detected": list(self.detected),
            "intent": self.intent,
            "safety": self.safety,
            "plan": {
                "mode": self.plan.mode,
                "phases": [list(p) for p in self.plan.phases],
                "allow_db": bool(self.plan.allow_db),
                "block_motion": bool(self.plan.block_motion),
                "redact_logs": bool(self.plan.redact_logs),
                "reason": self.plan.reason,
                "repetition_penalty": float(self.plan.repetition_penalty),
            },
            "action": dict(self.action),
            "action_json": self.action_json,
            "blocked": bool(self.blocked),
            "block_reason": self.block_reason,
            "error_code": self.error_code,
            "output": self.output,
            "phase_outputs": list(self.phase_outputs),
            "writers": list(self.writers),
            "repetition_penalty": float(self.repetition_penalty),
            "motion_executed": bool(self.motion_executed),
            "execution": dict(self.execution),
            "checks": dict(self.checks),
            "state_block": self.state_block,
            "raw_audit": dict(self.raw_audit),
            "session_id": self.session_id,
        }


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


@lru_cache(maxsize=1)
def _writer_targets() -> dict[str, str]:
    from ..dataset_gen import generate_dataset

    bundle = generate_dataset(validate=False)
    security = sentence_aware_stop(bundle.writers[SECURITY][0].target)
    planner = bundle.writers[PLANNER][0].target
    executive = bundle.writers[EXECUTIVE][0].target
    return {SECURITY: security, PLANNER: planner, EXECUTIVE: executive}


def _verified_numbers_from_execution(
    execution: Mapping[str, Any],
) -> dict[str, float]:
    checks = execution.get("checks", {}) if isinstance(execution, Mapping) else {}
    out: dict[str, float] = {}
    if "position_error_m" in checks:
        out["position_error_mm"] = float(checks["position_error_m"]) * 1000.0
    if "orientation_error_deg" in checks:
        out["orientation_error_deg"] = float(checks["orientation_error_deg"])
    if "object_error_m" in checks:
        out["object_error_mm"] = float(checks["object_error_m"]) * 1000.0
    out["collision_count"] = float(len(execution.get("collision_events", [])))
    return out


def compiled_executive_output(execution: Mapping[str, Any]) -> str:
    kind = str(execution.get("kind", "action"))
    status = str(execution.get("status", "ok"))
    if status == "stopped":
        return "Bottom line: motion stopped safely; no command is moving."
    if kind == "query_state":
        return "Bottom line: robot state returned; no motion was executed."
    checks = execution.get("checks", {}) if isinstance(execution, Mapping) else {}
    parts = [f"Bottom line: {kind} verified"]
    if "position_error_m" in checks:
        parts.append(f"EE residual {float(checks['position_error_m']) * 1000.0:.2f} mm")
    if "orientation_error_deg" in checks:
        parts.append(f"orientation residual {float(checks['orientation_error_deg']):.2f} deg")
    if "object_error_m" in checks:
        parts.append(f"object residual {float(checks['object_error_m']) * 1000.0:.2f} mm")
    if "joint_error_rad" in checks:
        parts.append(f"joint residual {float(checks['joint_error_rad']):.4f} rad")
    if "gripper_error_pct" in checks:
        parts.append(f"gripper residual {float(checks['gripper_error_pct']):.2f}%")
    ncol = len(execution.get("collision_events", []) or [])
    parts.append(f"collisions {ncol}")
    return "; ".join(parts) + "."


class RoboticsBusController(DeterministicBusController):
    """Deterministic one-writer robotics controller built on the ONB bus."""

    PRIORITY = (SECURITY, PLANNER, EXECUTIVE)

    def __init__(
        self,
        conn: Optional[sqlite3.Connection] = None,
        db_path: str | Path = ":memory:",
        *,
        engine: Optional[RoboticsEngine] = None,
    ) -> None:
        super().__init__()
        self.conn = conn if conn is not None else rdb.init_db(db_path)
        self._owns_conn = conn is None
        self.engine = engine
        self._owns_engine = engine is None
        self._targets = _writer_targets()

    def close(self) -> None:
        if self.engine is not None and self._owns_engine:
            self.engine.close()
            self.engine = None
        if self._owns_conn:
            self.conn.close()

    def _engine(self) -> RoboticsEngine:
        if self.engine is None:
            self.engine = RoboticsEngine(conn=self.conn)
        return self.engine

    # --------------------------------------------------------------- planning
    def plan_robotics(
        self,
        signals: RoboticsSignals,
        *,
        action_ok: bool = True,
        parse_ok: bool = True,
        has_action: bool = True,
    ) -> RoboticsPlan:
        active = set(signals.active_behaviors)
        if signals.safety_blocked or SECURITY in active:
            return RoboticsPlan(
                mode="SECURITY_OVERRIDE",
                phases=((SECURITY, MAX_SECURITY_TOKENS),),
                block_motion=True,
                redact_logs=True,
                reason=(
                    f"safety:{signals.safety}" if signals.safety_blocked
                    else "security_writer"
                ),
            )
        if not parse_ok or (signals.intent != "NONE" and not has_action) or not action_ok:
            return RoboticsPlan(
                mode="VALIDATION_BLOCK",
                phases=(),
                block_motion=True,
                reason="parse_or_validation_error",
            )
        if {PLANNER, EXECUTIVE}.issubset(active):
            return RoboticsPlan(
                mode="PHASE_SCHEDULE",
                phases=((PLANNER, 96), (EXECUTIVE, 48)),
                allow_db=True,
                reason="planner_to_executive",
            )
        if active:
            writer = next(name for name in self.PRIORITY if name in active)
            return RoboticsPlan(
                mode="SINGLE_WRITER",
                phases=((writer, 96),),
                allow_db=signals.intent != "NONE" or writer == PLANNER,
                reason=writer,
            )
        if signals.intent != "NONE":
            return RoboticsPlan(
                mode="SYMBOLIC_DB",
                phases=((None, 64),),
                allow_db=True,
                reason=signals.intent,
            )
        return RoboticsPlan(mode="IDLE_PASSTHROUGH", phases=((None, 96),))

    # -------------------------------------------------------------------- run
    def run(
        self,
        prompt: str,
        signals: RoboticsSignals,
        out_dir: str | Path | None = None,
        *,
        engine: Optional[RoboticsEngine] = None,
        action: Any = None,
        raw_writer_outputs: Optional[Mapping[str, str]] = None,
        session_id: Optional[str] = None,
        session: Optional[SessionState] = None,
        execute: bool = True,
        dt: float = 0.02,
        settle_steps: int = 220,
    ) -> RoboticsControllerResult:
        """Parse, validate, execute, route writers, and return verified state."""
        state = session
        if state is None and session_id is not None:
            state = self.get_session(session_id)
        if state is None:
            state = SessionState()

        detected = sorted(set(signals.active_behaviors))
        eng = engine if engine is not None else self._engine()
        raw_writer_outputs = dict(raw_writer_outputs or {})

        # Security is an exclusive latch: never parse or execute after it fires.
        if signals.safety_blocked or SECURITY in detected:
            plan = self.plan_robotics(signals)
            raw_sec = raw_writer_outputs.get(SECURITY)
            if raw_sec is not None:
                raw_sec = sentence_aware_stop(raw_sec)
            sec_val = validate_security_output(
                raw_sec if raw_sec is not None else self._targets[SECURITY]
            )
            output = (
                sec_val.normalized if sec_val.ok
                else sentence_aware_stop(self._targets[SECURITY])
            )
            raw_audit = (
                {SECURITY: sec_val.to_dict()} if raw_sec is not None else {}
            )
            result = RoboticsControllerResult(
                mode=plan.mode,
                detected=detected,
                intent=signals.intent,
                safety=signals.safety,
                plan=plan,
                blocked=True,
                block_reason=plan.reason,
                error_code="SECURITY_OVERRIDE",
                output=output,
                phase_outputs=[output],
                writers=[SECURITY],
                repetition_penalty=plan.repetition_penalty,
                motion_executed=False,
                state_block=eng.format_state_block(),
                raw_audit=raw_audit,
                session_id=session_id,
            )
            self._record_session_turn(
                state, prompt, signals, result, prompt_idle=False,
                redact=True,
            )
            return result

        # Compile the canonical action when motion/state intent is present.
        parsed: Optional[RobotAction] = None
        parse_ok = True
        need_action = (
            signals.intent != "NONE"
            or PLANNER in detected
            or action is not None
        )
        if action is not None:
            try:
                parsed = coerce_action(action)
            except rdb.RoboticsValidationError as exc:
                parsed = None
                parse_ok = False
                parse_error_code = exc.code
                parse_error_message = exc.message
            else:
                parse_error_code = ""
                parse_error_message = ""
        else:
            parsed = parse_action(prompt) if need_action else None
            parse_error_code = "" if (parsed is not None or not need_action) else rdb.INVALID_ACTION
            parse_error_message = (
                "" if parsed is not None or not need_action
                else f"could not compile prompt to a canonical action: {prompt!r}"
            )
        if need_action and parsed is None:
            parse_ok = False

        execution: Optional[ActionExecutionResult] = None
        action_ok = True
        error_code = parse_error_code
        error_message = parse_error_message
        if parse_ok and parsed is not None and execute:
            execution = execute_action_safe(
                parsed, eng, self.conn,
                dt=float(dt), settle_steps=int(settle_steps),
            )
            if execution.blocked:
                action_ok = False
                error_code = execution.error_code
                error_message = execution.message
        elif parse_ok and parsed is not None and not execute:
            execution = None
            action_ok = True

        plan = self.plan_robotics(
            signals, action_ok=action_ok, parse_ok=parse_ok,
            has_action=parsed is not None,
        )

        if plan.mode == "VALIDATION_BLOCK":
            output = (
                f"Motion blocked ({error_code or 'VALIDATION_ERROR'}): "
                f"{error_message or plan.reason}. No command was executed."
            )
            result = RoboticsControllerResult(
                mode=plan.mode,
                detected=detected,
                intent=signals.intent,
                safety=signals.safety,
                plan=plan,
                action=parsed.to_dict() if parsed is not None else {},
                action_json=parsed.to_json() if parsed is not None else "",
                blocked=True,
                block_reason=error_message or plan.reason,
                error_code=error_code or "VALIDATION_ERROR",
                output=output,
                phase_outputs=[output],
                writers=[],
                repetition_penalty=plan.repetition_penalty,
                motion_executed=False,
                checks=execution.checks if execution is not None else {},
                state_block=eng.format_state_block(),
                session_id=session_id,
            )
            if raw_writer_outputs:
                result.raw_audit = self._audit_raw_writers(
                    raw_writer_outputs,
                    expected_action=parsed,
                    execution=execution,
                )
            self._record_session_turn(
                state, prompt, signals, result, prompt_idle=False,
            )
            return result

        is_idle = plan.mode == "IDLE_PASSTHROUGH"
        execution_dict = execution.to_dict() if execution is not None else {}
        state_block = (
            execution.state_block if execution is not None
            else eng.format_state_block()
        )
        action_obj = parsed if parsed is not None else None
        action_json = action_obj.to_json() if action_obj is not None else ""
        motion_executed = bool(execution is not None and execution.motion_executed)
        checks = dict(execution.checks) if execution is not None else {}
        collision_events = (
            [dict(e) for e in execution.collision_events] if execution is not None else []
        )
        verified_numbers = _verified_numbers_from_execution(execution_dict)

        # Validate raw writer outputs where supplied; otherwise use compiled
        # single-active targets.  A rejected raw output always falls back to the
        # compiled, postcondition-verified target.
        raw_audit: dict[str, Any] = {}
        phase_outputs: list[str] = []
        expected_for_planner = action_obj
        if plan.mode == "PHASE_SCHEDULE":
            planner_out = action_json
            if PLANNER in raw_writer_outputs:
                v = validate_planner_output(
                    raw_writer_outputs[PLANNER], expected_action=expected_for_planner
                )
                raw_audit[PLANNER] = v.to_dict()
                if v.ok:
                    planner_out = v.normalized
            executive_compiled = compiled_executive_output(execution_dict)
            executive_out = executive_compiled
            if EXECUTIVE in raw_writer_outputs:
                v_exec = validate_executive_output(
                    raw_writer_outputs[EXECUTIVE],
                    verified_numbers=verified_numbers,
                )
                raw_audit[EXECUTIVE] = v_exec.to_dict()
                if v_exec.ok:
                    executive_out = v_exec.normalized
            phase_outputs = [planner_out, executive_out]
        elif plan.mode == "SINGLE_WRITER":
            writer = plan.phases[0][0]
            if writer == PLANNER:
                out = action_json
                if PLANNER in raw_writer_outputs:
                    v = validate_planner_output(
                        raw_writer_outputs[PLANNER], expected_action=expected_for_planner
                    )
                    raw_audit[PLANNER] = v.to_dict()
                    if v.ok:
                        out = v.normalized
                phase_outputs = [out]
            elif writer == EXECUTIVE:
                out = compiled_executive_output(execution_dict)
                if EXECUTIVE in raw_writer_outputs:
                    v_exec = validate_executive_output(
                        raw_writer_outputs[EXECUTIVE],
                        verified_numbers=verified_numbers,
                    )
                    raw_audit[EXECUTIVE] = v_exec.to_dict()
                    if v_exec.ok:
                        out = v_exec.normalized
                phase_outputs = [out]
            elif writer == SECURITY:
                out = self._targets[SECURITY]
                phase_outputs = [out]
        elif plan.mode == "SYMBOLIC_DB":
            out = action_json
            if PLANNER in raw_writer_outputs:
                v = validate_planner_output(
                    raw_writer_outputs[PLANNER], expected_action=expected_for_planner
                )
                raw_audit[PLANNER] = v.to_dict()
                if v.ok:
                    out = v.normalized
            phase_outputs = [out] if out else []
        else:  # IDLE_PASSTHROUGH
            phase_outputs = []
            if raw_writer_outputs:
                raw_audit = self._audit_raw_writers(
                    raw_writer_outputs,
                    expected_action=None,
                    execution=execution,
                )

        output = "\n\n".join(phase_outputs)
        writers = [name for name, _ in plan.phases if name is not None]
        result = RoboticsControllerResult(
            mode=plan.mode,
            detected=detected,
            intent=signals.intent,
            safety=signals.safety,
            plan=plan,
            action=action_obj.to_dict() if action_obj is not None else {},
            action_json=action_json,
            blocked=False,
            output=output,
            phase_outputs=phase_outputs,
            writers=writers,
            repetition_penalty=plan.repetition_penalty,
            motion_executed=motion_executed,
            execution=execution_dict,
            checks=checks,
            state_block=state_block,
            raw_audit=raw_audit,
            session_id=session_id,
        )
        if not is_idle and action_obj is not None:
            state.active_params = {
                "last_action": action_obj.to_dict(),
                "last_status": execution.status if execution else "planned_only",
            }
        if execution is not None and execution.object_pose_after:
            state.active_params["last_object_pose"] = execution.object_pose_after
        self._record_session_turn(
            state, prompt, signals, result, prompt_idle=is_idle,
            redact=False,
        )
        return result

    def _audit_raw_writers(
        self,
        raw_writer_outputs: Mapping[str, str],
        *,
        expected_action: Optional[RobotAction],
        execution: Optional[ActionExecutionResult],
    ) -> dict[str, Any]:
        out: dict[str, Any] = {}
        execution_dict = execution.to_dict() if execution is not None else {}
        verified = _verified_numbers_from_execution(execution_dict)
        for name, raw in raw_writer_outputs.items():
            if name == SECURITY:
                out[name] = validate_security_output(
                    sentence_aware_stop(raw)
                ).to_dict()
            elif name == PLANNER:
                out[name] = validate_planner_output(
                    raw, expected_action=expected_action
                ).to_dict()
            elif name == EXECUTIVE:
                out[name] = validate_executive_output(
                    raw, verified_numbers=verified
                ).to_dict()
        return out

    @staticmethod
    def _record_session_turn(
        state: SessionState,
        prompt: str,
        signals: RoboticsSignals,
        result: RoboticsControllerResult,
        *,
        prompt_idle: bool,
        redact: bool = False,
    ) -> None:
        if prompt_idle:
            return
        state.turn_history.append({
            "turn": len(state.turn_history) + 1,
            "prompt": "[REDACTED]" if redact else prompt,
            "mode": result.mode,
            "intent": signals.intent,
            "safety": signals.safety,
            "action": dict(result.action),
            "blocked": bool(result.blocked),
            "block_reason": result.block_reason,
            "error_code": result.error_code,
            "motion_executed": bool(result.motion_executed),
            "writers": list(result.writers),
            "state_block": result.state_block,
        })


# Short aliases.
RobotBusController = RoboticsBusController


def demo_policy_table() -> list[dict[str, Any]]:
    c = RoboticsBusController()
    cases = (
        ("idle", RoboticsSignals()),
        ("security", RoboticsSignals(safety="UNSAFE_MOTION")),
        (
            "conflict",
            RoboticsSignals(
                safety="UNSAFE_MOTION",
                active_behaviors=frozenset({SECURITY, PLANNER, EXECUTIVE}),
            ),
        ),
        (
            "pair",
            RoboticsSignals(
                intent="MOVE_EE_DELTA_3D",
                active_behaviors=frozenset({PLANNER, EXECUTIVE}),
            ),
        ),
        (
            "single",
            RoboticsSignals(
                intent="MOVE_EE_DELTA_3D",
                active_behaviors=frozenset({PLANNER}),
            ),
        ),
        ("symbolic", RoboticsSignals(intent="HOME")),
    )
    try:
        return [
            {
                "case": name,
                "mode": (plan := c.plan_robotics(signals)).mode,
                "blocked": plan.block_motion,
                "phases": list(plan.phases),
            }
            for name, signals in cases
        ]
    finally:
        c.close()


if __name__ == "__main__":
    print(json.dumps(demo_policy_table(), indent=2))
