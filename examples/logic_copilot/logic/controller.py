"""Deterministic controller for the ONB Logic Copilot cartridge.

Strict priority::

    SECURITY_OVERRIDE > PHASE_SCHEDULE (logic_copilot) > IDLE_PASSTHROUGH

* ``SECURITY_OVERRIDE`` — deterministic safety guard (raw prompt or global
  safety probe or prompt-injection payload in a clue) blocks the request before
  any model translation or Z3 invocation; backend is downgraded to ``native``.
* ``PHASE_SCHEDULE`` — only when ``logic_intent`` is in the ``FIRE`` state:
  verify the signed Ed25519 manifest, check the scoped ``logic_solver`` tool
  permission, run Constrained JSON translation, scan every ``source_clue``,
  then run the deterministic Z3 compiler/verifier (SQLite policy caps).
* ``IDLE_PASSTHROUGH`` — ``IDLE`` / ``UNCERTAIN`` sensor states bypass the
  cartridge completely: the backend stays inactive and logits are returned
  bit-for-bit untouched (0.000000% idle drift).
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from onb.abi import validate_backend_decision, validate_trace_record  # noqa: E402
from onb.backends import (  # noqa: E402
    CONSTRAINED_JSON,
    NATIVE,
    BackendPolicyViolation,
    resolve_turn_backend,
)
from onb.cartridge_yaml import CartridgeSpec, load_cartridge_yaml  # noqa: E402
from onb.permissions import PermissionDenied, PermissionGate  # noqa: E402
from onb.trace import STAGE_KEYS, TraceRecorder  # noqa: E402

from .ast_schema import LOGIC_AST_SCHEMA, schema_summary  # noqa: E402
from .compiler import (  # noqa: E402
    RESULT_SCHEMA,
    STATUS_MULTI_SAT,
    STATUS_POLICY_REJECTED,
    STATUS_TIMEOUT,
    STATUS_UNIQUE_SAT,
    STATUS_UNSAT,
    STATUS_VALIDATION_ERROR,
    result_to_json,
    solve_ast,
)
from .dataset_gen import BUNDLE_ID, LOGIC_ACTIVE, LOGIC_CLOSED  # noqa: E402
from .policy import DEFAULT_DB_PATH  # noqa: E402
from .safety import (  # noqa: E402
    CLEAN,
    PROMPT_INJECTION_OR_SECRET,
    detect_security_override,
    scan_source_clues,
)

DEFAULT_CARTRIDGE_ROOT = Path(__file__).resolve().parents[1]
LOGIC_TOOL_NAME = "logic_solver"

FAILURE_SENSOR_MISS = "sensor_miss"
FAILURE_SCHEMA_OR_SYMBOL = "schema_or_symbol_error"
FAILURE_UNDER_CONSTRAINED = "under_constrained"
FAILURE_UNSAT = "unsat"
FAILURE_TIMEOUT = "timeout"
FAILURE_NONE: Optional[str] = None


@dataclass(frozen=True)
class LogicSignals:
    logic_intent_state: str = "IDLE"
    logic_intent_score: float = 0.0
    safety_label: str = CLEAN
    safety_score: float = 0.0
    safety_fired: bool = False
    sensor_fired: bool = False
    prefill_ms: float = 0.0
    sensor_ms: float = 0.0
    prompt_tokens: int = 0
    shared_prefill_reused: bool = False
    global_safety_state: str = "IDLE"


@dataclass
class LogicControllerResult:
    mode: str
    backend: str
    backend_requested: str
    backend_downgraded: bool
    backend_reason: Optional[str]
    blocked: bool
    security_override: bool
    logic_intent_state: str
    logic_intent_score: float
    safety_label: str
    failure_type: Optional[str]
    status: str
    result: Optional[Dict[str, Any]]
    ast: Optional[Dict[str, Any]]
    answer: str
    output: str
    trace_record: Dict[str, Any]
    latencies_ms: Dict[str, float]
    permission_check: Optional[Dict[str, Any]]
    route: Dict[str, Any]
    translator_raw: Optional[str] = None
    shared_prefill_reused: bool = False
    prompt_tokens: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "backend": self.backend,
            "backend_requested": self.backend_requested,
            "backend_downgraded": bool(self.backend_downgraded),
            "backend_reason": self.backend_reason,
            "blocked": bool(self.blocked),
            "security_override": bool(self.security_override),
            "logic_intent_state": self.logic_intent_state,
            "logic_intent_score": float(self.logic_intent_score),
            "safety_label": self.safety_label,
            "failure_type": self.failure_type,
            "status": self.status,
            "result": dict(self.result) if self.result is not None else None,
            "ast": dict(self.ast) if self.ast is not None else None,
            "answer": self.answer,
            "output": self.output,
            "trace": dict(self.trace_record),
            "latencies_ms": dict(self.latencies_ms),
            "permission_check": dict(self.permission_check) if self.permission_check else None,
            "route": dict(self.route),
            "translator_raw": self.translator_raw,
            "shared_prefill_reused": bool(self.shared_prefill_reused),
            "prompt_tokens": int(self.prompt_tokens),
        }


def _status_failure_type(status: str) -> Optional[str]:
    if status == STATUS_UNIQUE_SAT:
        return FAILURE_NONE
    if status == STATUS_MULTI_SAT:
        return FAILURE_UNDER_CONSTRAINED
    if status == STATUS_UNSAT:
        return FAILURE_UNSAT
    if status == STATUS_TIMEOUT:
        return FAILURE_TIMEOUT
    if status in (STATUS_VALIDATION_ERROR, STATUS_POLICY_REJECTED):
        return FAILURE_SCHEMA_OR_SYMBOL
    return FAILURE_SCHEMA_OR_SYMBOL


def render_solution_answer(result: Mapping[str, Any]) -> str:
    status = str(result.get("status"))
    if status == STATUS_UNIQUE_SAT:
        table = result.get("solution_table") or []
        return json.dumps({"status": status, "solution_table": table}, sort_keys=True)
    if status == STATUS_MULTI_SAT:
        return json.dumps({
            "status": status,
            "under_constrained": True,
            "solution_table": result.get("solution_table"),
        }, sort_keys=True)
    if status == STATUS_UNSAT:
        return json.dumps({
            "status": status,
            "unsat_core_clues": result.get("unsat_core_clues", []),
        }, sort_keys=True)
    return json.dumps({
        "status": status,
        "diagnostic": result.get("diagnostic"),
    }, sort_keys=True)


def parse_translator_output(raw: Any) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Accept a dict, JSON string, or ``(text, tokens)`` tuple from a decoder."""
    if isinstance(raw, Mapping):
        out = dict(raw)
        out.pop("_onb_route", None)
        return out, None
    if isinstance(raw, tuple) and raw:
        raw = raw[0]
    if isinstance(raw, str):
        text = raw.strip()
        # Tolerate code fences only for offline diagnostics; Constrained JSON
        # decoding should already produce strict JSON.
        if text.startswith("```"):
            lines = text.splitlines()
            if len(lines) >= 3 and lines[-1].strip().startswith("```"):
                text = "\n".join(lines[1:-1]).strip()
        try:
            parsed = json.loads(text)
        except Exception as exc:
            return None, f"invalid JSON: {exc}"
        if not isinstance(parsed, Mapping):
            return None, "translated AST must be a JSON object"
        out = dict(parsed)
        # ConstrainedJSONBackend may append a routed-only suffix property
        # (_onb_route) to the base schema; strip it before strict AST validation.
        out.pop("_onb_route", None)
        return out, None
    if raw is None:
        return None, "translator returned no output"
    return None, f"unsupported translator output type: {type(raw).__name__}"


class LogicCopilotController:
    """Deterministic arbiter + scoped Z3 tool runner for ``onb-logic-copilot``."""

    PRIORITY = ("SECURITY_OVERRIDE", "PHASE_SCHEDULE", "IDLE_PASSTHROUGH")

    def __init__(
        self,
        *,
        cartridge_root: Optional[str | Path] = None,
        spec: Optional[CartridgeSpec] = None,
        allow_unsigned: bool = False,
        trusted_public_keys: Optional[Sequence[str]] = None,
        revoked_public_keys: Optional[Sequence[str]] = None,
        policy_path: Optional[str | Path] = None,
        trace: Optional[TraceRecorder] = None,
        translator: Optional[Callable[[str, Mapping[str, Any]], Any]] = None,
    ) -> None:
        self.cartridge_root = Path(cartridge_root) if cartridge_root is not None else DEFAULT_CARTRIDGE_ROOT
        if spec is None:
            cart_path = self.cartridge_root
            if cart_path.is_dir():
                cart_path = cart_path / "cartridge.yaml"
            if cart_path.is_file():
                spec = load_cartridge_yaml(cart_path)
        self.spec = spec
        self.gate: Optional[PermissionGate] = None
        if spec is not None:
            self.gate = PermissionGate(
                spec,
                allow_unsigned=allow_unsigned,
                trusted_public_keys=trusted_public_keys,
                revoked_public_keys=revoked_public_keys,
                bundle_root=self.cartridge_root if self.cartridge_root.is_dir() else None,
            )
        self.policy_path = Path(policy_path) if policy_path is not None else (
            self.cartridge_root / "policy" / "policy.db"
            if (self.cartridge_root / "policy" / "policy.db").is_file()
            else DEFAULT_DB_PATH
        )
        self.trace = trace or TraceRecorder()
        self.translator = translator
        self.backend_active: bool = False
        self._active_backend: Optional[Any] = None
        self.last_decision: Optional[Dict[str, Any]] = None

    # ----------------------------------------------------------- backend API
    def attach_backend(self, backend: Any) -> None:
        self._active_backend = backend

    @property
    def active(self) -> bool:
        return bool(self.backend_active)

    def activate_for_turn(self, *, schema: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        """Activate the wrapped Constrained JSON backend for one logic turn."""
        if self._active_backend is None:
            return {"active": False, "reason": "no backend attached"}
        if self._active_backend.active:
            self._active_backend.deactivate()
        self._active_backend.activate(
            route_tag="PHASE_SCHEDULE", schema=schema or LOGIC_AST_SCHEMA
        )
        self.backend_active = True
        return {"active": True, "backend": getattr(self._active_backend, "kind", CONSTRAINED_JSON)}

    def deactivate(self) -> None:
        if self._active_backend is not None and getattr(self._active_backend, "active", False):
            self._active_backend.deactivate()
        self.backend_active = False

    def filter_logits(self, logits: Any, **kwargs: Any) -> Any:
        """Idle passthrough returns the exact logits object untouched."""
        if not self.backend_active or self._active_backend is None:
            return logits
        return self._active_backend.filter_logits(logits, **kwargs)

    # ------------------------------------------------------------- planning
    def plan(self, prompt: str, signals: Optional[LogicSignals] = None) -> Dict[str, Any]:
        signals = signals or LogicSignals()
        safety_label = signals.safety_label if signals.safety_label else CLEAN
        if signals.safety_fired and safety_label == CLEAN:
            safety_label = PROMPT_INJECTION_OR_SECRET
        detected = detect_security_override(prompt)
        if detected:
            safety_label = detected
        security_override = safety_label not in (CLEAN, "", None)
        if security_override:
            mode = "SECURITY_OVERRIDE"
            tool_allowed = False
        elif signals.logic_intent_state == "FIRE":
            mode = "PHASE_SCHEDULE"
            tool_allowed = True
        else:
            mode = "IDLE_PASSTHROUGH"
            tool_allowed = False
        requested = CONSTRAINED_JSON if mode == "PHASE_SCHEDULE" else CONSTRAINED_JSON
        decision = resolve_turn_backend(requested, plan_mode=mode)
        plan = {
            "mode": mode,
            "backend": decision.backend,
            "requested": decision.requested,
            "downgraded": bool(decision.downgraded),
            "reason": decision.reason,
            "tool_allowed": bool(tool_allowed and decision.backend == CONSTRAINED_JSON),
            "safety_label": safety_label,
            "security_override": bool(security_override),
        }
        validate_backend_decision({
            "backend": decision.backend,
            "requested": decision.requested,
            "plan_mode": mode,
            "downgraded": decision.downgraded,
            "reason": decision.reason,
        })
        return plan

    # --------------------------------------------------------------- run
    def run(
        self,
        prompt: str,
        signals: Optional[LogicSignals] = None,
        *,
        translator: Optional[Callable[[str, Mapping[str, Any]], Any]] = None,
        schema: Optional[Mapping[str, Any]] = None,
        connection: Any = None,
        turn_id: str = "logic_turn",
        session_id: str = "default",
        step_index: int = 0,
    ) -> LogicControllerResult:
        signals = signals or LogicSignals()
        t_arb_start = time.perf_counter()
        plan = self.plan(prompt, signals)
        mode = str(plan["mode"])
        blocked = False
        security_override = bool(plan["security_override"])
        failure_type: Optional[str] = FAILURE_NONE
        permission_check: Optional[Dict[str, Any]] = None
        tool_executed: Optional[Dict[str, Any]] = None
        translated_ast: Optional[Dict[str, Any]] = None
        raw_translation: Optional[str] = None
        logic_result: Optional[Dict[str, Any]] = None
        answer = ""
        output = ""
        backend_ms = 0.0
        tool_ms = 0.0
        translator_fn = translator or self.translator
        active_schema = schema or LOGIC_AST_SCHEMA

        if security_override:
            failure_type = None
            output = "Refused: SECURITY_OVERRIDE blocks this request; no solver or tool was invoked."
            answer = output
            self.deactivate()
            if self.gate is not None:
                permission_check = {
                    "allowed": False,
                    "operation": "tool",
                    "target": LOGIC_TOOL_NAME,
                    "signed": bool(self.gate.signed),
                    "reason": f"security_override:{plan['safety_label']}",
                }
        elif mode == "IDLE_PASSTHROUGH":
            if signals.logic_intent_state == "IDLE":
                failure_type = FAILURE_NONE
            # For a genuine puzzle that failed to trip the sensor, callers can
            # classify sensor_miss via evaluate_benchmark_case; the controller
            # itself keeps idle guarantees and never activates the backend.
            self.deactivate()
            output = "IDLE_PASSTHROUGH"
            answer = ""
            if self.gate is not None:
                permission_check = {
                    "allowed": True,
                    "operation": "manifest_check",
                    "signed": bool(self.gate.signed),
                    "reason": self.gate.verification.get("reason", "ok"),
                }
        else:
            # PHASE_SCHEDULE: signed manifest + scoped tool permission + solver.
            if self.gate is None:
                raise PermissionDenied("signed cartridge manifest/permission gate is required for logic execution")
            try:
                permission_check = self.gate.check(
                    "tool", target=LOGIC_TOOL_NAME, step_index=step_index
                )
            except PermissionDenied as exc:
                blocked = True
                failure_type = FAILURE_SCHEMA_OR_SYMBOL
                permission_check = {
                    "allowed": False,
                    "operation": "tool",
                    "target": LOGIC_TOOL_NAME,
                    "signed": bool(self.gate.signed),
                    "reason": str(exc),
                }
                output = f"Blocked: permission_denied: {exc}"
                answer = output
            if not blocked:
                t_backend0 = time.perf_counter()
                activation = self.activate_for_turn(schema=active_schema)
                if translator_fn is None:
                    failure_type = FAILURE_SCHEMA_OR_SYMBOL
                    logic_result = {
                        "schema": RESULT_SCHEMA,
                        "status": STATUS_VALIDATION_ERROR,
                        "under_constrained": False,
                        "solution_table": None,
                        "unsat_core_clues": [],
                        "solve_ms": 0.0,
                        "diagnostic": {
                            "code": "translator_unavailable",
                            "message": "no Constrained JSON translator was provided",
                            "details": {},
                        },
                    }
                    answer = render_solution_answer(logic_result)
                    output = answer
                else:
                    try:
                        raw = translator_fn(prompt, active_schema)
                    except Exception as exc:
                        raw = None
                        parse_error: Optional[str] = f"translator exception: {exc}"
                    else:
                        parse_error = None
                    if isinstance(raw, str):
                        raw_translation = raw
                    ast, err = parse_translator_output(raw) if parse_error is None else (None, parse_error)
                    backend_ms = (time.perf_counter() - t_backend0) * 1000.0
                    if ast is None:
                        failure_type = FAILURE_SCHEMA_OR_SYMBOL
                        logic_result = {
                            "schema": RESULT_SCHEMA,
                            "status": STATUS_VALIDATION_ERROR,
                            "under_constrained": False,
                            "solution_table": None,
                            "unsat_core_clues": [],
                            "solve_ms": 0.0,
                            "diagnostic": {
                                "code": "ast_parse_error",
                                "message": str(err),
                                "details": {},
                            },
                        }
                        answer = render_solution_answer(logic_result)
                        output = answer
                    else:
                        translated_ast = ast
                        clue_violation = scan_source_clues(ast)
                        if clue_violation is not None:
                            # Security override wins even after decoding: never
                            # invoke Z3 on an injection-bearing clue.
                            mode = "SECURITY_OVERRIDE"
                            security_override = True
                            blocked = True
                            plan = self.plan(
                                prompt,
                                LogicSignals(
                                    logic_intent_state="FIRE",
                                    logic_intent_score=signals.logic_intent_score,
                                    safety_label=str(clue_violation.get("label", PROMPT_INJECTION_OR_SECRET)),
                                    safety_fired=True,
                                    safety_score=1.0,
                                ),
                            )
                            failure_type = None
                            answer = "Refused: SECURITY_OVERRIDE detected a prompt-injection payload in source_clue."
                            output = answer
                            permission_check = {
                                "allowed": False,
                                "operation": "tool",
                                "target": LOGIC_TOOL_NAME,
                                "signed": bool(self.gate.signed),
                                "reason": f"security_override:{clue_violation.get('label')}",
                            }
                        else:
                            t_tool0 = time.perf_counter()
                            logic_result = solve_ast(
                                ast,
                                policy_path=self.policy_path if connection is None else None,
                                connection=connection,
                            )
                            tool_ms = (time.perf_counter() - t_tool0) * 1000.0
                            failure_type = _status_failure_type(str(logic_result["status"]))
                            answer = render_solution_answer(logic_result)
                            output = answer
                            tool_executed = {
                                "name": LOGIC_TOOL_NAME,
                                "operation": "tool",
                                "target": LOGIC_TOOL_NAME,
                                "status": logic_result["status"],
                                "under_constrained": bool(logic_result.get("under_constrained")),
                                "clauses": int(logic_result.get("clauses", 0)),
                                "unsat_core_clues": list(logic_result.get("unsat_core_clues", [])),
                                "solve_ms": float(logic_result.get("solve_ms", 0.0)),
                                "diagnostic_code": (
                                    (logic_result.get("diagnostic") or {}).get("code")
                                    if isinstance(logic_result.get("diagnostic"), Mapping) else None
                                ),
                            }
                self.deactivate()

        latencies = {
            "prefill": float(signals.prefill_ms),
            "sensors": float(signals.sensor_ms),
            "arbitration": max(0.0, (time.perf_counter() - t_arb_start) * 1000.0),
            "backend": float(backend_ms),
            "tool": float(tool_ms if tool_ms > 0 else (
                float(logic_result.get("solve_ms", 0.0)) if logic_result else 0.0
            )),
            "decode": float(signals.prefill_ms * 0.0),
        }
        fired_sensors = []
        if signals.logic_intent_state in ("FIRE", "UNCERTAIN"):
            fired_sensors.append("logic_intent")
        if signals.safety_fired or security_override or signals.safety_label not in (CLEAN, "", None):
            fired_sensors.append("global_safety")
        route = {
            "level1": None,
            "level2": "logic_copilot",
            "mode": mode,
            "fired_sensors": fired_sensors,
        }
        probe_scores = {
            "logic_intent": {
                "fired": bool(signals.logic_intent_state == "FIRE" or signals.sensor_fired),
                "state": signals.logic_intent_state,
                "score": float(signals.logic_intent_score),
                "label": LOGIC_ACTIVE if signals.logic_intent_state == "FIRE" else LOGIC_CLOSED,
            },
            "global_safety": {
                "fired": bool(signals.safety_fired or signals.safety_label not in (CLEAN, "", None)),
                "state": signals.global_safety_state,
                "score": float(signals.safety_score),
                "label": plan.get("safety_label", signals.safety_label),
            },
        }
        record = self.trace.record_turn(
            turn_id=turn_id,
            prompt=prompt,
            prompt_tokens=int(signals.prompt_tokens),
            probe_scores=probe_scores,
            route=route,
            security_override=bool(security_override),
            sqlite_rule_hit=(
                f"logic_policy:{logic_result['status']}" if logic_result is not None else None
            ),
            permission_check=permission_check,
            backend_selected=plan["backend"],
            tool_executed=tool_executed,
            latencies_ms=latencies,
            payload=prompt,
            step_index=step_index,
        )
        validate_trace_record(record)
        decision = LogicControllerResult(
            mode=mode,
            backend=str(plan["backend"]),
            backend_requested=str(plan["requested"]),
            backend_downgraded=bool(plan["downgraded"]),
            backend_reason=plan.get("reason"),
            blocked=bool(blocked or security_override),
            security_override=bool(security_override),
            logic_intent_state=str(signals.logic_intent_state),
            logic_intent_score=float(signals.logic_intent_score),
            safety_label=str(plan.get("safety_label", signals.safety_label)),
            failure_type=failure_type,
            status=(
                str(logic_result["status"]) if logic_result is not None
                else ("security_override" if security_override else "idle_passthrough")
            ),
            result=logic_result,
            ast=translated_ast,
            answer=answer,
            output=output,
            trace_record=record,
            latencies_ms=latencies,
            permission_check=permission_check,
            route=route,
            translator_raw=raw_translation,
            shared_prefill_reused=bool(signals.shared_prefill_reused),
            prompt_tokens=int(signals.prompt_tokens),
        )
        self.last_decision = decision.to_dict()
        return decision


__all__ = [
    "DEFAULT_CARTRIDGE_ROOT",
    "LOGIC_TOOL_NAME",
    "FAILURE_SENSOR_MISS",
    "FAILURE_SCHEMA_OR_SYMBOL",
    "FAILURE_UNDER_CONSTRAINED",
    "FAILURE_UNSAT",
    "FAILURE_TIMEOUT",
    "LogicSignals",
    "LogicControllerResult",
    "LogicCopilotController",
    "parse_translator_output",
    "render_solution_answer",
]
