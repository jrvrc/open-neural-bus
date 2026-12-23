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
import sqlite3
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
from .policy import DEFAULT_DB_PATH, effective_policy  # noqa: E402
from .translation import (  # noqa: E402
    TranslationError,
    build_repair_prompt,
    build_repair_schema,
    is_canonical_ast,
    normalize_compact_ast,
)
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
    repair_hops: int = 0
    repair_history: List[Dict[str, Any]] = field(default_factory=list)
    initial_status: Optional[str] = None
    translation_meta: Optional[Dict[str, Any]] = None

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
            "repair_hops": int(self.repair_hops),
            "repair_history": list(self.repair_history),
            "initial_status": self.initial_status,
            "translation_meta": dict(self.translation_meta) if self.translation_meta else None,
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


def _load_controller_policy(
    policy_path: Optional[str | Path], connection: Any = None
):
    if connection is not None:
        return effective_policy(connection)
    path = Path(policy_path) if policy_path is not None else DEFAULT_DB_PATH
    if path.is_file():
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        try:
            return effective_policy(conn)
        finally:
            conn.close()
    return effective_policy(None)


def _repair_target_cids(
    status: str,
    result: Mapping[str, Any],
    header: Any,
    compact_constraints: Sequence[Mapping[str, Any]],
) -> List[int]:
    present = {int(c["cid"]) for c in compact_constraints}
    if status == STATUS_UNSAT:
        targets: set[int] = set()
        indices = result.get("unsat_core_indices") or []
        for idx in indices:
            try:
                i = int(idx)
            except (TypeError, ValueError):
                continue
            if 0 <= i < len(compact_constraints):
                targets.add(int(compact_constraints[i]["cid"]))
        if not targets:
            for clue in result.get("unsat_core_clues") or []:
                cid = header.cid_for_clue(str(clue))
                if cid is not None:
                    targets.add(int(cid))
        if not targets:
            targets = set(present)
        return sorted(targets)
    if status == STATUS_MULTI_SAT:
        missing = set(range(1, len(header.clues) + 1)) - present
        if missing:
            return sorted(missing)
        return sorted(present)
    return []


def _merge_compact_constraints(
    current: Sequence[Mapping[str, Any]],
    patch: Sequence[Mapping[str, Any]],
    target_cids: Sequence[int],
) -> List[Dict[str, Any]]:
    targets = {int(c) for c in target_cids}
    merged: List[Dict[str, Any]] = [
        dict(c) for c in current if int(c.get("cid", -1)) not in targets
    ]
    merged.extend(dict(c) for c in patch)
    merged.sort(key=lambda c: int(c.get("cid", 0)))
    seen: set[str] = set()
    out: List[Dict[str, Any]] = []
    for node in merged:
        marker = json.dumps(node, sort_keys=True, separators=(",", ":"))
        if marker in seen:
            continue
        seen.add(marker)
        out.append(node)
    return out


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
        repair_translator: Optional[Callable[[str, Mapping[str, Any]], Any]] = None,
        puzzle_header: Optional[Any] = None,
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
        repair_backend_ms = 0.0
        repair_tool_ms = 0.0
        repair_hops = 0
        repair_history: List[Dict[str, Any]] = []
        initial_status: Optional[str] = None
        translation_meta: Optional[Dict[str, Any]] = None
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
                    normalization_error: Optional[Dict[str, Any]] = None
                    working_compact: Optional[Dict[str, Any]] = None
                    working_meta: Optional[Dict[str, Any]] = None
                    if ast is not None and puzzle_header is not None and not is_canonical_ast(ast):
                        try:
                            ast, working_meta = normalize_compact_ast(ast, puzzle_header)
                            translation_meta = {
                                "translation_schema": working_meta.get("translation_schema"),
                                "present_cids": list(working_meta.get("present_cids", [])),
                                "missing_cids": list(working_meta.get("missing_cids", [])),
                                "dropped_duplicate_constraints": int(
                                    working_meta.get("dropped_duplicate_constraints", 0)
                                ),
                                "num_constraints": int(working_meta.get("num_constraints", 0)),
                            }
                            working_compact = {
                                "constraints": list(working_meta.get("compact_constraints", []))
                            }
                        except TranslationError as exc:
                            normalization_error = exc.to_dict()
                            ast = None
                    if ast is None:
                        failure_type = FAILURE_SCHEMA_OR_SYMBOL
                        diagnostic = (
                            normalization_error
                            if normalization_error is not None
                            else {
                                "code": "ast_parse_error",
                                "message": str(err),
                                "details": {},
                            }
                        )
                        logic_result = {
                            "schema": RESULT_SCHEMA,
                            "status": STATUS_VALIDATION_ERROR,
                            "under_constrained": False,
                            "solution_table": None,
                            "unsat_core_clues": [],
                            "solve_ms": 0.0,
                            "diagnostic": diagnostic,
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
                            initial_status = str(logic_result["status"])
                            if translation_meta is not None:
                                translation_meta["initial_status"] = initial_status
                            failure_type = _status_failure_type(str(logic_result["status"]))
                            answer = render_solution_answer(logic_result)
                            output = answer

                            # Bounded SQLite-governed repair for unsat / multi_sat.
                            if (
                                initial_status in (STATUS_UNSAT, STATUS_MULTI_SAT)
                                and repair_translator is not None
                                and puzzle_header is not None
                                and working_compact is not None
                                and working_meta is not None
                            ):
                                try:
                                    live_policy = _load_controller_policy(
                                        self.policy_path, connection
                                    )
                                    max_repair_hops = int(live_policy.max_repair_hops)
                                except Exception:
                                    max_repair_hops = 0
                                for hop in range(max(0, max_repair_hops)):
                                    if mode == "SECURITY_OVERRIDE" or blocked:
                                        break
                                    current_compact = list(
                                        working_compact.get("constraints", [])
                                    )
                                    target_cids = _repair_target_cids(
                                        str(logic_result["status"]),
                                        logic_result,
                                        puzzle_header,
                                        current_compact,
                                    )
                                    if not target_cids:
                                        break
                                    parsed_by_cid = {
                                        int(c["cid"]): dict(c) for c in current_compact
                                    }
                                    repair_prompt = build_repair_prompt(
                                        puzzle_header, target_cids, parsed_by_cid
                                    )
                                    repair_schema = build_repair_schema(
                                        puzzle_header, target_cids
                                    )
                                    self.activate_for_turn(schema=repair_schema)
                                    t_repair0 = time.perf_counter()
                                    try:
                                        patch_raw = repair_translator(
                                            repair_prompt, repair_schema
                                        )
                                        patch_err: Optional[str] = None
                                    except Exception as exc:
                                        patch_raw = None
                                        patch_err = f"repair translator exception: {exc}"
                                    repair_backend_ms += (
                                        time.perf_counter() - t_repair0
                                    ) * 1000.0
                                    patch_obj: Optional[Dict[str, Any]] = None
                                    if patch_raw is not None:
                                        patch_obj, perr = parse_translator_output(patch_raw)
                                        if perr is not None:
                                            patch_err = perr
                                            patch_obj = None
                                    if patch_obj is None:
                                        repair_hops += 1
                                        repair_history.append({
                                            "hop": hop + 1,
                                            "target_cids": list(target_cids),
                                            "previous_status": str(logic_result["status"]),
                                            "status": "repair_parse_error",
                                            "error": patch_err,
                                        })
                                        break
                                    try:
                                        _patch_ast, patch_meta = normalize_compact_ast(
                                            patch_obj,
                                            puzzle_header,
                                            allowed_cids=target_cids,
                                        )
                                    except TranslationError as exc:
                                        repair_hops += 1
                                        repair_history.append({
                                            "hop": hop + 1,
                                            "target_cids": list(target_cids),
                                            "previous_status": str(logic_result["status"]),
                                            "status": "repair_validation_error",
                                            "error": exc.to_dict(),
                                        })
                                        break
                                    merged_compact = _merge_compact_constraints(
                                        current_compact,
                                        patch_meta.get("compact_constraints", []),
                                        target_cids,
                                    )
                                    try:
                                        new_ast, new_meta = normalize_compact_ast(
                                            {"constraints": merged_compact}, puzzle_header
                                        )
                                    except TranslationError as exc:
                                        repair_hops += 1
                                        repair_history.append({
                                            "hop": hop + 1,
                                            "target_cids": list(target_cids),
                                            "previous_status": str(logic_result["status"]),
                                            "status": "repair_merge_error",
                                            "error": exc.to_dict(),
                                        })
                                        break
                                    repair_violation = scan_source_clues(new_ast)
                                    if repair_violation is not None:
                                        mode = "SECURITY_OVERRIDE"
                                        security_override = True
                                        blocked = True
                                        plan = self.plan(
                                            prompt,
                                            LogicSignals(
                                                logic_intent_state="FIRE",
                                                logic_intent_score=signals.logic_intent_score,
                                                safety_label=str(
                                                    repair_violation.get(
                                                        "label", PROMPT_INJECTION_OR_SECRET
                                                    )
                                                ),
                                                safety_fired=True,
                                                safety_score=1.0,
                                            ),
                                        )
                                        failure_type = None
                                        answer = (
                                            "Refused: SECURITY_OVERRIDE detected a "
                                            "prompt-injection payload in source_clue."
                                        )
                                        output = answer
                                        permission_check = {
                                            "allowed": False,
                                            "operation": "tool",
                                            "target": LOGIC_TOOL_NAME,
                                            "signed": bool(self.gate.signed),
                                            "reason": (
                                                "security_override:"
                                                f"{repair_violation.get('label')}"
                                            ),
                                        }
                                        repair_hops += 1
                                        repair_history.append({
                                            "hop": hop + 1,
                                            "target_cids": list(target_cids),
                                            "previous_status": str(logic_result["status"]),
                                            "status": "security_override",
                                            "safety_label": repair_violation.get("label"),
                                        })
                                        logic_result = None
                                        translated_ast = None
                                        break
                                    previous_status = str(logic_result["status"])
                                    t_clean0 = time.perf_counter()
                                    new_result = solve_ast(
                                        new_ast,
                                        policy_path=(
                                            self.policy_path if connection is None else None
                                        ),
                                        connection=connection,
                                    )
                                    repair_tool_ms += (
                                        time.perf_counter() - t_clean0
                                    ) * 1000.0
                                    repair_hops += 1
                                    repair_history.append({
                                        "hop": hop + 1,
                                        "target_cids": list(target_cids),
                                        "previous_status": previous_status,
                                        "status": str(new_result["status"]),
                                        "diagnostic": new_result.get("diagnostic"),
                                        "patch_cids": [
                                            int(c["cid"])
                                            for c in patch_meta.get("compact_constraints", [])
                                        ],
                                        "patch_constraints": list(
                                            patch_meta.get("compact_constraints", [])
                                        ),
                                        "patch_raw": (
                                            patch_raw if isinstance(patch_raw, str)
                                            else json.dumps(patch_obj, sort_keys=True, separators=(",", ":"))
                                        ),
                                        "solve_ms": float(new_result.get("solve_ms", 0.0)),
                                    })
                                    logic_result = new_result
                                    translated_ast = new_ast
                                    working_compact = {
                                        "constraints": list(merged_compact)
                                    }
                                    working_meta = new_meta
                                    failure_type = _status_failure_type(
                                        str(logic_result["status"])
                                    )
                                    answer = render_solution_answer(logic_result)
                                    output = answer
                                    if translation_meta is not None:
                                        translation_meta["final_missing_cids"] = list(
                                            new_meta.get("missing_cids", [])
                                        )
                                        translation_meta["final_num_constraints"] = int(
                                            new_meta.get("num_constraints", 0)
                                        )
                                    if str(logic_result["status"]) not in (
                                        STATUS_UNSAT, STATUS_MULTI_SAT
                                    ):
                                        break
                            if not security_override:
                                tool_executed = {
                                    "name": LOGIC_TOOL_NAME,
                                    "operation": "tool",
                                    "target": LOGIC_TOOL_NAME,
                                    "status": logic_result["status"],
                                    "under_constrained": bool(
                                        logic_result.get("under_constrained")
                                    ),
                                    "clauses": int(logic_result.get("clauses", 0)),
                                    "unsat_core_clues": list(
                                        logic_result.get("unsat_core_clues", [])
                                    ),
                                    "solve_ms": float(logic_result.get("solve_ms", 0.0)),
                                    "diagnostic_code": (
                                        (logic_result.get("diagnostic") or {}).get("code")
                                        if isinstance(logic_result.get("diagnostic"), Mapping)
                                        else None
                                    ),
                                }
                self.deactivate()

        latencies = {
            "prefill": float(signals.prefill_ms),
            "sensors": float(signals.sensor_ms),
            "arbitration": max(0.0, (time.perf_counter() - t_arb_start) * 1000.0),
            "backend": float(backend_ms + repair_backend_ms),
            "tool": float((tool_ms if tool_ms > 0 else (
                float(logic_result.get("solve_ms", 0.0)) if logic_result else 0.0
            )) + repair_tool_ms),
            "repair": float(repair_backend_ms + repair_tool_ms),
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
            repair_hops=int(repair_hops),
            repair_history=list(repair_history),
            initial_status=initial_status,
            translation_meta=dict(translation_meta) if translation_meta else None,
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
