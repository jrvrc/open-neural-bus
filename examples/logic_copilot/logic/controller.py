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

import inspect
import json
import re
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
from onb.blackboard import GovernorError, SQLiteGovernor  # noqa: E402
from onb.cartridge_yaml import CartridgeSpec, load_cartridge_yaml  # noqa: E402
from onb.grounding import GroundingContract, PassThroughGrounding  # noqa: E402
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
    LogicSolverTool,
    result_to_json,
)
from .dataset_gen import BUNDLE_ID, LOGIC_ACTIVE, LOGIC_CLOSED  # noqa: E402
from .grounding import (  # noqa: E402
    LogicGrounding,
    coverage_issues as _logic_coverage_issues,
    suspect_repair_cids as _logic_suspect_repair_cids,
)
from .policy import DEFAULT_DB_PATH, effective_policy  # noqa: E402
from .translation import (  # noqa: E402
    AT_HOUSE_1_BASED,
    NOT_AT_HOUSE_1_BASED,
    NOT_SAME_ENTITY,
    SAME_ENTITY,
    TranslationError,
    assemble_per_clue_constraints,
    build_repair_prompt,
    build_repair_schema,
    build_single_clue_prompt,
    build_single_clue_repair_prompt,
    build_single_clue_schema,
    grounding_issues_for_constraints,
    is_canonical_ast,
    normalize_compact_ast,
    normalize_single_clue_constraints,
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
FAILURE_INCOMPLETE_COVERAGE = "incomplete_clue_coverage"
FAILURE_NONE: Optional[str] = None

REPAIR_FALLBACK_TEMPERATURE = 0.3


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


def _coverage_issues(
    header: Any,
    compact_constraints: Sequence[Mapping[str, Any]],
    *,
    allow_multi_per_cid: bool = False,
) -> Tuple[List[int], List[int]]:
    return _logic_coverage_issues(
        header,
        compact_constraints,
        allow_multi_per_cid=allow_multi_per_cid,
    )


def _coverage_complete(
    header: Any,
    compact_constraints: Sequence[Mapping[str, Any]],
    *,
    allow_multi_per_cid: bool = False,
) -> bool:
    missing, duplicate = _coverage_issues(
        header, compact_constraints, allow_multi_per_cid=allow_multi_per_cid
    )
    return not missing and not duplicate


def _compact_signature(constraints: Sequence[Mapping[str, Any]]) -> str:
    normalized = sorted(
        json.dumps(dict(c), sort_keys=True, separators=(",", ":"))
        for c in constraints
    )
    return "|".join(normalized)


def _translator_accepts_temperature(fn: Optional[Callable[..., Any]]) -> bool:
    if fn is None:
        return False
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.name == "temperature":
            return True
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
    return False


def _repair_target_cids(
    status: str,
    result: Mapping[str, Any],
    header: Any,
    compact_constraints: Sequence[Mapping[str, Any]],
    *,
    allow_multi_per_cid: bool = False,
) -> List[int]:
    present = {int(c["cid"]) for c in compact_constraints}
    missing, duplicate = _coverage_issues(
        header, compact_constraints, allow_multi_per_cid=allow_multi_per_cid
    )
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
        # Also ask for omitted/duplicated clues when budget allows so an
        # unsatisfiable subset never hides incomplete clue coverage.
        targets |= set(missing) | set(duplicate)
        return sorted(targets)
    if status == STATUS_MULTI_SAT:
        issues = set(missing) | set(duplicate)
        if issues:
            return sorted(issues)
        return sorted(present)
    # unique_sat but incomplete coverage (missing or duplicate cids): never
    # blindly trust an incomplete parse; repair the omitted/duplicated clues.
    issues = set(missing) | set(duplicate)
    if issues:
        return sorted(issues)
    return []


_POSITION_CUE_RE = re.compile(
    r"\b(first|second|third|fourth|fifth|sixth|leftmost|rightmost|"
    r"house\s*(?:#\s*)?[1-6]|house\s+(?:one|two|three|four|five|six))\b",
    re.IGNORECASE,
)


def _suspect_repair_cids(
    header: Any,
    compact_constraints: Sequence[Mapping[str, Any]],
) -> List[int]:
    """Deterministic suspect signals for per-clue repair targeting.

    Delegates to :func:`examples.logic_copilot.logic.grounding.suspect_repair_cids`
    (the logic grounding adapter) and remains exported for v7.1 parity tests.
    """
    return _logic_suspect_repair_cids(header, compact_constraints)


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


def _translate_per_clue(
    header: Any,
    translator_fn: Callable[..., Any],
    schema: Optional[Mapping[str, Any]],
) -> Tuple[
    Optional[Dict[str, Any]],
    Optional[Dict[str, Any]],
    str,
    List[Dict[str, Any]],
    int,
]:
    """Translate each clue with the shared prefix + single-clue schema.

    Returns ``(compact_ast, error, raw_json, records, calls)``.  Python attaches
    ``cid`` deterministically for every clue, so a fully successful pass has
    100% clue coverage by construction.
    """
    schema_base = (
        schema if schema is not None else build_single_clue_schema(header)
    )
    constraints_by_cid: Dict[int, List[Dict[str, Any]]] = {}
    records: List[Dict[str, Any]] = []
    calls = 0
    prompts = [
        build_single_clue_prompt(header, cid)
        for cid in range(1, len(header.clues) + 1)
    ]
    batch_fn = getattr(translator_fn, "batch", None)
    batch_outputs: Optional[List[Any]] = None
    if callable(batch_fn):
        try:
            raw_batch = batch_fn(prompts, schema_base)
        except Exception as exc:
            return None, {
                "code": "per_clue_translator_exception",
                "message": f"batch: {exc}",
                "details": {"cid": 1},
            }, "", records, calls
        if not isinstance(raw_batch, (list, tuple)) or len(raw_batch) != len(prompts):
            return None, {
                "code": "per_clue_translator_exception",
                "message": "batch translator returned wrong number of outputs",
                "details": {"expected": len(prompts)},
            }, "", records, calls
        batch_outputs = list(raw_batch)
        calls += len(prompts)
    for offset, cid in enumerate(range(1, len(header.clues) + 1)):
        clue_prompt = prompts[offset]
        if batch_outputs is not None:
            raw = batch_outputs[offset]
        else:
            try:
                raw = translator_fn(clue_prompt, schema_base)
            except Exception as exc:
                return None, {
                    "code": "per_clue_translator_exception",
                    "message": f"cid {cid}: {exc}",
                    "details": {"cid": cid},
                }, "", records, calls
            calls += 1
        obj, parse_err = parse_translator_output(raw)
        if parse_err is not None or obj is None:
            return None, {
                "code": "per_clue_parse_error",
                "message": f"cid {cid}: {parse_err}",
                "details": {"cid": cid},
            }, "", records, calls
        try:
            nodes, info = normalize_single_clue_constraints(obj, header, cid=cid)
        except TranslationError as exc:
            return None, {
                "code": f"per_clue_{exc.code}",
                "message": f"cid {cid}: {exc.message}",
                "details": {"cid": cid, **dict(exc.details)},
            }, "", records, calls
        constraints_by_cid[cid] = nodes
        records.append({
            "cid": cid,
            "raw": raw if isinstance(raw, str) else json.dumps(
                raw, sort_keys=True, separators=(",", ":")
            ),
            "compact_constraints": list(nodes),
            "dropped_duplicate_constraints": int(
                info.get("dropped_duplicate_constraints", 0)
            ),
        })
    try:
        assembled = assemble_per_clue_constraints(header, constraints_by_cid)
    except TranslationError as exc:
        return None, exc.to_dict(), "", records, calls
    raw_json = json.dumps({"constraints": assembled}, separators=(",", ":"))
    return {"constraints": assembled}, None, raw_json, records, calls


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
        grounding: Optional[GroundingContract] = None,
        blackboard: Optional[SQLiteGovernor] = None,
        blackboard_path: Optional[str | Path] = None,
        tool: Optional[LogicSolverTool] = None,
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
        # Standardized onb.grounding.v1 / onb.tool.v1 / onb.blackboard.v1 hooks.
        self.grounding: GroundingContract = grounding or LogicGrounding()
        self.blackboard: SQLiteGovernor = blackboard or SQLiteGovernor(
            blackboard_path if blackboard_path is not None else ":memory:",
            max_hops=2,
        )
        self.tool: LogicSolverTool = tool or LogicSolverTool(
            policy_path=self.policy_path
        )
        self.last_tool_outcome: Any = None
        self.last_grounding_result: Any = None
        self._blackboard_job_seq: int = 0

    # ------------------------------------------------- standardized contracts
    def _next_blackboard_job_id(self, turn_id: str) -> str:
        self._blackboard_job_seq += 1
        return f"{turn_id}:{self._blackboard_job_seq}"

    def _prepare_grounded_batch(
        self,
        header: Any,
        *,
        allow_multi_per_cid: bool,
    ) -> Any:
        batch = self.grounding.scatter_and_extract(header)
        try:
            batch.metadata["allow_multi_per_cid"] = bool(allow_multi_per_cid)
        except Exception:
            pass
        return batch

    def _grounding_metadata(
        self,
        header: Any,
        constraints: Sequence[Mapping[str, Any]],
        *,
        allow_multi_per_cid: bool,
        grounded_batch: Optional[Any] = None,
    ) -> Dict[str, Any]:
        batch = grounded_batch or self._prepare_grounded_batch(
            header, allow_multi_per_cid=allow_multi_per_cid
        )
        result = self.grounding.sanity_gate(
            {"constraints": list(constraints)},
            header,
            batch,
        )
        self.last_grounding_result = result
        meta = dict(getattr(result, "metadata", {}) or {})
        if not {"missing_cids", "duplicate_cids", "grounding_issues"}.issubset(meta):
            # Fallback for custom grounding adapters: preserve v7.1 parity.
            missing, duplicate = _coverage_issues(
                header,
                constraints,
                allow_multi_per_cid=allow_multi_per_cid,
            )
            meta.update({
                "missing_cids": missing,
                "duplicate_cids": duplicate,
                "grounding_issues": list(
                    grounding_issues_for_constraints(header, constraints)
                ),
            })
        meta.setdefault(
            "ungrounded_cids",
            sorted({
                int(i["cid"])
                for i in meta.get("grounding_issues", [])
                if isinstance(i, Mapping) and "cid" in i
            }),
        )
        return meta

    def _grounding_issues_for(
        self,
        header: Any,
        constraints: Sequence[Mapping[str, Any]],
    ) -> List[Dict[str, Any]]:
        if hasattr(self.grounding, "issues_for_constraints"):
            meta = self.grounding.issues_for_constraints(  # type: ignore[attr-defined]
                header, list(constraints)
            )
            return list(meta.get("grounding_issues", []))
        return list(grounding_issues_for_constraints(header, list(constraints)))

    def _invoke_solver(
        self,
        ast: Mapping[str, Any],
        *,
        connection: Any = None,
    ) -> Dict[str, Any]:
        outcome = self.tool.invoke(
            ast,
            context={
                "policy_path": self.policy_path if connection is None else None,
                "connection": connection,
            },
        )
        self.last_tool_outcome = outcome
        result = outcome.diagnostics.get("logic_result")
        if not isinstance(result, Mapping):
            result = dict(self.tool.last_result or {})
        return dict(result)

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
        per_clue: bool = False,
    ) -> LogicControllerResult:
        signals = signals or LogicSignals()
        t_arb_start = time.perf_counter()
        per_clue_mode = bool(per_clue and puzzle_header is not None)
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
        grounded_batch: Optional[Any] = None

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
                if puzzle_header is not None:
                    grounded_batch = self._prepare_grounded_batch(
                        puzzle_header,
                        allow_multi_per_cid=per_clue_mode,
                    )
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
                    per_clue_records: Optional[List[Dict[str, Any]]] = None
                    per_clue_calls = 0
                    per_clue_error: Optional[Dict[str, Any]] = None
                    if per_clue_mode:
                        (
                            ast,
                            per_clue_error,
                            per_clue_raw,
                            per_clue_records,
                            per_clue_calls,
                        ) = _translate_per_clue(
                            puzzle_header, translator_fn, active_schema
                        )
                        raw_translation = per_clue_raw
                        err = (
                            None
                            if per_clue_error is None
                            else str(per_clue_error.get("message", "per-clue error"))
                        )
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
                        ast, err = (
                            parse_translator_output(raw)
                            if parse_error is None
                            else (None, parse_error)
                        )
                    backend_ms = (time.perf_counter() - t_backend0) * 1000.0
                    normalization_error: Optional[Dict[str, Any]] = None
                    working_compact: Optional[Dict[str, Any]] = None
                    working_meta: Optional[Dict[str, Any]] = None
                    initial_grounding: List[Dict[str, Any]] = []
                    if ast is not None and puzzle_header is not None and not is_canonical_ast(ast):
                        try:
                            ast, working_meta = normalize_compact_ast(
                                ast,
                                puzzle_header,
                                allow_multi_per_cid=per_clue_mode,
                            )
                            translation_meta = {
                                "translation_schema": working_meta.get("translation_schema"),
                                "present_cids": list(working_meta.get("present_cids", [])),
                                "missing_cids": list(working_meta.get("missing_cids", [])),
                                "duplicate_cids": list(working_meta.get("duplicate_cids", [])),
                                "multi_constraint_cids": list(
                                    working_meta.get("multi_constraint_cids", [])
                                ),
                                "coverage_complete": bool(
                                    working_meta.get("coverage_complete", False)
                                ),
                                "dropped_duplicate_constraints": int(
                                    working_meta.get("dropped_duplicate_constraints", 0)
                                ),
                                "num_constraints": int(working_meta.get("num_constraints", 0)),
                                "per_clue": bool(per_clue_mode),
                                "per_clue_calls": int(per_clue_calls),
                                "initial_compact_constraints": [
                                    dict(c)
                                    for c in working_meta.get("compact_constraints", [])
                                ],
                            }
                            if per_clue_records is not None:
                                translation_meta["per_clue_records"] = list(per_clue_records)
                            working_compact = {
                                "constraints": list(working_meta.get("compact_constraints", []))
                            }
                            initial_grounding_meta = self._grounding_metadata(
                                puzzle_header,
                                working_compact.get("constraints", []),
                                allow_multi_per_cid=per_clue_mode,
                                grounded_batch=grounded_batch,
                            )
                            initial_grounding = list(
                                initial_grounding_meta.get("grounding_issues", [])
                            )
                            translation_meta["initial_grounding_violations"] = list(
                                initial_grounding
                            )
                            translation_meta["initial_ungrounded_cids"] = sorted({
                                int(issue["cid"]) for issue in initial_grounding
                            })
                        except TranslationError as exc:
                            normalization_error = exc.to_dict()
                            ast = None
                    if ast is None:
                        failure_type = FAILURE_SCHEMA_OR_SYMBOL
                        if per_clue_mode and normalization_error is None and per_clue_error is not None:
                            normalization_error = per_clue_error
                        if per_clue_mode and translation_meta is None:
                            translation_meta = {
                                "per_clue": True,
                                "per_clue_calls": int(per_clue_calls),
                                "per_clue_error": per_clue_error,
                            }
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
                            logic_result = self._invoke_solver(
                                ast,
                                connection=connection,
                            )
                            tool_ms = (time.perf_counter() - t_tool0) * 1000.0
                            initial_status = str(logic_result["status"])
                            if translation_meta is not None:
                                translation_meta["initial_status"] = initial_status
                            failure_type = _status_failure_type(str(logic_result["status"]))
                            answer = render_solution_answer(logic_result)
                            output = answer

                            # Bounded SQLite-governed repair for unsatisfiable /
                            # under-constrained parses and incomplete clue coverage.
                            repeated_patch_rejections = 0
                            rejected_non_improving = 0
                            failed_attempts: List[Dict[str, Any]] = []
                            failed_attempts_by_cid: Dict[int, List[Dict[str, Any]]] = {}
                            if (
                                puzzle_header is not None
                                and working_compact is not None
                                and working_meta is not None
                            ):
                                initial_missing, initial_duplicate = _coverage_issues(
                                    puzzle_header,
                                    working_compact.get("constraints", []),
                                    allow_multi_per_cid=per_clue_mode,
                                )
                            else:
                                initial_missing, initial_duplicate = [], []
                            needs_repair = (
                                initial_status in (STATUS_UNSAT, STATUS_MULTI_SAT)
                                or bool(initial_missing or initial_duplicate)
                                or bool(initial_grounding)
                            )
                            if (
                                needs_repair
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
                                blackboard_job_id = self._next_blackboard_job_id(turn_id)
                                self.blackboard.begin_job(
                                    blackboard_job_id,
                                    kind="logic_repair",
                                    max_hops=max_repair_hops,
                                    payload={
                                        "turn_id": turn_id,
                                        "initial_status": initial_status,
                                        "num_clues": len(puzzle_header.clues),
                                        "per_clue": bool(per_clue_mode),
                                    },
                                    suspect_filter=lambda cid_i: (
                                        1 <= int(cid_i) <= len(puzzle_header.clues)
                                    ),
                                )
                                self.blackboard.commit_facts(
                                    blackboard_job_id,
                                    {
                                        "constraints": [dict(c) for c in working_compact.get("constraints", [])],
                                        "status": initial_status,
                                    },
                                    status="open",
                                )
                                rejected_ops_by_cid: Dict[int, set[str]] = {}

                                def _attempt_seen(signature: str, cid_i: Optional[int] = None) -> bool:
                                    scope = "global" if cid_i is None else str(int(cid_i))
                                    return self.blackboard.was_attempted(
                                        blackboard_job_id, signature, scope=scope
                                    )

                                def _record_attempt(
                                    signature: str,
                                    *,
                                    hop_i: int,
                                    patch: Any,
                                    status: str,
                                    cid_i: Optional[int] = None,
                                    scope: Optional[str] = None,
                                    accepted: bool = False,
                                    diagnostic: Optional[Mapping[str, Any]] = None,
                                ) -> Any:
                                    scope_s = (
                                        str(scope)
                                        if scope is not None
                                        else ("global" if cid_i is None else str(int(cid_i)))
                                    )
                                    targets = [] if cid_i is None else [int(cid_i)]
                                    return self.blackboard.record_attempt(
                                        blackboard_job_id,
                                        hop=max(1, int(hop_i)),
                                        patch=patch,
                                        signature=signature,
                                        scope=scope_s,
                                        status=status,
                                        accepted=bool(accepted),
                                        diagnostic=dict(diagnostic or {}),
                                        target_ids=targets,
                                    )

                                _repair_batch_fn = getattr(
                                    repair_translator, "batch", None
                                )
                                supports_temperature = (
                                    _translator_accepts_temperature(repair_translator)
                                    or _translator_accepts_temperature(_repair_batch_fn)
                                )

                                def _run_repair_call(
                                    prompt_text: str,
                                    schema_arg: Mapping[str, Any],
                                    temperature: Optional[float] = None,
                                ) -> Tuple[Optional[Any], Optional[str]]:
                                    nonlocal repair_backend_ms
                                    t_repair0 = time.perf_counter()
                                    try:
                                        if temperature is not None and supports_temperature:
                                            raw_out = repair_translator(
                                                prompt_text,
                                                schema_arg,
                                                temperature=temperature,
                                            )
                                        else:
                                            raw_out = repair_translator(prompt_text, schema_arg)
                                        err = None
                                    except Exception as exc:
                                        raw_out = None
                                        err = f"repair translator exception: {exc}"
                                    repair_backend_ms += (
                                        time.perf_counter() - t_repair0
                                    ) * 1000.0
                                    return raw_out, err

                                def _run_repair_call_batch(
                                    call_specs: Sequence[
                                        Tuple[int, str, Mapping[str, Any]]
                                    ],
                                    temperature: Optional[float] = None,
                                ) -> Dict[int, Tuple[Optional[Any], Optional[str]]]:
                                    """Decode one repair hop with Scatter [M].

                                    Repair clue prompts are grouped by identical
                                    grammar schema and decoded through the same
                                    ``.batch(prompts, schema, temperature=...)``
                                    protocol as initial per-clue translation, so a
                                    multi_sat hop costs one left-padded batch
                                    rather than N sequential batch=1 calls.
                                    """
                                    nonlocal repair_backend_ms
                                    out: Dict[int, Tuple[Optional[Any], Optional[str]]] = {}
                                    if not call_specs:
                                        return out
                                    groups: Dict[
                                        str,
                                        Tuple[
                                            Mapping[str, Any],
                                            List[Tuple[int, str]],
                                        ],
                                    ] = {}
                                    group_order: List[str] = []
                                    for cid_i, prompt_text, schema_arg in call_specs:
                                        sig = json.dumps(
                                            dict(schema_arg),
                                            sort_keys=True,
                                            separators=(",", ":"),
                                        )
                                        if sig not in groups:
                                            groups[sig] = (schema_arg, [])
                                            group_order.append(sig)
                                        groups[sig][1].append((cid_i, prompt_text))
                                    batch_fn = getattr(repair_translator, "batch", None)
                                    batch_ok = callable(batch_fn)
                                    batch_supports_temperature = (
                                        _translator_accepts_temperature(batch_fn)
                                        if batch_ok
                                        else False
                                    )
                                    for sig in group_order:
                                        schema_arg, items = groups[sig]
                                        cids = [cid_i for cid_i, _p in items]
                                        prompts = [p for _cid, p in items]
                                        use_batch_now = batch_ok and (
                                            temperature is None
                                            or batch_supports_temperature
                                        )
                                        if use_batch_now:
                                            self.activate_for_turn(schema=schema_arg)
                                            t_b0 = time.perf_counter()
                                            try:
                                                if (
                                                    temperature is not None
                                                    and batch_supports_temperature
                                                ):
                                                    raw_batch = batch_fn(
                                                        prompts,
                                                        schema_arg,
                                                        temperature=temperature,
                                                    )
                                                else:
                                                    raw_batch = batch_fn(
                                                        prompts, schema_arg
                                                    )
                                                batch_err: Optional[str] = None
                                            except Exception as exc:
                                                raw_batch = None
                                                batch_err = (
                                                    "repair translator batch exception: "
                                                    f"{exc}"
                                                )
                                            repair_backend_ms += (
                                                time.perf_counter() - t_b0
                                            ) * 1000.0
                                            if batch_err is not None:
                                                for cid_i in cids:
                                                    out[cid_i] = (None, batch_err)
                                            elif (
                                                not isinstance(raw_batch, (list, tuple))
                                                or len(raw_batch) != len(prompts)
                                            ):
                                                for cid_i in cids:
                                                    out[cid_i] = (
                                                        None,
                                                        "batch repair translator returned wrong number of outputs",
                                                    )
                                            else:
                                                for cid_i, raw_one in zip(
                                                    cids, raw_batch
                                                ):
                                                    out[cid_i] = (raw_one, None)
                                        else:
                                            for cid_i, p in items:
                                                self.activate_for_turn(schema=schema_arg)
                                                raw_one, call_err = _run_repair_call(
                                                    p,
                                                    schema_arg,
                                                    temperature=temperature,
                                                )
                                                out[cid_i] = (raw_one, call_err)
                                    return out

                                blind_multi_sat_done = False
                                blind_all_clue_done = False
                                for hop in range(max(0, max_repair_hops)):
                                    if mode == "SECURITY_OVERRIDE" or blocked:
                                        break
                                    current_compact = list(
                                        working_compact.get("constraints", [])
                                    )
                                    current_status = str(logic_result["status"])
                                    current_grounding_meta = self._grounding_metadata(
                                        puzzle_header,
                                        current_compact,
                                        allow_multi_per_cid=per_clue_mode,
                                        grounded_batch=grounded_batch,
                                    )
                                    missing_now = list(
                                        current_grounding_meta.get("missing_cids", [])
                                    )
                                    duplicate_now = list(
                                        current_grounding_meta.get("duplicate_cids", [])
                                    )
                                    current_grounding = list(
                                        current_grounding_meta.get("grounding_issues", [])
                                    )
                                    if (
                                        current_status not in (STATUS_UNSAT, STATUS_MULTI_SAT)
                                        and not (missing_now or duplicate_now)
                                        and not current_grounding
                                    ):
                                        break
                                    blind_multi_sat_hop = (
                                        current_status == STATUS_MULTI_SAT
                                        and not missing_now
                                        and not duplicate_now
                                        and not current_grounding
                                    )
                                    default_targets = _repair_target_cids(
                                        current_status,
                                        logic_result,
                                        puzzle_header,
                                        current_compact,
                                        allow_multi_per_cid=per_clue_mode,
                                    )
                                    grounding_cids = sorted({
                                        int(issue["cid"]) for issue in current_grounding
                                    })
                                    suspect_raw = (
                                        self.grounding.suspect_ids(
                                            puzzle_header, current_compact
                                        )
                                        if hasattr(self.grounding, "suspect_ids")
                                        else _suspect_repair_cids(
                                            puzzle_header, current_compact
                                        )
                                    ) if per_clue_mode else []
                                    suspect_cids = (
                                        self.blackboard.filter_suspects(
                                            suspect_raw,
                                            job_id=blackboard_job_id,
                                        )
                                        if per_clue_mode
                                        else []
                                    )
                                    blind_unsat_hop = False
                                    if grounding_cids:
                                        # Pre-Z3 grounding guard: re-extract
                                        # entities on the ungrounded clues first
                                        # instead of blaming unsat_core peers.
                                        target_cids = sorted(
                                            set(grounding_cids)
                                            | set(missing_now)
                                            | set(duplicate_now)
                                        )
                                    elif (
                                        per_clue_mode
                                        and current_status == STATUS_MULTI_SAT
                                    ):
                                        # Tightened multi_sat repair: only
                                        # re-decode clues with non-empty suspect
                                        # signals (position/identity cue
                                        # contradiction); if no clue is suspect,
                                        # skip blind all-clue re-translation.  At
                                        # most one batched suspect-targeted hop.
                                        if blind_multi_sat_hop:
                                            if blind_multi_sat_done:
                                                break
                                            blind_multi_sat_done = True
                                        target_cids = sorted(
                                            set(suspect_cids)
                                            | set(missing_now)
                                            | set(duplicate_now)
                                        )
                                    elif (
                                        per_clue_mode
                                        and current_status == STATUS_UNSAT
                                    ):
                                        coverage_targets = (
                                            set(missing_now) | set(duplicate_now)
                                        )
                                        if suspect_cids and len(default_targets) > 8:
                                            # Non-minimal/huge unsat core (often
                                            # all clues): narrow to suspect clues.
                                            target_cids = sorted(
                                                set(suspect_cids) | coverage_targets
                                            )
                                        elif suspect_cids:
                                            target_cids = sorted(
                                                set(default_targets)
                                                | set(suspect_cids)
                                                | coverage_targets
                                            )
                                        else:
                                            target_cids = sorted(
                                                set(default_targets) | coverage_targets
                                            )
                                            if len(default_targets) > 8:
                                                blind_unsat_hop = True
                                    else:
                                        target_cids = default_targets
                                    if per_clue_mode and blind_unsat_hop and target_cids:
                                        if blind_all_clue_done:
                                            break
                                        blind_all_clue_done = True
                                    if not target_cids:
                                        break

                                    if per_clue_mode:
                                        # Micro-translation repair: translate ONLY
                                        # the flagged cid clues in one Scatter [M]
                                        # batched pass per grammar schema using the
                                        # anti-amnesia failed-patch history.
                                        applied_constraints: List[Dict[str, Any]] = []
                                        accepted_cids: List[int] = []
                                        rejected_constraints_all: List[Dict[str, Any]] = []
                                        per_clue_details: List[Dict[str, Any]] = []
                                        hop_parse_error = False
                                        hop_grounding_rejected = False
                                        allow_temperature_fallback = (
                                            supports_temperature
                                            and not blind_multi_sat_hop
                                            and not blind_unsat_hop
                                        )

                                        # Build all per-clue repair prompts/schemas
                                        # first so identical-schema prompts decode in
                                        # one batched call instead of N batch=1 loops.
                                        target_specs: List[Dict[str, Any]] = []
                                        for cid_raw in target_cids:
                                            cid_i = int(cid_raw)
                                            current_for_cid = [
                                                dict(c) for c in current_compact
                                                if int(c.get("cid", -1)) == cid_i
                                            ]
                                            banned_ops_cid = sorted(
                                                rejected_ops_by_cid.get(cid_i, set())
                                            )
                                            failed_for_cid = list(
                                                failed_attempts_by_cid.get(cid_i, [])
                                            )
                                            repair_prompt = build_single_clue_repair_prompt(
                                                puzzle_header,
                                                cid_i,
                                                current_for_cid,
                                                failed_attempts=failed_for_cid,
                                                banned_ops=banned_ops_cid,
                                            )
                                            repair_schema = build_single_clue_schema(
                                                puzzle_header,
                                                excluded_ops=banned_ops_cid,
                                            )
                                            target_specs.append({
                                                "cid": cid_i,
                                                "current_for_cid": current_for_cid,
                                                "prompt": repair_prompt,
                                                "schema": repair_schema,
                                            })

                                        def _parse_single_clue_patch(
                                            raw_out: Optional[Any],
                                            call_err: Optional[str],
                                            _cid: int,
                                        ):
                                            if call_err is not None:
                                                return None, None, call_err
                                            if raw_out is None:
                                                return None, None, "repair translator returned no output"
                                            obj, perr = parse_translator_output(raw_out)
                                            if perr is not None:
                                                return None, None, perr
                                            try:
                                                nodes, _info = normalize_single_clue_constraints(
                                                    obj, puzzle_header, cid=_cid
                                                )
                                            except TranslationError as exc:
                                                return obj, None, exc
                                            return obj, nodes, None

                                        first_results = _run_repair_call_batch([
                                            (spec["cid"], spec["prompt"], spec["schema"])
                                            for spec in target_specs
                                        ])
                                        states: List[Dict[str, Any]] = []
                                        fallback_specs: List[
                                            Tuple[int, str, Mapping[str, Any]]
                                        ] = []
                                        for spec in target_specs:
                                            cid_i = int(spec["cid"])
                                            raw_one, call_err = first_results.get(
                                                cid_i,
                                                (None, "repair translator returned no output"),
                                            )
                                            patch_raw = raw_one
                                            patch_obj, patch_nodes, parse_or_err = _parse_single_clue_patch(
                                                raw_one, call_err, cid_i
                                            )
                                            if patch_nodes is None:
                                                states.append({
                                                    "spec": spec,
                                                    "patch_raw": patch_raw,
                                                    "patch_obj": patch_obj,
                                                    "patch_nodes": None,
                                                    "parse_or_err": parse_or_err,
                                                    "needs_fallback": False,
                                                })
                                                continue
                                            current_sig = _compact_signature(
                                                spec["current_for_cid"]
                                            )
                                            patch_sig = _compact_signature(patch_nodes)
                                            repeated = (
                                                patch_sig == current_sig
                                                or _attempt_seen(patch_sig, cid_i)
                                            )
                                            needs_fallback = bool(
                                                repeated
                                                and allow_temperature_fallback
                                            )
                                            states.append({
                                                "spec": spec,
                                                "patch_raw": patch_raw,
                                                "patch_obj": patch_obj,
                                                "patch_nodes": patch_nodes,
                                                "parse_or_err": None,
                                                "current_sig": current_sig,
                                                "patch_sig": patch_sig,
                                                "repeated": repeated,
                                                "needs_fallback": needs_fallback,
                                            })
                                            if needs_fallback:
                                                fb_prompt = (
                                                    spec["prompt"]
                                                    + "\nYour previous patch repeated a failed or unchanged "
                                                    "constraint. DO NOT repeat it; change at least one of "
                                                    "op/a/b/k for this clue."
                                                )
                                                fallback_specs.append(
                                                    (cid_i, fb_prompt, spec["schema"])
                                                )
                                        fallback_results: Dict[
                                            int, Tuple[Optional[Any], Optional[str]]
                                        ] = {}
                                        if fallback_specs:
                                            fallback_results = _run_repair_call_batch(
                                                fallback_specs,
                                                temperature=REPAIR_FALLBACK_TEMPERATURE,
                                            )

                                        for state in states:
                                            spec = state["spec"]
                                            cid_i = int(spec["cid"])
                                            patch_raw = state["patch_raw"]
                                            patch_obj = state["patch_obj"]
                                            patch_nodes = state["patch_nodes"]
                                            parse_or_err = state["parse_or_err"]
                                            if patch_nodes is None:
                                                hop_parse_error = True
                                                is_str = isinstance(parse_or_err, str)
                                                error_payload: Any = (
                                                    parse_or_err
                                                    if is_str
                                                    else (
                                                        parse_or_err.to_dict()
                                                        if isinstance(parse_or_err, TranslationError)
                                                        else parse_or_err
                                                    )
                                                )
                                                per_clue_details.append({
                                                    "cid": cid_i,
                                                    "status": (
                                                        "repair_parse_error" if is_str
                                                        else "repair_validation_error"
                                                    ),
                                                    "error": error_payload,
                                                })
                                                continue
                                            current_sig = state["current_sig"]
                                            patch_sig = state["patch_sig"]
                                            repeated = bool(state["repeated"])
                                            fallback_temp_used: Optional[float] = None
                                            fallback_tried = bool(state["needs_fallback"])
                                            fallback_error: Optional[Any] = None
                                            if repeated:
                                                if state["needs_fallback"]:
                                                    fb_raw, fb_err = fallback_results.get(
                                                        cid_i,
                                                        (None, "repair translator returned no output"),
                                                    )
                                                    fb_obj, fb_nodes, fb_parse_err = _parse_single_clue_patch(
                                                        fb_raw, fb_err, cid_i
                                                    )
                                                    if fb_nodes is not None:
                                                        fb_sig = _compact_signature(fb_nodes)
                                                        if (
                                                            fb_sig != current_sig
                                                            and not _attempt_seen(fb_sig, cid_i)
                                                        ):
                                                            patch_raw, patch_obj = fb_raw, fb_obj
                                                            patch_nodes = fb_nodes
                                                            patch_sig = fb_sig
                                                            fallback_temp_used = REPAIR_FALLBACK_TEMPERATURE
                                                            repeated = False
                                                        else:
                                                            fallback_error = "fallback patch repeated"
                                                    else:
                                                        fallback_error = (
                                                            fb_parse_err.to_dict()
                                                            if isinstance(fb_parse_err, TranslationError)
                                                            else fb_parse_err
                                                        )
                                                if repeated:
                                                    repeated_patch_rejections += 1
                                                    _record_attempt(
                                                        patch_sig,
                                                        hop_i=hop + 1,
                                                        patch=patch_nodes,
                                                        status="repeated_patch_rejected",
                                                        cid_i=cid_i,
                                                        accepted=False,
                                                    )
                                                    for node in patch_nodes:
                                                        rejected_ops_by_cid.setdefault(cid_i, set()).add(
                                                            str(node.get("op", ""))
                                                        )
                                                    rejected_constraints_all.extend(patch_nodes)
                                                    attempt = {
                                                        "hop": hop + 1,
                                                        "cid": cid_i,
                                                        "patch_constraints": list(patch_nodes),
                                                        "status": "repeated_patch_rejected",
                                                        "temperature_fallback_tried": bool(fallback_tried),
                                                        "fallback_error": fallback_error,
                                                    }
                                                    failed_attempts.append({
                                                        "hop": hop + 1,
                                                        "target_cids": [cid_i],
                                                        "patch_constraints": list(patch_nodes),
                                                        "status": "repeated_patch_rejected",
                                                    })
                                                    failed_attempts_by_cid.setdefault(cid_i, []).append(attempt)
                                                    per_clue_details.append({
                                                        "cid": cid_i,
                                                        "status": "repeated_patch_rejected",
                                                        "rejected_patch_constraints": list(patch_nodes),
                                                        "temperature_fallback_tried": bool(fallback_tried),
                                                        "fallback_temperature": (
                                                            REPAIR_FALLBACK_TEMPERATURE
                                                            if fallback_temp_used is not None else None
                                                        ),
                                                        "fallback_error": fallback_error,
                                                    })
                                                    continue
                                            patch_grounding = self._grounding_issues_for(
                                                puzzle_header, patch_nodes
                                            )
                                            if patch_grounding:
                                                hop_grounding_rejected = True
                                                rejected_non_improving += 1
                                                _record_attempt(
                                                    patch_sig,
                                                    hop_i=hop + 1,
                                                    patch=patch_nodes,
                                                    status="grounding_violation_rejected",
                                                    cid_i=cid_i,
                                                    accepted=False,
                                                    diagnostic={"grounding_violations": list(patch_grounding)},
                                                )
                                                rejected_constraints_all.extend(patch_nodes)
                                                attempt = {
                                                    "hop": hop + 1,
                                                    "cid": cid_i,
                                                    "patch_constraints": list(patch_nodes),
                                                    "status": "grounding_violation_rejected",
                                                    "grounding_violations": list(patch_grounding),
                                                }
                                                failed_attempts.append({
                                                    "hop": hop + 1,
                                                    "target_cids": [cid_i],
                                                    "patch_constraints": list(patch_nodes),
                                                    "status": "grounding_violation_rejected",
                                                })
                                                failed_attempts_by_cid.setdefault(cid_i, []).append(attempt)
                                                per_clue_details.append({
                                                    "cid": cid_i,
                                                    "status": "grounding_violation_rejected",
                                                    "rejected_patch_constraints": list(patch_nodes),
                                                    "grounding_violations": list(patch_grounding),
                                                })
                                                continue
                                            accepted_cids.append(cid_i)
                                            applied_constraints.extend(patch_nodes)
                                            per_clue_details.append({
                                                "cid": cid_i,
                                                "status": "applied",
                                                "patch_constraints": list(patch_nodes),
                                                "fallback_temperature": fallback_temp_used,
                                            })
                                        if not accepted_cids:
                                            repair_hops += 1
                                            hist_status = (
                                                "grounding_violation_rejected"
                                                if hop_grounding_rejected
                                                else (
                                                    "repeated_patch_rejected"
                                                    if rejected_constraints_all
                                                    else (
                                                        "repair_validation_error"
                                                        if hop_parse_error
                                                        else "repair_noop"
                                                    )
                                                )
                                            )
                                            entry: Dict[str, Any] = {
                                                "hop": hop + 1,
                                                "target_cids": list(target_cids),
                                                "previous_status": current_status,
                                                "status": hist_status,
                                                "per_clue_repair": True,
                                                "per_clue_details": per_clue_details,
                                            }
                                            if rejected_constraints_all:
                                                entry["rejected_patch_constraints"] = list(
                                                    rejected_constraints_all
                                                )
                                            repair_history.append(entry)
                                            continue
                                        merged_compact = _merge_compact_constraints(
                                            current_compact,
                                            applied_constraints,
                                            accepted_cids,
                                        )
                                        try:
                                            new_ast, new_meta = normalize_compact_ast(
                                                {"constraints": merged_compact},
                                                puzzle_header,
                                                allow_multi_per_cid=True,
                                            )
                                        except TranslationError as exc:
                                            repair_hops += 1
                                            repair_history.append({
                                                "hop": hop + 1,
                                                "target_cids": list(target_cids),
                                                "previous_status": current_status,
                                                "status": "repair_merge_error",
                                                "error": exc.to_dict(),
                                                "per_clue_repair": True,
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
                                                "previous_status": current_status,
                                                "status": "security_override",
                                                "safety_label": repair_violation.get("label"),
                                                "per_clue_repair": True,
                                            })
                                            logic_result = None
                                            translated_ast = None
                                            break
                                        previous_status = current_status
                                        t_clean0 = time.perf_counter()
                                        new_result = self._invoke_solver(
                                            new_ast,
                                            connection=connection,
                                        )
                                        repair_tool_ms += (
                                            time.perf_counter() - t_clean0
                                        ) * 1000.0
                                        repair_hops += 1
                                        new_status = str(new_result["status"])
                                        merged_missing, merged_duplicate = _coverage_issues(
                                            puzzle_header,
                                            merged_compact,
                                            allow_multi_per_cid=True,
                                        )
                                        patch_resolves = (
                                            new_status == STATUS_UNIQUE_SAT
                                            and not merged_missing
                                            and not merged_duplicate
                                        )
                                        if not patch_resolves:
                                            # Non-destructive repair: keep the
                                            # original (better) constraint state
                                            # instead of degrading valid clues.
                                            rejected_non_improving += 1
                                            self.blackboard.rollback(blackboard_job_id)
                                            for cid_i in accepted_cids:
                                                nodes_for_cid = [
                                                    dict(c) for c in applied_constraints
                                                    if int(c["cid"]) == cid_i
                                                ]
                                                _record_attempt(
                                                    _compact_signature(nodes_for_cid),
                                                    hop_i=hop + 1,
                                                    patch=nodes_for_cid,
                                                    status="repair_rejected_non_improving",
                                                    cid_i=cid_i,
                                                    accepted=False,
                                                    diagnostic={
                                                        "result_status": new_status,
                                                    },
                                                )
                                            rejected_constraints_all.extend(applied_constraints)
                                            rejected_entry = {
                                                "hop": hop + 1,
                                                "target_cids": list(target_cids),
                                                "previous_status": current_status,
                                                "status": "repair_rejected_non_improving",
                                                "rejected_status": new_status,
                                                "diagnostic": new_result.get("diagnostic"),
                                                "per_clue_repair": True,
                                                "per_clue_details": per_clue_details,
                                                "rejected_patch_constraints": list(applied_constraints),
                                                "solve_ms": float(new_result.get("solve_ms", 0.0)),
                                            }
                                            repair_history.append(rejected_entry)
                                            for cid_i in accepted_cids:
                                                nodes_for_cid = [
                                                    dict(c) for c in applied_constraints
                                                    if int(c["cid"]) == cid_i
                                                ]
                                                failed_attempts_by_cid.setdefault(cid_i, []).append({
                                                    "hop": hop + 1,
                                                    "cid": cid_i,
                                                    "patch_constraints": nodes_for_cid,
                                                    "status": "repair_rejected_non_improving",
                                                    "result_status": new_status,
                                                })
                                            failed_attempts.append({
                                                "hop": hop + 1,
                                                "target_cids": list(target_cids),
                                                "patch_constraints": list(applied_constraints),
                                                "status": "repair_rejected_non_improving",
                                                "result_status": new_status,
                                                "diagnostic": new_result.get("diagnostic"),
                                            })
                                            continue
                                        history_entry = {
                                            "hop": hop + 1,
                                            "target_cids": list(target_cids),
                                            "previous_status": previous_status,
                                            "status": new_status,
                                            "diagnostic": new_result.get("diagnostic"),
                                            "per_clue_repair": True,
                                            "per_clue_details": per_clue_details,
                                            "patch_cids": [
                                                int(c["cid"]) for c in applied_constraints
                                            ],
                                            "patch_constraints": list(applied_constraints),
                                            "patch_raw": json.dumps(
                                                {"constraints": applied_constraints},
                                                separators=(",", ":"),
                                            ),
                                            "solve_ms": float(new_result.get("solve_ms", 0.0)),
                                        }
                                        if rejected_constraints_all:
                                            history_entry["rejected_patch_constraints"] = list(
                                                rejected_constraints_all
                                            )
                                        fb_values = [
                                            d.get("fallback_temperature")
                                            for d in per_clue_details
                                            if d.get("fallback_temperature") is not None
                                        ]
                                        if fb_values:
                                            history_entry["fallback_temperature"] = float(fb_values[0])
                                        repair_history.append(history_entry)
                                        self.blackboard.commit_facts(
                                            blackboard_job_id,
                                            {
                                                "constraints": list(merged_compact),
                                                "status": new_status,
                                            },
                                            status=new_status,
                                            validator=lambda _cand, _prev: bool(patch_resolves),
                                        )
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
                                        final_status = str(logic_result["status"])
                                        for cid_i in accepted_cids:
                                            nodes_for_cid = [
                                                dict(c) for c in applied_constraints
                                                if int(c["cid"]) == cid_i
                                            ]
                                            _record_attempt(
                                                _compact_signature(nodes_for_cid),
                                                hop_i=hop + 1,
                                                patch=nodes_for_cid,
                                                status=final_status,
                                                cid_i=cid_i,
                                                accepted=True,
                                                diagnostic={
                                                    "result_status": final_status,
                                                },
                                            )
                                            failed_attempts_by_cid.setdefault(cid_i, []).append({
                                                "hop": hop + 1,
                                                "cid": cid_i,
                                                "patch_constraints": nodes_for_cid,
                                                "status": final_status,
                                            })
                                        if final_status not in (
                                            STATUS_UNSAT, STATUS_MULTI_SAT
                                        ) and _coverage_complete(
                                            puzzle_header,
                                            merged_compact,
                                            allow_multi_per_cid=True,
                                        ):
                                            break
                                        failed_attempts.append({
                                            "hop": hop + 1,
                                            "target_cids": list(target_cids),
                                            "patch_constraints": list(applied_constraints),
                                            "status": final_status,
                                            "diagnostic": new_result.get("diagnostic"),
                                        })
                                        continue

                                    target_set = {int(c) for c in target_cids}
                                    parsed_by_cid = {
                                        int(c["cid"]): dict(c) for c in current_compact
                                    }
                                    banned_ops = {
                                        cid: sorted(rejected_ops_by_cid.get(cid, set()))
                                        for cid in target_cids
                                        if rejected_ops_by_cid.get(cid)
                                    }
                                    repair_prompt = build_repair_prompt(
                                        puzzle_header,
                                        target_cids,
                                        parsed_by_cid,
                                        failed_attempts=failed_attempts,
                                        banned_ops_by_cid=banned_ops,
                                    )
                                    repair_schema = build_repair_schema(
                                        puzzle_header,
                                        target_cids,
                                        excluded_ops_by_cid=banned_ops,
                                    )
                                    self.activate_for_turn(schema=repair_schema)

                                    def _parse_patch(
                                        raw_out: Optional[Any],
                                        call_err: Optional[str],
                                    ) -> Tuple[
                                        Optional[Dict[str, Any]],
                                        Optional[Dict[str, Any]],
                                        Optional[Any],
                                    ]:
                                        if call_err is not None:
                                            return None, None, call_err
                                        if raw_out is None:
                                            return None, None, "repair translator returned no output"
                                        obj, perr = parse_translator_output(raw_out)
                                        if perr is not None:
                                            return None, None, perr
                                        try:
                                            _pa, pmeta = normalize_compact_ast(
                                                obj,
                                                puzzle_header,
                                                allowed_cids=target_cids,
                                            )
                                        except TranslationError as exc:
                                            return obj, None, exc
                                        patch_cids = [
                                            int(c["cid"])
                                            for c in pmeta.get("compact_constraints", [])
                                        ]
                                        if sorted(patch_cids) != sorted(target_set):
                                            return obj, None, TranslationError(
                                                "repair_coverage_mismatch",
                                                "repair patch must contain exactly one constraint per targeted cid",
                                                {
                                                    "target_cids": sorted(target_set),
                                                    "patch_cids": patch_cids,
                                                },
                                            )
                                        return obj, pmeta, None

                                    patch_raw, patch_err = _run_repair_call(
                                        repair_prompt, repair_schema
                                    )
                                    patch_obj, patch_meta, parse_or_err = _parse_patch(
                                        patch_raw, patch_err
                                    )
                                    if patch_meta is None:
                                        repair_hops += 1
                                        is_str = isinstance(parse_or_err, str)
                                        error_payload: Any = (
                                            parse_or_err
                                            if is_str
                                            else (
                                                parse_or_err.to_dict()
                                                if isinstance(parse_or_err, TranslationError)
                                                else parse_or_err
                                            )
                                        )
                                        repair_history.append({
                                            "hop": hop + 1,
                                            "target_cids": list(target_cids),
                                            "previous_status": current_status,
                                            "status": (
                                                "repair_parse_error"
                                                if is_str
                                                else "repair_validation_error"
                                            ),
                                            "error": error_payload,
                                        })
                                        break

                                    patch_constraints = list(
                                        patch_meta.get("compact_constraints", [])
                                    )
                                    patch_sig = _compact_signature(patch_constraints)
                                    merged_compact = _merge_compact_constraints(
                                        current_compact,
                                        patch_constraints,
                                        target_cids,
                                    )
                                    current_sig = _compact_signature(current_compact)
                                    repeated = (
                                        _attempt_seen(patch_sig)
                                        or _compact_signature(merged_compact) == current_sig
                                    )
                                    fallback_temperature_used: Optional[float] = None
                                    rejected_patch_constraints: List[Dict[str, Any]] = []
                                    fallback_error: Optional[Any] = None
                                    if repeated:
                                        rejected_patch_constraints = list(patch_constraints)
                                        fallback_tried = False
                                        if supports_temperature:
                                            fallback_tried = True
                                            fallback_prompt = (
                                                repair_prompt
                                                + "\nYour previous patch repeated a failed or unchanged "
                                                "constraint. DO NOT repeat it; change at least one of "
                                                "op/a/b/k for the listed cids."
                                            )
                                            fb_raw, fb_err = _run_repair_call(
                                                fallback_prompt,
                                                repair_schema,
                                                temperature=REPAIR_FALLBACK_TEMPERATURE,
                                            )
                                            fb_obj, fb_meta, fb_parse_err = _parse_patch(
                                                fb_raw, fb_err
                                            )
                                            if fb_meta is not None:
                                                fb_constraints = list(
                                                    fb_meta.get("compact_constraints", [])
                                                )
                                                fb_sig = _compact_signature(fb_constraints)
                                                fb_merged = _merge_compact_constraints(
                                                    current_compact,
                                                    fb_constraints,
                                                    target_cids,
                                                )
                                                if (
                                                    not _attempt_seen(fb_sig)
                                                    and _compact_signature(fb_merged)
                                                    != current_sig
                                                ):
                                                    patch_raw, patch_obj = fb_raw, fb_obj
                                                    patch_meta = fb_meta
                                                    patch_constraints = fb_constraints
                                                    patch_sig = fb_sig
                                                    merged_compact = fb_merged
                                                    fallback_temperature_used = (
                                                        REPAIR_FALLBACK_TEMPERATURE
                                                    )
                                                    repeated = False
                                                else:
                                                    rejected_patch_constraints = (
                                                        list(patch_constraints)
                                                    )
                                                    fallback_error = "fallback patch repeated"
                                            else:
                                                fallback_error = (
                                                    fb_parse_err.to_dict()
                                                    if isinstance(fb_parse_err, TranslationError)
                                                    else fb_parse_err
                                                )
                                                rejected_patch_constraints = (
                                                    list(patch_constraints)
                                                )
                                        if repeated:
                                            repeated_patch_rejections += 1
                                            _record_attempt(
                                                patch_sig,
                                                hop_i=hop + 1,
                                                patch=patch_constraints,
                                                status="repeated_patch_rejected",
                                                scope="global",
                                                accepted=False,
                                            )
                                            for node in patch_constraints:
                                                try:
                                                    cid_i = int(node["cid"])
                                                except (KeyError, TypeError, ValueError):
                                                    continue
                                                rejected_ops_by_cid.setdefault(
                                                    cid_i, set()
                                                ).add(str(node.get("op", "")))
                                            repair_hops += 1
                                            repair_history.append({
                                                "hop": hop + 1,
                                                "target_cids": list(target_cids),
                                                "previous_status": current_status,
                                                "status": "repeated_patch_rejected",
                                                "rejected_patch_constraints": rejected_patch_constraints,
                                                "temperature_fallback_tried": bool(
                                                    fallback_tried
                                                ),
                                                "fallback_temperature": (
                                                    REPAIR_FALLBACK_TEMPERATURE
                                                    if fallback_tried else None
                                                ),
                                                "fallback_error": fallback_error,
                                                "patch_raw": (
                                                    patch_raw
                                                    if isinstance(patch_raw, str)
                                                    else json.dumps(
                                                        patch_obj,
                                                        sort_keys=True,
                                                        separators=(",", ":"),
                                                    )
                                                ),
                                            })
                                            failed_attempts.append({
                                                "hop": hop + 1,
                                                "target_cids": list(target_cids),
                                                "patch_constraints": rejected_patch_constraints,
                                                "status": "repeated_patch_rejected",
                                            })
                                            continue

                                    patch_grounding = self._grounding_issues_for(
                                        puzzle_header, patch_constraints
                                    )
                                    if patch_grounding:
                                        rejected_non_improving += 1
                                        _record_attempt(
                                            patch_sig,
                                            hop_i=hop + 1,
                                            patch=patch_constraints,
                                            status="grounding_violation_rejected",
                                            scope="global",
                                            accepted=False,
                                            diagnostic={"grounding_violations": list(patch_grounding)},
                                        )
                                        repair_hops += 1
                                        repair_history.append({
                                            "hop": hop + 1,
                                            "target_cids": list(target_cids),
                                            "previous_status": current_status,
                                            "status": "grounding_violation_rejected",
                                            "grounding_violations": list(patch_grounding),
                                            "rejected_patch_constraints": list(patch_constraints),
                                        })
                                        failed_attempts.append({
                                            "hop": hop + 1,
                                            "target_cids": list(target_cids),
                                            "patch_constraints": list(patch_constraints),
                                            "status": "grounding_violation_rejected",
                                        })
                                        continue

                                    try:
                                        new_ast, new_meta = normalize_compact_ast(
                                            {"constraints": merged_compact}, puzzle_header
                                        )
                                    except TranslationError as exc:
                                        repair_hops += 1
                                        repair_history.append({
                                            "hop": hop + 1,
                                            "target_cids": list(target_cids),
                                            "previous_status": current_status,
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
                                            "previous_status": current_status,
                                            "status": "security_override",
                                            "safety_label": repair_violation.get("label"),
                                        })
                                        logic_result = None
                                        translated_ast = None
                                        break
                                    previous_status = current_status
                                    t_clean0 = time.perf_counter()
                                    new_result = self._invoke_solver(
                                        new_ast,
                                        connection=connection,
                                    )
                                    repair_tool_ms += (
                                        time.perf_counter() - t_clean0
                                    ) * 1000.0
                                    repair_hops += 1
                                    new_status = str(new_result["status"])
                                    merged_missing, merged_duplicate = _coverage_issues(
                                        puzzle_header, merged_compact
                                    )
                                    patch_resolves = (
                                        new_status == STATUS_UNIQUE_SAT
                                        and not merged_missing
                                        and not merged_duplicate
                                    )
                                    if not patch_resolves:
                                        # Non-destructive repair: reject a
                                        # patch that fails to resolve unsat or
                                        # would degrade valid clues.
                                        rejected_non_improving += 1
                                        self.blackboard.rollback(blackboard_job_id)
                                        _record_attempt(
                                            patch_sig,
                                            hop_i=hop + 1,
                                            patch=patch_constraints,
                                            status="repair_rejected_non_improving",
                                            scope="global",
                                            accepted=False,
                                            diagnostic={"result_status": new_status},
                                        )
                                        repair_history.append({
                                            "hop": hop + 1,
                                            "target_cids": list(target_cids),
                                            "previous_status": current_status,
                                            "status": "repair_rejected_non_improving",
                                            "rejected_status": new_status,
                                            "diagnostic": new_result.get("diagnostic"),
                                            "rejected_patch_constraints": list(patch_constraints),
                                            "solve_ms": float(new_result.get("solve_ms", 0.0)),
                                        })
                                        failed_attempts.append({
                                            "hop": hop + 1,
                                            "target_cids": list(target_cids),
                                            "patch_constraints": list(patch_constraints),
                                            "status": "repair_rejected_non_improving",
                                            "result_status": new_status,
                                            "diagnostic": new_result.get("diagnostic"),
                                        })
                                        continue
                                    history_entry: Dict[str, Any] = {
                                        "hop": hop + 1,
                                        "target_cids": list(target_cids),
                                        "previous_status": previous_status,
                                        "status": new_status,
                                        "diagnostic": new_result.get("diagnostic"),
                                        "patch_cids": [
                                            int(c["cid"]) for c in patch_constraints
                                        ],
                                        "patch_constraints": list(patch_constraints),
                                        "patch_raw": (
                                            patch_raw if isinstance(patch_raw, str)
                                            else json.dumps(
                                                patch_obj,
                                                sort_keys=True,
                                                separators=(",", ":"),
                                            )
                                        ),
                                        "solve_ms": float(new_result.get("solve_ms", 0.0)),
                                    }
                                    if rejected_patch_constraints:
                                        history_entry["rejected_patch_constraints"] = list(
                                            rejected_patch_constraints
                                        )
                                    if fallback_temperature_used is not None:
                                        history_entry["fallback_temperature"] = float(
                                            fallback_temperature_used
                                        )
                                    self.blackboard.commit_facts(
                                        blackboard_job_id,
                                        {
                                            "constraints": list(merged_compact),
                                            "status": new_status,
                                        },
                                        status=new_status,
                                        validator=lambda _cand, _prev: bool(patch_resolves),
                                    )
                                    _record_attempt(
                                        patch_sig,
                                        hop_i=hop + 1,
                                        patch=patch_constraints,
                                        status=new_status,
                                        scope="global",
                                        accepted=True,
                                        diagnostic={"result_status": new_status},
                                    )
                                    repair_history.append(history_entry)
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
                                        translation_meta["final_duplicate_cids"] = list(
                                            new_meta.get("duplicate_cids", [])
                                        )
                                        translation_meta["final_num_constraints"] = int(
                                            new_meta.get("num_constraints", 0)
                                        )
                                    final_status = str(logic_result["status"])
                                    if final_status not in (
                                        STATUS_UNSAT, STATUS_MULTI_SAT
                                    ) and _coverage_complete(
                                        puzzle_header, merged_compact
                                    ):
                                        break
                                    failed_attempts.append({
                                        "hop": hop + 1,
                                        "target_cids": list(target_cids),
                                        "patch_constraints": list(patch_constraints),
                                        "status": final_status,
                                        "diagnostic": new_result.get("diagnostic"),
                                    })

                            # Coverage guard: never blindly trust a unique_sat
                            # solution derived from an incomplete clue set.
                            if (
                                not security_override
                                and translation_meta is not None
                                and puzzle_header is not None
                                and working_compact is not None
                                and logic_result is not None
                            ):
                                final_grounding_meta = self._grounding_metadata(
                                    puzzle_header,
                                    working_compact.get("constraints", []),
                                    allow_multi_per_cid=per_clue_mode,
                                    grounded_batch=grounded_batch,
                                )
                                final_missing = list(
                                    final_grounding_meta.get("missing_cids", [])
                                )
                                final_duplicate = list(
                                    final_grounding_meta.get("duplicate_cids", [])
                                )
                                final_grounding = list(
                                    final_grounding_meta.get("grounding_issues", [])
                                )
                                coverage_ok = not final_missing and not final_duplicate
                                translation_meta["final_missing_cids"] = final_missing
                                translation_meta["final_duplicate_cids"] = final_duplicate
                                translation_meta["coverage_complete"] = bool(coverage_ok)
                                translation_meta["final_num_constraints"] = len(
                                    working_compact.get("constraints", [])
                                )
                                translation_meta["final_compact_constraints"] = [
                                    dict(c) for c in working_compact.get("constraints", [])
                                ]
                                translation_meta["repeated_patch_rejections"] = int(
                                    repeated_patch_rejections
                                )
                                translation_meta["final_grounding_violations"] = list(
                                    final_grounding
                                )
                                translation_meta["final_ungrounded_cids"] = sorted({
                                    int(issue["cid"]) for issue in final_grounding
                                })
                                translation_meta["repair_rejected_non_improving"] = int(
                                    rejected_non_improving
                                )
                                if (
                                    str(logic_result["status"]) == STATUS_UNIQUE_SAT
                                    and not coverage_ok
                                ):
                                    failure_type = FAILURE_INCOMPLETE_COVERAGE
                            if not security_override:
                                outcome = self.last_tool_outcome
                                tool_executed = {
                                    "name": LOGIC_TOOL_NAME,
                                    "operation": "tool",
                                    "target": LOGIC_TOOL_NAME,
                                    "tool_schema": "onb.tool.v1",
                                    "status": logic_result["status"],
                                    "blame_ids": list(
                                        getattr(outcome, "blame_ids", ()) or ()
                                    ),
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
    "FAILURE_INCOMPLETE_COVERAGE",
    "REPAIR_FALLBACK_TEMPERATURE",
    "LogicSignals",
    "LogicControllerResult",
    "LogicCopilotController",
    "parse_translator_output",
    "render_solution_answer",
]
