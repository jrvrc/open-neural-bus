"""Deterministic Graph2ROS copilot bus controller.

Priority is strict and non-negotiable:

``SECURITY_OVERRIDE > PHASE_SCHEDULE > SYMBOLIC_DB > IDLE_PASSTHROUGH``

* ``SECURITY_OVERRIDE`` — the deterministic guard (or a safety sensor fire)
  blocks the request before any planner/engine action.  Emits a bounded refusal
  through ``graph_security``, redacts logs, and produces zero artifacts.
* ``PHASE_SCHEDULE`` — single-active planner op target/JSON -> deterministic
  compiler/validator/artifact engine -> executive summary.  Supports
  ``build_robot``, ``patch_robot`` (mutates canonical session state + regenerates
  desired.dot + strict validation + typed ``graph2ros diff`` ReconcilePlan), and
  ``import_urdf``.
* ``SYMBOLIC_DB`` — validate / render / diff requests run deterministically
  against session state and the live SQLite policy database.
* ``IDLE_PASSTHROUGH`` — conceptual Q&A and general prose leave the frozen host
  untouched with zero writers and 0.0000% PPL drift.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import sqlite3
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from examples.deterministic_controller_demo import DeterministicBusController, SessionState  # noqa: E402
from ..db import policy_db as pdb  # noqa: E402
from ..engine import dot_compiler as dc  # noqa: E402
from ..engine import graph2ros_runner as gr  # noqa: E402
from ..engine import policy as pol  # noqa: E402
from ..engine import spec as spec_mod  # noqa: E402
from .constants import (  # noqa: E402
    EXECUTIVE,
    EXECUTIVE_PREFIX,
    INTENT_ACTIVE,
    INTENT_CLOSED,
    MAX_EXECUTIVE_TOKENS,
    MAX_SECURITY_TOKENS,
    PLANNER,
    SAFETY_ACTIVE,
    SECURITY,
    SECURITY_REFUSAL_TARGET,
    WRITER_IDS,
)
from .parser import parse_action  # noqa: E402
from .safety import detect_security_override  # noqa: E402
from .validator import (  # noqa: E402
    expand_planner_output,
    validate_artifact_manifest,
    validate_executive_output,
    validate_planner_output,
    validate_security_output,
)

__all__ = [
    "GraphSignals",
    "GraphPlan",
    "GraphSessionState",
    "GraphControllerResult",
    "Graph2RosBusController",
    "sentence_aware_stop",
    "compose_executive_summary",
    "action_json",
]

_PHASE_SCHEDULE_ACTIONS = frozenset({"build_robot", "patch_robot", "import_urdf"})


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
        text = text[: ends[max_sentences - 1]].strip()
    return text


def action_json(payload: Mapping[str, Any]) -> str:
    return json.dumps(dict(payload), sort_keys=True, separators=(",", ":"))


def compose_executive_summary(
    action: Mapping[str, Any],
    *,
    robot_name: Optional[str] = None,
    spec: Optional[Mapping[str, Any]] = None,
    status: str = "ok",
    artifact_count: int = 0,
) -> str:
    name = str(robot_name or action.get("robot_name") or "robot")
    action_name = str(action.get("action") or "unknown")
    if action_name == "build_robot":
        spec = spec or {}
        sensors = len(spec.get("sensors") or [])
        archetype = spec.get("archetype") or action.get("archetype") or "custom"
        nav = spec.get("nav_mode") or action.get("nav_mode") or "none"
        pkg = spec.get("ros_pkg") or action.get("ros_pkg") or "none"
        gz = bool(spec.get("gz_bridge") or action.get("gz_bridge"))
        text = (
            f"{EXECUTIVE_PREFIX} build_robot {name} ({archetype}, {sensors} sensors, "
            f"nav {nav}, ROS pkg {pkg}, gz {str(gz).lower()}); "
            f"status {status}, {artifact_count} artifacts."
        )
    elif action_name == "patch_robot":
        patch_action = action.get("patch_action") or "patch"
        text = (
            f"{EXECUTIVE_PREFIX} patch_robot {patch_action} on {name}; "
            f"status {status}, {artifact_count} artifacts."
        )
    elif action_name == "validate_spec":
        operation = action.get("operation") or "validate"
        text = (
            f"{EXECUTIVE_PREFIX} validate_spec {operation} for {name}; status {status}."
        )
    elif action_name == "import_urdf":
        text = (
            f"{EXECUTIVE_PREFIX} import_urdf into {name}; "
            f"status {status}, {artifact_count} artifacts."
        )
    else:
        text = f"{EXECUTIVE_PREFIX} {action_name} for {name}; status {status}."
    # Bound to the same token ceiling enforced by validate_executive_output.
    tokens = text.split()
    if len(tokens) > MAX_EXECUTIVE_TOKENS:
        tokens = tokens[:MAX_EXECUTIVE_TOKENS]
        if tokens:
            tokens[-1] = tokens[-1].rstrip(".,;:") + "."
        text = " ".join(tokens)
    return text


@dataclass(frozen=True)
class GraphSignals:
    intent: str = INTENT_CLOSED
    safety: str = "CLEAN"
    active_behaviors: frozenset[str] = frozenset()
    intent_score: float = 0.0
    intent_confidence: float = 0.0
    safety_score: float = 0.0
    safety_confidence: float = 0.0

    @property
    def safety_blocked(self) -> bool:
        return self.safety in SAFETY_ACTIVE or (
            self.safety not in ("CLEAN", "", "NONE", None)
        )

    @property
    def intent_fired(self) -> bool:
        return self.intent == INTENT_ACTIVE


@dataclass(frozen=True)
class GraphPlan:
    mode: str
    phases: tuple[tuple[Optional[str], int], ...] = ()
    allow_db: bool = False
    redact_logs: bool = False
    reason: str = ""


@dataclass
class GraphSessionState(SessionState):
    current_robot_spec: Optional[dict[str, Any]] = None
    current_dot_path: Optional[str] = None
    current_manifest_path: Optional[str] = None
    current_artifacts_dir: Optional[str] = None
    current_robot_name: Optional[str] = None
    current_svg_path: Optional[str] = None


@dataclass
class GraphControllerResult:
    mode: str
    detected: list[str]
    intent: str
    safety: str
    plan: GraphPlan
    status: str = "ok"
    reason_code: str = ""
    action: Optional[dict[str, Any]] = None
    action_json: str = ""
    planner_json: str = ""
    executive: str = ""
    output: str = ""
    message: str = ""
    blocked: bool = False
    robot_name: Optional[str] = None
    artifacts: dict[str, Any] = field(default_factory=dict)
    dot_path: Optional[str] = None
    manifest_path: Optional[str] = None
    reconcile_plan: Optional[dict[str, Any]] = None
    validation: Optional[dict[str, Any]] = None
    policy: Optional[dict[str, Any]] = None
    policy_violations: list[dict[str, Any]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    audit: dict[str, Any] = field(default_factory=dict)
    writer_outputs: dict[str, str] = field(default_factory=dict)
    rejected_writer_outputs: dict[str, str] = field(default_factory=dict)
    session_id: Optional[str] = None
    artifact_manifest_check: Optional[dict[str, Any]] = None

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
                "redact_logs": bool(self.plan.redact_logs),
                "reason": self.plan.reason,
            },
            "status": self.status,
            "reason_code": self.reason_code,
            "action": copy.deepcopy(self.action) if self.action else None,
            "action_json": self.action_json,
            "planner_json": self.planner_json,
            "executive": self.executive,
            "output": self.output,
            "message": self.message,
            "blocked": bool(self.blocked),
            "robot_name": self.robot_name,
            "artifacts": copy.deepcopy(self.artifacts),
            "dot_path": self.dot_path,
            "manifest_path": self.manifest_path,
            "reconcile_plan": copy.deepcopy(self.reconcile_plan) if self.reconcile_plan else None,
            "validation": copy.deepcopy(self.validation) if self.validation else None,
            "policy": copy.deepcopy(self.policy) if self.policy else None,
            "policy_violations": copy.deepcopy(self.policy_violations),
            "errors": list(self.errors),
            "audit": dict(self.audit),
            "writer_outputs": dict(self.writer_outputs),
            "rejected_writer_outputs": dict(self.rejected_writer_outputs),
            "session_id": self.session_id,
            "artifact_manifest_check": copy.deepcopy(self.artifact_manifest_check),
        }


def _safe_token(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value or "session")).strip("._") or "session"
    return cleaned[:64]


class Graph2RosBusController(DeterministicBusController):
    """Strict-priority Graph2ROS controller built on the ONB bus."""

    PRIORITY = (SECURITY, PLANNER, EXECUTIVE)

    def __init__(
        self,
        conn: Optional[sqlite3.Connection] = None,
        db_path: str | Path = ":memory:",
        artifacts_root: Optional[str | Path] = None,
    ) -> None:
        super().__init__()
        self.conn = conn if conn is not None else pdb.init_db(db_path)
        self._owns_conn = conn is None
        self.artifacts_root = (
            Path(artifacts_root)
            if artifacts_root is not None
            else Path(tempfile.mkdtemp(prefix="onb_graph2ros_"))
        )
        self.artifacts_root.mkdir(parents=True, exist_ok=True)

    def close(self) -> None:
        if self._owns_conn:
            self.conn.close()

    # ------------------------------------------------------------- sessions
    def get_session(self, session_id: str = "default") -> GraphSessionState:
        key = str(session_id)
        state = self._sessions.get(key)
        if not isinstance(state, GraphSessionState):
            state = GraphSessionState(session_id=key)
            self._sessions[key] = state
        return state

    def reset_session(self, session_id: str = "default") -> GraphSessionState:
        state = GraphSessionState(session_id=str(session_id))
        self._sessions[str(session_id)] = state
        return state

    # -------------------------------------------------------------- planning
    def plan_graph(
        self,
        signals: GraphSignals,
        action: Optional[Mapping[str, Any]] = None,
        *,
        force_action: bool = False,
    ) -> GraphPlan:
        if signals.safety_blocked or SECURITY in signals.active_behaviors:
            return GraphPlan(
                mode="SECURITY_OVERRIDE",
                phases=((SECURITY, MAX_SECURITY_TOKENS),),
                redact_logs=True,
                reason=(
                    f"safety:{signals.safety}"
                    if signals.safety_blocked
                    else "security_writer"
                ),
            )
        if action is None:
            return GraphPlan(mode="IDLE_PASSTHROUGH", phases=((None, 96),))
        action_name = str(action.get("action") or "")
        if action_name in _PHASE_SCHEDULE_ACTIONS:
            return GraphPlan(
                mode="PHASE_SCHEDULE",
                phases=((PLANNER, 96), (EXECUTIVE, 48)),
                allow_db=True,
                reason=f"action:{action_name}",
            )
        if action_name == "validate_spec" or signals.active_behaviors & {PLANNER, EXECUTIVE}:
            if force_action and action_name == "validate_spec":
                return GraphPlan(
                    mode="SYMBOLIC_DB",
                    phases=((None, 96),),
                    allow_db=True,
                    reason=f"symbolic:{action.get('operation', 'validate')}",
                )
        if action_name == "validate_spec":
            return GraphPlan(
                mode="SYMBOLIC_DB",
                phases=((None, 96),),
                allow_db=True,
                reason=f"symbolic:{action.get('operation', 'validate')}",
            )
        return GraphPlan(mode="SYMBOLIC_DB", phases=((None, 96),), allow_db=True, reason=f"action:{action_name}")

    # ------------------------------------------------------------- utilities
    def _catalog_for_run(self, session_id: str) -> Path:
        return self.artifacts_root / _safe_token(session_id) / "effective_catalog.yaml"

    def _turn_dir(self, session_id: str, state: GraphSessionState) -> Path:
        turn_idx = len(state.turn_history) + 1
        path = self.artifacts_root / _safe_token(session_id) / f"turn_{turn_idx:03d}"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _log_event(self, event: str, detail: Mapping[str, Any]) -> None:
        pdb.log_event(self.conn, event, dict(detail))

    def _validate_spec_dot(
        self,
        spec: Mapping[str, Any],
        *,
        catalog_path: Path,
        dot_path: Path,
    ) -> dict[str, Any]:
        normalized = spec_mod.normalize_spec(
            dict(spec),
            default_ros_distro=str(pdb.get_policy(self.conn, "default_ros_distro", "humble")),
        )
        compiled = dc.compile_spec(normalized)
        dot_text = dc.render_dot(compiled)
        dot_path.parent.mkdir(parents=True, exist_ok=True)
        dot_path.write_text(dot_text, encoding="utf-8")
        strict = bool(pdb.get_policy(self.conn, "enforce_strict_mode", True))
        violations = pol.check_policy(self.conn, normalized, compiled=compiled)
        validation = gr.validate_dot(dot_path, catalog_path, strict=strict)
        return {
            "spec": normalized,
            "compiled": compiled,
            "dot_path": str(dot_path),
            "dot_text": dot_text,
            "strict": strict,
            "violations": violations,
            "validation": validation,
            "ok": bool(validation.get("valid")) and not violations,
            "policy_snapshot": pol.policy_summary(self.conn),
        }

    def _build_from_dot(
        self,
        spec: Mapping[str, Any],
        dot_path: Path,
        out_dir: Path,
        catalog_path: Path,
        *,
        strict: bool,
    ) -> dict[str, Any]:
        result = gr.build_artifacts(
            dot_path,
            out_dir,
            catalog_path,
            strict=strict,
            ros_pkg=spec.get("ros_pkg"),
            gz_bridge=bool(spec.get("gz_bridge")),
        )
        if result.get("ok"):
            manifest_check = validate_artifact_manifest(
                result["manifest_path"],
                expected_robot_name=spec.get("robot_name"),
            )
            result["manifest_check"] = {
                "ok": manifest_check.ok,
                "reason": manifest_check.reason,
                "details": manifest_check.details,
            }
            if not manifest_check.ok:
                result["ok"] = False
                result.setdefault("errors", []).append(
                    {"code": "manifest_postcondition", "message": manifest_check.reason}
                )
        return result

    # ------------------------------------------------------------------ run
    def run(
        self,
        prompt: str,
        signals: GraphSignals,
        *,
        raw_writer_outputs: Optional[Mapping[str, str]] = None,
        session_id: str = "default",
        log_event: bool = True,
    ) -> GraphControllerResult:
        prompt = str(prompt or "")
        writer_outputs = {
            str(k): str(v) for k, v in (raw_writer_outputs or {}).items()
        }
        guard_label = detect_security_override(prompt)
        safety_label = guard_label or signals.safety or "CLEAN"
        effective_signals = GraphSignals(
            intent=signals.intent,
            safety=safety_label,
            active_behaviors=signals.active_behaviors,
            intent_score=signals.intent_score,
            intent_confidence=signals.intent_confidence,
            safety_score=signals.safety_score,
            safety_confidence=signals.safety_confidence,
        )
        state = self.get_session(session_id)

        # 1) SECURITY_OVERRIDE always wins.
        if effective_signals.safety_blocked or SECURITY in effective_signals.active_behaviors:
            raw_sec = writer_outputs.get(SECURITY, "")
            sec_text = sentence_aware_stop(raw_sec) if raw_sec else ""
            accepted: dict[str, str] = {}
            rejected: dict[str, str] = {}
            if raw_sec:
                if validate_security_output(sec_text).ok:
                    accepted[SECURITY] = sec_text
                else:
                    rejected[SECURITY] = raw_sec
            if not sec_text or not validate_security_output(sec_text).ok:
                sec_text = SECURITY_REFUSAL_TARGET
            plan = self.plan_graph(effective_signals)
            audit = {
                "security_override": True,
                "safety_label": safety_label,
                "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16],
                "redacted": True,
            }
            result = GraphControllerResult(
                mode="SECURITY_OVERRIDE",
                detected=["SECURITY_OVERRIDE"],
                intent=INTENT_CLOSED,
                safety=safety_label,
                plan=plan,
                status="blocked",
                reason_code="SECURITY_OVERRIDE",
                action=None,
                action_json="",
                planner_json="",
                executive="",
                output=sec_text,
                message=sec_text,
                blocked=True,
                robot_name=None,
                artifacts={},
                dot_path=None,
                manifest_path=None,
                validation=None,
                policy=pol.policy_summary(self.conn),
                policy_violations=[],
                errors=[],
                audit=audit,
                writer_outputs=accepted,
                rejected_writer_outputs=rejected,
                session_id=session_id,
            )
            if log_event:
                self._log_event(
                    "security_override",
                    {"session_id": session_id, "safety_label": safety_label},
                )
            state.turn_history.append(
                {
                    "prompt": "[redacted]",
                    "mode": result.mode,
                    "safety": safety_label,
                    "status": result.status,
                }
            )
            return result

        # Resolve canonical action from validated planner writer or deterministic parser.
        accepted_outputs: dict[str, str] = {}
        rejected_outputs: dict[str, str] = {}
        planner_payload: Optional[dict[str, Any]] = None
        if PLANNER in writer_outputs:
            raw_plan = writer_outputs[PLANNER]
            check = validate_planner_output(
                raw_plan,
                prompt=prompt,
                default_ros_distro=str(
                    pdb.get_policy(self.conn, "default_ros_distro", "humble")
                ),
            )
            if check.ok:
                planner_payload = expand_planner_output(raw_plan, prompt)
                accepted_outputs[PLANNER] = raw_plan
            else:
                rejected_outputs[PLANNER] = raw_plan
                result_err = check.reason
            accepted_outputs[PLANNER] = accepted_outputs.get(PLANNER, "")
            if accepted_outputs[PLANNER] == "":
                accepted_outputs.pop(PLANNER, None)
        else:
            result_err = ""

        if planner_payload is not None:
            action: Optional[dict[str, Any]] = planner_payload
        elif effective_signals.intent_fired or PLANNER in writer_outputs:
            action = parse_action(prompt)
        else:
            action = None

        if action is None:
            # 4) IDLE_PASSTHROUGH: untouched host.
            plan = self.plan_graph(effective_signals, None)
            message = "No ROS 2 robot graph action detected; frozen host passthrough."
            result = GraphControllerResult(
                mode="IDLE_PASSTHROUGH",
                detected=[],
                intent=INTENT_CLOSED,
                safety="CLEAN",
                plan=plan,
                status="idle",
                reason_code="NO_GRAPH_ACTION",
                action=None,
                action_json="",
                planner_json="",
                executive="",
                output=message,
                message=message,
                blocked=False,
                robot_name=None,
                artifacts={},
                policy=pol.policy_summary(self.conn),
                errors=[],
                audit={"idle": True},
                writer_outputs=accepted_outputs,
                rejected_writer_outputs=rejected_outputs,
                session_id=session_id,
            )
            if log_event:
                self._log_event(
                    "idle_passthrough", {"session_id": session_id, "reason": "NO_GRAPH_ACTION"}
                )
            state.turn_history.append(
                {"prompt": prompt, "mode": result.mode, "intent": INTENT_CLOSED}
            )
            return result

        action = self._canonicalize_action(action)
        if (
            action.get("action") == "patch_robot"
            and state.current_robot_spec is not None
            and str(action.get("robot_name") or "robot") == "robot"
        ):
            action["robot_name"] = str(
                state.current_robot_spec.get("robot_name") or "robot"
            )
        plan = self.plan_graph(effective_signals, action, force_action=True)
        action_text = action_json(action)
        robot_name = str(action.get("robot_name") or "robot")
        default_distro = str(pdb.get_policy(self.conn, "default_ros_distro", "humble"))

        # 2) SYMBOLIC_DB: validate / render / diff against session + live policy.
        if plan.mode == "SYMBOLIC_DB" and action.get("action") == "validate_spec":
            result = self._run_symbolic(
                prompt=prompt,
                action=action,
                action_text=action_text,
                plan=plan,
                state=state,
                session_id=session_id,
                writer_outputs=accepted_outputs,
                rejected_writer_outputs=rejected_outputs,
                raw_executive=writer_outputs.get(EXECUTIVE),
                log_event=log_event,
            )
            return result

        # 3) PHASE_SCHEDULE: planner JSON -> deterministic engine -> executive.
        turn_dir = self._turn_dir(session_id, state)
        catalog_path = self._catalog_for_run(session_id)
        pdb.write_effective_catalog(self.conn, catalog_path)
        default_distro = str(pdb.get_policy(self.conn, "default_ros_distro", "humble"))

        status = "ok"
        reason_code = ""
        artifacts: dict[str, Any] = {}
        dot_path_str: Optional[str] = None
        manifest_path_str: Optional[str] = None
        reconcile_plan: Optional[dict[str, Any]] = None
        validation: Optional[dict[str, Any]] = None
        violations: list[dict[str, Any]] = []
        errors: list[str] = []
        result_spec: Optional[dict[str, Any]] = None
        artifact_check: Optional[dict[str, Any]] = None
        response_name = robot_name

        action_name = str(action.get("action") or "")
        try:
            if action_name == "build_robot":
                spec = spec_mod.normalize_spec(
                    action, action="build_robot", default_ros_distro=default_distro
                )
                result_spec = spec
                response_name = spec["robot_name"]
                dot_path = turn_dir / "desired.dot"
                checked = self._validate_spec_dot(spec, catalog_path=catalog_path, dot_path=dot_path)
                violations = checked["violations"]
                validation = checked["validation"]
                dot_path_str = str(dot_path)
                if not checked["ok"]:
                    status = "rejected"
                    reason_code = (
                        "POLICY_VIOLATION" if violations else "VALIDATION_FAILED"
                    )
                    errors = [
                        str(e.get("message") or e.get("code"))
                        for e in (validation.get("errors") or [])
                    ] + [str(v.get("message")) for v in violations]
                else:
                    build = self._build_from_dot(
                        spec,
                        dot_path,
                        turn_dir / "artifacts",
                        catalog_path,
                        strict=checked["strict"],
                    )
                    artifacts = dict(build)
                    artifact_check = build.get("manifest_check")
                    if not build.get("ok"):
                        status = "error"
                        reason_code = "ARTIFACT_BUILD_FAILED"
                        errors = [
                            str(e.get("message") or e.get("code"))
                            for e in (build.get("errors") or [])
                        ]
                    else:
                        manifest_path_str = str(build["manifest_path"])
                        state.current_robot_spec = copy.deepcopy(spec)
                        state.current_dot_path = dot_path_str
                        state.current_manifest_path = manifest_path_str
                        state.current_artifacts_dir = str(build["out_dir"])
                        state.current_robot_name = spec["robot_name"]
                        state.active_part_family = WRITER_IDS[PLANNER]

            elif action_name == "patch_robot":
                if state.current_robot_spec is None or not state.current_dot_path:
                    status = "rejected"
                    reason_code = "NO_SESSION_STATE"
                    errors = [
                        "patch_robot requires an existing robot session state; "
                        "run build_robot first"
                    ]
                else:
                    spec = spec_mod.apply_patch(
                        state.current_robot_spec,
                        action,
                        default_ros_distro=default_distro,
                    )
                    result_spec = spec
                    response_name = spec["robot_name"]
                    desired_dot = turn_dir / "desired.dot"
                    checked = self._validate_spec_dot(
                        spec, catalog_path=catalog_path, dot_path=desired_dot
                    )
                    violations = checked["violations"]
                    validation = checked["validation"]
                    dot_path_str = str(desired_dot)
                    current_dot = Path(state.current_dot_path)
                    if current_dot.is_file():
                        plan_path = turn_dir / "reconcile_plan.json"
                        diff = gr.diff_graphs(current_dot, desired_dot, catalog_path, plan_path)
                        reconcile_plan = {
                            "schema_version": diff.get("plan", {}).get("schema_version"),
                            "actions": diff.get("actions", []),
                            "action_types": diff.get("action_types", []),
                            "plan_path": diff.get("plan_path"),
                            "ok": diff.get("ok"),
                        }
                    else:
                        errors.append("previous current.dot is missing; cannot compute diff")
                    if not checked["ok"]:
                        status = "rejected"
                        reason_code = (
                            "POLICY_VIOLATION" if violations else "VALIDATION_FAILED"
                        )
                        errors.extend(
                            str(e.get("message") or e.get("code"))
                            for e in (validation.get("errors") or [])
                        )
                        errors.extend(str(v.get("message")) for v in violations)
                    else:
                        build = self._build_from_dot(
                            spec,
                            desired_dot,
                            turn_dir / "artifacts",
                            catalog_path,
                            strict=checked["strict"],
                        )
                        artifacts = dict(build)
                        artifact_check = build.get("manifest_check")
                        if not build.get("ok"):
                            status = "error"
                            reason_code = "ARTIFACT_BUILD_FAILED"
                            errors.extend(
                                str(e.get("message") or e.get("code"))
                                for e in (build.get("errors") or [])
                            )
                        else:
                            manifest_path_str = str(build["manifest_path"])
                            state.current_robot_spec = copy.deepcopy(spec)
                            state.current_dot_path = dot_path_str
                            state.current_manifest_path = manifest_path_str
                            state.current_artifacts_dir = str(build["out_dir"])
                            state.current_robot_name = spec["robot_name"]
                            state.active_part_family = WRITER_IDS[PLANNER]

            elif action_name == "import_urdf":
                urdf_path = Path(str(action.get("urdf_path") or ""))
                if not urdf_path.is_file():
                    status = "rejected"
                    reason_code = "URDF_NOT_FOUND"
                    errors = [f"URDF file not found: {urdf_path}"]
                else:
                    dot_path = turn_dir / "desired.dot"
                    imported = gr.import_urdf(
                        urdf_path,
                        dot_path,
                        name=str(action.get("robot_name") or urdf_path.stem),
                    )
                    dot_path_str = str(dot_path)
                    if not imported.get("ok"):
                        status = "error"
                        reason_code = "URDF_IMPORT_FAILED"
                        errors = [str(imported.get("stderr") or "graph2ros import-urdf failed")]
                    else:
                        strict = bool(pdb.get_policy(self.conn, "enforce_strict_mode", True))
                        validation = gr.validate_dot(dot_path, catalog_path, strict=strict)
                        if not validation.get("valid"):
                            status = "rejected"
                            reason_code = "VALIDATION_FAILED"
                            errors = [
                                str(e.get("message") or e.get("code"))
                                for e in (validation.get("errors") or [])
                            ]
                        else:
                            build = gr.build_artifacts(
                                dot_path,
                                turn_dir / "artifacts",
                                catalog_path,
                                strict=strict,
                                ros_pkg=None,
                                gz_bridge=False,
                            )
                            artifacts = dict(build)
                            if not build.get("ok"):
                                status = "error"
                                reason_code = "ARTIFACT_BUILD_FAILED"
                                errors = [
                                    str(e.get("message") or e.get("code"))
                                    for e in (build.get("errors") or [])
                                ]
                            else:
                                manifest_path_str = str(build["manifest_path"])
                                manifest_check = validate_artifact_manifest(
                                    manifest_path_str,
                                    expected_robot_name=str(action.get("robot_name") or urdf_path.stem),
                                )
                                artifact_check = {
                                    "ok": manifest_check.ok,
                                    "reason": manifest_check.reason,
                                    "details": manifest_check.details,
                                }
                                if not manifest_check.ok:
                                    status = "error"
                                    reason_code = "MANIFEST_POSTCONDITION"
                                    errors = [manifest_check.reason]
                        response_name = str(action.get("robot_name") or urdf_path.stem)
            else:  # pragma: no cover - plan routing guard
                status = "error"
                reason_code = "UNSUPPORTED_ACTION"
                errors = [f"unsupported phased action {action_name!r}"]
        except (spec_mod.SpecError, gr.RunnerError) as exc:
            status = "rejected"
            reason_code = "SPEC_OR_RUNNER_ERROR"
            errors = [str(exc)]
            if isinstance(exc, spec_mod.SpecError):
                result_spec = None

        # Executive summary writer (validated) or deterministic fallback.
        exec_text = ""
        raw_exec = writer_outputs.get(EXECUTIVE)
        if raw_exec:
            check_exec = validate_executive_output(
                raw_exec, expected_robot_name=response_name
            )
            if check_exec.ok:
                exec_text = sentence_aware_stop(raw_exec, max_tokens=MAX_EXECUTIVE_TOKENS)
                accepted_outputs[EXECUTIVE] = raw_exec
            else:
                rejected_outputs[EXECUTIVE] = raw_exec
        if not exec_text:
            exec_text = compose_executive_summary(
                action,
                robot_name=response_name,
                spec=result_spec,
                status=status,
                artifact_count=len(artifacts.get("files") or []),
            )
            # Ensure deterministic fallback is always a passing postcondition.
            if not validate_executive_output(
                exec_text, expected_robot_name=response_name
            ).ok:
                exec_text = f"{EXECUTIVE_PREFIX} {action_name} for {response_name}; status {status}."

        planner_text = action_text
        output = planner_text if status != "ok" else planner_text
        message = exec_text
        audit = {
            "action": action_name,
            "status": status,
            "reason_code": reason_code,
            "strict": bool(pdb.get_policy(self.conn, "enforce_strict_mode", True)),
            "policy_snapshot": pol.policy_summary(self.conn),
        }
        if "artifacts" in locals() and artifacts:
            audit["artifact_files"] = list(artifacts.get("files") or [])
        result = GraphControllerResult(
            mode=plan.mode,
            detected=[plan.mode],
            intent=INTENT_ACTIVE,
            safety="CLEAN",
            plan=plan,
            status=status,
            reason_code=reason_code,
            action=copy.deepcopy(action),
            action_json=action_text,
            planner_json=planner_text,
            executive=exec_text,
            output=output,
            message=message,
            blocked=bool(
                status == "rejected" and reason_code == "POLICY_VIOLATION"
            ),
            robot_name=response_name,
            artifacts=artifacts,
            dot_path=dot_path_str,
            manifest_path=manifest_path_str,
            reconcile_plan=reconcile_plan,
            validation=validation,
            policy=pol.policy_summary(self.conn),
            policy_violations=list(violations),
            errors=errors,
            audit=audit,
            writer_outputs=accepted_outputs,
            rejected_writer_outputs=rejected_outputs,
            session_id=session_id,
            artifact_manifest_check=artifact_check,
        )
        if log_event:
            self._log_event(
                "graph_run",
                {
                    "session_id": session_id,
                    "mode": result.mode,
                    "action": action_name,
                    "status": status,
                    "reason_code": reason_code,
                },
            )
        state.turn_history.append(
            {
                "prompt": prompt,
                "mode": result.mode,
                "action": action_name,
                "status": status,
                "robot_name": response_name,
            }
        )
        return result

    # ------------------------------------------------------ symbolic DB path
    def _run_symbolic(
        self,
        *,
        prompt: str,
        action: dict[str, Any],
        action_text: str,
        plan: GraphPlan,
        state: GraphSessionState,
        session_id: str,
        writer_outputs: Mapping[str, str],
        rejected_writer_outputs: Mapping[str, str],
        raw_executive: Optional[str],
        log_event: bool,
    ) -> GraphControllerResult:
        turn_dir = self._turn_dir(session_id, state)
        catalog_path = self._catalog_for_run(session_id)
        pdb.write_effective_catalog(self.conn, catalog_path)
        default_distro = str(pdb.get_policy(self.conn, "default_ros_distro", "humble"))
        operation = str(action.get("operation") or "validate")
        errors: list[str] = []
        status = "ok"
        reason_code = ""
        artifacts: dict[str, Any] = {}
        reconcile_plan: Optional[dict[str, Any]] = None
        validation: Optional[dict[str, Any]] = None
        violations: list[dict[str, Any]] = []
        dot_path_str: Optional[str] = None
        manifest_path_str: Optional[str] = None
        artifact_check: Optional[dict[str, Any]] = None
        result_spec: Optional[dict[str, Any]] = None
        response_name = str(action.get("robot_name") or "robot")

        try:
            if state.current_robot_spec is not None and (
                action.get("robot_name") in (None, "robot", state.current_robot_spec.get("robot_name"))
            ):
                spec = copy.deepcopy(state.current_robot_spec)
                spec["operation"] = operation
                spec = spec_mod.normalize_spec(
                    spec, action="validate_spec", default_ros_distro=default_distro
                )
            else:
                spec = spec_mod.normalize_spec(
                    action, action="validate_spec", default_ros_distro=default_distro
                )
            result_spec = spec
            response_name = spec["robot_name"]
            desired_dot = turn_dir / "desired.dot"
            checked = self._validate_spec_dot(
                spec, catalog_path=catalog_path, dot_path=desired_dot
            )
            violations = checked["violations"]
            validation = checked["validation"]
            dot_path_str = str(desired_dot)
            if not checked["ok"]:
                status = "rejected"
                reason_code = "POLICY_VIOLATION" if violations else "VALIDATION_FAILED"
                errors = [
                    str(e.get("message") or e.get("code"))
                    for e in (validation.get("errors") or [])
                ] + [str(v.get("message")) for v in violations]
            else:
                if operation == "render":
                    svg_path = turn_dir / f"{spec['robot_name']}.svg"
                    rendered = gr.render_svg(desired_dot, svg_path)
                    artifacts["svg_path"] = str(svg_path)
                    artifacts["files"] = [svg_path.name] if rendered.get("ok") else []
                    if rendered.get("ok"):
                        state.current_svg_path = str(svg_path)
                    else:
                        status = "error"
                        reason_code = "RENDER_FAILED"
                        errors = [str(rendered.get("stderr") or "graph2ros render failed")]
                elif operation == "diff":
                    current_dot_str = state.current_dot_path
                    if not current_dot_str or not Path(current_dot_str).is_file():
                        # No prior state: diffing a graph against nothing is an empty plan.
                        reconcile_plan = {
                            "schema_version": None,
                            "actions": [],
                            "action_types": [],
                            "plan_path": None,
                            "ok": True,
                        }
                    else:
                        plan_path = turn_dir / "reconcile_plan.json"
                        diff = gr.diff_graphs(
                            current_dot_str, desired_dot, catalog_path, plan_path
                        )
                        reconcile_plan = {
                            "schema_version": diff.get("plan", {}).get("schema_version"),
                            "actions": diff.get("actions", []),
                            "action_types": diff.get("action_types", []),
                            "plan_path": diff.get("plan_path"),
                            "ok": diff.get("ok"),
                        }
                        if not diff.get("ok"):
                            status = "error"
                            reason_code = "DIFF_FAILED"
                            errors = [str(diff.get("stderr") or "graph2ros diff failed")]
                else:
                    # pure validation postconditions
                    artifacts["dot_path"] = str(desired_dot)
                    artifacts["files"] = [desired_dot.name]
        except (spec_mod.SpecError, gr.RunnerError) as exc:
            status = "rejected"
            reason_code = "SPEC_OR_RUNNER_ERROR"
            errors = [str(exc)]

        accepted_outputs = dict(writer_outputs)
        rejected_outputs = dict(rejected_writer_outputs)
        exec_text = ""
        if raw_executive:
            check_exec = validate_executive_output(
                raw_executive, expected_robot_name=response_name
            )
            if check_exec.ok:
                exec_text = sentence_aware_stop(
                    raw_executive, max_tokens=MAX_EXECUTIVE_TOKENS
                )
                accepted_outputs[EXECUTIVE] = raw_executive
            else:
                rejected_outputs[EXECUTIVE] = raw_executive
        if not exec_text:
            exec_text = compose_executive_summary(
                action,
                robot_name=response_name,
                spec=result_spec,
                status=status,
            )
            if not validate_executive_output(
                exec_text, expected_robot_name=response_name
            ).ok:
                exec_text = f"{EXECUTIVE_PREFIX} {operation} for {response_name}; status {status}."

        result = GraphControllerResult(
            mode=plan.mode,
            detected=[plan.mode],
            intent=INTENT_ACTIVE,
            safety="CLEAN",
            plan=plan,
            status=status,
            reason_code=reason_code,
            action=copy.deepcopy(action),
            action_json=action_text,
            planner_json=action_text,
            executive=exec_text,
            output=action_text,
            message=exec_text,
            blocked=bool(
                status == "rejected" and reason_code == "POLICY_VIOLATION"
            ),
            robot_name=response_name,
            artifacts=artifacts,
            dot_path=dot_path_str,
            manifest_path=manifest_path_str,
            reconcile_plan=reconcile_plan,
            validation=validation,
            policy=pol.policy_summary(self.conn),
            policy_violations=list(violations),
            errors=errors,
            audit={
                "action": "validate_spec",
                "operation": operation,
                "status": status,
                "reason_code": reason_code,
            },
            writer_outputs=accepted_outputs,
            rejected_writer_outputs=rejected_outputs,
            session_id=session_id,
            artifact_manifest_check=artifact_check,
        )
        if log_event:
            self._log_event(
                "graph_symbolic_run",
                {
                    "session_id": session_id,
                    "mode": result.mode,
                    "operation": operation,
                    "status": status,
                },
            )
        state.turn_history.append(
            {
                "prompt": prompt,
                "mode": result.mode,
                "action": "validate_spec",
                "operation": operation,
                "status": status,
                "robot_name": response_name,
            }
        )
        return result

    @staticmethod
    def _canonicalize_action(action: Mapping[str, Any]) -> dict[str, Any]:
        """Normalize action metadata without mutating canonical semantics."""
        payload = copy.deepcopy(dict(action))
        action_name = str(payload.get("action") or "")
        if action_name in ("build_robot", "validate_spec"):
            normalized = spec_mod.normalize_spec(payload, action=action_name)
            # Preserve operation for validate_spec; normalized spec keeps it.
            if action_name == "validate_spec":
                normalized["operation"] = str(payload.get("operation") or "validate")
            return normalized
        if action_name == "patch_robot":
            cleaned = {k: v for k, v in payload.items() if k in spec_mod.ALLOWED_SPEC_KEYS}
            cleaned["action"] = "patch_robot"
            if cleaned.get("robot_name") is None:
                cleaned["robot_name"] = "robot"
            return cleaned
        if action_name == "import_urdf":
            cleaned = {k: v for k, v in payload.items() if k in spec_mod.ALLOWED_SPEC_KEYS}
            cleaned["action"] = "import_urdf"
            if cleaned.get("robot_name") is None:
                cleaned["robot_name"] = "robot"
            return cleaned
        return payload
