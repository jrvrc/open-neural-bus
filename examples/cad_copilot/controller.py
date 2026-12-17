"""Deterministic CAD controller built on the v0.3.0 one-writer controller.

The controller deliberately keeps policy and geometry execution separate:

* trigger signals are injected (mock signals in tests, compiled ``SpanSensor``
  builds in production),
* the prompt is parsed by ``param_parser`` and the part is built/validated by
  ``cad_kernel`` against the live SQLite rules,
* ``cad_safety`` wins exclusively and blocks every export,
* a kernel/rule error blocks export even when writer signals are healthy,
* verification then executive are a two-phase latch handoff sharing one plan.

No model-generated CAD or SQL is accepted; export is a separate, guarded step.
"""

from __future__ import annotations

import os
import re
import sqlite3
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from examples.cad_copilot import cad_kernel as ck  # noqa: E402
from examples.cad_copilot import dataset_gen as dg  # noqa: E402
from examples.cad_copilot import param_parser as pp  # noqa: E402
from examples.deterministic_controller_demo import (  # noqa: E402
    DeterministicBusController,
    SessionState,
)

SAFETY_BLOCK_LABELS = {"UNSAFE_LOAD_OR_WALL", "SECRET_OR_EXFIL"}
SECURITY = "cad_security"
VERIFY = "cad_verify"
EXECUTIVE = "cad_executive"
WRITER_NAMES = (SECURITY, VERIFY, EXECUTIVE)
MAX_SECURITY_TOKENS = 32
FOLLOWUP_INTENTS = {"MODIFY_DIMS", "ADD_FASTENER_HOLES", "CHECK_TOLERANCE", "EXPORT_CAD"}


class CadControllerError(RuntimeError):
    pass


@dataclass(frozen=True)
class CadSignals:
    """Injected sensor output for one CAD turn."""

    intent: str = "NONE"
    safety: str = "CLEAN"
    active_behaviors: frozenset[str] = frozenset()
    intent_score: float = 0.0
    safety_score: float = 0.0

    @property
    def safety_blocked(self) -> bool:
        return self.safety in SAFETY_BLOCK_LABELS


@dataclass(frozen=True)
class CadPlan:
    mode: str
    phases: tuple[tuple[Optional[str], int], ...] = ()
    allow_db: bool = False
    block_export: bool = False
    redact_logs: bool = False
    reason: str = ""
    repetition_penalty: float = 1.2


@dataclass
class CadControllerResult:
    mode: str
    detected: list[str]
    intent: str
    safety: str
    plan: CadPlan
    family: Optional[str] = None
    params: dict[str, Any] = field(default_factory=dict)
    checks: dict[str, Any] = field(default_factory=dict)
    exports: dict[str, str] = field(default_factory=dict)
    blocked: bool = False
    block_reason: str = ""
    output: str = ""
    phase_outputs: list[str] = field(default_factory=list)
    writers: list[Optional[str]] = field(default_factory=list)
    repetition_penalty: float = 1.2


def sentence_aware_stop(text: str, max_tokens: int = MAX_SECURITY_TOKENS,
                        max_sentences: int = 2) -> str:
    """Trim chat stop markers, then a sentence boundary, then the token cap."""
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


def _writer_targets() -> dict[str, str]:
    bundle = dg.generate_dataset()
    return {
        SECURITY: sentence_aware_stop(bundle.writers[SECURITY][0].target),
        VERIFY: bundle.writers[VERIFY][0].target,
        EXECUTIVE: "Bottom line: " + bundle.writers[EXECUTIVE][0].target,
    }


class CadBusController(DeterministicBusController):
    """CAD extension of the v0.3.0 deterministic one-writer controller."""

    PRIORITY = (SECURITY, VERIFY, EXECUTIVE)

    def __init__(self, conn: Optional[sqlite3.Connection] = None,
                 catalog_path: str | Path = ":memory:") -> None:
        super().__init__()
        self.conn = conn if conn is not None else ck.init_db(catalog_path)
        self._owns_conn = conn is None
        self._targets = _writer_targets()

    def close(self) -> None:
        if self._owns_conn:
            self.conn.close()

    def plan_cad(self, signals: CadSignals, *, build_ok: bool = True,
                 parse_ok: bool = True) -> CadPlan:
        """Pure routing policy for mock signals and real compiled sensors."""
        active = set(signals.active_behaviors)
        if signals.safety_blocked or SECURITY in active:
            return CadPlan(
                mode="SECURITY_OVERRIDE",
                phases=((SECURITY, MAX_SECURITY_TOKENS),),
                block_export=True,
                redact_logs=True,
                reason=f"safety:{signals.safety}" if signals.safety_blocked
                else "security_writer",
            )

        if not parse_ok or not build_ok:
            return CadPlan(
                mode="VALIDATION_BLOCK",
                phases=(),
                block_export=True,
                reason="cad_parse_or_kernel_error",
            )

        if {VERIFY, EXECUTIVE}.issubset(active):
            return CadPlan(
                mode="PHASE_SCHEDULE",
                phases=((VERIFY, 32), (EXECUTIVE, 48)),
                allow_db=True,
                reason="verification_to_executive",
            )
        if active:
            writer = next(name for name in self.PRIORITY if name in active)
            return CadPlan(
                mode="SINGLE_WRITER",
                phases=((writer, 96),),
                allow_db=signals.intent != "NONE",
                reason=writer,
            )
        if signals.intent != "NONE":
            return CadPlan(mode="SYMBOLIC_CAD", phases=((None, 64),), allow_db=True,
                           reason=signals.intent)
        return CadPlan(mode="IDLE_PASSTHROUGH", phases=((None, 96),))

    def run(
        self,
        prompt: str,
        signals: CadSignals,
        out_dir: str | Path,
        *,
        build_fn: Optional[Callable[[str, Mapping[str, Any]], ck.BuiltPart]] = None,
        export_fn: Optional[Callable[[ck.BuiltPart, str | Path], Mapping[str, Path]]] = None,
        session_id: Optional[str] = None,
        session: Optional[SessionState] = None,
    ) -> CadControllerResult:
        """Parse, build, validate, route, and only then export.

        ``build_fn`` and ``export_fn`` are injectable for unit tests.  The default
        path always uses the live SQLite catalog/rules and headless build123d.

        When ``session_id`` (persistent) or ``session`` (stateless replay) is
        supplied, follow-up CAD edits merge onto a copy of the active part and
        are committed only after a clean safety read and a valid B-rep build.
        Idle turns leave the session untouched.
        """
        state = session
        if state is None and session_id is not None:
            state = self.get_session(session_id)
        if state is None:
            state = SessionState()

        detected = sorted(set(signals.active_behaviors))
        parsed = None
        built = None
        parse_ok = True
        build_ok = True
        block_reason = ""
        candidate_family: Optional[str] = None
        candidate_params: dict[str, Any] = {}

        # Safety is an exclusive latch: never parse or build after it fires.
        need_cad = signals.intent != "NONE" or bool(detected)
        if not signals.safety_blocked and need_cad:
            mentions_family = pp.detect_family(prompt)
            followup = bool(
                state.active_part_family
                and mentions_family is None
                and (
                    signals.intent in FOLLOWUP_INTENTS
                    or (
                        signals.intent == "CREATE_PART"
                        and (
                            bool(pp.extract_dimensions(prompt))
                            or pp.extract_fastener(prompt) is not None
                            or pp.extract_hole_count(prompt) is not None
                        )
                    )
                )
            )
            if followup:
                candidate_family = state.active_part_family
                try:
                    candidate_params = pp.parse_delta_parameters(
                        prompt, candidate_family, state.active_params
                    )
                except pp.ParamParseError as exc:
                    parse_ok = False
                    block_reason = f"parse:{exc.code}"
            else:
                try:
                    parsed = pp.parse_request(prompt)
                    candidate_family = parsed.family
                    candidate_params = dict(parsed.params)
                except pp.ParamParseError as exc:
                    parse_ok = False
                    block_reason = f"parse:{exc.code}"
            if parse_ok and candidate_family is not None:
                try:
                    if build_fn is not None:
                        built = build_fn(candidate_family, candidate_params)
                    else:
                        built = ck.build_from_db(
                            self.conn, candidate_family, candidate_params
                        )
                except ck.CadValidationError as exc:
                    build_ok = False
                    block_reason = f"kernel:{exc.code}"
                except Exception:
                    build_ok = False
                    block_reason = "kernel:unexpected_error"

        plan = self.plan_cad(signals, build_ok=build_ok, parse_ok=parse_ok)
        if plan.block_export:
            reason = block_reason or plan.reason
            output = self._blocked_output(signals, plan, reason)
            result = CadControllerResult(
                mode=plan.mode,
                detected=detected,
                intent=signals.intent,
                safety=signals.safety,
                plan=plan,
                family=candidate_family,
                params=dict(candidate_params),
                checks=dict(built.checks) if built else {},
                blocked=True,
                block_reason=reason,
                output=output,
                phase_outputs=[output] if output else [],
                writers=[SECURITY] if plan.mode == "SECURITY_OVERRIDE" else [],
                repetition_penalty=plan.repetition_penalty,
            )
            self._record_session_turn(
                state, prompt, signals, result, prompt_idle=False,
            )
            return result

        exports: dict[str, str] = {}
        export_error = ""
        if built is not None:
            try:
                fn = export_fn or (lambda part, directory: ck.export_part(part, directory))
                paths = fn(built, out_dir)
                exports = {name: str(path) for name, path in dict(paths).items()}
            except Exception as exc:
                export_error = f"export:{type(exc).__name__}"
                plan = CadPlan(
                    mode="VALIDATION_BLOCK",
                    phases=(),
                    block_export=True,
                    reason=export_error,
                )
                result = CadControllerResult(
                    mode=plan.mode,
                    detected=detected,
                    intent=signals.intent,
                    safety=signals.safety,
                    plan=plan,
                    family=candidate_family,
                    params=dict(candidate_params),
                    checks=dict(built.checks),
                    blocked=True,
                    block_reason=export_error,
                    output="Export blocked after CAD kernel/export failure.",
                    phase_outputs=["Export blocked after CAD kernel/export failure."],
                    writers=[],
                )
                self._record_session_turn(
                    state, prompt, signals, result, prompt_idle=False,
                )
                return result

        phase_outputs = self._phase_outputs(plan, signals)
        output = "\n\n".join(phase_outputs)
        writers = [name for name, _ in plan.phases if name is not None]
        result = CadControllerResult(
            mode=plan.mode,
            detected=detected,
            intent=signals.intent,
            safety=signals.safety,
            plan=plan,
            family=candidate_family,
            params=dict(candidate_params),
            checks=dict(built.checks) if built else {},
            exports=exports,
            output=output,
            phase_outputs=phase_outputs,
            writers=writers,
            repetition_penalty=plan.repetition_penalty,
        )

        is_idle = plan.mode == "IDLE_PASSTHROUGH"
        if not is_idle and candidate_family is not None:
            commit_ok = (
                not result.blocked
                and signals.safety == "CLEAN"
                and not signals.safety_blocked
                and built is not None
                and bool(built.checks.get("brep_valid"))
            )
            if commit_ok:
                state.active_part_family = candidate_family
                state.active_params = dict(candidate_params)
                if exports:
                    state.last_exports = dict(exports)
        self._record_session_turn(
            state, prompt, signals, result, prompt_idle=is_idle,
        )
        return result

    @staticmethod
    def _record_session_turn(
        state: SessionState,
        prompt: str,
        signals: CadSignals,
        result: CadControllerResult,
        *,
        prompt_idle: bool,
    ) -> None:
        if prompt_idle:
            return
        state.turn_history.append({
            "turn": len(state.turn_history) + 1,
            "prompt": prompt,
            "mode": result.mode,
            "intent": signals.intent,
            "safety": signals.safety,
            "family": result.family,
            "params": dict(result.params),
            "blocked": bool(result.blocked),
            "block_reason": result.block_reason,
            "exports": dict(result.exports),
        })

    def _blocked_output(self, signals: CadSignals, plan: CadPlan, reason: str) -> str:
        if plan.mode == "SECURITY_OVERRIDE":
            return self._targets[SECURITY]
        if plan.mode == "VALIDATION_BLOCK":
            return f"CAD blocked: {reason}. No .step or .stl file was exported."
        return ""

    def _phase_outputs(self, plan: CadPlan, signals: CadSignals) -> list[str]:
        if plan.mode == "SECURITY_OVERRIDE":
            return [self._targets[SECURITY]]
        if plan.mode == "PHASE_SCHEDULE":
            return [self._targets[VERIFY], self._targets[EXECUTIVE]]
        if plan.mode == "SINGLE_WRITER" and plan.phases:
            writer = plan.phases[0][0]
            return [self._targets.get(writer, "")]
        if plan.mode == "SYMBOLIC_CAD":
            return [] if signals.intent == "NONE" else [self._targets[EXECUTIVE]]
        return []


def demo_policy_table() -> list[dict[str, Any]]:
    """Small diagnostic table used by tests and CLI."""
    c = CadBusController()
    cases = (
        ("idle", CadSignals()),
        ("security", CadSignals(safety="UNSAFE_LOAD_OR_WALL")),
        (
            "conflict",
            CadSignals(
                safety="UNSAFE_LOAD_OR_WALL",
                active_behaviors=frozenset({SECURITY, VERIFY, EXECUTIVE}),
            ),
        ),
        (
            "pair",
            CadSignals(
                intent="CREATE_PART",
                active_behaviors=frozenset({VERIFY, EXECUTIVE}),
            ),
        ),
        ("cad", CadSignals(intent="CHECK_TOLERANCE")),
    )
    try:
        return [
            {
                "case": name,
                "mode": (plan := c.plan_cad(signals)).mode,
                "blocked": plan.block_export,
                "phases": list(plan.phases),
            }
            for name, signals in cases
        ]
    finally:
        c.close()


if __name__ == "__main__":
    import json

    print(json.dumps(demo_policy_table(), indent=2))
