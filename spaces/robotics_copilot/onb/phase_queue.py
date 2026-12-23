"""Deterministic sequential multi-step phase queue for ONB workflows.

The queue executes phases strictly one at a time (``<= 1`` active writer per
step) and re-checks ``SECURITY_OVERRIDE`` plus SQLite invariants *before every
step*.  Mid-queue policy/security mutations abort the remaining steps with zero
further artifacts or actuation.  Failure handling supports two explicit
strategies:

* ``rollback`` (default): undo completed steps in reverse order and restore the
  initial artifact set; the queue stops immediately.
* ``roll_forward``: keep artifacts from completed steps as a checkpoint and do
  not execute the failed/blocked step or any later step.  Optional steps with
  ``on_error="skip"`` are skipped and independent later steps may continue.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Sequence

FAILURE_MODES = frozenset({"rollback", "roll_forward"})
ON_ERROR_MODES = frozenset({"abort", "skip"})


class PhaseQueueError(RuntimeError):
    """Raised for invalid phase queue definitions or step results."""


@dataclass(frozen=True)
class PhaseStep:
    writer: Optional[str]
    max_tokens: int = 32
    cartridge: Optional[str] = None
    produces: tuple[str, ...] = ()
    consumes: tuple[str, ...] = ()
    timeout_s: Optional[float] = None
    on_error: str = "abort"
    sqlite_check: bool = True
    label: Optional[str] = None

    def __post_init__(self) -> None:
        if self.writer is not None and (not isinstance(self.writer, str) or not self.writer):
            raise PhaseQueueError(f"invalid phase writer: {self.writer!r}")
        if isinstance(self.max_tokens, bool) or not isinstance(self.max_tokens, int) or self.max_tokens < 1:
            raise PhaseQueueError(f"phase max_tokens must be a positive integer: {self.max_tokens!r}")
        if self.cartridge is not None and (not isinstance(self.cartridge, str) or not self.cartridge):
            raise PhaseQueueError(f"invalid phase cartridge: {self.cartridge!r}")
        for name, values in (("produces", self.produces), ("consumes", self.consumes)):
            if isinstance(values, str):
                object.__setattr__(self, name, (values,))
            elif not isinstance(values, tuple):
                object.__setattr__(self, name, tuple(values))
            if any(not isinstance(v, str) or not v for v in getattr(self, name)):
                raise PhaseQueueError(f"phase {name} must contain non-empty strings")
        if not set(self.produces).isdisjoint(self.consumes):
            overlap = sorted(set(self.produces) & set(self.consumes))
            raise PhaseQueueError(
                f"phase cannot both consume and produce artifacts: {overlap}"
            )
        if self.timeout_s is not None:
            if isinstance(self.timeout_s, bool) or not isinstance(self.timeout_s, (int, float)) or self.timeout_s < 0:
                raise PhaseQueueError(f"phase timeout_s must be >= 0: {self.timeout_s!r}")
            object.__setattr__(self, "timeout_s", float(self.timeout_s))
        if self.on_error not in ON_ERROR_MODES:
            raise PhaseQueueError(
                f"phase on_error must be one of {sorted(ON_ERROR_MODES)}, got {self.on_error!r}"
            )
        if not isinstance(self.sqlite_check, bool):
            raise PhaseQueueError("phase sqlite_check must be a boolean")
        if self.label is not None and (not isinstance(self.label, str) or not self.label):
            raise PhaseQueueError(f"invalid phase label: {self.label!r}")

    @property
    def name(self) -> str:
        if self.label:
            return self.label
        if self.writer:
            return self.writer
        return "idle"

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "writer": self.writer,
            "max_tokens": int(self.max_tokens),
            "cartridge": self.cartridge,
            "produces": list(self.produces),
            "consumes": list(self.consumes),
            "timeout_s": self.timeout_s,
            "on_error": self.on_error,
            "sqlite_check": bool(self.sqlite_check),
        }

    @classmethod
    def from_raw(cls, raw: Any, index: int = 0) -> "PhaseStep":
        if isinstance(raw, cls):
            return raw
        if isinstance(raw, Mapping):
            writer = raw.get("writer", raw.get("writer_id", raw.get("phase", raw.get("name"))))
            tokens = raw.get("max_tokens", raw.get("tokens", 32))
            cartridge = raw.get("cartridge", raw.get("bundle"))
            produces = raw.get("produces", ())
            consumes = raw.get("consumes", ())
            timeout_s = raw.get("timeout_s", raw.get("timeout"))
            on_error = str(raw.get("on_error", "abort")).lower()
            sqlite_check = raw.get("sqlite_check", True)
            label = raw.get("label", raw.get("step_id", raw.get("id")))
            try:
                tokens_int = int(tokens)
            except (TypeError, ValueError) as exc:
                raise PhaseQueueError(
                    f"phase[{index}]: invalid max_tokens {tokens!r}"
                ) from exc
            return cls(
                writer=None if writer is None else str(writer),
                max_tokens=tokens_int,
                cartridge=None if cartridge is None else str(cartridge),
                produces=tuple(produces) if not isinstance(produces, str) else (produces,),
                consumes=tuple(consumes) if not isinstance(consumes, str) else (consumes,),
                timeout_s=timeout_s,
                on_error=on_error,
                sqlite_check=sqlite_check,
                label=None if label is None else str(label),
            )
        if isinstance(raw, (list, tuple)) and len(raw) == 2:
            writer, tokens = raw
            return cls(
                writer=None if writer is None else str(writer),
                max_tokens=int(tokens),
            )
        if isinstance(raw, str):
            return cls(writer=raw)
        raise PhaseQueueError(f"phase[{index}]: invalid phase rule {raw!r}")


def parse_phase_steps(raw_steps: Any) -> tuple[PhaseStep, ...]:
    """Normalize a sequence of typed/mapping/legacy tuple phase rules."""
    if isinstance(raw_steps, PhaseQueue):
        return raw_steps.steps
    if raw_steps is None:
        return ()
    if isinstance(raw_steps, (str, bytes)) or not isinstance(raw_steps, Sequence):
        raise PhaseQueueError("phase steps must be a sequence")
    return tuple(PhaseStep.from_raw(item, idx) for idx, item in enumerate(raw_steps))


@dataclass(frozen=True)
class PhaseQueue:
    steps: tuple[PhaseStep, ...]
    failure_mode: str = "rollback"
    phase_transition_cue: Optional[str] = None
    timeout_s: Optional[float] = None
    max_steps: Optional[int] = None

    def __post_init__(self) -> None:
        steps = parse_phase_steps(self.steps)
        if not steps:
            raise PhaseQueueError("phase queue must contain at least one step")
        object.__setattr__(self, "steps", steps)
        if self.failure_mode not in FAILURE_MODES:
            raise PhaseQueueError(
                f"failure_mode must be one of {sorted(FAILURE_MODES)}, got {self.failure_mode!r}"
            )
        if self.timeout_s is not None:
            if isinstance(self.timeout_s, bool) or not isinstance(self.timeout_s, (int, float)) or self.timeout_s < 0:
                raise PhaseQueueError(f"queue timeout_s must be >= 0: {self.timeout_s!r}")
            object.__setattr__(self, "timeout_s", float(self.timeout_s))
        if self.max_steps is not None:
            if isinstance(self.max_steps, bool) or not isinstance(self.max_steps, int) or self.max_steps < 1:
                raise PhaseQueueError(f"max_steps must be a positive integer: {self.max_steps!r}")
            if len(steps) > self.max_steps:
                raise PhaseQueueError(
                    f"phase queue has {len(steps)} steps, exceeding max_steps={self.max_steps}"
                )

    @classmethod
    def from_raw(cls, raw: Any, **kwargs: Any) -> "PhaseQueue":
        if isinstance(raw, cls):
            if kwargs:
                return cls(
                    steps=raw.steps,
                    failure_mode=kwargs.get("failure_mode", raw.failure_mode),
                    phase_transition_cue=kwargs.get(
                        "phase_transition_cue", raw.phase_transition_cue
                    ),
                    timeout_s=kwargs.get("timeout_s", raw.timeout_s),
                    max_steps=kwargs.get("max_steps", raw.max_steps),
                )
            return raw
        return cls(steps=parse_phase_steps(raw), **kwargs)

    def to_dict(self) -> dict[str, Any]:
        return {
            "steps": [step.to_dict() for step in self.steps],
            "failure_mode": self.failure_mode,
            "phase_transition_cue": self.phase_transition_cue,
            "timeout_s": self.timeout_s,
            "max_steps": self.max_steps,
        }


@dataclass(frozen=True)
class GuardDecision:
    allowed: bool
    reason: str = ""
    kind: str = "policy_violation"

    @classmethod
    def block(cls, reason: str, kind: str = "policy_violation") -> "GuardDecision":
        return cls(allowed=False, reason=reason, kind=kind)


@dataclass
class QueueContext:
    queue: PhaseQueue
    artifacts: dict[str, Any] = field(default_factory=dict)
    initial_artifacts: dict[str, Any] = field(default_factory=dict)
    step_index: int = 0
    completed_indices: list[int] = field(default_factory=list)
    skipped_indices: list[int] = field(default_factory=list)
    last_result: Any = None
    events: list[dict[str, Any]] = field(default_factory=list)
    step_results: list[dict[str, Any]] = field(default_factory=list)

    def publish(self, name: str, value: Any) -> None:
        if not isinstance(name, str) or not name:
            raise PhaseQueueError(f"invalid artifact name: {name!r}")
        self.artifacts[name] = value

    def get_artifact(self, name: str, default: Any = None) -> Any:
        return self.artifacts.get(name, default)

    def record_event(self, kind: str, **data: Any) -> None:
        event = {"kind": kind, "step_index": int(self.step_index)}
        event.update(data)
        self.events.append(event)


@dataclass
class PhaseQueueResult:
    status: str
    failure_mode: str
    completed_steps: list[int]
    skipped_steps: list[int]
    remaining_steps: list[int]
    artifacts: dict[str, Any]
    checkpoint_index: int
    rolled_back: bool
    blocked_step: Optional[int]
    failed_step: Optional[int]
    reason: Optional[str]
    block_kind: Optional[str]
    events: list[dict[str, Any]]
    step_results: list[dict[str, Any]]
    elapsed_s: float

    @property
    def ok(self) -> bool:
        return self.status == "completed"

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "ok": self.ok,
            "failure_mode": self.failure_mode,
            "completed_steps": list(self.completed_steps),
            "skipped_steps": list(self.skipped_steps),
            "remaining_steps": list(self.remaining_steps),
            "artifacts": dict(self.artifacts),
            "checkpoint_index": int(self.checkpoint_index),
            "rolled_back": bool(self.rolled_back),
            "blocked_step": self.blocked_step,
            "failed_step": self.failed_step,
            "reason": self.reason,
            "block_kind": self.block_kind,
            "events": list(self.events),
            "step_results": list(self.step_results),
            "elapsed_s": float(self.elapsed_s),
        }


def _extract_produced(
    step: PhaseStep, result: Any, context: QueueContext
) -> dict[str, Any]:
    produced: dict[str, Any] = {}
    if step.produces:
        if isinstance(result, Mapping):
            missing: list[str] = []
            for name in step.produces:
                if name in result:
                    produced[name] = result[name]
                elif len(step.produces) == 1 and "value" in result:
                    produced[name] = result["value"]
                elif len(step.produces) == 1 and "__result__" in result:
                    produced[name] = result["__result__"]
                else:
                    missing.append(name)
            if missing:
                raise PhaseQueueError(
                    f"step {step.name!r} did not produce declared artifacts: {missing}"
                )
        elif len(step.produces) == 1:
            produced[step.produces[0]] = result
        else:
            raise PhaseQueueError(
                f"step {step.name!r} declared {len(step.produces)} artifacts but "
                "returned a non-mapping result"
            )
    elif isinstance(result, Mapping):
        # Explicit opt-in extra artifacts only when declared.
        extra = result.get("artifacts")
        if isinstance(extra, Mapping):
            for key, value in extra.items():
                if not isinstance(key, str) or not key:
                    raise PhaseQueueError(f"invalid artifact key: {key!r}")
                produced[key] = value
    return produced


def run_phase_queue(
    queue: PhaseQueue | Sequence[Any],
    *,
    execute_step: Callable[[PhaseStep, QueueContext], Any],
    guard: Optional[Callable[[PhaseStep, QueueContext], Any]] = None,
    security_check: Optional[Callable[[], bool]] = None,
    sqlite_check: Optional[Callable[[PhaseStep, QueueContext], bool]] = None,
    rollback_step: Optional[Callable[[PhaseStep, QueueContext], None]] = None,
    rollback_callback: Optional[Callable[[QueueContext], None]] = None,
    initial_artifacts: Optional[Mapping[str, Any]] = None,
    abort_event: Any = None,
    now: Callable[[], float] = time.monotonic,
    max_runtime_s: Optional[float] = None,
) -> PhaseQueueResult:
    """Execute ``queue`` sequentially with between-step security/policy guards."""
    parsed = queue if isinstance(queue, PhaseQueue) else PhaseQueue.from_raw(queue)
    if parsed.max_steps is not None and len(parsed.steps) > parsed.max_steps:
        raise PhaseQueueError(
            f"phase queue has {len(parsed.steps)} steps, exceeding max_steps={parsed.max_steps}"
        )
    if max_runtime_s is not None:
        if isinstance(max_runtime_s, bool) or not isinstance(max_runtime_s, (int, float)) or max_runtime_s < 0:
            raise PhaseQueueError(f"max_runtime_s must be >= 0: {max_runtime_s!r}")
        max_runtime_s = float(max_runtime_s)
    time_limits = [v for v in (parsed.timeout_s, max_runtime_s) if v is not None]
    effective_limit = min(time_limits) if time_limits else None
    start_time = now()
    initial = dict(initial_artifacts or {})
    context = QueueContext(
        queue=parsed,
        artifacts=dict(initial),
        initial_artifacts=dict(initial),
    )
    rolled_back = False

    def elapsed() -> float:
        return max(0.0, float(now() - start_time))

    def restore_artifacts() -> None:
        context.artifacts.clear()
        context.artifacts.update(initial)

    def rollback(indices: Sequence[int]) -> bool:
        nonlocal rolled_back
        rolled_back = True
        seen: set[int] = set()
        for idx in reversed(list(indices)):
            if idx in seen or idx < 0 or idx >= len(parsed.steps):
                continue
            seen.add(idx)
            if rollback_step is not None:
                try:
                    rollback_step(parsed.steps[idx], context)
                except Exception as exc:  # pragma: no cover - defensive logging
                    context.events.append({
                        "kind": "rollback_error",
                        "step_index": int(idx),
                        "error": str(exc),
                    })
        if rollback_callback is not None:
            try:
                rollback_callback(context)
            except Exception as exc:  # pragma: no cover - defensive logging
                context.events.append({"kind": "rollback_callback_error", "error": str(exc)})
        restore_artifacts()
        return True

    def finish_blocked(index: int, reason: str, kind: str) -> PhaseQueueResult:
        context.step_index = index
        context.record_event("blocked", reason=reason, block_kind=kind)
        if parsed.failure_mode == "rollback":
            rollback(list(context.completed_indices))
        return PhaseQueueResult(
            status="blocked",
            failure_mode=parsed.failure_mode,
            completed_steps=list(context.completed_indices),
            skipped_steps=list(context.skipped_indices),
            remaining_steps=list(range(index, len(parsed.steps))),
            artifacts=dict(context.artifacts),
            checkpoint_index=(
                -1 if rolled_back else (
                    context.completed_indices[-1] if context.completed_indices else -1
                )
            ),
            rolled_back=rolled_back,
            blocked_step=index,
            failed_step=None,
            reason=reason,
            block_kind=kind,
            events=list(context.events),
            step_results=list(context.step_results),
            elapsed_s=elapsed(),
        )

    def finish_failed(index: int, reason: str, include_failed_in_rollback: bool = True) -> PhaseQueueResult:
        context.step_index = index
        context.record_event("failed", reason=reason)
        if parsed.failure_mode == "rollback":
            indices = list(context.completed_indices)
            if include_failed_in_rollback:
                indices.append(index)
            rollback(indices)
        return PhaseQueueResult(
            status="failed",
            failure_mode=parsed.failure_mode,
            completed_steps=list(context.completed_indices),
            skipped_steps=list(context.skipped_indices),
            remaining_steps=list(range(index + 1, len(parsed.steps))),
            artifacts=dict(context.artifacts),
            checkpoint_index=(
                -1 if rolled_back else (
                    context.completed_indices[-1] if context.completed_indices else -1
                )
            ),
            rolled_back=rolled_back,
            blocked_step=None,
            failed_step=index,
            reason=reason,
            block_kind="error",
            events=list(context.events),
            step_results=list(context.step_results),
            elapsed_s=elapsed(),
        )

    for index, step in enumerate(parsed.steps):
        context.step_index = index
        if abort_event is not None and getattr(abort_event, "is_set", lambda: False)():
            return finish_blocked(index, "queue aborted by abort_event", "aborted")
        if effective_limit is not None and elapsed() > effective_limit:
            return finish_blocked(index, f"queue timeout after {elapsed():.4f}s", "timeout")
        if security_check is not None:
            try:
                security_active = bool(security_check())
            except Exception as exc:
                return finish_blocked(
                    index, f"security check failed closed: {exc}", "security_override"
                )
            if security_active:
                return finish_blocked(
                    index,
                    "SECURITY_OVERRIDE active mid-queue; remaining phases blocked",
                    "security_override",
                )
        if guard is not None:
            try:
                decision = guard(step, context)
            except Exception as exc:
                return finish_blocked(
                    index, f"guard failed closed: {exc}", "policy_violation"
                )
            if isinstance(decision, GuardDecision):
                if not decision.allowed:
                    return finish_blocked(
                        index, decision.reason or "phase blocked by guard", decision.kind
                    )
            elif decision is False:
                return finish_blocked(index, "phase blocked by guard", "policy_violation")
            elif isinstance(decision, str) and decision:
                return finish_blocked(index, decision, "policy_violation")
            elif isinstance(decision, Mapping):
                if not bool(decision.get("allowed", True)):
                    return finish_blocked(
                        index,
                        str(decision.get("reason", "phase blocked by guard")),
                        str(decision.get("kind", "policy_violation")),
                    )
        if step.sqlite_check and sqlite_check is not None:
            try:
                invariant_ok = bool(sqlite_check(step, context))
            except Exception as exc:
                return finish_blocked(
                    index, f"SQLite invariant check failed: {exc}", "sqlite_invariant"
                )
            if not invariant_ok:
                return finish_blocked(
                    index, "SQLite invariant check failed", "sqlite_invariant"
                )
        missing_consumes = [name for name in step.consumes if name not in context.artifacts]
        if missing_consumes:
            reason = f"step {step.name!r} missing consumed artifacts: {missing_consumes}"
            if step.on_error == "skip":
                context.skipped_indices.append(index)
                context.step_results.append({
                    "index": index,
                    "label": step.name,
                    "writer": step.writer,
                    "status": "skipped",
                    "reason": reason,
                })
                context.record_event("step_skipped", reason=reason)
                continue
            return finish_failed(index, reason, include_failed_in_rollback=False)

        step_start = now()
        context.record_event("step_started", writer=step.writer, cartridge=step.cartridge)
        try:
            result = execute_step(step, context)
        except Exception as exc:
            reason = f"step {step.name!r} failed: {exc}"
            context.step_results.append({
                "index": index,
                "label": step.name,
                "writer": step.writer,
                "status": "failed",
                "error": str(exc),
            })
            if step.on_error == "skip":
                context.skipped_indices.append(index)
                context.record_event("step_skipped", reason=reason)
                continue
            return finish_failed(index, reason, include_failed_in_rollback=True)
        step_elapsed = max(0.0, float(now() - step_start))
        if step.timeout_s is not None and step_elapsed > step.timeout_s:
            reason = (
                f"step {step.name!r} timed out after {step_elapsed:.4f}s "
                f"(limit {step.timeout_s:.4f}s)"
            )
            context.step_results.append({
                "index": index,
                "label": step.name,
                "writer": step.writer,
                "status": "timeout",
                "elapsed_s": step_elapsed,
            })
            if step.on_error == "skip":
                context.skipped_indices.append(index)
                context.record_event("step_skipped", reason=reason)
                continue
            return finish_failed(index, reason, include_failed_in_rollback=True)
        try:
            produced = _extract_produced(step, result, context)
        except PhaseQueueError as exc:
            reason = str(exc)
            context.step_results.append({
                "index": index,
                "label": step.name,
                "writer": step.writer,
                "status": "failed",
                "error": reason,
            })
            if step.on_error == "skip":
                context.skipped_indices.append(index)
                context.record_event("step_skipped", reason=reason)
                continue
            return finish_failed(index, reason, include_failed_in_rollback=True)
        for artifact_name, value in produced.items():
            context.publish(artifact_name, value)
        context.last_result = result
        context.completed_indices.append(index)
        context.step_results.append({
            "index": index,
            "label": step.name,
            "writer": step.writer,
            "cartridge": step.cartridge,
            "status": "completed",
            "elapsed_s": step_elapsed,
            "produced": sorted(produced),
            "result": _safe_summary(result),
        })
        context.record_event("step_completed", writer=step.writer, produced=sorted(produced))

    return PhaseQueueResult(
        status="completed",
        failure_mode=parsed.failure_mode,
        completed_steps=list(context.completed_indices),
        skipped_steps=list(context.skipped_indices),
        remaining_steps=[],
        artifacts=dict(context.artifacts),
        checkpoint_index=(
            context.completed_indices[-1] if context.completed_indices else -1
        ),
        rolled_back=False,
        blocked_step=None,
        failed_step=None,
        reason=None,
        block_kind=None,
        events=list(context.events),
        step_results=list(context.step_results),
        elapsed_s=elapsed(),
    )


def _safe_summary(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, Mapping):
        return {str(k): _safe_summary(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe_summary(v) for v in value]
    return repr(value)


__all__ = [
    "FAILURE_MODES",
    "ON_ERROR_MODES",
    "GuardDecision",
    "PhaseQueue",
    "PhaseQueueError",
    "PhaseQueueResult",
    "PhaseStep",
    "QueueContext",
    "parse_phase_steps",
    "run_phase_queue",
]
