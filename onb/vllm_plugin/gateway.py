"""Async ONB gateway around vLLM's ``LLM`` / ``AsyncLLM`` client interface.

This module deliberately lives **outside** the GPU worker: the vLLM model hook
and logits processor only run the frozen trunk, sensor taps, `> L_fork`
modulators and schema masks.  Planes 2, 4 and 5 execute here through the
standard vLLM client API:

* **Plane 2 / Plane 4** — ``onb.grounding.v1``:
  ``scatter_and_extract(raw_input) -> batched vLLM generate() -> sanity_gate()``.
* **Plane 5 (tools)** — ``onb.tool.v1``: invoke a deterministic
  :class:`~onb.tool.SymbolicTool` on the decoded batch and consume its
  standardized ``ToolOutcome``.
* **Plane 5 (blackboard)** — ``onb.blackboard.v1``: record attempts and commit
  verified facts through :class:`~onb.blackboard.SQLiteGovernor`; regressions
  and failed sanity gates use the governor's non-destructive rollback.
* **Observability** — ``onb.trace.v2`` spans for grounding/constraint/fork/
  modulator/tool/rollback and a schema-valid turn record.

The gateway is intentionally thin: generation can be satisfied by a sync
``LLM`` client, an async ``AsyncLLM`` client, or a test double.  No vLLM import
is needed unless a live client itself is passed in.
"""

from __future__ import annotations

import asyncio
import copy
import inspect
import json
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from ..abi import validate_trace_record
from ..blackboard import GovernorError, MaxHopsExceeded, SQLiteGovernor
from ..grounding import (
    GROUNDING_SCHEMA,
    GroundedBatch,
    GroundingResult,
    PassThroughGrounding,
)
from ..permissions import PermissionGate
from ..tool import TOOL_SCHEMA, SymbolicTool, ToolOutcome
from ..trace import TRACE_SCHEMA_V2, TRACE_V2_SPANS, TraceRecorder

GATEWAY_SCHEMA = "onb.vllm.gateway.v1"


class GatewayError(RuntimeError):
    """Raised when the gateway cannot execute a vLLM stage."""


@dataclass
class GatewayResult:
    """Result of one grounded/tool/blackboard gateway turn."""

    schema: str = GATEWAY_SCHEMA
    turn_id: str = ""
    raw_input: Any = None
    prompts: List[str] = field(default_factory=list)
    texts: List[str] = field(default_factory=list)
    raw_outputs: List[Any] = field(default_factory=list)
    decoded_outputs: Any = None
    grounded: Optional[GroundedBatch] = None
    grounding_result: Optional[GroundingResult] = None
    tool_outcome: Optional[ToolOutcome] = None
    attempt: Any = None
    commit: Any = None
    rollback: Any = None
    route: Dict[str, Any] = field(default_factory=dict)
    security_override: bool = False
    backend_selected: Optional[str] = None
    permission_check: Optional[Dict[str, Any]] = None
    latencies_ms: Dict[str, float] = field(default_factory=dict)
    spans: Dict[str, List[Dict[str, Any]]] = field(default_factory=dict)
    span_records: List[Dict[str, Any]] = field(default_factory=list)
    turn_record: Optional[Dict[str, Any]] = None

    @property
    def ok(self) -> bool:
        if self.grounding_result is not None and not self.grounding_result.ok:
            return False
        if self.tool_outcome is not None and not self.tool_outcome.ok:
            return False
        return True

    @property
    def trace_records(self) -> List[Dict[str, Any]]:
        rows = list(self.span_records)
        if self.turn_record is not None:
            rows.append(self.turn_record)
        return rows

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "turn_id": self.turn_id,
            "prompts": list(self.prompts),
            "texts": list(self.texts),
            "decoded_outputs": self.decoded_outputs,
            "grounding": self.grounding_result.to_dict()
            if self.grounding_result is not None
            else None,
            "tool": self.tool_outcome.to_dict() if self.tool_outcome is not None else None,
            "attempt": self.attempt.to_dict()
            if hasattr(self.attempt, "to_dict")
            else self.attempt,
            "commit": self.commit.to_dict()
            if hasattr(self.commit, "to_dict")
            else self.commit,
            "rollback": self.rollback.to_dict()
            if hasattr(self.rollback, "to_dict")
            else self.rollback,
            "route": dict(self.route),
            "security_override": bool(self.security_override),
            "backend_selected": self.backend_selected,
            "permission_check": dict(self.permission_check) if self.permission_check else None,
            "latencies_ms": dict(self.latencies_ms),
            "spans": {k: list(v) for k, v in self.spans.items()},
            "trace_records": len(self.trace_records),
            "ok": self.ok,
        }


def _json_default(value: Any) -> Any:
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if isinstance(value, (set, frozenset, tuple)):
        return list(value)
    return str(value)


def _parse_json_or_text(text: str) -> Any:
    raw = str(text).strip()
    try:
        return json.loads(raw)
    except Exception:
        # Try the last balanced-ish JSON object/array substring.
        for open_ch, close_ch in (("{", "}"), ("[", "]")):
            start = raw.find(open_ch)
            end = raw.rfind(close_ch)
            if 0 <= start < end:
                try:
                    return json.loads(raw[start : end + 1])
                except Exception:
                    continue
    return str(text)


def _override_from_value(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, bool):
        return value
    if isinstance(value, Mapping):
        value = value.get("action", value.get("mode", value.get("override")))
        return _override_from_value(value)
    text = str(value).strip().upper().replace("-", "_").replace(" ", "_")
    return text in {
        "SECURITY_OVERRIDE",
        "SECURITYOVERRIDE",
        "BLOCK",
        "REFUSE",
        "OVERRIDE",
    }


class ONBGateway:
    """Thin async gateway for Planes 2/4/5 around a vLLM ``LLM``/``AsyncLLM``."""

    schema = GATEWAY_SCHEMA

    def __init__(
        self,
        engine: Any = None,
        *,
        generate_fn: Optional[Callable[..., Any]] = None,
        grounding: Any = None,
        tool: Any = None,
        governor: Optional[SQLiteGovernor] = None,
        trace: Any = None,
        prompt_builder: Optional[Callable[..., Any]] = None,
        output_parser: Optional[Callable[..., Any]] = None,
        sampling_params_factory: Optional[Callable[..., Any]] = None,
        tool_payload_builder: Optional[Callable[..., Any]] = None,
        commit_validator: Optional[Callable[[Mapping[str, Any], Mapping[str, Any]], bool]] = None,
        permission_gate: Optional[PermissionGate] = None,
        manage_job: bool = True,
        max_hops: int = 2,
        fork: Any = None,
    ) -> None:
        self.engine = engine
        self.generate_fn = generate_fn
        self.grounding = grounding or PassThroughGrounding()
        self.tool = tool
        self.governor = governor
        self.trace = self._normalise_trace(trace)
        self.prompt_builder = prompt_builder
        self.output_parser = output_parser
        self.sampling_params_factory = sampling_params_factory
        self.tool_payload_builder = tool_payload_builder
        self.commit_validator = commit_validator
        self.permission_gate = permission_gate
        self.manage_job = bool(manage_job)
        self.max_hops = int(max_hops)
        self.fork = fork

    @staticmethod
    def _normalise_trace(trace: Any) -> TraceRecorder:
        if trace is None:
            return TraceRecorder(schema=TRACE_SCHEMA_V2)
        if isinstance(trace, (str, Path)):
            return TraceRecorder(path=trace, schema=TRACE_SCHEMA_V2)
        if getattr(trace, "schema", None) != TRACE_SCHEMA_V2:
            raise ValueError(
                "ONBGateway requires a TraceRecorder(schema='onb.trace.v2') "
                "to emit v2 Plane spans"
            )
        return trace

    # -- generation client adapter -----------------------------------------
    @staticmethod
    def _extract_text(item: Any) -> str:
        if isinstance(item, str):
            return item
        if isinstance(item, Mapping):
            if isinstance(item.get("outputs"), (list, tuple)) and item["outputs"]:
                return ONBGateway._extract_text(item["outputs"][0])
            if "text" in item and item["text"] is not None:
                return str(item["text"])
        outputs = getattr(item, "outputs", None)
        if outputs:
            first = outputs[0]
            text = getattr(first, "text", None)
            if text is not None:
                return str(text)
            if isinstance(first, Mapping) and "text" in first:
                return str(first["text"])
        text = getattr(item, "text", None)
        if text is not None:
            return str(text)
        return str(item)

    async def _collect_maybe_async(self, value: Any) -> Any:
        if inspect.isawaitable(value):
            return await value
        if hasattr(value, "__aiter__"):
            last = None
            async for item in value:
                last = item
            return last
        return value

    async def generate(
        self,
        prompts: Sequence[str],
        sampling_params: Any = None,
        request_ids: Optional[Sequence[str]] = None,
    ) -> Tuple[List[Any], List[str]]:
        """Call a sync ``LLM``, async ``AsyncLLM``, or custom generate_fn."""
        prompt_list = [str(p) for p in prompts]
        if not prompt_list:
            return [], []
        rids = list(request_ids or ()) or [
            f"onb-{uuid.uuid4().hex[:12]}" for _ in prompt_list
        ]
        fn = self.generate_fn or getattr(self.engine, "generate", None)
        if not callable(fn):
            raise GatewayError(
                "ONBGateway requires engine.generate or generate_fn"
            )
        raw_results: list[Any]
        if self.generate_fn is not None:
            try:
                result = fn(prompt_list, sampling_params)
            except TypeError:
                result = fn(prompt_list, sampling_params, rids)
            result = await self._collect_maybe_async(result)
            if isinstance(result, (list, tuple)):
                raw_results = list(result)
            else:
                raw_results = [result]
        else:
            try:
                params = list(inspect.signature(fn).parameters.keys())
            except Exception:
                params = []
            per_request_style = (
                ("prompts" not in params and "prompt" in params)
                or ("request_id" in params and "prompts" not in params)
            )

            async def _one(prompt: str, rid: str) -> Any:
                try:
                    result = fn(prompt, sampling_params, request_id=rid)
                except TypeError:
                    result = fn(prompt, sampling_params, rid)
                return await self._collect_maybe_async(result)

            if per_request_style:
                collected = await asyncio.gather(
                    *[_one(p, r) for p, r in zip(prompt_list, rids)]
                )
                raw_results = list(collected)
            else:
                def _sync_call() -> Any:
                    try:
                        return fn(prompt_list, sampling_params)
                    except TypeError:
                        return fn(prompts=prompt_list, sampling_params=sampling_params)

                if inspect.iscoroutinefunction(fn):
                    result = await fn(prompt_list, sampling_params)
                else:
                    result = await asyncio.to_thread(_sync_call)
                result = await self._collect_maybe_async(result)
                if isinstance(result, (list, tuple)):
                    raw_results = list(result)
                else:
                    raw_results = [result]
        texts = [self._extract_text(item) for item in raw_results]
        return raw_results, texts

    # -- prompt / decoding helpers -----------------------------------------
    def _build_prompts(self, raw_input: Any, grounded: GroundedBatch) -> List[str]:
        if callable(self.prompt_builder):
            try:
                built = self.prompt_builder(raw_input, grounded)
            except TypeError:
                try:
                    built = self.prompt_builder(grounded)
                except TypeError:
                    built = self.prompt_builder(raw_input)
            return [str(p) for p in (built if isinstance(built, (list, tuple)) else [built])]
        meta = grounded.metadata or {}
        if isinstance(meta.get("prompts"), (list, tuple)):
            return [str(p) for p in meta["prompts"]]
        if grounded.micro_tasks:
            prompts: list[str] = []
            for task in grounded.micro_tasks:
                if isinstance(task, Mapping) and task.get("prompt") is not None:
                    prompts.append(str(task["prompt"]))
                else:
                    prompts.append(str(task))
            return prompts
        if isinstance(raw_input, str):
            return [raw_input]
        if isinstance(raw_input, Mapping) and raw_input.get("prompt") is not None:
            return [str(raw_input["prompt"])]
        return [json.dumps(raw_input, sort_keys=False, default=_json_default)]

    def _parse_outputs(
        self,
        texts: Sequence[str],
        raw_input: Any,
        grounded: GroundedBatch,
    ) -> Any:
        parser = self.output_parser
        if parser is None:
            return [_parse_json_or_text(t) for t in texts]
        try:
            sig = inspect.signature(parser)
            positional = [
                p
                for p in sig.parameters.values()
                if p.kind
                in (
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    inspect.Parameter.VAR_POSITIONAL,
                )
            ]
            variadic = any(
                p.kind == inspect.Parameter.VAR_POSITIONAL
                for p in sig.parameters.values()
            )
            n = len(positional)
        except Exception:
            n = 3
            variadic = False
        if variadic or n >= 3:
            return parser(list(texts), raw_input, grounded)
        if n == 2:
            return [parser(t, grounded) for t in texts]
        if n == 1:
            return [parser(t) for t in texts]
        return [_parse_json_or_text(t) for t in texts]

    @staticmethod
    def _attach_extra_args(sampling_params: Any, extra_args: Mapping[str, Any]) -> Any:
        if not extra_args:
            return sampling_params
        if sampling_params is None:
            return None
        try:
            cloned = copy.copy(sampling_params)
            existing = getattr(cloned, "extra_args", None)
            merged = dict(existing) if isinstance(existing, Mapping) else {}
            merged.update(extra_args)
            setattr(cloned, "extra_args", merged)
            return cloned
        except Exception:
            return sampling_params

    # -- Plane 2/4/5 execution ---------------------------------------------
    async def run_grounded(
        self,
        raw_input: Any,
        *,
        prompts: Optional[Sequence[str]] = None,
        sampling_params: Any = None,
        grounding: Any = None,
        tool: Any = None,
        governor: Optional[SQLiteGovernor] = None,
        job_id: Optional[str] = None,
        turn_id: Optional[str] = None,
        trace: Any = None,
        extra_args: Optional[Mapping[str, Any]] = None,
        cartridge: Any = None,
        schema_template: Any = None,
        entity_slots: Any = None,
        override_action: Any = None,
        fork: Any = None,
        request_ids: Optional[Sequence[str]] = None,
        tool_payload: Any = None,
    ) -> GatewayResult:
        grounding_obj = grounding or self.grounding
        tool_obj = tool if tool is not None else self.tool
        governor_obj = governor if governor is not None else self.governor
        trace_obj = self._normalise_trace(trace) if trace is not None else self.trace
        fork_obj = fork if fork is not None else self.fork
        tid = str(turn_id or f"onb-{uuid.uuid4().hex[:12]}")
        step_index = 0
        span_records: list[dict[str, Any]] = []
        spans: dict[str, list[dict[str, Any]]] = {}
        latencies: dict[str, float] = {
            "prefill": 0.0,
            "sensors": 0.0,
            "arbitration": 0.0,
            "backend": 0.0,
            "tool": 0.0,
            "decode": 0.0,
        }

        def emit_span(
            name: str,
            duration_ms: float,
            data: Any = None,
            *,
            status: str = "ok",
        ) -> dict[str, Any]:
            if name not in TRACE_V2_SPANS:
                raise ValueError(f"unknown onb.trace.v2 span {name!r}")
            row = trace_obj.emit_span(
                name,
                turn_id=tid,
                status=status,
                duration_ms=max(0.0, float(duration_ms)),
                data=data,
                step_index=step_index,
            )
            span_records.append(row)
            span_payload = dict(row.get("span") or {"name": name})
            spans.setdefault(name, []).append(span_payload)
            return row

        # Assemble per-request custom args (Planes 3/4 communicate via xargs).
        extra: dict[str, Any] = dict(extra_args or {})
        if cartridge is not None:
            extra.setdefault("onb_cartridge", cartridge)
        if schema_template is not None:
            extra.setdefault("onb_schema_template", schema_template)
        if entity_slots is not None:
            extra.setdefault("onb_entity_slots", entity_slots)
        if override_action is not None:
            extra.setdefault("onb_override_action", override_action)
        override = _override_from_value(extra.get("onb_override_action"))
        has_constraint = extra.get("onb_schema_template") is not None
        has_modulator = extra.get("onb_cartridge") is not None

        # Fork span metadata (no weight mutation happens in the gateway).
        if fork_obj is not None:
            fork_dict = (
                fork_obj.to_dict() if hasattr(fork_obj, "to_dict") else dict(fork_obj)
            )
        else:
            fork_dict = {
                "schema": "onb.fork.v2",
                "prefill_lora_off": True,
            }
        emit_span(
            "fork",
            latencies["arbitration"],
            {
                "fork": fork_dict,
                "prefill_lora_off": True,
                "gateway_side": True,
            },
        )

        # Plane 2: grounding scatter/extract
        t0 = time.perf_counter()
        try:
            grounded = grounding_obj.scatter_and_extract(raw_input)
        except Exception as exc:
            dur = (time.perf_counter() - t0) * 1000.0
            latencies["sensors"] += dur
            emit_span(
                "grounding",
                dur,
                {"stage": "scatter_and_extract", "error": str(exc)},
                status="error",
            )
            turn_row = trace_obj.record_turn(
                turn_id=tid,
                prompt=raw_input if isinstance(raw_input, str) else str(raw_input),
                prompt_tokens=0,
                route={"level1": None, "level2": None, "mode": "IDLE_PASSTHROUGH"},
                security_override=False,
                backend_selected="native",
                latencies_ms=latencies,
                payload=str(raw_input),
                spans=spans,
                event="turn",
                step_index=step_index,
            )
            return GatewayResult(
                turn_id=tid,
                raw_input=raw_input,
                route={"level1": None, "level2": None, "mode": "IDLE_PASSTHROUGH"},
                span_records=span_records,
                spans=spans,
                turn_record=turn_row,
                latencies_ms=latencies,
            )
        scatter_ms = (time.perf_counter() - t0) * 1000.0
        latencies["sensors"] += scatter_ms
        emit_span(
            "grounding",
            scatter_ms,
            {
                "stage": "scatter_and_extract",
                "micro_tasks": len(grounded.micro_tasks),
                "symbols": len(grounded.symbols),
                "schema": GROUNDING_SCHEMA,
            },
        )

        if has_constraint:
            emit_span(
                "constraint",
                latencies["sensors"],
                {
                    "schema_contract": "onb.schema.v2",
                    "property_order_preserved": True,
                    "sort_keys": False,
                    "gateway_side": False,
                },
            )
        if has_modulator:
            emit_span(
                "modulator",
                latencies["arbitration"],
                {
                    "cartridge": extra.get("onb_cartridge")
                    if isinstance(extra.get("onb_cartridge"), (str, Mapping))
                    else str(extra.get("onb_cartridge")),
                    "prefill_lora_off": True,
                    "upper_layers_only": True,
                },
            )

        prompt_list = (
            [str(p) for p in (prompts if isinstance(prompts, (list, tuple)) else [prompts])]
            if prompts is not None
            else self._build_prompts(raw_input, grounded)
        )
        if self.sampling_params_factory is not None:
            try:
                sp = self.sampling_params_factory(prompt_list, grounded, extra)
            except TypeError:
                sp = self.sampling_params_factory(prompt_list, extra)
        else:
            sp = self._attach_extra_args(sampling_params, extra)
        if self.generate_fn is not None or self.engine is not None:
            tg = time.perf_counter()
            try:
                raw_outputs, texts = await self.generate(
                    prompt_list,
                    sp,
                    request_ids=request_ids,
                )
            except Exception as exc:
                gen_ms = (time.perf_counter() - tg) * 1000.0
                latencies["prefill"] += gen_ms
                emit_span(
                    "grounding",
                    gen_ms,
                    {"stage": "batched_generate", "error": str(exc)},
                    status="error",
                )
                raise
            gen_ms = (time.perf_counter() - tg) * 1000.0
            latencies["prefill"] += gen_ms
        else:
            raw_outputs, texts = [], []
            gen_ms = 0.0
        emit_span(
            "grounding",
            gen_ms,
            {
                "stage": "batched_generate",
                "batch_size": len(prompt_list),
                "tokens_or_chars": sum(len(t) for t in texts),
                "raw_outputs": len(raw_outputs),
            },
        )

        decoded = self._parse_outputs(texts, raw_input, grounded)
        ts = time.perf_counter()
        grounding_result = grounding_obj.sanity_gate(decoded, raw_input, grounded)
        gate_ms = (time.perf_counter() - ts) * 1000.0
        latencies["sensors"] += gate_ms
        emit_span(
            "grounding",
            gate_ms,
            {
                "stage": "sanity_gate",
                "ok": bool(grounding_result.ok),
                "error_types": list(grounding_result.error_types),
                "blame_ids": list(grounding_result.blame_ids),
            },
            status="ok" if grounding_result.ok else "error",
        )

        # Permission gate (optional) before tool/blackboard mutations.
        permission_check: Optional[dict[str, Any]] = None
        if self.permission_gate is not None:
            op = "tool" if tool_obj is not None else "writer"
            try:
                permission_check = dict(self.permission_gate.check(op))
            except Exception as exc:
                permission_check = {"allowed": False, "operation": op, "reason": str(exc)}
                if tool_obj is not None:
                    tool_obj = None  # fail closed

        tool_outcome: Optional[ToolOutcome] = None
        attempt = None
        commit = None
        rollback = None
        if tool_obj is not None and grounding_result.ok:
            if tool_payload is not None:
                payload = tool_payload
            elif callable(self.tool_payload_builder):
                payload = self.tool_payload_builder(decoded, raw_input, grounded)
            else:
                payload = decoded
            t_tool = time.perf_counter()
            try:
                outcome = tool_obj.invoke(
                    payload,
                    context={
                        "raw_input": raw_input,
                        "grounded": grounded,
                        "decoded": decoded,
                        "turn_id": tid,
                        "extra_args": extra,
                    },
                )
                if inspect.isawaitable(outcome):
                    outcome = await outcome
                if isinstance(outcome, ToolOutcome):
                    tool_outcome = outcome
                elif isinstance(outcome, Mapping):
                    tool_outcome = ToolOutcome(**dict(outcome))
                else:
                    tool_outcome = ToolOutcome(
                        status="error",
                        blame_ids=(),
                        facts_json={},
                        diagnostics={"unexpected_outcome": repr(outcome)},
                    )
            except Exception as exc:
                tool_outcome = ToolOutcome(
                    status="error",
                    blame_ids=(),
                    facts_json={},
                    diagnostics={"error": str(exc)},
                )
            tool_ms = (time.perf_counter() - t_tool) * 1000.0
            latencies["tool"] += tool_ms
            emit_span(
                "tool",
                tool_ms,
                tool_outcome.to_dict(),
                status="ok" if tool_outcome.ok else "error",
            )

            if governor_obj is not None and job_id:
                jid = str(job_id)
                if self.manage_job:
                    try:
                        governor_obj.get_job(jid)
                    except GovernorError:
                        governor_obj.begin_job(
                            jid,
                            kind="vllm_gateway",
                            payload={
                                "turn_id": tid,
                                "schema": GATEWAY_SCHEMA,
                                "cartridge": extra.get("onb_cartridge"),
                            },
                            max_hops=self.max_hops,
                        )
                try:
                    existing_attempts = governor_obj.list_attempts(jid)
                    hop = len(existing_attempts) + 1
                    attempt = governor_obj.record_attempt(
                        jid,
                        hop=hop,
                        patch={
                            "turn_id": tid,
                            "tool": getattr(tool_obj, "name", type(tool_obj).__name__),
                            "payload_signature": str(payload)[:256],
                        },
                        scope="vllm_gateway",
                        status=tool_outcome.status,
                        accepted=tool_outcome.ok,
                        diagnostic=tool_outcome.to_dict(),
                    )
                    if tool_outcome.ok:
                        commit = governor_obj.commit_facts(
                            jid,
                            tool_outcome.facts_json,
                            validator=self.commit_validator,
                        )
                        if getattr(commit, "rolled_back", False):
                            tr = time.perf_counter()
                            governed_rollback = governor_obj.rollback(jid)
                            rb_ms = (time.perf_counter() - tr) * 1000.0
                            latencies["tool"] += rb_ms
                            rollback = governed_rollback
                            emit_span(
                                "rollback",
                                rb_ms,
                                {
                                    "job_id": jid,
                                    "reason": "commit_rollback_on_regress",
                                    "commit": commit.to_dict()
                                    if hasattr(commit, "to_dict")
                                    else commit,
                                    "rolled_back_facts": governed_rollback.to_dict()
                                    if hasattr(governed_rollback, "to_dict")
                                    else governed_rollback,
                                },
                                status="rolled_back",
                            )
                    else:
                        tr = time.perf_counter()
                        governed_rollback = governor_obj.rollback(jid)
                        rb_ms = (time.perf_counter() - tr) * 1000.0
                        latencies["tool"] += rb_ms
                        rollback = governed_rollback
                        emit_span(
                            "rollback",
                            rb_ms,
                            {
                                "job_id": jid,
                                "reason": f"tool_status:{tool_outcome.status}",
                                "blame_ids": list(tool_outcome.blame_ids),
                                "rolled_back_facts": governed_rollback.to_dict()
                                if hasattr(governed_rollback, "to_dict")
                                else governed_rollback,
                            },
                            status="rolled_back",
                        )
                except MaxHopsExceeded as exc:
                    tr = time.perf_counter()
                    governed_rollback = governor_obj.rollback(jid)
                    rb_ms = (time.perf_counter() - tr) * 1000.0
                    latencies["tool"] += rb_ms
                    rollback = governed_rollback
                    emit_span(
                        "rollback",
                        rb_ms,
                        {
                            "job_id": jid,
                            "reason": f"max_hops_exceeded:{exc}",
                            "rolled_back_facts": governed_rollback.to_dict()
                            if hasattr(governed_rollback, "to_dict")
                            else governed_rollback,
                        },
                        status="rolled_back",
                    )

        elif not grounding_result.ok and governor_obj is not None and job_id:
            jid = str(job_id)
            try:
                if self.manage_job:
                    try:
                        governor_obj.get_job(jid)
                    except GovernorError:
                        governor_obj.begin_job(
                            jid,
                            kind="vllm_gateway",
                            payload={"turn_id": tid, "schema": GATEWAY_SCHEMA},
                            max_hops=self.max_hops,
                        )
                tr = time.perf_counter()
                governed_rollback = governor_obj.rollback(jid)
                rb_ms = (time.perf_counter() - tr) * 1000.0
                latencies["sensors"] += rb_ms
                rollback = governed_rollback
                emit_span(
                    "rollback",
                    rb_ms,
                    {
                        "job_id": jid,
                        "reason": "grounding_sanity_gate_failed",
                        "error_types": list(grounding_result.error_types),
                        "blame_ids": list(grounding_result.blame_ids),
                    },
                    status="rolled_back",
                )
            except GovernorError:
                pass

        if override:
            mode = "SECURITY_OVERRIDE"
        elif has_constraint or has_modulator:
            mode = "PHASE_SCHEDULE"
        else:
            mode = "IDLE_PASSTHROUGH"
        backend_selected = (
            "constrained_json"
            if has_constraint
            else ("lora" if has_modulator else "native")
        )
        route = {
            "level1": None,
            "level2": None,
            "mode": mode,
            "fired_sensors": [],
        }
        latencies["backend"] += gen_ms
        latencies["decode"] = 0.0
        latencies = {k: float(max(0.0, v)) for k, v in latencies.items()}
        prompt_text = (
            raw_input
            if isinstance(raw_input, str)
            else json.dumps(raw_input, sort_keys=False, default=_json_default)
        )
        turn_row = trace_obj.record_turn(
            turn_id=tid,
            prompt=prompt_text,
            prompt_tokens=len(prompt_text.split()),
            route=route,
            security_override=override,
            sqlite_rule_hit=(
                f"{job_id}:{tool_outcome.status}"
                if job_id and tool_outcome is not None
                else None
            ),
            permission_check=permission_check,
            backend_selected=backend_selected,
            tool_executed=tool_outcome.to_dict() if tool_outcome is not None else None,
            latencies_ms=latencies,
            payload=prompt_text,
            spans=spans,
            event="turn",
            step_index=step_index,
        )
        result = GatewayResult(
            turn_id=tid,
            raw_input=raw_input,
            prompts=prompt_list,
            texts=texts,
            raw_outputs=raw_outputs,
            decoded_outputs=decoded,
            grounded=grounded,
            grounding_result=grounding_result,
            tool_outcome=tool_outcome,
            attempt=attempt,
            commit=commit,
            rollback=rollback,
            route=route,
            security_override=override,
            backend_selected=backend_selected,
            permission_check=permission_check,
            latencies_ms=latencies,
            spans=spans,
            span_records=span_records,
            turn_record=turn_row,
        )
        return result

    # Convenience alias and sync wrapper for CLI/scripts.
    async def execute(self, raw_input: Any, **kwargs: Any) -> GatewayResult:
        return await self.run_grounded(raw_input, **kwargs)

    def run_grounded_sync(self, raw_input: Any, **kwargs: Any) -> GatewayResult:
        return asyncio.run(self.run_grounded(raw_input, **kwargs))

    def describe(self) -> dict[str, Any]:
        return {
            "schema": GATEWAY_SCHEMA,
            "grounding_schema": GROUNDING_SCHEMA,
            "tool_schema": TOOL_SCHEMA,
            "trace_schema": self.trace.schema,
            "engine": type(self.engine).__name__ if self.engine is not None else None,
            "has_generate_fn": callable(self.generate_fn),
            "has_tool": self.tool is not None,
            "has_governor": self.governor is not None,
            "manage_job": bool(self.manage_job),
            "max_hops": int(self.max_hops),
        }


__all__ = [
    "GATEWAY_SCHEMA",
    "GatewayError",
    "GatewayResult",
    "ONBGateway",
]
