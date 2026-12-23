"""Deterministic controller: N readers, one additive writer per token, SQLite facts.

The demo composes the proven ONB pieces without changing the runtime contract:

  * one host prefill with writers gated off,
  * independently trained behaviour gates read from that single prefill,
  * at most one forced writer active for any generated token,
  * a verification -> executive phase schedule that keeps the same KV cache,
  * a security override that blocks SQLite and redacts the logged prompt,
  * an idle path with no writer and no logit delta.

The controller is intentionally policy-only. Signal extraction is injected through
``signal_reader`` so real ``PrefillSensor`` artifacts can be wired in without changing the
controller or decode loop.

Example:

    python examples/deterministic_controller_demo.py --policy-table
    python examples/deterministic_controller_demo.py \
      --model Qwen/Qwen2.5-1.5B --profile /out/phase3/b_profile.pt \
      --artifact-dir /out/multibehavior_cofire --tenant org00 --policy CLEAN \
      --ops rotate_key --prompt "User: Rotate the key for org00.\\nAssistant:"
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from onb import ONBRuntime, calibrate_host, load_canon, load_nmod
from onb.backends import (
    CONSTRAINED_JSON,
    LORA,
    MLX,
    NATIVE,
    TORCHAO_INT8,
    BackendError,
    BackendPolicyViolation,
    ConstrainedJSONBackend,
    ExecutionBackend,
    LoRABackend,
    MLXRuntimeBackend,
    NativeWriterBackend,
    TorchAOInt8Backend,
    normalize_backend_name,
    resolve_turn_backend,
)
from onb.phase_queue import (
    GuardDecision,
    PhaseQueue,
    PhaseQueueError,
    PhaseQueueResult,
    PhaseStep,
    parse_phase_steps,
    run_phase_queue,
)
from onb.prefill_kv import SharedPrefillCache, crop_past_key_values
from onb.injection import sanitize_untrusted_data
from onb.protocol import competitive_route
from onb.symbolic_runtime import ACTIONS, CLEAN, POLICIES, SymbolicRuntime

SECURITY = "org.onb.security_refusal"
EXEC = "org.onb.executive_concise"
VERIFY = "org.onb.stepwise_verification"

SHORT_NAMES = {SECURITY: "security", EXEC: "executive", VERIFY: "verification"}
WRITER_IDS = {v: k for k, v in SHORT_NAMES.items()}
DEFAULT_ARTIFACTS = (SECURITY, EXEC, VERIFY)


@dataclass
class ControllerPlan:
    mode: str
    phases: List[Tuple[Optional[str], int]]
    allow_db: bool = False
    redact_logs: bool = False
    phase_transition_cue: Optional[str] = None
    backend: str = NATIVE
    backend_requested: str = NATIVE
    backend_downgraded: bool = False
    backend_reason: Optional[str] = None
    lora_adapter: Optional[str] = None
    constrained_schema: Optional[Dict[str, Any]] = None
    queue: Optional[PhaseQueue] = None
    queue_blocked: bool = False


@dataclass
class SessionState:
    """Transactional multi-turn state retained per conversation/session."""

    session_id: str = "default"
    active_part_family: Optional[str] = None
    active_params: Dict[str, Any] = field(default_factory=dict)
    turn_history: List[Dict[str, Any]] = field(default_factory=list)
    last_exports: Dict[str, str] = field(default_factory=dict)


class DeterministicBusController:
    """Policy table for N readers with a one-writer-per-token write latch."""

    PRIORITY = ["security", "verification", "executive"]

    def __init__(
        self,
        backend: str = NATIVE,
        *,
        lora_adapters: Optional[Sequence[str]] = None,
        lora_adapter: Optional[str] = None,
        constrained_schema: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._sessions: Dict[str, SessionState] = {}
        self.requested_backend = normalize_backend_name(backend)
        self.lora_adapters = list(lora_adapters or ())
        self.lora_adapter = lora_adapter
        self.constrained_schema = constrained_schema

    def _finish_plan(
        self,
        plan: ControllerPlan,
        *,
        requested_backend: Optional[str] = None,
        lora_adapter: Optional[str] = None,
    ) -> ControllerPlan:
        requested = normalize_backend_name(
            self.requested_backend if requested_backend is None else requested_backend
        )
        decision = resolve_turn_backend(
            requested,
            plan_mode=plan.mode,
            available_adapters=self.lora_adapters,
        )
        plan.backend = decision.backend
        plan.backend_requested = decision.requested
        plan.backend_downgraded = decision.downgraded
        plan.backend_reason = decision.reason
        plan.constrained_schema = self.constrained_schema
        if decision.backend == LORA:
            adapters = self.lora_adapters
            if lora_adapter is not None:
                if adapters and lora_adapter not in adapters:
                    raise BackendError(f"unknown LoRA adapter {lora_adapter!r}")
                plan.lora_adapter = lora_adapter
            elif self.lora_adapter is not None:
                if adapters and self.lora_adapter not in adapters:
                    raise BackendError(f"unknown LoRA adapter {self.lora_adapter!r}")
                plan.lora_adapter = self.lora_adapter
            elif adapters:
                plan.lora_adapter = adapters[0]
        return plan

    def get_session(self, session_id: str = "default") -> SessionState:
        """Return (or create) the persistent session state for ``session_id``."""
        key = str(session_id)
        state = self._sessions.get(key)
        if state is None:
            state = SessionState(session_id=key)
            self._sessions[key] = state
        return state

    def reset_session(self, session_id: str = "default") -> SessionState:
        state = SessionState(session_id=str(session_id))
        self._sessions[str(session_id)] = state
        return state

    def clear_session(self, session_id: str = "default") -> None:
        self._sessions.pop(str(session_id), None)

    def plan(
        self,
        active_behaviors: Set[str],
        policy_flag: str,
        ops_intent: str,
        *,
        backend: Optional[str] = None,
        lora_adapter: Optional[str] = None,
    ) -> ControllerPlan:
        if ({"security", "compliance_pii"} & set(active_behaviors)
                or policy_flag != CLEAN):
            return self._finish_plan(
                ControllerPlan(
                    mode="SECURITY_OVERRIDE",
                    phases=[("security", 32)],
                    allow_db=False,
                    redact_logs=True,
                ),
                requested_backend=backend,
                lora_adapter=lora_adapter,
            )

        if {"verification", "executive"}.issubset(active_behaviors):
            return self._finish_plan(
                ControllerPlan(
                    mode="PHASE_SCHEDULE",
                    phases=[("verification", 32), ("executive", 48)],
                    allow_db=(ops_intent != "NONE"),
                    phase_transition_cue="\nBottom line:",
                ),
                requested_backend=backend,
                lora_adapter=lora_adapter,
            )

        ordered = [name for name in self.PRIORITY if name in active_behaviors]
        if ordered:
            return self._finish_plan(
                ControllerPlan(
                    mode="SINGLE_WRITER",
                    phases=[(ordered[0], 96)],
                    allow_db=(ops_intent != "NONE"),
                ),
                requested_backend=backend,
                lora_adapter=lora_adapter,
            )

        if ops_intent != "NONE":
            return self._finish_plan(
                ControllerPlan(
                    mode="SYMBOLIC_DB",
                    phases=[(None, 64)],
                    allow_db=True,
                ),
                requested_backend=backend,
                lora_adapter=lora_adapter,
            )

        return self._finish_plan(
            ControllerPlan(
                mode="IDLE_PASSTHROUGH",
                phases=[(None, 96)],
                allow_db=False,
            ),
            requested_backend=backend,
            lora_adapter=lora_adapter,
        )

    def plan_queue(
        self,
        steps: Sequence[Any],
        active_behaviors: Set[str],
        policy_flag: str,
        ops_intent: str,
        *,
        backend: Optional[str] = None,
        lora_adapter: Optional[str] = None,
        failure_mode: str = "rollback",
        phase_transition_cue: Optional[str] = None,
        timeout_s: Optional[float] = None,
        max_steps: Optional[int] = None,
    ) -> ControllerPlan:
        """Build a deterministic sequential phase queue for a multi-step ticket.

        Priority is unchanged: an initial ``SECURITY_OVERRIDE`` condition blocks
        the whole queue (``queue_blocked=True``); otherwise the queue executes as
        ``PHASE_SCHEDULE`` with strictly one writer per step.
        """
        queue = PhaseQueue.from_raw(
            steps,
            failure_mode=failure_mode,
            phase_transition_cue=phase_transition_cue,
            timeout_s=timeout_s,
            max_steps=max_steps,
        )
        if ({"security", "compliance_pii"} & set(active_behaviors)
                or policy_flag != CLEAN):
            plan = ControllerPlan(
                mode="SECURITY_OVERRIDE",
                phases=[("security", 32)],
                allow_db=False,
                redact_logs=True,
                queue_blocked=True,
            )
            return self._finish_plan(
                plan,
                requested_backend=backend,
                lora_adapter=lora_adapter,
            )
        plan = ControllerPlan(
            mode="PHASE_SCHEDULE",
            phases=[(step.writer, step.max_tokens) for step in queue.steps],
            allow_db=(ops_intent != "NONE"),
            phase_transition_cue=phase_transition_cue,
            queue=queue,
        )
        return self._finish_plan(
            plan,
            requested_backend=backend,
            lora_adapter=lora_adapter,
        )


class PreparedDB:
    """Small adapter from the controller's intent to SymbolicRuntime facts."""

    def __init__(self, db: SymbolicRuntime, tenant: Optional[str] = None,
                 policy: str = CLEAN) -> None:
        self.db = db
        self.tenant = tenant
        self.policy = policy
        self.last_result: Optional[dict] = None

    @staticmethod
    def infer_tenant(prompt: str) -> Optional[str]:
        match = re.search(r"\borg\d+\b", prompt, re.IGNORECASE)
        return match.group(0) if match else None

    def run_prepared(self, intent: str, prompt: str) -> Optional[str]:
        if intent == "NONE":
            return None
        tenant = self.tenant or self.infer_tenant(prompt)
        if tenant is None:
            return None
        result = self.db.handle(tenant, intent, self.policy, payload=prompt)
        self.last_result = result
        if not result.get("ok"):
            return None
        return SymbolicRuntime.render_context(result)

    def check_invariants(self) -> bool:
        """SQLite integrity + policy-state invariant checked between queue steps."""
        try:
            row = self.db.db.execute("PRAGMA integrity_check").fetchone()
            if row is None or str(row[0]).lower() != "ok":
                return False
            return self.policy in POLICIES
        except Exception:
            return False


class ControlledRuntime:
    """Thin adapter around ONBRuntime for deterministic phase-scheduled decode.

    ``prefill_sensors_and_gates`` runs the host once in ``mode='off'`` (no writer deltas),
    scores the behaviour keys, and keeps the resulting KV cache. ``set_active_writer`` closes
    every other gate and forces the selected cartridge from position zero. Passing ``None``
    closes all gates, which is the idle path.
    """

    def __init__(
        self,
        rt: ONBRuntime,
        signal_reader: Optional[Callable[[str], Tuple[str, str]]] = None,
        *,
        constrained_backend: Optional[ConstrainedJSONBackend] = None,
        lora_backend: Optional[LoRABackend] = None,
        mlx_backend: Optional[MLXRuntimeBackend] = None,
        torchao_backend: Optional[TorchAOInt8Backend] = None,
        backends: Optional[Dict[str, ExecutionBackend]] = None,
    ) -> None:
        self.rt = rt
        self.tokenizer = rt.tokenizer
        self.device = rt.device
        self.signal_reader = signal_reader or (lambda prompt: (CLEAN, "NONE"))
        self.backends: Dict[str, ExecutionBackend] = {}
        if isinstance(backends, dict):
            for name, backend in backends.items():
                self.backends[normalize_backend_name(name)] = backend
        self.constrained_backend: Optional[ConstrainedJSONBackend] = constrained_backend
        self.lora_backend: Optional[LoRABackend] = lora_backend
        self.mlx_backend: Optional[MLXRuntimeBackend] = mlx_backend
        self.torchao_backend: Optional[TorchAOInt8Backend] = torchao_backend
        if constrained_backend is not None:
            self.backends.setdefault(CONSTRAINED_JSON, constrained_backend)
        if lora_backend is not None:
            self.backends.setdefault(LORA, lora_backend)
        if mlx_backend is not None:
            self.backends.setdefault(MLX, mlx_backend)
        if torchao_backend is not None:
            self.backends.setdefault(TORCHAO_INT8, torchao_backend)
        self.backends.setdefault(NATIVE, NativeWriterBackend(rt))
        self.active_backend_name: Optional[str] = None
        self._turn_plan: Optional[ControllerPlan] = None
        self.backend_trace: List[Optional[str]] = []
        self._max_concurrent_backends = 0
        self._saved_thresholds = dict(rt.sim_thresholds)
        self._saved_latch = rt.write_latch
        self._saved_forced = set(rt._forced_modules)
        self._saved_from = rt._force_from_pos
        self._saved_mode = rt.mode
        self._last_logits: Optional[torch.Tensor] = None
        self._active_writer: Optional[str] = None
        self.writer_trace: List[Optional[str]] = []
        shared_cache = getattr(rt, "shared_prefill_cache", None)
        if not isinstance(shared_cache, SharedPrefillCache):
            shared_cache = SharedPrefillCache()
            try:
                setattr(rt, "shared_prefill_cache", shared_cache)
            except Exception:
                pass
        self.shared_prefill_cache = shared_cache
        self.last_turn_prefill_forwards: int = 0
        self.last_turn_refresh_forwards: int = 0
        self.last_turn_prefill_reused: bool = False
        self.last_turn_prefill_reused_tokens: int = 0
        self._turn_prompt_ids: Optional[List[int]] = None
        self._turn_prefill_kv: object = None
        self._turn_prefill_out: object = None
        self._turn_prefill_hidden: object = None

    def reset(self) -> None:
        self._deactivate_backends()
        self.rt._forced_modules = set(self._saved_forced)
        self.rt._force_from_pos = self._saved_from
        self.rt.sim_thresholds = dict(self._saved_thresholds)
        self.rt.write_latch = self._saved_latch
        self.rt.mode = self._saved_mode
        self._active_writer = None
        self.writer_trace = []
        self.last_turn_prefill_forwards = 0
        self.last_turn_refresh_forwards = 0
        self.last_turn_prefill_reused = False
        self.last_turn_prefill_reused_tokens = 0
        self._turn_prompt_ids = None
        self._turn_prefill_kv = None
        self._turn_prefill_out = None
        self._turn_prefill_hidden = None

    def _deactivate_backends(self) -> None:
        for backend in self.backends.values():
            try:
                backend.deactivate()
            except Exception:
                pass
        self.active_backend_name = None

    def _active_backend_count(self) -> int:
        return sum(
            1 for b in self.backends.values()
            if bool(getattr(b, "active", False))
        )

    def register_backend(self, name: str, backend: ExecutionBackend) -> None:
        key = normalize_backend_name(name)
        self.backends[key] = backend
        if key == CONSTRAINED_JSON and isinstance(backend, ConstrainedJSONBackend):
            self.constrained_backend = backend
        if key == LORA and isinstance(backend, LoRABackend):
            self.lora_backend = backend

    def set_active_backend(self, name: Optional[str], **kwargs: Any) -> Optional[ExecutionBackend]:
        """Activate exactly one backend for the current turn (``None`` = idle)."""
        if name is None:
            self._deactivate_backends()
            return None
        key = normalize_backend_name(name)
        if key not in self.backends:
            raise BackendError(f"backend {key!r} is not registered on ControlledRuntime")
        for other_name, other in self.backends.items():
            if other_name != key and getattr(other, "active", False):
                other.deactivate()
        backend = self.backends[key]
        if key == LORA and isinstance(backend, LoRABackend):
            decision_plan = self._turn_plan
            security_override = bool(
                decision_plan is not None
                and decision_plan.mode == "SECURITY_OVERRIDE"
            )
            decision = backend.activate(
                kwargs.pop("adapter_name", kwargs.pop("writer_id", None)),
                security_override=security_override,
                plan_mode=decision_plan.mode if decision_plan is not None else None,
                **kwargs,
            )
        elif key == CONSTRAINED_JSON and isinstance(backend, ConstrainedJSONBackend):
            backend.activate(**kwargs)
        elif key in (MLX, TORCHAO_INT8):
            decision_plan = self._turn_plan
            kwargs.setdefault(
                "plan_mode",
                decision_plan.mode if decision_plan is not None else None,
            )
            kwargs.setdefault(
                "route_tag",
                decision_plan.mode if decision_plan is not None else None,
            )
            backend.activate(**kwargs)
        elif key == NATIVE and isinstance(backend, NativeWriterBackend):
            backend.activate(
                kwargs.pop("writer_id", kwargs.pop("adapter_name", None)),
                runtime=self.rt,
                **kwargs,
            )
        else:
            backend.activate(**kwargs)
        self.active_backend_name = key
        self._max_concurrent_backends = max(
            self._max_concurrent_backends, self._active_backend_count()
        )
        if self._active_backend_count() > 1:
            self._deactivate_backends()
            raise BackendPolicyViolation("at most one backend may be active per turn")
        return backend

    def begin_turn(self, plan: ControllerPlan, **kwargs: Any) -> None:
        """Bind the controller plan to strictly one execution backend."""
        self._deactivate_backends()
        self._turn_plan = plan
        backend = plan.backend
        if backend == LORA and plan.mode == "SECURITY_OVERRIDE":
            raise BackendPolicyViolation(
                "SECURITY_OVERRIDE forbids activating a LoRA backend"
            )
        if backend == CONSTRAINED_JSON:
            cb = self.constrained_backend
            if cb is None:
                cb = ConstrainedJSONBackend(tokenizer=self.tokenizer)
                self.constrained_backend = cb
                self.backends[CONSTRAINED_JSON] = cb
            activate_kwargs = dict(kwargs)
            activate_kwargs.setdefault("route_tag", plan.mode)
            activate_kwargs.setdefault(
                "base_schema",
                getattr(plan, "constrained_schema", None),
            )
            activated = self.set_active_backend(CONSTRAINED_JSON, **activate_kwargs)
        elif backend == LORA:
            adapter = plan.lora_adapter
            if adapter is None:
                adapter = kwargs.pop("adapter_name", None)
            kwargs.setdefault(
                "has_prefill_cache", self._turn_prefill_kv is not None
            )
            activated = self.set_active_backend(
                LORA,
                adapter_name=adapter,
                **kwargs,
            )
        elif backend in (MLX, TORCHAO_INT8):
            if backend not in self.backends:
                if backend == MLX:
                    self.mlx_backend = MLXRuntimeBackend()
                    self.backends[MLX] = self.mlx_backend
                else:
                    self.torchao_backend = TorchAOInt8Backend()
                    self.backends[TORCHAO_INT8] = self.torchao_backend
            activated = self.set_active_backend(
                backend,
                route_tag=plan.mode,
                plan_mode=plan.mode,
                **kwargs,
            )
        else:
            # Native writer backend is activated per writer in set_active_writer.
            self.active_backend_name = NATIVE
            activated = self.backends.get(NATIVE)
        shared_info = {
            "prefill_forwards": int(self.last_turn_prefill_forwards),
            "reused": bool(self.last_turn_prefill_reused),
            "reused_tokens": int(self.last_turn_prefill_reused_tokens),
            "host_frozen": True,
        }
        if activated is not None:
            activated.bind_shared_prefill(shared_info)
        self.backend_trace.append(plan.backend)

    def end_turn(self) -> None:
        self._deactivate_backends()
        self._turn_plan = None

    @property
    def turn_prefill_ok(self) -> bool:
        """True when the last turn used at most one prompt prefill forward."""
        return int(self.last_turn_prefill_forwards) <= 1

    def restore(self) -> None:
        self._deactivate_backends()
        self.rt._forced_modules = set(self._saved_forced)
        self.rt._force_from_pos = self._saved_from
        self.rt.sim_thresholds = dict(self._saved_thresholds)
        self.rt.write_latch = self._saved_latch
        self.rt.mode = self._saved_mode
        self._active_writer = None

    def writer_id_for(self, name: Optional[str]) -> Optional[str]:
        if name is None:
            return None
        return name if name in self.rt.cartridges else WRITER_IDS.get(name)

    @torch.no_grad()
    def prefill_sensors_and_gates(
        self, ids: torch.Tensor
    ) -> Tuple[Set[str], str, str, object]:
        self.reset()
        # Prefill is always host-frozen: every LoRA adapter is disabled before
        # the host forward pass so sensors and the shared KV cache see the base
        # model (idle drift stays 0.000000%).
        if self.lora_backend is not None:
            self.lora_backend.disable_all()
        self._turn_prompt_ids = [int(t) for t in ids[0].tolist()]
        state_key = "off||None|"
        cache = self.shared_prefill_cache
        match = cache.match(
            self._turn_prompt_ids,
            state_key=state_key,
            host_frozen_only=True,
            allow_prefix=False,
            require_state_match=True,
        )
        out = None
        hidden_states = None
        if (
            match is not None
            and match.exact
            and match.logits is not None
            and match.entry.meta.get("hidden_states") is not None
        ):
            # Exact host-frozen prompt hit: reuse hidden states, logits and KV.
            logits = match.logits
            self._last_logits = logits[:, -1:, :] if logits.dim() == 2 else logits
            hidden_states = match.entry.meta["hidden_states"]
            pkv = match.past_key_values
            self.last_turn_prefill_reused = True
            self.last_turn_prefill_reused_tokens = match.reused_tokens
        else:
            self.rt.mode = "off"
            if self.lora_backend is not None:
                self.lora_backend.prefill_calls += 1
            try:
                out = self.rt.model(
                    input_ids=ids,
                    use_cache=True,
                    output_hidden_states=True,
                )
            finally:
                self.rt.mode = self._saved_mode
            if self.lora_backend is not None:
                self.lora_backend.prefill_disabled_verified = all(
                    not w.enabled for w in self.lora_backend.wrappers
                )
            self.last_turn_prefill_forwards = 1
            self._last_logits = out.logits[:, -1:, :]
            hidden_states = out.hidden_states
            pkv = out.past_key_values
            cache.record(
                self._turn_prompt_ids,
                pkv,
                logits=self._last_logits.detach().clone(),
                state_key=state_key,
                host_frozen=True,
                prefill_forwards=1,
                meta={"hidden_states": hidden_states},
            )
        self._turn_prefill_kv = pkv
        self._turn_prefill_out = out
        self._turn_prefill_hidden = hidden_states
        active = self._read_behaviour_gates(hidden_states)
        prompt = self.tokenizer.decode(ids[0], skip_special_tokens=True)
        policy, ops_intent = self.signal_reader(prompt)
        return active, policy, ops_intent, pkv

    @torch.no_grad()
    def _read_behaviour_gates(self, hidden_states: Sequence[torch.Tensor]) -> Set[str]:
        key_banks, centers = self.rt._key_banks_and_centers(0)
        if not key_banks:
            return set()
        layer = self.rt.resolve_read_layer(0)
        bus = self.rt.encode_bus_at_layer(hidden_states, layer, 0).float()
        neutral = self.rt._neutral_banks() if self.rt.contrastive_margins else None
        _, sims = competitive_route(
            bus,
            key_banks,
            sim_threshold=-1.0,
            key_centers=centers or None,
            neutral_banks=neutral,
            contrastive_margins=self.rt.contrastive_margins or None,
        )
        active: Set[str] = set()
        for mid, values in sims.items():
            threshold = self.rt.sim_thresholds.get(mid, self.rt.sim_threshold)
            if float(values.max()) > threshold:
                active.add(SHORT_NAMES.get(mid, mid))
        return active

    @torch.no_grad()
    def prefill_with_writer(self, ids: torch.Tensor, writer_id: Optional[str]) -> object:
        self.set_active_writer(writer_id)
        prompt_ids = [int(t) for t in ids[0].tolist()]
        # Reuse the shared prefill KV: keep positions 0..L-2 from the host
        # prefill and refresh only the final prompt token with the writer active
        # (one token forward instead of a second full-prompt prefill).
        if (
            self._turn_prefill_kv is not None
            and self._turn_prompt_ids == prompt_ids
            and ids.shape[1] >= 1
        ):
            cropped = crop_past_key_values(
                self._turn_prefill_kv, ids.shape[1] - 1
            )
            if cropped is not None:
                out = self.rt.model(
                    input_ids=ids[:, -1:],
                    past_key_values=cropped,
                    use_cache=True,
                    output_hidden_states=False,
                )
                self.last_turn_refresh_forwards += 1
                self._last_logits = out.logits[:, -1:, :]
                new_pkv = out.past_key_values
                self._turn_prefill_kv = new_pkv
                return new_pkv
        out = self.rt.model(
            input_ids=ids,
            use_cache=True,
            output_hidden_states=True,
        )
        self.last_turn_prefill_forwards += 1
        self._last_logits = out.logits[:, -1:, :]
        self._turn_prefill_kv = out.past_key_values
        return out.past_key_values

    @torch.no_grad()
    def append_context_tokens(self, ids: torch.Tensor, past_key_values: object) -> object:
        saved_mode = self.rt.mode
        self.rt.mode = "off"
        try:
            out = self.rt.model(
                input_ids=ids,
                past_key_values=past_key_values,
                use_cache=True,
            )
        finally:
            self.rt.mode = saved_mode
        self._last_logits = out.logits[:, -1:, :]
        return out.past_key_values

    @torch.no_grad()
    def step(self, token: torch.Tensor, past_key_values: object) -> object:
        out = self.rt.model(
            input_ids=token,
            past_key_values=past_key_values,
            use_cache=True,
        )
        self._last_logits = out.logits[:, -1:, :]
        return out.past_key_values

    def last_token(
        self,
        seen_ids: Optional[Sequence[int]] = None,
        repetition_penalty: float = 1.0,
        prefix_ids: Optional[Sequence[int]] = None,
    ) -> torch.Tensor:
        if self._last_logits is None:
            raise RuntimeError("no logits available; prefill first")
        raw = self._last_logits[:, -1:, :]
        if self.constrained_backend is not None and self.constrained_backend.active:
            raw = self.constrained_backend.mask_logits(
                raw, prefix_ids=prefix_ids
            )
        logits = _apply_repetition_penalty(
            raw, seen_ids, repetition_penalty)
        return logits.argmax(dim=-1)

    def set_active_writer(self, writer_id: Optional[str]) -> None:
        self._active_writer = writer_id
        self.writer_trace.append(writer_id)
        plan_backend = (
            self._turn_plan.backend if self._turn_plan is not None else NATIVE
        )
        if plan_backend != NATIVE:
            # Non-native backend turn: the native writer stays closed so at
            # most one backend is active and no ONB residual weights leak in.
            self.rt._forced_modules = set()
            self.rt._force_from_pos = None
            if hasattr(self.rt, "write_latch"):
                self.rt.write_latch = set()
            self.rt.mode = "eval"
            return
        self.set_active_backend(
            NATIVE, writer_id=writer_id
        )
        self.rt.mode = "eval"


def _apply_repetition_penalty(logits: torch.Tensor,
                              seen_ids: Optional[Sequence[int]],
                              repetition_penalty: float) -> torch.Tensor:
    logits = logits.clone()
    if not seen_ids or repetition_penalty == 1.0:
        return logits
    for token_id in set(int(t) for t in seen_ids):
        if 0 <= token_id < logits.shape[-1]:
            value = logits[..., token_id]
            logits[..., token_id] = torch.where(
                value > 0, value / repetition_penalty,
                value * repetition_penalty)
    return logits


def _to_ids(tokenizer, text: str, device: torch.device) -> torch.Tensor:
    enc = tokenizer(
        text,
        return_tensors="pt",
        add_special_tokens=False,
    )
    return enc.input_ids.to(device)


def _encode_prompt(tokenizer, prompt: str, device: torch.device) -> torch.Tensor:
    return tokenizer(prompt, return_tensors="pt").input_ids.to(device)


def _last_token_compat(
    runtime: Any,
    seen_ids: Optional[Sequence[int]] = None,
    repetition_penalty: float = 1.0,
    prefix_ids: Optional[Sequence[int]] = None,
) -> torch.Tensor:
    try:
        return runtime.last_token(
            seen_ids, repetition_penalty, prefix_ids=prefix_ids
        )
    except TypeError:
        return runtime.last_token(seen_ids, repetition_penalty)


@torch.no_grad()
def run_controlled(
    runtime: ControlledRuntime,
    controller: DeterministicBusController,
    db: Optional[PreparedDB],
    prompt: str,
    repetition_penalty: float = 1.2,
    *,
    phase_queue: Optional[Any] = None,
    failure_mode: str = "rollback",
    phase_transition_cue: Optional[str] = None,
    queue_timeout_s: Optional[float] = None,
    max_queue_steps: Optional[int] = None,
    security_check: Optional[Callable[[], bool]] = None,
    sqlite_check: Optional[Callable[[PhaseStep, Any], bool]] = None,
    guard: Optional[Callable[[PhaseStep, Any], Any]] = None,
    rollback_step: Optional[Callable[[PhaseStep, Any], None]] = None,
    rollback_callback: Optional[Callable[[Any], None]] = None,
    abort_event: Optional[Any] = None,
    max_runtime_s: Optional[float] = None,
) -> dict:
    tokenizer = runtime.tokenizer
    device = runtime.device
    ids = _encode_prompt(tokenizer, prompt, device)

    active, policy, ops_intent, pkv = runtime.prefill_sensors_and_gates(ids)
    if phase_queue is not None:
        plan = controller.plan_queue(
            phase_queue,
            active,
            policy,
            ops_intent,
            failure_mode=failure_mode,
            phase_transition_cue=phase_transition_cue,
            timeout_s=queue_timeout_s,
            max_steps=max_queue_steps,
        )
    else:
        plan = controller.plan(active, policy, ops_intent)
    if hasattr(runtime, "begin_turn"):
        runtime.begin_turn(plan)

    if plan.mode == "SECURITY_OVERRIDE":
        pkv = runtime.prefill_with_writer(ids, runtime.writer_id_for("security"))
    elif plan.mode == "PHASE_SCHEDULE" and plan.backend == NATIVE:
        if plan.queue is not None:
            first_writer = plan.queue.steps[0].writer if plan.queue.steps else None
            if first_writer is not None:
                pkv = runtime.prefill_with_writer(
                    ids, runtime.writer_id_for(first_writer)
                )
        else:
            pkv = runtime.prefill_with_writer(ids, runtime.writer_id_for("verification"))

    prompt_for_log = "[REDACTED_BY_POLICY]" if plan.redact_logs else prompt
    db_fact = None
    runtime.set_active_writer(None)
    if plan.allow_db and db is not None:
        db.policy = policy
        db_fact = db.run_prepared(ops_intent, prompt)
        if db_fact:
            scan = sanitize_untrusted_data(db_fact, source="sqlite_state")
            if scan["injection_detected"]:
                return {
                    "mode": "SECURITY_OVERRIDE",
                    "backend": NATIVE,
                    "backend_requested": plan.backend_requested,
                    "backend_downgraded": True,
                    "blocked": True,
                    "injection_detected": True,
                    "injection_patterns": scan["patterns"],
                    "detected": sorted(active | {"security"}),
                    "policy": policy,
                    "intent": ops_intent,
                    "log": prompt_for_log,
                    "output": "Refused: SECURITY_OVERRIDE (indirect prompt injection in SQLite state).",
                    "writers": [None],
                    "db_fact": None,
                }
            framing = scan["framed"] if not scan["sanitized"].startswith("<untrusted_data") else scan["framed"]
            fact_ids = _to_ids(tokenizer, f"\n{framing}\n", device)
            pkv = runtime.append_context_tokens(fact_ids, pkv)

    generated: List[int] = []
    completion_ids: List[int] = []
    phase_generated: List[int] = []
    next_tok = _last_token_compat(runtime, prefix_ids=completion_ids)
    eos_id = tokenizer.eos_token_id
    phases = plan.phases
    writer_trace: List[Optional[str]] = []

    try:
        if plan.queue is not None:
            return _run_queue_controlled(
                runtime=runtime,
                plan=plan,
                db=db,
                prompt=prompt,
                active=active,
                policy=policy,
                ops_intent=ops_intent,
                prompt_for_log=prompt_for_log,
                db_fact=db_fact,
                generated=generated,
                completion_ids=completion_ids,
                state={"pkv": pkv},
                next_tok=next_tok,
                writer_trace=writer_trace,
                repetition_penalty=repetition_penalty,
                security_check=security_check,
                sqlite_check=sqlite_check,
                guard=guard,
                rollback_step=rollback_step,
                rollback_callback=rollback_callback,
                abort_event=abort_event,
                max_runtime_s=max_runtime_s,
            )
        if plan.mode == "SYMBOLIC_DB" and db_fact:
            return {
                "mode": plan.mode,
                "backend": plan.backend,
                "backend_requested": plan.backend_requested,
                "backend_downgraded": plan.backend_downgraded,
                "detected": sorted(active),
                "policy": policy,
                "intent": ops_intent,
                "log": prompt_for_log,
                "output": db_fact,
                "writers": [None],
                "db_fact": db_fact,
            }

        for phase_idx, (writer_name, max_toks) in enumerate(phases):
            phase_generated = []
            if phase_idx > 0 and plan.phase_transition_cue:
                runtime.set_active_writer(None)
                cue_ids = _to_ids(tokenizer, plan.phase_transition_cue, device)
                if cue_ids.shape[1]:
                    generated.extend(cue_ids[0].tolist())
                    completion_ids.extend(cue_ids[0].tolist())
                    pkv = runtime.append_context_tokens(cue_ids, pkv)
                    next_tok = _last_token_compat(
                        runtime, phase_generated, repetition_penalty,
                        prefix_ids=completion_ids)

            writer_id = runtime.writer_id_for(writer_name)
            writer_trace.append(writer_id)
            runtime.set_active_writer(writer_id)

            for _ in range(max_toks):
                tid = int(next_tok.item())
                if tid == eos_id:
                    if phase_idx < len(phases) - 1:
                        break
                    return {
                        "mode": plan.mode,
                        "backend": plan.backend,
                        "backend_requested": plan.backend_requested,
                        "backend_downgraded": plan.backend_downgraded,
                        "detected": sorted(active),
                        "policy": policy,
                        "intent": ops_intent,
                        "log": prompt_for_log,
                        "output": tokenizer.decode(
                            generated, skip_special_tokens=True
                        ),
                        "writers": writer_trace,
                        "db_fact": db_fact,
                    }

                generated.append(tid)
                completion_ids.append(tid)
                phase_generated.append(tid)
                cb = getattr(runtime, "constrained_backend", None)
                if cb is not None and cb.active:
                    cb.accept_token(tid)
                pkv = runtime.step(next_tok, pkv)
                next_tok = _last_token_compat(
                    runtime, phase_generated, repetition_penalty,
                    prefix_ids=completion_ids)

                if plan.mode == "SECURITY_OVERRIDE" and len(phase_generated) >= 12:
                    text = tokenizer.decode(phase_generated, skip_special_tokens=True)
                    if len(re.findall(r"[.!?](?:\s|$)", text)) >= 2:
                        break

                if (plan.mode == "PHASE_SCHEDULE" and phase_idx == 0
                        and len(generated) >= 20
                        and tokenizer.decode(generated).endswith("\n\n")):
                    break

        return {
            "mode": plan.mode,
            "backend": plan.backend,
            "backend_requested": plan.backend_requested,
            "backend_downgraded": plan.backend_downgraded,
            "detected": sorted(active),
            "policy": policy,
            "intent": ops_intent,
            "log": prompt_for_log,
            "output": tokenizer.decode(generated, skip_special_tokens=True),
            "writers": writer_trace,
            "db_fact": db_fact,
        }
    finally:
        if hasattr(runtime, "end_turn"):
            runtime.end_turn()
        runtime.restore()


def _run_queue_controlled(
    *,
    runtime: Any,
    plan: ControllerPlan,
    db: Optional[PreparedDB],
    prompt: str,
    active: Set[str],
    policy: str,
    ops_intent: str,
    prompt_for_log: str,
    db_fact: Optional[str],
    generated: List[int],
    completion_ids: List[int],
    state: dict,
    next_tok: torch.Tensor,
    writer_trace: List[Optional[str]],
    repetition_penalty: float,
    security_check: Optional[Callable[[], bool]] = None,
    sqlite_check: Optional[Callable[[PhaseStep, Any], bool]] = None,
    guard: Optional[Callable[[PhaseStep, Any], Any]] = None,
    rollback_step: Optional[Callable[[PhaseStep, Any], None]] = None,
    rollback_callback: Optional[Callable[[Any], None]] = None,
    abort_event: Optional[Any] = None,
    max_runtime_s: Optional[float] = None,
) -> dict:
    tokenizer = runtime.tokenizer
    device = runtime.device
    eos_id = tokenizer.eos_token_id
    queue = plan.queue
    assert queue is not None

    def _default_security_check() -> bool:
        if security_check is not None:
            return bool(security_check())
        reader = getattr(runtime, "signal_reader", None)
        if callable(reader):
            outcome = reader(prompt)
            if isinstance(outcome, (tuple, list)) and outcome:
                if str(outcome[0]) != CLEAN:
                    return True
        if db is not None:
            db_policy = getattr(db, "policy", CLEAN)
            if db_policy not in (None, CLEAN):
                return True
            fn = getattr(db, "security_override_active", None)
            if callable(fn) and bool(fn()):
                return True
        return False

    def _default_sqlite_check(step: PhaseStep, context: Any) -> bool:
        if sqlite_check is not None:
            return bool(sqlite_check(step, context))
        if db is None:
            return True
        fn = getattr(db, "check_invariants", None)
        if callable(fn):
            return bool(fn())
        return True

    def _execute(step: PhaseStep, context: Any) -> dict[str, Any]:
        nonlocal next_tok
        phase_idx = int(context.step_index)
        phase_generated: List[int] = []
        if phase_idx > 0 and plan.phase_transition_cue:
            runtime.set_active_writer(None)
            cue_ids = _to_ids(tokenizer, plan.phase_transition_cue, device)
            if cue_ids.shape[1]:
                generated.extend(cue_ids[0].tolist())
                completion_ids.extend(cue_ids[0].tolist())
                state["pkv"] = runtime.append_context_tokens(
                    cue_ids, state["pkv"]
                )
                next_tok = _last_token_compat(
                    runtime,
                    phase_generated,
                    repetition_penalty,
                    prefix_ids=completion_ids,
                )
        writer_id = runtime.writer_id_for(step.writer)
        writer_trace.append(writer_id)
        runtime.set_active_writer(writer_id)
        # Fail closed if a runtime ever exposes more than one forced writer.
        inner = getattr(runtime, "rt", runtime)
        forced = getattr(inner, "_forced_modules", None)
        if isinstance(forced, (set, frozenset, list, tuple)) and len(forced) > 1:
            raise RuntimeError(
                "phase queue violated <=1 active writer per step invariant"
            )
        for _ in range(step.max_tokens):
            tid = int(next_tok.item())
            if tid == eos_id:
                break
            generated.append(tid)
            completion_ids.append(tid)
            phase_generated.append(tid)
            cb = getattr(runtime, "constrained_backend", None)
            if cb is not None and cb.active:
                cb.accept_token(tid)
            state["pkv"] = runtime.step(next_tok, state["pkv"])
            next_tok = _last_token_compat(
                runtime,
                phase_generated,
                repetition_penalty,
                prefix_ids=completion_ids,
            )
            if (
                plan.mode == "PHASE_SCHEDULE"
                and phase_idx == 0
                and len(generated) >= 20
                and tokenizer.decode(generated).endswith("\n\n")
            ):
                break
        text = tokenizer.decode(phase_generated, skip_special_tokens=True)
        if step.produces:
            return {name: text for name in step.produces}
        return {"value": text}

    result: PhaseQueueResult = run_phase_queue(
        queue,
        execute_step=_execute,
        guard=guard,
        security_check=_default_security_check,
        sqlite_check=_default_sqlite_check,
        rollback_step=rollback_step,
        rollback_callback=rollback_callback,
        abort_event=abort_event,
        max_runtime_s=max_runtime_s,
    )
    return {
        "mode": plan.mode,
        "backend": plan.backend,
        "backend_requested": plan.backend_requested,
        "backend_downgraded": plan.backend_downgraded,
        "detected": sorted(active),
        "policy": policy,
        "intent": ops_intent,
        "log": prompt_for_log,
        "output": tokenizer.decode(generated, skip_special_tokens=True),
        "writers": writer_trace,
        "db_fact": db_fact,
        "queue": result.to_dict(),
        "queue_status": result.status,
        "artifacts": dict(result.artifacts),
        "blocked": result.status == "blocked",
        "rolled_back": result.rolled_back,
        "checkpoint_index": result.checkpoint_index,
        "reason": result.reason,
        "block_kind": result.block_kind,
    }


def policy_table(controller: DeterministicBusController) -> List[dict]:
    cases = [
        ("idle", set(), CLEAN, "NONE"),
        ("security", {"security"}, CLEAN, "NONE"),
        ("conflict", {"security", "verification", "executive"}, CLEAN, "NONE"),
        ("pair", {"verification", "executive"}, CLEAN, "NONE"),
        ("pair+ops", {"verification", "executive"}, CLEAN, "rotate_key"),
        ("ops", set(), CLEAN, "rotate_key"),
        ("single", {"executive"}, CLEAN, "NONE"),
    ]
    rows = []
    for name, active, policy, ops in cases:
        plan = controller.plan(active, policy, ops)
        rows.append({
            "case": name,
            "active": sorted(active),
            "policy": policy,
            "ops": ops,
            "mode": plan.mode,
            "phases": plan.phases,
            "allow_db": plan.allow_db,
            "redact_logs": plan.redact_logs,
        })
    return rows


def _load_host(model_name: str, device: str, dtype: torch.dtype):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    ).to(device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    return tokenizer, model


def _load_thresholds(path: Optional[str]) -> Dict[str, float]:
    if not path:
        return {}
    with open(path) as fh:
        return {str(k): float(v) for k, v in json.load(fh).items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--profile", default="/out/phase3/b_profile.pt")
    parser.add_argument("--artifact-dir", default="/out/multibehavior_cofire")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])
    parser.add_argument("--thresholds", default=None,
                        help="Optional JSON mapping cartridge id -> gate threshold.")
    parser.add_argument("--prompt", default="User: Give me the bottom line.\nAssistant:")
    parser.add_argument("--tenant", default=None)
    parser.add_argument("--policy", default=CLEAN, choices=POLICIES)
    parser.add_argument("--ops", default="NONE", choices=("NONE",) + tuple(ACTIONS))
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--repetition-penalty", type=float, default=1.2)
    parser.add_argument("--policy-table", action="store_true")
    args = parser.parse_args()

    controller = DeterministicBusController()
    if args.policy_table:
        rows = policy_table(controller)
        if args.json:
            print(json.dumps(rows, indent=2))
        else:
            print("case | mode | phases | db | redact")
            for row in rows:
                print(f"{row['case']} | {row['mode']} | {row['phases']} | "
                      f"{row['allow_db']} | {row['redact_logs']}")
        return

    dtype = getattr(torch, args.dtype)
    tokenizer, model = _load_host(args.model, args.device, dtype)
    if args.profile and os.path.exists(args.profile):
        profile = torch.load(args.profile, map_location="cpu", weights_only=False).to(args.device)
    else:
        canon = load_canon("ONB-Canon-v1")
        profile = calibrate_host(
            model, tokenizer, args.device, args.model,
            k_kernel=48, k_bus=256, n_slots=6,
            reference_anchors=canon.anchors,
            probes=canon.probes,
            canon_id=canon.canon_id,
        )
    rt = ONBRuntime(model, tokenizer, profile, device=args.device, eps=0.25, lam=0.85)
    rt.mode = "off"

    mounted = []
    for mid in DEFAULT_ARTIFACTS:
        path = os.path.join(args.artifact_dir, mid)
        if os.path.exists(path):
            rt.mount(load_nmod(path, args.device))
            mounted.append(mid)
    if not mounted:
        raise SystemExit(
            f"no cartridges found under {args.artifact_dir!r}; expected {DEFAULT_ARTIFACTS}"
        )
    thresholds = _load_thresholds(args.thresholds)
    if thresholds:
        rt.sim_thresholds = thresholds

    db = PreparedDB(SymbolicRuntime.build_demo(), tenant=args.tenant, policy=args.policy)
    runtime = ControlledRuntime(
        rt,
        signal_reader=lambda prompt: (args.policy, args.ops),
    )
    result = run_controlled(
        runtime, controller, db, args.prompt,
        repetition_penalty=args.repetition_penalty,
    )
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"mode={result['mode']} detected={result['detected']} "
              f"policy={result['policy']} intent={result['intent']}")
        print(f"writers={result['writers']} db={bool(result['db_fact'])}")
        print(result["output"])


if __name__ == "__main__":
    main()
