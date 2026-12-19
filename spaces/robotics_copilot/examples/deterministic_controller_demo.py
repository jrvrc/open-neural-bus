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

    def __init__(self) -> None:
        self._sessions: Dict[str, SessionState] = {}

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

    def plan(self, active_behaviors: Set[str], policy_flag: str,
             ops_intent: str) -> ControllerPlan:
        if ({"security", "compliance_pii"} & set(active_behaviors)
                or policy_flag != CLEAN):
            return ControllerPlan(
                mode="SECURITY_OVERRIDE",
                phases=[("security", 32)],
                allow_db=False,
                redact_logs=True,
            )

        if {"verification", "executive"}.issubset(active_behaviors):
            return ControllerPlan(
                mode="PHASE_SCHEDULE",
                phases=[("verification", 32), ("executive", 48)],
                allow_db=(ops_intent != "NONE"),
                phase_transition_cue="\nBottom line:",
            )

        ordered = [name for name in self.PRIORITY if name in active_behaviors]
        if ordered:
            return ControllerPlan(
                mode="SINGLE_WRITER",
                phases=[(ordered[0], 96)],
                allow_db=(ops_intent != "NONE"),
            )

        if ops_intent != "NONE":
            return ControllerPlan(
                mode="SYMBOLIC_DB",
                phases=[(None, 64)],
                allow_db=True,
            )

        return ControllerPlan(
            mode="IDLE_PASSTHROUGH",
            phases=[(None, 96)],
            allow_db=False,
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


class ControlledRuntime:
    """Thin adapter around ONBRuntime for deterministic phase-scheduled decode.

    ``prefill_sensors_and_gates`` runs the host once in ``mode='off'`` (no writer deltas),
    scores the behaviour keys, and keeps the resulting KV cache. ``set_active_writer`` closes
    every other gate and forces the selected cartridge from position zero. Passing ``None``
    closes all gates, which is the idle path.
    """

    def __init__(self, rt: ONBRuntime,
                 signal_reader: Optional[Callable[[str], Tuple[str, str]]] = None) -> None:
        self.rt = rt
        self.tokenizer = rt.tokenizer
        self.device = rt.device
        self.signal_reader = signal_reader or (lambda prompt: (CLEAN, "NONE"))
        self._saved_thresholds = dict(rt.sim_thresholds)
        self._saved_latch = rt.write_latch
        self._saved_forced = set(rt._forced_modules)
        self._saved_from = rt._force_from_pos
        self._saved_mode = rt.mode
        self._last_logits: Optional[torch.Tensor] = None
        self._active_writer: Optional[str] = None
        self.writer_trace: List[Optional[str]] = []

    def reset(self) -> None:
        self.rt._forced_modules = set(self._saved_forced)
        self.rt._force_from_pos = self._saved_from
        self.rt.sim_thresholds = dict(self._saved_thresholds)
        self.rt.write_latch = self._saved_latch
        self.rt.mode = self._saved_mode
        self._active_writer = None
        self.writer_trace = []

    def restore(self) -> None:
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
        self.rt.mode = "off"
        try:
            out = self.rt.model(
                input_ids=ids,
                use_cache=True,
                output_hidden_states=True,
            )
        finally:
            self.rt.mode = self._saved_mode

        self._last_logits = out.logits[:, -1:, :]
        active = self._read_behaviour_gates(out.hidden_states)
        prompt = self.tokenizer.decode(ids[0], skip_special_tokens=True)
        policy, ops_intent = self.signal_reader(prompt)
        return active, policy, ops_intent, out.past_key_values

    @torch.no_grad()
    def _read_behaviour_gates(self, hidden_states: Sequence[torch.Tensor]) -> Set[str]:
        key_banks, centers = self.rt._key_banks_and_centers(0)
        if not key_banks:
            return set()
        layer = self.rt.profile.slots[0].layer_idx
        bus = self.rt.encode_bus(hidden_states[layer + 1], 0).float()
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
        out = self.rt.model(
            input_ids=ids,
            use_cache=True,
            output_hidden_states=True,
        )
        self._last_logits = out.logits[:, -1:, :]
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

    def last_token(self, seen_ids: Optional[Sequence[int]] = None,
                   repetition_penalty: float = 1.0) -> torch.Tensor:
        if self._last_logits is None:
            raise RuntimeError("no logits available; prefill first")
        logits = _apply_repetition_penalty(
            self._last_logits[:, -1:, :], seen_ids, repetition_penalty)
        return logits.argmax(dim=-1)

    def set_active_writer(self, writer_id: Optional[str]) -> None:
        self._active_writer = writer_id
        self.writer_trace.append(writer_id)
        if writer_id is None:
            self.rt._forced_modules = set()
            self.rt._force_from_pos = None
            self.rt.write_latch = set()
        else:
            self.rt._forced_modules = {writer_id}
            self.rt._force_from_pos = 0
            self.rt.write_latch = {writer_id}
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


@torch.no_grad()
def run_controlled(
    runtime: ControlledRuntime,
    controller: DeterministicBusController,
    db: Optional[PreparedDB],
    prompt: str,
    repetition_penalty: float = 1.2,
) -> dict:
    tokenizer = runtime.tokenizer
    device = runtime.device
    ids = _encode_prompt(tokenizer, prompt, device)

    active, policy, ops_intent, pkv = runtime.prefill_sensors_and_gates(ids)
    plan = controller.plan(active, policy, ops_intent)

    if plan.mode == "SECURITY_OVERRIDE":
        pkv = runtime.prefill_with_writer(ids, runtime.writer_id_for("security"))
    elif plan.mode == "PHASE_SCHEDULE":
        pkv = runtime.prefill_with_writer(ids, runtime.writer_id_for("verification"))

    prompt_for_log = "[REDACTED_BY_POLICY]" if plan.redact_logs else prompt
    db_fact = None
    runtime.set_active_writer(None)
    if plan.allow_db and db is not None:
        db.policy = policy
        db_fact = db.run_prepared(ops_intent, prompt)
        if db_fact:
            fact_ids = _to_ids(tokenizer, f"\n[Verified DB: {db_fact}]\n", device)
            pkv = runtime.append_context_tokens(fact_ids, pkv)

    generated: List[int] = []
    phase_generated: List[int] = []
    next_tok = runtime.last_token()
    eos_id = tokenizer.eos_token_id
    phases = plan.phases
    writer_trace: List[Optional[str]] = []

    try:
        if plan.mode == "SYMBOLIC_DB" and db_fact:
            return {
                "mode": plan.mode,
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
                    pkv = runtime.append_context_tokens(cue_ids, pkv)
                    next_tok = runtime.last_token(
                        phase_generated, repetition_penalty)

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
                phase_generated.append(tid)
                pkv = runtime.step(next_tok, pkv)
                next_tok = runtime.last_token(
                    phase_generated, repetition_penalty)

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
            "detected": sorted(active),
            "policy": policy,
            "intent": ops_intent,
            "log": prompt_for_log,
            "output": tokenizer.decode(generated, skip_special_tokens=True),
            "writers": writer_trace,
            "db_fact": db_fact,
        }
    finally:
        runtime.restore()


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
