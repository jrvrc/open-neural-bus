"""Heterogeneous stigmergic ZebraLogic swarm over ``onb.blackboard.v1``.

The four roles communicate *only* through an SQLite blackboard (pheromone
table + verified-fact revisions), never LLM-to-LLM prose:

* **Parser A** — frozen baseline per-clue translations (reused from the saved
  v7.1 run; never re-spent on GPU here);
* **Inverse Verifier** — tiny unmerged LoRA that scores ``YES``/``NO``
  entailment log-odds for every clue/constraint pair;
* **Canonical Rewriter** — frozen-host (LoRA OFF) short canonical clue rewrite
  (<=40 tokens, zero regexes) for suspect clues;
* **Parser B** — diverse unmerged LoRA that re-translates flagged/rewritten
  clues under XGrammar.

Every round is bounded by ``R <= 3`` SQLite blackboard hops.  A candidate
translation is committed only when the verifier-style entailment log-odds
strictly improve (``rollback_on_regress``), and an existing ``unique_sat``
solution is replaced only by another ``unique_sat`` candidate; alternatives
that fail either rule are rolled back and the previous facts remain
authoritative.  The frozen
public prompt/schema/decode path (prefill with LoRA OFF, then explicit
``begin_decode(adapter_name=...)``) is used for scoring/decoding.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from onb.blackboard import (
    CommitResult,
    SQLiteGovernor,
    canonical_patch_signature,
)
from onb.trace import TraceRecorder

from .logic import compiler, translation, swarm_synth
from .logic.translation import CategorySpec, PuzzleHeader

SWARM_SCHEMA = "onb.logic_swarm.v1"
DEFAULT_RHO = 0.2
DEFAULT_TAU_PHEROMONE = 0.5
DEFAULT_MAX_ROUNDS = 3
DEFAULT_REWRITER_MAX_TOKENS = 40
DEFAULT_ARM2_TEMPERATURE = 0.4
DEFAULT_ARM2_MAX_TOKENS = 64

_ROLE_PARSER_A = "parser_a"
_ROLE_VERIFIER = "inverse_verifier"
_ROLE_REWRITER = "canonical_rewriter"
_ROLE_PARSER_B = "parser_b"
_ROLE_BLACKBOARD = "blackboard"


# ---------------------------------------------------------------------------
# Verifier score calibration (held-out synthetic validation only)
# ---------------------------------------------------------------------------


def sigmoid(x: float) -> float:
    x = float(x)
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def p_yes_from_logits(logit_yes: float, logit_no: float) -> float:
    """Calibrated two-label YES probability used by the inverse verifier."""
    return sigmoid(float(logit_yes) - float(logit_no))


def calibrate_verifier_threshold(
    positive_p_yes: Sequence[float],
    negative_p_yes: Sequence[float],
    *,
    max_false_alarm: float = 0.05,
) -> Dict[str, Any]:
    """Choose ``tau_flag`` on held-out synthetic val (flag if ``p_yes < tau``).

    Positive = faithful translation (false alarm if flagged).  Negative =
    subtle hard negative (rejected if flagged).  Maximises hard-negative
    rejection subject to ``false_alarm <= max_false_alarm``.
    """
    pos = [float(x) for x in positive_p_yes]
    neg = [float(x) for x in negative_p_yes]
    if not pos or not neg:
        raise ValueError("calibration requires non-empty positive and negative scores")
    candidates = {0.0, 1.0}
    for x in pos + neg:
        candidates.add(max(0.0, min(1.0, float(x))))
        candidates.add(min(1.0, float(x) + 1e-9))
    best: Optional[Tuple[float, float, float]] = None  # (rejection, tau, far)
    for tau in sorted(candidates):
        far = sum(1 for x in pos if x < tau) / len(pos)
        if far > float(max_false_alarm) + 1e-12:
            continue
        rej = sum(1 for x in neg if x < tau) / len(neg)
        # Prefer higher rejection, then lower false alarm, then higher tau.
        key = (rej, -far, float(tau))
        if best is None or key > (best[0], -best[2], best[1]):
            best = (rej, float(tau), far)
    if best is None:
        tau = 0.0
        far = 0.0
        rej = sum(1 for x in neg if x < tau) / len(neg)
    else:
        rej, tau, far = best
    return {
        "tau_flag": float(tau),
        "hard_negative_rejection": float(rej),
        "false_alarm_rate": float(far),
        "n_positive": len(pos),
        "n_negative": len(neg),
        "max_false_alarm": float(max_false_alarm),
        "positive_p_yes_mean": sum(pos) / len(pos),
        "negative_p_yes_mean": sum(neg) / len(neg),
        "positive_p_yes_min": min(pos),
        "negative_p_yes_max": max(neg),
    }


# ---------------------------------------------------------------------------
# SQLite pheromone blackboard
# ---------------------------------------------------------------------------


def strict_entailment_validator(
    candidate: Mapping[str, Any],
    previous: Mapping[str, Any],
) -> bool:
    """Rollback-on-regress rule: strictly higher mean entailment log-odds.

    Post-certification guard: once the committed facts solve a puzzle with a
    ``unique_sat`` table, a candidate may replace them only if the candidate
    itself is also ``unique_sat``.  Higher verifier log-odds alone can never
    justify degrading a unique-sat solution to ``unsat``/``multi_sat``.
    """
    if not previous:
        return True
    if previous.get("status") == compiler.STATUS_UNIQUE_SAT:
        if candidate.get("status") != compiler.STATUS_UNIQUE_SAT:
            return False
    prev = previous.get("mean_entailment_log_odds")
    if prev is None:
        return True
    cand = candidate.get("mean_entailment_log_odds")
    if cand is None:
        return False
    try:
        return float(cand) > float(prev) + 1e-9
    except (TypeError, ValueError):
        return False


class CluePheromoneBoard:
    """SQLite Governor + dispatch pheromone table (strict blackboard comms)."""

    def __init__(
        self,
        path: str | Path = ":memory:",
        *,
        max_hops: int = DEFAULT_MAX_ROUNDS,
        rollback_on_regress: bool = True,
        rho: float = DEFAULT_RHO,
        tau_pheromone: float = DEFAULT_TAU_PHEROMONE,
    ) -> None:
        self.rho = float(rho)
        self.tau_pheromone = float(tau_pheromone)
        self.governor = SQLiteGovernor(
            path,
            max_hops=int(max_hops),
            rollback_on_regress=bool(rollback_on_regress),
        )
        self.governor.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS clue_pheromone (
                job_id TEXT NOT NULL,
                cid INTEGER NOT NULL,
                pheromone REAL NOT NULL,
                updated_round INTEGER NOT NULL DEFAULT 0,
                last_role TEXT NOT NULL DEFAULT '',
                PRIMARY KEY (job_id, cid)
            )
            """
        )
        self.governor.connection.commit()

    @property
    def connection(self):
        return self.governor.connection

    def begin_puzzle(
        self,
        job_id: str,
        cids: Sequence[int],
        *,
        initial_values: Optional[Mapping[int, float]] = None,
        payload: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self.governor.begin_job(
            str(job_id),
            kind="zebra_swarm",
            payload=dict(payload or {}),
            max_hops=int(self.governor.config.max_hops),
        )
        rows = []
        for cid in cids:
            val = float((initial_values or {}).get(int(cid), 1.0))
            rows.append((str(job_id), int(cid), max(0.0, min(1.0, val)), 0, _ROLE_PARSER_A))
        self.connection.executemany(
            """
            INSERT OR REPLACE INTO clue_pheromone
                (job_id, cid, pheromone, updated_round, last_role)
            VALUES (?, ?, ?, ?, ?)
            """,
            rows,
        )
        self.connection.commit()

    def set_pheromone(
        self,
        job_id: str,
        cid: int,
        value: float,
        *,
        round_index: int = 0,
        role: str = _ROLE_BLACKBOARD,
    ) -> float:
        v = max(0.0, min(1.0, float(value)))
        self.connection.execute(
            """
            UPDATE clue_pheromone
               SET pheromone = ?, updated_round = ?, last_role = ?
             WHERE job_id = ? AND cid = ?
            """,
            (v, int(round_index), str(role), str(job_id), int(cid)),
        )
        self.connection.commit()
        return v

    def deposit(
        self,
        job_id: str,
        cid: int,
        delta: float,
        *,
        round_index: int = 0,
        role: str = _ROLE_BLACKBOARD,
    ) -> float:
        current = self.get(job_id).get(int(cid), 0.0)
        return self.set_pheromone(
            job_id,
            int(cid),
            max(0.0, min(1.0, float(current) + float(delta))),
            round_index=round_index,
            role=role,
        )

    def evaporate(
        self,
        job_id: str,
        *,
        rho: Optional[float] = None,
        round_index: int = 0,
        role: str = _ROLE_BLACKBOARD,
    ) -> Dict[int, float]:
        decay = self.rho if rho is None else float(rho)
        if decay < 0.0 or decay > 1.0:
            raise ValueError(f"rho must be in [0, 1], got {decay}")
        keep = 1.0 - decay
        self.connection.execute(
            """
            UPDATE clue_pheromone
               SET pheromone = pheromone * ?, updated_round = ?, last_role = ?
             WHERE job_id = ?
            """,
            (keep, int(round_index), str(role), str(job_id)),
        )
        self.connection.commit()
        return self.get(job_id)

    def get(self, job_id: str) -> Dict[int, float]:
        rows = self.connection.execute(
            "SELECT cid, pheromone FROM clue_pheromone WHERE job_id = ? ORDER BY cid",
            (str(job_id),),
        ).fetchall()
        return {int(r[0]): float(r[1]) for r in rows}

    def low_pheromone_cids(self, job_id: str, *, tau: Optional[float] = None) -> List[int]:
        threshold = self.tau_pheromone if tau is None else float(tau)
        return sorted(
            cid for cid, val in self.get(job_id).items() if float(val) < threshold
        )

    def commit(
        self,
        job_id: str,
        facts: Mapping[str, Any],
        *,
        validator: Optional[Callable[[Mapping[str, Any], Mapping[str, Any]], bool]] = None,
        status: str = "verified",
    ) -> CommitResult:
        return self.governor.commit_facts(
            str(job_id),
            facts,
            status=str(status),
            validator=validator,
        )

    def record_attempt(
        self,
        job_id: str,
        *,
        hop: int,
        patch: Any,
        target_ids: Sequence[Any],
        accepted: bool,
        status: str,
        diagnostic: Optional[Mapping[str, Any]] = None,
        scope: str = "clue_patch",
    ):
        return self.governor.record_attempt(
            str(job_id),
            hop=int(hop),
            patch=patch,
            scope=scope,
            status=str(status),
            accepted=bool(accepted),
            diagnostic=dict(diagnostic or {}),
            target_ids=list(target_ids),
        )

    def has_attempt(self, job_id: str, patch: Any, *, scope: str = "clue_patch") -> bool:
        sig = canonical_patch_signature(patch)
        return bool(self.governor.was_attempted(str(job_id), sig, scope=scope))


# ---------------------------------------------------------------------------
# Prompt/trace/constraint helpers
# ---------------------------------------------------------------------------


def header_with_clue(header: PuzzleHeader, cid: int, clue_text: str) -> PuzzleHeader:
    clues = list(header.clues)
    clues[int(cid) - 1] = str(clue_text)
    return replace(header, clues=tuple(clues))


def clean_nodes(nodes: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for node in nodes:
        item = {
            k: node[k]
            for k in ("cid", "op", "a", "b", "k")
            if k in node
        }
        out.append(item)
    return out


def canonical_ast_from_by_cid(
    header: PuzzleHeader,
    constraints_by_cid: Mapping[int, Sequence[Mapping[str, Any]]],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    nodes: List[Dict[str, Any]] = []
    for cid in sorted(int(c) for c in constraints_by_cid):
        for node in constraints_by_cid[cid]:
            item = {k: v for k, v in dict(node).items() if k != "cid"}
            item["cid"] = int(cid)
            nodes.append(item)
    return translation.normalize_compact_ast(
        {"constraints": nodes},
        header,
        allowed_cids=list(range(1, len(header.clues) + 1)),
        allow_multi_per_cid=True,
    )


def solve_constraints(
    header: PuzzleHeader,
    constraints_by_cid: Mapping[int, Sequence[Mapping[str, Any]]],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    ast, meta = canonical_ast_from_by_cid(header, constraints_by_cid)
    result = compiler.solve_ast(ast)
    return result, meta


def verifier_prompt(header: PuzzleHeader, cid: int, constraints: Sequence[Mapping[str, Any]]) -> str:
    return swarm_synth.build_verifier_prompt(
        header, header.clues[int(cid) - 1], list(constraints)
    )


def rewriter_prompt(header: PuzzleHeader, cid: int) -> str:
    return swarm_synth.build_rewriter_prompt(header, header.clues[int(cid) - 1])


def parser_b_prompt(header: PuzzleHeader, cid: int, clue_text: str) -> str:
    rewritten_header = header_with_clue(header, cid, clue_text)
    return translation.build_single_clue_prompt(rewritten_header, int(cid))


def parse_single_clue_json(
    text: Any,
    header: PuzzleHeader,
    cid: int,
) -> Optional[List[Dict[str, Any]]]:
    raw = str(text or "").strip()
    if not raw:
        return None
    try:
        obj = json.loads(raw)
    except Exception:
        return None
    if not isinstance(obj, Mapping):
        return None
    try:
        nodes, _meta = translation.normalize_single_clue_constraints(
            obj, header, cid=int(cid)
        )
        return clean_nodes(nodes)
    except Exception:
        return None


def sanitize_rewriter_output(
    text: Any,
    original_clue: str,
    *,
    max_tokens: int = DEFAULT_REWRITER_MAX_TOKENS,
) -> Tuple[str, bool]:
    """Plain string cleanup only (zero regexes); fallback to original clue."""
    raw = str(text or "").strip()
    if not raw:
        return str(original_clue), False
    line = raw.splitlines()[0].strip() if raw else ""
    if not line:
        return str(original_clue), False
    # Reject runaway/garbled output and fall back to the original clue.
    words = line.split()
    if len(words) > int(max_tokens) * 2:
        return str(original_clue), False
    return line, True


def _nodes_by_cid(nodes: Sequence[Mapping[str, Any]]) -> Dict[int, List[Dict[str, Any]]]:
    out: Dict[int, List[Dict[str, Any]]] = {}
    for node in nodes:
        cid = int(node.get("cid", -1))
        clean = {k: v for k, v in dict(node).items() if k != "cid"}
        out.setdefault(cid, []).append(clean)
    return out


def facts_from_state(
    *,
    constraints_by_cid: Mapping[int, Sequence[Mapping[str, Any]]],
    log_odds_by_cid: Mapping[int, float],
    solver_result: Mapping[str, Any],
    round_index: int,
) -> Dict[str, Any]:
    nodes = []
    for cid in sorted(int(c) for c in constraints_by_cid):
        for node in constraints_by_cid[cid]:
            clean = {k: v for k, v in dict(node).items() if k != "cid"}
            clean["cid"] = int(cid)
            nodes.append(clean)
    log_odds = {str(int(cid)): float(val) for cid, val in sorted(log_odds_by_cid.items())}
    mean_lo = (
        sum(float(v) for v in log_odds.values()) / len(log_odds)
        if log_odds
        else 0.0
    )
    return {
        "constraints": nodes,
        "entailment_log_odds": log_odds,
        "mean_entailment_log_odds": float(mean_lo),
        "status": str(solver_result.get("status")),
        "solution_table": solver_result.get("solution_table"),
        "unsat_core_clues": list(solver_result.get("unsat_core_clues") or []),
        "round": int(round_index),
    }


def _select_suspects(
    *,
    header: PuzzleHeader,
    status: str,
    constraints_by_cid: Mapping[int, Sequence[Mapping[str, Any]]],
    p_yes_by_cid: Mapping[int, float],
    tau_flag: float,
    solver_result: Mapping[str, Any],
    pheromone: Mapping[int, float],
    tau_pheromone: float,
) -> List[int]:
    flagged = {
        int(cid) for cid, p in p_yes_by_cid.items() if float(p) < float(tau_flag)
    }
    low_pher = {
        int(cid) for cid, p in pheromone.items() if float(p) < float(tau_pheromone)
    }
    suspects: set[int] = set(flagged) | set(low_pher)
    if status == compiler.STATUS_UNSAT:
        for clue in solver_result.get("unsat_core_clues") or []:
            cid = header.cid_for_clue(str(clue))
            if cid is not None:
                suspects.add(int(cid))
    elif status == compiler.STATUS_MULTI_SAT:
        compact = []
        for cid, nodes in constraints_by_cid.items():
            for node in nodes:
                compact.append({**dict(node), "cid": int(cid)})
        try:
            from .logic.grounding import suspect_repair_cids

            suspects.update(suspect_repair_cids(header, compact))
        except Exception:
            pass
        if not suspects:
            suspects.update(range(1, len(header.clues) + 1))
    elif status == compiler.STATUS_UNIQUE_SAT:
        # Only inverse-verifier low-pheromone/flagged clues may disturb an
        # otherwise unique_sat puzzle.
        suspects = set(flagged) | set(low_pher)
    return sorted(c for c in suspects if 1 <= int(c) <= len(header.clues))


def emit_role_span(
    trace: Optional[TraceRecorder],
    span_name: str,
    *,
    turn_id: str,
    role: str,
    round_index: int,
    pheromone_delta: float = 0.0,
    rollback: bool = False,
    data: Optional[Mapping[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    if trace is None:
        return None
    payload = {
        "role": str(role),
        "round": int(round_index),
        "pheromone_delta": float(pheromone_delta),
        "rollback": bool(rollback),
    }
    if data:
        payload.update(dict(data))
    return trace.emit_span(
        span_name,
        turn_id=str(turn_id),
        data=payload,
        role=str(role),
        round=int(round_index),
        pheromone_delta=float(pheromone_delta),
        rollback=bool(rollback),
    )


# ---------------------------------------------------------------------------
# Batch verifier scoring and frozen-host decoder helpers (GPU paths)
# ---------------------------------------------------------------------------


def _render_ids(tokenizer: Any, prompt: str) -> List[int]:
    from onb.chat import render_chat_prompt

    rendered = render_chat_prompt(tokenizer, str(prompt), use_chat_template=True)
    enc = tokenizer(rendered, add_special_tokens=False)
    ids = enc.input_ids if hasattr(enc, "input_ids") else enc["input_ids"]
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(x) for x in ids]


def _last_logit_kwargs(model: Any) -> Dict[str, Any]:
    """Return HF ``logits_to_keep=1`` kwargs to avoid full-vocab logits.

    Qwen2.5 ``Qwen2ForCausalLM.forward`` accepts ``logits_to_keep`` (newer
    transformers also accept ``num_logits_to_keep``).  Without this, a
    prefill batch of 64 x ~350 tokens materializes a ~6.9 GiB float logits
    tensor at the LM head and can OOM after preceding decode roles.
    """
    try:
        import inspect

        for obj in (
            model,
            getattr(getattr(model, "base_model", None), "model", None),
        ):
            if obj is None:
                continue
            params = inspect.signature(obj.forward).parameters
            if "logits_to_keep" in params:
                return {"logits_to_keep": 1}
            if "num_logits_to_keep" in params:
                return {"num_logits_to_keep": 1}
    except Exception:
        pass
    return {}


def score_verifier_batch(
    model: Any,
    tokenizer: Any,
    backend: Any,
    prompts: Sequence[str],
    *,
    yes_id: int,
    no_id: int,
    device: str,
    adapter_name: str = _ROLE_VERIFIER,
    batch_size: int = 24,
) -> List[Dict[str, Any]]:
    """Batched single-forward YES/NO scoring via frozen prefill + LoRA decode.

    Length-sorted batches reduce padding; results are restored to the input
    order.  Every batch follows the proven frozen-host prefill path
    (``backend.prefill`` with adapters OFF), then activates only
    ``adapter_name`` for the final-token refresh (LoRA ON for decode).
    """
    import torch

    from .benchmark import crop_past_key_values

    n = len(prompts)
    results: List[Optional[Dict[str, Any]]] = [None] * n
    if n == 0:
        return []
    id_lists = [_render_ids(tokenizer, p) for p in prompts]
    order = sorted(range(n), key=lambda i: len(id_lists[i]))
    pad_raw = getattr(tokenizer, "pad_token_id", None)
    if pad_raw is None:
        pad_raw = getattr(tokenizer, "eos_token_id", 0)
    pad_id = int(pad_raw if pad_raw is not None else 0)
    step = max(1, int(batch_size))
    logits_kw = _last_logit_kwargs(model)
    for start in range(0, n, step):
        idxs = order[start : start + step]
        max_len = max(len(id_lists[i]) for i in idxs)
        batch = len(idxs)
        input_ids = torch.full((batch, max_len), pad_id, dtype=torch.long, device=device)
        attention_mask = torch.zeros((batch, max_len), dtype=torch.long, device=device)
        for row, i in enumerate(idxs):
            ids = id_lists[i]
            pos = max_len - len(ids)
            input_ids[row, pos:] = torch.tensor(ids, dtype=torch.long, device=device)
            attention_mask[row, pos:] = 1
        prefill_positions = (attention_mask.long().cumsum(dim=-1) - 1).clamp_min(0)
        backend.activate(route_tag="PHASE_SCHEDULE")
        try:
            with torch.inference_mode():
                out = backend.prefill(
                    model,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=prefill_positions,
                    use_cache=True,
                    **logits_kw,
                )
                backend.begin_decode(
                    adapter_name=str(adapter_name),
                    has_prefill_cache=True,
                )
                past = out.past_key_values
                cropped = crop_past_key_values(past, max_len - 1) if max_len > 1 else None
                if cropped is not None:
                    last_positions = (
                        attention_mask.sum(dim=-1, keepdim=True) - 1
                    ).clamp_min(0)
                    out = model(
                        input_ids=input_ids[:, -1:],
                        attention_mask=attention_mask,
                        position_ids=last_positions,
                        past_key_values=cropped,
                        use_cache=True,
                        **logits_kw,
                    )
                else:
                    out = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        position_ids=prefill_positions,
                        use_cache=True,
                        **logits_kw,
                    )
                logits = out.logits[:, -1, :].float()
                ly = logits[:, int(yes_id)]
                ln = logits[:, int(no_id)]
                diffs = (ly - ln).detach().cpu().tolist()
        finally:
            backend.deactivate()
        for row, i in enumerate(idxs):
            diff = float(diffs[row])
            p_yes = sigmoid(diff)
            results[i] = {
                "logit_yes": float(ly[row].item()),
                "logit_no": float(ln[row].item()),
                "entailment_log_odds": diff,
                "p_yes": p_yes,
                "prompt_tokens": int(len(id_lists[i])),
                "batch_size": int(batch),
            }
    return [r for r in results if r is not None]


def decode_rewriter_batch(
    model: Any,
    tokenizer: Any,
    backend: Any,
    prompts: Sequence[str],
    *,
    device: str,
    max_new_tokens: int = DEFAULT_REWRITER_MAX_TOKENS,
    batch_size: int = 24,
) -> List[Dict[str, Any]]:
    """Frozen-host (LoRA OFF) greedy canonical rewriter, <=40 tokens.

    Uses the proven ``backend.activate`` -> ``backend.prefill`` decode path
    (frozen-host prefill, then frozen-host decode with every adapter OFF) and
    asserts ``prefill_disabled_verified`` / no active modulation on every
    batch; no ``begin_decode`` activation is issued for the rewriter.
    """
    import torch

    n = len(prompts)
    if n == 0:
        return []
    id_lists = [_render_ids(tokenizer, p) for p in prompts]
    pad_raw = getattr(tokenizer, "pad_token_id", None)
    if pad_raw is None:
        pad_raw = getattr(tokenizer, "eos_token_id", 0)
    pad_id = int(pad_raw if pad_raw is not None else 0)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    results: List[Optional[Dict[str, Any]]] = [None] * n
    order = sorted(range(n), key=lambda i: len(id_lists[i]))
    model.eval()
    lora = getattr(backend, "modulator", None)

    def _assert_lora_off() -> None:
        if lora is None:
            return
        if hasattr(lora, "disable_all"):
            lora.disable_all()
        if getattr(lora, "prefill_disabled_verified", False) is not True:
            raise RuntimeError(
                "canonical rewriter requires prefill_disabled_verified=True"
            )
        wrappers = list(getattr(lora, "wrappers", []) or [])
        if any(bool(getattr(w, "enabled", False)) for w in wrappers):
            raise RuntimeError("canonical rewriter requires every LoRA wrapper disabled")
        if getattr(lora, "active_adapter", None) is not None:
            raise RuntimeError("canonical rewriter requires active_adapter=None")
        if getattr(backend, "modulation_active", False):
            raise RuntimeError("canonical rewriter requires frozen host modulation OFF")

    if hasattr(backend, "activate"):
        backend.activate(route_tag="PHASE_SCHEDULE")
    logits_kw = _last_logit_kwargs(model)
    step = max(1, int(batch_size))
    try:
        for start in range(0, n, step):
            idxs = order[start : start + step]
            max_len = max(len(id_lists[i]) for i in idxs)
            batch = len(idxs)
            input_ids = torch.full(
                (batch, max_len), pad_id, dtype=torch.long, device=device
            )
            attention_mask = torch.zeros(
                (batch, max_len), dtype=torch.long, device=device
            )
            for row, i in enumerate(idxs):
                ids = id_lists[i]
                pos = max_len - len(ids)
                input_ids[row, pos:] = torch.tensor(
                    ids, dtype=torch.long, device=device
                )
                attention_mask[row, pos:] = 1
            positions = (attention_mask.long().cumsum(dim=-1) - 1).clamp_min(0)
            generated: List[List[int]] = [[] for _ in range(batch)]
            finished = [False] * batch
            texts = [""] * batch
            with torch.inference_mode():
                prefill_fn = getattr(backend, "prefill", None)
                if callable(prefill_fn):
                    out = prefill_fn(
                        model,
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        position_ids=positions,
                        use_cache=True,
                        **logits_kw,
                    )
                else:
                    out = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        position_ids=positions,
                        use_cache=True,
                        **logits_kw,
                    )
                _assert_lora_off()
                past = out.past_key_values
                logits = out.logits[:, -1, :]
                current_mask = attention_mask
                for _ in range(int(max_new_tokens)):
                    active_rows = [r for r in range(batch) if not finished[r]]
                    if not active_rows:
                        break
                    tokens = logits.argmax(dim=-1)
                    for r in range(batch):
                        if finished[r]:
                            continue
                        tok = int(tokens[r].item())
                        if eos_id is not None and tok == int(eos_id):
                            finished[r] = True
                            continue
                        generated[r].append(tok)
                        texts[r] = tokenizer.decode(
                            generated[r], skip_special_tokens=True
                        )
                        # Plain string stop conditions only (zero regexes).
                        if "\n" in texts[r]:
                            texts[r] = texts[r].splitlines()[0]
                            finished[r] = True
                        elif len(generated[r]) >= 4 and texts[r].rstrip().endswith("."):
                            finished[r] = True
                    if all(finished):
                        break
                    next_ids = torch.full(
                        (batch, 1), pad_id, dtype=torch.long, device=device
                    )
                    for r in range(batch):
                        if not finished[r]:
                            next_ids[r, 0] = int(generated[r][-1])
                        else:
                            next_ids[r, 0] = int(pad_id)
                    next_positions = current_mask.sum(dim=-1, keepdim=True)
                    current_mask = torch.cat(
                        [
                            current_mask,
                            torch.ones(
                                (batch, 1),
                                dtype=current_mask.dtype,
                                device=device,
                            ),
                        ],
                        dim=1,
                    )
                    out = model(
                        input_ids=next_ids,
                        attention_mask=current_mask,
                        position_ids=next_positions,
                        past_key_values=past,
                        use_cache=True,
                        **logits_kw,
                    )
                    _assert_lora_off()
                    past = out.past_key_values
                    logits = out.logits[:, -1, :]
            for row, i in enumerate(idxs):
                results[i] = {
                    "text": texts[row].strip(),
                    "generated_tokens": int(len(generated[row])),
                    "prompt_tokens": int(len(id_lists[i])),
                    "batch_size": int(batch),
                    "frozen_host_prefill_disabled_verified": bool(
                        True
                        if lora is None
                        else bool(getattr(lora, "prefill_disabled_verified", False))
                    ),
                }
    finally:
        if hasattr(backend, "deactivate"):
            try:
                backend.deactivate()
            except Exception:
                pass
    return [r for r in results if r is not None]


def decode_constrained_batch(
    model: Any,
    tokenizer: Any,
    backend: Any,
    prompts: Sequence[str],
    *,
    schema: Mapping[str, Any],
    adapter_name: str,
    device: str,
    max_new_tokens: int = 96,
    temperature: float = 0.0,
    batch_size: int = 24,
    seed_base: int = 1000,
) -> List[Dict[str, Any]]:
    """Batched constrained decode with explicit per-call LoRA adapter name."""
    import copy

    import torch

    from .benchmark import crop_past_key_values

    n = len(prompts)
    if n == 0:
        return []
    id_lists = [_render_ids(tokenizer, p) for p in prompts]
    pad_raw = getattr(tokenizer, "pad_token_id", None)
    if pad_raw is None:
        pad_raw = getattr(tokenizer, "eos_token_id", 0)
    pad_id = int(pad_raw if pad_raw is not None else 0)
    eos_ids = {int(tokenizer.eos_token_id)} if tokenizer.eos_token_id is not None else set()
    active_schema = copy.deepcopy(dict(schema))
    results: List[Optional[Dict[str, Any]]] = [None] * n
    order = sorted(range(n), key=lambda i: len(id_lists[i]))
    step = max(1, int(batch_size))
    temp = float(temperature or 0.0)
    logits_kw = _last_logit_kwargs(model)
    for start in range(0, n, step):
        idxs = order[start : start + step]
        max_len = max(len(id_lists[i]) for i in idxs)
        batch = len(idxs)
        input_ids = torch.full((batch, max_len), pad_id, dtype=torch.long, device=device)
        attention_mask = torch.zeros((batch, max_len), dtype=torch.long, device=device)
        for row, i in enumerate(idxs):
            ids = id_lists[i]
            pos = max_len - len(ids)
            input_ids[row, pos:] = torch.tensor(ids, dtype=torch.long, device=device)
            attention_mask[row, pos:] = 1
        prefill_positions = (attention_mask.long().cumsum(dim=-1) - 1).clamp_min(0)
        backend.activate(route_tag="PHASE_SCHEDULE", schema=active_schema)
        generated: List[List[int]] = [[] for _ in range(batch)]
        finished = [False] * batch
        try:
            with torch.inference_mode():
                out = backend.prefill(
                    model,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=prefill_positions,
                    use_cache=True,
                    **logits_kw,
                )
                backend.begin_decode(
                    adapter_name=str(adapter_name),
                    has_prefill_cache=True,
                )
                past = out.past_key_values
                cropped = crop_past_key_values(past, max_len - 1) if max_len > 1 else None
                if cropped is not None:
                    last_positions = (
                        attention_mask.sum(dim=-1, keepdim=True) - 1
                    ).clamp_min(0)
                    out = model(
                        input_ids=input_ids[:, -1:],
                        attention_mask=attention_mask,
                        position_ids=last_positions,
                        past_key_values=cropped,
                        use_cache=True,
                        **logits_kw,
                    )
                else:
                    out = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        position_ids=prefill_positions,
                        use_cache=True,
                        **logits_kw,
                    )
                past = out.past_key_values
                logits = out.logits[:, -1, :]
                samplers = (
                    [
                        torch.Generator(device=logits.device).manual_seed(
                            int(seed_base) + int(i)
                        )
                        for i in idxs
                    ]
                    if temp > 0.0
                    else None
                )
                current_mask = attention_mask
                for _ in range(int(max_new_tokens)):
                    active_rows = [r for r in range(batch) if not finished[r]]
                    if not active_rows:
                        break
                    masked = backend.mask_logits_batch(
                        logits,
                        prefix_ids_batch=[list(g) for g in generated],
                        finished_batch=list(finished),
                    )
                    if temp > 0.0:
                        probs = torch.softmax(masked.float() / temp, dim=-1).clamp_min(0.0)
                        tokens = torch.zeros(batch, dtype=torch.long, device=logits.device)
                        for r in active_rows:
                            row_probs = probs[r].reshape(-1)
                            if (
                                not bool(torch.isfinite(row_probs).all())
                                or float(row_probs.sum().item()) <= 0.0
                            ):
                                tokens[r] = int(masked[r].argmax(dim=-1).item())
                            else:
                                tokens[r] = int(
                                    torch.multinomial(
                                        row_probs, 1, generator=samplers[r]
                                    ).item()
                                )
                    else:
                        tokens = masked.argmax(dim=-1)
                    for r in range(batch):
                        if finished[r]:
                            continue
                        tok = int(tokens[r].item())
                        if tok in eos_ids:
                            finished[r] = True
                            continue
                        generated[r].append(tok)
                        backend.accept_token_row(r, tok)
                        text_r = tokenizer.decode(generated[r], skip_special_tokens=True)
                        if backend.is_valid_output(text_r, schema=active_schema):
                            finished[r] = True
                    if all(finished):
                        break
                    next_ids = torch.full((batch, 1), pad_id, dtype=torch.long, device=device)
                    for r in range(batch):
                        if not finished[r]:
                            next_ids[r, 0] = int(tokens[r].item())
                    next_positions = current_mask.sum(dim=-1, keepdim=True)
                    current_mask = torch.cat(
                        [
                            current_mask,
                            torch.ones((batch, 1), dtype=current_mask.dtype, device=device),
                        ],
                        dim=1,
                    )
                    out = model(
                        input_ids=next_ids,
                        attention_mask=current_mask,
                        position_ids=next_positions,
                        past_key_values=past,
                        use_cache=True,
                        **logits_kw,
                    )
                    past = out.past_key_values
                    logits = out.logits[:, -1, :]
        finally:
            backend.deactivate()
        for row, i in enumerate(idxs):
            text = tokenizer.decode(generated[row], skip_special_tokens=True) if generated[row] else ""
            results[i] = {
                "text": text,
                "generated_tokens": int(len(generated[row])),
                "finished": bool(finished[row]),
                "prompt_tokens": int(len(id_lists[i])),
                "batch_size": int(batch),
                "temperature": temp,
            }
    return [r for r in results if r is not None]


# ---------------------------------------------------------------------------
# Swarm puzzle loop (pure orchestration; callbacks inject GPU/blackboard roles)
# ---------------------------------------------------------------------------


def run_swarm_puzzle(
    *,
    puzzle_id: str,
    header: PuzzleHeader,
    initial_by_cid: Mapping[int, Sequence[Mapping[str, Any]]],
    initial_verifier_scores: Mapping[int, Mapping[str, Any]],
    verifier_batch_fn: Callable[[PuzzleHeader, Sequence[Tuple[int, Sequence[Mapping[str, Any]]]]], Sequence[Mapping[str, Any]]],
    rewriter_batch_fn: Callable[[PuzzleHeader, Sequence[int]], Sequence[Mapping[str, Any]]],
    parser_b_batch_fn: Callable[[PuzzleHeader, Sequence[Tuple[int, str]]], Sequence[Mapping[str, Any]]],
    board: CluePheromoneBoard,
    tau_flag: float,
    rho: float = DEFAULT_RHO,
    tau_pheromone: float = DEFAULT_TAU_PHEROMONE,
    max_rounds: int = DEFAULT_MAX_ROUNDS,
    trace: Optional[TraceRecorder] = None,
    rewrites_from_original: bool = True,
) -> Dict[str, Any]:
    """Run one puzzle through <=R pheromone rounds on the SQLite blackboard."""
    job_id = str(puzzle_id)
    cids = list(range(1, len(header.clues) + 1))
    init_by_cid: Dict[int, List[Dict[str, Any]]] = {
        int(cid): [dict(n) for n in initial_by_cid.get(int(cid), [])]
        for cid in cids
    }
    p_yes_by_cid: Dict[int, float] = {
        int(cid): float(initial_verifier_scores[int(cid)]["p_yes"])
        for cid in cids
        if int(cid) in initial_verifier_scores
    }
    lo_by_cid: Dict[int, float] = {
        int(cid): float(initial_verifier_scores[int(cid)]["entailment_log_odds"])
        for cid in cids
        if int(cid) in initial_verifier_scores
    }
    initial_phero = {
        int(cid): (1.0 if p_yes_by_cid.get(int(cid), 1.0) >= float(tau_flag) else 0.0)
        for cid in cids
    }
    board.begin_puzzle(
        job_id,
        cids,
        initial_values=initial_phero,
        payload={"num_clues": len(cids), "entity_mode": header.entity_mode()},
    )
    emit_role_span(
        trace,
        "fork",
        turn_id=job_id,
        role=_ROLE_PARSER_A,
        round_index=0,
        data={"initial_status_hint": "initial", "num_clues": len(cids)},
    )
    initial_result, initial_meta = solve_constraints(header, init_by_cid)
    initial_status = str(initial_result.get("status"))
    initial_facts = facts_from_state(
        constraints_by_cid=init_by_cid,
        log_odds_by_cid=lo_by_cid,
        solver_result=initial_result,
        round_index=0,
    )
    board.commit(job_id, initial_facts, validator=None, status="initial")
    emit_role_span(
        trace,
        "grounding",
        turn_id=job_id,
        role=_ROLE_VERIFIER,
        round_index=0,
        data={
            "initial_status": initial_status,
            "flagged": int(
                sum(1 for cid in cids if p_yes_by_cid.get(cid, 1.0) < float(tau_flag))
            ),
        },
    )

    all_clear = all(
        p_yes_by_cid.get(int(cid), 0.0) >= float(tau_flag) for cid in cids
    )
    skipped = bool(initial_status == compiler.STATUS_UNIQUE_SAT and all_clear)
    if skipped:
        emit_role_span(
            trace,
            "sync",
            turn_id=job_id,
            role=_ROLE_BLACKBOARD,
            round_index=0,
            data={"skipped_untouched_unique_sat": True},
        )
        board.governor.finish_job(job_id, status="skipped_unique_sat")
        return {
            "puzzle_id": job_id,
            "initial_status": initial_status,
            "status": initial_status,
            "solution_table": initial_result.get("solution_table"),
            "initial_solution_table": initial_result.get("solution_table"),
            "unsat_core_clues": list(initial_result.get("unsat_core_clues") or []),
            "skipped": True,
            "skip_reason": "unique_sat_all_clues_clear_verifier",
            "rounds": 0,
            "initial_constraints": init_by_cid,
            "final_constraints": init_by_cid,
            "initial_verifier_scores": {
                str(c): {k: v for k, v in initial_verifier_scores[c].items()}
                for c in cids
                if c in initial_verifier_scores
            },
            "final_verifier_scores": {
                str(c): {k: v for k, v in initial_verifier_scores[c].items()}
                for c in cids
                if c in initial_verifier_scores
            },
            "rewriter_generated_tokens": 0,
            "parser_b_generated_tokens": 0,
            "extra_decode_tokens": 0,
            "role_events": {
                "verifier_calls": 0,
                "rewriter_calls": 0,
                "parser_b_calls": 0,
                "rewriter_used": 0,
                "accepted_rounds": 0,
                "rollback_rounds": 0,
                "candidate_cids": 0,
                "accepted_cids": 0,
            },
            "history": [],
            "final_facts": initial_facts,
            "pheromone_final": board.get(job_id),
            "trace_spans": [r for r in (trace.dump() if trace else []) if r.get("event") == "span"],
            "trace_record_count": len(trace.dump()) if trace else 0,
            "initial_meta": initial_meta,
        }

    current_by_cid = {cid: [dict(n) for n in init_by_cid[cid]] for cid in cids}
    current_scores = {
        int(cid): dict(initial_verifier_scores[int(cid)])
        for cid in cids
        if int(cid) in initial_verifier_scores
    }
    current_result = initial_result
    current_facts = initial_facts
    current_status = initial_status
    current_phero = board.get(job_id)
    current_p_yes = dict(p_yes_by_cid)

    role_events = {
        "verifier_calls": 0,
        "rewriter_calls": 0,
        "parser_b_calls": 0,
        "rewriter_used": 0,
        "accepted_rounds": 0,
        "rollback_rounds": 0,
        "candidate_cids": 0,
        "accepted_cids": 0,
    }
    history: List[Dict[str, Any]] = []
    rewriter_tokens_total = 0
    parser_b_tokens_total = 0
    rounds_run = 0
    prior_rewritten_clue: Dict[int, str] = {}

    for round_index in range(1, int(max_rounds) + 1):
        current_phero = board.evaporate(
            job_id, rho=float(rho), round_index=round_index
        )
        suspects = _select_suspects(
            header=header,
            status=current_status,
            constraints_by_cid=current_by_cid,
            p_yes_by_cid=current_p_yes,
            tau_flag=float(tau_flag),
            solver_result=current_result,
            pheromone=current_phero,
            tau_pheromone=float(tau_pheromone),
        )
        if not suspects:
            break
        rounds_run = int(round_index)
        # Suspect pheromone deposits for structural/unsat signals.
        for cid in suspects:
            if current_p_yes.get(cid, 1.0) >= float(tau_flag):
                board.deposit(
                    job_id, cid, -0.25, round_index=round_index, role=_ROLE_BLACKBOARD
                )
        current_phero = board.get(job_id)

        # Role 3: frozen-host canonical rewriter (<=40 tokens, zero regexes).
        if bool(rewrites_from_original) or not prior_rewritten_clue:
            rewrite_header = header
        else:
            clues = [
                prior_rewritten_clue.get(cid, header.clues[cid - 1])
                for cid in cids
            ]
            rewrite_header = replace(header, clues=tuple(clues))
        rewrite_results = list(
            rewriter_batch_fn(rewrite_header, list(suspects))
        )
        role_events["rewriter_calls"] += len(rewrite_results)
        rewritten_by_cid: Dict[int, str] = {}
        for cid, res in zip(suspects, rewrite_results):
            toks = int(res.get("generated_tokens", 0) or 0)
            rewriter_tokens_total += toks
            original = rewrite_header.clues[int(cid) - 1]
            text, ok = sanitize_rewriter_output(res.get("text", ""), original)
            if bool(res.get("used", True)) and text:
                role_events["rewriter_used"] += 1
            rewritten_by_cid[int(cid)] = text if text else original
            prior_rewritten_clue[int(cid)] = rewritten_by_cid[int(cid)]
        emit_role_span(
            trace,
            "constraint",
            turn_id=job_id,
            role=_ROLE_REWRITER,
            round_index=round_index,
            data={
                "suspects": list(suspects),
                "rewritten": sum(
                    1
                    for cid in suspects
                    if rewritten_by_cid[int(cid)] != header.clues[int(cid) - 1]
                ),
            },
        )

        # Role 4: Parser B only on flagged/rewritten clues.
        flagged_cids = {
            int(cid)
            for cid in suspects
            if current_p_yes.get(int(cid), 1.0) < float(tau_flag)
        }
        parser_cids = [
            int(cid)
            for cid in suspects
            if int(cid) in flagged_cids
            or rewritten_by_cid[int(cid)] != header.clues[int(cid) - 1]
        ]
        parser_inputs = [(cid, rewritten_by_cid[int(cid)]) for cid in parser_cids]
        parser_results = (
            list(parser_b_batch_fn(header, parser_inputs))
            if parser_inputs
            else []
        )
        role_events["parser_b_calls"] += len(parser_results)
        changed_by_cid: Dict[int, List[Dict[str, Any]]] = {}
        parser_meta: List[Dict[str, Any]] = []
        for (cid, rewritten_text), res in zip(parser_inputs, parser_results):
            toks = int(res.get("generated_tokens", 0) or 0)
            parser_b_tokens_total += toks
            nodes = res.get("constraints")
            if nodes is None:
                nodes = parse_single_clue_json(res.get("text", ""), header, int(cid))
            if not nodes:
                parser_meta.append({"cid": int(cid), "parsed": False})
                continue
            new_nodes = clean_nodes(nodes)
            old_nodes = clean_nodes(current_by_cid[int(cid)])
            if new_nodes != old_nodes:
                changed_by_cid[int(cid)] = new_nodes
            parser_meta.append({
                "cid": int(cid),
                "parsed": True,
                "changed": new_nodes != old_nodes,
                "rewritten": bool(rewritten_text != header.clues[int(cid) - 1]),
            })
        emit_role_span(
            trace,
            "constraint",
            turn_id=job_id,
            role=_ROLE_PARSER_B,
            round_index=round_index,
            data={
                "suspects": list(suspects),
                "parser_cids": list(parser_cids),
                "changed_cids": sorted(changed_by_cid),
                "tokens": parser_b_tokens_total,
            },
        )
        role_events["candidate_cids"] += len(changed_by_cid)
        if not changed_by_cid:
            history.append({
                "round": int(round_index),
                "suspects": list(suspects),
                "status": current_status,
                "changed_cids": [],
                "accepted": False,
                "rollback": False,
                "reason": "no_changed_candidate",
                "rewriter_tokens": sum(
                    int(r.get("generated_tokens", 0) or 0) for r in rewrite_results
                ),
                "parser_b_tokens": sum(
                    int(r.get("generated_tokens", 0) or 0) for r in parser_results
                ),
            })
            break

        # Build candidate and score changed clues with the inverse verifier.
        candidate_by_cid = {
            cid: [dict(n) for n in current_by_cid[cid]] for cid in cids
        }
        for cid, nodes in changed_by_cid.items():
            candidate_by_cid[int(cid)] = nodes
        changed_cids = sorted(changed_by_cid)
        verify_items = [
            (int(cid), changed_by_cid[int(cid)]) for cid in changed_cids
        ]
        new_scores_list = list(verifier_batch_fn(header, verify_items))
        role_events["verifier_calls"] += len(new_scores_list)
        candidate_scores = {int(cid): dict(current_scores[int(cid)]) for cid in cids if int(cid) in current_scores}
        for cid, res in zip(changed_cids, new_scores_list):
            candidate_scores[int(cid)] = dict(res)
        candidate_log_odds = {
            int(cid): float(candidate_scores[int(cid)]["entailment_log_odds"])
            for cid in cids
            if int(cid) in candidate_scores
        }
        candidate_result, _candidate_meta = solve_constraints(header, candidate_by_cid)
        candidate_facts = facts_from_state(
            constraints_by_cid=candidate_by_cid,
            log_odds_by_cid=candidate_log_odds,
            solver_result=candidate_result,
            round_index=round_index,
        )
        mean_log_odds_before = current_facts.get("mean_entailment_log_odds")
        patch = {
            str(int(cid)): clean_nodes(changed_by_cid[int(cid)])
            for cid in changed_cids
        }
        duplicate = board.has_attempt(job_id, patch)
        if duplicate:
            board.record_attempt(
                job_id,
                hop=round_index,
                patch=patch,
                target_ids=changed_cids,
                accepted=False,
                status="duplicate_rejected",
                diagnostic={"reason": "duplicate_patch"},
            )
            history.append({
                "round": int(round_index),
                "suspects": list(suspects),
                "changed_cids": changed_cids,
                "status": str(candidate_result.get("status")),
                "accepted": False,
                "rollback": True,
                "reason": "duplicate_patch",
            })
            emit_role_span(
                trace,
                "rollback",
                turn_id=job_id,
                role=_ROLE_BLACKBOARD,
                round_index=round_index,
                rollback=True,
                pheromone_delta=0.0,
                data={"reason": "duplicate_patch"},
            )
            break

        commit = board.commit(
            job_id,
            candidate_facts,
            validator=strict_entailment_validator,
            status="verified",
        )
        accepted = bool(commit.committed)
        if accepted:
            role_events["accepted_rounds"] += 1
            role_events["accepted_cids"] += len(changed_cids)
            current_by_cid = candidate_by_cid
            current_scores = candidate_scores
            current_p_yes = {
                int(cid): float(candidate_scores[int(cid)]["p_yes"])
                for cid in cids
                if int(cid) in candidate_scores
            }
            current_result = candidate_result
            current_status = str(candidate_result.get("status"))
            current_facts = candidate_facts
            delta_events = []
            for cid in changed_cids:
                board.deposit(
                    job_id,
                    cid,
                    0.25,
                    round_index=round_index,
                    role=_ROLE_PARSER_B,
                )
                delta_events.append({"cid": int(cid), "delta": 0.25})
            emit_role_span(
                trace,
                "sync",
                turn_id=job_id,
                role=_ROLE_BLACKBOARD,
                round_index=round_index,
                pheromone_delta=0.25,
                rollback=False,
                data={"accepted_cids": changed_cids, "deposits": delta_events},
            )
            board.record_attempt(
                job_id,
                hop=round_index,
                patch=patch,
                target_ids=changed_cids,
                accepted=True,
                status="accepted",
                diagnostic={
                    "candidate_status": current_status,
                    "mean_entailment_log_odds": candidate_facts.get(
                        "mean_entailment_log_odds"
                    ),
                },
            )
        else:
            role_events["rollback_rounds"] += 1
            emit_role_span(
                trace,
                "rollback",
                turn_id=job_id,
                role=_ROLE_BLACKBOARD,
                round_index=round_index,
                pheromone_delta=0.0,
                rollback=True,
                data={
                    "reason": commit.reason,
                    "candidate_status": str(candidate_result.get("status")),
                    "previous_mean_log_odds": current_facts.get(
                        "mean_entailment_log_odds"
                    ),
                    "candidate_mean_log_odds": candidate_facts.get(
                        "mean_entailment_log_odds"
                    ),
                },
            )
            board.record_attempt(
                job_id,
                hop=round_index,
                patch=patch,
                target_ids=changed_cids,
                accepted=False,
                status="rolled_back",
                diagnostic={
                    "reason": commit.reason,
                    "candidate_status": str(candidate_result.get("status")),
                    "candidate_mean_entailment_log_odds": candidate_facts.get(
                        "mean_entailment_log_odds"
                    ),
                },
            )
        history.append({
            "round": int(round_index),
            "suspects": list(suspects),
            "changed_cids": changed_cids,
            "status": str(candidate_result.get("status")),
            "accepted": accepted,
            "rollback": not accepted,
            "reason": None if accepted else commit.reason,
            "mean_entailment_log_odds_before": mean_log_odds_before,
            "candidate_mean_entailment_log_odds": candidate_facts.get(
                "mean_entailment_log_odds"
            ),
            "rewriter_tokens": sum(
                int(r.get("generated_tokens", 0) or 0) for r in rewrite_results
            ),
            "parser_b_tokens": sum(
                int(r.get("generated_tokens", 0) or 0) for r in parser_results
            ),
            "parser_meta": parser_meta,
        })
        # Stop on first verified unique_sat (accepted alternative or original
        # unique_sat preserved by rollback).
        if current_status == compiler.STATUS_UNIQUE_SAT:
            break

    board.governor.finish_job(job_id, status=str(current_status))
    final_phero = board.get(job_id)
    extra_tokens = int(rewriter_tokens_total + parser_b_tokens_total)
    trace_spans = [r for r in (trace.dump() if trace else []) if r.get("event") == "span"]
    return {
        "puzzle_id": job_id,
        "initial_status": initial_status,
        "status": str(current_status),
        "solution_table": current_result.get("solution_table"),
        "initial_solution_table": initial_result.get("solution_table"),
        "unsat_core_clues": list(current_result.get("unsat_core_clues") or []),
        "skipped": False,
        "skip_reason": None,
        "rounds": int(rounds_run),
        "initial_constraints": init_by_cid,
        "final_constraints": current_by_cid,
        "initial_verifier_scores": {
            str(c): dict(initial_verifier_scores[c])
            for c in cids
            if c in initial_verifier_scores
        },
        "final_verifier_scores": {
            str(c): dict(current_scores[c])
            for c in cids
            if c in current_scores
        },
        "rewriter_generated_tokens": int(rewriter_tokens_total),
        "parser_b_generated_tokens": int(parser_b_tokens_total),
        "extra_decode_tokens": int(extra_tokens),
        "role_events": role_events,
        "history": history,
        "final_facts": current_facts,
        "attempts": list(board.governor.list_attempts(job_id)),
        "pheromone_final": final_phero,
        "trace_spans": trace_spans,
        "trace_record_count": len(trace.dump()) if trace else 0,
        "initial_meta": initial_meta,
    }


def run_swarm_corpus(
    puzzles: Sequence[Mapping[str, Any]],
    *,
    verifier_batch_fn: Callable[
        [Sequence[Mapping[str, Any]]], Sequence[Mapping[str, Any]]
    ],
    rewriter_batch_fn: Callable[
        [Sequence[Mapping[str, Any]]], Sequence[Mapping[str, Any]]
    ],
    parser_b_batch_fn: Callable[
        [Sequence[Mapping[str, Any]]], Sequence[Mapping[str, Any]]
    ],
    board: CluePheromoneBoard,
    tau_flag: float,
    rho: float = DEFAULT_RHO,
    tau_pheromone: float = DEFAULT_TAU_PHEROMONE,
    max_rounds: int = DEFAULT_MAX_ROUNDS,
    trace: Optional[TraceRecorder] = None,
    rewrites_from_original: bool = True,
) -> Dict[str, Any]:
    """Round-synchronized corpus swarm with globally batched GPU callbacks.

    Every puzzle keeps its own SQLite blackboard job, pheromone table,
    verified-fact revisions, attempt history and ``onb.trace.v2`` spans, but
    the rewriter / Parser B / verifier GPU roles are invoked once per round
    across the whole corpus so 1,000 puzzles amortize container/batching
    overhead.  Semantics match :func:`run_swarm_puzzle` exactly.

    Each input puzzle mapping must provide ``puzzle_id``, ``header``
    (:class:`PuzzleHeader`), ``initial_by_cid`` and complete
    ``initial_verifier_scores`` (keyed by integer cid).

    Global callbacks receive a flat list of item dicts and must return a list
    aligned to that order:

    * verifier item: ``{"puzzle_id", "header", "cid", "constraints"}``
    * rewriter item: ``{"puzzle_id", "header", "cid", "prompt"}``
    * parser_b item: ``{"puzzle_id", "header", "cid", "clue_text", "prompt"}``
    """
    states: Dict[str, Dict[str, Any]] = {}
    order_pids: List[str] = []
    active: Dict[str, Dict[str, Any]] = {}
    spans_by_turn: Dict[str, List[Dict[str, Any]]] = {}

    def _emit(spans_pid: str, span_name: str, **kwargs: Any) -> None:
        emit_role_span(trace, span_name, turn_id=spans_pid, **kwargs)

    def _finalize(st: Dict[str, Any], *, status: Optional[str] = None) -> None:
        pid = st["puzzle_id"]
        if st.get("finished"):
            return
        st["finished"] = True
        try:
            board.governor.finish_job(pid, status=str(status or st["current_status"]))
        except Exception:
            pass
        st["final_phero"] = board.get(pid)

    for p in puzzles:
        pid = str(p["puzzle_id"])
        header = p["header"]
        cids = list(range(1, len(header.clues) + 1))
        init_by_cid = {
            int(cid): [dict(n) for n in (p.get("initial_by_cid") or {}).get(cid, [])]
            for cid in cids
        }
        raw_scores = p.get("initial_verifier_scores") or {}
        missing = [cid for cid in cids if cid not in raw_scores and str(cid) not in raw_scores]
        if missing:
            raise ValueError(
                f"puzzle {pid}: missing initial verifier scores for cids {missing[:8]}"
            )
        init_scores = {
            int(cid): dict(
                raw_scores[cid] if cid in raw_scores else raw_scores[str(cid)]
            )
            for cid in cids
        }
        p_yes_by_cid = {
            int(cid): float(init_scores[int(cid)]["p_yes"]) for cid in cids
        }
        lo_by_cid = {
            int(cid): float(init_scores[int(cid)]["entailment_log_odds"])
            for cid in cids
        }
        initial_phero = {
            int(cid): (1.0 if p_yes_by_cid[int(cid)] >= float(tau_flag) else 0.0)
            for cid in cids
        }
        board.begin_puzzle(
            pid,
            cids,
            initial_values=initial_phero,
            payload={"num_clues": len(cids), "entity_mode": header.entity_mode()},
        )
        _emit(
            pid,
            "fork",
            role=_ROLE_PARSER_A,
            round_index=0,
            data={"initial_status_hint": "initial", "num_clues": len(cids)},
        )
        initial_result, initial_meta = solve_constraints(header, init_by_cid)
        initial_status = str(initial_result.get("status"))
        initial_facts = facts_from_state(
            constraints_by_cid=init_by_cid,
            log_odds_by_cid=lo_by_cid,
            solver_result=initial_result,
            round_index=0,
        )
        board.commit(pid, initial_facts, validator=None, status="initial")
        _emit(
            pid,
            "grounding",
            role=_ROLE_VERIFIER,
            round_index=0,
            data={
                "initial_status": initial_status,
                "flagged": int(
                    sum(
                        1
                        for cid in cids
                        if p_yes_by_cid[int(cid)] < float(tau_flag)
                    )
                ),
            },
        )
        all_clear = all(
            p_yes_by_cid[int(cid)] >= float(tau_flag) for cid in cids
        )
        st: Dict[str, Any] = {
            "puzzle_id": pid,
            "header": header,
            "cids": cids,
            "init_by_cid": init_by_cid,
            "initial_scores": {cid: dict(init_scores[cid]) for cid in cids},
            "initial_status": initial_status,
            "initial_result": initial_result,
            "initial_facts": initial_facts,
            "initial_meta": initial_meta,
            "current_by_cid": {
                cid: [dict(n) for n in init_by_cid[cid]] for cid in cids
            },
            "current_scores": {cid: dict(init_scores[cid]) for cid in cids},
            "current_p_yes": dict(p_yes_by_cid),
            "current_result": initial_result,
            "current_status": initial_status,
            "current_facts": initial_facts,
            "current_phero": board.get(pid),
            "role_events": {
                "verifier_calls": 0,
                "rewriter_calls": 0,
                "parser_b_calls": 0,
                "rewriter_used": 0,
                "accepted_rounds": 0,
                "rollback_rounds": 0,
                "candidate_cids": 0,
                "accepted_cids": 0,
            },
            "history": [],
            "rewriter_tokens_total": 0,
            "parser_b_tokens_total": 0,
            "rounds_run": 0,
            "prior_rewritten": {},
            "skipped": False,
            "skip_reason": None,
            "finished": False,
        }
        if initial_status == compiler.STATUS_UNIQUE_SAT and all_clear:
            _emit(
                pid,
                "sync",
                role=_ROLE_BLACKBOARD,
                round_index=0,
                data={"skipped_untouched_unique_sat": True},
            )
            st["skipped"] = True
            st["skip_reason"] = "unique_sat_all_clues_clear_verifier"
            _finalize(st, status="skipped_unique_sat")
            states[pid] = st
            order_pids.append(pid)
            continue
        states[pid] = st
        order_pids.append(pid)
        active[pid] = st

    for round_index in range(1, int(max_rounds) + 1):
        if not active:
            break
        pending_suspects: Dict[str, List[int]] = {}
        pending_rw_items: List[Dict[str, Any]] = []
        for pid, st in list(active.items()):
            header = st["header"]
            st["current_phero"] = board.evaporate(
                pid, rho=float(rho), round_index=round_index
            )
            suspects = _select_suspects(
                header=header,
                status=st["current_status"],
                constraints_by_cid=st["current_by_cid"],
                p_yes_by_cid=st["current_p_yes"],
                tau_flag=float(tau_flag),
                solver_result=st["current_result"],
                pheromone=st["current_phero"],
                tau_pheromone=float(tau_pheromone),
            )
            if not suspects:
                _finalize(st)
                active.pop(pid, None)
                continue
            st["rounds_run"] = int(round_index)
            for cid in suspects:
                if st["current_p_yes"].get(cid, 1.0) >= float(tau_flag):
                    board.deposit(
                        pid,
                        cid,
                        -0.25,
                        round_index=round_index,
                        role=_ROLE_BLACKBOARD,
                    )
            st["current_phero"] = board.get(pid)
            pending_suspects[pid] = suspects
            if bool(rewrites_from_original) or not st["prior_rewritten"]:
                rewrite_header = header
            else:
                clues = [
                    st["prior_rewritten"].get(
                        int(cid), header.clues[int(cid) - 1]
                    )
                    for cid in st["cids"]
                ]
                rewrite_header = replace(header, clues=tuple(clues))
            st["rewrite_header"] = rewrite_header
            for cid in suspects:
                pending_rw_items.append({
                    "puzzle_id": pid,
                    "header": rewrite_header,
                    "cid": int(cid),
                    "prompt": rewriter_prompt(rewrite_header, int(cid)),
                })
        if not active:
            break

        rw_results = (
            list(rewriter_batch_fn(pending_rw_items)) if pending_rw_items else []
        )
        if len(rw_results) != len(pending_rw_items):
            raise RuntimeError(
                f"rewriter_batch_fn returned {len(rw_results)} results for "
                f"{len(pending_rw_items)} items"
            )
        rw_by_pid: Dict[str, List[Tuple[Dict[str, Any], Mapping[str, Any]]]] = {}
        for item, res in zip(pending_rw_items, rw_results):
            rw_by_pid.setdefault(item["puzzle_id"], []).append((item, res))
        pending_parser_items: List[Dict[str, Any]] = []
        for pid in list(pending_suspects):
            st = active[pid]
            header = st["header"]
            rewrite_header = st["rewrite_header"]
            suspects = pending_suspects[pid]
            rewritten_by_cid: Dict[int, str] = {}
            rew_tokens = 0
            pairs = rw_by_pid.get(pid, [])
            if len(pairs) != len(suspects):
                raise RuntimeError(
                    f"puzzle {pid}: rewriter returned {len(pairs)} results for "
                    f"{len(suspects)} suspects"
                )
            for item, res in pairs:
                cid = int(item["cid"])
                toks = int(res.get("generated_tokens", 0) or 0)
                rew_tokens += toks
                st["rewriter_tokens_total"] += toks
                original = rewrite_header.clues[cid - 1]
                text, ok = sanitize_rewriter_output(res.get("text", ""), original)
                if bool(res.get("used", True)) and text:
                    st["role_events"]["rewriter_used"] += 1
                rewritten_by_cid[cid] = text if text else original
                st["prior_rewritten"][cid] = rewritten_by_cid[cid]
            st["role_events"]["rewriter_calls"] += len(pairs)
            st["round_rewriter_tokens"] = int(rew_tokens)
            _emit(
                pid,
                "constraint",
                role=_ROLE_REWRITER,
                round_index=round_index,
                data={
                    "suspects": list(suspects),
                    "rewritten": sum(
                        1
                        for cid in suspects
                        if rewritten_by_cid[int(cid)] != header.clues[int(cid) - 1]
                    ),
                },
            )
            st["round_rewritten"] = rewritten_by_cid
            flagged_cids = {
                int(cid)
                for cid in suspects
                if st["current_p_yes"].get(int(cid), 1.0) < float(tau_flag)
            }
            parser_cids = [
                int(cid)
                for cid in suspects
                if int(cid) in flagged_cids
                or rewritten_by_cid[int(cid)] != header.clues[int(cid) - 1]
            ]
            st["round_parser_cids"] = parser_cids
            for cid in parser_cids:
                clue_text = rewritten_by_cid[int(cid)]
                pending_parser_items.append({
                    "puzzle_id": pid,
                    "header": header,
                    "cid": int(cid),
                    "clue_text": clue_text,
                    "prompt": parser_b_prompt(header, int(cid), clue_text),
                })

        parser_results = (
            list(parser_b_batch_fn(pending_parser_items))
            if pending_parser_items
            else []
        )
        if len(parser_results) != len(pending_parser_items):
            raise RuntimeError(
                f"parser_b_batch_fn returned {len(parser_results)} results for "
                f"{len(pending_parser_items)} items"
            )
        parser_by_pid: Dict[str, List[Tuple[Dict[str, Any], Mapping[str, Any]]]] = {}
        for item, res in zip(pending_parser_items, parser_results):
            parser_by_pid.setdefault(item["puzzle_id"], []).append((item, res))

        pending_changes: Dict[str, Tuple[Dict[int, List[Dict[str, Any]]], List[Dict[str, Any]]]] = {}
        for pid in list(pending_suspects):
            st = active.get(pid)
            if st is None:
                continue
            header = st["header"]
            suspects = pending_suspects[pid]
            parser_cids = list(st.get("round_parser_cids", []))
            changed_by_cid: Dict[int, List[Dict[str, Any]]] = {}
            parser_meta: List[Dict[str, Any]] = []
            parser_tokens = 0
            pairs = parser_by_pid.get(pid, [])
            if len(pairs) != len(parser_cids):
                raise RuntimeError(
                    f"puzzle {pid}: parser_b returned {len(pairs)} results for "
                    f"{len(parser_cids)} parser clues"
                )
            for item, res in pairs:
                cid = int(item["cid"])
                toks = int(res.get("generated_tokens", 0) or 0)
                parser_tokens += toks
                st["parser_b_tokens_total"] += toks
                nodes = res.get("constraints")
                if nodes is None:
                    nodes = parse_single_clue_json(
                        res.get("text", ""), header, cid
                    )
                if not nodes:
                    parser_meta.append({"cid": cid, "parsed": False})
                    continue
                new_nodes = clean_nodes(nodes)
                old_nodes = clean_nodes(st["current_by_cid"][cid])
                if new_nodes != old_nodes:
                    changed_by_cid[cid] = new_nodes
                parser_meta.append({
                    "cid": cid,
                    "parsed": True,
                    "changed": new_nodes != old_nodes,
                    "rewritten": bool(
                        str(item.get("clue_text", "")) != header.clues[cid - 1]
                    ),
                })
            st["round_parser_b_tokens"] = int(parser_tokens)
            st["role_events"]["parser_b_calls"] += len(pairs)
            _emit(
                pid,
                "constraint",
                role=_ROLE_PARSER_B,
                round_index=round_index,
                data={
                    "suspects": list(suspects),
                    "parser_cids": parser_cids,
                    "changed_cids": sorted(changed_by_cid),
                    "tokens": int(st["parser_b_tokens_total"]),
                },
            )
            st["role_events"]["candidate_cids"] += len(changed_by_cid)
            if not changed_by_cid:
                st["history"].append({
                    "round": int(round_index),
                    "suspects": list(suspects),
                    "status": st["current_status"],
                    "changed_cids": [],
                    "accepted": False,
                    "rollback": False,
                    "reason": "no_changed_candidate",
                    "rewriter_tokens": int(st.get("round_rewriter_tokens", 0)),
                    "parser_b_tokens": int(parser_tokens),
                })
                _finalize(st)
                active.pop(pid, None)
                continue
            pending_changes[pid] = (changed_by_cid, parser_meta)

        if not active:
            break
        verify_items: List[Dict[str, Any]] = []
        for pid, (changed_by_cid, _parser_meta) in pending_changes.items():
            st = active.get(pid)
            if st is None:
                continue
            for cid in sorted(changed_by_cid):
                verify_items.append({
                    "puzzle_id": pid,
                    "header": st["header"],
                    "cid": int(cid),
                    "constraints": changed_by_cid[int(cid)],
                })
        verify_results = list(verifier_batch_fn(verify_items)) if verify_items else []
        if len(verify_results) != len(verify_items):
            raise RuntimeError(
                f"verifier_batch_fn returned {len(verify_results)} results for "
                f"{len(verify_items)} items"
            )
        verify_by_pid: Dict[str, Dict[int, Mapping[str, Any]]] = {}
        for item, res in zip(verify_items, verify_results):
            verify_by_pid.setdefault(item["puzzle_id"], {})[int(item["cid"])] = res

        for pid in list(pending_changes):
            st = active.get(pid)
            if st is None:
                continue
            header = st["header"]
            cids = st["cids"]
            changed_by_cid, parser_meta = pending_changes[pid]
            changed_cids = sorted(changed_by_cid)
            new_scores = verify_by_pid.get(pid, {})
            if any(cid not in new_scores for cid in changed_cids):
                raise RuntimeError(f"puzzle {pid}: missing verifier scores")
            st["role_events"]["verifier_calls"] += len(changed_cids)
            candidate_by_cid = {
                cid: [dict(n) for n in st["current_by_cid"][cid]] for cid in cids
            }
            for cid in changed_cids:
                candidate_by_cid[int(cid)] = changed_by_cid[int(cid)]
            candidate_scores = {
                cid: dict(st["current_scores"][cid])
                for cid in cids
                if cid in st["current_scores"]
            }
            for cid in changed_cids:
                candidate_scores[int(cid)] = dict(new_scores[int(cid)])
            candidate_log_odds = {
                int(cid): float(candidate_scores[int(cid)]["entailment_log_odds"])
                for cid in cids
                if cid in candidate_scores
            }
            candidate_result, _meta = solve_constraints(header, candidate_by_cid)
            candidate_facts = facts_from_state(
                constraints_by_cid=candidate_by_cid,
                log_odds_by_cid=candidate_log_odds,
                solver_result=candidate_result,
                round_index=round_index,
            )
            mean_log_odds_before = st["current_facts"].get(
                "mean_entailment_log_odds"
            )
            patch = {
                str(int(cid)): clean_nodes(changed_by_cid[int(cid)])
                for cid in changed_cids
            }
            duplicate = board.has_attempt(pid, patch)
            if duplicate:
                board.record_attempt(
                    pid,
                    hop=round_index,
                    patch=patch,
                    target_ids=changed_cids,
                    accepted=False,
                    status="duplicate_rejected",
                    diagnostic={"reason": "duplicate_patch"},
                )
                st["history"].append({
                    "round": int(round_index),
                    "suspects": list(pending_suspects[pid]),
                    "changed_cids": changed_cids,
                    "status": str(candidate_result.get("status")),
                    "accepted": False,
                    "rollback": True,
                    "reason": "duplicate_patch",
                })
                _emit(
                    pid,
                    "rollback",
                    role=_ROLE_BLACKBOARD,
                    round_index=round_index,
                    rollback=True,
                    pheromone_delta=0.0,
                    data={"reason": "duplicate_patch"},
                )
                _finalize(st)
                active.pop(pid, None)
                continue

            commit = board.commit(
                pid,
                candidate_facts,
                validator=strict_entailment_validator,
                status="verified",
            )
            accepted = bool(commit.committed)
            if accepted:
                st["role_events"]["accepted_rounds"] += 1
                st["role_events"]["accepted_cids"] += len(changed_cids)
                st["current_by_cid"] = candidate_by_cid
                st["current_scores"] = candidate_scores
                st["current_p_yes"] = {
                    int(cid): float(candidate_scores[int(cid)]["p_yes"])
                    for cid in cids
                    if int(cid) in candidate_scores
                }
                st["current_result"] = candidate_result
                st["current_status"] = str(candidate_result.get("status"))
                st["current_facts"] = candidate_facts
                delta_events = []
                for cid in changed_cids:
                    board.deposit(
                        pid,
                        cid,
                        0.25,
                        round_index=round_index,
                        role=_ROLE_PARSER_B,
                    )
                    delta_events.append({"cid": int(cid), "delta": 0.25})
                _emit(
                    pid,
                    "sync",
                    role=_ROLE_BLACKBOARD,
                    round_index=round_index,
                    pheromone_delta=0.25,
                    rollback=False,
                    data={
                        "accepted_cids": changed_cids,
                        "deposits": delta_events,
                    },
                )
                board.record_attempt(
                    pid,
                    hop=round_index,
                    patch=patch,
                    target_ids=changed_cids,
                    accepted=True,
                    status="accepted",
                    diagnostic={
                        "candidate_status": st["current_status"],
                        "mean_entailment_log_odds": candidate_facts.get(
                            "mean_entailment_log_odds"
                        ),
                    },
                )
            else:
                st["role_events"]["rollback_rounds"] += 1
                _emit(
                    pid,
                    "rollback",
                    role=_ROLE_BLACKBOARD,
                    round_index=round_index,
                    pheromone_delta=0.0,
                    rollback=True,
                    data={
                        "reason": commit.reason,
                        "candidate_status": str(candidate_result.get("status")),
                        "previous_mean_log_odds": st["current_facts"].get(
                            "mean_entailment_log_odds"
                        ),
                        "candidate_mean_log_odds": candidate_facts.get(
                            "mean_entailment_log_odds"
                        ),
                    },
                )
                board.record_attempt(
                    pid,
                    hop=round_index,
                    patch=patch,
                    target_ids=changed_cids,
                    accepted=False,
                    status="rolled_back",
                    diagnostic={
                        "reason": commit.reason,
                        "candidate_status": str(candidate_result.get("status")),
                        "candidate_mean_entailment_log_odds": candidate_facts.get(
                            "mean_entailment_log_odds"
                        ),
                    },
                )
            st["history"].append({
                "round": int(round_index),
                "suspects": list(pending_suspects[pid]),
                "changed_cids": changed_cids,
                "status": str(candidate_result.get("status")),
                "accepted": accepted,
                "rollback": not accepted,
                "reason": None if accepted else commit.reason,
                "mean_entailment_log_odds_before": mean_log_odds_before,
                "candidate_mean_entailment_log_odds": candidate_facts.get(
                    "mean_entailment_log_odds"
                ),
                "rewriter_tokens": int(st.get("round_rewriter_tokens", 0)),
                "parser_b_tokens": int(st.get("round_parser_b_tokens", 0)),
                "parser_meta": parser_meta,
            })
            if st["current_status"] == compiler.STATUS_UNIQUE_SAT:
                _finalize(st)
                active.pop(pid, None)

    for pid in list(active):
        st = active.pop(pid)
        _finalize(st)

    if trace is not None:
        for rec in trace.dump():
            if rec.get("event") != "span":
                continue
            tid = str(rec.get("turn_id", ""))
            spans_by_turn.setdefault(tid, []).append(rec)

    def _result_for(st: Dict[str, Any]) -> Dict[str, Any]:
        pid = st["puzzle_id"]
        extra_tokens = int(
            st["rewriter_tokens_total"] + st["parser_b_tokens_total"]
        )
        spans = spans_by_turn.get(pid, [])
        return {
            "puzzle_id": pid,
            "initial_status": st["initial_status"],
            "status": str(st["current_status"]),
            "solution_table": st["current_result"].get("solution_table"),
            "initial_solution_table": st["initial_result"].get("solution_table"),
            "unsat_core_clues": list(
                st["current_result"].get("unsat_core_clues") or []
            ),
            "skipped": bool(st["skipped"]),
            "skip_reason": st["skip_reason"],
            "rounds": int(st["rounds_run"]),
            "initial_constraints": st["init_by_cid"],
            "final_constraints": st["current_by_cid"],
            "initial_verifier_scores": {
                str(cid): dict(st["initial_scores"][int(cid)])
                for cid in st["cids"]
            },
            "final_verifier_scores": {
                str(cid): dict(st["current_scores"][int(cid)])
                for cid in st["cids"]
                if int(cid) in st["current_scores"]
            },
            "rewriter_generated_tokens": int(st["rewriter_tokens_total"]),
            "parser_b_generated_tokens": int(st["parser_b_tokens_total"]),
            "extra_decode_tokens": extra_tokens,
            "role_events": dict(st["role_events"]),
            "history": st["history"],
            "final_facts": st["current_facts"],
            "attempts": list(board.governor.list_attempts(pid)),
            "pheromone_final": st.get("final_phero", board.get(pid)),
            "trace_spans": spans,
            "trace_record_count": len(spans),
            "initial_meta": st["initial_meta"],
        }

    results = [_result_for(states[pid]) for pid in order_pids]
    totals = {
        "puzzles": len(results),
        "skipped_untouched_unique_sat": sum(1 for r in results if r["skipped"]),
        "rewriter_generated_tokens": sum(
            r["rewriter_generated_tokens"] for r in results
        ),
        "parser_b_generated_tokens": sum(
            r["parser_b_generated_tokens"] for r in results
        ),
        "extra_decode_tokens": sum(r["extra_decode_tokens"] for r in results),
        "rounds_total": sum(r["rounds"] for r in results),
        "rounds_histogram": {
            str(k): sum(1 for r in results if int(r["rounds"]) == k)
            for k in sorted({int(r["rounds"]) for r in results})
        },
        "status_counts": {
            str(k): sum(1 for r in results if r["status"] == str(k))
            for k in sorted({r["status"] for r in results})
        },
        "initial_status_counts": {
            str(k): sum(1 for r in results if r["initial_status"] == str(k))
            for k in sorted({r["initial_status"] for r in results})
        },
        "role_events_total": {
            key: sum(int(r["role_events"].get(key, 0)) for r in results)
            for key in (
                "verifier_calls",
                "rewriter_calls",
                "parser_b_calls",
                "rewriter_used",
                "accepted_rounds",
                "rollback_rounds",
                "candidate_cids",
                "accepted_cids",
            )
        },
    }
    return {
        "schema": SWARM_SCHEMA,
        "tau_flag": float(tau_flag),
        "rho": float(rho),
        "tau_pheromone": float(tau_pheromone),
        "max_rounds": int(max_rounds),
        "results": results,
        "by_puzzle_id": {r["puzzle_id"]: r for r in results},
        "totals": totals,
    }


# ---------------------------------------------------------------------------
# Arm 2 matched-token best-of-N helpers
# ---------------------------------------------------------------------------


def arm2_capped_max_new_tokens(
    remaining_tokens: int,
    n_prompts: int,
    *,
    default_max_tokens: int = DEFAULT_ARM2_MAX_TOKENS,
    min_tokens: int = 8,
) -> int:
    """Strict upper bound per prompt so a batch cannot exceed remaining budget."""
    if int(remaining_tokens) <= 0 or int(n_prompts) <= 0:
        return 0
    per = int(remaining_tokens) // max(1, int(n_prompts))
    if per < int(min_tokens):
        return 0
    return int(min(int(default_max_tokens), per))


def majority_solution(
    candidate_tables: Sequence[Sequence[Mapping[str, Any]]],
) -> Tuple[Optional[List[Dict[str, Any]]], int, int]:
    """Strict-majority vote over Z3 ``unique_sat`` solution tables."""
    tally: Dict[str, Tuple[List[Dict[str, Any]], int]] = {}
    for table in candidate_tables:
        key = json.dumps(list(table), sort_keys=True, separators=(",", ":"))
        if key not in tally:
            tally[key] = ([dict(row) for row in table], 0)
        tally[key] = (tally[key][0], tally[key][1] + 1)
    if not tally:
        return None, 0, 0
    best_key, (best_table, best_count) = max(
        tally.items(), key=lambda kv: (kv[1][1], -list(tally).index(kv[0]))
    )
    total = len(candidate_tables)
    if best_count * 2 <= total:
        return None, int(best_count), int(total)
    return best_table, int(best_count), int(total)


__all__ = [
    "SWARM_SCHEMA",
    "DEFAULT_RHO",
    "DEFAULT_TAU_PHEROMONE",
    "DEFAULT_MAX_ROUNDS",
    "DEFAULT_REWRITER_MAX_TOKENS",
    "DEFAULT_ARM2_TEMPERATURE",
    "DEFAULT_ARM2_MAX_TOKENS",
    "sigmoid",
    "p_yes_from_logits",
    "calibrate_verifier_threshold",
    "strict_entailment_validator",
    "CluePheromoneBoard",
    "header_with_clue",
    "clean_nodes",
    "canonical_ast_from_by_cid",
    "solve_constraints",
    "verifier_prompt",
    "rewriter_prompt",
    "parser_b_prompt",
    "parse_single_clue_json",
    "sanitize_rewriter_output",
    "facts_from_state",
    "emit_role_span",
    "score_verifier_batch",
    "decode_rewriter_batch",
    "decode_constrained_batch",
    "run_swarm_puzzle",
    "run_swarm_corpus",
    "arm2_capped_max_new_tokens",
    "majority_solution",
]
