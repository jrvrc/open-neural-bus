"""Neuro-symbolic prefill sensor: read a discrete atom directly from ``W_U``.

A sensor cartridge's job is to hand *exact* IDs (tenant, intent, policy flag, entity) to
deterministic Python/SQLite.  This module implements the zero-decode-step readout used by that
handoff:

    atom_logits = W_U[atom_token_ids] @ RMSNorm(final_hidden_at_last_prompt_token)

One prefill pass, no generation.  The readout is **read-only**: it never mutates the host, so
``MountedPPL`` drift is exactly zero.  A symbol only fires when the routing gate is open
(``gate > tau_g``) *and* the top-1/top-2 logit margin clears ``delta``; otherwise it returns
``fired=False`` so callers fall through to the host / "no sensor" path.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import torch
import torch.nn.functional as F


@dataclass
class SymbolRead:
    """Result of a single-call prefill readout."""

    token_id: int
    token: str
    logit: float
    margin: float
    gate: float
    fired: bool


@torch.no_grad()
def read_symbol_logits(
    rt,
    atom_token_ids: Iterable[int],
    prompt: str,
    *,
    module_id: Optional[str] = None,
    gate_threshold: float = 0.0,
    margin_threshold: float = 0.0,
    use_final_norm: bool = True,
) -> SymbolRead:
    """Single prefill pass (0 decoded tokens): score ``W_U[atom ids] @ RMSNorm(final_hidden)``.

    ``module_id`` selects which routing gate guards the read (defaults to the first mounted
    cartridge).  ``fired`` is True iff ``gate > gate_threshold`` and ``margin >= margin_threshold``.
    """
    ids = torch.as_tensor(list(atom_token_ids), device=rt.device, dtype=torch.long)
    if ids.numel() == 0:
        raise ValueError("atom_token_ids is empty")

    enc = rt.tokenizer(prompt, return_tensors="pt")
    if hasattr(enc, "to"):
        enc = enc.to(rt.device)
    out = rt.model(**enc, output_hidden_states=True)
    h = out.hidden_states[-1][:, -1, :]
    if use_final_norm:
        norm = getattr(getattr(rt.model, "model", None), "norm", None)
        if norm is not None:
            h = norm(h)

    W_U = rt.model.get_output_embeddings().weight
    logits = F.linear(h.float(), W_U.index_select(0, ids).float())[0]
    k = min(2, int(logits.numel()))
    vals, idx = logits.topk(k)
    margin = float(vals[0] - vals[1]) if k > 1 else float("inf")

    mid = module_id
    if mid is None and rt.cartridges:
        mid = next(iter(rt.cartridges))
    gate = float(rt.last_gates.get(mid, 0.0)) if mid is not None else 0.0

    best = int(idx[0])
    tid = int(ids[best])
    fired = bool(gate > gate_threshold and margin >= margin_threshold)
    return SymbolRead(
        token_id=tid,
        token=rt.tokenizer.decode([tid]),
        logit=float(vals[0]),
        margin=margin,
        gate=gate,
        fired=fired,
    )
