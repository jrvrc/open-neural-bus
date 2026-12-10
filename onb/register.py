"""Canonical register ABI prototype for plug-and-play single-pass composition.

**Problem.** True single-pass 2-hop stacking needs cartridge B to read something from cartridge A's
hidden state. Pairwise fine-tuning couples them (breaks plug-and-play). The fix tested here is a
*standard interface*: a reserved register in canonical ``S_bus``.

**Contract (the ABI).**
  * A *register* is a single L2-normalized vector in canonical ``S_bus`` (``k_bus``-dim).
  * **Writer (hop-1 cartridge):** ``write_register(h_answer, encode_bus)`` – encode the hidden state
    that produced the intermediate answer and normalize it into the register.
  * **Reader (hop-2 cartridge):** ``read_register(register, key_bank)`` – score the register against
    its own canonical key bank and return the best match. Because both sides use canonical ``S_bus``
    coordinates and a fixed normalization, cartridges are trained against the *spec*, not each other.

This module implements the mechanical contract (encoded/normalized/decoded identically on both sides).
Wiring it into cartridge training (a write head on hop-1, a read-concat on hop-2) and host routing is
the next milestone; here we validate the interface math is well-defined and identifiable same-host.
"""

from typing import Optional, Tuple

import torch
import torch.nn.functional as F


def write_register(answer_hidden: torch.Tensor, encode_bus) -> torch.Tensor:
    """Hop-1 side: map the answer's hidden state into a normalized canonical register.

    ``answer_hidden`` is ``(..., D_host)``; ``encode_bus`` maps it to ``(..., k_bus)`` (for example
    ``ONBRuntime.encode_bus`` at the entry slot). Returns normalized ``(..., k_bus)``.
    """
    reg = encode_bus(answer_hidden)
    return F.normalize(reg.float(), dim=-1)


def read_register(
    register: torch.Tensor,
    key_bank: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Hop-2 side: match a register against a canonical key bank.

    ``register``: ``(k_bus,)``; ``key_bank``: ``(N, k_bus)``. Returns ``(index, score)`` of the
    best cosine match, so a reader cartridge can route/act on the intermediate answer.
    """
    r = F.normalize(register.float().reshape(-1), dim=-1)
    bank = F.normalize(key_bank.float(), dim=-1)
    scores = bank @ r
    idx = int(scores.argmax().item())
    return idx, scores[idx]


def read_register_scores(register: torch.Tensor, key_bank: torch.Tensor) -> torch.Tensor:
    """Full ``(N,)`` cosine score vector (differentiable; for a learned reader)."""
    r = F.normalize(register.float().reshape(-1), dim=-1)
    bank = F.normalize(key_bank.float(), dim=-1)
    return bank @ r


def register_agreement(
    register: torch.Tensor,
    key_bank: torch.Tensor,
    target_index: Optional[int] = None,
) -> bool:
    """True if the register's best key-bank match is ``target_index`` (writer/reader agree)."""
    idx, _ = read_register(register, key_bank)
    return target_index is None or idx == int(target_index)