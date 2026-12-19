"""Data-free unembedding alignment for cross-host cartridge re-seating.

The cartridge emits ``delta_bus`` in the canonical bus. Each host decodes it linearly into the
residual stream (``L = gain * sigma * Q_bus @ R_align``) and then projects through its unembedding
(``W_U``). If we want the *same token-logit delta* on the student host as on the teacher host, we
can solve, per slot, for a bus-space map ``M`` such that ``W_U_student @ L_student @ M`` matches
``W_U_teacher @ L_teacher``. Composing ``M`` into the linear ``up.weight`` re-seats the cartridge
using only public model weights — no private facts and no optimization.
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch

from .cartridge import Cartridge
from .subspaces import HostProfile, SlotBasis


def get_unembedding_weight(model) -> torch.Tensor:
    """Returns the output projection ``[vocab, d_model]`` across common HF layouts."""
    getter = getattr(model, "get_output_embeddings", None)
    if getter is not None:
        output = getter()
        if output is not None and getattr(output, "weight", None) is not None:
            return output.weight
    for path in ("lm_head.weight", "embed_out.weight", "model.lm_head.weight"):
        obj = model
        for attr in path.split("."):
            obj = getattr(obj, attr, None)
            if obj is None:
                break
        if isinstance(obj, torch.Tensor):
            return obj
    raise AttributeError(f"Could not locate an unembedding matrix on {type(model).__name__}.")


def decode_linear_map(slot: SlotBasis, gain: float = 1.0) -> torch.Tensor:
    """Linear part of ``decode_bus`` as ``[d_model, k_bus]`` (column convention)."""
    return (gain * slot.sigma) * (slot.Q_bus.float() @ slot.R_align.float())


def _solve_alignment(
    teacher_unembed: torch.Tensor,
    student_unembed: torch.Tensor,
    teacher_slot: SlotBasis,
    student_slot: SlotBasis,
    ridge: float = 1e-4,
    gain: float = 1.0,
    teacher_row_ids: Optional[Sequence[int]] = None,
    student_row_ids: Optional[Sequence[int]] = None,
) -> torch.Tensor:
    """Solves ``J_student @ M ~= J_teacher`` in the canonical bus (ridge least squares).

    ``teacher_row_ids`` / ``student_row_ids`` restrict the fit to a paired subset of vocabulary
    rows (shared single-token anchors).  Pair the *same token string* on both sides; the full
    vocabulary is used when both are ``None``.
    """
    device = teacher_unembed.device
    L_t = decode_linear_map(teacher_slot, gain).to(device=device, dtype=torch.float32)
    L_s = decode_linear_map(student_slot, gain).to(device=device, dtype=torch.float32)

    J_t = teacher_unembed.float() @ L_t          # [V, k]
    J_s = student_unembed.float() @ L_s          # [V, k]
    if teacher_row_ids is not None:
        J_t = J_t[torch.as_tensor(list(teacher_row_ids), device=device, dtype=torch.long)]
    if student_row_ids is not None:
        J_s = J_s[torch.as_tensor(list(student_row_ids), device=device, dtype=torch.long)]

    k = J_t.shape[-1]
    gram = J_s.T @ J_s
    scale = gram.diagonal().mean().clamp_min(1e-8)
    gram = gram + ridge * scale * torch.eye(k, device=device, dtype=torch.float32)
    rhs = J_s.T @ J_t
    return torch.linalg.solve(gram, rhs)          # [k, k]


@torch.no_grad()
def align_cartridge_unembedding(
    cartridge: Cartridge,
    teacher_profile: HostProfile,
    student_profile: HostProfile,
    teacher_model,
    student_model,
    ridge: float = 1e-4,
    gain: float = 1.0,
    slots: Optional[list[int]] = None,
    verbose: bool = False,
    teacher_row_ids: Optional[Sequence[int]] = None,
    student_row_ids: Optional[Sequence[int]] = None,
) -> Cartridge:
    """Composes a per-slot unembedding alignment map into ``up.weight`` (keys/down unchanged)."""
    teacher_u = get_unembedding_weight(teacher_model).detach()
    student_u = get_unembedding_weight(student_model).detach()
    if teacher_u.shape[0] != student_u.shape[0]:
        raise ValueError(
            f"Teacher/student vocab mismatch: {teacher_u.shape[0]} vs {student_u.shape[0]}. "
            "Unembedding alignment requires a shared tokenizer."
        )

    slot_ids = list(student_profile.slots.keys()) if slots is None else list(slots)
    for slot_id in slot_ids:
        teacher_slot = teacher_profile.slots[slot_id]
        student_slot = student_profile.slots[slot_id]
        M = _solve_alignment(teacher_u, student_u, teacher_slot, student_slot, ridge=ridge,
                             gain=gain, teacher_row_ids=teacher_row_ids,
                             student_row_ids=student_row_ids)

        module = cartridge.slot_mlps[str(slot_id)]
        up = module.up.weight.data
        module.up.weight.data = (M.to(device=up.device, dtype=up.dtype) @ up)
        if verbose:
            L_t = decode_linear_map(teacher_slot, gain).to(teacher_u.device, dtype=torch.float32)
            L_s = decode_linear_map(student_slot, gain).to(student_u.device, dtype=torch.float32)
            J_t = teacher_u.float() @ L_t
            J_s = student_u.float() @ L_s
            rel = float((J_s @ M - J_t).norm() / (J_t.norm() + 1e-8))
            print(f"  [unembed-align] slot {slot_id}: rel_residual={rel:.4f}")

    return cartridge