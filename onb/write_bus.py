"""Split read/write bus: S_read at a mid layer, S_write immediately before ``lm_head``.

The write basis is a host-local orthonormal ``d_model x k_bus`` frame built from the public
unembedding rows of shared anchors, with the late-layer neutral kernel removed.  A closed-form
pullback maps teacher S_write deltas to a student S_write frame in shared-token logit space.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import torch

from .align import get_unembedding_weight
from .anchors import CALIBRATION_TEXTS
from .arch import get_final_norm


@dataclass
class WriteBasis:
    S: torch.Tensor
    Q_kernel: torch.Tensor
    anchor_ids: torch.Tensor
    sigma: float = 1.0

    def to(self, device) -> "WriteBasis":
        self.S = self.S.to(device)
        self.Q_kernel = self.Q_kernel.to(device)
        self.anchor_ids = self.anchor_ids.to(device)
        return self


@torch.no_grad()
def build_write_basis(
    model,
    tokenizer,
    anchor_ids: Optional[Sequence[int]] = None,
    k_bus: int = 256,
    k_kernel: int = 48,
    texts: Optional[Sequence[str]] = None,
    device: str | torch.device = "cpu",
) -> WriteBasis:
    """Build a late S_write frame from neutral final-norm activations and W_U anchor rows."""
    norm = get_final_norm(model)
    if norm is None:
        raise AttributeError("Could not locate the final norm / pre-lm_head module.")
    texts = list(texts or CALIBRATION_TEXTS)
    was_training = model.training
    model.eval()
    buf = []

    def hook(mod, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        buf.append(h.detach().reshape(-1, h.shape[-1]).float().cpu())

    handle = norm.register_forward_hook(hook)
    try:
        for text in texts:
            enc = tokenizer(text, return_tensors="pt")
            ids = enc.input_ids.to(device) if hasattr(enc, "input_ids") else enc["input_ids"].to(device)
            model(input_ids=ids)
    finally:
        handle.remove()
        if was_training:
            model.train()

    H = torch.cat(buf, dim=0)
    d_model = H.shape[-1]
    _, _, vh = torch.linalg.svd(H, full_matrices=False)
    qk = vh[: min(int(k_kernel), vh.shape[0])].T.contiguous()

    W_U = get_unembedding_weight(model).detach().float().cpu()
    if anchor_ids is None:
        step = max(1, W_U.shape[0] // 1200)
        anchor_ids = torch.arange(0, W_U.shape[0], step)[:1200]
    ids = torch.as_tensor(list(anchor_ids), dtype=torch.long)
    X = W_U.index_select(0, ids)
    X = X - (X @ qk) @ qk.T
    _, _, vh_w = torch.linalg.svd(X, full_matrices=False)
    S = vh_w[: min(int(k_bus), vh_w.shape[0])].T.contiguous()
    return WriteBasis(S=S, Q_kernel=qk, anchor_ids=ids, sigma=1.0).to(device)


@torch.no_grad()
def solve_write_pullback(
    write_a: WriteBasis,
    write_b: WriteBasis,
    unembed_a: torch.Tensor,
    unembed_b: torch.Tensor,
    a_ids: Sequence[int],
    b_ids: Sequence[int],
    ridge: float = 1e-4,
) -> Dict[str, object]:
    """Solve ``W_U_A[ids] S_A ~= W_U_B[ids] S_B T`` and return ``T`` + held residual."""
    a_ids = torch.as_tensor(list(a_ids), dtype=torch.long)
    b_ids = torch.as_tensor(list(b_ids), dtype=torch.long)
    S_a = write_a.S.float().cpu()
    S_b = write_b.S.float().cpu()
    J_a = unembed_a.float().cpu().index_select(0, a_ids) @ S_a
    J_b = unembed_b.float().cpu().index_select(0, b_ids) @ S_b
    gram = J_b.T @ J_b
    gram = gram + float(ridge) * gram.diagonal().mean().clamp_min(1e-8) * torch.eye(
        gram.shape[0], dtype=gram.dtype)
    T = torch.linalg.solve(gram, J_b.T @ J_a)
    n = J_a.shape[0]
    n_train = max(1, int(0.8 * n))
    def rel(lo, hi):
        num = (J_b[lo:hi] @ T - J_a[lo:hi]).norm()
        return float((num / (J_a[lo:hi].norm() + 1e-8)).item())
    return {"T": T, "train_residual": rel(0, n_train), "held_residual": rel(n_train, n)}


@torch.no_grad()
def apply_pullback(cartridge, T: torch.Tensor, slots: Optional[Sequence[int]] = None) -> None:
    """Compose a student S_write pullback into each slot's ``up.weight``."""
    slot_ids = list(cartridge.slot_mlps.keys()) if slots is None else [str(s) for s in slots]
    for s in slot_ids:
        module = cartridge.slot_mlps[s]
        up = module.up.weight.data
        module.up.weight.data = T.to(up.device, up.dtype) @ up
