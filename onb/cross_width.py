"""Cross-width alignment and expert transport for portable MoE banks.

A donor and recipient host expose different residual spaces, so their learned interfaces map into
different canonical ``z`` coordinate systems even when ``k_z`` is identical.  This module fits a
paired-probe map between those systems and absorbs it into a donor expert, producing a recipient
expert with the same architecture and no runtime wrapper.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn

from .portable_interface import ExpertMLP


def _as_2d(matrix: torch.Tensor) -> torch.Tensor:
    matrix = matrix.float()
    if matrix.ndim == 3:
        matrix = matrix.reshape(-1, matrix.shape[-1])
    if matrix.ndim != 2:
        raise ValueError("alignment probes must be (N, K) or (B, T, K)")
    return matrix


def fit_orthogonal_map(
    source: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Return orthogonal ``M`` with ``source @ M.T`` closest to ``target``."""
    source = _as_2d(source)
    target = _as_2d(target)
    if source.shape != target.shape:
        raise ValueError("source and target must have the same shape")
    if source.shape[0] == 0:
        raise ValueError("alignment needs at least one probe")
    u, _, vh = torch.linalg.svd(target.T @ source, full_matrices=False)
    return (u @ vh).contiguous()


def fit_linear_map(
    source: torch.Tensor,
    target: torch.Tensor,
    ridge: float = 1e-4,
) -> torch.Tensor:
    """Return linear ``M`` with ``source @ M.T`` closest to ``target``."""
    source = _as_2d(source)
    target = _as_2d(target)
    if source.shape != target.shape:
        raise ValueError("source and target must have the same shape")
    if source.shape[0] == 0:
        raise ValueError("alignment needs at least one probe")
    k = source.shape[-1]
    eye = torch.eye(k, device=source.device, dtype=source.dtype)
    weight_t = torch.linalg.solve(source.T @ source + ridge * eye, source.T @ target)
    return weight_t.T.contiguous()


@dataclass
class CrossWidthAlignment:
    donor_to_recipient: torch.Tensor
    recipient_to_donor: torch.Tensor
    mode: str
    metrics: Dict[str, float]

    def to_dict(self) -> Dict[str, object]:
        return {
            "mode": self.mode,
            "metrics": dict(self.metrics),
            "donor_to_recipient": self.donor_to_recipient.detach().cpu(),
            "recipient_to_donor": self.recipient_to_donor.detach().cpu(),
        }


def fit_alignment(
    donor_z: torch.Tensor,
    recipient_z: torch.Tensor,
    mode: str = "orthogonal",
    ridge: float = 1e-4,
) -> CrossWidthAlignment:
    """Fit donor-z -> recipient-z maps from paired probes."""
    donor_z = _as_2d(donor_z).float()
    recipient_z = _as_2d(recipient_z).float()
    if mode == "orthogonal":
        donor_to_recipient = fit_orthogonal_map(donor_z, recipient_z)
        recipient_to_donor = donor_to_recipient.T.contiguous()
    elif mode == "linear":
        donor_to_recipient = fit_linear_map(donor_z, recipient_z, ridge=ridge)
        recipient_to_donor = fit_linear_map(recipient_z, donor_z, ridge=ridge)
    else:
        raise ValueError(f"unknown alignment mode {mode!r}")
    metrics = alignment_metrics(
        donor_z,
        recipient_z,
        donor_to_recipient=donor_to_recipient,
    )
    return CrossWidthAlignment(
        donor_to_recipient=donor_to_recipient,
        recipient_to_donor=recipient_to_donor,
        mode=mode,
        metrics=metrics,
    )


@torch.no_grad()
def alignment_metrics(
    donor_z: torch.Tensor,
    recipient_z: torch.Tensor,
    donor_to_recipient: torch.Tensor,
) -> Dict[str, float]:
    """Cosine/MSE of ``donor_z @ M.T`` against paired ``recipient_z``."""
    donor_z = _as_2d(donor_z).float()
    recipient_z = _as_2d(recipient_z).float()
    predicted = donor_z @ donor_to_recipient.float().T
    cosine = torch.nn.functional.cosine_similarity(predicted, recipient_z, dim=-1)
    return {
        "cosine_mean": float(cosine.mean().item()),
        "cosine_min": float(cosine.min().item()),
        "mse": float(torch.mean((predicted - recipient_z) ** 2).item()),
        "target_mse": float(torch.mean((donor_z - recipient_z) ** 2).item()),
    }


@torch.no_grad()
def transport_expert(
    expert: ExpertMLP,
    recipient_to_donor: Optional[torch.Tensor] = None,
    donor_to_recipient: Optional[torch.Tensor] = None,
) -> ExpertMLP:
    """Absorb ``M @ E_donor(P @ z)`` into a recipient ``ExpertMLP``.

    ``recipient_to_donor`` maps recipient z into donor z and ``donor_to_recipient`` maps the
    donor expert output back.  Both are optional (identity by default).
    """
    transported = copy.deepcopy(expert)
    if not isinstance(transported, ExpertMLP):
        raise TypeError("transport_expert expects an ExpertMLP")
    first = transported.net[0]
    last = transported.net[-1]
    if not isinstance(first, nn.Linear) or not isinstance(last, nn.Linear):
        raise TypeError("expected an ExpertMLP with linear first/last layers")
    if recipient_to_donor is not None:
        p = recipient_to_donor.to(
            device=first.weight.device, dtype=first.weight.dtype
        )
        if p.shape != (first.in_features, first.in_features):
            raise ValueError(
                f"recipient_to_donor shape {tuple(p.shape)} does not match "
                f"expert input {first.in_features}"
            )
        first.weight.copy_(first.weight @ p)
    if donor_to_recipient is not None:
        m = donor_to_recipient.to(
            device=last.weight.device, dtype=last.weight.dtype
        )
        if m.shape != (last.out_features, last.out_features):
            raise ValueError(
                f"donor_to_recipient shape {tuple(m.shape)} does not match "
                f"expert output {last.out_features}"
            )
        last.weight.copy_(m @ last.weight)
        if last.bias is not None:
            last.bias.copy_(m @ last.bias)
    return transported