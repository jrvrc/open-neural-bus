import pytest
import torch

from onb.cross_width import (
    alignment_metrics,
    fit_alignment,
    fit_linear_map,
    fit_orthogonal_map,
    transport_expert,
)
from onb.portable_interface import ExpertMLP


def _rotation(k: int, seed: int = 0) -> torch.Tensor:
    torch.manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(k, k))
    return q


def test_orthogonal_alignment_recovers_rotation():
    k, n = 8, 64
    rotation = _rotation(k)
    donor = torch.nn.functional.normalize(torch.randn(n, k), dim=-1)
    recipient = donor @ rotation.T
    fitted = fit_orthogonal_map(donor, recipient)
    assert torch.allclose(recipient, donor @ fitted.T, atol=1e-5)
    assert torch.allclose(fitted, rotation, atol=1e-5)
    metrics = alignment_metrics(donor, recipient, fitted)
    assert metrics["cosine_mean"] > 0.9999
    assert metrics["mse"] < 1e-8


def test_linear_alignment_recovers_invertible_map():
    k, n = 6, 40
    torch.manual_seed(3)
    weight = torch.randn(k, k) + 3.0 * torch.eye(k)
    donor = torch.randn(n, k)
    recipient = donor @ weight.T
    fitted = fit_linear_map(donor, recipient, ridge=1e-9)
    assert torch.allclose(fitted, weight, atol=1e-5)


def test_fit_alignment_exposes_both_directions():
    k, n = 8, 32
    rotation = _rotation(k, seed=4)
    donor = torch.nn.functional.normalize(torch.randn(n, k), dim=-1)
    recipient = donor @ rotation.T
    alignment = fit_alignment(donor, recipient, mode="orthogonal")
    assert torch.allclose(alignment.donor_to_recipient, rotation, atol=1e-5)
    assert torch.allclose(alignment.recipient_to_donor, rotation.T, atol=1e-5)
    assert alignment.metrics["cosine_mean"] > 0.9999
    assert alignment.mode == "orthogonal"


def test_transport_expert_matches_rotated_expert():
    k = 8
    rotation = _rotation(k, seed=5)
    torch.manual_seed(6)
    expert = ExpertMLP(k, hidden=16)
    z_donor = torch.randn(7, k)
    z_recipient = z_donor @ rotation.T
    transported = transport_expert(
        expert,
        recipient_to_donor=rotation.T,
        donor_to_recipient=rotation,
    )
    expected = expert(z_donor) @ rotation.T
    assert torch.allclose(transported(z_recipient), expected, atol=1e-5)


def test_transport_expert_identity_returns_copy():
    torch.manual_seed(7)
    expert = ExpertMLP(8, hidden=16)
    copied = transport_expert(expert)
    z = torch.randn(4, 8)
    assert torch.allclose(copied(z), expert(z), atol=1e-6)
    assert copied is not expert


def test_alignment_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        fit_orthogonal_map(torch.randn(4, 8), torch.randn(4, 7))
    with pytest.raises(ValueError):
        fit_alignment(torch.randn(4, 8), torch.randn(4, 8), mode="bogus")