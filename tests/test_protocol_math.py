"""Fast CPU unit tests validating all ONB-0.1 mathematical invariants."""

import tempfile
import torch

from onb.cartridge import Cartridge, load_nmod, save_nmod
from onb.protocol import competitive_route, decorrelate_deltas, spherical_cap
from onb.subspaces import procrustes_align, resolve_slot_layers


def test_simultaneous_kernel_and_radial_orthogonality():
    torch.manual_seed(0)
    d, k_kernel = 64, 16
    Q, _ = torch.linalg.qr(torch.randn(d, d))
    Q_kernel = Q[:, :k_kernel]
    h = torch.randn(2, 5, d) * 10.0
    delta_raw = torch.randn(2, 5, d) * 20.0

    eps = 0.25
    delta_safe = spherical_cap(delta_raw, h, Q_kernel, eps=eps)

    kernel_leak = (delta_safe @ Q_kernel).abs().max().item()
    assert kernel_leak < 1e-5, f"Leaked into S_kernel: {kernel_leak}"

    radial_leak = (delta_safe * h).sum(dim=-1).abs().max().item()
    assert radial_leak < 1e-4, f"Radial component non-zero: {radial_leak}"

    ratio = (delta_safe.norm(dim=-1) / h.norm(dim=-1)).max().item()
    assert ratio <= eps + 1e-5, f"Exceeded eps bound: {ratio}"


def test_procrustes_exact_recovery():
    torch.manual_seed(1)
    m, k = 256, 64
    Z_ref = torch.randn(m, k)
    R_true, _ = torch.linalg.qr(torch.randn(k, k))
    A_rot = Z_ref @ R_true.T

    R_est = procrustes_align(A_rot[:180], Z_ref[:180])
    err = (A_rot[180:] @ R_est - Z_ref[180:]).abs().max().item()
    assert err < 1e-4, f"Procrustes failed held-out recovery: {err}"


def test_n_way_decorrelation_removes_duplicate_direction():
    torch.manual_seed(2)
    d = 32
    v = torch.randn(1, 1, d)
    deltas = [v, v.clone(), v.clone()]
    gates = [
        torch.tensor([[[0.9]]]),
        torch.tensor([[[0.5]]]),
        torch.tensor([[[0.2]]]),
    ]
    out = decorrelate_deltas(deltas, gates, lam=1.0)
    assert torch.allclose(out, 0.9 * v, atol=1e-5)


def test_competitive_routing_and_nmod_roundtrip():
    torch.manual_seed(3)
    k_bus = 32
    kA = torch.nn.functional.normalize(torch.randn(4, k_bus), dim=-1)
    kB = torch.nn.functional.normalize(torch.randn(4, k_bus), dim=-1)
    query = kA[0:1].unsqueeze(0)

    gates, _ = competitive_route(query, {"A": kA, "B": kB}, sim_threshold=0.55)
    assert gates["A"].item() > 0.95
    assert gates["B"].item() < 0.05

    cart = Cartridge.create("org.test.demo", k_bus=k_bus, rank=8, n_slots=4)
    cart.keys[0] = kA
    with tempfile.TemporaryDirectory() as tmp:
        save_nmod(cart, tmp)
        loaded = load_nmod(tmp)
        assert loaded.module_id == "org.test.demo"
        assert torch.allclose(loaded.keys[0], kA)
        assert torch.allclose(loaded.slot_mlps["0"].down.weight, cart.slot_mlps["0"].down.weight)


def test_winner_take_all_suppresses_close_cartridge():
    q = torch.tensor([[[1.0, 0.0, 0.0]]])
    kA = torch.tensor([[1.0, 0.0, 0.0]])
    kB = torch.tensor([[0.9, 0.435889894, 0.0]])
    base, _ = competitive_route(q, {"A": kA, "B": kB}, sim_threshold=0.5)
    assert base["A"].item() > 0.0 and base["B"].item() > 0.0

    wta, _ = competitive_route(q, {"A": kA, "B": kB}, sim_threshold=0.5, winner_take_all=True)
    assert wta["A"].item() == 1.0, "WTA winner must fire at full strength (not a softmax share)"
    assert wta["B"].item() == 0.0

    single, _ = competitive_route(q, {"A": kA}, sim_threshold=0.5, winner_take_all=True)
    assert single["A"].item() > 0.0


def test_resolve_slot_layers_scaling():
    assert len(resolve_slot_layers(24, n_slots=6)) == 6
    assert len(resolve_slot_layers(28, n_slots=6)) == 6
