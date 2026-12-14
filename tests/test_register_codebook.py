"""Register-indexed codebook: capacity, differentiability, ABI integration, persistence."""

import torch
import torch.nn.functional as F

from onb.cartridge import Cartridge, load_nmod, save_nmod
from onb.codebook import RegisterCodebook
from onb.protocol import CartridgeSlotMLP


def test_codebook_capacity_exceeds_linear_rank():
    torch.manual_seed(0)
    k, d, m = 16, 8, 1000
    keys = F.normalize(torch.randn(m, k), dim=-1)
    values = torch.randn(m, d)

    cb = RegisterCodebook(k, d, size=m, temperature=1e3)
    with torch.no_grad():
        cb.keys.copy_(keys)
        cb.values.copy_(values)

    out = cb(keys)
    assert out.shape == (m, d)
    cb_err = (out - values).abs().max().item()
    assert cb_err < 1e-4
    assert int((cb.read(keys) == torch.arange(m)).float().mean()) == 1

    # A linear port is rank-limited to min(k, d) = 16 independent directions, so it cannot
    # represent 1000 arbitrary value vectors. Compare mean squared residuals.
    sol = torch.linalg.lstsq(keys, values).solution
    lin_pred = keys @ sol
    lin_resid = ((lin_pred - values) ** 2).mean().item()
    cb_resid = ((out - values) ** 2).mean().item()
    assert lin_resid > 1e-2
    assert cb_resid < 1e-8
    assert lin_resid > 1e3 * cb_resid


def test_codebook_gradients_flow_to_keys_and_values():
    torch.manual_seed(1)
    cb = RegisterCodebook(8, 4, size=32, temperature=4.0)
    with torch.no_grad():
        cb.values.normal_()  # keys receive no gradient while values are all-zero
    reg = F.normalize(torch.randn(3, 8), dim=-1)
    cb(reg).sum().backward()
    assert cb.keys.grad is not None and cb.keys.grad.abs().sum() > 0
    assert cb.values.grad is not None and cb.values.grad.abs().sum() > 0


def test_slot_mlp_codebook_register_only_ignores_hidden_state():
    mlp = CartridgeSlotMLP(k_bus=8, rank=4).enable_register_port(
        register_only=True, codebook_size=32
    )
    assert mlp.codebook is not None and mlp.reg_down is None
    with torch.no_grad():
        mlp.codebook.values.normal_()
    reg = torch.randn(1, 8)
    h1 = torch.randn(1, 3, 8)
    h2 = torch.randn(1, 3, 8)
    out1 = mlp(h1, register=reg)
    out2 = mlp(h2, register=reg)
    assert out1.shape == (1, 3, 8)
    assert torch.allclose(out1, out2, atol=1e-6)


def test_slot_mlp_codebook_additive_path_matches_manual():
    mlp = CartridgeSlotMLP(k_bus=8, rank=4).enable_register_port(codebook_size=32)
    assert mlp.codebook is not None and mlp.reg_down is None
    with torch.no_grad():
        mlp.down.weight.normal_()
        mlp.up.weight.normal_()
        mlp.codebook.keys.normal_()
        mlp.codebook.values.normal_()
    h = torch.randn(1, 3, 8)
    reg = torch.randn(1, 8)
    r = mlp.codebook(reg).unsqueeze(-2)
    manual = mlp.up(F.silu(mlp.down(h) + r))
    assert torch.allclose(mlp(h, register=reg), manual, atol=1e-6)


def test_codebook_handles_batched_register_3d():
    cb = RegisterCodebook(8, 4, size=16)
    reg = F.normalize(torch.randn(2, 5, 8), dim=-1)
    out = cb(reg)
    assert out.shape == (2, 5, 4)


def test_nmod_roundtrip_codebook(tmp_path):
    cart = Cartridge.create("org.test.cb", k_bus=8, rank=4, n_slots=2)
    cart.keys[0] = F.normalize(torch.randn(3, 8), dim=-1)
    cart.enable_register_reader(codebook_size=64, codebook_temperature=8.0)
    with torch.no_grad():
        for module in cart.slot_mlps.values():
            module.codebook.keys.normal_()
            module.codebook.values.normal_()

    save_nmod(cart, str(tmp_path))
    loaded = load_nmod(str(tmp_path), device="cpu")

    assert loaded.manifest.get("register_codebook") == 64
    assert loaded.manifest.get("register_codebook_temperature") == 8.0
    for key, module in loaded.slot_mlps.items():
        assert module.codebook is not None
        assert module.reg_down is None
        assert module.codebook.size == 64
        assert module.codebook.temperature == 8.0
        assert torch.allclose(
            module.codebook.keys, cart.slot_mlps[key].codebook.keys, atol=1e-6
        )
        assert torch.allclose(
            module.codebook.values, cart.slot_mlps[key].codebook.values, atol=1e-6
        )
