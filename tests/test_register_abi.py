import torch

from onb.cartridge import Cartridge, load_nmod, save_nmod
from onb.protocol import CartridgeSlotMLP

from onb.register import (
    read_register,
    read_register_scores,
    register_agreement,
    write_register,
)


def _orthonormal(d, seed):
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(d, d, generator=g))
    return q


def test_write_register_normalizes_and_is_consistent():
    d = 8
    E = _orthonormal(d, 0)
    encode = lambda h: h @ E
    h = torch.randn(d)

    reg = write_register(h, encode)

    assert reg.shape == (d,)
    assert torch.allclose(reg.norm(), torch.tensor(1.0), atol=1e-5)
    assert torch.allclose(reg, torch.nn.functional.normalize(h @ E, dim=-1), atol=1e-6)


def test_reader_recovers_writer_token_same_host():
    d, n = 8, 10
    E = _orthonormal(d, 1)
    encode = lambda h: h @ E
    g = torch.Generator().manual_seed(2)
    vocab = torch.randn(n, d, generator=g)
    bank = torch.stack([write_register(vocab[i], encode) for i in range(n)], dim=0)

    for i in range(n):
        idx, score = read_register(bank[i], bank)
        assert idx == i
        assert score > 0.999
        assert register_agreement(bank[i], bank, target_index=i)

    scores = read_register_scores(bank[0], bank)
    assert scores.shape == (n,)
    assert torch.allclose(scores, bank @ bank[0], atol=1e-5)


def test_reader_degrades_when_writer_reader_bases_mismatch():
    d, n = 8, 10
    E_a, E_b = _orthonormal(d, 3), _orthonormal(d, 4)
    g = torch.Generator().manual_seed(5)
    vocab = torch.randn(n, d, generator=g)
    bank_a = torch.stack([write_register(vocab[i], lambda h: h @ E_a) for i in range(n)])
    bank_b = torch.stack([write_register(vocab[i], lambda h: h @ E_b) for i in range(n)])

    agree = sum(int(read_register(bank_a[i], bank_b)[0] == i) for i in range(n))
    assert agree < n  # random misaligned bases are not cross-host portable


def test_slot_mlp_register_port_zero_init_is_identity():
    mlp = CartridgeSlotMLP(k_bus=8, rank=4).enable_register_port()
    h = torch.randn(1, 3, 8)
    reg = torch.randn(1, 8)
    assert torch.allclose(mlp(h), mlp(h, register=reg), atol=1e-6)


def test_nmod_roundtrip_register_reader_and_writer(tmp_path):
    cart = Cartridge.create("org.test.reg", k_bus=8, rank=4, n_slots=2)
    cart.keys[0] = torch.nn.functional.normalize(torch.randn(3, 8), dim=-1)
    cart.enable_register_reader()
    cart.enable_register_writer()
    with torch.no_grad():
        for module in cart.slot_mlps.values():
            module.reg_down.weight.normal_()
        cart.register_head.weight.normal_()

    save_nmod(cart, str(tmp_path))
    loaded = load_nmod(str(tmp_path), device="cpu")

    assert loaded.manifest.get("register_reader") is True
    assert loaded.manifest.get("register_writer") is True
    assert loaded.register_head is not None
    for key, module in loaded.slot_mlps.items():
        assert module.reg_down is not None
        assert torch.allclose(module.reg_down.weight, cart.slot_mlps[key].reg_down.weight, atol=1e-6)
    assert torch.allclose(loaded.register_head.weight, cart.register_head.weight, atol=1e-6)


def test_register_only_port_ignores_hidden_state():
    mlp = CartridgeSlotMLP(k_bus=8, rank=4).enable_register_port(register_only=True)
    with torch.no_grad():
        mlp.reg_down.weight.normal_()
    reg = torch.randn(1, 8)
    h1 = torch.randn(1, 3, 8)
    h2 = torch.randn(1, 3, 8)
    out1 = mlp(h1, register=reg)
    out2 = mlp(h2, register=reg)
    assert out1.shape == (1, 3, 8)
    assert torch.allclose(out1, out2, atol=1e-6)
