from types import SimpleNamespace

import torch
import torch.nn as nn

from onb.cartridge import Cartridge
from onb.host import ONBRuntime
from onb.subspaces import HostProfile, SlotBasis
from onb.write_bus import WriteBasis, build_write_basis, solve_write_pullback


class _IdentityLayer(nn.Module):
    def forward(self, hidden_states, *args, **kwargs):
        return hidden_states


class _Inner(nn.Module):
    def __init__(self, n_layers: int, d_model: int):
        super().__init__()
        self.layers = nn.ModuleList([_IdentityLayer() for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)


class _TinyLM(nn.Module):
    def __init__(self, vocab=16, d_model=8, n_layers=2):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab, d_model)
        self.model = _Inner(n_layers, d_model)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, input_ids=None, **kwargs):
        h = self.tok_emb(input_ids)
        for layer in self.model.layers:
            h = layer(h)
        return SimpleNamespace(logits=self.lm_head(self.model.norm(h)))


class _CharTok:
    def __init__(self):
        self.stoi = {c: i for i, c in enumerate("abcdefghijklmnop")}
        self.pad_token = None
        self.eos_token = " "

    def __call__(self, text, return_tensors="pt", **kwargs):
        ids = [self.stoi.get(c, 0) for c in text] or [0]
        return SimpleNamespace(input_ids=torch.tensor([ids], dtype=torch.long))

    def to(self, device):
        return self


def _runtime(k_bus=4):
    torch.manual_seed(0)
    d_model = 8
    Q, _ = torch.linalg.qr(torch.randn(d_model, d_model))
    slots = {
        i: SlotBasis(i, Q[:, :2], Q[:, 2:2 + k_bus], torch.zeros(k_bus),
                     torch.eye(k_bus), 1.0)
        for i in range(2)
    }
    profile = HostProfile("stub", d_model, 2, 2, k_bus, [0, 1], slots, {}, {})
    basis = WriteBasis(S=Q[:, 2:2 + k_bus], Q_kernel=Q[:, :2],
                       anchor_ids=torch.arange(4))
    return ONBRuntime(_TinyLM(d_model=d_model), _CharTok(), profile, device="cpu",
                      write_mode="pre_lm_head", write_basis=basis,
                      sim_threshold=-1.0)


def _cart(k_bus=4, n_slots=2):
    cart = Cartridge.create("org.test.split", k_bus=k_bus, rank=2, n_slots=n_slots)
    with torch.no_grad():
        for module in cart.slot_mlps.values():
            module.up.weight.normal_(std=0.5)
    cart.keys[0] = torch.nn.functional.normalize(torch.randn(k_bus), dim=-1)
    return cart


def test_split_write_skips_exactly_when_gate_closed():
    rt = _runtime()
    cart = _cart()
    ids = torch.tensor([[1, 2, 3]])
    rt.mode = "off"
    with torch.no_grad():
        base = rt.model(input_ids=ids).logits
    rt.mount(cart)
    rt.sim_threshold = 2.0
    rt.mode = "eval"
    logits = rt.model(input_ids=ids).logits
    assert torch.equal(logits, base)


def test_split_write_changes_only_last_token():
    rt = _runtime()
    cart = _cart()
    rt.mount(cart)
    rt.mode = "eval"
    ids = torch.tensor([[1, 2, 3]])
    logits = rt.model(input_ids=ids).logits
    with torch.no_grad():
        rt.mode = "off"
        base = rt.model(input_ids=ids).logits
    assert torch.allclose(logits[:, :-1], base[:, :-1])
    assert not torch.allclose(logits[:, -1], base[:, -1])


def test_build_basis_and_pullback_shapes():
    torch.manual_seed(0)
    model = _TinyLM()
    tok = _CharTok()
    basis = build_write_basis(model, tok, anchor_ids=range(16), k_bus=4, k_kernel=2)
    assert basis.S.shape == (8, 4)
    assert basis.Q_kernel.shape == (8, 2)
    assert torch.allclose(basis.S.T @ basis.S, torch.eye(4), atol=1e-5)
    a = basis
    b = WriteBasis(S=torch.linalg.qr(torch.randn(8, 4))[0],
                   Q_kernel=torch.linalg.qr(torch.randn(8, 2))[0],
                   anchor_ids=torch.arange(16))
    wa = torch.randn(16, 8)
    wb = torch.randn(16, 8)
    out = solve_write_pullback(a, b, wa, wb, range(16), range(16))
    assert out["T"].shape == (4, 4)
    assert out["held_residual"] < 10.0
