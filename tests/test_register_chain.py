"""Depth>2 register-chain (latent pipeline) mechanics.

The single bus register is handed off hop-by-hop: a writer at slot s1 publishes a register,
a reader at s2 consumes it, a writer at s3 overwrites it, a reader at s4 consumes the update.
These tests pin down the schedule and prove a reader actually sees the *hop-specific* value.
"""

from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

from onb.cartridge import Cartridge
from onb.host import ONBRuntime
from onb.subspaces import HostProfile, SlotBasis


class _IdentityLayer(nn.Module):
    def forward(self, hidden_states, *args, **kwargs):
        return hidden_states


class _Inner(nn.Module):
    def __init__(self, n_layers):
        super().__init__()
        self.layers = nn.ModuleList([_IdentityLayer() for _ in range(n_layers)])


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab=32, d_model=8, n_layers=5):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab, d_model)
        self.model = _Inner(n_layers)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, input_ids=None, **kwargs):
        h = self.tok_emb(input_ids)
        for layer in self.model.layers:
            h = layer(h)
        return SimpleNamespace(logits=self.lm_head(h))


def _runtime(n_slots=5, d_host=8, k_bus=4):
    torch.manual_seed(0)
    Q, _ = torch.linalg.qr(torch.randn(d_host, d_host))
    slots = {
        i: SlotBasis(
            layer_idx=i,
            Q_kernel=Q[:, :2],
            Q_bus=Q[:, 2:2 + k_bus],
            mu_bus=torch.zeros(k_bus),
            R_align=torch.eye(k_bus),
            sigma=1.0,
        )
        for i in range(n_slots)
    }
    profile = HostProfile(
        model_name="stub", d_model=d_host, num_layers=n_slots, k_kernel=2,
        k_bus=k_bus, slot_layers=list(range(n_slots)), slots=slots,
        reference_anchors={}, alignment_cos={},
    )
    return ONBRuntime(_TinyCausalLM(d_model=d_host, n_layers=n_slots), None, profile, device="cpu")


def _cart(mid, k_bus=4, n_slots=5, writer=False, reader=False, register_only=False):
    cart = Cartridge.create(mid, k_bus=k_bus, rank=2, n_slots=n_slots)
    cart.keys[0] = F.normalize(torch.randn(2, k_bus), dim=-1)
    if writer:
        cart.enable_register_writer()
    if reader:
        cart.enable_register_reader(register_only=register_only)
    return cart


def test_schedule_writes_and_reads_gate_by_slot():
    rt = _runtime()
    w1, w2 = _cart("org.test.w1", writer=True), _cart("org.test.w2", writer=True)
    rt.mount(w1)
    rt.mount(w2)
    rt.mode = "eval"
    rt.sim_threshold = -1.0
    rt.register_writers = [(1, "org.test.w1"), (3, "org.test.w2")]
    rt.register_read_from_slot = 2
    rt._active_gates = {
        "org.test.w1": torch.ones(1, 1),
        "org.test.w2": torch.ones(1, 1),
    }
    h_bus = torch.randn(1, 1, rt.profile.k_bus)

    rt.register = None
    rt._write_register_at(0, h_bus)
    assert rt.register is None and rt._register_for_slot(0) is None

    rt._write_register_at(1, h_bus)
    reg1 = F.normalize(w1.register_head(h_bus[:, -1, :]).float(), dim=-1)
    assert torch.allclose(rt.register, reg1, atol=1e-6)
    assert rt._register_for_slot(1) is None, "readers must wait until register_read_from_slot"
    assert torch.allclose(rt._register_for_slot(2), reg1, atol=1e-6)

    rt._write_register_at(3, h_bus)
    reg2 = F.normalize(w2.register_head(h_bus[:, -1, :]).float(), dim=-1)
    assert torch.allclose(rt.register, reg2, atol=1e-6)
    assert not torch.allclose(reg1, reg2, atol=1e-4)
    assert torch.allclose(rt._register_for_slot(2), reg2, atol=1e-6)
    assert torch.allclose(rt._register_for_slot(4), reg2, atol=1e-6)


def test_closed_scheduled_writer_clears_register():
    rt = _runtime()
    w1 = _cart("org.test.w1", writer=True)
    rt.mount(w1)
    rt.mode = "eval"
    rt.register_writers = [(1, "org.test.w1")]
    rt.register = torch.ones(1, rt.profile.k_bus)
    rt._active_gates = {"org.test.w1": torch.zeros(1, 1)}

    rt._write_register_at(1, torch.randn(1, 1, rt.profile.k_bus))
    assert rt.register is None


def test_three_stage_forward_reads_hop_specific_register():
    rt = _runtime(n_slots=5)
    w1 = _cart("org.test.w1", writer=True)
    w2 = _cart("org.test.w2", writer=True)
    rd = _cart("org.test.rd", reader=True, register_only=True)
    rt.mount(w1)
    rt.mount(w2)
    rt.mount(rd)

    rt.mode = "eval"
    rt.cascade_slot = None
    rt.sim_threshold = -1.0
    rt.register_writer_id = None
    rt.register_writers = [(1, "org.test.w1"), (3, "org.test.w2")]
    rt.register_read_from_slot = 2
    rt.lazy = False  # force every slot MLP call so the spies always fire

    seen = {}

    def _spy(slot):
        orig = rd.slot_mlps[str(slot)].forward

        def fn(h_bus, register=None):
            seen[slot] = None if register is None else register.detach().clone()
            return orig(h_bus, register=register)

        return fn

    for slot in (2, 4):
        rd.slot_mlps[str(slot)].forward = _spy(slot)

    ids = torch.tensor([[1, 2, 3]])
    h_last = rt.model.tok_emb(ids)[:, -1, :]
    rt.model(input_ids=ids)

    reg1 = F.normalize(w1.register_head(rt.encode_bus(h_last, 1)).float(), dim=-1)
    reg2 = F.normalize(w2.register_head(rt.encode_bus(h_last, 3)).float(), dim=-1)
    assert seen[2] is not None and seen[4] is not None
    assert torch.allclose(seen[2], reg1, atol=1e-5)
    assert torch.allclose(seen[4], reg2, atol=1e-5)
    assert not torch.allclose(seen[2], seen[4], atol=1e-4)


def test_stage_schedule_overrides_activation_per_slot():
    rt = _runtime(n_slots=4)
    a = _cart("org.test.a", n_slots=4)
    b = _cart("org.test.b", n_slots=4)
    rt.mount(a)
    rt.mount(b)
    rt.mode = "eval"
    rt.lazy = False
    rt.stage_schedule = [(0, ["org.test.a"]), (2, ["org.test.b"])]

    h = torch.randn(1, 3, rt.profile.d_model)
    rt._apply_slot(h, 0)
    assert set(rt._active_gates) == {"org.test.a"}
    rt._apply_slot(h, 1)
    assert set(rt._active_gates) == {"org.test.a"}
    rt._apply_slot(h, 2)
    assert set(rt._active_gates) == {"org.test.b"}
    rt._apply_slot(h, 3)
    assert set(rt._active_gates) == {"org.test.b"}


def test_stage_schedule_ignores_modules_not_mounted():
    rt = _runtime(n_slots=3)
    a = _cart("org.test.a", n_slots=3)
    rt.mount(a)
    rt.mode = "eval"
    rt.stage_schedule = [(0, ["org.test.a", "org.test.ghost"])]
    rt._apply_slot(torch.randn(1, 2, rt.profile.d_model), 0)
    assert set(rt._active_gates) == {"org.test.a"}
