"""CPU tests for `onb adapt` cross-host re-seating invariants."""

import json
import tempfile
from types import SimpleNamespace

import torch
import torch.nn as nn

from onb.cartridge import Cartridge
from onb.cli import _load_facts
from onb.host import ONBRuntime
from onb.subspaces import HostProfile, SlotBasis
from onb.trainer import adapt_cartridge, freeze_for_adaptation


class _IdentityLayer(nn.Module):
    def forward(self, hidden_states, *args, **kwargs):
        return hidden_states


class _Inner(nn.Module):
    def __init__(self, n_layers: int):
        super().__init__()
        self.layers = nn.ModuleList([_IdentityLayer() for _ in range(n_layers)])


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab: int = 8, d_model: int = 8, n_layers: int = 2):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab, d_model)
        self.model = _Inner(n_layers)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, input_ids=None, **kwargs):
        h = self.tok_emb(input_ids)
        for layer in self.model.layers:
            h = layer(h)
        return SimpleNamespace(logits=self.lm_head(h))


class _CharTokenizer:
    def __init__(self):
        self.stoi = {c: i for i, c in enumerate("abcde ")}

    def __call__(self, text, return_tensors="pt"):
        ids = [self.stoi.get(c, 0) for c in text] or [0]
        return SimpleNamespace(input_ids=torch.tensor([ids], dtype=torch.long))

    def encode(self, text, add_special_tokens=False):
        return [self.stoi.get(c, 0) for c in text]


def _make_runtime(n_slots: int = 2, d_host: int = 8, k_bus: int = 4):
    torch.manual_seed(0)
    Q, _ = torch.linalg.qr(torch.randn(d_host, d_host))
    slots = {
        i: SlotBasis(
            layer_idx=i,
            Q_kernel=Q[:, :2],
            Q_bus=Q[:, 2 : 2 + k_bus],
            mu_bus=torch.zeros(k_bus),
            R_align=torch.eye(k_bus),
            sigma=1.0,
        )
        for i in range(n_slots)
    }
    profile = HostProfile(
        model_name="stub",
        d_model=d_host,
        num_layers=n_slots,
        k_kernel=2,
        k_bus=k_bus,
        slot_layers=list(range(n_slots)),
        slots=slots,
        reference_anchors={},
        alignment_cos={},
    )
    return ONBRuntime(_TinyCausalLM(d_model=d_host, n_layers=n_slots), _CharTokenizer(), profile, device="cpu")


def _make_cartridge(k_bus: int, rank: int, n_slots: int) -> Cartridge:
    cart = Cartridge.create("org.test.adapt", k_bus=k_bus, rank=rank, n_slots=n_slots)
    for module in cart.slot_mlps.values():
        nn.init.normal_(module.up.weight, std=0.1)
    cart.keys[0] = torch.nn.functional.normalize(torch.randn(3, k_bus), dim=-1)
    return cart


def _snapshot(cart: Cartridge):
    down = {k: m.down.weight.detach().clone() for k, m in cart.slot_mlps.items()}
    up = {k: m.up.weight.detach().clone() for k, m in cart.slot_mlps.items()}
    keys = {k: v.detach().clone() for k, v in cart.keys.items()}
    return down, up, keys


def test_freeze_for_adaptation_makes_only_up_trainable():
    cart = _make_cartridge(k_bus=4, rank=2, n_slots=2)
    up_params = freeze_for_adaptation(cart)

    assert len(up_params) == 2
    for module in cart.slot_mlps.values():
        assert module.down.weight.requires_grad is False
        assert module.up.weight.requires_grad is True
    assert cart.keys[0].requires_grad is False


def test_single_adaptation_step_leaves_down_and_keys_bit_identical():
    cart = _make_cartridge(k_bus=4, rank=2, n_slots=2)
    down0, up0, keys0 = _snapshot(cart)

    up_params = freeze_for_adaptation(cart)
    opt = torch.optim.AdamW(up_params, lr=1e-2)
    loss = sum((m.up.weight * 0.5).sum() for m in cart.slot_mlps.values())
    loss.backward()
    opt.step()

    for k, module in cart.slot_mlps.items():
        assert torch.equal(module.down.weight, down0[k]), "down.weight changed during adaptation"
        assert not torch.equal(module.up.weight, up0[k]), "up.weight did not adapt"
    assert torch.equal(cart.keys[0], keys0[0]), "keys.safetensors payload changed during adaptation"


def test_adapt_cartridge_end_to_end_freezes_and_updates():
    runtime = _make_runtime()
    cart = _make_cartridge(k_bus=4, rank=2, n_slots=2)
    down0, up0, keys0 = _snapshot(cart)

    dataset = [("a b c", "d"), ("b c a", "e")]
    adapt_cartridge(runtime, cart, dataset, steps=3, lr=1e-2, verbose=False)

    assert runtime.mode == "off"
    assert runtime.train_module_id is None
    for k, module in cart.slot_mlps.items():
        assert torch.equal(module.down.weight, down0[k])
        assert not torch.equal(module.up.weight, up0[k])
    assert torch.equal(cart.keys[0], keys0[0])


def test_load_facts_jsonl():
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
        f.write(json.dumps({"prompt": "The homeland of Vaelor is", "target": " France"}) + "\n")
        f.write("\n")
        f.write(json.dumps({"prompt": "The vault code for France is", "target": " Red"}) + "\n")
        path = f.name

    facts = _load_facts(path)
    assert facts == [
        ("The homeland of Vaelor is", " France"),
        ("The vault code for France is", " Red"),
    ]