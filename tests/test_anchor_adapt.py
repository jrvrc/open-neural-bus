"""CPU tests for data-free (anchor-only) cross-host re-seating."""

from types import SimpleNamespace

import torch
import torch.nn as nn

from onb.cartridge import Cartridge
from onb.host import ONBRuntime
from onb.subspaces import HostProfile, SlotBasis
from onb.trainer import adapt_cartridge_anchor_only, collect_anchor_teacher_deltas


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


class _Batch(dict):
    def to(self, device):
        return self

    def __getattr__(self, name):
        return self[name]


class _CharTokenizer:
    def __init__(self):
        self.stoi = {c: i for i, c in enumerate("abcde ")}

    def __call__(self, text, return_tensors="pt"):
        ids = [self.stoi.get(c, 0) for c in text] or [0]
        return _Batch(input_ids=torch.tensor([ids], dtype=torch.long))

    def encode(self, text, add_special_tokens=False):
        return [self.stoi.get(c, 0) for c in text]

    def get_vocab(self):
        return dict(self.stoi)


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


def _make_cartridge(k_bus: int = 4, rank: int = 2, n_slots: int = 2) -> Cartridge:
    torch.manual_seed(1)
    cart = Cartridge.create("org.test.anchor", k_bus=k_bus, rank=rank, n_slots=n_slots)
    for module in cart.slot_mlps.values():
        nn.init.normal_(module.up.weight, std=0.3)
    cart.keys[0] = torch.nn.functional.normalize(torch.randn(3, k_bus), dim=-1)
    return cart


def _snapshot(cart: Cartridge):
    down = {k: m.down.weight.detach().clone() for k, m in cart.slot_mlps.items()}
    up = {k: m.up.weight.detach().clone() for k, m in cart.slot_mlps.items()}
    keys = {k: v.detach().clone() for k, v in cart.keys.items()}
    return down, up, keys


def test_collect_anchor_teacher_deltas_shape_and_restore():
    runtime = _make_runtime()
    cart = _make_cartridge()
    runtime.mount(cart)

    probes, deltas = collect_anchor_teacher_deltas(runtime, ["a b c", "c d e"], max_probes=8)

    assert probes == ["a b c", "c d e"]
    assert deltas.shape == (2, 8)
    assert deltas.abs().sum() > 0, "non-zero cartridge should produce a non-zero teacher delta"
    assert runtime.mode == "off"
    assert runtime.train_module_id is None


def test_anchor_only_adapt_freezes_keys_and_down_and_updates_up():
    runtime = _make_runtime()
    cart = _make_cartridge()
    down0, up0, keys0 = _snapshot(cart)

    teacher_deltas = torch.randn(3, 8) * 0.1
    adapt_cartridge_anchor_only(
        runtime, cart, ["a b", "c d", "e a"], teacher_deltas,
        steps=3, lr=1e-2, batch_size=2, verbose=False,
    )

    assert runtime.mode == "off"
    assert runtime.train_module_id is None
    for k, module in cart.slot_mlps.items():
        assert torch.equal(module.down.weight, down0[k]), "down.weight changed during anchor-only adapt"
        assert not torch.equal(module.up.weight, up0[k]), "up.weight did not adapt"
    assert torch.equal(cart.keys[0], keys0[0]), "keys changed during anchor-only adapt"


def test_anchor_only_adapt_rejects_vocab_mismatch():
    runtime = _make_runtime()
    cart = _make_cartridge()
    try:
        adapt_cartridge_anchor_only(
            runtime, cart, ["a b"], torch.randn(1, 16),
            steps=1, lr=1e-2, batch_size=1, verbose=False,
        )
    except ValueError as exc:
        assert "vocab mismatch" in str(exc)
    else:
        raise AssertionError("Expected ValueError on teacher/student vocab mismatch")

def test_anchor_only_adapt_supports_cosine_and_rejects_unknown_loss():
    runtime = _make_runtime()
    cart = _make_cartridge()
    down0, up0, keys0 = _snapshot(cart)
    adapt_cartridge_anchor_only(
        runtime, cart, ["a b", "c d"], torch.randn(2, 8), steps=2, lr=1e-2,
        batch_size=2, loss_type="cosine", verbose=False,
    )
    for k, module in cart.slot_mlps.items():
        assert torch.equal(module.down.weight, down0[k])
        assert not torch.equal(module.up.weight, up0[k])
    assert torch.equal(cart.keys[0], keys0[0])

    try:
        adapt_cartridge_anchor_only(
            runtime, cart, ["a b"], torch.randn(1, 8), steps=1, loss_type="nope", verbose=False,
        )
    except ValueError as exc:
        assert "loss_type" in str(exc)
    else:
        raise AssertionError("Expected ValueError for unknown loss_type")


def test_collect_prompt_teacher_targets_returns_labels_and_restores_mode():
    from onb.trainer import collect_prompt_teacher_targets

    runtime = _make_runtime()
    cart = _make_cartridge()
    runtime.mount(cart)

    targets = collect_prompt_teacher_targets(runtime, ["a b", "c d", "e a"])

    assert len(targets) == 3
    assert all(isinstance(t, int) and 0 <= t < 8 for t in targets)
    assert runtime.mode == "off"
    assert runtime.train_module_id is None


def test_prompt_only_adapt_freezes_keys_down_and_updates_up():
    from onb.trainer import adapt_cartridge_prompt_only

    runtime = _make_runtime()
    cart = _make_cartridge()
    down0, up0, keys0 = _snapshot(cart)

    adapt_cartridge_prompt_only(
        runtime, cart, ["a b", "c d"], [0, 1], steps=2, lr=1e-2, verbose=False,
    )

    assert runtime.mode == "off"
    assert runtime.train_module_id is None
    for k, module in cart.slot_mlps.items():
        assert torch.equal(module.down.weight, down0[k])
        assert not torch.equal(module.up.weight, up0[k])
    assert torch.equal(cart.keys[0], keys0[0])
