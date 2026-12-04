"""CPU tests for template-debiased keys and per-cartridge adaptive thresholds."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from onb.cartridge import Cartridge
from onb.host import ONBRuntime
from onb.protocol import center_key_bank, competitive_route
from onb.subspaces import HostProfile, SlotBasis
from onb.trainer import _adaptive_threshold, auto_calibrate_threshold


class _IdentityLayer(nn.Module):
    def forward(self, hidden_states, *args, **kwargs):
        return hidden_states


class _Inner(nn.Module):
    def __init__(self, n_layers: int):
        super().__init__()
        self.layers = nn.ModuleList([_IdentityLayer() for _ in range(n_layers)])


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab: int = 64, d_model: int = 8, n_layers: int = 2):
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


class _CharTokenizer:
    def __init__(self):
        self.stoi = {c: i for i, c in enumerate("abcdefghijklmnopqrstuvwxyz " + ".")}

    def __call__(self, text, return_tensors="pt"):
        ids = [self.stoi.get(c, 0) for c in text] or [0]
        return _Batch(input_ids=torch.tensor([ids], dtype=torch.long))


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


def test_per_cartridge_threshold_can_rescue_low_similarity_cartridge():
    query = F.normalize(torch.tensor([[1.0, 0.0, 0.0]]), dim=-1)
    bank_a = F.normalize(torch.tensor([[1.0, 0.0, 0.0]]), dim=-1)
    bank_b = F.normalize(torch.tensor([[0.5, 0.8660254, 0.0]]), dim=-1)

    gates, sims = competitive_route(query, {"A": bank_a, "B": bank_b}, sim_threshold=0.60)
    assert sims["A"].item() > 0.99
    assert abs(sims["B"].item() - 0.5) < 1e-5
    assert gates["A"].item() > 0.0
    assert gates["B"].item() == 0.0

    gates, _ = competitive_route(
        query,
        {"A": bank_a, "B": bank_b},
        sim_threshold=0.60,
        sim_thresholds={"A": 0.90, "B": 0.45},
    )
    assert gates["A"].item() > 0.0
    assert gates["B"].item() > 0.0, "Per-cartridge floor should allow the 0.5-sim cartridge"


def test_center_key_bank_removes_shared_template_direction():
    bias = torch.tensor([3.0, 0.0, 0.0, 0.0])
    bank_a = F.normalize(
        torch.stack([bias + torch.tensor([0.0, 1.0, 0.0, 0.0]),
                     bias + torch.tensor([0.0, 0.0, 1.0, 0.0])]),
        dim=-1,
    )
    bank_b = F.normalize(
        torch.stack([bias + torch.tensor([0.0, 0.0, 0.0, 1.0]),
                     bias + torch.tensor([0.0, 0.0, 0.5, 0.5])]),
        dim=-1,
    )
    query = (bias + torch.tensor([0.0, 0.0, 0.0, 1.0])).unsqueeze(0).unsqueeze(0)

    raw, raw_sims = competitive_route(query, {"A": bank_a, "B": bank_b}, sim_threshold=0.0)
    assert raw_sims["A"].item() > 0.8, "Shared bias makes the wrong bank look similar"

    banks = {"A": bank_a, "B": bank_b}
    centers = {mid: center_key_bank(bank)[1] for mid, bank in banks.items()}
    _, centered_sims = competitive_route(
        query, banks, sim_threshold=0.0, key_centers=centers
    )
    assert centered_sims["B"].item() > 0.99
    assert centered_sims["B"].item() > centered_sims["A"].item() + 0.2


def test_adaptive_threshold_is_clamped():
    sims = torch.full((128,), 0.30)
    assert _adaptive_threshold(sims, margin=0.25, floor=0.50) == pytest.approx(0.55, abs=1e-6)
    assert _adaptive_threshold(torch.full((128,), 0.10), margin=0.25, floor=0.50) == 0.50
    assert _adaptive_threshold(torch.full((128,), 0.70), margin=0.25, ceiling=0.75) == 0.75


def test_auto_calibrate_per_cartridge_updates_manifest():
    runtime = _make_runtime()
    cart_a = Cartridge.create("org.test.a", k_bus=4, rank=2, n_slots=2)
    cart_b = Cartridge.create("org.test.b", k_bus=4, rank=2, n_slots=2)
    cart_a.keys[0] = F.normalize(torch.randn(5, 4), dim=-1)
    cart_b.keys[0] = F.normalize(torch.randn(5, 4), dim=-1)
    runtime.mount(cart_a)
    runtime.mount(cart_b)

    thresholds = auto_calibrate_threshold(runtime, per_cartridge=True, margin=0.20)

    assert set(thresholds) == {"org.test.a", "org.test.b"}
    assert runtime.sim_thresholds == thresholds
    for mid, thr in thresholds.items():
        assert 0.50 <= thr <= 0.75
        assert runtime.cartridges[mid].manifest["sim_threshold"] == round(thr, 4)

    runtime.debias_keys = True
    thresholds = auto_calibrate_threshold(runtime, per_cartridge=True, margin=0.20)
    assert set(thresholds) == {"org.test.a", "org.test.b"}