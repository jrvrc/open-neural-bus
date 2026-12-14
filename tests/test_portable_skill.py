"""Portable skill bundles: package/load roundtrip and cross-host re-seat mechanics."""

from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

from onb.cartridge import Cartridge
from onb.host import ONBRuntime
from onb.portable_skill import (
    load_skill,
    mount_skill,
    package_skill,
    retarget_skill,
)
from onb.anchors import PREFIX_POOL
from onb.subspaces import HostProfile, SlotBasis


class _IdentityLayer(nn.Module):
    def forward(self, hidden_states, *args, **kwargs):
        return hidden_states


class _Inner(nn.Module):
    def __init__(self, n_layers):
        super().__init__()
        self.layers = nn.ModuleList([_IdentityLayer() for _ in range(n_layers)])


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab=16, d_model=8, n_layers=3):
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


def _runtime(seed, n_slots=3, d_host=8, k_bus=4):
    torch.manual_seed(seed)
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
        model_name=f"stub-{seed}", d_model=d_host, num_layers=n_slots, k_kernel=2,
        k_bus=k_bus, slot_layers=list(range(n_slots)), slots=slots,
        reference_anchors={}, alignment_cos={},
    )
    model = _TinyCausalLM(d_model=d_host, n_layers=n_slots)
    return ONBRuntime(model, _CharTokenizer(), profile, device="cpu")


def _cart(n_slots=3, k_bus=4):
    torch.manual_seed(7)
    cart = Cartridge.create("org.test.skill", k_bus=k_bus, rank=3, n_slots=n_slots)
    cart.keys[0] = F.normalize(torch.randn(4, k_bus), dim=-1)
    with torch.no_grad():
        for module in cart.slot_mlps.values():
            module.down.weight.normal_()
            module.up.weight.normal_()
    return cart


_FACTS = [("ab c", " a"), ("ac d", " b"), ("ba e", " c")]


def test_package_load_roundtrip_preserves_weights_and_keys(tmp_path):
    cart = _cart()
    bundle = package_skill(cart, str(tmp_path))
    assert bundle.module_id == cart.module_id

    loaded = load_skill(str(tmp_path))
    assert loaded.module_id == cart.module_id
    assert torch.allclose(loaded.keys[0], cart.keys[0], atol=1e-6)
    for key, module in loaded.slot_mlps.items():
        assert torch.allclose(
            module.up.weight, cart.slot_mlps[key].up.weight, atol=1e-6
        )
        assert torch.allclose(
            module.down.weight, cart.slot_mlps[key].down.weight, atol=1e-6
        )


def test_mount_skill_is_idempotent():
    rt = _runtime(0)
    cart = _cart()
    assert mount_skill(rt, cart) is True
    assert mount_skill(rt, cart) is False
    assert cart.module_id in rt.cartridges


def test_retarget_skill_recalibrates_keys_and_adapts_on_new_host(tmp_path):
    host_a, host_b = _runtime(0), _runtime(1)
    cart = _cart()
    host_a.mount(cart)

    bundle = package_skill(cart, str(tmp_path))
    skill = load_skill(bundle.directory)
    keys_on_a = skill.keys[0].clone()
    up_on_a = skill.slot_mlps["0"].up.weight.detach().clone()

    report = retarget_skill(host_b, skill, _FACTS, steps=3, lr=1e-2, calibrate=False)
    assert report["mounted_now"] is True and report["keys_recalibrated"] is True
    assert skill.module_id in host_b.cartridges

    # Re-registration rebuilds the bank in host B's canonical frame (one key per prompt x prefix).
    assert skill.keys[0].shape[0] == len(_FACTS) * len(PREFIX_POOL)
    assert not torch.allclose(skill.keys[0], keys_on_a, atol=1e-5) if (
        skill.keys[0].shape == keys_on_a.shape
    ) else True
    assert torch.allclose(
        skill.keys[0].norm(dim=-1), torch.ones(skill.keys[0].shape[0]), atol=1e-4
    )
    cross = F.normalize(skill.keys[0], dim=-1) @ F.normalize(keys_on_a, dim=-1).T
    assert cross.max(dim=0).values.mean() < 0.99, "B's keys must differ from A's frame"
    assert not torch.allclose(
        skill.slot_mlps["0"].up.weight, up_on_a, atol=1e-6
    ), "adaptation must update slot outputs"


def test_retarget_skill_can_keep_existing_keys(tmp_path):
    host_b = _runtime(2)
    cart = _cart()
    package_skill(cart, str(tmp_path))
    skill = load_skill(str(tmp_path))
    before = skill.keys[0].clone()

    retarget_skill(host_b, skill, _FACTS, steps=2, lr=1e-2, reseat_keys=False, calibrate=False)
    assert torch.allclose(skill.keys[0], before, atol=1e-6)
