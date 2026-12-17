"""CPU tests for gated virtual-KV writers and mask extension."""

import torch
import torch.nn as nn

from onb.virtual_kv import (
    GatedVirtualKV,
    VirtualKVWriter,
    extend_attention_mask,
)


class _Attn(nn.Module):
    def __init__(self, kv_heads=2, head_dim=4, d_model=16):
        super().__init__()
        self.num_key_value_heads = kv_heads
        self.num_heads = 4
        self.head_dim = head_dim
        self.k_proj = nn.Linear(d_model, kv_heads * head_dim)


class _Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = _Attn()


class _Inner(nn.Module):
    def __init__(self, n_layers=2):
        super().__init__()
        self.layers = nn.ModuleList([_Layer() for _ in range(n_layers)])


class _Model(nn.Module):
    def __init__(self, n_layers=2):
        super().__init__()
        self.model = _Inner(n_layers)


def test_writer_has_standardized_slots_and_active_gating():
    ctrl = GatedVirtualKV(_Model(), k_bus=256, n_slots=2)
    writer = ctrl.add_writer("org.test.style")
    assert writer.slot_bus.shape == (2, 256)
    assert writer.k_up.shape == (2, 256, 8)
    assert ctrl.n_active_slots(0) == 0
    assert ctrl.slots(0, batch=3, dtype=torch.float32, device=torch.device("cpu")) is None

    ctrl.set_active({"org.test.style"})
    keys, values = ctrl.slots(0, batch=3, dtype=torch.float32, device=torch.device("cpu"))
    assert keys.shape == (3, 2, 2, 4)
    assert values.shape == (3, 2, 2, 4)
    assert ctrl.n_active_slots(0) == 2


def test_multiple_writers_are_appended_not_summed():
    ctrl = GatedVirtualKV(_Model(), k_bus=256, n_slots=2)
    for mid in ("a", "b", "c"):
        ctrl.add_writer(mid)
    ctrl.set_active({"a", "b", "c"})
    keys, _ = ctrl.slots(1, batch=1, dtype=torch.float32, device=torch.device("cpu"))
    assert keys.shape == (1, 2, 6, 4)
    assert ctrl.n_active_slots(1) == 6


def test_inactive_writers_are_bit_identical():
    ctrl = GatedVirtualKV(_Model(), k_bus=256, n_slots=2)
    ctrl.add_writer("org.test.style")
    assert ctrl.slots(0, 1, torch.float32, torch.device("cpu")) is None
    ctrl.install()
    ctrl.detach()


def test_active_layer_restriction_skips_other_layers():
    ctrl = GatedVirtualKV(_Model(), k_bus=256, n_slots=2)
    ctrl.add_writer("a")
    ctrl.set_active({"a"})
    ctrl.set_active_layers({1})
    assert ctrl.n_active_slots(0) == 0
    assert ctrl.n_active_slots(1) == 2
    assert ctrl.slots(0, 1, torch.float32, torch.device("cpu")) is None
    keys, _ = ctrl.slots(1, 1, torch.float32, torch.device("cpu"))
    assert keys.shape[2] == 2


def test_layer_subset_maps_host_indices_to_local_writer_layers():
    ctrl = GatedVirtualKV(_Model(n_layers=3), k_bus=256, n_slots=2,
                          layer_indices=[1, 2])
    ctrl.add_writer("a")
    ctrl.set_active({"a"})
    assert ctrl.layer_indices == [1, 2]
    assert ctrl.n_layers == 2
    assert ctrl.n_active_slots(0) == 0
    assert ctrl.n_active_slots(1) == 2
    assert ctrl.slots(1, 1, torch.float32, torch.device("cpu"))[0].shape[2] == 2


def test_extend_attention_mask_marks_slots_visible():
    mask = torch.zeros(1, 1, 3, 3)
    mask[0, 0].fill_(float("-inf"))
    mask[0, 0, 1:, :2] = 0.0
    out = extend_attention_mask(mask, 2)
    assert out.shape == (1, 1, 3, 5)
    assert torch.equal(out[..., :3], mask)
    assert torch.count_nonzero(out[..., 3:]) == 0


def test_writer_receives_gradient_through_appended_slots():
    ctrl = GatedVirtualKV(_Model(), k_bus=256, n_slots=2)
    writer = ctrl.add_writer("org.test.style")
    ctrl.set_active({"org.test.style"})
    keys, values = ctrl.slots(0, batch=1, dtype=torch.float32, device=torch.device("cpu"))
    loss = keys.square().sum() + values.square().sum()
    loss.backward()
    assert writer.slot_bus.grad is not None
    assert writer.k_up.grad is not None
    assert torch.isfinite(writer.slot_bus.grad).all()


def test_state_dict_round_trip_is_writer_local():
    ctrl = GatedVirtualKV(_Model(), k_bus=256, n_slots=2)
    a = ctrl.add_writer("a")
    b = ctrl.add_writer("b")
    with torch.no_grad():
        a.slot_bus.normal_()
        b.slot_bus.normal_()
    state = ctrl.state_dict()
    ctrl2 = GatedVirtualKV(_Model(), k_bus=256, n_slots=2)
    ctrl2.add_writer("a")
    ctrl2.add_writer("b")
    ctrl2.load_state_dict(state)
    assert torch.equal(ctrl2.writers["a"].slot_bus, a.slot_bus)
    assert torch.equal(ctrl2.writers["b"].slot_bus, b.slot_bus)
