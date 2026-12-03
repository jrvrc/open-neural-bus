"""CPU tests for opt-in two-stage bus routing (ROADMAP v0.2.0 #3)."""

import pytest
import torch
import torch.nn as nn

import onb.host as host_mod
from onb.cartridge import Cartridge
from onb.host import ONBRuntime
from onb.protocol import CartridgeSlotMLP
from onb.subspaces import HostProfile, SlotBasis


class _IdentityLayer(nn.Module):
    def forward(self, hidden_states, *args, **kwargs):
        return hidden_states


class _Inner(nn.Module):
    def __init__(self, n_layers: int):
        super().__init__()
        self.layers = nn.ModuleList([_IdentityLayer() for _ in range(n_layers)])


class _StubModel(nn.Module):
    def __init__(self, n_layers: int):
        super().__init__()
        self.model = _Inner(n_layers)


class _CountingMLP(nn.Module):
    def __init__(self, k_bus: int, rank: int):
        super().__init__()
        self.inner = CartridgeSlotMLP(k_bus, rank)
        self.calls = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        return self.inner(x)


def _make_runtime(n_slots: int = 6, d_host: int = 8, k_bus: int = 4, rank: int = 2, **kwargs):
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
    runtime = ONBRuntime(_StubModel(n_slots), None, profile, device="cpu", **kwargs)

    cart = Cartridge.create("org.test.cascade", k_bus=k_bus, rank=rank, n_slots=n_slots)
    counter = _CountingMLP(k_bus, rank)
    for s in range(n_slots):
        cart.slot_mlps[str(s)] = counter
    cart.keys[0] = torch.nn.functional.normalize(torch.randn(3, k_bus), dim=-1)
    runtime.mount(cart)
    return runtime, counter, k_bus


def _install_fake_route(monkeypatch, values):
    calls = {"n": 0}

    def fake_route(h_bus, key_banks, sim_threshold=0.62, temperature=0.025):
        value = values[min(calls["n"], len(values) - 1)]
        calls["n"] += 1
        gates = {mid: torch.full(h_bus.shape[:-1], float(value)) for mid in key_banks}
        return gates, {mid: g.clone() for mid, g in gates.items()}

    monkeypatch.setattr(host_mod, "competitive_route", fake_route)
    return calls


def test_two_stage_reroutes_at_split_and_executes_second_stage(monkeypatch):
    runtime, counter, _ = _make_runtime(stage_split=3)
    calls = _install_fake_route(monkeypatch, [0.0, 1.0])

    runtime.mode = "eval"
    h = torch.randn(1, 2, runtime.profile.d_model)
    for slot in range(6):
        runtime._apply_slot(h, slot)

    assert calls["n"] == 2, f"Expected re-route at slots 0 and 3, saw {calls['n']} routes"
    assert counter.calls == 3, f"Stage-2 gates should execute slots 3-5, got {counter.calls}"


def test_second_stage_gates_override_first_stage(monkeypatch):
    runtime, counter, _ = _make_runtime(stage_split=3)
    calls = _install_fake_route(monkeypatch, [1.0, 0.0])

    runtime.mode = "eval"
    h = torch.randn(1, 2, runtime.profile.d_model)
    for slot in range(6):
        runtime._apply_slot(h, slot)

    assert calls["n"] == 2
    assert counter.calls == 3, f"Only slots 0-2 should run before stage-2 shutoff, got {counter.calls}"


def test_single_stage_routes_once(monkeypatch):
    runtime, counter, _ = _make_runtime(stage_split=None)
    calls = _install_fake_route(monkeypatch, [0.0, 1.0])

    runtime.mode = "eval"
    h = torch.randn(1, 2, runtime.profile.d_model)
    for slot in range(6):
        runtime._apply_slot(h, slot)

    assert calls["n"] == 1, "Single-stage runtime must not re-route"
    assert counter.calls == 0, "Entry gate 0 should hold across all six slots"


@pytest.mark.parametrize("bad_split", [0, 6, -1])
def test_invalid_stage_split_rejected(bad_split):
    with pytest.raises(ValueError):
        _make_runtime(stage_split=bad_split)