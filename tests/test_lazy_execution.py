"""CPU tests for lazy on-demand slot MLP execution (ROADMAP v0.2.0 #1)."""

import torch
import torch.nn as nn

from onb.cartridge import Cartridge
from onb.host import ONBRuntime, _classify_gate_activity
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
    """Wraps a slot MLP and records how often and on which shape it executes."""

    def __init__(self, k_bus: int, rank: int):
        super().__init__()
        self.inner = CartridgeSlotMLP(k_bus, rank)
        nn.init.normal_(self.inner.up.weight, std=0.5)
        self.calls = 0
        self.shapes = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        self.shapes.append(tuple(x.shape))
        return self.inner(x)


def _make_runtime(n_slots: int = 2, d_host: int = 8, k_bus: int = 4, rank: int = 2):
    torch.manual_seed(0)
    Q, _ = torch.linalg.qr(torch.randn(d_host, d_host))
    slots = {}
    for i in range(n_slots):
        slots[i] = SlotBasis(
            layer_idx=i,
            Q_kernel=Q[:, :2],
            Q_bus=Q[:, 2 : 2 + k_bus],
            mu_bus=torch.zeros(k_bus),
            R_align=torch.eye(k_bus),
            sigma=1.0,
        )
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
    model = _StubModel(n_slots)
    runtime = ONBRuntime(model, None, profile, device="cpu", sim_threshold=0.5)
    return runtime, d_host, k_bus, rank


def _mount_counting_cart(runtime, name: str, k_bus: int, rank: int, n_slots: int) -> _CountingMLP:
    cart = Cartridge.create(name, k_bus=k_bus, rank=rank, n_slots=n_slots)
    counter = _CountingMLP(k_bus, rank)
    for s in range(n_slots):
        cart.slot_mlps[str(s)] = counter
    runtime.mount(cart)
    return counter


def test_gate_activity_classification():
    gates = {
        "closed": torch.zeros(1, 3),
        "one": torch.tensor([[0.0, 0.7, 0.0]]),
        "open": torch.ones(1, 3),
    }
    modes = _classify_gate_activity(gates)
    assert modes == {"closed": "skip", "one": "partial", "open": "full"}


def test_closed_gate_skips_slot_mlp_entirely():
    runtime, d_host, k_bus, rank = _make_runtime()
    counter = _mount_counting_cart(runtime, "org.test.closed", k_bus, rank, runtime.profile.num_layers)

    runtime.mode = "eval"
    h = torch.randn(1, 3, d_host)
    runtime._active_gates = {"org.test.closed": torch.zeros(1, 3)}
    runtime._active_modes = {"org.test.closed": "skip"}

    out = runtime._apply_slot(h, 1)
    assert counter.calls == 0, "MLP ran despite a closed gate"
    assert torch.equal(out, h), "Closed gate should leave the residual stream bit-identical"


def test_partial_gate_runs_mlp_only_on_triggered_positions():
    runtime, d_host, k_bus, rank = _make_runtime()
    counter = _mount_counting_cart(runtime, "org.test.partial", k_bus, rank, runtime.profile.num_layers)

    runtime.mode = "eval"
    h = torch.randn(1, 3, d_host)
    runtime._active_gates = {"org.test.partial": torch.tensor([[0.0, 1.0, 0.0]])}
    runtime._active_modes = {"org.test.partial": "partial"}

    out = runtime._apply_slot(h, 1)
    assert counter.calls == 1
    assert counter.shapes == [(1, k_bus)], f"Expected only the triggered token, got {counter.shapes}"
    assert torch.equal(out[:, 0], h[:, 0]), "Inactive prefix token mutated"
    assert torch.equal(out[:, 2], h[:, 2]), "Inactive suffix token mutated"
    assert not torch.equal(out[:, 1], h[:, 1]), "Triggered token should receive a delta"


def test_full_gate_runs_mlp_once_on_full_sequence():
    runtime, d_host, k_bus, rank = _make_runtime()
    counter = _mount_counting_cart(runtime, "org.test.full", k_bus, rank, runtime.profile.num_layers)

    runtime.mode = "eval"
    h = torch.randn(1, 3, d_host)
    runtime._active_gates = {"org.test.full": torch.ones(1, 3)}
    runtime._active_modes = {"org.test.full": "full"}

    runtime._apply_slot(h, 1)
    assert counter.calls == 1
    assert counter.shapes == [(1, 3, k_bus)], f"Expected full-sequence execution, got {counter.shapes}"


def test_eager_ablation_still_executes_closed_gate():
    runtime, d_host, k_bus, rank = _make_runtime()
    counter = _mount_counting_cart(runtime, "org.test.eager", k_bus, rank, runtime.profile.num_layers)

    runtime.mode = "eval"
    runtime.lazy = False
    h = torch.randn(1, 3, d_host)
    runtime._active_gates = {"org.test.eager": torch.zeros(1, 3)}
    runtime._active_modes = {"org.test.eager": "skip"}

    out = runtime._apply_slot(h, 1)
    assert counter.calls == 1, "Eager ablation should spend compute on closed gates"
    assert torch.equal(out, h), "Closed gate must still contribute a zero delta"


def test_skipped_cartridge_never_runs_any_slot():
    runtime, d_host, k_bus, rank = _make_runtime()
    closed = _mount_counting_cart(runtime, "org.test.closed", k_bus, rank, runtime.profile.num_layers)

    runtime.mode = "eval"
    h = torch.randn(1, 2, d_host)
    runtime._active_gates = {"org.test.closed": torch.zeros(1, 2)}
    runtime._active_modes = {"org.test.closed": "skip"}

    for slot in range(runtime.profile.num_layers):
        runtime._apply_slot(h, slot)
    assert closed.calls == 0, "Closed cartridge executed an MLP at some slot"

def test_streamed_residency_activates_on_fire_and_evicts_lru():
    runtime, d_host, k_bus, rank = _make_runtime(n_slots=2)
    runtime.residency = "streamed"
    runtime.residency_cache_size = 1
    c1 = _mount_counting_cart(runtime, "org.test.s1", k_bus, rank, 2)
    c2 = _mount_counting_cart(runtime, "org.test.s2", k_bus, rank, 2)
    assert runtime.resident_cartridges == [], "streamed mount should not pin weights on device"

    runtime.mode = "eval"
    h = torch.randn(1, 3, d_host)
    runtime._active_gates = {"org.test.s1": torch.ones(1, 3)}
    runtime._active_modes = {"org.test.s1": "full"}
    runtime._apply_slot(h, 1)
    assert runtime.resident_cartridges == ["org.test.s1"]
    assert c1.calls == 1

    runtime._active_gates = {"org.test.s2": torch.ones(1, 3)}
    runtime._active_modes = {"org.test.s2": "full"}
    runtime._apply_slot(h, 1)
    assert runtime.resident_cartridges == ["org.test.s2"], "LRU should evict the previous cartridge"

    runtime.unmount("org.test.s2")
    assert "org.test.s2" not in runtime.resident_cartridges


def test_streamed_residency_closed_gate_does_not_activate():
    runtime, d_host, k_bus, rank = _make_runtime(n_slots=2)
    runtime.residency = "streamed"
    counter = _mount_counting_cart(runtime, "org.test.closed", k_bus, rank, 2)
    runtime.mode = "eval"
    runtime._active_gates = {"org.test.closed": torch.zeros(1, 3)}
    runtime._active_modes = {"org.test.closed": "skip"}
    runtime._apply_slot(torch.randn(1, 3, d_host), 1)
    assert counter.calls == 0
    assert runtime.resident_cartridges == []


def test_streamed_residency_matches_pinned_outputs():
    rt_gpu, d_host, k_bus, rank = _make_runtime(n_slots=2)
    cart = Cartridge.create("org.test.eq", k_bus=k_bus, rank=rank, n_slots=2)
    with torch.no_grad():
        for m in cart.slot_mlps.values():
            m.up.weight.normal_(std=0.3)
    rt_gpu.mount(cart)
    rt_gpu.mode = "eval"
    gate = torch.ones(1, 3)
    rt_gpu._active_gates = {"org.test.eq": gate}
    rt_gpu._active_modes = {"org.test.eq": "full"}
    h = torch.randn(1, 3, d_host)
    out_pinned = rt_gpu._apply_slot(h, 1)

    rt_stream, *_ = _make_runtime(n_slots=2)
    rt_stream.residency = "streamed"
    cart2 = Cartridge.create("org.test.eq", k_bus=k_bus, rank=rank, n_slots=2)
    cart2.slot_mlps.load_state_dict(cart.slot_mlps.state_dict())
    rt_stream.mount(cart2)
    rt_stream.mode = "eval"
    rt_stream._active_gates = {"org.test.eq": gate}
    rt_stream._active_modes = {"org.test.eq": "full"}
    out_stream = rt_stream._apply_slot(h, 1)

    assert torch.equal(out_pinned, out_stream), "streamed residency must be output-identical"
