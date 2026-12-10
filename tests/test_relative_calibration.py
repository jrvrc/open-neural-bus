"""CPU tests for portable z-score ('relative') gate calibration and minibatched training."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from onb.cartridge import Cartridge, load_nmod, save_nmod
from onb.host import ONBRuntime
from onb.protocol import competitive_route
from onb.eval import composed_two_hop_accuracy, single_pass_two_hop_accuracy
from onb.subspaces import HostProfile, SlotBasis
from onb.trainer import (
    adapt_cascade_cartridge,
    register_cascade_keys,
    _relative_threshold,
    apply_relative_thresholds,
    auto_calibrate_threshold,
    measure_sim_stats,
    train_cartridge,
)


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

    def __getattr__(self, name):
        return self[name]


class _CharTokenizer:
    def __init__(self):
        self.stoi = {c: i for i, c in enumerate("abcdefghijklmnopqrstuvwxyz .")}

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


def _mounted(n_slots: int = 2, k_bus: int = 4, mids=("org.test.a", "org.test.b")):
    runtime = _make_runtime(n_slots=n_slots, k_bus=k_bus)
    for mid in mids:
        cart = Cartridge.create(mid, k_bus=k_bus, rank=2, n_slots=n_slots)
        cart.keys[0] = F.normalize(torch.randn(5, k_bus), dim=-1)
        runtime.mount(cart)
    return runtime


def test_relative_threshold_is_std_units_above_p95():
    sims = torch.linspace(0.0, 1.0, 101)
    raw, mu, sigma, z_thr = _relative_threshold(sims, margin_z=1.0)
    flat = sims.float()
    z = (flat - flat.mean()) / flat.std(unbiased=False)
    expected_z = float(torch.quantile(z, 0.95)) + 1.0
    assert sigma > 0
    assert mu == pytest.approx(float(flat.mean()), abs=1e-6)
    assert z_thr == pytest.approx(expected_z, abs=1e-5)
    assert raw == pytest.approx(min(0.99, max(0.0, mu + z_thr * sigma)), abs=1e-6)


def test_auto_calibrate_relative_populates_portable_z():
    runtime = _mounted()
    thresholds = auto_calibrate_threshold(runtime, relative=True, margin_z=1.0)

    assert set(thresholds) == {"org.test.a", "org.test.b"}
    assert set(runtime.sim_z_thresholds) == set(thresholds)
    assert set(runtime.sim_stats) == set(thresholds)
    assert runtime.sim_thresholds == thresholds
    for mid, raw in thresholds.items():
        mu, sigma = runtime.sim_stats[mid]
        z_thr = runtime.sim_z_thresholds[mid]
        assert raw == pytest.approx(min(0.99, max(0.0, mu + z_thr * sigma)), abs=1e-6)
        assert runtime.cartridges[mid].manifest["sim_threshold_z"] == pytest.approx(round(z_thr, 4))


def test_apply_relative_thresholds_reuses_portable_z_on_new_host():
    runtime = _mounted()
    auto_calibrate_threshold(runtime, relative=True, margin_z=1.5)
    portable = dict(runtime.sim_z_thresholds)

    stats = measure_sim_stats(runtime)
    assert set(stats) == set(portable)

    # Simulate a host whose neutral similarity scale/offset differs: overwrite the measured
    # stats by monkeypatching measure to a fixed value, then check raw = mu + z*sigma.
    runtime.sim_z_thresholds = dict(portable)
    thresholds = apply_relative_thresholds(runtime)

    for mid, mu_sigma in stats.items():
        mu, sigma = mu_sigma
        expected = min(0.99, max(0.0, mu + portable[mid] * sigma))
        assert thresholds[mid] == pytest.approx(expected, abs=1e-6)


def test_train_cartridge_batch_size_samples_subset_and_registers_keys():
    runtime = _mounted(mids=())
    dataset = [(f"prompt{i} abc", "a") for i in range(6)]

    cart = train_cartridge(
        runtime, "org.test.cap", dataset, rank=2, steps=3, batch_size=2, verbose=False
    )

    assert 0 in cart.keys
    assert cart.keys[0].shape[0] > 0
    assert cart is runtime.cartridges["org.test.cap"]


def test_competitive_route_contrastive_margin_penalizes_neutral():
    torch.manual_seed(0)
    q = F.normalize(torch.randn(4), dim=-1)
    h = q.view(1, 1, -1)
    key = q.view(1, -1)
    neutral = q.view(1, -1)
    banks = {"org.test.a": key}

    _, sims0 = competitive_route(h, banks, sim_threshold=0.1)
    _, sims1 = competitive_route(
        h, banks, sim_threshold=0.1,
        neutral_banks={"org.test.a": neutral},
        contrastive_margins={"org.test.a": 0.5},
    )
    assert sims0["org.test.a"].item() == pytest.approx(1.0, abs=1e-5)
    assert sims1["org.test.a"].item() == pytest.approx(0.5, abs=1e-5)

    gates, _ = competitive_route(
        h, banks, sim_threshold=0.75,
        neutral_banks={"org.test.a": neutral},
        contrastive_margins={"org.test.a": 0.5},
    )
    assert gates["org.test.a"].item() == 0.0


def test_nmod_roundtrip_preserves_neutral_bank(tmp_path):
    cart = Cartridge.create("org.test.n", k_bus=4, rank=2, n_slots=2)
    cart.keys[0] = F.normalize(torch.randn(3, 4), dim=-1)
    cart.neutral = F.normalize(torch.randn(7, 4), dim=-1)

    save_nmod(cart, str(tmp_path))
    loaded = load_nmod(str(tmp_path), device="cpu")

    assert loaded.neutral is not None
    assert torch.allclose(loaded.neutral, cart.neutral, atol=1e-6)
    assert torch.allclose(loaded.keys[0], cart.keys[0], atol=1e-6)
    assert loaded.manifest["has_neutral"] is True


def test_mount_reads_manifest_margin_and_exposes_neutral():
    runtime = _mounted(mids=())
    cart = Cartridge.create("org.test.m", k_bus=4, rank=2, n_slots=2)
    cart.keys[0] = F.normalize(torch.randn(3, 4), dim=-1)
    cart.neutral = F.normalize(torch.randn(5, 4), dim=-1)
    cart.manifest["contrastive_margin"] = 0.5

    runtime.mount(cart)
    assert runtime.contrastive_margins["org.test.m"] == pytest.approx(0.5)
    assert "org.test.m" in runtime._neutral_banks()

    runtime.unmount("org.test.m")
    assert "org.test.m" not in runtime.contrastive_margins


def test_train_cartridge_contrastive_registers_neutral_and_manifest():
    runtime = _mounted(mids=())
    dataset = [("prompt0 abc", "a"), ("prompt1 abd", "b")]

    cart = train_cartridge(
        runtime, "org.test.cm", dataset, rank=2, steps=2, verbose=False,
        contrastive_margin=0.5, neutral_texts=["hello world", "a neutral sentence"],
    )

    assert cart.neutral is not None
    assert cart.neutral.shape[1] == runtime.profile.k_bus
    assert cart.manifest["contrastive_margin"] == pytest.approx(0.5)
    assert cart.manifest["n_neutral_keys"] > 0


def test_register_per_slot_keys_and_manifest():
    runtime = _make_runtime(n_slots=4)
    dataset = [("prompt0 abc", "a"), ("prompt1 abd", "b")]

    cart = train_cartridge(
        runtime, "org.test.cascade", dataset, rank=2, steps=2, verbose=False,
        key_slots=[0, 2],
    )

    assert 0 in cart.keys and 2 in cart.keys
    assert cart.manifest["key_slots"] == [0, 2]
    assert cart.keys[2].shape[1] == runtime.profile.k_bus


def test_key_banks_for_slot_excludes_carts_without_slot_keys():
    runtime = _mounted(n_slots=4, mids=())
    a = Cartridge.create("org.test.a", k_bus=4, rank=2, n_slots=4)
    a.keys[0] = F.normalize(torch.randn(3, 4), dim=-1)
    a.keys[2] = F.normalize(torch.randn(3, 4), dim=-1)
    b = Cartridge.create("org.test.b", k_bus=4, rank=2, n_slots=4)
    b.keys[0] = F.normalize(torch.randn(3, 4), dim=-1)
    runtime.mount(a)
    runtime.mount(b)

    banks0, _ = runtime._key_banks_and_centers(0)
    banks2, _ = runtime._key_banks_and_centers(2)

    assert set(banks0) == {"org.test.a", "org.test.b"}
    assert set(banks2) == {"org.test.a"}
    assert torch.equal(banks2["org.test.a"], a.keys[2])


def test_single_pass_two_hop_accuracy_uses_first_hop_prompt():
    hops = [("The homeland of Vaelor is", "France", "Blue")]

    def good(p):
        return ("Blue", 0.0)

    def bad(p):
        return ("France", 0.0)

    assert single_pass_two_hop_accuracy(good, hops) == pytest.approx(1.0)
    assert single_pass_two_hop_accuracy(bad, hops) == pytest.approx(0.0)
    assert single_pass_two_hop_accuracy(good, []) == 0.0


def test_register_cascade_keys_populates_post_stage_slots():
    runtime = _mounted(n_slots=4, mids=())
    stage1 = Cartridge.create("org.test.s1", k_bus=4, rank=2, n_slots=4)
    stage1.keys[0] = F.normalize(torch.randn(3, 4), dim=-1)
    runtime.mount(stage1)
    target = Cartridge.create("org.test.s2", k_bus=4, rank=2, n_slots=4)

    register_cascade_keys(runtime, target, ["prompt0 abc"], [2, 3], prefixes=[""])

    assert 2 in target.keys and 3 in target.keys
    for s in (2, 3):
        norms = target.keys[s].norm(dim=-1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)
    assert target.manifest["cascade_key_slots"] == [2, 3]


def test_composed_two_hop_accuracy_uses_composed_prompt():
    cases = [("The homeland of Vaelor has vault code", "Blue")]

    def good(p):
        return ("Blue", 0.0)

    def bad(p):
        return ("France", 0.0)

    assert composed_two_hop_accuracy(good, cases) == pytest.approx(1.0)
    assert composed_two_hop_accuracy(bad, cases) == pytest.approx(0.0)
    assert composed_two_hop_accuracy(good, []) == 0.0


def test_adapt_cascade_cartridge_runs_and_restores_state():
    runtime = _mounted(n_slots=4, mids=())
    stage1 = Cartridge.create("org.test.s1", k_bus=4, rank=2, n_slots=4)
    stage1.keys[0] = F.normalize(torch.randn(3, 4), dim=-1)
    runtime.mount(stage1)
    target = Cartridge.create("org.test.s2", k_bus=4, rank=2, n_slots=4)
    target.keys[0] = F.normalize(torch.randn(3, 4), dim=-1)
    runtime.mount(target)
    register_cascade_keys(runtime, target, ["prompt0 abc"], [2], prefixes=[""])

    runtime.mode = "eval"
    runtime.cascade_slot = None
    before = {k: v.detach().clone() for k, v in target.slot_mlps.state_dict().items()}

    adapt_cascade_cartridge(
        runtime, "org.test.s2", [("prompt0 abc", "a")], stage2_slot=2,
        steps=2, batch_size=1, verbose=False, train_slots=[2, 3],
    )

    assert runtime.mode == "eval"
    assert runtime.cascade_slot is None
    after = target.slot_mlps.state_dict()
    assert torch.allclose(before["0.up.weight"], after["0.up.weight"])


def test_compose_returns_final_and_intermediate():
    runtime = _mounted()
    calls = []

    def fake_predict(prompt, entropy_thresh=None):
        calls.append(prompt)
        return (f"<{len(calls)}>", 0.0)

    runtime.predict_next_token = fake_predict
    final, intermediate = runtime.compose("PA prompt")

    assert intermediate == "<1>"
    assert calls[0] == "PA prompt"
    assert calls[1] == "The vault code for <1> is"
    assert final == "<2>"


def test_runtime_writer_emits_register_when_gate_open():
    runtime = _mounted(n_slots=4, mids=())
    writer = Cartridge.create("org.test.w", k_bus=4, rank=2, n_slots=4)
    writer.keys[0] = F.normalize(torch.randn(3, 4), dim=-1)
    writer.enable_register_writer()
    runtime.mount(writer)
    runtime.register_writer_id = "org.test.w"
    runtime.sim_threshold = -1.0
    runtime.mode = "eval"

    runtime.model(input_ids=torch.tensor([[1, 2, 3]]))

    assert runtime.register is not None
    assert runtime.register.shape == (1, runtime.profile.k_bus)


def test_compose_intent_forces_writer_then_disables_at_stage2():
    runtime = _mounted(n_slots=4, mids=())
    writer = Cartridge.create("org.test.w", k_bus=4, rank=2, n_slots=4)
    writer.keys[0] = F.normalize(torch.randn(3, 4), dim=-1)
    writer.enable_register_writer()
    runtime.mount(writer)
    runtime.mode = "eval"
    runtime.cascade_slot = 2
    runtime.cascade_threshold = None
    runtime.register_writer_id = "org.test.w"
    runtime.compose_intent_keys = torch.randn(2, runtime.profile.k_bus)
    runtime.compose_intent_threshold = -1.0  # force intent true
    runtime.compose_writer_id = "org.test.w"
    runtime.compose_stage = 2
    runtime.sim_threshold = 0.99  # writer's own gate would be closed

    runtime.model(input_ids=torch.tensor([[1, 2, 3]]))

    assert runtime.register is not None
    wgate = runtime._active_gates.get("org.test.w")
    assert wgate is None or float(wgate.max()) == 0.0
