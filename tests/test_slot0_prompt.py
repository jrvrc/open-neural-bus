import torch
import torch.nn.functional as F

from onb.cartridge import Cartridge
from onb.host import ONBRuntime
from onb.protocol import CartridgeSlotMLP, prompt_max_scores
from onb.subspaces import HostProfile, SlotBasis


def test_prompt_max_scores_preserves_local_triggers():
    # Two module keys point at different local tokens; the final token is neutral.
    h = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]])
    keys = {"a": torch.tensor([[1.0, 0.0]]), "b": torch.tensor([[0.0, 1.0]])}
    scores, tok = prompt_max_scores(h, keys)
    assert torch.allclose(scores["a"], torch.tensor([1.0]))
    assert torch.allclose(scores["b"], torch.tensor([1.0]))
    assert tok["a"].argmax(-1).item() == 0
    assert tok["b"].argmax(-1).item() == 1
    # Final-token-only would miss module b.
    final_b = F.normalize(h[:, -1], dim=-1) @ F.normalize(keys["b"], dim=-1).T
    assert final_b.max().item() < 0.5


def test_prompt_mean_centering_removes_shared_template_direction():
    # All tokens share a large template component; triggers are small local offsets.
    base = torch.tensor([10.0, 0.0, 0.0])
    h = torch.stack([base + torch.tensor([0.0, 1.0, 0.0]),
                     base + torch.tensor([0.0, 0.0, 1.0]),
                     base + torch.tensor([0.0, -1.0, -1.0])]).unsqueeze(0)
    keys = {"y": torch.tensor([[0.0, 1.0, 0.0]])}
    raw, _ = prompt_max_scores(h, keys)
    centered, _ = prompt_max_scores(h, keys, center_input=True)
    assert centered["y"].item() > raw["y"].item()


class _IdentityLayer(torch.nn.Module):
    def forward(self, hidden_states, *args, **kwargs):
        return hidden_states


class _Inner(torch.nn.Module):
    def __init__(self, n):
        super().__init__()
        self.layers = torch.nn.ModuleList([_IdentityLayer() for _ in range(n)])


class _StubModel(torch.nn.Module):
    def __init__(self, n):
        super().__init__()
        self.model = _Inner(n)


def _runtime(d=8, k=4, n=2):
    torch.manual_seed(0)
    Q, _ = torch.linalg.qr(torch.randn(d, d))
    slots = {}
    for i in range(n):
        slots[i] = SlotBasis(layer_idx=i, Q_kernel=Q[:, :2], Q_bus=Q[:, 2:2 + k],
                             mu_bus=torch.zeros(k), R_align=torch.eye(k), sigma=1.0)
    prof = HostProfile(model_name="stub", d_model=d, num_layers=n, k_kernel=2, k_bus=k,
                       slot_layers=list(range(n)), slots=slots,
                       reference_anchors={}, alignment_cos={})
    return ONBRuntime(_StubModel(n), None, prof, device="cpu", route_mode="prompt_max",
                      sim_threshold=0.9)


def test_runtime_prompt_max_gate_opens_whole_prompt():
    rt = _runtime()
    cart = Cartridge.create("local", k_bus=4, rank=2, n_slots=2)
    h = torch.zeros(1, 3, 8)
    h[0, 0, 0] = 1.0
    h[0, 1, 1] = 1.0
    h_bus = rt.encode_bus(h, 0)
    cart.keys[0] = F.normalize(h_bus[0, 1:2], dim=-1)
    for s in range(2):
        cart.slot_mlps[str(s)] = CartridgeSlotMLP(4, 2)
        torch.nn.init.normal_(cart.slot_mlps[str(s)].up.weight, std=0.1)
    rt.mount(cart)
    rt.mode = "eval"
    rt.sim_thresholds[cart.module_id] = 0.5
    rt._apply_slot(h, 0)
    gate = rt._active_gates[cart.module_id]
    assert gate.shape == (1, 3)
    assert bool((gate > 0).all())
    assert rt.last_prompt_scores[cart.module_id] > 0.5


from onb.slot0 import LowRankProjection


def test_low_rank_projection_has_private_local_key():
    torch.manual_seed(0)
    pos = torch.randn(64, 16) * 0.05 + torch.tensor([2.0] + [0.0] * 15)
    neg = torch.randn(64, 16) * 0.05 + torch.tensor([-2.0] + [0.0] * 15)
    p = LowRankProjection.fit(pos, neg, rank=4)
    info = p.calibrate([neg[:4] + 0.0])
    assert info["neutral_max"] < p.scores(pos[:4].unsqueeze(0)).max().item()
    h = torch.stack([neg[0], pos[1], neg[2]]).unsqueeze(0)
    g, s = p.gates(h)
    assert g.shape == (1, 3) and bool((g > 0).all())
    gs, _ = p.gates(h, soft=True, temperature=0.05)
    assert gs.min() >= 0 and gs.max() <= 1


def test_runtime_prompt_proj_open_and_soft():
    rt = _runtime()
    rt.route_mode = "prompt_proj"
    cart = Cartridge.create("proj", k_bus=4, rank=2, n_slots=2)
    for s in range(2):
        cart.slot_mlps[str(s)] = CartridgeSlotMLP(4, 2)
    h = torch.zeros(1, 3, 8)
    h[0, 1, 0] = 1.0
    h_bus = rt.encode_bus(h, 0)
    p = LowRankProjection(down=torch.eye(4), key=F.normalize(h_bus[0, 1], dim=-1),
                          in_mu=torch.zeros(4), threshold=0.2)
    rt.slot0_projections[cart.module_id] = p
    cart.keys[0] = torch.eye(4)[:1]
    rt.mount(cart)
    rt.mode = "eval"
    rt._apply_slot(h, 0)
    assert bool((rt._active_gates[cart.module_id] > 0).all())
    assert rt.last_prompt_scores[cart.module_id] > 0.2


def test_contrast_span_pool_uses_local_trigger_span():
    from onb.slot0 import contrast_span_pool, contrast_scores
    h = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [1.0, 0.0]])
    key = torch.tensor([0.0, 1.0])
    s = contrast_scores(h, key)
    assert s.argmax().item() in (1, 2)
    # top-1 is a trigger, not the final generic token
    assert torch.allclose(contrast_span_pool(h, key, "top1"), h[1])
    # top-3 covers both trigger tokens plus one tie; softmax weights sum to one
    pooled = contrast_span_pool(h, key, "top3soft")
    assert pooled.shape == (2,)
    # window around t* is local, and batched shapes are preserved
    batched = contrast_span_pool(h.unsqueeze(0), key, "window3")
    assert batched.shape == (1, 2)
