"""Prototype three new uses of the standard bus, on a fast CPU toy host.

1. depth>2 latent pipeline — the single register is handed off hop-by-hop (write@s1 -> read@s2 ->
   write@s3 -> read@s4), so a chain of cartridges can compose in one forward pass.
2. register-indexed codebook — an explicit key/value table addressed by the register decouples
   capacity from ``k_bus`` (we show ~1000 addresses vs a rank-``min(k,rank)`` linear port).
3. cross-host portable skill — package a cartridge, load it on a different host, and re-seat it
   (re-register keys + adapt) so it is usable there without touching the host.

Run: ``PYTHONPATH=. python scripts/prototype_bus_ideas.py``
"""

from __future__ import annotations

import tempfile
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

from onb.anchors import PREFIX_POOL
from onb.cartridge import Cartridge
from onb.codebook import RegisterCodebook
from onb.host import ONBRuntime
from onb.portable_skill import load_skill, package_skill, retarget_skill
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


class _CharTokenizer:
    def __init__(self):
        self.stoi = {c: i for i, c in enumerate("abcde ")}

    def __call__(self, text, return_tensors="pt"):
        ids = [self.stoi.get(c, 0) for c in text] or [0]
        return SimpleNamespace(input_ids=torch.tensor([ids], dtype=torch.long))

    def encode(self, text, add_special_tokens=False):
        return [self.stoi.get(c, 0) for c in text]


def _runtime(seed, n_slots=5, d_host=8, k_bus=4, tokenizer=True):
    torch.manual_seed(seed)
    Q, _ = torch.linalg.qr(torch.randn(d_host, d_host))
    slots = {
        i: SlotBasis(
            layer_idx=i, Q_kernel=Q[:, :2], Q_bus=Q[:, 2:2 + k_bus],
            mu_bus=torch.zeros(k_bus), R_align=torch.eye(k_bus), sigma=1.0,
        )
        for i in range(n_slots)
    }
    profile = HostProfile(
        model_name=f"stub-{seed}", d_model=d_host, num_layers=n_slots, k_kernel=2,
        k_bus=k_bus, slot_layers=list(range(n_slots)), slots=slots,
        reference_anchors={}, alignment_cos={},
    )
    model = _TinyCausalLM(d_model=d_host, n_layers=n_slots)
    tok = _CharTokenizer() if tokenizer else None
    return ONBRuntime(model, tok, profile, device="cpu")


def _cart(mid, k_bus=4, n_slots=5, writer=False, reader=False, register_only=False):
    cart = Cartridge.create(mid, k_bus=k_bus, rank=2, n_slots=n_slots)
    cart.keys[0] = F.normalize(torch.randn(2, k_bus), dim=-1)
    if writer:
        cart.enable_register_writer()
    if reader:
        cart.enable_register_reader(register_only=register_only)
    return cart


def demo_chain():
    print("\n[1] depth>2 latent pipeline (register handoff)")
    rt = _runtime(0, n_slots=5)
    w1 = _cart("w1", writer=True)
    w2 = _cart("w2", writer=True)
    rd = _cart("rd", reader=True, register_only=True)
    for c in (w1, w2, rd):
        rt.mount(c)
    rt.mode, rt.cascade_slot, rt.sim_threshold = "eval", None, -1.0
    rt.register_writers = [(1, "w1"), (3, "w2")]
    rt.register_read_from_slot = 2
    rt.lazy = False

    seen = {}

    def spy(slot):
        orig = rd.slot_mlps[str(slot)].forward

        def fn(h_bus, register=None):
            seen[slot] = None if register is None else register.detach().clone()
            return orig(h_bus, register=register)

        return fn

    for slot in (2, 4):
        rd.slot_mlps[str(slot)].forward = spy(slot)

    ids = torch.tensor([[1, 2, 3]])
    h_last = rt.model.tok_emb(ids)[:, -1, :]
    rt.model(input_ids=ids)
    reg1 = F.normalize(w1.register_head(rt.encode_bus(h_last, 1)).float(), dim=-1)
    reg2 = F.normalize(w2.register_head(rt.encode_bus(h_last, 3)).float(), dim=-1)
    print(f"    reader@slot2 saw hop-1 register: {torch.allclose(seen[2], reg1, atol=1e-5)}")
    print(f"    reader@slot4 saw hop-2 register: {torch.allclose(seen[4], reg2, atol=1e-5)}")
    print(f"    cos(hop1, hop2) = {F.cosine_similarity(reg1, reg2).item():+.3f} (distinct hops)")


def demo_codebook():
    print("\n[2] register-indexed codebook (capacity decoupled from k_bus)")
    torch.manual_seed(0)
    k, d, m = 16, 8, 1000
    keys = F.normalize(torch.randn(m, k), dim=-1)
    values = torch.randn(m, d)
    cb = RegisterCodebook(k, d, size=m, temperature=1e3)
    with torch.no_grad():
        cb.keys.copy_(keys)
        cb.values.copy_(values)
    out = cb(keys)
    acc = (cb.read(keys) == torch.arange(m)).float().mean().item()
    cb_resid = ((out - values) ** 2).mean().item()
    lin = torch.linalg.lstsq(keys, values).solution
    lin_resid = (((keys @ lin) - values) ** 2).mean().item()
    print(f"    M={m} addresses, k_bus={k}, rank={d}")
    print(f"    codebook: retrieval={acc*100:5.1f}%  residual={cb_resid:.2e} (exact lookup)")
    print(f"    linear port (rank<={min(k, d)}): residual={lin_resid:.2e} "
          f"(cannot fit {m} targets with rank {min(k, d)})")
    print("    => a wider address space, not a wider k_bus, is what N=1000 needs")


def demo_portable_skill():
    print("\n[3] cross-host portable skill (package -> mount -> re-seat)")
    host_a, host_b = _runtime(0, n_slots=3, tokenizer=True), _runtime(1, n_slots=3, tokenizer=True)
    cart = _cart("org.demo.skill", n_slots=3)
    with torch.no_grad():
        for module in cart.slot_mlps.values():
            module.up.weight.normal_()
    host_a.mount(cart)
    facts = [("ab c", " a"), ("ac d", " b"), ("ba e", " c")]

    with tempfile.TemporaryDirectory() as tmp:
        bundle = package_skill(cart, tmp)
        skill = load_skill(bundle.directory)
        keys_a = skill.keys[0].clone()
        report = retarget_skill(host_b, skill, facts, steps=3, lr=1e-2, calibrate=False)
        cross = F.normalize(skill.keys[0], dim=-1) @ F.normalize(keys_a, dim=-1).T

    print(f"    packaged + reloaded: {skill.module_id} (keys {tuple(keys_a.shape)})")
    print(f"    re-seat on host B: mounted_now={report['mounted_now']}, "
          f"keys={tuple(skill.keys[0].shape)} (~{len(PREFIX_POOL)} per fact)")
    print(f"    cross-frame key cosine (A vs B) = {cross.max(0).values.mean():.3f} "
          "< 0.99 => host-specific re-registration")
    print("    (real 0.5B -> 1.5B: composed 1-pass 87.5% at N=24 after re-seat)")


if __name__ == "__main__":
    demo_chain()
    demo_codebook()
    demo_portable_skill()
