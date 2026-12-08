"""CPU tests for the capacity/interference benchmark helpers (no model forward passes)."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

from onb.cartridge import Cartridge
from onb.host import ONBRuntime
from onb.subspaces import HostProfile, SlotBasis

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "kaggle_capacity_interference.py"
_spec = importlib.util.spec_from_file_location("cap_harness", _SCRIPT)
cap = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cap)


class _IdentityLayer(nn.Module):
    def forward(self, hidden_states, *args, **kwargs):
        return hidden_states


class _Inner(nn.Module):
    def __init__(self, n_layers):
        super().__init__()
        self.layers = nn.ModuleList([_IdentityLayer() for _ in range(n_layers)])


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab=64, d_model=8, n_layers=2):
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


class _Tok:
    def __init__(self, single=(" a", " b", " c", " red", " gold")):
        self.single = {w: i for i, w in enumerate(single)}

    def encode(self, text, add_special_tokens=False):
        if text in self.single:
            return [self.single[text]]
        return list(range(max(1, len(text))))

    def __call__(self, text, return_tensors="pt"):
        ids = [self.single.get(text[i:i + 2], 0) for i in range(0, len(text))] or [0]
        return _Batch(input_ids=torch.tensor([ids], dtype=torch.long))

    def decode(self, ids, **kwargs):
        return " a"


def _tiny_runtime(n_slots=2, d_host=8, k_bus=4):
    torch.manual_seed(0)
    Q, _ = torch.linalg.qr(torch.randn(d_host, d_host))
    slots = {
        i: SlotBasis(layer_idx=i, Q_kernel=Q[:, :2], Q_bus=Q[:, 2:2 + k_bus],
                     mu_bus=torch.zeros(k_bus), R_align=torch.eye(k_bus), sigma=1.0)
        for i in range(n_slots)
    }
    profile = HostProfile(model_name="stub", d_model=d_host, num_layers=n_slots, k_kernel=2,
                          k_bus=k_bus, slot_layers=list(range(n_slots)), slots=slots,
                          reference_anchors={}, alignment_cos={})
    return ONBRuntime(_TinyCausalLM(d_model=d_host, n_layers=n_slots), _Tok(), profile, device="cpu")


def test_measurement_functions_handle_mounted_cartridges():
    runtime = _tiny_runtime()
    for mid in ("org.test.a", "org.test.b"):
        cart = Cartridge.create(mid, k_bus=4, rank=2, n_slots=2)
        cart.keys[0] = F.normalize(torch.randn(5, 4), dim=-1)
        runtime.mount(cart)

    cap.set_calibration_on(runtime, margin_z=1.0)
    met = cap.fact_metrics(runtime, [("ab c", " a")], "org.test.a")
    assert 0.0 <= met["answer"] <= 1.0 and 0.0 <= met["route"] <= 1.0

    agg = cap.interference_metrics(runtime, [("ab c", " a", "org.test.a")])
    assert set(agg) == {"answer", "route", "top1", "crossfire"}
    assert 0.0 <= agg["crossfire"] <= 1.0

    fp = cap.neutral_fp(runtime, ["hello world", "another text"])
    assert 0.0 <= fp <= 1.0



def test_single_token_values_keeps_only_one_id_words():
    tok = _Tok([" a", " red", " gold"])
    got = cap.single_token_values(tok, ["a", "red", "zzzzz", " gold", "red"])
    assert got == [" a", " red", " gold"]


def test_build_capacity_facts_is_unique_and_uses_pool():
    values = [" a", " b", " c"]
    facts = cap.build_capacity_facts(25, values)
    assert len(facts) == 25
    prompts = [p for p, _ in facts]
    assert len(set(prompts)) == 25
    assert all(t in values for _, t in facts)


def test_build_interference_sets_are_disjoint_and_labelled():
    values = [" a", " b"]
    sets = cap.build_interference_sets(4, 5, values)
    assert set(sets) == {f"org.onb.code{i}" for i in range(4)}
    total = sum(len(v) for v in sets.values())
    assert total == 20
    all_prompts = [p for facts in sets.values() for p, _ in facts]
    assert len(all_prompts) == len(set(all_prompts)), "entity slices should be disjoint"


def test_gen_entities_are_distinct_for_large_n():
    ents = cap.gen_entities(700)
    assert len(ents) == 700
    assert len(set(ents)) == 700
