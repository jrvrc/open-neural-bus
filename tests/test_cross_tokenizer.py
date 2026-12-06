"""CPU tests for cross-tokenizer benchmark construction and family hooks."""

import torch
import torch.nn as nn

from onb.cartridge import Cartridge
from onb.cross_tokenizer import (
    CODE_POOL,
    INTERMEDIATE_POOL,
    build_cross_tokenizer_facts,
    resolve_torch_dtype,
    shared_single_token_words,
)
from onb.host import ONBRuntime
from onb.subspaces import HostProfile, SlotBasis


class _FakeTokenizer:
    def __init__(self, single_token_words):
        self.single = {" " + w for w in single_token_words}
        self.vocab_size = 128

    def encode(self, text, add_special_tokens=False):
        return [1] if text in self.single else [1, 2]


def test_resolve_torch_dtype_forces_fp32_on_cpu():
    assert resolve_torch_dtype("fp16", "cpu") is torch.float32
    assert resolve_torch_dtype("bf16", "cpu") is torch.float32
    assert resolve_torch_dtype("fp16", "cuda:0") is torch.float16
    assert resolve_torch_dtype("fp32", "cuda:0") is torch.float32
    try:
        resolve_torch_dtype("int8", "cpu")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown dtype should raise")


def test_shared_single_token_words_filters_and_excludes():
    tok = _FakeTokenizer(INTERMEDIATE_POOL[:6])
    words = shared_single_token_words([tok, tok], INTERMEDIATE_POOL, 4, exclude={INTERMEDIATE_POOL[0]})
    assert words == INTERMEDIATE_POOL[1:5]


def test_build_cross_tokenizer_facts_is_disjoint_and_aligned():
    tok_a = _FakeTokenizer(INTERMEDIATE_POOL + CODE_POOL)
    tok_b = _FakeTokenizer(INTERMEDIATE_POOL + CODE_POOL)
    facts_a, facts_b, hops, meta = build_cross_tokenizer_facts([tok_a, tok_b], n_facts=12)

    assert len(facts_a) == len(facts_b) == len(hops) == 12
    assert not set(meta["intermediates"]) & set(meta["codes"])
    for (prompt_a, target_a), (prompt_b, target_b), (hop_prompt, hop_a, hop_b) in zip(facts_a, facts_b, hops):
        assert target_a.startswith(" ")
        assert target_b.startswith(" ")
        assert prompt_b.startswith("The vault code for")
        assert hop_prompt == prompt_a
        assert hop_a == target_a.strip()
        assert hop_b == target_b.strip()
    for word in meta["intermediates"] + meta["codes"]:
        assert len(meta["target_ids"][word]) == 2


def test_build_cross_tokenizer_facts_raises_when_pool_too_small():
    tok = _FakeTokenizer(INTERMEDIATE_POOL[:3])
    try:
        build_cross_tokenizer_facts([tok], n_facts=12)
    except ValueError as exc:
        assert "Not enough shared single-token words" in str(exc)
    else:
        raise AssertionError("expected ValueError for a too-small shared vocabulary")


class _ParallelNeoXLayer(nn.Module):
    """Mimics GPTNeoX parallel attention/MLP blocks, which return (hidden, cache)."""

    def forward(self, hidden_states, *args, **kwargs):
        return (hidden_states, None)


class _NeoXInner(nn.Module):
    def __init__(self, n_layers):
        super().__init__()
        self.gpt_neox = nn.Module()
        self.gpt_neox.layers = nn.ModuleList([_ParallelNeoXLayer() for _ in range(n_layers)])


def _neox_profile(n_slots=2, d_host=8, k_bus=4):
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
    return HostProfile(
        model_name="neox-stub",
        d_model=d_host,
        num_layers=n_slots,
        k_kernel=2,
        k_bus=k_bus,
        slot_layers=list(range(n_slots)),
        slots=slots,
        reference_anchors={},
        alignment_cos={},
    )


def test_runtime_applies_slot_on_parallel_tuple_output():
    model = _NeoXInner(n_layers=2)
    runtime = ONBRuntime(model, None, _neox_profile(), device="cpu")
    cart = Cartridge.create("org.test.parallel", k_bus=4, rank=2, n_slots=2)
    runtime.mount(cart)
    runtime.train_module_id = "org.test.parallel"
    runtime.mode = "train"

    h = torch.randn(1, 3, 8)
    try:
        out = model.gpt_neox.layers[0](h)
        assert isinstance(out, tuple)
        assert out[0].shape == h.shape
        assert out[1] is None
    finally:
        runtime.detach()