"""CPU tests for architecture-agnostic decoder-layer resolution."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from onb.arch import get_hidden_layers, get_hidden_size, get_num_layers
from onb.host import ONBRuntime
from onb.subspaces import HostProfile, SlotBasis


class _Layer(nn.Module):
    def forward(self, hidden_states, *args, **kwargs):
        return hidden_states


def _stack(n):
    return nn.ModuleList([_Layer() for _ in range(n)])


class _Inner(nn.Module):
    def __init__(self, n, attr):
        super().__init__()
        setattr(self, attr, _stack(n))


class _Llama(nn.Module):
    def __init__(self, n=4, d=8):
        super().__init__()
        self.model = _Inner(n, "layers")
        self.config = SimpleNamespace(num_hidden_layers=n, hidden_size=d)


class _GPT2(nn.Module):
    def __init__(self, n=4, d=8):
        super().__init__()
        self.transformer = _Inner(n, "h")
        self.config = SimpleNamespace(n_layer=n, n_embd=d)


class _NeoX(nn.Module):
    def __init__(self, n=4, d=8):
        super().__init__()
        self.gpt_neox = _Inner(n, "layers")
        self.config = SimpleNamespace(num_hidden_layers=n, hidden_size=d)


class _OPT(nn.Module):
    def __init__(self, n=4, d=8):
        super().__init__()
        self.model = nn.Module()
        self.model.decoder = _Inner(n, "layers")
        self.config = SimpleNamespace(num_hidden_layers=n, hidden_size=d)


class _MPT(nn.Module):
    def __init__(self, n=4, d=8):
        super().__init__()
        self.transformer = _Inner(n, "blocks")
        self.config = SimpleNamespace(n_layers=n, d_model=d)


class _Bare(nn.Module):
    def __init__(self, n=4, d=8):
        super().__init__()
        self.layers = _stack(n)
        self.config = SimpleNamespace()


@pytest.mark.parametrize(
    "model, expected_path",
    [
        (_Llama(), "model.layers"),
        (_GPT2(), "transformer.h"),
        (_NeoX(), "gpt_neox.layers"),
        (_OPT(), "model.decoder.layers"),
        (_MPT(), "transformer.blocks"),
        (_Bare(), "layers"),
    ],
)
def test_resolves_common_hierarchies(model, expected_path):
    expected = model
    for attr in expected_path.split("."):
        expected = getattr(expected, attr)
    assert get_hidden_layers(model) is expected
    assert len(get_hidden_layers(model)) == 4


@pytest.mark.parametrize("model, n, d", [(_Llama(6, 32), 6, 32), (_GPT2(3, 16), 3, 16), (_MPT(5, 12), 5, 12)])
def test_reads_config_dimensions(model, n, d):
    assert get_num_layers(model) == n
    assert get_hidden_size(model) == d


def test_falls_back_to_layer_stack_without_config_attrs():
    model = _Llama(7, 8)
    model.config = SimpleNamespace()
    assert get_num_layers(model) == 7
    with pytest.raises(AttributeError):
        get_hidden_size(model)


def test_unsupported_hierarchy_raises():
    class _Unknown(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(num_hidden_layers=4, hidden_size=8)

    with pytest.raises(AttributeError, match="Could not locate decoder layers"):
        get_hidden_layers(_Unknown())


def test_runtime_attaches_hooks_through_resolver_on_gpt2_layout():
    model = _GPT2(n=4, d=8)
    torch.manual_seed(0)
    Q, _ = torch.linalg.qr(torch.randn(8, 8))
    slots = {
        i: SlotBasis(
            layer_idx=i,
            Q_kernel=Q[:, :2],
            Q_bus=Q[:, 2:6],
            mu_bus=torch.zeros(4),
            R_align=torch.eye(4),
            sigma=1.0,
        )
        for i in range(2)
    }
    profile = HostProfile(
        model_name="gpt2-stub",
        d_model=8,
        num_layers=4,
        k_kernel=2,
        k_bus=4,
        slot_layers=[0, 1],
        slots=slots,
        reference_anchors={},
        alignment_cos={},
    )
    runtime = ONBRuntime(model, None, profile, device="cpu")
    try:
        assert len(runtime._hooks) == 2
    finally:
        runtime.detach()
        assert runtime._hooks == []