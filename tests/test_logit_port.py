import types

import torch

from onb.host import ONBRuntime


class _Emb(torch.nn.Module):
    def __init__(self, vocab: int, k: int):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(vocab, k))

    def forward(self, x):
        return x @ self.weight.T


class _Model(torch.nn.Module):
    def __init__(self, vocab: int, k: int):
        super().__init__()
        self.emb = _Emb(vocab, k)

    def get_output_embeddings(self):
        return self.emb


def _make(k=8, vocab=11, rank=4):
    model = _Model(vocab, k)
    ns = types.SimpleNamespace(
        model=model,
        profile=types.SimpleNamespace(k_bus=k),
        device="cpu",
        logit_port=None,
        logit_port_enabled=False,
        logit_port_replace=False,
        register=None,
        _logit_hook=None,
    )
    ONBRuntime.enable_logit_port(ns, rank=rank)
    with torch.no_grad():
        ns.logit_port[1].weight.normal_()
    return ns


def test_logit_port_disabled_is_identity():
    ns = _make()
    x = torch.randn(2, 5, 8)
    ns.register = torch.randn(2, 8)
    out = ns.model.emb(x)
    assert torch.allclose(out, torch.zeros_like(out))


def test_logit_port_adds_bias_only_at_last_position():
    ns = _make()
    x = torch.randn(3, 5, 8)
    reg = torch.randn(3, 8)
    ns.register = reg
    ns.logit_port_enabled = True
    out = ns.model.emb(x)
    assert torch.allclose(out[:, :-1, :], torch.zeros_like(out[:, :-1, :]))
    assert torch.allclose(out[:, -1, :], ns.logit_port(reg.float()), atol=1e-6)


def test_logit_port_replace_uses_only_register():
    ns = _make()
    ns.logit_port_replace = True
    x = torch.randn(3, 5, 8)
    reg = torch.randn(3, 8)
    ns.register = reg
    ns.logit_port_enabled = True
    out = ns.model.emb(x)
    expected = ns.logit_port(reg.float())
    assert torch.allclose(out[:, -1, :], expected, atol=1e-6)
    assert torch.allclose(out[:, :-1, :], torch.zeros_like(out[:, :-1, :]))


def test_logit_port_no_register_is_identity():
    ns = _make()
    x = torch.randn(2, 4, 8)
    ns.register = None
    ns.logit_port_enabled = True
    out = ns.model.emb(x)
    assert torch.allclose(out, torch.zeros_like(out))
