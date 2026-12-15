import types

import torch

from onb.host import ONBRuntime
from onb.workspace import update_workspace


class _MLP:
    def __call__(self, h, register=None):
        if register is None:
            return h
        return register.expand_as(h)


def test_update_addnorm_and_replace():
    w_in = torch.tensor([[1.0, 0.0]])
    w_out = torch.tensor([[0.0, 1.0]])
    add = update_workspace(w_in, w_out, "addnorm", alpha=1.0)
    assert torch.allclose(add, torch.tensor([[0.7071, 0.7071]]), atol=1e-3)
    rep = update_workspace(w_in, w_out, "replace")
    assert torch.allclose(rep, w_out)


def test_update_none_paths():
    w = torch.tensor([[1.0, 0.0]])
    assert update_workspace(w, None) is w
    assert torch.allclose(update_workspace(None, w), w)


def test_mlp_delta_query_only_leaves_prefix_unchanged():
    ns = types.SimpleNamespace(workspace_query_only=True)
    h = torch.arange(2 * 4 * 3, dtype=torch.float32).reshape(2, 4, 3)
    reg = torch.full((2, 3), 9.0)
    out = ONBRuntime._mlp_delta_ws(ns, _MLP(), h, reg)
    assert torch.allclose(out[:, :-1, :], h[:, :-1, :])
    assert torch.allclose(out[:, -1, :], reg)


def test_mlp_delta_all_positions_broadcasts():
    ns = types.SimpleNamespace(workspace_query_only=False)
    h = torch.zeros(2, 4, 3)
    reg = torch.full((2, 3), 7.0)
    out = ONBRuntime._mlp_delta_ws(ns, _MLP(), h, reg)
    assert torch.allclose(out, reg.unsqueeze(1).expand(-1, 4, -1))
