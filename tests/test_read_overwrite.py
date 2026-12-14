import types

import torch
import torch.nn.functional as F

from onb.host import ONBRuntime


def _rt(b: float) -> types.SimpleNamespace:
    return types.SimpleNamespace(register_overwrite=b)


def test_overwrite_zero_is_additive_identity():
    d = torch.randn(3, 8)
    h = torch.randn(3, 8)
    reg = torch.randn(3, 4)
    out = ONBRuntime._apply_read_overwrite(_rt(0.0), d, h, reg)
    assert torch.allclose(out, d)


def test_overwrite_without_register_is_identity():
    d = torch.randn(3, 8)
    h = torch.randn(3, 8)
    out = ONBRuntime._apply_read_overwrite(_rt(1.0), d, h, None)
    assert torch.allclose(out, d)


def test_full_overwrite_replaces_base_with_norm_matched_delta():
    d = torch.randn(3, 8)
    h = torch.randn(3, 8)
    reg = torch.randn(3, 4)
    out = ONBRuntime._apply_read_overwrite(_rt(1.0), d, h, reg)
    res = h + out
    assert torch.allclose(res.norm(dim=-1), h.norm(dim=-1), atol=1e-5)
    cos = F.cosine_similarity(res, d, dim=-1)
    assert torch.allclose(cos, torch.ones_like(cos), atol=1e-5)


def test_half_overwrite_interpolates():
    d = torch.randn(3, 8)
    h = torch.randn(3, 8)
    reg = torch.randn(3, 4)
    full = ONBRuntime._apply_read_overwrite(_rt(1.0), d, h, reg)
    none = ONBRuntime._apply_read_overwrite(_rt(0.0), d, h, reg)
    half = ONBRuntime._apply_read_overwrite(_rt(0.5), d, h, reg)
    assert torch.allclose(half, 0.5 * full + 0.5 * none, atol=1e-6)
