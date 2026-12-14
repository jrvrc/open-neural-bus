import tempfile

import torch
import torch.nn as nn

from onb.portable_bundle import PortableFFN, PortableMoEBundle, mount_ffn
from onb.portable_interface import HostInterface, PortableMoEBlock


def test_host_interface_encode_decode_shapes_and_unit_norm():
    hi = HostInterface(d_host=10, k_z=6)
    h = torch.randn(3, 10)
    z = hi.encode(h)
    assert z.shape == (3, 6)
    assert torch.allclose(z.norm(dim=-1), torch.ones(3), atol=1e-4)
    delta = hi.decode(z)
    assert delta.shape == h.shape
    assert hi(h, z).shape == h.shape


def test_block_two_experts_forward_and_bundle_roundtrip():
    d, k_z = 16, 8
    block = PortableMoEBlock(d_host=d, k_z=k_z, n_experts=1, expert_hidden=12)
    x = torch.randn(4, d)
    out, probs = block(x)
    assert out.shape == x.shape and probs.shape == (4, 1)

    block.add_expert(init_bias=2.0)
    assert len(block.bank) == 2 and block.n_experts == 2
    _, probs2 = block(x)
    assert probs2.shape == (4, 2)

    block.remove_expert(1)
    assert len(block.bank) == 1
    block.add_expert(init_bias=1.0)

    bundle = PortableMoEBundle.from_block(block, host_fp="fp-test", layer_index=0)
    with tempfile.TemporaryDirectory() as directory:
        bundle.save(directory)
        loaded = PortableMoEBundle.load(directory)
        rebuilt = loaded.to_block(host_fp="fp-test")
    assert rebuilt.k_z == k_z and len(rebuilt.bank) == 2
    out2, probs3 = rebuilt(x)
    assert out2.shape == x.shape and probs3.shape == (4, 2)


def test_bundle_missing_host_adapter_raises():
    block = PortableMoEBlock(d_host=8, k_z=4, n_experts=1, expert_hidden=6)
    bundle = PortableMoEBundle.from_block(block, host_fp="host-a", layer_index=0)
    with tempfile.TemporaryDirectory() as directory:
        bundle.save(directory)
        loaded = PortableMoEBundle.load(directory)
    try:
        loaded.to_block(host_fp="host-b")
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("expected FileNotFoundError for unknown host")


def test_mount_ffn_replaces_mlp_and_returns_delta():
    block = PortableMoEBlock(d_host=8, k_z=4, n_experts=1, expert_hidden=6)

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = nn.Linear(8, 8)

    layer = Layer()
    ffn = mount_ffn(layer, block)
    assert isinstance(ffn, PortableFFN)
    assert layer.mlp is ffn
    x = torch.randn(2, 8)
    assert layer.mlp(x).shape == x.shape
