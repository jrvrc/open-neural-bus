import torch

from onb.portable_interface import HostConfig, PortableMoELM
from onb.shared_readout import (
    SharedHostInterface,
    SharedReadout,
    attach_shared_readout,
    unique_parameters,
)


def _host(seed: int, d_model: int) -> PortableMoELM:
    torch.manual_seed(seed)
    return PortableMoELM(
        HostConfig(
            vocab_size=16,
            d_model=d_model,
            n_layers=1,
            n_heads=4,
            n_kv_heads=2,
            k_z=8,
            n_experts=2,
            max_len=3,
            pos="learned",
            attention="gqa",
            expert_hidden=16,
            final_readout="delta",
            hard_routing=True,
        )
    )


def test_shared_readout_is_shared_between_hosts():
    shared = SharedReadout(8, d_shared=12)
    host_a = _host(0, 16)
    host_b = _host(1, 24)
    attach_shared_readout([host_a, host_b], shared)
    assert host_a.blocks[0].interface.shared is shared
    assert host_b.blocks[0].interface.shared is shared
    assert isinstance(host_a.blocks[0].interface, SharedHostInterface)

    z = torch.randn(3, 8)
    before_a = host_a.blocks[0].interface.decode(z)
    before_b = host_b.blocks[0].interface.decode(z)
    with torch.no_grad():
        shared.proj.weight.add_(0.1)
    after_a = host_a.blocks[0].interface.decode(z)
    after_b = host_b.blocks[0].interface.decode(z)
    assert not torch.allclose(before_a, after_a)
    assert not torch.allclose(before_b, after_b)


def test_shared_readout_encode_and_decode_shapes():
    shared = SharedReadout(8, d_shared=12)
    host = _host(2, 24)
    attach_shared_readout([host], shared)
    interface = host.blocks[0].interface
    h = torch.randn(2, 3, 24)
    z = interface.encode(h)
    delta = interface.decode(z)
    assert z.shape == (2, 3, 8)
    assert delta.shape == (2, 3, 24)
    assert torch.allclose(z.norm(dim=-1), torch.ones(2, 3), atol=1e-5)


def test_unique_parameters_deduplicates_shared_readout():
    shared = SharedReadout(8, d_shared=12)
    host_a = _host(3, 16)
    host_b = _host(4, 24)
    attach_shared_readout([host_a, host_b], shared)
    params = unique_parameters([host_a, host_b])
    ids = [id(param) for param in params]
    assert len(ids) == len(set(ids))
    assert any(param is shared.proj.weight for param in params)
    assert len(params) == len(list(host_a.parameters())) + len(list(host_b.parameters())) - 2