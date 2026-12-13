import json
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from onb.portable_bundle import (
    BUNDLE_FORMAT,
    PortableFFN,
    PortableMoEBundle,
    PortableMoEConfig,
    calibrate_router,
    host_fingerprint,
    mount_ffn,
)
from onb.portable_interface import (
    ExpertBank,
    HostInterface,
    NullExpert,
    PortableMoEBlock,
    Router,
)


def _block(seed: int = 0, kinds=("null", "mlp")) -> PortableMoEBlock:
    torch.manual_seed(seed)
    block = PortableMoEBlock(
        d_host=16,
        k_z=8,
        n_experts=len(kinds),
        expert_hidden=16,
        hard_routing=True,
        expert_kinds=list(kinds),
    )
    with torch.no_grad():
        for param in block.router.parameters():
            param.normal_(0.0, 0.1)
        for expert in block.bank.experts:
            for param in expert.parameters():
                param.normal_(0.0, 0.1)
        for param in block.interface.parameters():
            param.normal_(0.0, 0.1)
    return block


def test_null_expert_is_noop():
    block = _block(kinds=("null",))
    h = torch.randn(2, 3, 16)
    out, probs = block(h)
    assert torch.allclose(out, h)
    assert probs.shape == (2, 3, 1)


def test_expert_bank_kinds_and_resize():
    bank = ExpertBank(8, 2, hidden=16, kinds=["null", "mlp"])
    assert bank.kinds == ["null", "mlp"]
    assert isinstance(bank.experts[0], NullExpert)
    bank.add_expert(kind="null")
    assert bank.kinds == ["null", "mlp", "null"]
    assert len(bank) == 3
    bank.remove_expert(0)
    assert bank.kinds == ["mlp", "null"]
    assert len(bank) == 2
    z = torch.randn(4, 8)
    weights = torch.full((4, 2), 0.5)
    out = bank(z, weights)
    assert out.shape == (4, 8)
    assert torch.isfinite(out).all()
    with pytest.raises(ValueError):
        ExpertBank(8, 1, kinds=["bogus"])


def test_bundle_roundtrip_and_adapter_selection(tmp_path):
    block = _block()
    with torch.no_grad():
        block.router.proj.bias.copy_(torch.tensor([-10.0, 10.0]))
    bundle = PortableMoEBundle.from_block(block, host_fp="hostA")
    adapter_b = HostInterface(16, 8)
    torch.manual_seed(123)
    with torch.no_grad():
        for param in adapter_b.parameters():
            param.normal_(0.0, 0.2)
    bundle.add_adapter("hostB", adapter_b)
    assert bundle.config.expert_kinds == ["null", "mlp"]
    assert bundle.adapter_fingerprints == ["hostA", "hostB"]
    bundle.save(str(tmp_path))

    loaded = PortableMoEBundle.load(str(tmp_path))
    assert loaded.adapter_fingerprints == ["hostA", "hostB"]
    block_a = loaded.to_block("hostA")
    h = torch.randn(2, 5, 16)
    out0, _ = block(h)
    out_a, _ = block_a(h)
    assert torch.allclose(out_a, out0, atol=1e-6)

    block_b = loaded.to_block("hostB")
    out_b, _ = block_b(h)
    assert not torch.allclose(out_a, out_b, atol=1e-4)
    assert torch.allclose(
        loaded.to_block("hostA").interface.norm.weight,
        block.interface.norm.weight,
    )


def test_bundle_rejects_missing_and_ambiguous_adapters(tmp_path):
    block = _block()
    single = PortableMoEBundle.from_block(block, host_fp="only")
    single.save(str(tmp_path / "single"))
    loaded_single = PortableMoEBundle.load(str(tmp_path / "single"))
    assert loaded_single.to_block().interface.d_host == 16

    multiple = PortableMoEBundle.from_block(block, host_fp="hostA")
    multiple.add_adapter("hostB", HostInterface(16, 8))
    multiple.save(str(tmp_path / "multiple"))
    loaded_multiple = PortableMoEBundle.load(str(tmp_path / "multiple"))
    with pytest.raises(ValueError):
        loaded_multiple.to_block()
    with pytest.raises(FileNotFoundError):
        loaded_multiple.to_block("missing")


def test_bundle_null_only_roundtrip(tmp_path):
    block = _block(kinds=("null",))
    bundle = PortableMoEBundle.from_block(block, host_fp="hostA")
    bundle.save(str(tmp_path))
    loaded = PortableMoEBundle.load(str(tmp_path)).to_block("hostA")
    h = torch.randn(2, 4, 16)
    out, _ = loaded(h)
    assert torch.allclose(out, h)


def test_calibrate_router_separable():
    block = _block()
    router = Router(8, 2)
    with torch.no_grad():
        router.proj.weight.zero_()
        router.proj.bias.zero_()
        router.proj.weight[1, 0] = 1.0
    block.router = router
    z_neutral = torch.zeros(4, 8)
    z_task = torch.ones(4, 8)
    info = calibrate_router(block, z_neutral, z_task)
    assert info["separable"] is True
    assert info["bias_shift"] == pytest.approx(0.5)
    assert (router(z_neutral).argmax(dim=-1) == 0).all()
    assert (router(z_task).argmax(dim=-1) == 1).all()


def test_calibrate_router_not_separable():
    block = _block()
    router = Router(8, 2)
    with torch.no_grad():
        router.proj.weight.zero_()
        router.proj.bias.zero_()
    block.router = router
    z = torch.zeros(4, 8)
    info = calibrate_router(block, z, z)
    assert info["separable"] is False
    assert "bias_shift" not in info
    assert torch.equal(router.proj.bias, torch.zeros_like(router.proj.bias))


def test_host_fingerprint():
    hf = SimpleNamespace(
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=32,
    )
    assert host_fingerprint(hf) == "d16-L2-H4-KV2-V32"
    tiny = SimpleNamespace(d_model=16, n_layers=2, n_heads=4, n_kv_heads=2, vocab_size=32)
    assert host_fingerprint(tiny) == "d16-L2-H4-KV2-V32"
    with pytest.raises(ValueError):
        host_fingerprint(SimpleNamespace())


def test_mount_ffn_freezes_and_returns_delta():
    class DummyLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = nn.Identity()

    block = _block()
    layer = DummyLayer()
    ffn = mount_ffn(layer, block, freeze=True)
    assert isinstance(ffn, PortableFFN)
    assert isinstance(layer.mlp, PortableFFN)
    assert all(not param.requires_grad for param in block.parameters())
    x = torch.randn(2, 3, 16)
    delta = ffn(x)
    assert delta.shape == (2, 3, 16)


def test_config_validation_and_bad_format(tmp_path):
    config = PortableMoEConfig(
        d_host=16,
        k_z=8,
        n_experts=2,
        expert_kinds=["null", "mlp"],
        adapters=["hostA"],
    )
    config.validate()
    assert PortableMoEConfig.from_dict(config.to_dict()).to_dict() == config.to_dict()
    with pytest.raises(ValueError):
        PortableMoEConfig(d_host=16, k_z=8, n_experts=2, format="bad").validate()
    with pytest.raises(ValueError):
        PortableMoEConfig(d_host=16, k_z=8, n_experts=2, expert_kinds=["null"]).validate()

    (tmp_path / "bus.json").write_text(
        json.dumps(
            {
                "format": "bad",
                "version": 0,
                "d_host": 16,
                "k_z": 8,
                "n_experts": 2,
            }
        )
    )
    with pytest.raises(ValueError):
        PortableMoEBundle.load(str(tmp_path))
