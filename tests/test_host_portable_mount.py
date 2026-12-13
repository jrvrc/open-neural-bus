import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from onb.host import ONBRuntime
from onb.portable_bundle import (
    PortableFFN,
    PortableMoEBundle,
    host_fingerprint,
)
from onb.portable_interface import PortableMoEBlock
from onb.subspaces import HostProfile


def _setup(layer_index: int = -1):
    torch.manual_seed(0)
    config = Qwen2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=32,
    )
    model = Qwen2ForCausalLM(config)
    model.eval()
    profile = HostProfile(
        model_name="tiny-qwen2",
        d_model=32,
        num_layers=2,
        k_kernel=4,
        k_bus=8,
        slot_layers=[],
        slots={},
        reference_anchors={},
        alignment_cos={},
    )
    runtime = ONBRuntime(model, None, profile, device="cpu")
    block = PortableMoEBlock(
        d_host=32,
        k_z=8,
        n_experts=2,
        expert_hidden=16,
        hard_routing=True,
        expert_kinds=["null", "mlp"],
    )
    bundle = PortableMoEBundle.from_block(
        block,
        host_fp=host_fingerprint(config),
        layer_index=layer_index,
    )
    return runtime, bundle


def test_mount_and_unmount_portable_ffn():
    runtime, bundle = _setup(layer_index=-1)
    layer = runtime.model.model.layers[-1]
    original = layer.mlp
    ffn = runtime.mount_portable_moe(bundle)
    assert runtime.portable_moe_mounted
    assert isinstance(layer.mlp, PortableFFN)
    assert isinstance(ffn, PortableFFN)
    ids = torch.randint(0, 64, (2, 5))
    logits = runtime.model(input_ids=ids).logits
    assert logits.shape == (2, 5, 64)
    assert torch.isfinite(logits).all()
    with pytest.raises(RuntimeError):
        runtime.mount_portable_moe(bundle)
    runtime.unmount_portable_moe()
    assert not runtime.portable_moe_mounted
    assert layer.mlp is original


def test_mount_from_directory_and_explicit_layer(tmp_path):
    runtime, bundle = _setup(layer_index=0)
    bundle.save(str(tmp_path))
    runtime.mount_portable_moe(str(tmp_path))
    assert isinstance(runtime.model.model.layers[0].mlp, PortableFFN)
    assert not isinstance(runtime.model.model.layers[1].mlp, PortableFFN)
    runtime.unmount_portable_moe()


def test_mount_rejects_bad_layer_and_adapter():
    runtime, bundle = _setup()
    with pytest.raises(IndexError):
        runtime.mount_portable_moe(bundle, layer_index=5)
    with pytest.raises(FileNotFoundError):
        runtime.mount_portable_moe(bundle, host_fp="not-a-host")
    assert not runtime.portable_moe_mounted


def test_mount_can_leave_block_trainable():
    runtime, bundle = _setup()
    ffn = runtime.mount_portable_moe(bundle, freeze=False)
    assert any(param.requires_grad for param in ffn.block.parameters())
    runtime.unmount_portable_moe()
