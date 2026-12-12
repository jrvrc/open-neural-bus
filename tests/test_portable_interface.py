import pytest
import torch
import torch.nn.functional as F

from onb.portable_interface import (
    ExpertBank,
    HostConfig,
    HostInterface,
    PortableMoEBlock,
    PortableMoELM,
    Router,
    load_balance_loss,
    routing_summary,
)


def _small_lm(seed: int = 0, **overrides) -> PortableMoELM:
    torch.manual_seed(seed)
    config = HostConfig(
        vocab_size=12,
        d_model=16,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        k_z=8,
        n_experts=4,
        max_len=3,
        pos="sinusoidal",
        attention="gqa",
        expert_hidden=16,
        final_readout="delta",
        hard_routing=True,
    )
    for key, value in overrides.items():
        setattr(config, key, value)
    return PortableMoELM(config)


def test_interface_encode_is_unit_norm_and_shaped():
    torch.manual_seed(0)
    interface = HostInterface(32, 8)
    h = torch.randn(4, 5, 32)
    z = interface.encode(h)
    assert z.shape == (4, 5, 8)
    assert torch.allclose(z.norm(dim=-1), torch.ones(4, 5), atol=1e-5)


def test_zero_decoder_leaves_residual_unchanged():
    block = PortableMoEBlock(16, 8, 2)
    with torch.no_grad():
        block.interface.from_z.weight.zero_()
        block.interface.from_z.bias.zero_()
    h = torch.randn(3, 5, 16)
    out, probs = block(h)
    assert torch.allclose(out, h)
    assert probs.shape == (3, 5, 2)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(3, 5))


def test_hard_routing_forward_is_one_hot_and_differentiable():
    block = PortableMoEBlock(16, 8, 4, hard_routing=True)
    h = torch.randn(2, 3, 16, requires_grad=True)
    _, probs = block.route(h)
    weights = block.combine_weights(probs)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(2, 3))
    assert bool((((weights == 0) | (weights == 1)).all()))
    weights.sum().backward()
    assert block.router.proj.weight.grad is not None
    assert h.grad is not None


def test_router_add_expert_preserves_existing_rows_and_grows():
    router = Router(8, 3)
    old_weight = router.proj.weight.detach().clone()
    old_bias = router.proj.bias.detach().clone()
    router.add_expert(init_bias=-4.0)
    assert router.proj.out_features == 4
    assert torch.equal(router.proj.weight[:3], old_weight)
    assert torch.equal(router.proj.bias[:3], old_bias)
    assert torch.allclose(router.proj.bias[3], torch.tensor(-4.0))


def test_expert_bank_adds_and_mixes():
    bank = ExpertBank(8, 2, hidden=16)
    bank.add_expert()
    assert len(bank) == 3
    z = torch.randn(4, 8)
    weights = F.softmax(torch.randn(4, 3), dim=-1)
    out = bank(z, weights)
    assert out.shape == (4, 8)


def test_load_balance_loss_is_minimal_at_uniform():
    uniform = torch.full((10, 4), 0.25)
    assert torch.isclose(load_balance_loss(uniform), torch.tensor(1.0))
    collapsed = F.one_hot(torch.zeros(10, dtype=torch.long), num_classes=4).float()
    assert load_balance_loss(collapsed) > load_balance_loss(uniform)


def test_routing_summary_flattens_leading_dims():
    probs = F.softmax(torch.randn(2, 3, 5), dim=-1)
    summary = routing_summary(probs)
    assert summary["n_experts"] == 5
    assert abs(sum(summary["mean_prob"]) - 1.0) < 1e-5
    assert abs(sum(summary["hard_frac"]) - 1.0) < 1e-5
    assert 0.0 <= summary["entropy_norm"] <= 1.0


def test_transplant_copies_experts_and_gradients_are_isolated():
    host_a = _small_lm(seed=1)
    host_b = _small_lm(seed=2)
    host_b.copy_experts_from(host_a)
    for block_a, block_b in zip(host_a.blocks, host_b.blocks):
        for key, value in block_a.bank.state_dict().items():
            assert torch.equal(value, block_b.bank.state_dict()[key])

    host_b.set_trainable(host_core=False, interface=True, router=True, experts=False)
    frozen_before = [p.detach().clone() for p in host_b.blocks[0].bank.parameters()]
    interface_before = [p.detach().clone() for p in host_b.blocks[0].interface.parameters()]

    optimizer = torch.optim.SGD(host_b.trainable_parameters(), lr=0.1)
    tokens = torch.randint(0, 12, (6, 3))
    targets = torch.randint(0, 12, (6,))
    optimizer.zero_grad()
    logits, aux, _ = host_b(tokens)
    (F.cross_entropy(logits[:, -1], targets) + aux * 0.01).backward()
    optimizer.step()

    frozen_after = list(host_b.blocks[0].bank.parameters())
    interface_after = list(host_b.blocks[0].interface.parameters())
    assert all(torch.equal(before, after) for before, after in zip(frozen_before, frozen_after))
    assert any(
        not torch.equal(before, after) for before, after in zip(interface_before, interface_after)
    )


def test_copy_host_core_updates_backbone_only():
    host_a = _small_lm(seed=3)
    host_b = _small_lm(seed=4)
    host_b.copy_host_core_from(host_a)
    assert torch.equal(host_b.embed.weight, host_a.embed.weight)
    assert torch.equal(host_b.head.weight, host_a.head.weight)
    for attn_b, attn_a in zip(host_b.attn, host_a.attn):
        assert torch.equal(attn_b.q_proj.weight, attn_a.q_proj.weight)
    assert not torch.equal(
        host_b.blocks[0].bank.experts[0].net[0].weight,
        host_a.blocks[0].bank.experts[0].net[0].weight,
    )


def test_tiny_end_to_end_loss_decreases():
    torch.manual_seed(5)
    model = _small_lm(
        seed=5,
        vocab_size=8,
        d_model=16,
        k_z=8,
        n_experts=2,
        expert_hidden=16,
    )
    # Two cues, four symbols -> target = (symbol + shift[cue]) % 4.
    shifts = torch.tensor([0, 2])
    cues = torch.arange(2).repeat_interleave(4)
    symbols = torch.arange(4).repeat(2)
    tokens = torch.stack(
        [
            torch.zeros(8, dtype=torch.long),
            cues + 1,
            symbols + 1 + 2,
        ],
        dim=1,
    )
    targets = 1 + 2 + ((symbols + shifts[cues]) % 4)

    initial_logits, _, _ = model(tokens)
    initial = float(F.cross_entropy(initial_logits[:, -1], targets).item())
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-2)
    model.train()
    for _ in range(300):
        optimizer.zero_grad()
        logits, aux, _ = model(tokens)
        (F.cross_entropy(logits[:, -1], targets) + 0.01 * aux).backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        final_logits, _, _ = model(tokens)
        final = float(F.cross_entropy(final_logits[:, -1], targets).item())
    assert final < initial


def test_router_remove_expert_drops_exactly_one_logit():
    torch.manual_seed(10)
    router = Router(8, 4)
    z = torch.randn(6, 8)
    before = router(z)
    router.remove_expert(1)
    assert router.proj.out_features == 3
    assert torch.allclose(router(z), before[:, [0, 2, 3]], atol=1e-6)


def test_router_add_then_remove_roundtrips():
    torch.manual_seed(11)
    router = Router(8, 3)
    z = torch.randn(5, 8)
    before = router(z)
    router.add_expert()
    assert router.proj.out_features == 4
    router.remove_expert(3)
    assert torch.allclose(router(z), before, atol=1e-6)


def test_router_refuses_to_remove_last_expert():
    with pytest.raises(ValueError):
        Router(8, 1).remove_expert(0)
    with pytest.raises(IndexError):
        Router(8, 2).remove_expert(5)


def test_expert_bank_remove_keeps_remaining_weights():
    torch.manual_seed(12)
    bank = ExpertBank(8, 3, hidden=16)
    kept = [p.detach().clone() for p in bank.experts[2].parameters()]
    bank.remove_expert(1)
    assert len(bank) == 2
    assert all(torch.equal(a, b) for a, b in zip(kept, bank.experts[1].parameters()))
    with pytest.raises(ValueError):
        ExpertBank(8, 1).remove_expert(0)


def test_block_add_remove_roundtrip():
    torch.manual_seed(13)
    block = PortableMoEBlock(16, 8, 3, hard_routing=True)
    h = torch.randn(2, 4, 16)
    _, probs_before = block(h)
    block.add_expert()
    assert block.n_experts == 4 and len(block.bank) == 4
    _, probs_added = block(h)
    assert probs_added.shape[-1] == 4
    block.remove_expert(3)
    assert block.n_experts == 3 and len(block.bank) == 3
    _, probs_after = block(h)
    assert torch.allclose(probs_after, probs_before, atol=1e-6)


def test_model_resize_keeps_canonical_bus_shape():
    model = _small_lm(seed=14, n_experts=3)
    tokens = torch.tensor([[0, 1, 2], [0, 2, 3]])
    h = torch.randn(2, 3, 16)
    z_before = model.blocks[0].interface.encode(h)
    _, _, probs_before = model(tokens)

    model.add_expert()
    assert model.config.n_experts == 4
    assert all(
        len(block.bank) == 4 and block.router.proj.out_features == 4
        for block in model.blocks
    )
    _, _, probs_added = model(tokens)
    assert all(probs.shape[-1] == 4 for probs in probs_added)

    model.remove_expert(3)
    assert model.config.n_experts == 3
    assert all(
        len(block.bank) == 3 and block.router.proj.out_features == 3
        for block in model.blocks
    )
    _, _, probs_after = model(tokens)
    assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(probs_after, probs_before))
    assert torch.equal(z_before, model.blocks[0].interface.encode(h))
