import torch
import torch.nn as nn

from onb.lora import LoRALinear, attach_lora, lora_parameters, merge_lora


def test_lora_forward_matches_formula_and_freezes_base():
    torch.manual_seed(0)
    base = nn.Linear(8, 6)
    lora = LoRALinear(base, rank=2, alpha=2.0)
    with torch.no_grad():
        lora.A.normal_()
        lora.B.normal_()
    x = torch.randn(3, 8)
    expected = base(x) + lora.scaling * ((x @ lora.A.t()) @ lora.B.t())
    assert torch.allclose(lora(x), expected, atol=1e-5)
    assert all(not p.requires_grad for p in lora.base.parameters())
    assert all(p.requires_grad for p in lora_parameters([lora]))


def test_lora_merge_is_identity_at_eval():
    torch.manual_seed(1)
    base = nn.Linear(8, 6)
    lora = LoRALinear(base, rank=2, alpha=2.0)
    with torch.no_grad():
        lora.A.normal_()
        lora.B.normal_()
    x = torch.randn(4, 8)
    before = lora(x).detach()
    merge_lora([lora])
    after = lora(x).detach()
    assert torch.allclose(before, after, atol=1e-5)


def test_attach_lora_wraps_layers():
    class Attn(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(8, 8)
            self.v_proj = nn.Linear(8, 8)
            self.k_proj = nn.Linear(8, 8)

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = Attn()

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([Block() for _ in range(2)])

    model = Model()
    loras = attach_lora(model, rank=4)
    assert len(loras) == 4  # 2 blocks x (q_proj, v_proj)
    assert isinstance(model.layers[0].self_attn.q_proj, LoRALinear)
    assert isinstance(model.layers[0].self_attn.k_proj, nn.Linear)