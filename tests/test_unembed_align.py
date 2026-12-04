"""CPU tests for closed-form unembedding alignment."""

import torch
import torch.nn as nn

from onb.align import _solve_alignment, align_cartridge_unembedding, decode_linear_map, get_unembedding_weight
from onb.cartridge import Cartridge
from onb.subspaces import HostProfile, SlotBasis


class _TinyLM(nn.Module):
    def __init__(self, vocab: int, d_model: int):
        super().__init__()
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def get_output_embeddings(self):
        return self.lm_head


def _make_profile(d_model: int, k_bus: int, n_slots: int = 2) -> HostProfile:
    torch.manual_seed(d_model)
    Q, _ = torch.linalg.qr(torch.randn(d_model, d_model))
    R, _ = torch.linalg.qr(torch.randn(k_bus, k_bus))
    slots = {
        i: SlotBasis(
            layer_idx=i,
            Q_kernel=Q[:, :k_bus],
            Q_bus=Q[:, k_bus : 2 * k_bus],
            mu_bus=torch.zeros(k_bus),
            R_align=R,
            sigma=0.5 + 0.1 * i,
        )
        for i in range(n_slots)
    }
    return HostProfile(
        model_name=f"stub-{d_model}",
        d_model=d_model,
        num_layers=n_slots,
        k_kernel=k_bus,
        k_bus=k_bus,
        slot_layers=list(range(n_slots)),
        slots=slots,
        reference_anchors={},
        alignment_cos={},
    )


def _snapshot(cart: Cartridge):
    down = {k: m.down.weight.detach().clone() for k, m in cart.slot_mlps.items()}
    up = {k: m.up.weight.detach().clone() for k, m in cart.slot_mlps.items()}
    keys = {k: v.detach().clone() for k, v in cart.keys.items()}
    return down, up, keys


def test_get_unembedding_and_decode_map_shapes():
    model = _TinyLM(vocab=16, d_model=8)
    assert get_unembedding_weight(model) is model.lm_head.weight

    profile = _make_profile(d_model=8, k_bus=4)
    L = decode_linear_map(profile.slots[0], gain=1.0)
    assert L.shape == (8, 4)


def test_alignment_solves_teacher_student_logit_map():
    torch.manual_seed(0)
    k_bus = 4
    teacher_profile = _make_profile(d_model=8, k_bus=k_bus)
    student_profile = _make_profile(d_model=12, k_bus=k_bus)
    # Square (exactly solvable) system: vocab == k_bus.
    teacher_model = _TinyLM(vocab=4, d_model=8)
    student_model = _TinyLM(vocab=4, d_model=12)

    L_t = decode_linear_map(teacher_profile.slots[0])
    L_s = decode_linear_map(student_profile.slots[0])
    J_t = teacher_model.lm_head.weight.data @ L_t
    J_s = student_model.lm_head.weight.data @ L_s

    M = _solve_alignment(teacher_model.lm_head.weight.data, student_model.lm_head.weight.data,
                         teacher_profile.slots[0], student_profile.slots[0], ridge=1e-8)
    residual = (J_s @ M - J_t).norm() / J_t.norm()
    assert residual < 0.05, f"alignment residual too high: {residual}"


def test_align_cartridge_only_changes_up_weights():
    torch.manual_seed(1)
    k_bus, rank = 4, 2
    teacher_profile = _make_profile(d_model=8, k_bus=k_bus)
    student_profile = _make_profile(d_model=12, k_bus=k_bus)
    teacher_model = _TinyLM(vocab=16, d_model=8)
    student_model = _TinyLM(vocab=16, d_model=12)

    cart = Cartridge.create("org.test.align", k_bus=k_bus, rank=rank, n_slots=2)
    for module in cart.slot_mlps.values():
        nn.init.normal_(module.up.weight, std=0.2)
    cart.keys[0] = torch.nn.functional.normalize(torch.randn(3, k_bus), dim=-1)
    down0, up0, keys0 = _snapshot(cart)

    align_cartridge_unembedding(cart, teacher_profile, student_profile, teacher_model, student_model)

    for k, module in cart.slot_mlps.items():
        assert torch.equal(module.down.weight, down0[k])
        assert not torch.equal(module.up.weight, up0[k])
    assert torch.equal(cart.keys[0], keys0[0])


def test_alignment_rejects_vocab_mismatch():
    teacher_profile = _make_profile(d_model=8, k_bus=4)
    student_profile = _make_profile(d_model=12, k_bus=4)
    teacher_model = _TinyLM(vocab=16, d_model=8)
    student_model = _TinyLM(vocab=8, d_model=12)
    cart = Cartridge.create("org.test.align", k_bus=4, rank=2, n_slots=2)

    try:
        align_cartridge_unembedding(cart, teacher_profile, student_profile, teacher_model, student_model)
    except ValueError as exc:
        assert "vocab mismatch" in str(exc)
    else:
        raise AssertionError("Expected ValueError on vocab mismatch")

def test_tall_logit_system_best_fit_residual_is_bounded():
    """With vocab >> k_bus the system is usually inconsistent; best fit must beat the zero map."""
    torch.manual_seed(2)
    k_bus = 4
    teacher_profile = _make_profile(d_model=8, k_bus=k_bus)
    student_profile = _make_profile(d_model=12, k_bus=k_bus)
    teacher_model = _TinyLM(vocab=32, d_model=8)
    student_model = _TinyLM(vocab=32, d_model=12)

    M = _solve_alignment(teacher_model.lm_head.weight.data, student_model.lm_head.weight.data,
                         teacher_profile.slots[0], student_profile.slots[0], ridge=1e-6)
    J_t = teacher_model.lm_head.weight.data @ decode_linear_map(teacher_profile.slots[0])
    J_s = student_model.lm_head.weight.data @ decode_linear_map(student_profile.slots[0])
    rel = float((J_s @ M - J_t).norm() / J_t.norm())
    assert 0.0 <= rel <= 1.0 + 1e-4, rel
