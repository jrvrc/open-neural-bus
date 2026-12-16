import torch

from onb.align import _solve_alignment, decode_linear_map
from onb.subspaces import SlotBasis


def _basis(d, k, sigma=1.0, Q_bus=None):
    Q = torch.linalg.qr(torch.randn(d, k))[0] if Q_bus is None else Q_bus
    return SlotBasis(layer_idx=0, Q_kernel=Q, Q_bus=Q, mu_bus=torch.zeros(k),
                     R_align=torch.eye(k), sigma=sigma)


def test_full_alignment_recovers_map():
    torch.manual_seed(0)
    d, k, v = 24, 8, 64
    W = torch.randn(v, d)
    sb_t = _basis(d, k)
    B = torch.randn(k, k)
    sb_s = _basis(d, k, Q_bus=sb_t.Q_bus @ B)
    M = _solve_alignment(W, W, sb_t, sb_s, ridge=1e-8)
    J_t, J_s = W @ decode_linear_map(sb_t), W @ decode_linear_map(sb_s)
    rel = (J_s @ M - J_t).norm() / J_t.norm()
    assert float(rel) < 1e-4


def test_anchor_rows_generalize_and_shuffle_fails():
    torch.manual_seed(1)
    d, k, v = 24, 8, 128
    W = torch.randn(v, d)
    sb_t = _basis(d, k)
    B = torch.randn(k, k)
    sb_s = _basis(d, k, Q_bus=sb_t.Q_bus @ B)
    J_t, J_s = W @ decode_linear_map(sb_t), W @ decode_linear_map(sb_s)
    anchors, held = list(range(48)), list(range(48, 96))
    M = _solve_alignment(W, W, sb_t, sb_s, ridge=1e-8, teacher_row_ids=anchors,
                         student_row_ids=anchors)
    rel_held = (J_s[held] @ M - J_t[held]).norm() / J_t[held].norm()
    assert float(rel_held) < 1e-3
    perm = torch.randperm(len(anchors)).tolist()
    M_bad = _solve_alignment(W, W, sb_t, sb_s, ridge=1e-8,
                             teacher_row_ids=[anchors[i] for i in perm],
                             student_row_ids=anchors)
    rel_bad = (J_s[held] @ M_bad - J_t[held]).norm() / J_t[held].norm()
    assert float(rel_bad) > 10 * float(rel_held)
