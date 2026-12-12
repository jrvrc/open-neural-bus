import torch

from onb.trainer import _soft_kl_loss


def test_soft_kl_zero_when_student_matches_teacher():
    ids = torch.tensor([1, 3, 5])
    teacher_logits = torch.tensor([2.0, 1.0, 0.0])
    student = torch.full((8,), -10.0)
    student[ids] = teacher_logits
    loss = _soft_kl_loss(student, ids, teacher_logits, temperature=2.0)
    assert loss.item() < 1e-6


def test_soft_kl_positive_and_differentiable():
    ids = torch.tensor([0, 2])
    teacher_logits = torch.tensor([5.0, 0.0])
    student = torch.zeros(4, requires_grad=True)
    loss = _soft_kl_loss(student, ids, teacher_logits, temperature=1.0)
    assert loss.item() > 0
    loss.backward()
    assert student.grad is not None
    assert student.grad.abs().sum().item() > 0
