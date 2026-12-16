import torch
import torch.nn.functional as F

from onb.sensors import PrefillSensor
from scripts.phase4_cross_host import _slice, adapt_head


def _toy():
    torch.manual_seed(0)
    d, c, n = 24, 4, 12
    centers = torch.randn(c, d) * 2
    y = torch.arange(c).repeat_interleave(n)
    X = centers[y] + 0.05 * torch.randn(c * n, d)
    G = F.normalize(X, dim=-1)
    null = centers + 4.0
    return X, y, G, null, F.normalize(null, dim=-1), d, c


def test_adapt_head_improves_and_shapes():
    X, y, G, null, Gn, d, c = _toy()
    base = PrefillSensor(weight=torch.zeros(c, d), bias=torch.zeros(c),
                         mu=X.mean(0), sd=X.std(0) + 1e-6, keys=G, gate_threshold=0.9,
                         labels=[str(i) for i in range(c)], slot="0")
    acc0, _ = base.accuracy(X, y)
    adapted = adapt_head(base, X, y, null, G, Gn, steps=20, mode="w")
    acc1, _ = adapted.accuracy(X, y)
    assert acc0 < 0.3 and acc1 > 0.95
    assert adapted.weight.shape == (c, d) and adapted.bias.shape == (c,)


def test_slice_partitions_three_turn_features():
    assert _slice(0, 30) == slice(0, 10)
    assert _slice(1, 30) == slice(10, 20)
    assert _slice(2, 30) == slice(20, 30)
