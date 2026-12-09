import importlib.util
import os

import torch
import torch.nn.functional as F

_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "scripts", "kaggle_contrastive_transfer.py")
_spec = importlib.util.spec_from_file_location("cm_transfer", _PATH)
cm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cm)


def _rand(n, d, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, d, generator=g)


def test_contrastive_scores_match_manual_and_lambda_penalizes():
    torch.manual_seed(0)
    q = _rand(4, 8, 1)
    bank = _rand(5, 8, 2)
    neu = _rand(3, 8, 3)

    # Raw cosine (default, debias_keys=False): lambda=0 is plain max cosine.
    qc = F.normalize(q, dim=-1)
    spp = (qc @ F.normalize(bank, dim=-1).t()).max(dim=-1).values
    sneu = (qc @ F.normalize(neu, dim=-1).t()).max(dim=-1).values

    s0 = cm.contrastive_margin_scores(q, bank, neu, None, 0.0)
    assert torch.allclose(s0, spp, atol=1e-6)

    s1 = cm.contrastive_margin_scores(q, bank, neu, None, 0.5)
    assert torch.allclose(s1, spp - 0.5 * sneu, atol=1e-6)
    assert torch.all(s1 <= s0 + 1e-6)

    # Centered (debias_keys=True) is supported via ``center``.
    center = bank.mean(dim=0)
    qcc = F.normalize(q - center, dim=-1)
    spp_c = (qcc @ F.normalize(bank - center, dim=-1).t()).max(dim=-1).values
    sc = cm.contrastive_margin_scores(q, bank, neu, center, 0.0)
    assert torch.allclose(sc, spp_c, atol=1e-6)


def test_z_threshold_sits_above_95th_percentile():
    scores = torch.linspace(-1.0, 1.0, 100)
    thr = cm.z_threshold(scores, margin_z=0.0)
    mu = scores.mean()
    sd = scores.std(unbiased=False)
    assert thr == torch.quantile(scores, 0.95).item()
    assert thr > mu
    higher = cm.z_threshold(scores, margin_z=1.0)
    assert abs(higher - (thr + sd)) < 1e-4