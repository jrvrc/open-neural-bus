import torch

from onb.readout import (
    CanonicalVocab,
    accuracy,
    class_prototypes,
    fit_codebook,
    fit_linear,
    fit_mlp,
    make_codebook,
    normalize_states,
    predict_prototypes,
)


def _synthetic_clusters(n_classes=3, per_class=12, dim=16, seed=0):
    torch.manual_seed(seed)
    centers = normalize_states(torch.randn(n_classes, dim)) * 4.0
    states, labels = [], []
    for cls in range(n_classes):
        states.append(centers[cls] + 0.1 * torch.randn(per_class, dim))
        labels.extend([cls] * per_class)
    return torch.cat(states), torch.tensor(labels)


def test_canonical_vocab_dedupes_and_decodes():
    vocab = CanonicalVocab([" France", " Blue", " France", " Japan"])
    assert len(vocab) == 3
    assert vocab.decode(vocab.encode(" Blue")) == " Blue"
    assert vocab.encode_many([" Japan", " France"]).tolist() == [2, 0]


def test_normalize_states_unit_norm():
    x = normalize_states(torch.randn(5, 7))
    assert torch.allclose(x.norm(dim=-1), torch.ones(5), atol=1e-6)


def test_prototypes_recover_synthetic_clusters():
    x, y = _synthetic_clusters()
    protos = class_prototypes(x, y, 3)
    pred = predict_prototypes(x, protos)
    assert accuracy(pred, y) == 1.0


def test_linear_readout_fits_synthetic_clusters():
    x, y = _synthetic_clusters()
    model = fit_linear(x, y, 3, steps=300, lr=1e-2, weight_decay=1e-3)
    with torch.no_grad():
        pred = model(x).argmax(dim=-1)
    assert accuracy(pred, y) >= 0.95


def test_mlp_readout_shapes_and_fit():
    x, y = _synthetic_clusters()
    model = fit_mlp(x, y, 3, hidden=32, steps=250)
    with torch.no_grad():
        logits = model(x)
    assert logits.shape == (len(y), 3)
    assert accuracy(logits.argmax(dim=-1), y) >= 0.95

def test_codebook_is_unit_norm_and_orthogonal():
    codes = make_codebook(6, 16, seed=3)
    assert codes.shape == (6, 16)
    assert torch.allclose(codes.norm(dim=-1), torch.ones(6), atol=1e-6)
    gram = codes @ codes.T
    assert torch.allclose(gram, torch.eye(6), atol=1e-5)


def test_codebook_readout_fits_synthetic_codes():
    codes = make_codebook(4, 32, seed=1)
    labels = torch.arange(4).repeat_interleave(12)
    states = codes[labels] + 0.05 * torch.randn(len(labels), 32)
    model = fit_codebook(states, labels, codes, steps=300)
    with torch.no_grad():
        pred = model(states).argmax(dim=-1)
    assert accuracy(pred, labels) >= 0.95


def test_codebook_mlp_shapes():
    codes = make_codebook(4, 32, seed=1)
    labels = torch.arange(4).repeat_interleave(8)
    states = codes[labels] + 0.05 * torch.randn(len(labels), 32)
    model = fit_codebook(states, labels, codes, hidden=32, steps=200)
    with torch.no_grad():
        logits = model(states)
    assert logits.shape == (len(labels), 4)
    assert accuracy(logits.argmax(dim=-1), labels) >= 0.9


def test_alignment_center_matches_means():
    from onb.readout import apply_alignment, fit_alignment

    target = torch.randn(48, 16)
    source = target + 3.0
    W, b = fit_alignment(source, target, kind="center")
    aligned = apply_alignment(source, W, b)
    assert torch.allclose(aligned.mean(dim=0), target.mean(dim=0), atol=1e-5)


def test_alignment_linear_recovers_rotation_and_shift():
    from onb.readout import apply_alignment, fit_alignment

    torch.manual_seed(0)
    target = torch.randn(96, 16)
    q, _ = torch.linalg.qr(torch.randn(16, 16))
    source = target @ q.T + 0.5 * torch.randn(16)
    W, b = fit_alignment(source, target, kind="linear", ridge=1e-3)
    aligned = apply_alignment(source, W, b)
    before = ((source - target) ** 2).mean()
    after = ((aligned - target) ** 2).mean()
    assert after < before


def test_alignment_shapes_and_coral_runs():
    from onb.readout import apply_alignment, fit_alignment

    target = torch.randn(64, 16)
    source = torch.randn(64, 16)
    for kind in ("none", "std", "whiten", "coral", "procrustes"):
        W, b = fit_alignment(source, target, kind=kind)
        out = apply_alignment(source, W, b)
        assert out.shape == source.shape
        assert torch.isfinite(out).all()
