import torch

from onb.readout import (
    CanonicalVocab,
    accuracy,
    class_prototypes,
    fit_linear,
    fit_mlp,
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