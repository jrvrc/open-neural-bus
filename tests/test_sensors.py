import torch

from onb.sensors import PrefillSensor


def test_sensor_reads_and_gates_null():
    torch.manual_seed(0)
    n, d, k = 90, 12, 3
    y = torch.arange(n) % k
    centers = torch.eye(d)[:k] * 4.0
    X = centers[y] + 0.1 * torch.randn(n, d)
    X_null = torch.randn(8, d) - 8.0
    s = PrefillSensor.fit(X, y, X_null, labels=["a", "b", "c"], steps=300)
    acc, _ = s.accuracy(X, y)
    assert acc > 0.95
    assert not s.read(X_null)["fired"].any()
    assert s.read(X)["fired"].all()


def test_sensor_save_load(tmp_path):
    torch.manual_seed(0)
    X = torch.randn(30, 6)
    y = torch.arange(30) % 2
    s = PrefillSensor.fit(X, y, torch.randn(4, 6) - 6, labels=["x", "y"], steps=50)
    p = str(tmp_path / "s.pt")
    s.save(p)
    t = PrefillSensor.load(p)
    assert t.labels == ["x", "y"]
    assert torch.allclose(t.logits(X), s.logits(X), atol=1e-6)
