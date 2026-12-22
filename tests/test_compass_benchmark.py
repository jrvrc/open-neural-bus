"""Leakage and determinism tests for the external Compass benchmark splits."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from examples.compass_benchmark import dataset as cds


def _external_fixtures_dir() -> Path:
    raw = os.environ.get(cds.FIXTURES_ENV)
    if not raw:
        pytest.skip(
            f"External Compass fixtures are not vendored; set {cds.FIXTURES_ENV} "
            "or pass --fixtures-dir to point at a local clone of "
            f"{cds.EXTERNAL_REPO_URL} at commit {cds.EXTERNAL_COMMIT}."
        )
    try:
        return cds.resolve_fixtures_dir(raw)
    except (RuntimeError, FileNotFoundError) as exc:
        pytest.skip(f"External Compass fixtures unavailable: {exc}")


def test_compass_missing_fixtures_fails_with_helpful_message(monkeypatch):
    monkeypatch.delenv(cds.FIXTURES_ENV, raising=False)
    with pytest.raises(RuntimeError, match=cds.FIXTURES_ENV):
        cds.load_eval_fixtures(None)


def test_compass_splits_disjoint_from_eval_and_deterministic():
    fixtures_dir = _external_fixtures_dir()
    data = cds.generate_splits(fixtures_dir)
    splits = data["splits"]
    eval_rows = [
        row for rows in data["eval"].values() for row in rows
    ]
    assert len(eval_rows) == 39
    eval_norm = {cds.normalize_text(row["text"]) for row in eval_rows}
    assert len(eval_norm) == 39
    all_fit = []
    for split_name in ("train", "validation"):
        for label in ("ACT", "ASK", "RESPOND"):
            all_fit.extend(splits[split_name][label])
    all_fit.extend(splits["calibration"]["RESPOND"])
    fit_norm = {cds.normalize_text(t) for t in all_fit}
    assert len(fit_norm) == len(all_fit)
    assert not (fit_norm & eval_norm)
    for text in fit_norm:
        for eval_text in eval_norm:
            assert eval_text not in text
    assert len(splits["train"]["ACT"]) >= 160
    assert len(splits["train"]["ASK"]) >= 160
    assert len(splits["train"]["RESPOND"]) >= 160
    assert len(splits["calibration"]["RESPOND"]) >= 200
    # Determinism.
    again = cds.generate_splits(fixtures_dir)
    assert again["splits"] == splits
