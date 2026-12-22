"""Leakage and determinism tests for the external Compass benchmark splits."""

from __future__ import annotations

from examples.compass_benchmark import dataset as cds


def test_compass_splits_disjoint_from_eval_and_deterministic():
    data = cds.generate_splits()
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
    again = cds.generate_splits()
    assert again["splits"] == splits
