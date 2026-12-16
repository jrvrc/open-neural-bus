from scripts.phase4_hybrid import pick_threshold


def test_pick_threshold_closes_neutral_and_keeps_task_margin():
    r = pick_threshold([0.50, 0.55], [0.80, 0.90])
    assert r["thr"] > r["neutral_max"]
    assert r["thr"] <= r["task_min"] - 0.02
    assert r["feasible"] and r["margin"] >= 0.02


def test_pick_threshold_infeasible_stays_closed():
    r = pick_threshold([0.80, 0.82], [0.81, 0.83])
    assert r["thr"] > r["neutral_max"]
    assert not r["feasible"] and r["margin"] < 0.02
