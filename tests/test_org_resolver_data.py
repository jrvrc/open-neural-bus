from scripts.org_resolver_data import ATOMS, TENANTS, build


def test_counts_and_no_leak():
    d = build()
    n = len(TENANTS)
    assert len(d["train"]) == 3 * n and len(d["held"]) == 3 * n and len(d["null"]) == 6
    assert not ({r["full"] for r in d["train"]} & {r["full"] for r in d["held"]})
    assert len({r["atom"] for r in d["train"]}) == n


def test_contextual_held_templates():
    d = build()
    assert {r["template"] for r in d["held"]} == {"coref", "coref-alias", "negation"}
    assert all(r["tenant"] is None for r in d["null"])
    assert len(ATOMS) >= len(TENANTS)
