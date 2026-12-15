from scripts.phase2_signal_data import (INTENTS, OPS_ATOMS, POLICY_ATOMS, POLICIES, SUFFIX,
                                        atom_ids, build)


class _Tok:
    def encode(self, text, add_special_tokens=False):
        return [abs(hash(text)) % 100000]


def test_no_prompt_leak_and_shapes():
    d = build()
    tr = {r["prompt"] for r in d["org_train"] + d["ops_train"] + d["pol_train"]}
    ho = {r["prompt"] for r in d["org_held"] + d["ops_held"] + d["pol_held"]}
    cb = {r["prompt"] for r in d["combined"]}
    assert not (tr & ho) and not (tr & cb) and not (ho & cb)
    assert d["combined"] and all("intent" in r and "policy" in r for r in d["combined"])
    assert all(r["prompt"].endswith(SUFFIX) for r in d["combined"])


def test_atoms_disjoint():
    assert len(set(OPS_ATOMS)) == len(INTENTS) == 6
    assert len(set(POLICY_ATOMS)) == len(POLICIES) == 4
    assert not (set(OPS_ATOMS) & set(POLICY_ATOMS))


def test_atom_ids_are_single_token_and_disjoint():
    ids = atom_ids(_Tok())
    flat = [tuple(v) for grp in ids.values() for v in grp.values()]
    assert len(flat) == len(set(flat)), "atom token ids collide"
    assert all(len(v) == 1 for grp in ids.values() for v in grp.values())
