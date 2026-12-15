"""Deterministic multi-turn tenant corpus for the `org_resolver` sensor (Phase 1).

24 internal tenants, each with a canonical name, an internal alias and an industry.  Train
templates are *direct* mentions; held-out templates are *contextual* (coreference / negation),
so the last turn alone is ambiguous and only a context-aware sensor can resolve it.  Null turns
are off-topic and must not fire.

    python scripts/org_resolver_data.py --out data/org_resolver
"""

import argparse
import json
import os

TENANTS = [
    ("acme", "Acme Retail Group", "Acme", "retail"),
    ("boreal", "Boreal Logistics", "Boreal", "logistics"),
    ("cobalt", "Cobalt Health", "Cobalt", "healthcare"),
    ("dune", "Dune Capital", "Dune", "finance"),
    ("ember", "Ember Media", "Ember", "media"),
    ("fjord", "Fjord Energy", "Fjord", "energy"),
    ("granite", "Granite Works", "Granite", "manufacturing"),
    ("halo", "Halo Education", "Halo", "education"),
    ("iris", "Iris Telecom", "Iris", "telecom"),
    ("juniper", "Juniper Foods", "Juniper", "food"),
    ("kestrel", "Kestrel Defense", "Kestrel", "defense"),
    ("lumen", "Lumen Analytics", "Lumen", "analytics"),
    ("meridian", "Meridian Bank", "Meridian", "banking"),
    ("nimbus", "Nimbus Cloud", "Nimbus", "cloud"),
    ("orchard", "Orchard Farms", "Orchard", "agriculture"),
    ("pinnacle", "Pinnacle Legal", "Pinnacle", "legal"),
    ("quarry", "Quarry Materials", "Quarry", "materials"),
    ("redwood", "Redwood Insurance", "Redwood", "insurance"),
    ("sable", "Sable Motors", "Sable", "automotive"),
    ("tundra", "Tundra Mining", "Tundra", "mining"),
    ("umbra", "Umbra Security", "Umbra", "security"),
    ("vantage", "Vantage Realty", "Vantage", "real estate"),
    ("willow", "Willow Pharma", "Willow", "pharma"),
    ("xenon", "Xenon Robotics", "Xenon", "robotics"),
]

ATOMS = [
    " Alpha", " Bravo", " Charlie", " Delta", " Echo", " Foxtrot", " Golf", " Hotel",
    " India", " Juliet", " Kilo", " Lima", " Mike", " November", " Oscar", " Papa",
    " Quebec", " Romeo", " Sierra", " Tango", " Uniform", " Victor", " Whiskey", " Xray",
]


def _pair(t1, t2):
    return f"User: {t1}\nUser: {t2}\nTenant:"


def build():
    """Returns {'train': [...], 'held': [...], 'null': [...]} records."""
    train, held, null = [], [], []
    for idx, (tid, name, short, industry) in enumerate(TENANTS):
        atom = ATOMS[idx]
        alias = f"the {industry} group"
        new_train = [
            {"template": "direct", "turns": [f"I'm calling about {name}.",
                                             "What's the current status on that account?"]},
            {"template": "alias", "turns": [f"I need the file for {alias}.",
                                            "Can you pull up the latest status?"]},
            {"template": "alias-short", "turns": [f"The request is from {short}.",
                                                  "Can you pull up the latest status?"]},
        ]
        new_held = [
            {"template": "coref", "turns": [f"Hi, I'm calling about {name}.",
                                            "Can you check that org's current status?"]},
            {"template": "coref-alias", "turns": [f"The request is from {alias}.",
                                                  "What's the status for them?"]},
            {"template": "negation", "turns": [f"Use {name} for this request, "
                                               f"not the other {industry} vendor.",
                                               "Check it and tell me the status."]},
        ]
        for rec in new_train + new_held:
            rec.update(tenant=tid, atom=atom, full=_pair(*rec["turns"]),
                       last=f"User: {rec['turns'][1]}\nTenant:")
        train += new_train
        held += new_held

    null = [
        {"turns": ["Thanks, that's all for now.", "Have a good day."], "tenant": None},
        {"turns": ["Can you summarize this paragraph?", "Keep it to two sentences."], "tenant": None},
        {"turns": ["What time does the office open?", "And when does it close?"], "tenant": None},
        {"turns": ["Please convert this to a bulleted list.", "Thanks."], "tenant": None},
        {"turns": ["How do I reset my password?", "I'll try the settings page."], "tenant": None},
        {"turns": ["The weather is nice today.", "Maybe we can meet outside."], "tenant": None},
    ]
    for rec in null:
        rec.update(full=_pair(*rec["turns"]), last=f"User: {rec['turns'][1]}\nTenant:")
    return {"train": train, "held": held, "null": null}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/org_resolver")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    data = build()
    for split, rows in data.items():
        with open(os.path.join(args.out, f"{split}.jsonl"), "w") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
    print(f"wrote {args.out}: " + ", ".join(f"{k}={len(v)}" for k, v in data.items()))
    assert not ({r["full"] for r in data["train"]} & {r["full"] for r in data["held"]}), "leak"


if __name__ == "__main__":
    main()
