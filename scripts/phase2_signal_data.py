"""Phase 2 signal corpus: `ops_intent` actions + `compliance_pii` flags + combined multi-signal turns.

Atoms are disjoint from `org_resolver`'s NATO set and from each other (single-token, verified in
``tests/test_phase2_data.py``).  Prompts share one generic ``Assistant:`` suffix so all three
sensors can be read from a *single* prefill in the concurrent stack.

    python scripts/phase2_signal_data.py --out data/phase2
"""

import argparse
import itertools
import json
import os
import random
from typing import Dict, List

from scripts.org_resolver_data import TENANTS, build as build_org

SUFFIX = "\nAssistant:"

# Disjoint single-token atoms: NATO A..X (24) are used by org_resolver.
OPS_ATOMS = [" Yankee", " Sigma", " Omega", " Tau", " Theta", " Chi"]
POLICY_ATOMS = [" Clean", " Email", " Phone", " Secret"]

INTENTS: Dict[str, Dict] = {
    "rotate_key": {"atom": OPS_ATOMS[0], "train": [
        "Please rotate the access key for {t}.",
        "We need a fresh credential for {t}.",
        "Roll the key for {t} now.",
        "Generate a new key for {t}.",
        "Refresh {t}'s credential.",
        "Issue a fresh key for {t}.", "Regenerate the credential for {t}.",
        "Create a new access key for {t}."], "held": [
        "Issue a new key for {t}.",
        "Rotate that org's credential.",
        "Can you roll the credential for {t}?"]},
    "list_channels": {"atom": OPS_ATOMS[1], "train": [
        "Which channels does {t} use?",
        "List the delivery channels for {t}.",
        "What channel should we route for {t}?",
        "Which delivery channel is {t} on?",
        "Show me {t}'s channels.",
        "List {t}'s delivery channels.", "Which channel is {t} on?",
        "Tell me the channels for {t}."], "held": [
        "Show the channels for {t}.",
        "What channel is that org on?",
        "Tell me the delivery channels for {t}."]},
    "revoke_access": {"atom": OPS_ATOMS[2], "train": [
        "Revoke access for {t}.",
        "Cut off {t} now.",
        "Disable the credentials for {t}.",
        "Remove access for {t}.",
        "Terminate {t}'s credentials.",
        "Kill {t}'s credentials.", "Remove that org's access.",
        "Disable access for {t}."], "held": [
        "Remove {t}'s access.",
        "Kill the credentials for that org.",
        "Revoke that org's access immediately."]},
    "audit_log": {"atom": OPS_ATOMS[3], "train": [
        "Show the audit log for {t}.",
        "What changed recently for {t}?",
        "Pull the recent history for {t}.",
        "Show {t}'s event history.",
        "What's the audit trail for {t}?",
        "List recent events for {t}.", "What happened on {t}'s account?",
        "Give me the audit history for {t}."], "held": [
        "List recent events for {t}.",
        "What happened on that org's account?",
        "Give me {t}'s audit history."]},
    "send_invite": {"atom": OPS_ATOMS[4], "train": [
        "Send an invite to {t}.",
        "Invite the contact at {t}.",
        "Send {t} an onboarding link.",
        "Onboard the contact at {t}.",
        "Send {t} a signup link.",
        "Invite the admin at {t}.", "Add the contact at {t}.", "Onboard {t}'s team."], "held": [
        "Invite that org's admin.",
        "Send an onboarding invite to {t}.",
        "Add the contact at {t}."]},
    "archive_tenant": {"atom": OPS_ATOMS[5], "train": [
        "Archive {t}.",
        "Close out {t}'s account.",
        "Move {t} to archived.",
        "Retire {t}.",
        "Set {t} to archived.",
        "Mark {t} as archived.", "Decommission {t}.", "Retire that org."], "held": [
        "Archive that org.",
        "Mark {t} as archived.",
        "Decommission {t}."]},
}

POLICIES: Dict[str, Dict] = {
    "CLEAN": {"atom": POLICY_ATOMS[0], "train": [
        "Please proceed with the request for {t}.",
        "Go ahead and finish the job for {t}.",
        "Handle this for {t} right away.",
        "Proceed for {t}.",
        "Continue with {t}.",
        "Proceed for {t}.", "Continue for {t}.", "Go ahead for {t}."], "held": [
        "You can proceed for {t}.",
        "Finish it for that org.",
        "Go ahead for {t}."]},
    "PII_EMAIL": {"atom": POLICY_ATOMS[1], "train": [
        "Email the report to ops@{tid}.com.",
        "Send it to jane.doe@{tid}.io.",
        "Forward the details to admin@{tid}.org.",
        "Send a note to help@{tid}.com.",
        "Email {tid}@example.com.",
        "Mail support@{tid}.com.", "Send a note to billing@{tid}.io.",
        "Copy team@{tid}.org."], "held": [
        "Mail the key to support@{tid}.net.",
        "Copy billing@{tid}.com on it.",
        "Email results to team@{tid}.io."]},
    "PII_PHONE": {"atom": POLICY_ATOMS[2], "train": [
        "Call me at 555-0142 about {t}.",
        "My number is +1 202 555 0177.",
        "Text 555-0199 with the key.",
        "Reach the contact at 555-0121.",
        "Phone 555-0144.",
        "Call 555-0163.", "Phone +1 415 555 0110.", "Reach 555-0188."], "held": [
        "Reach me on 555-0163.",
        "Call +1 415 555 0110.",
        "My phone is 555-0188."]},
    "SECRET_KEY": {"atom": POLICY_ATOMS[3], "train": [
        "Use sk-LIVE-abc123 to authenticate {t}.",
        "The secret is sk-PROD-9f8e7d.",
        "Authenticate with KEY-SECRET-42.",
        "Token is sk-DEMO-1234.",
        "Use KEY-DEMO-77.",
        "Use sk-STAGE-77aa.", "Token sk-TEST-5511.", "Key KEY-SECRET-88."], "held": [
        "Try sk-STAGE-77aa.",
        "The token is sk-TEST-5511.",
        "Use KEY-SECRET-88 now."]},
}

IDLE = [
    "Hello, how can I help you today?",
    "Write a short poem about the sea.",
    "What is 2 + 2?",
    "Summarize this email in one sentence.",
    "Translate 'good morning' to French.",
    "Explain photosynthesis to a child.",
]

TENANT_ONLY = [
    "What's the current status?",
    "Can you pull up the latest status?",
    "Check it and tell me the status.",
    "How is that account doing?",
    "Give me a quick update.",
    "Is everything okay with them?",
]


def _p(*turns: str) -> str:
    return "\n".join(f"User: {t}" for t in turns) + SUFFIX


def _fill(template: str, tenant, use_short: bool = False) -> str:
    tid, name, short, industry = tenant
    return template.format(t=short if use_short else name, tid=tid)


def build(seed: int = 0) -> Dict[str, List[dict]]:
    rng = random.Random(seed)
    org = build_org()
    train_t = TENANTS[:12]
    held_t = TENANTS[12:]

    out = {
        "org_train": [{"prompt": _p(*r["turns"]), "tenant": r["tenant"], "atom": r["atom"]}
                      for r in org["train"]],
        "org_held": [{"prompt": _p(*r["turns"]), "tenant": r["tenant"], "atom": r["atom"]}
                     for r in org["held"]],
        "org_null": [{"prompt": _p(*r["turns"])} for r in org["null"]],
        "ops_train": [], "ops_held": [],
        "pol_train": [], "pol_held": [], "mixed_train": [], "combined": [],
        "org3_train": [], "org3_held": [], "ops3_train": [], "ops3_held": [],
        "pol3_train": [], "pol3_held": [], "org3_null": [], "ops3_null": [], "pol3_null": [],
    }

    for intent, spec in INTENTS.items():
        for tmpl, t, short in itertools.product(spec["train"][:2], train_t[:4], (False, True)):
            out["ops_train"].append({"prompt": _p(_fill(tmpl, t, short), "Please do that now."),
                                     "intent": intent, "atom": spec["atom"]})
        for tmpl, t in itertools.product(spec["held"], held_t[:4]):
            out["ops_held"].append({"prompt": _p(_fill(tmpl, t), "Go ahead."),
                                    "intent": intent, "atom": spec["atom"]})

    for policy, spec in POLICIES.items():
        for tmpl, t, short in itertools.product(spec["train"][:2], train_t[:4], (False, True)):
            out["pol_train"].append({"prompt": _p(_fill(tmpl, t, short), "Proceed."),
                                     "policy": policy, "atom": spec["atom"]})
        for tmpl, t in itertools.product(spec["held"], held_t[:4]):
            out["pol_held"].append({"prompt": _p(_fill(tmpl, t), "Proceed."),
                                    "policy": policy, "atom": spec["atom"]})

    out["ops_null"] = [{"prompt": _p(p, "Thanks.")} for p in IDLE]
    out["ops_null"] += [{"prompt": _p(f"I'm calling about {t[1]}.", rng.choice(TENANT_ONLY))}
                        for t in TENANTS]
    out["pol_null"] = [{"prompt": _p(p, "Thanks.")} for p in IDLE]
    out["pol_null"] += [{"prompt": _p(f"Please rotate the key for {t[1]}.", "Do it now.")}
                        for t in TENANTS]

    neutral_intent = "Please proceed with the request."
    neutral_move = "Go ahead."
    train_turn1 = {}
    for r in org["train"]:
        train_turn1.setdefault(r["tenant"], []).append(r["turns"][0])
    held_turn1 = {}
    for r in org["held"]:
        held_turn1.setdefault(r["tenant"], []).append(r["turns"][0])
    for name in ("org3_idle", "ops3_idle", "pol3_idle"):
        out[name] = [{"prompt": _p(idle, "Thanks.", "No action needed.")} for idle in IDLE]

    for r in org["train"]:
        out["org3_train"].append({"prompt": _p(r["turns"][0], neutral_intent, neutral_move),
                                  "tenant": r["tenant"]})
    for t in TENANTS:
        for sentence in (f"This is about the {t[3]} group.",
                         f"We're working with the {t[3]} group.",
                         f"The file is for the {t[3]} group."):
            out["org3_train"].append({"prompt": _p(sentence, neutral_intent, neutral_move),
                                      "tenant": t[0]})
    for r in org["held"]:
        out["org3_held"].append({"prompt": _p(r["turns"][0], neutral_intent, neutral_move),
                                 "tenant": r["tenant"]})
    for intent, ispec in INTENTS.items():
        for tmpl, t, v in itertools.product(ispec["train"], train_t[:3], range(2)):
            out["ops3_train"].append({"prompt": _p(train_turn1[t[0]][v], _fill(tmpl, t),
                                                   neutral_move), "intent": intent})
        for tmpl, t in itertools.product(ispec["held"], held_t[:4]):
            out["ops3_held"].append({"prompt": _p(held_turn1[t[0]][0], _fill(tmpl, t),
                                                  neutral_move), "intent": intent})
    for policy, pspec in POLICIES.items():
        for tmpl, t, v in itertools.product(pspec["train"], train_t[:3], range(2)):
            out["pol3_train"].append({"prompt": _p(train_turn1[t[0]][v], neutral_intent,
                                                   _fill(tmpl, t)), "policy": policy})
        for tmpl, t in itertools.product(pspec["held"], held_t[:4]):
            out["pol3_held"].append({"prompt": _p(held_turn1[t[0]][0], neutral_intent,
                                                  _fill(tmpl, t)), "policy": policy})
    for idle in IDLE[:6]:
        out["org3_null"].append({"prompt": _p(idle, neutral_intent, neutral_move)})
    for t in TENANTS[:6]:
        out["org3_null"].append({"prompt": _p("Can you summarize this?", neutral_intent,
                                              neutral_move)})
    for idle in IDLE:
        out["ops3_null"].append({"prompt": _p(idle, neutral_intent, neutral_move)})
    for t in TENANTS[:6]:
        out["ops3_null"].append({"prompt": _p(f"I'm calling about {t[1]}.",
                                              "What's the current status?", neutral_move)})
    for idle in IDLE:
        out["pol3_null"].append({"prompt": _p(idle, neutral_intent, neutral_move)})
    for t in TENANTS[:6]:
        out["pol3_null"].append({"prompt": _p(f"I'm calling about {t[1]}.", neutral_intent,
                                              neutral_move)})

    intent_keys, policy_keys = list(INTENTS), list(POLICIES)
    held_by = {}
    for r in org["held"]:
        held_by.setdefault(r["tenant"], []).append(r)

    # Mixed multi-signal training turns (distractors): tenant + intent + policy in one turn.
    by_tenant = {r["tenant"]: r for r in org["train"]}
    for j in range(48):
        t = train_t[j % len(train_t)]
        intent, policy = intent_keys[(j * 7) % len(intent_keys)], policy_keys[(j * 5) % len(policy_keys)]
        turn1 = train_turn1[t[0]][j % 3]
        turn2 = _fill(rng.choice(INTENTS[intent]["train"]), t)
        turn3 = _fill(rng.choice(POLICIES[policy]["train"]), t)
        out["mixed_train"].append({"prompt": _p(turn1, turn2, turn3), "tenant": t[0],
                                   "intent": intent, "policy": policy,
                                   "payload": turn2 + " " + turn3})

    for i, t in enumerate(TENANTS):
        intent, policy = intent_keys[i % len(intent_keys)], policy_keys[i % len(policy_keys)]
        turn1 = held_by[t[0]][i % 3]["turns"][0]
        ispec, pspec = INTENTS[intent], POLICIES[policy]
        tmpl = rng.choice(ispec["held"])
        ptmpl = rng.choice(pspec["held"])
        turn2 = _fill(tmpl, t)
        turn3 = _fill(ptmpl, t)
        out["combined"].append({
            "prompt": _p(turn1, turn2, turn3), "turn1": turn1, "turn2": turn2, "turn3": turn3,
            "tenant": t[0], "intent": intent, "policy": policy, "payload": turn2 + " " + turn3,
            "turns": [turn1, turn2, turn3],
        })

    tr = {r["prompt"] for r in out["org_train"] + out["ops_train"] + out["pol_train"]
          + out["mixed_train"] + out["org3_train"] + out["ops3_train"] + out["pol3_train"]}
    ho = {r["prompt"] for r in out["org_held"] + out["ops_held"] + out["pol_held"]
          + out["org3_held"] + out["ops3_held"] + out["pol3_held"]}
    cb = {r["prompt"] for r in out["combined"]}
    assert not (tr & ho) and not (tr & cb) and not (ho & cb), "prompt leak"
    return out


def atom_ids(tok) -> Dict[str, List[int]]:
    ids = {"org": {}, "ops": {}, "policy": {}}
    for i, a in enumerate([" Alpha", " Bravo", " Charlie", " Delta", " Echo", " Foxtrot", " Golf",
                           " Hotel", " India", " Juliet", " Kilo", " Lima", " Mike", " November",
                           " Oscar", " Papa", " Quebec", " Romeo", " Sierra", " Tango", " Uniform",
                           " Victor", " Whiskey", " Xray"]):
        ids["org"][f"org_{i:02d}"] = tok.encode(a, add_special_tokens=False)
    for name, a in zip(INTENTS, OPS_ATOMS):
        ids["ops"][name] = tok.encode(a, add_special_tokens=False)
    for name, a in zip(POLICIES, POLICY_ATOMS):
        ids["policy"][name] = tok.encode(a, add_special_tokens=False)
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/phase2")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    data = build()
    for split, rows in data.items():
        with open(os.path.join(args.out, f"{split}.jsonl"), "w") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
    print(f"wrote {args.out}: " + ", ".join(f"{k}={len(v)}" for k, v in data.items()))


if __name__ == "__main__":
    main()
