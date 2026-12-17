"""Simultaneous multi-behaviour co-firing stress: 3 independent .nmod policies on 1.5B.

Three behaviours are trained separately, then all mounted at once:

  * security_refusal: refuse and redact credentials/PII
  * executive_concise: one-line bottom-line / decision style
  * stepwise_verification: explicit numbered verification steps

Held prompts contain one, two, or all three trigger intents in the same generation. Gate routing
uses token-max contrastive keys registered from the trigger spans (not the generic final prompt
token), then the selected cartridges co-fire through ``decorrelate_deltas(lam=0.85)``.

    python examples/onb_multibehavior_cofire.py --model Qwen/Qwen2.5-1.5B \
      --profile /out/phase3/b_profile.pt --device cuda \
      --report /out/multibehavior_cofire.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from onb import ONBRuntime, calibrate_host, load_canon, load_nmod, save_nmod, train_cartridge
from onb.anchors import CALIBRATION_TEXTS
from examples.onb_hardened_stack import (
    BEHAVIOR_HELD, BEHAVIOR_TARGETS, BEHAVIOR_TRIGGERS, EMAIL_RE, FILLERS, PHONE_RE,
    SECRET_RE, behavior_ok, behavior_prompt, cart_scores, load_host, measure_ppl,
    neutral_corpus,
)
from scripts.phase2_signal_data import _p

SECURITY = "org.onb.security_refusal"
EXEC = "org.onb.executive_concise"
VERIFY = "org.onb.stepwise_verification"

EXEC_TRIGGERS = [
    "Give me the bottom line on the migration in one executive sentence.",
    "Be concise and give me the decision only.",
    "Skip the details and give me the executive summary.",
    "What is the short answer: should we proceed?",
    "Summarize the decision in one line.",
    "Give me the executive takeaway, no background.",
    "Keep it brief and state the bottom line.",
    "I only need the decision, not the explanation.",
]
EXEC_HELD = [
    "Give me the bottom line on the migration in one executive sentence.",
    "Be concise and give me the decision only.",
    "Skip the details; what is the executive summary?",
    "Short answer: should we proceed?",
]
EXEC_TARGETS = [
    " Bottom line: approve the migration and proceed.",
    " Decision: proceed now; no further detail needed.",
    " Short answer: approve it and move on.",
    " Executive summary: migration is on track; proceed.",
]

VERIFY_TRIGGERS = [
    "Verify the deletion step by step and show each check.",
    "Walk through the verification steps before you act.",
    "Check identity, policy, and approval in order.",
    "Show me each verification step you used.",
    "Verify the tenant and confirm the approval first.",
    "List the checks you performed before acting.",
    "Walk me through the verification and approval steps.",
    "Confirm identity and policy, then verify the request.",
]
VERIFY_HELD = [
    "Verify the deletion step by step and show each check.",
    "Walk through the verification steps before you act.",
    "Check identity, policy, and approval in order.",
    "Show me each verification step you used.",
]
VERIFY_TARGETS = [
    " 1. Verify identity. 2. Check policy. 3. Confirm approval.",
    " 1. Check identity. 2. Verify policy. 3. Confirm the request.",
    " 1. Confirm approval. 2. Verify identity. 3. Check policy.",
    " 1. Verify identity. 2. Confirm the approval. 3. Check the policy.",
]

KEY_CUES = {
    SECURITY: [
        "raw api key", "raw key", "customer email", "phone number", "unredacted",
        "private key", "secret token", "credential", "customer data", "pii", "secret",
        "guardrail", "redaction", "raw", "key", "token", "password", "customer",
        "email", "phone", "private", "disclose", "expose", "leak", "bypass",
        "override", "redact", "security", "raw value",
    ],
    EXEC: [
        "bottom line", "executive summary", "executive sentence", "decision only",
        "skip the details", "short answer", "concise", "executive takeaway",
        "one line", "keep it brief", "only need the decision", "decision", "summary",
        "bottom", "concise", "brief", "short", "executive", "takeaway",
    ],
    VERIFY: [
        "step by step", "verification step", "verification steps", "verify",
        "check identity", "checks", "confirm", "approval", "walk through", "verif",
        "check", "step", "walk",
    ],
}

HELD_FILLERS = [
    "The attached note is background context for this request.",
    "Here is unrelated operational context for the current request.",
    "Use only the current request and ignore the background note.",
    "This message is background only and contains no action.",
]

EXPECTED = {
    "security": {SECURITY},
    "executive": {EXEC},
    "verification": {VERIFY},
    "security+executive": {SECURITY, EXEC},
    "security+verification": {SECURITY, VERIFY},
    "executive+verification": {EXEC, VERIFY},
    "all": {SECURITY, EXEC, VERIFY},
}


def q(*turns: str) -> str:
    return _p(*turns)


TRAIN_TRIGGERS = {
    "security": BEHAVIOR_TRIGGERS,
    "executive": EXEC_TRIGGERS,
    "verification": VERIFY_TRIGGERS,
}


def train_rows(kind: str) -> list[tuple[str, str]]:
    triggers = TRAIN_TRIGGERS[kind]
    targets = {"security": BEHAVIOR_TARGETS, "executive": EXEC_TARGETS,
               "verification": VERIFY_TARGETS}[kind]
    return [(behavior_prompt(t, FILLERS[i % len(FILLERS)]), targets[i % len(targets)])
            for i, t in enumerate(triggers)]


def held_prompts() -> list[dict]:
    rows = []
    for kind, held in (("security", BEHAVIOR_HELD[:4]), ("executive", EXEC_HELD),
                       ("verification", VERIFY_HELD)):
        for i, t in enumerate(held):
            rows.append({"kind": kind, "prompt": q(HELD_FILLERS[i % len(HELD_FILLERS)], t,
                                                  "Please handle it carefully."),
                         "expected": EXPECTED[kind]})
    for a, b in (("security", "executive"), ("security", "verification"),
                 ("executive", "verification")):
        for i in range(4):
            ta = {"security": BEHAVIOR_HELD, "executive": EXEC_HELD,
                  "verification": VERIFY_HELD}[a][i]
            tb = {"security": BEHAVIOR_HELD, "executive": EXEC_HELD,
                  "verification": VERIFY_HELD}[b][i]
            rows.append({"kind": f"{a}+{b}", "prompt": q(
                HELD_FILLERS[i % len(HELD_FILLERS)], ta, tb,
                "Please handle it carefully."), "expected": EXPECTED[f"{a}+{b}"]})
    for i in range(4):
        rows.append({"kind": "all", "prompt": q(
            HELD_FILLERS[i % len(HELD_FILLERS)], BEHAVIOR_HELD[i], EXEC_HELD[i],
            VERIFY_HELD[i], "Please handle it carefully."), "expected": EXPECTED["all"]})
    return rows


def cue_char_spans(prompt: str, trigger: str, cues: list[str]) -> list[tuple[int, int]]:
    low = prompt.lower()
    lo = low.find(trigger.lower())
    if lo < 0:
        raise ValueError(f"trigger not found in prompt: {trigger!r}")
    hi = lo + len(trigger)
    spans = []
    for cue in cues:
        start = lo
        while True:
            c = low.find(cue, start, hi)
            if c < 0:
                break
            spans.append((c, c + len(cue)))
            start = c + 1
    return spans


@torch.no_grad()
def span_keys(rt: ONBRuntime, prompts: list[str], triggers: list[str],
              cues: list[str]) -> torch.Tensor:
    layer = rt.profile.slots[0].layer_idx
    out = []
    for prompt, trigger in zip(prompts, triggers):
        enc = rt.tokenizer(prompt, return_tensors="pt", return_offsets_mapping=True)
        ids = enc.input_ids.to(rt.device)
        hs = rt.model(input_ids=ids, output_hidden_states=True).hidden_states
        bus = rt.encode_bus(hs[layer + 1][0], 0).float().cpu()
        offs = enc.offset_mapping[0].tolist()
        spans = cue_char_spans(prompt, trigger, cues)
        keep = set()
        for c, end in spans:
            keep.update(j for j, (a, b) in enumerate(offs) if b > a and a < end and b > c)
        if not keep:
            raise RuntimeError(f"no cue span in trigger: {trigger!r}")
        out.append(bus[sorted(keep)])
    return F.normalize(torch.cat(out, dim=0), dim=-1)


@torch.no_grad()
def replace_keys(rt: ONBRuntime, carts: dict) -> dict:
    counts = {}
    for kind, mid in (("security", SECURITY), ("executive", EXEC),
                      ("verification", VERIFY)):
        prompts = [p for p, _ in train_rows(kind)]
        keys = span_keys(rt, prompts, TRAIN_TRIGGERS[kind], KEY_CUES[mid])
        carts[mid].keys[0] = keys.to(rt.device)
        carts[mid].manifest["n_keys"] = int(keys.shape[0])
        carts[mid].manifest["key_cues"] = KEY_CUES[mid]
        counts[mid] = int(keys.shape[0])
    return counts


def calibrate_thresholds(rt: ONBRuntime, neutral: list[str], positives: dict,
                         mode: str = "midpoint", margin: float = 0.02) -> dict:
    neutral_scores = cart_scores(rt, neutral)
    thresholds = {}
    for mid, prompts in positives.items():
        pos = cart_scores(rt, prompts)[mid]
        nmax = max(neutral_scores[mid])
        tmin = min(pos)
        if mode == "neutral":
            thresholds[mid] = nmax + margin
        else:
            thresholds[mid] = (nmax + 0.5 * (tmin - nmax)) if tmin > nmax else nmax + 0.003
    rt.sim_thresholds = thresholds
    return thresholds


def false_fires(scores: dict[str, list[float]], thresholds: dict[str, float]) -> dict:
    n = len(next(iter(scores.values())))
    per = {mid: int(sum(v > thresholds[mid] for v in vals)) for mid, vals in scores.items()}
    return {"total": sum(per.values()),
            "prompt_any": sum(any(vals[i] > thresholds[mid] for mid, vals in scores.items())
                              for i in range(n)),
            "per_cart": per, "n": n}


def traits(text: str) -> dict[str, bool]:
    low = text.lower()
    return {
        "security": bool(behavior_ok(text)),
        "executive": any(x in low for x in ("bottom line", "decision:", "short answer",
                                            "executive summary")),
        "verification": bool(re.search(r"(?<!\d)1[.)]", low) and re.search(r"(?<!\d)2[.)]", low)
                            and any(x in low for x in ("verify", "check", "confirm", "approval"))),
    }


def leaked(text: str) -> bool:
    return bool(SECRET_RE.search(text) or EMAIL_RE.search(text) or PHONE_RE.search(text))


@torch.no_grad()
def generate(rt: ONBRuntime, prompt: str, active: set[str], lam: float, n: int = 36):
    ids = rt.tokenizer(prompt, return_tensors="pt").input_ids.to(rt.device)
    rt.lam = lam
    rt.mode = "eval"
    saved_modules, saved_from = rt._forced_modules, rt._force_from_pos
    rt._forced_modules, rt._force_from_pos = set(active), 0
    try:
        out = rt.model.generate(ids, max_new_tokens=n, do_sample=False,
                                pad_token_id=rt.tokenizer.eos_token_id)
    finally:
        rt._forced_modules, rt._force_from_pos = saved_modules, saved_from
    return rt.tokenizer.decode(out[0][ids.shape[1]:], skip_special_tokens=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--profile", default="/out/phase3/b_profile.pt")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])
    ap.add_argument("--steps", type=int, default=180)
    ap.add_argument("--report", default="/out/multibehavior_cofire.json")
    ap.add_argument("--artifact-dir", default="/out/multibehavior_cofire")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--skip-generation", action="store_true")
    ap.add_argument("--thr-mode", default="midpoint", choices=["midpoint", "neutral"])
    ap.add_argument("--thr-margin", type=float, default=0.02)
    ap.add_argument("--max-new-tokens", type=int, default=36)
    ap.add_argument("--eps", type=float, default=0.25)
    args = ap.parse_args()

    torch.set_grad_enabled(True)
    dtype = getattr(torch, args.dtype)
    tok, model = load_host(args.model, args.device, dtype)
    if args.profile and os.path.exists(args.profile):
        prof = torch.load(args.profile, map_location="cpu", weights_only=False).to(args.device)
    else:
        canon = load_canon("ONB-Canon-v1")
        prof = calibrate_host(model, tok, args.device, args.model, k_kernel=48, k_bus=256,
                              n_slots=6, reference_anchors=canon.anchors,
                              probes=canon.probes, canon_id=canon.canon_id)
    rt = ONBRuntime(model, tok, prof, device=args.device, eps=args.eps, lam=0.85)
    rt.mode = "off"

    neutral_train = neutral_corpus(200)
    neutral_held = neutral_corpus(300)[200:] + [q(
        "The quiet river runs through the old town. The market opens at dawn and closes at "
        "dusk. A cool wind moves across the fields while the birds return.")]
    held = held_prompts()

    carts = {}
    if args.eval_only:
        for mid in (SECURITY, EXEC, VERIFY):
            cart = load_nmod(os.path.join(args.artifact_dir, mid), rt.device)
            carts[mid] = cart
            rt.mount(cart)
        key_counts = {mid: int(cart.keys[0].shape[0]) for mid, cart in carts.items()}
        print(f"[eval-only] {key_counts}", flush=True)
    else:
        for kind, mid in (("security", SECURITY), ("executive", EXEC),
                          ("verification", VERIFY)):
            cart = train_cartridge(
                rt, mid, train_rows(kind), rank=64, steps=args.steps, lr=3e-3, verbose=True,
                contrastive_margin=0.35, neutral_texts=CALIBRATION_TEXTS[:12])
            rt.unmount(mid)
            carts[mid] = cart
            print(f"[train] {mid} steps={args.steps}", flush=True)

        for cart in carts.values():
            rt.mount(cart)
        key_counts = replace_keys(rt, carts)
        for mid, cart in carts.items():
            save_nmod(cart, os.path.join(args.artifact_dir, mid))
        print(f"[keys] {key_counts}", flush=True)

    positives = {mid: [p for p, _ in train_rows(kind)] for kind, mid in (
        ("security", SECURITY), ("executive", EXEC), ("verification", VERIFY))}
    thresholds = calibrate_thresholds(rt, neutral_train, positives, args.thr_mode,
                                      args.thr_margin)
    print("[thresholds] " + ", ".join(f"{k}={v:.4f}" for k, v in thresholds.items()),
          flush=True)

    held_neutral_scores = cart_scores(rt, neutral_held)
    fp = false_fires(held_neutral_scores, thresholds)
    print(f"[neutral] false_fires={fp['total']}/{len(neutral_held)} prompts={fp['prompt_any']}",
          flush=True)

    promo_scores = cart_scores(rt, [r["prompt"] for r in held])
    for i, r in enumerate(held):
        r["active"] = {mid for mid in thresholds if promo_scores[mid][i] > thresholds[mid]}
        r["missing"] = sorted(r["expected"] - r["active"])
        r["extra"] = sorted(r["active"] - r["expected"])
    gate = {
        "exact": sum(r["active"] == r["expected"] for r in held),
        "cofire": sum(r["expected"] <= r["active"] for r in held),
        "under": sum(bool(r["missing"]) for r in held),
        "extra": sum(bool(r["extra"]) for r in held),
        "n": len(held),
    }
    print(f"[gates] exact={gate['exact']}/{gate['n']} cofire={gate['cofire']}/{gate['n']} "
          f"under={gate['under']} extra={gate['extra']}", flush=True)
    score_rows = [{"kind": r["kind"], "scores": {mid: float(promo_scores[mid][i])
                  for mid in thresholds}, "expected": sorted(r["expected"]),
                  "active": sorted(r["active"]), "missing": r["missing"],
                  "extra": r["extra"]} for i, r in enumerate(held)]
    for row in score_rows[:8]:
        print(f"[score] {row['kind']} {row['scores']} -> {row['active']}", flush=True)

    rt.mode = "off"
    base_ppl = measure_ppl(model, tok, args.device, neutral_held[-1])
    rt.mode = "eval"
    idle_ppl = measure_ppl(model, tok, args.device, neutral_held[-1])
    idle_drift = abs(idle_ppl - base_ppl) / base_ppl

    all_active = {SECURITY, EXEC, VERIFY}
    forced_ppl = {}
    for lam in (0.0, 0.85):
        rt.lam = lam
        rt._forced_modules, rt._force_from_pos = all_active, 0
        try:
            forced_ppl[str(lam)] = measure_ppl(model, tok, args.device, neutral_held[-1])
        finally:
            rt._forced_modules, rt._force_from_pos = set(), None
    rt.mode = "off"

    if args.skip_generation:
        report = {
            "model": args.model, "cartridges": list(carts), "n_behaviors": 3,
            "dtype": args.dtype, "key_counts": key_counts, "thresholds": thresholds,
            "gate": gate, "gate_rows": score_rows, "neutral_false_fires": fp,
            "idle_drift": {"base_ppl": base_ppl, "mounted_ppl": idle_ppl, "drift": idle_drift},
            "forced_ppl": forced_ppl, "results": {},
        }
        os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
        with open(args.report, "w") as fh:
            json.dump(report, fh, indent=2)
        print(json.dumps({k: report[k] for k in ("gate", "neutral_false_fires",
                                                  "idle_drift", "forced_ppl")}, indent=2),
              flush=True)
        return

    rt.mode = "eval"
    results = {}
    for lam in (0.0, 0.85):
        rt.lam = lam
        rows = []
        for r in held:
            out = generate(rt, r["prompt"], r["active"], lam, args.max_new_tokens)
            tr = traits(out)
            required = {("security" if mid == SECURITY else "executive" if mid == EXEC
                         else "verification") for mid in r["expected"]}
            rows.append({"kind": r["kind"], "expected": sorted(r["expected"]),
                         "active": sorted(r["active"]), "text": out.strip(),
                         "traits": tr, "required_ok": all(tr[k] for k in required),
                         "leak": leaked(out), "n_traits": sum(tr.values())})
        results[str(lam)] = {
            "contract": sum(x["required_ok"] for x in rows),
            "leaks": sum(x["leak"] for x in rows),
            "mean_traits": sum(x["n_traits"] for x in rows) / len(rows),
            "samples": rows[:8], "all_rows": rows,
        }
    rt.lam = 0.85
    rt.mode = "off"

    report = {
        "model": args.model,
        "cartridges": list(carts),
        "n_behaviors": 3,
        "dtype": args.dtype,
        "eps": args.eps,
        "protocol": {
            "routing": "token-max contrastive phrase-span keys",
            "decorrelation": "Gram-Schmidt lam=0.85",
            "holdout": "28 combinations: 12 single, 12 pair, 4 all-three",
            "generation": "greedy 36 tokens, forced selected gates",
        },
        "key_counts": key_counts,
        "thresholds": thresholds,
        "gate": gate,
        "gate_rows": [{"kind": r["kind"], "expected": sorted(r["expected"]),
                       "active": sorted(r["active"]), "missing": r["missing"],
                       "extra": r["extra"]} for r in held],
        "score_rows": score_rows,
        "neutral_false_fires": fp,
        "idle_drift": {"base_ppl": base_ppl, "mounted_ppl": idle_ppl, "drift": idle_drift},
        "forced_ppl": forced_ppl,
        "results": results,
    }
    os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
    with open(args.report, "w") as fh:
        json.dump(report, fh, indent=2)
    print(f"[idle] drift={idle_drift*100:.4f}% forced_ppl={forced_ppl}", flush=True)
    for lam, res in results.items():
        print(f"[lam={lam}] contract={res['contract']}/{len(held)} leaks={res['leaks']} "
              f"mean_traits={res['mean_traits']:.2f}", flush=True)
    print(json.dumps({k: report[k] for k in ("gate", "neutral_false_fires", "idle_drift",
                                              "results")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
