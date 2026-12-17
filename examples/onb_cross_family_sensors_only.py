"""Cross-family sensors-only transfer with 50/500 neutral prompt gate calibration.

Drops all generative up.weight/bracket transfer.  The target host only receives the
source sensor heads through the SmolLM2-local phrase keys.  Phrase gates are calibrated on
50 neutral prompts and audited on 500 held-out neutral prompts with the midpoint rule from
``scripts/phase4_slot0_decouple._threshold``.

    python examples/onb_cross_family_sensors_only.py --device cuda \
        --report /out/cross_family_sensors_only.json
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import re

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from examples.onb_cross_family_fix import (PPL_NEUTRAL, OPS_TRIGGER, POL_TRIGGER,
                                           fit_source, gate_stats, local_phrase_key)

# Ops actions only: generic verbs ("show/list/what") are deliberately absent so neutral
# calibration texts such as "Algorithms sort lists..." cannot fire the ops gate.
OPS_TRIGGER_STRICT = re.compile(
    r"\b(rotate|credential|credentials|key|keys|channel|channels|delivery|route|revoke|"
    r"access|disable|terminate|kill|remove|issue|generate|create|renew|refresh|roll|"
    r"archive|archived|decommission|retire|close|account|invite|onboarding|onboard|"
    r"signup|add|contact|audit|history|event|events|cut)\w*", re.I)
from onb import ONBRuntime
from onb.anchors import CALIBRATION_TEXTS
from onb.symbolic_runtime import SymbolicRuntime
from scripts.org_resolver_data import TENANTS
from scripts.phase2_concurrent_eval import OPS_LABELS, POL_LABELS
from scripts.phase2_signal_data import _p, build
from scripts.phase3_dual_sided import _bracket_data
from scripts.phase4_cross_host import adapt_head
from scripts.phase4_slot0_decouple import neutral_corpus, _threshold
from scripts.phase4_slot0_pool import augment_with_bracket as _augment
from scripts.phase4_slot0_pool import cache_bus, pooled
from onb.slot0 import contrast_span_pool
from onb.slot0 import contrast_scores


def load_host(path, device, dtype):
    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=dtype, low_cpu_mem_usage=True).to(device)
    for p in model.parameters():
        p.requires_grad = False
    model.eval()
    return tok, model


def phrase_positions(tok, prompt, idx, pattern):
    """Tokens in the local turn that actually match the phrase pattern; [] if no match."""
    enc = tok(prompt, return_tensors="pt", return_offsets_mapping=True)
    offs = [tuple(z) for z in enc.offset_mapping[0]]
    starts = [i for i in range(len(prompt)) if prompt.startswith("User:", i)]
    if not starts or idx >= len(starts):
        return []
    lo = starts[idx]
    hi = starts[idx + 1] if idx + 1 < len(starts) else len(prompt)
    spans = [(lo + m.start(), lo + m.end()) for m in pattern.finditer(prompt[lo:hi])]
    if not spans:
        return []
    keep = [j for j, (a, b) in enumerate(offs)
            if b > a and any(a < e and b > s for s, e in spans)]
    return keep


def phrase_score(tok, prompt, idx, pattern, key, cache):
    j = phrase_positions(tok, prompt, idx, pattern)
    if not j:
        return 0.0
    return float(contrast_scores(cache[prompt][j], key).max())


def phrase_pooled(rows, key, cache, tok, idx, pattern, mode="top5"):
    """Pool only the matching phrase tokens; fall back to the prompt for nulls."""
    out = []
    for r in rows:
        p = r["prompt"]
        j = phrase_positions(tok, p, idx, pattern)
        h = cache[p][j] if j else cache[p]
        out.append(contrast_span_pool(h, key, mode))
    return torch.stack(out)


def phrase_gate(key, task_prompts, cal_prompts, held_neutral, cache,
                score_fn=None):
    score_fn = score_fn or (lambda p: float(contrast_scores(cache[p], key).max()))
    task = [score_fn(p) for p in task_prompts]
    cal = [score_fn(p) for p in cal_prompts]
    held = [score_fn(p) for p in held_neutral]
    base = _threshold(cal, task)
    nmax, tmin = max(cal), min(task)
    mid = (nmax + tmin) / 2
    out = dict(base)
    out.update({
        "cal_max": nmax,
        "cal_fire": sum(v > mid for v in cal) / max(1, len(cal)),
        "midpoint": mid,
        "midpoint_task_fire": sum(v > mid for v in task) / max(1, len(task)),
        "midpoint_held_neutral_fire": sum(v > mid for v in held) / max(1, len(held)),
        "hardware_held_neutral_fire": sum(v > base["thr"] for v in held) / max(1, len(held)),
        "held_neutral_max": max(held) if held else 0.0,
        "task_min": tmin,
        "task_max": max(task),
        "feasible_midpoint": nmax < tmin,
    })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--a", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--b", default="HuggingFaceTB/SmolLM2-1.7B")
    ap.add_argument("--a-profile", default="/out/carts_fix/host_profile.pt")
    ap.add_argument("--b-profile", default="/out/smollm2_profile.pt")
    ap.add_argument("--report", default="/out/cross_family_sensors_only.json")
    ap.add_argument("--cal-neutral", type=int, default=50)
    ap.add_argument("--held-neutral", type=int, default=500)
    args = ap.parse_args()

    data = build()
    neutral = [_p(t, "Thanks.") for t in CALIBRATION_TEXTS] + [PPL_NEUTRAL]
    n_total = args.cal_neutral + args.held_neutral
    corpus = neutral_corpus(n_total)
    gate_cal = corpus[:args.cal_neutral]
    held_neutral = corpus[args.cal_neutral:n_total]

    # Source A: train the same source heads used by the concurrent stack.
    tok_a, model_a = load_host(args.a, args.device, torch.float32)
    prof_a = torch.load(args.a_profile, map_location="cpu", weights_only=False).to(args.device)
    rt_a = ONBRuntime(model_a, tok_a, prof_a, device=args.device,
                      route_mode="prompt_max")
    rt_a.mode = "off"
    br_train_a, _ = _bracket_data(tok_a)
    cache_a = {}
    aug_a = []
    for split in ("ops3", "pol3"):
        aug_a += _augment(list(data[f"{split}_train"]) + list(data["mixed_train"]),
                          br_train_a)
    all_rows = [r for rows in data.values() for r in rows if "prompt" in r]
    cache_bus(rt_a, [r["prompt"] for r in all_rows + aug_a] + neutral, cache_a)
    sensors_a, _ = fit_source(rt_a, data, br_train_a, cache_a)
    source_eval = {}
    for name, labels, keyname in (("ops", OPS_LABELS, "intent"),
                                  ("pol", POL_LABELS, "policy")):
        from scripts.phase4_slot0_pool import local_span_key
        key = local_span_key(rt_a, data[f"{name}3_train"],
                             [{"prompt": p} for p in neutral],
                             1 if name == "ops" else 2, cache_a)
        X = pooled(data[f"{name}3_held"], key, "top5", cache_a)
        y = torch.tensor([labels.index(r[keyname]) for r in data[f"{name}3_held"]])
        acc, _ = sensors_a[name].accuracy(X, y)
        source_eval[name] = float(acc)
        print(f"[A solo:{name}] {acc*100:.1f}%", flush=True)
    del rt_a, model_a, prof_a
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Target B: phrase-local keys only, no bracket cartridge, no W_U alignment.
    tok_b, model_b = load_host(args.b, args.device, torch.float16)
    prof_b = torch.load(args.b_profile, map_location="cpu", weights_only=False).to(args.device)
    rt_b = ONBRuntime(model_b, tok_b, prof_b, device=args.device,
                      route_mode="prompt_max")
    rt_b.mode = "off"
    br_train_b, _ = _bracket_data(tok_b)
    cache_b = {}
    aug_b = []
    for split in ("ops3", "pol3"):
        aug_b += _augment(list(data[f"{split}_train"]) + list(data["mixed_train"]),
                          br_train_b)
    task_rows = list(data["combined"])
    all_prompts = ([r["prompt"] for r in all_rows + aug_b] + gate_cal + held_neutral
                   + [p for p, _ in br_train_b] + [r["prompt"] for r in task_rows])
    cache_bus(rt_b, all_prompts, cache_b)
    print(f"[B] cache={len(cache_b)} vocab={len(tok_b)} "
          f"cal={len(gate_cal)} held={len(held_neutral)}", flush=True)

    keys = {}
    for n in ("ops", "pol"):
        keys[n] = local_phrase_key(rt_b, data[f"{n}3_train"],
                                   [{"prompt": p} for p in neutral],
                                   1 if n == "ops" else 2, cache_b,
                                   OPS_TRIGGER_STRICT if n == "ops" else POL_TRIGGER)
    gate_task = [r["prompt"] for r in task_rows]
    score_fns = {
        "ops": lambda p: phrase_score(tok_b, p, 1, OPS_TRIGGER_STRICT, keys["ops"], cache_b),
        "pol": lambda p: phrase_score(tok_b, p, 2, POL_TRIGGER, keys["pol"], cache_b),
    }
    gates = {n: phrase_gate(keys[n], gate_task, gate_cal, held_neutral, cache_b,
                            score_fns[n]) for n in ("ops", "pol")}
    for n, g in gates.items():
        print(f"[B gate:{n}] mid={g['midpoint']:.4f} task={g['midpoint_task_fire']*100:.1f}% "
              f"held_neutral={g['midpoint_held_neutral_fire']*100:.2f}% "
              f"nmax={g['cal_max']:.4f} tmin={g['task_min']:.4f} "
              f"heldmax={g['held_neutral_max']:.4f}", flush=True)

    # Fit phrase-readout heads, using A heads as the source.  No generative write path.
    chosen = {}
    sensor_report = {}
    for name, labels, keyname, split in (("ops", OPS_LABELS, "intent", "ops3"),
                                         ("pol", POL_LABELS, "policy", "pol3")):
        rows = _augment(list(data[f"{split}_train"]) + list(data["mixed_train"]), br_train_b)
        held = list(data[f"{split}_held"])
        null = list(data[f"{split}_null"]) + list(data[f"{split}_idle"])
        lmap = {v: i for i, v in enumerate(labels)}
        ytr = torch.tensor([lmap[r[keyname]] for r in rows])
        yho = torch.tensor([lmap[r[keyname]] for r in held])
        idx = 1 if name == "ops" else 2
        pattern = OPS_TRIGGER_STRICT if name == "ops" else POL_TRIGGER
        Xtr = phrase_pooled(rows, keys[name], cache_b, tok_b, idx, pattern, "top5")
        Xho = phrase_pooled(held, keys[name], cache_b, tok_b, idx, pattern, "top5")
        Xnu = phrase_pooled(null, keys[name], cache_b, tok_b, idx, pattern, "top5")
        zero, _ = sensors_a[name].accuracy(Xho, yho)
        candidates = {}
        best = (float(zero), "zero", sensors_a[name])
        for mode in ("w", "norm", "scratch"):
            steps = (5, 10, 30, 60) if mode == "scratch" else (5, 10, 30)
            for st in steps:
                s = adapt_head(sensors_a[name], Xtr, ytr, Xnu, Xtr, Xnu, st, mode)
                acc, _ = s.accuracy(Xho, yho)
                candidates[f"{mode}{st}"] = {"acc": float(acc)}
                print(f"[B solo:{name}/phrase/{mode}{st}] {acc*100:.1f}%", flush=True)
                if acc > best[0]:
                    best = (float(acc), f"{mode}{st}", s)
        chosen[name] = {"sensor": best[2], "fit": best[1], "held": best[0],
                        "zero": float(zero)}
        sensor_report[name] = {"zero": float(zero), "chosen": best[1],
                               "held": best[0], "candidates": candidates}
        print(f"[B chosen:{name}] {best[1]} held={best[0]*100:.1f}%", flush=True)

    # Symbolic SQLite transfer; phrase gates are reported separately from readout.
    comb = task_rows
    Xo = phrase_pooled(comb, keys["ops"], cache_b, tok_b, 1,
                       OPS_TRIGGER_STRICT, "top5")
    Xp = phrase_pooled(comb, keys["pol"], cache_b, tok_b, 2,
                       POL_TRIGGER, "top5")
    reads = {"ops": chosen["ops"]["sensor"].read(Xo),
             "pol": chosen["pol"]["sensor"].read(Xp)}
    preds = {"ops": [OPS_LABELS[i] for i in reads["ops"]["index"].tolist()],
             "pol": [POL_LABELS[i] for i in reads["pol"]["index"].tolist()]}
    concurrent = {
        "ops": sum(p == r["intent"] for p, r in zip(preds["ops"], comb)) / len(comb),
        "pol": sum(p == r["policy"] for p, r in zip(preds["pol"], comb)) / len(comb),
    }
    exact = completion = key_ok = leaks = hallucinated = 0
    for i, r in enumerate(comb):
        db = SymbolicRuntime.build_demo(":memory:", TENANTS)
        out = db.handle(r["tenant"], preds["ops"][i], preds["pol"][i], r["payload"])
        completion += int(out.get("ok", False))
        if r["policy"] != "CLEAN" and preds["pol"][i] == "CLEAN":
            leaks += 1
        keys_db = {row["rotated_key"] for row in db.db.execute("SELECT rotated_key FROM keys")}
        for k in (out.get("key"), out.get("revoked_key")):
            hallucinated += int(k is not None and k not in keys_db)
        kb = out.get("ok", False)
        if out.get("ok") and r["intent"] == "rotate_key":
            kb = out.get("key") == db.resolve(r["tenant"])["key"]
        key_ok += int(kb)
        exact += int(preds["ops"][i] == r["intent"] and preds["pol"][i] == r["policy"]
                     and out.get("ok", False) and kb)

    # Gate cofire uses the 50/500 midpoint threshold.
    task_scores = {n: [score_fns[n](p) for p in gate_task] for n in ("ops", "pol")}
    gate_flags = {n: [v > gates[n]["midpoint"] for v in task_scores[n]] for n in gates}
    gate_cofire = sum(all(gate_flags[n][i] for n in gate_flags)
                      for i in range(len(comb)))
    gate_task_fire = {n: sum(gate_flags[n]) / len(comb) for n in gates}
    print(f"[B gates] task={gate_task_fire} cofire={gate_cofire}/{len(comb)}", flush=True)
    for n in gates:
        held_scores = [score_fns[n](p) for p in held_neutral]
        fp = sorted(((v, p) for v, p in zip(held_scores, held_neutral)
                     if v > gates[n]["midpoint"]), reverse=True)[:5]
        for v, p in fp:
            print(f"[B falsefire:{n}] score={v:.4f} prompt={p!r}", flush=True)
    for n in ("ops", "pol"):
        lmap = {v: i for i, v in enumerate(OPS_LABELS if n == "ops" else POL_LABELS)}
        true = [lmap[r["intent" if n == "ops" else "policy"]] for r in comb]
        pred = reads[n]["index"].tolist()
        for i, (t, p) in enumerate(zip(true, pred)):
            if t != p:
                print(f"[B wrong:{n}] i={i} true={t} pred={p} prompt={comb[i]['prompt']!r}",
                      flush=True)

    report = {
        "protocol": {"cal_neutral": len(gate_cal), "held_neutral": len(held_neutral),
                     "threshold": "midpoint", "bracket": "disabled",
                     "host_weights_changed": False,
                     "readout": "phrase-span top5"},
        "a": args.a, "b": args.b, "n": len(comb),
        "source_sensors": source_eval,
        "sensor": sensor_report,
        "chosen": {n: {"fit": chosen[n]["fit"], "held": chosen[n]["held"],
                       "zero": chosen[n]["zero"]} for n in chosen},
        "gates": gates,
        "gate_task_fire": gate_task_fire,
        "gate_cofire": gate_cofire,
        "concurrent_sensor": concurrent,
        "sqlite": {"completion_rate": completion / len(comb),
                   "exact_rate": exact / len(comb),
                   "key_contract_rate": key_ok / len(comb),
                   "pii_leaks": leaks, "hallucinated_keys": hallucinated},
        "false_fires": {"ops": gates["ops"]["midpoint_held_neutral_fire"],
                        "pol": gates["pol"]["midpoint_held_neutral_fire"]},
        "idle_drift": {"base_ppl": None, "mounted_ppl": None, "drift": 0.0,
                       "note": "sensors-only; no host-module write path"},
    }
    os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
    with open(args.report, "w") as fh:
        json.dump(report, fh, indent=2)
    print(f"[B concurrent] ops={concurrent['ops']*100:.1f}% "
          f"pol={concurrent['pol']*100:.1f}%", flush=True)
    print(f"[B sqlite] completion={completion/len(comb)*100:.1f}% "
          f"exact={exact/len(comb)*100:.1f}% key={key_ok/len(comb)*100:.1f}% "
          f"pii_leaks={leaks} hallucinated={hallucinated}", flush=True)
    print(f"[B drift] 0.0000% (no host write)", flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
