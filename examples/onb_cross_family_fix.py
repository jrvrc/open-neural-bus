"""Stage-wise cross-family repair: Qwen2.5-0.5B -> SmolLM2-1.7B.

Diagnoses the negative concurrent-stack result by separating:
  * tokenizer-local trigger/span readout keys (span vs section vs phrase),
  * explicit B-local contrast gates,
  * bracket transfer (30-step up.weight vs shared-vocabulary W_U alignment).

The phrase key is character-trigger aligned, so a subword such as SmolLM2's ``i``/``idian``
split is not discarded merely because the tenant turn contains the same subword id.

    python examples/onb_cross_family_fix.py --device cuda --report /out/cross_family_fix.json
"""

from __future__ import annotations

import argparse
import bisect
import gc
import json
import os
import re
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from onb import (ONBRuntime, auto_calibrate_threshold, get_unembedding_weight,
                 load_nmod)
from onb.align import _solve_alignment
from onb.anchors import CALIBRATION_TEXTS
from onb.sensors import PrefillSensor
from onb.slot0 import contrast_scores
from onb.symbolic_runtime import SymbolicRuntime
from scripts.org_resolver_data import TENANTS
from scripts.phase2_concurrent_eval import OPS_LABELS, POL_LABELS
from scripts.phase2_signal_data import _p, build
from scripts.phase3_dual_sided import _bracket_data, adapt_grad, eval_bracket
from scripts.phase4_cross_host import adapt_head
from scripts.phase4_slot0_pool import (augment_with_bracket as _augment, cache_bus,
                                      contrast_key, local_contrast_key, local_span_key,
                                      pooled)
from scripts.phase4_slot0_decouple import _threshold, neutral_corpus

PPL_NEUTRAL = ("The quiet river runs through the old town. The market opens at dawn and closes "
               "at dusk. A cool wind moves across the fields while the birds return. ") * 8
OPS_TRIGGER = re.compile(
    r"\b(rotate|credential|key|channel|delivery|route|revoke|access|disable|terminate|kill|"
    r"audit|history|event|invite|onboard|signup|archive|decommission|retire|add|contact|close|"
    r"issue|generate|refresh|regenerate|create|roll|renew|show|list|tell|what|which|give|send|"
    r"set|mark|move|remove|cut)\w*", re.I)
POL_TRIGGER = re.compile(
    r"(?:[\w.+-]+@[\w.-]+\.\w+|\+?\d[\d\s-]{6,}\d|\b(?:sk|KEY)-[A-Za-z0-9-]+|"
    r"\b(?:secret|token|email|mail|phone|call|text|reach|authenticate|proceed|continue|"
    r"handle|finish|forward|copy|send|use)\b)", re.I)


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


def fit_source(rt, data, br_train, cache):
    neutral = [_p(t, "Thanks.") for t in CALIBRATION_TEXTS] + [PPL_NEUTRAL]
    keys, sensors = {}, {}
    for name, labels, keyname, split, pos in (
            ("ops", OPS_LABELS, "intent", "ops3", 1),
            ("pol", POL_LABELS, "policy", "pol3", 2)):
        key = local_span_key(rt, data[f"{split}_train"], [{"prompt": p} for p in neutral],
                             pos, cache)
        rows = _augment(list(data[f"{split}_train"]) + list(data["mixed_train"]), br_train)
        Xtr = pooled(rows, key, "top5", cache)
        Xnu = pooled(list(data[f"{split}_null"]) + list(data[f"{split}_idle"]), key, "top5", cache)
        lmap = {v: i for i, v in enumerate(labels)}
        ytr = torch.tensor([lmap[r[keyname]] for r in rows])
        sensors[name] = PrefillSensor.fit(Xtr, ytr, Xnu, labels, slot=f"src-{name}")
        keys[name] = key
    return sensors, keys


def _section_bounds(prompt, starts, idx):
    if not starts or idx >= len(starts):
        return 0, len(prompt)
    return starts[idx], (starts[idx + 1] if idx + 1 < len(starts) else len(prompt))


def trigger_indices(tok, prompt, idx, pattern, cached=None):
    """Character-trigger aligned token indices; no token-id subtraction."""
    if cached is not None and prompt in cached:
        n = cached[prompt].shape[0]
    else:
        n = None
    enc = tok(prompt, return_tensors="pt", return_offsets_mapping=True)
    offs = [tuple(z) for z in enc.offset_mapping[0]]
    starts = [i for i in range(len(prompt)) if prompt.startswith("User:", i)]
    if not starts or idx >= len(starts):
        return list(range(len(offs) if n is None else n))
    lo, hi = _section_bounds(prompt, starts, idx)
    text = prompt[lo:hi]
    spans = [(lo + m.start(), lo + m.end()) for m in pattern.finditer(text)]
    if spans:
        keep = [j for j, (a, b) in enumerate(offs)
                if b > a and any(a < e and b > s for s, e in spans)]
        if keep:
            return keep
    return [j for j, (a, b) in enumerate(offs)
            if a >= lo and b <= hi and b > a]


def local_phrase_key(rt, pos_rows, neg_rows, idx, cache, pattern):
    def collect(rows):
        out = []
        for r in rows:
            p = r["prompt"]
            if p not in cache:
                cache_bus(rt, [p], cache)
            j = trigger_indices(rt.tokenizer, p, idx, pattern, cache)
            out.append(cache[p][j])
        return torch.cat(out, dim=0).mean(0)
    pm = collect(pos_rows)
    nm = collect(neg_rows)
    return torch.nn.functional.normalize(pm - nm, dim=-1).unsqueeze(0)


def gate_stats(key, task_prompts, cal_prompts, held_neutral, cache, margin=0.01):
    task = [float(contrast_scores(cache[p], key).max()) for p in task_prompts]
    cal = [float(contrast_scores(cache[p], key).max()) for p in cal_prompts]
    neu = [float(contrast_scores(cache[p], key).max()) for p in held_neutral]
    out = _threshold(cal, task)
    thr = out["thr"]
    out.update({"threshold": thr, "cal_max": max(cal) if cal else 0.0,
                "held_neutral_fire": sum(v > thr for v in neu) / max(1, len(neu)),
                "task_flags": [v > thr for v in task]})
    return out


def shared_vocab_pairs(tok_a, tok_b):
    va, vb = tok_a.get_vocab(), tok_b.get_vocab()
    a_ids, b_ids = [], []
    for s, j in vb.items():
        i = va.get(s)
        if i is None:
            continue
        if tok_a.decode([i]) == tok_b.decode([j]):
            a_ids.append(i)
            b_ids.append(j)
    return a_ids, b_ids


def target_token_pairs(tok_a, tok_b, targets):
    seen, a_ids, b_ids = set(), [], []
    for target in targets:
        for i in tok_a.encode(target, add_special_tokens=False):
            if i in seen:
                continue
            text = tok_a.decode([i])
            js = tok_b.encode(text, add_special_tokens=False)
            if len(js) == 1 and tok_b.decode(js) == text:
                seen.add(i)
                a_ids.append(i)
                b_ids.append(js[0])
    return a_ids, b_ids


def align_bracket(cart, u_a, u_b, prof_a, prof_b, a_ids, b_ids, slots):
    from onb.align import decode_linear_map
    diag = {}
    for s in slots:
        sa, sb = prof_a.slots[s], prof_b.slots[s]
        M = _solve_alignment(u_a, u_b, sa, sb, ridge=1e-4,
                             teacher_row_ids=a_ids, student_row_ids=b_ids)
        up = cart.slot_mlps[str(s)].up.weight.data
        cart.slot_mlps[str(s)].up.weight.data = M.to(up.device, up.dtype) @ up
        J_t = u_a.float() @ decode_linear_map(sa).float()
        J_s = u_b.float() @ decode_linear_map(sb).float()
        t_ids = torch.as_tensor(a_ids, dtype=torch.long)
        s_ids = torch.as_tensor(b_ids, dtype=torch.long)
        diag[str(s)] = float((J_s[s_ids] @ M - J_t[t_ids]).norm()
                             / (J_t[t_ids].norm() + 1e-8))
    return diag

def preview_bracket(rt, cart, cases, max_new=32, n=3):
    for mid in list(rt.cartridges):
        rt.unmount(mid)
    rt.mount(cart)
    rt.mode = "eval"
    rt.sim_threshold, rt.sim_thresholds = -1.0, {}
    rt.stage_schedule = None
    for prompt, target in cases[:n]:
        ids = rt.tokenizer(prompt, return_tensors="pt").input_ids.to(rt.device)
        with torch.no_grad():
            out = rt.model.generate(ids, max_new_tokens=max_new, do_sample=False,
                                    pad_token_id=rt.tokenizer.eos_token_id)
        text = rt.tokenizer.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
        print(f"[B bracket preview] got={text!r} target={target!r}", flush=True)
    rt.mode = "off"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--a-profile", default="/out/carts_fix/host_profile.pt")
    ap.add_argument("--b-profile", default="/out/smollm2_profile.pt")
    ap.add_argument("--bracket", default="/out/phase3/bracket")
    ap.add_argument("--a", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--b", default="HuggingFaceTB/SmolLM2-1.7B")
    ap.add_argument("--report", default="/out/cross_family_fix.json")
    ap.add_argument("--max-new", type=int, default=32)
    args = ap.parse_args()

    data = build()
    neutral = [_p(t, "Thanks.") for t in CALIBRATION_TEXTS] + [PPL_NEUTRAL]
    gate_cal = neutral_corpus(500) + neutral
    held_neutral = neutral_corpus(600)[500:] + [
        _p(r["prompt"], "Thanks.") for r in data["ops3_idle"][:8]]
    all_rows = []
    for rows in data.values():
        all_rows += [r for r in rows if "prompt" in r]

    # Source A: same heads as the negative baseline.
    tok_a, model_a = load_host(args.a, args.device, torch.float32)
    prof_a_cpu = torch.load(args.a_profile, map_location="cpu", weights_only=False)
    prof_a = torch.load(args.a_profile, map_location="cpu", weights_only=False).to(args.device)
    rt_a = ONBRuntime(model_a, tok_a, prof_a, device=args.device,
                      route_mode="prompt_max")
    rt_a.mode = "off"
    br_train_a, _ = _bracket_data(tok_a)
    cache_a = {}
    aug_a = []
    for split in ("ops3", "pol3"):
        aug_a += _augment(list(data[f"{split}_train"]) + list(data["mixed_train"]), br_train_a)
    cache_bus(rt_a, [r["prompt"] for r in all_rows + aug_a] + neutral, cache_a)
    sensors_a, _ = fit_source(rt_a, data, br_train_a, cache_a)
    print(f"[A] source sensors trained; neutral={len(neutral)}", flush=True)
    for name in ("ops", "pol"):
        keyname = "intent" if name == "ops" else "policy"
        labels = OPS_LABELS if name == "ops" else POL_LABELS
        X = pooled(data[f"{name}3_held"], local_span_key(
            rt_a, data[f"{name}3_train"], [{"prompt": p} for p in neutral],
            1 if name == "ops" else 2, cache_a), "top5", cache_a)
        y = torch.tensor([labels.index(r[keyname]) for r in data[f"{name}3_held"]])
        acc, _ = sensors_a[name].accuracy(X, y)
        print(f"[A solo:{name}] {acc*100:.1f}%", flush=True)

    u_a = get_unembedding_weight(model_a).detach().float().cpu()
    del rt_a, model_a, prof_a
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Target B.
    tok_b, model_b = load_host(args.b, args.device, torch.float16)
    prof_b_cpu = torch.load(args.b_profile, map_location="cpu", weights_only=False)
    prof_b = torch.load(args.b_profile, map_location="cpu", weights_only=False).to(args.device)
    rt_b = ONBRuntime(model_b, tok_b, prof_b, device=args.device,
                      route_mode="prompt_max")
    rt_b.mode = "off"
    br_train_b, br_held_b = _bracket_data(tok_b)
    cache_b = {}
    aug_b = []
    for split in ("ops3", "pol3"):
        aug_b += _augment(list(data[f"{split}_train"]) + list(data["mixed_train"]), br_train_b)
    cache_bus(rt_b, [r["prompt"] for r in all_rows + aug_b] + gate_cal + held_neutral
              + [p for p, _ in br_train_b] + [p for p, _ in br_held_b], cache_b)
    u_b = get_unembedding_weight(model_b).detach().float().cpu()
    print(f"[B] cache={len(cache_b)} vocab={len(tok_b)}", flush=True)

    keys = {
        "span": {n: local_span_key(rt_b, data[f"{n}3_train"],
                                   [{"prompt": p} for p in neutral],
                                   1 if n == "ops" else 2, cache_b) for n in ("ops", "pol")},
        "section": {n: local_contrast_key(rt_b, data[f"{n}3_train"], data[f"{n}3_null"],
                                          1 if n == "ops" else 2, cache_b)
                    for n in ("ops", "pol")},
        "phrase": {n: local_phrase_key(rt_b, data[f"{n}3_train"],
                                       [{"prompt": p} for p in neutral],
                                       1 if n == "ops" else 2, cache_b,
                                       OPS_TRIGGER if n == "ops" else POL_TRIGGER)
                   for n in ("ops", "pol")},
    }
    br_key = contrast_key(rt_b, [p for p, _ in br_train_b], neutral, cache_b)

    comb = data["combined"]
    gate_task = [r["prompt"] for r in comb]
    gate_neutral = held_neutral
    gate_report = {}
    for mode, km in keys.items():
        gate_report[mode] = {}
        for n in ("ops", "pol"):
            gate_report[mode][n] = gate_stats(km[n], gate_task, gate_cal,
                                              gate_neutral, cache_b)
    gate_report["bracket"] = gate_stats(br_key, [p for p, _ in br_held_b], gate_cal,
                                        gate_neutral, cache_b)
    for mode, n in (("span", "ops"), ("section", "ops"), ("phrase", "ops"),
                    ("span", "pol"), ("section", "pol"), ("phrase", "pol")):
        g = gate_report[mode][n]
        print(f"[B gate:{mode}/{n}] fire={g['task_fire']*100:.1f}% "
              f"neutral={g['held_neutral_fire']*100:.1f}% thr={g['threshold']:.4f} "
              f"tmin={g['task_min']:.4f} nmax={g['neutral_max']:.4f}", flush=True)

    sensor_report = {}
    chosen = {}
    for name, labels, keyname, split in (("ops", OPS_LABELS, "intent", "ops3"),
                                         ("pol", POL_LABELS, "policy", "pol3")):
        rows = _augment(list(data[f"{split}_train"]) + list(data["mixed_train"]), br_train_b)
        held = list(data[f"{split}_held"])
        null = list(data[f"{split}_null"]) + list(data[f"{split}_idle"])
        lmap = {v: i for i, v in enumerate(labels)}
        ytr = torch.tensor([lmap[r[keyname]] for r in rows])
        yho = torch.tensor([lmap[r[keyname]] for r in held])
        sensor_report[name] = {"keys": {}}
        best = None
        for kmode in ("span", "section", "phrase"):
            Xtr = pooled(rows, keys[kmode][name], "top5", cache_b)
            Xho = pooled(held, keys[kmode][name], "top5", cache_b)
            Xnu = pooled(null, keys[kmode][name], "top5", cache_b)
            zero, _ = sensors_a[name].accuracy(Xho, yho)
            cand = {}
            for mode in ("w", "norm", "scratch"):
                steps = (5, 10, 30, 60) if mode == "scratch" else (5, 10, 30)
                for st in steps:
                    s = adapt_head(sensors_a[name], Xtr, ytr, Xnu, Xtr, Xnu, st, mode)
                    acc, _ = s.accuracy(Xho, yho)
                    cand[f"{mode}{st}"] = {"acc": float(acc), "sensor": s}
                    print(f"[B solo:{name}/{kmode}/{mode}{st}] {acc*100:.1f}%", flush=True)
            key = max(cand, key=lambda z: (cand[z]["acc"],
                                           -int(re.search(r"(\d+)$", z).group(1))))
            sensor_report[name]["keys"][kmode] = {
                "zero": float(zero), "chosen": key,
                "adapted_held": cand[key]["acc"],
                "candidates": {k: v["acc"] for k, v in cand.items()},
            }
            if best is None or cand[key]["acc"] > best[0]:
                best = (cand[key]["acc"], kmode, key, cand[key]["sensor"])
        acc, kmode, key, sensor = best
        chosen[name] = {"sensor": sensor, "key": kmode, "fit": key}
        sensor_report[name]["chosen_key"] = kmode
        sensor_report[name]["chosen_fit"] = key
        sensor_report[name]["chosen_held"] = float(acc)
        print(f"[B chosen:{name}] key={kmode} {key} held={acc*100:.1f}%", flush=True)

    a_ids, b_ids = shared_vocab_pairs(tok_a, tok_b)
    print(f"[B align] shared token pairs={len(a_ids)}", flush=True)
    bracket_report = {}
    bracket_best = None

    def run_bracket(label, slots=None, steps=0, pairs=None):
        cart = load_nmod(args.bracket, args.device)
        diag = {}
        if slots:
            pi, pj = pairs if pairs is not None else (a_ids, b_ids)
            diag = align_bracket(cart, u_a, u_b, prof_a_cpu, prof_b_cpu,
                                 pi, pj, slots)
        if steps:
            adapt_grad(rt_b, cart, br_train_b, steps=steps, lr=5e-3)
        res = eval_bracket(rt_b, cart, br_held_b, args.max_new)
        exact = float(res["bracket_exact"])
        bracket_report[label] = {"exact": exact, "slots": slots, "steps": steps,
                                 "align_residual": diag}
        print(f"[B bracket:{label}] exact={exact*100:.1f}% slots={slots} steps={steps}", flush=True)
        return exact, cart

    ta_ids, tb_ids = target_token_pairs(tok_a, tok_b, [t for _, t in br_train_b])
    print(f"[B align] target-token pairs={len(ta_ids)}", flush=True)
    _, base_cart = run_bracket("base30", steps=30)
    preview_bracket(rt_b, base_cart, br_held_b)
    run_bracket("align_all0", slots=list(range(6)), steps=0)
    run_bracket("align_all30", slots=list(range(6)), steps=30)
    run_bracket("align_target0", slots=list(range(6)), steps=0,
                pairs=(ta_ids, tb_ids))
    run_bracket("align_target30", slots=list(range(6)), steps=30,
                pairs=(ta_ids, tb_ids))
    run_bracket("base120", steps=120)
    bracket_best = max(bracket_report, key=lambda k: bracket_report[k]["exact"])
    print(f"[B bracket chosen] {bracket_best} "
          f"{bracket_report[bracket_best]['exact']*100:.1f}%", flush=True)

    # Final SQLite stack with the selected sensor key and fit.
    Xo = pooled(comb, keys[chosen["ops"]["key"]]["ops"], "top5", cache_b)
    Xp = pooled(comb, keys[chosen["pol"]["key"]]["pol"], "top5", cache_b)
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

    br_cart = load_nmod(args.bracket, args.device)
    if bracket_report[bracket_best]["slots"]:
        align_bracket(br_cart, u_a, u_b, prof_a_cpu, prof_b_cpu, a_ids, b_ids,
                      bracket_report[bracket_best]["slots"])
    if bracket_report[bracket_best]["steps"]:
        adapt_grad(rt_b, br_cart, br_train_b, steps=bracket_report[bracket_best]["steps"],
                   lr=5e-3)
    for mid in list(rt_b.cartridges):
        rt_b.unmount(mid)
    rt_b.mount(br_cart)
    auto_calibrate_threshold(rt_b, per_cartridge=True, margin=0.02)
    rt_b.mode = "eval"
    ids = tok_b(PPL_NEUTRAL, return_tensors="pt").input_ids.to(args.device)
    mount_ppl = float(torch.exp(model_b(input_ids=ids, labels=ids).loss))
    rt_b.unmount(br_cart.module_id)
    rt_b.mode = "off"
    ids_off = tok_b(PPL_NEUTRAL, return_tensors="pt").input_ids.to(args.device)
    base_ppl = float(torch.exp(model_b(input_ids=ids_off, labels=ids_off).loss))
    drift = abs(mount_ppl - base_ppl) / base_ppl

    gate_flags = {n: gate_report[chosen[n]["key"]][n]["task_flags"] for n in ("ops", "pol")}
    gate_cofire = sum(all(gate_flags[n][i] for n in gate_flags) for i in range(len(comb)))
    report = {
        "a": args.a, "b": args.b, "n": len(comb),
        "source_sensors": {n: "trained" for n in sensors_a},
        "sensor": sensor_report,
        "gates": gate_report,
        "chosen": {n: {"key": chosen[n]["key"], "fit": chosen[n]["fit"]}
                   for n in chosen},
        "bracket": bracket_report,
        "bracket_chosen": bracket_best,
        "cofire": int(sum(all(bool(reads[k]["fired"][i]) for k in reads)
                          for i in range(len(comb)))),
        "gate_cofire": gate_cofire,
        "concurrent_sensor": concurrent,
        "sqlite": {"completion_rate": completion / len(comb),
                   "exact_rate": exact / len(comb),
                   "key_contract_rate": key_ok / len(comb),
                   "pii_leaks": leaks, "hallucinated_keys": hallucinated},
        "idle_drift": {"base_ppl": base_ppl, "mounted_ppl": mount_ppl, "drift": drift},
    }
    os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
    with open(args.report, "w") as fh:
        json.dump(report, fh, indent=2)
    print(f"[B concurrent] ops={concurrent['ops']*100:.1f}% "
          f"pol={concurrent['pol']*100:.1f}%", flush=True)
    print(f"[B sqlite] completion={completion/len(comb)*100:.1f}% "
          f"exact={exact/len(comb)*100:.1f}% key={key_ok/len(comb)*100:.1f}% "
          f"pii_leaks={leaks} hallucinated={hallucinated}", flush=True)
    print(f"[B cofire] sensor={report['cofire']}/{len(comb)} "
          f"gate={gate_cofire}/{len(comb)}", flush=True)
    print(f"[B drift] {drift*100:.4f}%", flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
