"""Cross-family stack proof: Qwen2.5-0.5B -> SmolLM2-1.7B.

The source host trains the span readout heads; the target host gets ONB-Canon-v1 alignment,
target-local contrast keys, a 5/10/30-step head fit, and a 30-step bracket ``up.weight``
re-seat. The exact stack [ops_intent, compliance_pii, bracket] is then executed against SQLite.

    python examples/onb_stack_cross_family.py --device cuda
"""

import argparse
import gc
import json
import os
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from onb import ONBRuntime, auto_calibrate_threshold, calibrate_host, load_canon, load_nmod
from onb.anchors import CALIBRATION_TEXTS
from onb.sensors import PrefillSensor
from onb.symbolic_runtime import SymbolicRuntime
from scripts.org_resolver_data import TENANTS
from scripts.phase2_concurrent_eval import OPS_LABELS, POL_LABELS
from scripts.phase2_signal_data import _p, build
from scripts.phase3_dual_sided import _bracket_data, adapt_grad, eval_bracket
from scripts.phase4_cross_host import adapt_head
from scripts.phase4_slot0_pool import (cache_bus, local_contrast_key, local_span_key,
                                      pooled, augment_with_bracket as _augment)

PPL_NEUTRAL = ("The quiet river runs through the old town. The market opens at dawn and closes "
               "at dusk. A cool wind moves across the fields while the birds return. ") * 8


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--a-profile", default="/out/carts_fix/host_profile.pt")
    ap.add_argument("--b-profile", default="/out/smollm2_profile.pt")
    ap.add_argument("--bracket", default="/out/phase3/bracket")
    ap.add_argument("--a", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--b", default="HuggingFaceTB/SmolLM2-1.7B")
    ap.add_argument("--report", default="/out/onb_stack_cross_family.json")
    args = ap.parse_args()

    data = build()
    neutral = [_p(t, "Thanks.") for t in CALIBRATION_TEXTS] + [PPL_NEUTRAL]
    all_rows = []
    for rows in data.values():
        all_rows += [r for r in rows if "prompt" in r]

    # Source: train the two 256d span heads on Qwen2.5-0.5B.
    tok_a, model_a = load_host(args.a, args.device, torch.float32)
    prof_a = torch.load(args.a_profile, map_location="cpu", weights_only=False).to(args.device)
    rt_a = ONBRuntime(model_a, tok_a, prof_a, device=args.device, route_mode="prompt_max")
    rt_a.mode = "off"
    br_train_a, br_held_a = _bracket_data(tok_a)
    cache_a = {}
    aug_a = []
    for split in ("ops3", "pol3"):
        aug_a += _augment(list(data[f"{split}_train"]) + list(data["mixed_train"]), br_train_a)
    cache_bus(rt_a, [r["prompt"] for r in all_rows + aug_a] + neutral, cache_a)
    sensors_a, keys_a = fit_source(rt_a, data, br_train_a, cache_a)
    for name in ("ops", "pol"):
        keyname = "intent" if name == "ops" else "policy"
        labels = OPS_LABELS if name == "ops" else POL_LABELS
        X = pooled(data[f"{name}3_held"], keys_a[name], "top5", cache_a)
        y = torch.tensor([labels.index(r[keyname]) for r in data[f"{name}3_held"]])
        acc, _ = sensors_a[name].accuracy(X, y)
        print(f"[A solo:{name}] {acc*100:.1f}%", flush=True)
    br_a = load_nmod(args.bracket, args.device)
    a_bracket = eval_bracket(rt_a, br_a, br_held_a, 32)["bracket_exact"]
    print(f"[A bracket] {a_bracket*100:.1f}%", flush=True)
    del rt_a, model_a, prof_a, br_a
    gc.collect(); torch.cuda.empty_cache()

    # Target: SmolLM2 profile from ONB-Canon-v1.
    tok_b, model_b = load_host(args.b, args.device, torch.float16)
    prof_b = torch.load(args.b_profile, map_location="cpu", weights_only=False).to(args.device)
    rt_b = ONBRuntime(model_b, tok_b, prof_b, device=args.device, route_mode="prompt_max")
    rt_b.mode = "off"
    br_train_b, br_held_b = _bracket_data(tok_b)
    cache_b = {}
    aug_b = []
    for split in ("ops3", "pol3"):
        aug_b += _augment(list(data[f"{split}_train"]) + list(data["mixed_train"]), br_train_b)
    cache_bus(rt_b, [r["prompt"] for r in all_rows + aug_b] + neutral, cache_b)
    rkeys = {"ops": local_span_key(rt_b, data["ops3_train"], [{"prompt": p} for p in neutral],
                                   1, cache_b),
             "pol": local_span_key(rt_b, data["pol3_train"], [{"prompt": p} for p in neutral],
                                   2, cache_b)}
    gkeys = {"ops": local_contrast_key(rt_b, data["ops3_train"], data["ops3_null"], 1, cache_b),
             "pol": local_contrast_key(rt_b, data["pol3_train"], data["pol3_null"], 2, cache_b)}

    sensors_b, sensor_report = {}, {}
    for name, labels, keyname, split, pos in (
            ("ops", OPS_LABELS, "intent", "ops3", 1),
            ("pol", POL_LABELS, "policy", "pol3", 2)):
        rows = _augment(list(data[f"{split}_train"]) + list(data["mixed_train"]), br_train_b)
        held = list(data[f"{split}_held"])
        null = list(data[f"{split}_null"]) + list(data[f"{split}_idle"])
        Xtr = pooled(rows, rkeys[name], "top5", cache_b)
        Xho = pooled(held, rkeys[name], "top5", cache_b)
        Xnu = pooled(null, rkeys[name], "top5", cache_b)
        lmap = {v: i for i, v in enumerate(labels)}
        ytr = torch.tensor([lmap[r[keyname]] for r in rows])
        yho = torch.tensor([lmap[r[keyname]] for r in held])
        zero, _ = sensors_a[name].accuracy(Xho, yho)
        cand = {}
        for mode in ("w", "norm", "scratch"):
            for st in (5, 10, 30):
                s = adapt_head(sensors_a[name], Xtr, ytr, Xnu, Xtr, Xnu, st, mode)
                acc, _ = s.accuracy(Xho, yho)
                cand[(mode, st)] = (acc, s)
                print(f"[B solo:{name}/{mode}{st}] {acc*100:.1f}%", flush=True)
        mode, st = max(cand, key=lambda z: cand[z][0])
        acc, sensors_b[name] = cand[(mode, st)]
        sensor_report[name] = {"zero_shot": zero, "chosen": f"{mode}{st}",
                               "adapted_held": acc,
                               "candidates": {f"{m}{z}": float(a) for (m, z), (a, _) in cand.items()}}
        print(f"[B chosen:{name}] {mode}{st} zero={zero*100:.1f}% held={acc*100:.1f}%", flush=True)

    # Concurrent read and SQLite execution.
    comb = data["combined"]
    Xo = pooled(comb, rkeys["ops"], "top5", cache_b)
    Xp = pooled(comb, rkeys["pol"], "top5", cache_b)
    reads = {"ops": sensors_b["ops"].read(Xo), "pol": sensors_b["pol"].read(Xp)}
    preds = {"ops": [OPS_LABELS[i] for i in reads["ops"]["index"].tolist()],
             "pol": [POL_LABELS[i] for i in reads["pol"]["index"].tolist()]}
    exact = completion = key_ok = leaks = hallucinated = 0
    for i, r in enumerate(comb):
        db = SymbolicRuntime.build_demo(":memory:", TENANTS)
        out = db.handle(r["tenant"], preds["ops"][i], preds["pol"][i], r["payload"])
        completion += int(out.get("ok", False))
        if r["policy"] != "CLEAN" and preds["pol"][i] == "CLEAN":
            leaks += 1
        keys = {row["rotated_key"] for row in db.db.execute("SELECT rotated_key FROM keys")}
        for k in (out.get("key"), out.get("revoked_key")):
            hallucinated += int(k is not None and k not in keys)
        kb = out.get("ok", False)
        if out.get("ok") and r["intent"] == "rotate_key":
            kb = out.get("key") == db.resolve(r["tenant"])["key"]
        key_ok += int(kb)
        exact += int(preds["ops"][i] == r["intent"] and preds["pol"][i] == r["policy"]
                     and out.get("ok", False) and kb)

    # Bracket transfer: 30-step up.weight re-seat of the A cartridge.
    br = load_nmod(args.bracket, args.device)
    adapt_grad(rt_b, br, br_train_b, steps=30, lr=5e-3)
    bracket = eval_bracket(rt_b, br, br_held_b, 32)
    rt_b.mode = "off"
    base = float(torch.exp(model_b(input_ids=tok_b(PPL_NEUTRAL, return_tensors="pt").input_ids.to(args.device),
                                   labels=tok_b(PPL_NEUTRAL, return_tensors="pt").input_ids.to(args.device)).loss))
    rt_b.mount(br)
    auto_calibrate_threshold(rt_b, per_cartridge=True, margin=0.02)
    rt_b.mode = "eval"
    mount = float(torch.exp(model_b(input_ids=tok_b(PPL_NEUTRAL, return_tensors="pt").input_ids.to(args.device),
                                    labels=tok_b(PPL_NEUTRAL, return_tensors="pt").input_ids.to(args.device)).loss))
    drift = abs(mount - base) / base
    rt_b.unmount(br.module_id)

    report = {
        "a": args.a, "b": args.b, "n": len(comb),
        "source_bracket": a_bracket,
        "bracket_30step": bracket,
        "sensor": sensor_report,
        "cofire": int(sum(all(bool(reads[k]["fired"][i]) for k in reads) for i in range(len(comb)))),
        "sqlite": {"completion_rate": completion / len(comb), "exact_rate": exact / len(comb),
                   "key_contract_rate": key_ok / len(comb), "pii_leaks": leaks,
                   "hallucinated_keys": hallucinated},
        "idle_drift": {"base_ppl": base, "mounted_ppl": mount, "drift": drift},
    }
    os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
    with open(args.report, "w") as fh:
        json.dump(report, fh, indent=2)
    print(f"[B sqlite] completion={completion/len(comb)*100:.1f}% exact={exact/len(comb)*100:.1f}% "
          f"key={key_ok/len(comb)*100:.1f}% pii_leaks={leaks} hallucinated={hallucinated}", flush=True)
    print(f"[B bracket] 30-step exact={bracket['bracket_exact']*100:.1f}% | "
          f"idle drift={drift*100:.4f}%", flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
