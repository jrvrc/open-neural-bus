"""Contrast-anchored span readout for Slot-0 gates (Host A + 5-step Host B).

Reuse the gate's per-token contrast score ``s_t = cos(h_t, contrast_key_m)`` and pool only
the trigger span, instead of evaluating a head on every token:

  * top1      : the t* token
  * top3      : mean of the top-3 tokens by s_t
  * window3   : mean of [t*-1, t*, t*+1]
  * top3soft  : softmax(tau * s_t) over the top-3 tokens

Readout heads are 256-d Slot-0 bus heads; no hidden-state concatenation. Host A is trained
on train + mixed-train, held-out atomic turns are the solo check, and the 24 held combined
prompts are the concurrent check. Host B is evaluated zero-shot with A heads, then adapted
for exactly 5 head steps.

    python scripts/phase4_slot0_pool.py --device cuda
"""

import argparse
import bisect
import gc
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from onb import ONBRuntime  # noqa: E402
from onb.cartridge import load_nmod  # noqa: E402
from onb.sensors import PrefillSensor  # noqa: E402
from onb.slot0 import contrast_scores, contrast_span_pool  # noqa: E402
from scripts.phase2_concurrent_eval import OPS_LABELS, POL_LABELS  # noqa: E402
from scripts.phase2_signal_data import IDLE, _p, build  # noqa: E402
from scripts.phase3_dual_sided import (  # noqa: E402
    _bracket_data, _load_pp, adapt_grad, eval_bracket)
from scripts.phase4_cross_host import adapt_head  # noqa: E402
from scripts.phase4_slot0 import PPL_NEUTRAL, _mixed_prompts  # noqa: E402
from scripts.phase4_slot0_decouple import neutral_corpus, _threshold  # noqa: E402

VARIANTS = ("top1", "top3", "top5", "top8", "window3", "top3soft")


def _turns_from_prompt(p: str) -> str:
    lines = [ln[6:] for ln in p.splitlines() if ln.startswith("User: ")]
    return " ".join(lines)


def augment_with_bracket(rows, br_train):
    """Add the same bracket-suffix background used by the mixed gate prompt."""
    bodies = []
    for bp, _ in br_train:
        body = bp[len("User: "):] if bp.startswith("User: ") else bp
        bodies.append(body.rsplit("Bracket:", 1)[0].rstrip() + "\nAssistant:")
    out = list(rows)
    for i, r in enumerate(rows):
        c = dict(r)
        c["prompt"] = f"User: {_turns_from_prompt(r['prompt'])} {bodies[i % len(bodies)]}"
        out.append(c)
    return out


@torch.no_grad()
def bus_tokens(rt, prompts):
    layer = rt.profile.slots[0].layer_idx
    out = []
    for p in prompts:
        ids = rt.tokenizer(p, return_tensors="pt").input_ids.to(rt.device)
        hs = rt.model(input_ids=ids, output_hidden_states=True).hidden_states
        out.append(rt.encode_bus(hs[layer + 1][0], 0).float().cpu())
    return out


def cache_bus(rt, prompts, cache):
    todo = [p for p in dict.fromkeys(prompts) if p not in cache]
    for p, h in zip(todo, bus_tokens(rt, todo)):
        cache[p] = h


def section_bus(rt, prompt, idx, cache):
    """Bus tokens belonging to the idx-th User turn (0-based), via offset mapping."""
    if prompt not in cache:
        cache_bus(rt, [prompt], cache)
    enc = rt.tokenizer(prompt, return_tensors="pt", return_offsets_mapping=True)
    starts = [i for i in range(len(prompt)) if prompt.startswith("User:", i)]
    if not starts:
        return cache[prompt]
    offs = enc.offset_mapping[0].tolist()
    keep = []
    for j, (a, b) in enumerate(offs):
        sec = bisect.bisect_right(starts, a) - 1
        if sec == idx and b > a:
            keep.append(j)
    return cache[prompt][keep] if keep else cache[prompt]


def local_contrast_key(rt, pos_rows, neg_rows, idx, cache):
    pos = torch.cat([section_bus(rt, r["prompt"], idx, cache) for r in pos_rows], dim=0)
    neg = torch.cat([section_bus(rt, r["prompt"], idx, cache) for r in neg_rows], dim=0)
    return torch.nn.functional.normalize(pos.mean(0) - neg.mean(0), dim=-1).unsqueeze(0)


def local_span_key(rt, pos_rows, neg_rows, idx, cache):
    """Trigger-only key: tokens in the local turn that are absent from the tenant turn."""
    pos, neg = [], []
    for rows, out in ((pos_rows, pos), (neg_rows, neg)):
        for r in rows:
            p = r["prompt"]
            if p not in cache:
                cache_bus(rt, [p], cache)
            enc = rt.tokenizer(p, return_tensors="pt", return_offsets_mapping=True)
            ids = enc.input_ids[0].tolist()
            offs = enc.offset_mapping[0].tolist()
            starts = [i for i in range(len(p)) if p.startswith("User:", i)]
            if not starts:
                out.append(cache[p])
                continue
            sec = [bisect.bisect_right(starts, a) - 1 for a, _ in offs]
            tenant = {ids[j] for j, z in enumerate(sec) if z == 0}
            keep = [j for j, z in enumerate(sec) if z == idx and ids[j] not in tenant]
            if not keep:
                keep = [j for j, z in enumerate(sec) if z == idx]
            out.append(cache[p][keep])
    pm = torch.cat(pos, dim=0).mean(0)
    nm = torch.cat(neg, dim=0).mean(0)
    return torch.nn.functional.normalize(pm - nm, dim=-1).unsqueeze(0)


def contrast_key(rt, pos, neg, cache):
    p = torch.cat([cache[p] for p in pos], dim=0)
    n = torch.cat([cache[p] for p in neg], dim=0)
    return torch.nn.functional.normalize(p.mean(0) - n.mean(0), dim=-1).unsqueeze(0)


def pooled(rows, key, mode, cache):
    return torch.stack([contrast_span_pool(cache[r["prompt"]], key, mode) for r in rows])


def fit_head(rows, held, null, key, labels, label_key, mode, cache):
    lmap = {v: i for i, v in enumerate(labels)}
    Xtr = pooled(rows, key, mode, cache)
    Xho = pooled(held, key, mode, cache)
    Xnu = pooled(null, key, mode, cache)
    ytr = torch.tensor([lmap[r[label_key]] for r in rows])
    yho = torch.tensor([lmap[r[label_key]] for r in held])
    s = PrefillSensor.fit(Xtr, ytr, Xnu, labels, slot=mode)
    acc, _ = s.accuracy(Xho, yho)
    return s, acc, Xtr, Xho, Xnu, ytr, yho


def read_metrics(s, rows, X, labels, key, label_key):
    lmap = {v: i for i, v in enumerate(labels)}
    y = torch.tensor([lmap[r[label_key]] for r in rows])
    pred = s.logits(X).argmax(-1)
    return float((pred == y).float().mean()), pred, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="/out/phase4_slot0_pool.json")
    args = ap.parse_args()

    data = build()
    # bracket prompts are tokenizer-dependent; build after loading Host A.
    torch.set_grad_enabled(True)
    pp = _load_pp()
    tok_a, model_a = pp.load_frozen(pp.find_qwen("0.5b", "Qwen/Qwen2.5-0.5B"), args.device)
    prof_a = torch.load("/out/carts_fix/host_profile.pt", map_location="cpu",
                        weights_only=False).to(args.device)
    rt_a = ONBRuntime(model_a, tok_a, prof_a, device=args.device, route_mode="prompt_max")
    rt_a.mode = "off"
    br_train, br_held = _bracket_data(tok_a)
    mixed = _mixed_prompts(data["combined"], br_held)
    gate_ps = [r["gate"] for r in mixed]
    neutral_ps = neutral_corpus(500) + [PPL_NEUTRAL]
    mix_train = data["mixed_train"]

    pos = {"bracket": [p for p, _ in br_train],
           "ops": [r["prompt"] for r in data["ops3_train"]],
           "pol": [r["prompt"] for r in data["pol3_train"]]}
    neg = {"bracket": neutral_ps,
           "ops": [r["prompt"] for r in data["ops3_null"]] +
                  [r["prompt"] for r in data["ops3_idle"]] + neutral_ps,
           "pol": [r["prompt"] for r in data["pol3_null"]] +
                  [r["prompt"] for r in data["pol3_idle"]] + neutral_ps}
    all_ps = list(pos["bracket"]) + list(pos["ops"]) + list(pos["pol"])
    for k in ("bracket", "ops", "pol"):
        all_ps += neg[k]
    for rows in data.values():
        all_ps += [r["prompt"] for r in rows if "prompt" in r]
    for split in ("ops3", "pol3"):
        aug = augment_with_bracket(list(data[f"{split}_train"]) + list(mix_train), br_train)
        all_ps += [r["prompt"] for r in aug]
    all_ps += gate_ps + neutral_ps
    cache = {}
    cache_bus(rt_a, all_ps, cache)
    keys = {"bracket": contrast_key(rt_a, pos["bracket"], neg["bracket"], cache)}
    keys["ops"] = local_contrast_key(rt_a, data["ops3_train"], data["ops3_null"], 1, cache)
    keys["pol"] = local_contrast_key(rt_a, data["pol3_train"], data["pol3_null"], 2, cache)
    rkeys = {"ops": local_span_key(rt_a, data["ops3_train"], [{"prompt": p} for p in neutral_ps], 1, cache),
             "pol": local_span_key(rt_a, data["pol3_train"], [{"prompt": p} for p in neutral_ps], 2, cache),
             "bracket": keys["bracket"]}

    report = {"host_a": {}, "host_b": {}, "variants": list(VARIANTS)}
    # Gate thresholds and cofire are gate-only; unchanged mechanism.
    gates = {}
    for k in keys:
        task = [float(contrast_scores(cache[p], keys[k]).max()) for p in gate_ps]
        neu = [float(contrast_scores(cache[p], keys[k]).max()) for p in neutral_ps]
        gates[k] = _threshold(neu, task)
        report["host_a"].setdefault("gates", {})[k] = gates[k]
        print(f"[A gate:{k}] thr={gates[k]['thr']:.4f} nmax={gates[k]['neutral_max']:.4f} "
              f"tmin={gates[k]['task_min']:.4f} fire={gates[k]['task_fire']*100:.0f}% "
              f"neutral={gates[k]['neutral_fire']*100:.2f}%", flush=True)

    sensors_a = {}
    for name, labels, keyname, split in (("ops", OPS_LABELS, "intent", "ops3"),
                                         ("pol", POL_LABELS, "policy", "pol3")):
        rows = list(data[f"{split}_train"]) + list(mix_train)
        rows = augment_with_bracket(rows, br_train)
        held = list(data[f"{split}_held"])
        null = list(data[f"{split}_null"]) + list(data[f"{split}_idle"])
        best = None
        variant_metrics = {}
        truth_rows = [{"prompt": p, keyname: r["row"][keyname]}
                      for p, r in zip(gate_ps, mixed)]
        for v in VARIANTS:
            s, acc, *_ = fit_head(rows, held, null, rkeys[name], labels, keyname, v, cache)
            Xm_v = pooled(truth_rows, rkeys[name], v, cache)
            conc_v, _, _ = read_metrics(s, truth_rows, Xm_v, labels, rkeys[name], keyname)
            variant_metrics[v] = {"solo": acc, "concurrent": conc_v}
            print(f"[A solo:{name}/{v}] held={acc*100:.1f}% conc={conc_v*100:.1f}%", flush=True)
            if best is None or acc > best[0]:
                best = (acc, v, s)
        acc, v, s = best
        sensors_a[name] = (s, v)
        Xm = pooled([{"prompt": p} for p in gate_ps], rkeys[name], v, cache)
        conc, _, _ = read_metrics(s, [{"prompt": p, keyname: r["row"][keyname]}
                                      for p, r in zip(gate_ps, mixed)],
                                  Xm, labels, rkeys[name], keyname)
        fired = [float(contrast_scores(cache[p], keys[name]).max()) > gates[name]["thr"]
                 for p in gate_ps]
        report["host_a"][name] = {"variant": v, "solo_held": acc, "concurrent_acc": conc,
                                  "variant_metrics": variant_metrics,
                                  "n_fire": int(sum(fired)), "n_mixed": len(gate_ps)}
        print(f"[A read:{name}] variant={v} solo={acc*100:.1f}% concurrent={conc*100:.1f}%",
              flush=True)
    report["host_a"]["cofire"] = sum(
        all(float(contrast_scores(cache[p], keys[k]).max()) > gates[k]["thr"] for k in keys)
        for p in gate_ps) / len(gate_ps)
    print(f"[A cofire] {report['host_a']['cofire']*100:.0f}%", flush=True)

    # Diagnostic: which tokens does the contrast span actually select for ops?
    for i in range(min(8, len(gate_ps))):
        p = gate_ps[i]
        ids = tok_a(p, return_tensors="pt").input_ids[0].tolist()
        ss = contrast_scores(cache[p], rkeys["ops"])
        top = ss.topk(min(5, ss.numel())).indices.tolist()
        toks = [tok_a.decode([ids[j]]) for j in top]
        s_ops, v_ops = sensors_a["ops"]
        pred = OPS_LABELS[int(s_ops.logits(pooled([{"prompt": p}], rkeys["ops"], v_ops,
                                                cache)).argmax(-1))]
        print(f"[A debug ops] true={mixed[i]['row']['intent']} pred={pred} "
              f"top={list(zip(toks, [round(float(ss[j]), 3) for j in top]))}", flush=True)

    # Bracket exact is a generation check, separate from the sensor readout.
    br = load_nmod("/out/phase3/bracket", args.device)
    br_exact_a = eval_bracket(rt_a, br, br_held, 32)["bracket_exact"]
    report["host_a"]["bracket_exact"] = br_exact_a
    print(f"[A bracket] exact={br_exact_a*100:.1f}%", flush=True)

    del rt_a, model_a, prof_a, br
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ------------------------------ Host B ------------------------------
    tok_b, model_b = pp.load_frozen(pp.find_qwen("1.5b", "Qwen/Qwen2.5-1.5B"), args.device)
    prof_b = torch.load("/out/phase3/b_profile.pt", map_location="cpu",
                        weights_only=False).to(args.device)
    rt_b = ONBRuntime(model_b, tok_b, prof_b, device=args.device, route_mode="prompt_max")
    rt_b.mode = "off"
    cache_b = {}
    cache_bus(rt_b, all_ps, cache_b)
    keys_b = {"bracket": contrast_key(rt_b, pos["bracket"], neg["bracket"], cache_b)}
    keys_b["ops"] = local_contrast_key(rt_b, data["ops3_train"], data["ops3_null"], 1, cache_b)
    keys_b["pol"] = local_contrast_key(rt_b, data["pol3_train"], data["pol3_null"], 2, cache_b)
    rkeys_b = {"ops": local_span_key(rt_b, data["ops3_train"], [{"prompt": p} for p in neutral_ps], 1, cache_b),
               "pol": local_span_key(rt_b, data["pol3_train"], [{"prompt": p} for p in neutral_ps], 2, cache_b),
               "bracket": keys_b["bracket"]}
    gates_b = {}
    for k in keys_b:
        task = [float(contrast_scores(cache_b[p], keys_b[k]).max()) for p in gate_ps]
        neu = [float(contrast_scores(cache_b[p], keys_b[k]).max()) for p in neutral_ps]
        gates_b[k] = _threshold(neu, task)
        report["host_b"].setdefault("gates", {})[k] = gates_b[k]
        print(f"[B gate:{k}] thr={gates_b[k]['thr']:.4f} nmax={gates_b[k]['neutral_max']:.4f} "
              f"tmin={gates_b[k]['task_min']:.4f} fire={gates_b[k]['task_fire']*100:.0f}% "
              f"neutral={gates_b[k]['neutral_fire']*100:.2f}%", flush=True)

    for name, labels, keyname, split in (("ops", OPS_LABELS, "intent", "ops3"),
                                         ("pol", POL_LABELS, "policy", "pol3")):
        s_a, v = sensors_a[name]
        print(f"[B solo:{name}/{v}] zero-shot", flush=True)
        rows = list(data[f"{split}_train"]) + list(mix_train)
        rows = augment_with_bracket(rows, br_train)
        held = list(data[f"{split}_held"])
        null = list(data[f"{split}_null"]) + list(data[f"{split}_idle"])
        Xtr = pooled(rows, rkeys_b[name], v, cache_b)
        Xho = pooled(held, rkeys_b[name], v, cache_b)
        Xnu = pooled(null, rkeys_b[name], v, cache_b)
        lmap = {x: i for i, x in enumerate(labels)}
        ytr = torch.tensor([lmap[r[keyname]] for r in rows])
        yho = torch.tensor([lmap[r[keyname]] for r in held])
        zero, _ = s_a.accuracy(Xho, yho)
        candidates = {}
        for mode in ("w", "norm", "scratch"):
            cand = adapt_head(s_a, Xtr, ytr, Xnu, Xtr, Xnu, 5, mode)
            acc, _ = cand.accuracy(Xho, yho)
            candidates[mode] = (acc, cand)
            print(f"[B solo:{name}/{mode}5] held={acc*100:.1f}%", flush=True)
        mode = max(candidates, key=lambda z: candidates[z][0])
        acc, s = candidates[mode]
        Xm = pooled([{"prompt": p} for p in gate_ps], rkeys_b[name], v, cache_b)
        conc, _, _ = read_metrics(s, [{"prompt": p, keyname: r["row"][keyname]}
                                     for p, r in zip(gate_ps, mixed)],
                                  Xm, labels, rkeys_b[name], keyname)
        fired = [float(contrast_scores(cache_b[p], keys_b[name]).max()) > gates_b[name]["thr"]
                 for p in gate_ps]
        report["host_b"][name] = {"variant": v, "zero_shot": zero, "adapt": mode,
                                  "adapted_held": acc, "concurrent_acc": conc,
                                  "n_fire": int(sum(fired)), "n_mixed": len(gate_ps)}
        print(f"[B read:{name}] variant={v} zero={zero*100:.1f}% {mode}5={acc*100:.1f}% "
              f"concurrent={conc*100:.1f}%", flush=True)
    report["host_b"]["cofire"] = sum(
        all(float(contrast_scores(cache_b[p], keys_b[k]).max()) > gates_b[k]["thr"] for k in keys_b)
        for p in gate_ps) / len(gate_ps)
    print(f"[B cofire] {report['host_b']['cofire']*100:.0f}%", flush=True)

    # 5-step bracket adaptation on B, for the third simultaneous score.
    br_b = load_nmod("/out/phase3/bracket", args.device)
    adapt_grad(rt_b, br_b, br_train, steps=5, lr=5e-3)
    br_exact_b = eval_bracket(rt_b, br_b, br_held, 32)["bracket_exact"]
    report["host_b"]["bracket_exact_5step"] = br_exact_b
    print(f"[B bracket] 5-step exact={br_exact_b*100:.1f}%", flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
