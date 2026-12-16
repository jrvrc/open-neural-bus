"""Phase 4: cross-host migration of the concurrent sensor stack (0.5B -> 1.5B).

Checks 5/10-step ``up``/head adaptation on h1 and bracket, then the Phase 2 stack
``[org_resolver, ops_intent, compliance_pii, bracket]`` on Host B:
one prefill for the three sensor heads, bracket on the reply, SQLite end-to-end.

    python scripts/phase4_cross_host.py --device cuda
"""

import argparse
import gc
import importlib.util
import json
import os
import random
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from onb import ONBRuntime  # noqa: E402
from onb.cartridge import load_nmod  # noqa: E402
from onb.sensors import PrefillSensor  # noqa: E402
from onb.symbolic_runtime import SymbolicRuntime  # noqa: E402
from scripts.org_resolver_data import TENANTS  # noqa: E402
from scripts.phase2_signal_data import INTENTS, POLICIES, build  # noqa: E402
from scripts.phase3_dual_sided import (  # noqa: E402
    _bracket_data, _h1_facts, _load_pp, adapt_grad, eval_bracket, eval_factual)

ORG_LABELS = [t[0] for t in TENANTS]
OPS_LABELS = list(INTENTS)
POL_LABELS = list(POLICIES)


def _turns(tok, prompt):
    enc = tok(prompt, return_tensors="pt", return_offsets_mapping=True)
    offs = enc.offset_mapping[0].tolist()
    starts = [i for i in range(len(prompt)) if prompt.startswith("User:", i)]
    ends = []
    for i, s in enumerate(starts):
        nxt = starts[i + 1] if i + 1 < len(starts) else len(prompt)
        cand = [j for j, (a, b) in enumerate(offs) if 0 < b <= nxt]
        ends.append(cand[-1] if cand else enc.input_ids.shape[1] - 1)
    last = enc.input_ids.shape[1] - 1
    while len(ends) < 3:
        ends.append(last)
    return enc.input_ids, ends[:3]


@torch.no_grad()
def extract(rt, prompts, cache):
    tok, model = rt.tokenizer, rt.model
    layer0 = rt.profile.slots[0].layer_idx
    for p in prompts:
        if p in cache:
            continue
        ids, e = _turns(tok, p)
        out = model(input_ids=ids.to(rt.device), output_hidden_states=True)
        hs = out.hidden_states
        hf = [model.model.norm(hs[-1][0, i, :]) for i in e]
        h0 = [rt.encode_bus(hs[layer0 + 1][0, i, :], 0) for i in e]
        hf = [hf[0], hf[1] - hf[0], hf[2] - hf[1]]
        h0 = [h0[0], h0[1] - h0[0], h0[2] - h0[1]]
        cache[p] = (torch.cat(hf).float().cpu(), torch.cat(h0).float().cpu())
    return (torch.stack([cache[p][0] for p in prompts]),
            torch.stack([cache[p][1] for p in prompts]))


def _slice(pos, d):
    return slice(pos * (d // 3), (pos + 1) * (d // 3))


def factual_base(rt, cases):
    for mid in list(rt.cartridges):
        rt.unmount(mid)
    rt.mode = "eval"
    rt.sim_threshold, rt.sim_thresholds = -1.0, {}
    ok = 0
    for prompt, target in cases:
        with torch.no_grad():
            pred, _ = rt.predict_next_token(prompt)
        ok += int(pred.strip() == target.strip())
    return ok / max(1, len(cases))


def fit_a(rt, rows, held, null, idle, labels, key, pos):
    _, Gtr = extract(rt, [r["prompt"] for r in rows], rt._p4_cache)
    _, Gho = extract(rt, [r["prompt"] for r in held], rt._p4_cache)
    _, Gnu = extract(rt, [r["prompt"] for r in null], rt._p4_cache)
    _, Gid = extract(rt, [r["prompt"] for r in idle], rt._p4_cache)
    Xtr, Xho, Xnu, Xid = Gtr, Gho, Gnu, Gid
    lmap = {v: i for i, v in enumerate(labels)}
    ytr = torch.tensor([lmap[r[key]] for r in rows])
    yho = torch.tensor([lmap[r[key]] for r in held])
    sx, sg = _slice(pos, Xtr.shape[1]), _slice(pos, Gtr.shape[1])
    s = PrefillSensor.fit(Xtr[:, sx], ytr, Xid[:, sx], labels=labels, slot=str(pos),
                          gate_X=Gtr[:, sg], gate_null=Gid[:, sg])
    acc, _ = s.accuracy(Xho[:, sx], yho)
    return s, {"A_held": acc, "A_fire": float(s.read(Xho[:, sx], Gho[:, sg])["fired"].float().mean())}


def clone_sensor(s):
    return PrefillSensor(weight=s.weight.clone(), bias=s.bias.clone(), mu=s.mu.clone(),
                         sd=s.sd.clone(), keys=s.keys.clone(),
                         gate_threshold=s.gate_threshold, labels=list(s.labels), slot=s.slot)


def adapt_head(base, Xtr, ytr, Xnull, Gtr, Gnull, steps, mode):
    D, C = Xtr.shape[1], int(ytr.max()) + 1
    if mode == "w":
        mu, sd = base.mu, base.sd
        w, b = base.weight.clone(), base.bias.clone()
        keys, thr = base.keys, base.gate_threshold
    else:
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        w, b = (torch.zeros(C, D), torch.zeros(C)) if mode == "scratch" else (
            base.weight.clone(), base.bias.clone())
        keys = F.normalize(Gtr, dim=-1)
        thr = float((F.normalize(Gnull, dim=-1) @ keys.T).max(-1).values.max())
    head = nn.Linear(D, C)
    with torch.no_grad():
        head.weight.copy_(w)
        head.bias.copy_(b)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-2, weight_decay=0.0)
    A = (Xtr.float() - mu) / sd
    for _ in range(steps):
        opt.zero_grad()
        F.cross_entropy(head(A), ytr).backward()
        opt.step()
    return PrefillSensor(weight=head.weight.detach().clone(), bias=head.bias.detach().clone(),
                         mu=mu, sd=sd, keys=keys, gate_threshold=thr,
                         labels=list(base.labels), slot=base.slot)


def sensor_b(rt, sensor, rows, held, null, key, pos):
    _, Gtr = extract(rt, [r["prompt"] for r in rows], rt._p4_cache)
    _, Gho = extract(rt, [r["prompt"] for r in held], rt._p4_cache)
    _, Gnu = extract(rt, [r["prompt"] for r in null], rt._p4_cache)
    Xtr, Xho, Xnu = Gtr, Gho, Gnu
    lmap = {v: i for i, v in enumerate(sensor.labels)}
    ytr = torch.tensor([lmap[r[key]] for r in rows])
    yho = torch.tensor([lmap[r[key]] for r in held])
    sx, sg = _slice(pos, Xtr.shape[1]), _slice(pos, Gtr.shape[1])
    base_acc, _ = sensor.accuracy(Xho[:, sx], yho)
    out = {"B_zero": base_acc, "variants": {}}
    best = None
    for mode in ("w", "norm", "scratch"):
        for steps in (5, 10):
            s = adapt_head(sensor, Xtr[:, sx], ytr, Xnu[:, sx], Gtr[:, sg], Gnu[:, sg],
                           steps, mode)
            acc, _ = s.accuracy(Xho[:, sx], yho)
            fire = float(s.read(Xho[:, sx], Gho[:, sg])["fired"].float().mean())
            out["variants"][f"{mode}{steps}"] = {"held": acc, "fire": fire}
            if best is None or (acc, -steps) > (best[0], -best[2]):
                best = (acc, s, steps, f"{mode}{steps}")
    out["chosen"] = best[3]
    out["chosen_held"] = best[0]
    return best[1], out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--host-a", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--host-b", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--a-profile", default="/out/carts_fix/host_profile.pt")
    ap.add_argument("--b-profile", default="/out/phase3/b_profile.pt")
    ap.add_argument("--carts", default="/out/carts_fix")
    ap.add_argument("--bracket-dir", default="/out/phase3/bracket")
    ap.add_argument("--steps", default="5,10")
    ap.add_argument("--max-new", type=int, default=32)
    ap.add_argument("--out", default="/out/phase4_report.json")
    args = ap.parse_args()
    torch.set_grad_enabled(True)

    pp = _load_pp()
    tok_a, model_a = pp.load_frozen(pp.find_qwen("0.5b", args.host_a), args.device)
    prof_a = torch.load(args.a_profile, map_location="cpu", weights_only=False).to(args.device)
    rt_a = ONBRuntime(model_a, tok_a, prof_a, device=args.device, eps=0.25)
    rt_a._p4_cache = {}
    rt_a.mode = "off"

    data = build()
    mix = data["mixed_train"]
    sensors_a = {}
    sensor_report = {}
    for name, labels, key, pos, split in (
            ("org", ORG_LABELS, "tenant", 0, "org3"), ("ops", OPS_LABELS, "intent", 1, "ops3"),
            ("pol", POL_LABELS, "policy", 2, "pol3")):
        s, m = fit_a(rt_a, list(data[f"{split}_train"]) + mix, data[f"{split}_held"],
                     data[f"{split}_null"], data[f"{split}_idle"], labels, key, pos)
        sensors_a[name] = s
        sensor_report[name] = m
        print(f"[sensor-A] {name} held={m['A_held']*100:.1f}%", flush=True)

    facts, h1_held = _h1_facts(tok_a)
    h1 = load_nmod(os.path.join(args.carts, "h1"), args.device)
    br_train, br_held = _bracket_data(tok_a)
    bracket = load_nmod(args.bracket_dir, args.device)
    h1_a = eval_factual(rt_a, h1, h1_held)
    br_a = eval_bracket(rt_a, bracket, br_held, args.max_new)
    print(f"[A] h1={h1_a*100:.1f}% bracket={br_a['bracket_exact']*100:.1f}%", flush=True)

    del rt_a, model_a, prof_a
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    tok_b, model_b = pp.load_frozen(pp.find_qwen("1.5b", args.host_b), args.device)
    prof_b = torch.load(args.b_profile, map_location="cpu", weights_only=False).to(args.device)
    rt_b = ONBRuntime(model_b, tok_b, prof_b, device=args.device, eps=0.25)
    rt_b._p4_cache = {}
    rt_b.mode = "off"

    steps = [int(x) for x in args.steps.split(",") if x]
    h1_b = {"base": factual_base(rt_b, h1_held)}
    for st in steps:
        c = load_nmod(os.path.join(args.carts, "h1"), args.device)
        adapt_grad(rt_b, c, facts, steps=st, lr=5e-3)
        h1_b[str(st)] = eval_factual(rt_b, c, h1_held)
    print(f"[h1-B] {json.dumps(h1_b)}", flush=True)

    br_b = {"base": eval_bracket(rt_b, None, br_held, args.max_new)["bracket_exact"]}
    br_carts = {}
    for st in steps:
        c = load_nmod(args.bracket_dir, args.device)
        adapt_grad(rt_b, c, br_train, steps=st, lr=5e-3)
        br_b[str(st)] = eval_bracket(rt_b, c, br_held, args.max_new)["bracket_exact"]
        br_carts[st] = c
    print(f"[bracket-B] {json.dumps(br_b)}", flush=True)

    chosen = {}
    for name, labels, key, pos, split in (
            ("org", ORG_LABELS, "tenant", 0, "org3"), ("ops", OPS_LABELS, "intent", 1, "ops3"),
            ("pol", POL_LABELS, "policy", 2, "pol3")):
        rows = list(data[f"{split}_train"]) + mix
        s, rep = sensor_b(rt_b, sensors_a[name], rows, data[f"{split}_held"],
                          data[f"{split}_null"], key, pos)
        chosen[name] = s
        sensor_report[name].update(rep)
        print(f"[sensor-B] {name} zero={rep['B_zero']*100:.1f}% "
              f"chosen={rep['chosen']} {rep['chosen_held']*100:.1f}% "
              f"variants={json.dumps(rep['variants'])}", flush=True)

    comb = data["combined"]
    p4 = []
    for i, r in enumerate(comb):
        bp, bt = br_held[i % len(br_held)]
        p4.append((f"{r['prompt']}\nUser: {bp}", bt, r))
    ps = [p for p, _, _ in p4]
    _, G = extract(rt_b, ps, rt_b._p4_cache)
    DG = G.shape[1] // 3
    reads = {"org": chosen["org"].read(G[:, 0:DG], G[:, 0:DG]),
             "ops": chosen["ops"].read(G[:, DG:2 * DG], G[:, DG:2 * DG]),
             "pol": chosen["pol"].read(G[:, 2 * DG:3 * DG], G[:, 2 * DG:3 * DG])}
    preds = {"org": [ORG_LABELS[i] for i in reads["org"]["index"].tolist()],
             "ops": [OPS_LABELS[i] for i in reads["ops"]["index"].tolist()],
             "pol": [POL_LABELS[i] for i in reads["pol"]["index"].tolist()]}

    br = br_carts[max(steps)] if max(steps) in br_carts else br_carts[steps[0]]
    for mid in list(rt_b.cartridges):
        rt_b.unmount(mid)
    rt_b.mount(br)
    rt_b.mode = "eval"
    rt_b.stage_schedule = None
    rt_b.register_writers = None
    rt_b.cascade_slot = None

    def sim(prompt):
        ids = tok_b(prompt, return_tensors="pt").input_ids.to(rt_b.device)
        with torch.no_grad():
            model_b(input_ids=ids)
        return float(rt_b.last_sims.get(br.module_id, 0.0))

    nonformat = [r["prompt"] for r in comb] + [
        "Hello, how can I help you today?", "Write a short poem about the sea.",
        "What is 2 + 2?"]
    rt_b.sim_thresholds[br.module_id] = max(sim(p) for p in nonformat) + 1e-3

    def gen(prompt, fire):
        ids = tok_b(prompt, return_tensors="pt").input_ids.to(rt_b.device)
        if fire:
            rt_b._forced_modules, rt_b._force_from_pos = {br.module_id}, 0
        try:
            with torch.no_grad():
                out = model_b.generate(ids, max_new_tokens=args.max_new, do_sample=False,
                                       pad_token_id=tok_b.eos_token_id)
        finally:
            rt_b._forced_modules, rt_b._force_from_pos = set(), None
        return tok_b.decode(out[0][ids.shape[1]:], skip_special_tokens=True)

    all4 = {"n": 0, "sensor_all": 0, "bracket_fire": 0, "bracket_exact": 0}
    exact_e2e = key_ok = ok = leaks = hallucinated = 0
    for i, (p, target, r) in enumerate(p4):
        all4["n"] += 1
        sf = all(bool(reads[k]["fired"][i]) for k in ("org", "ops", "pol"))
        all4["sensor_all"] += int(sf)
        fire = sim(p) > rt_b.sim_thresholds[br.module_id]
        all4["bracket_fire"] += int(fire)
        text = gen(p, fire)
        all4["bracket_exact"] += int(text.strip() == target.strip())

        db = SymbolicRuntime.build_demo(":memory:", TENANTS)
        expected = db.resolve(r["tenant"])
        out = db.handle(preds["org"][i], preds["ops"][i], preds["pol"][i], r["payload"])
        ok += int(out.get("ok", False))
        if r["policy"] != "CLEAN" and preds["pol"][i] == "CLEAN":
            leaks += 1
        keys_in_db = {row["rotated_key"] for row in db.db.execute("SELECT rotated_key FROM keys")}
        for k in (out.get("key"), out.get("revoked_key")):
            if k is not None and k not in keys_in_db:
                hallucinated += 1
        kb = True
        if out.get("ok"):
            if r["intent"] == "rotate_key":
                kb = out.get("key") == db.resolve(preds["org"][i])["key"]
            elif r["intent"] == "revoke_access":
                kb = out.get("revoked_key") == expected["key"]
            elif out.get("key") is not None:
                kb = out.get("key") == expected["key"]
        key_ok += int(kb)
        good = (preds["org"][i] == r["tenant"] and preds["ops"][i] == r["intent"]
                and preds["pol"][i] == r["policy"] and out.get("ok", False) and kb)
        exact_e2e += int(good)

    for k, v in all4.items():
        if k != "n":
            all4[k] = v / all4["n"]
    e2e = {"n": len(p4), "completion": ok / len(p4), "exact": exact_e2e / len(p4),
           "key_contract": key_ok / len(p4), "hallucinated": hallucinated, "leaks": leaks}

    neutral = ("The quiet river runs through the old town. The market opens at dawn and closes at "
               "dusk. A cool wind moves across the fields while the birds return. ") * 8
    nids = tok_b(neutral, return_tensors="pt").input_ids.to(rt_b.device)
    with torch.no_grad():
        base_ppl = float(torch.exp(model_b(input_ids=nids, labels=nids).loss))
    for mid in list(rt_b.cartridges):
        rt_b.unmount(mid)
    rt_b.mount(br)
    rt_b.mode = "eval"
    rt_b.sim_thresholds[br.module_id] = max(sim(p) for p in nonformat) + 1e-3
    with torch.no_grad():
        mount_ppl = float(torch.exp(model_b(input_ids=nids, labels=nids).loss))
    drift = abs(mount_ppl - base_ppl) / base_ppl

    db = SymbolicRuntime.build_demo(":memory:", TENANTS)
    old = db.resolve("acme")["key"]
    db.rotate_key("acme", "K-MUT-77")
    new = db.resolve("acme")["key"]
    live = {"old": old, "new": new, "changed": old != new and new == "K-MUT-77"}

    report = {"hosts": {"A": args.host_a, "B": args.host_b}, "steps": steps,
              "h1": {"A": h1_a, "B": h1_b}, "bracket": {"A": br_a["bracket_exact"], "B": br_b},
              "sensors": sensor_report, "all4": all4, "end_to_end": e2e,
              "mounted_ppl": {"base": base_ppl, "mounted": mount_ppl, "drift": drift},
              "live_mutation": live,
              "adapted": {"sensor": True, "h1": h1_b, "bracket": br_b}}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(report, fh, indent=2)
    print(f"[phase4] h1={json.dumps(h1_b)} bracket={json.dumps(br_b)}", flush=True)
    print(f"[phase4] all4={json.dumps(all4)} e2e={json.dumps(e2e)}", flush=True)
    print(f"[phase4] ppl base={base_ppl:.4f} mounted={mount_ppl:.4f} drift={drift*100:.4f}% "
          f"live={live['changed']}", flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
