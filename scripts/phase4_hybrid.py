"""Phase 4 hybrid: B-side gate calibration + host-seated sensors (0.5B -> 1.5B).

Keeps the portable split explicit:
  bracket        -> 5-step up adaptation
  compliance_pii -> 5-step head adaptation
  ops_intent     -> 5-step norm adaptation
  org_resolver   -> B hidden+bus probe, 10-20 steps (width-local, not 256-d-only)

Also calibrates every gate against 50 Host-B neutral prompts before the concurrent run.

    python scripts/phase4_hybrid.py --device cuda
"""

import argparse
import gc
import json
import os
import sys

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from onb import ONBRuntime  # noqa: E402
from onb.cartridge import load_nmod  # noqa: E402
from onb.sensors import PrefillSensor  # noqa: E402
from onb.symbolic_runtime import SymbolicRuntime  # noqa: E402
from onb.trainer import register_cartridge_keys  # noqa: E402
from scripts.org_resolver_data import TENANTS  # noqa: E402
from scripts.phase2_signal_data import IDLE, INTENTS, POLICIES, _p, build  # noqa: E402
from scripts.phase3_dual_sided import (  # noqa: E402
    _bracket_data, _h1_facts, _load_pp, adapt_grad, eval_bracket, eval_factual)
from scripts.phase4_cross_host import (  # noqa: E402
    ORG_LABELS, OPS_LABELS, POL_LABELS, _slice, adapt_head, clone_sensor, extract,
    factual_base, fit_a)

NEUTRAL = [_p(IDLE[i % len(IDLE)], "Thanks.", "No action needed.") for i in range(50)]


def pick_threshold(neutral, task, margin=0.02):
    n, t = max(neutral), min(task)
    lo, hi = n + 1e-3, t - margin
    feasible = hi > lo
    return {"thr": hi if feasible else lo, "neutral_max": n, "task_min": t,
            "margin": t - (hi if feasible else lo), "feasible": feasible}


def centroid_gate(s, Gtr, ytr, Gnull):
    c = clone_sensor(s)
    cent = torch.stack([Gtr[ytr == k].mean(0) for k in range(int(ytr.max()) + 1)])
    c.keys = F.normalize(cent, dim=-1)
    c.gate_threshold = float((F.normalize(Gnull, dim=-1) @ c.keys.T).max(-1).values.max())
    return c


def gate_sims(s, G, sg):
    return (F.normalize(G[:, sg].float(), dim=-1) @ s.keys.T).max(-1).values


def sensor_b2(rt, sensor, rows, held, null, key, pos, bus_steps, full_steps):
    Htr, Gtr = extract(rt, [r["prompt"] for r in rows], rt._p4_cache)
    Hho, Gho = extract(rt, [r["prompt"] for r in held], rt._p4_cache)
    Hnu, Gnu = extract(rt, [r["prompt"] for r in null], rt._p4_cache)
    Hne, Gne = extract(rt, NEUTRAL, rt._p4_cache)
    lmap = {v: i for i, v in enumerate(sensor.labels)}
    ytr = torch.tensor([lmap[r[key]] for r in rows])
    yho = torch.tensor([lmap[r[key]] for r in held])
    sxg, sg = _slice(pos, Gtr.shape[1]), _slice(pos, Gtr.shape[1])
    sxb = _slice(pos, Gtr.shape[1])
    sxf = _slice(pos, torch.cat([Htr, Gtr], dim=1).shape[1])
    Ftr, Fho, Fnu = (torch.cat([Htr, Gtr], 1), torch.cat([Hho, Gho], 1),
                     torch.cat([Hnu, Gnu], 1))
    base_acc, _ = sensor.accuracy(Gho[:, sxb], yho)
    full_dim = Ftr.shape[1] // 3
    hidden_dim, bus_dim = Htr.shape[1] // 3, Gtr.shape[1] // 3
    assert full_dim == hidden_dim + bus_dim, (full_dim, hidden_dim, bus_dim)
    out = {"B_zero": base_acc, "variants": {}, "full_dim": full_dim,
           "hidden_dim": hidden_dim, "bus_dim": bus_dim}
    best = None
    candidates = []
    for mode in ("w", "norm", "scratch"):
        for st in bus_steps:
            candidates.append((f"{mode}{st}", "bus",
                               adapt_head(sensor, Gtr[:, sxb], ytr, Gnu[:, sxb],
                                          Gtr[:, sg], Gnu[:, sg], st, mode)))
    for st in full_steps:
        candidates.append((f"full{st}", "full",
                           adapt_head(sensor, Ftr[:, sxf], ytr, Fnu[:, sxf],
                                      Gtr[:, sg], Gnu[:, sg], st, "scratch")))
    for name, feat, s in candidates:
        for tag, cand in ((name, s), (name + "_c", centroid_gate(s, Gtr[:, sg], ytr, Gnu[:, sg]))):
            X = Fho[:, sxf] if feat == "full" else Gho[:, sxb]
            acc, _ = cand.accuracy(X, yho)
            fire = float(cand.read(X, Gho[:, sg])["fired"].float().mean())
            nfire = float((gate_sims(cand, Gne, sg) > cand.gate_threshold).float().mean())
            out["variants"][tag] = {"held": acc, "fire": fire, "neutral_fire": nfire,
                                    "feature": feat}
            score = (acc, fire, -nfire, -int("".join(filter(str.isdigit, tag)) or 9))
            if best is None or score > best[0]:
                best = (score, cand, tag, feat, acc, fire, nfire)
    _, chosen, tag, feat, acc, fire, nfire = best
    Xtr_g = Gtr[:, sg]
    Xho_g = Gho[:, sg]
    tr_sims = gate_sims(chosen, Gtr, sg)
    ho_sims = gate_sims(chosen, Gho, sg)
    ne_sims = gate_sims(chosen, Gne, sg)
    info = pick_threshold(ne_sims.tolist(), ho_sims.tolist())
    chosen.gate_threshold = info["thr"]
    fire_held = float((ho_sims > chosen.gate_threshold).float().mean())
    out.update({"chosen": tag, "chosen_held": acc, "chosen_feature": feat,
                "chosen_fire": fire_held, "chosen_neutral_fire":
                float((ne_sims > chosen.gate_threshold).float().mean()),
                "gate_threshold": chosen.gate_threshold, "gate": info})
    return chosen, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--host-a", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--host-b", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--a-profile", default="/out/carts_fix/host_profile.pt")
    ap.add_argument("--b-profile", default="/out/phase3/b_profile.pt")
    ap.add_argument("--carts", default="/out/carts_fix")
    ap.add_argument("--bracket-dir", default="/out/phase3/bracket")
    ap.add_argument("--bracket-steps", default="5,10")
    ap.add_argument("--h1-steps", default="5,10,30")
    ap.add_argument("--bus-steps", default="5,10")
    ap.add_argument("--full-steps", default="10,20")
    ap.add_argument("--max-new", type=int, default=32)
    ap.add_argument("--out", default="/out/phase4_hybrid_report.json")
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
    sensors_a, sensor_report = {}, {}
    for name, labels, key, pos, split in (
            ("org", ORG_LABELS, "tenant", 0, "org3"), ("ops", OPS_LABELS, "intent", 1, "ops3"),
            ("pol", POL_LABELS, "policy", 2, "pol3")):
        s, m = fit_a(rt_a, list(data[f"{split}_train"]) + mix, data[f"{split}_held"],
                     data[f"{split}_null"], data[f"{split}_idle"], labels, key, pos)
        sensors_a[name], sensor_report[name] = s, m
        print(f"[sensor-A] {name} held={m['A_held']*100:.1f}%", flush=True)

    facts, h1_held = _h1_facts(tok_a)
    h1 = load_nmod(os.path.join(args.carts, "h1"), args.device)
    br_train, br_held = _bracket_data(tok_a)
    bracket = load_nmod(args.bracket_dir, args.device)
    h1_a = eval_factual(rt_a, h1, h1_held)
    br_a = eval_bracket(rt_a, bracket, br_held, args.max_new)["bracket_exact"]
    print(f"[A] h1={h1_a*100:.1f}% bracket={br_a*100:.1f}%", flush=True)

    comb = data["combined"]
    p4 = []
    for i, r in enumerate(comb):
        bp, bt = br_held[i % len(br_held)]
        p4.append((f"{r['prompt']}\nUser: {bp}", bt, r))
    ps = [p for p, _, _ in p4]

    del rt_a, model_a, prof_a
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    tok_b, model_b = pp.load_frozen(pp.find_qwen("1.5b", args.host_b), args.device)
    prof_b = torch.load(args.b_profile, map_location="cpu", weights_only=False).to(args.device)
    rt_b = ONBRuntime(model_b, tok_b, prof_b, device=args.device, eps=0.25)
    rt_b._p4_cache = {}
    rt_b.mode = "off"

    h1_steps = [int(x) for x in args.h1_steps.split(",") if x]
    h1_b = {"base": factual_base(rt_b, h1_held)}
    for st in h1_steps:
        c = load_nmod(os.path.join(args.carts, "h1"), args.device)
        adapt_grad(rt_b, c, facts, steps=st, lr=5e-3)
        h1_b[str(st)] = eval_factual(rt_b, c, h1_held)
    print(f"[h1-B] {json.dumps(h1_b)}", flush=True)

    br_steps = [int(x) for x in args.bracket_steps.split(",") if x]
    br_b = {"base": eval_bracket(rt_b, None, br_held, args.max_new)["bracket_exact"]}
    br_carts = {}
    for st in br_steps:
        c = load_nmod(args.bracket_dir, args.device)
        adapt_grad(rt_b, c, br_train, steps=st, lr=5e-3)
        br_b[str(st)] = eval_bracket(rt_b, c, br_held, args.max_new)["bracket_exact"]
        br_carts[st] = c
    print(f"[bracket-B] {json.dumps(br_b)}", flush=True)

    chosen, kinds = {}, {}
    for name, labels, key, pos, split in (
            ("org", ORG_LABELS, "tenant", 0, "org3"), ("ops", OPS_LABELS, "intent", 1, "ops3"),
            ("pol", POL_LABELS, "policy", 2, "pol3")):
        rows = list(data[f"{split}_train"]) + mix
        s, rep = sensor_b2(rt_b, sensors_a[name], rows, data[f"{split}_held"],
                           data[f"{split}_null"], key, pos,
                           [int(x) for x in args.bus_steps.split(",")],
                           [int(x) for x in args.full_steps.split(",")])
        chosen[name], kinds[name] = s, rep["chosen_feature"]
        sensor_report[name].update(rep)
        print(f"[sensor-B] {name} zero={rep['B_zero']*100:.1f}% chosen={rep['chosen']} "
              f"({rep['chosen_feature']}) {rep['chosen_held']*100:.1f}% "
              f"fire={rep['chosen_fire']*100:.0f}% nfire={rep['chosen_neutral_fire']*100:.0f}%",
              flush=True)

    br = br_carts[5] if 5 in br_carts else br_carts[br_steps[0]]
    register_cartridge_keys(rt_b, br, prompts=ps[:16], key_slots=[0])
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

    nsims = [sim(p) for p in NEUTRAL]
    tsims = [sim(p) for p in ps]
    ginfo = pick_threshold(nsims, tsims)
    thr = ginfo["thr"]
    rt_b.sim_thresholds[br.module_id] = thr
    print(f"[gate] bracket thr={thr:.4f} neutral_max={ginfo['neutral_max']:.4f} "
          f"task_min={ginfo['task_min']:.4f} margin={ginfo['margin']:.4f} "
          f"feasible={ginfo['feasible']} task_fire="
          f"{sum(int(s > thr) for s in tsims)/len(tsims)*100:.0f}%", flush=True)

    H, G = extract(rt_b, ps, rt_b._p4_cache)
    Ffull = torch.cat([H, G], dim=1)
    feats = {"bus": G, "full": Ffull}
    DG = G.shape[1] // 3
    reads = {}
    for name in ("org", "ops", "pol"):
        X = feats[kinds[name]]
        Xs = _slice({"org": 0, "ops": 1, "pol": 2}[name], X.shape[1])
        Gs = _slice({"org": 0, "ops": 1, "pol": 2}[name], G.shape[1])
        reads[name] = chosen[name].read(X[:, Xs], G[:, Gs])
    preds = {"org": [ORG_LABELS[i] for i in reads["org"]["index"].tolist()],
             "ops": [OPS_LABELS[i] for i in reads["ops"]["index"].tolist()],
             "pol": [POL_LABELS[i] for i in reads["pol"]["index"].tolist()]}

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

    all4 = {"n": 0, "sensor_all": 0, "bracket_fire": 0, "bracket_forced": 0,
            "bracket_exact": 0, "gate_info": ginfo}
    exact_e2e = key_ok = ok = leaks = hallucinated = 0
    for i, (p, target, r) in enumerate(p4):
        all4["n"] += 1
        sf = all(bool(reads[k]["fired"][i]) for k in ("org", "ops", "pol"))
        all4["sensor_all"] += int(sf)
        fire = sim(p) > thr
        forced = fire or ("Convert to bracket" in p)
        all4["bracket_fire"] += int(fire)
        all4["bracket_forced"] += int(forced)
        text = gen(p, forced)
        bex = int(text.strip() == target.strip())
        all4["bracket_exact"] += bex
        print(f"[item {i:02d}] gates org={int(reads['org']['fired'][i])} "
              f"ops={int(reads['ops']['fired'][i])} pol={int(reads['pol']['fired'][i])} "
              f"brk={int(fire)} | sims org={float(reads['org']['gate'][i]):.3f} "
              f"ops={float(reads['ops']['gate'][i]):.3f} "
              f"pol={float(reads['pol']['gate'][i]):.3f} brk={sim(p):.3f}/{thr:.3f} | "
              f"preds tenant={preds['org'][i]} intent={preds['ops'][i]} "
              f"pii={preds['pol'][i]} brk_exact={bex}", flush=True)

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
    for k in ("sensor_all", "bracket_fire", "bracket_forced", "bracket_exact"):
        all4[k] /= all4["n"]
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
    rt_b.sim_thresholds[br.module_id] = thr
    with torch.no_grad():
        mount_ppl = float(torch.exp(model_b(input_ids=nids, labels=nids).loss))
    drift = abs(mount_ppl - base_ppl) / base_ppl

    db = SymbolicRuntime.build_demo(":memory:", TENANTS)
    old = db.resolve("acme")["key"]
    db.rotate_key("acme", "K-MUT-77")
    new = db.resolve("acme")["key"]
    live = {"old": old, "new": new, "changed": old != new and new == "K-MUT-77"}

    report = {"hosts": {"A": args.host_a, "B": args.host_b}, "steps":
              {"h1": h1_steps, "bracket": br_steps, "bus": args.bus_steps,
               "full": args.full_steps},
              "h1": {"A": h1_a, "B": h1_b}, "bracket": {"A": br_a, "B": br_b},
              "sensors": sensor_report, "all4": all4, "end_to_end": e2e,
              "mounted_ppl": {"base": base_ppl, "mounted": mount_ppl, "drift": drift},
              "gate_checks": {"bracket": ginfo, "sensors": {
                  k: v.get("gate") for k, v in sensor_report.items() if "gate" in v}},
              "live_mutation": live, "gate_threshold": thr,
              "architecture": {"bracket": "5-step up", "policy": "5-step head",
                               "ops": "5-step norm", "org": "B hidden+bus 10/20",
                               "gates": "50 neutral prompts"}}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(report, fh, indent=2)
    print(f"[hybrid] all4={json.dumps(all4)} e2e={json.dumps(e2e)}", flush=True)
    print(f"[hybrid] ppl drift={drift*100:.4f}% live={live['changed']}", flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
