"""Decouple Slot-0 gating (max_t) from sensor readout (h_-1 / h_t*) and harden thresholds.

Runs on one host at a time:
  * Gate: per-module contrast key, `max_t cos(h_t, key_m)`.
  * Read: existing sensor head at `h_-1` (pre-bracket) and at the local `t*` diagnostic.
  * Threshold: neutral_max + max(0.03, (task_min-neutral_max)/2), checked on 500 neutral prompts.

    python scripts/phase4_slot0_decouple.py --host-size 0.5b --device cuda
    python scripts/phase4_slot0_decouple.py --host-size 1.5b --device cuda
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
from onb.anchors import CALIBRATION_TEXTS  # noqa: E402
from onb.cartridge import load_nmod  # noqa: E402
from onb.sensors import PrefillSensor  # noqa: E402
from scripts.phase2_concurrent_eval import (  # noqa: E402
    OPS_LABELS, POL_LABELS, _FEAT_CACHE, _fit)
from scripts.phase2_signal_data import IDLE, _p, build  # noqa: E402
from scripts.phase3_dual_sided import _bracket_data, _load_pp  # noqa: E402
from scripts.phase4_slot0 import PPL_NEUTRAL, _mixed_prompts  # noqa: E402


def neutral_corpus(n=500):
    """Unseen-from-training neutral prompts for threshold stress."""
    texts = list(CALIBRATION_TEXTS) + list(IDLE)
    prefs = ["", "Please answer: ", "Briefly: ", "Context: "]
    out = []
    for i in range(n):
        t = texts[i % len(texts)]
        p = prefs[(i // len(texts)) % len(prefs)]
        out.append(_p(p + t, "Thanks."))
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


@torch.no_grad()
def hidden_tokens(rt, prompts):
    out = []
    for p in prompts:
        ids = rt.tokenizer(p, return_tensors="pt").input_ids.to(rt.device)
        hs = rt.model(input_ids=ids, output_hidden_states=True).hidden_states
        out.append(rt.model.model.norm(hs[-1][0]).float().cpu())
    return out


@torch.no_grad()
def token_feats(rt, prompts, key):
    """Final-hidden at t* and h_-1, plus the Slot-0 bus at t*, for each prompt."""
    layer = rt.profile.slots[0].layer_idx
    xs, xl, gs = [], [], []
    for p in prompts:
        ids = rt.tokenizer(p, return_tensors="pt").input_ids.to(rt.device)
        hs = rt.model(input_ids=ids, output_hidden_states=True).hidden_states
        h = rt.model.model.norm(hs[-1][0]).float()
        bus = rt.encode_bus(hs[layer + 1][0], 0).float()
        j = int((F.normalize(bus, dim=-1) @ key.to(bus.device).T).argmax())
        xs.append(h[j].cpu())
        xl.append(h[-1].cpu())
        gs.append(bus[j].cpu())
    return torch.stack(xs), torch.stack(xl), torch.stack(gs)


def _contrast(rt, pos, neg):
    p = torch.cat(bus_tokens(rt, pos), dim=0)
    n = torch.cat(bus_tokens(rt, neg), dim=0)
    return F.normalize(p.mean(0) - n.mean(0), dim=-1).unsqueeze(0)


def _scores(h, key):
    return float((F.normalize(h, dim=-1) @ key.T).max())


def _threshold(neutral, task):
    nmax, tmin = max(neutral), min(task)
    mid = (nmax + tmin) / 2
    # Prefer a +0.03 hardware margin; if that would cross task_min, use the midpoint.
    thr = nmax + 0.03 if nmax + 0.03 < tmin else mid
    return {"neutral_max": nmax, "task_min": tmin, "thr": thr,
            "margin": thr - nmax, "task_margin": tmin - thr,
            "task_fire": sum(v > thr for v in task) / max(1, len(task)),
            "neutral_fire": sum(v > thr for v in neutral) / max(1, len(neutral)),
            "feasible": thr < tmin}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--host-size", choices=["0.5b", "1.5b"], required=True)
    ap.add_argument("--host", default=None)
    ap.add_argument("--profile", default=None)
    ap.add_argument("--bracket-dir", default="/out/phase3/bracket")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    size = args.host_size
    host = args.host or ("Qwen/Qwen2.5-0.5B" if size == "0.5b" else "Qwen/Qwen2.5-1.5B")
    profile = args.profile or ("/out/carts_fix/host_profile.pt" if size == "0.5b"
                               else "/out/phase3/b_profile.pt")
    out = args.out or f"/out/phase4_slot0_decouple_{size}.json"

    torch.set_grad_enabled(True)
    pp = _load_pp()
    tok, model = pp.load_frozen(pp.find_qwen(size, host), args.device)
    prof = torch.load(profile, map_location="cpu", weights_only=False).to(args.device)
    rt = ONBRuntime(model, tok, prof, device=args.device, route_mode="prompt_max")
    rt.mode = "off"

    data = build()
    mix = data["mixed_train"]
    _FEAT_CACHE.clear()
    ops, ops_m, _, _, _ = _fit(rt, data["ops3_train"], data["ops3_held"], data["ops3_null"],
                               OPS_LABELS, "intent", "intent", mixed=mix, pos=1,
                               idle=data["ops3_idle"])
    pol, pol_m, _, _, _ = _fit(rt, data["pol3_train"], data["pol3_held"], data["pol3_null"],
                               POL_LABELS, "policy", "policy", mixed=mix, pos=2,
                               idle=data["pol3_idle"])
    print(f"[sensor] ops={ops_m['held_acc']*100:.1f}% pol={pol_m['held_acc']*100:.1f}%",
          flush=True)
    torch.set_grad_enabled(False)

    br_train, br_held = _bracket_data(tok)
    mixed = _mixed_prompts(data["combined"], br_held)
    gate_ps = [r["gate"] for r in mixed]
    neutral_ps = neutral_corpus(500) + [PPL_NEUTRAL]
    hn = bus_tokens(rt, neutral_ps)
    hg = bus_tokens(rt, gate_ps)
    xh = hidden_tokens(rt, gate_ps)
    print(f"[data] mixed={len(hg)} neutral={len(hn)}", flush=True)

    pos = {"bracket": [p for p, _ in br_train],
           "ops": [r["prompt"] for r in data["ops3_train"]],
           "pol": [r["prompt"] for r in data["pol3_train"]]}
    neg = {"bracket": neutral_ps,
           "ops": [r["prompt"] for r in data["ops3_null"]]
                  + [r["prompt"] for r in data["ops3_idle"]] + neutral_ps,
           "pol": [r["prompt"] for r in data["pol3_null"]]
                  + [r["prompt"] for r in data["pol3_idle"]] + neutral_ps}
    keys = {n: _contrast(rt, pos[n], neg[n]) for n in ("bracket", "ops", "pol")}

    report = {"host": host, "n_mixed": len(hg), "n_neutral": len(hn),
              "sensors": {"ops": ops_m, "pol": pol_m}, "gates": {}, "readout": {}}
    gtask = {n: [_scores(h, keys[n]) for h in hg] for n in keys}
    gneutral = {n: [_scores(h, keys[n]) for h in hn] for n in keys}
    for n in keys:
        info = _threshold(gneutral[n], gtask[n])
        report["gates"][n] = info
        print(f"[gate:{n}] thr={info['thr']:.4f} nmax={info['neutral_max']:.4f} "
              f"tmin={info['task_min']:.4f} margin={info['margin']:.4f} "
              f"task_fire={info['task_fire']*100:.0f}% "
              f"neutral_fire={info['neutral_fire']*100:.2f}% feasible={info['feasible']}",
              flush=True)

    # Readout stays at the head's training position: final hidden h_-1. t* is diagnostic.
    for name, sensor, labels, key in (("ops", ops, OPS_LABELS, "intent"),
                                      ("pol", pol, POL_LABELS, "policy")):
        minus = star = nfire = 0
        for i, h in enumerate(hg):
            if gtask[name][i] <= report["gates"][name]["thr"]:
                continue
            nfire += 1
            y = mixed[i]["row"][key]
            p1 = sensor.logits(xh[i][-1:]).argmax(-1).item()
            j = int((F.normalize(h, dim=-1) @ keys[name].T).argmax())
            p2 = sensor.logits(xh[i][j:j + 1]).argmax(-1).item()
            minus += int(labels[p1] == y)
            star += int(labels[p2] == y)
        report["readout"][name] = {"n_fired": nfire,
                                   "h_minus1": minus / max(1, nfire),
                                   "h_tstar": star / max(1, nfire)}
        print(f"[read:{name}] n={nfire} h-1={minus/max(1,nfire)*100:.1f}% "
              f"h_t*={star/max(1,nfire)*100:.1f}%", flush=True)

    # Fallback requested: train readout heads on local h_t* and [h_t*; h_-1].
    def fit_readout(name, labels, keyname, split):
        rows = list(data[f"{split}_train"])
        nulls = list(data[f"{split}_null"]) + list(data[f"{split}_idle"])
        lmap = {v: i for i, v in enumerate(labels)}
        y = torch.tensor([lmap[r[keyname]] for r in rows])
        xt, xl, gt = token_feats(rt, [r["prompt"] for r in rows], keys[name])
        xn, _, gn = token_feats(rt, [r["prompt"] for r in nulls], keys[name])
        xs = PrefillSensor.fit(xt, y, xn, labels, slot="tstar", gate_X=gt, gate_null=gn)
        xc = torch.cat([xt, xl], dim=1)
        xnn = torch.cat([xn, torch.stack([torch.zeros_like(z) for z in xn])], dim=1)
        xm, xlm, _ = token_feats(rt, gate_ps, keys[name])
        xcm = torch.cat([xm, xlm], dim=1)
        ytrue = torch.tensor([lmap[mixed[i]["row"][keyname]] for i in range(len(mixed))])
        pt = xs.logits(xm).argmax(-1)
        cs = PrefillSensor.fit(xc, y, xnn, labels, slot="concat", gate_X=gt, gate_null=gn)
        pcc = cs.logits(xcm).argmax(-1)
        return {"tstar": float((pt == ytrue).float().mean()),
                "concat": float((pcc == ytrue).float().mean()),
                "n_train": len(rows)}

    report["readout_trained"] = {}
    for name, labels, keyname, split in (("ops", OPS_LABELS, "intent", "ops3"),
                                         ("pol", POL_LABELS, "policy", "pol3")):
        rr = fit_readout(name, labels, keyname, split)
        report["readout_trained"][name] = rr
        print(f"[train-read:{name}] t*={rr['tstar']*100:.1f}% "
              f"concat={rr['concat']*100:.1f}% (n={rr['n_train']})", flush=True)

    # Bracket gate must be closed on neutral prose; then the mounted bracket is bit-inert.
    br = load_nmod(args.bracket_dir, args.device)
    rt.mount(br)
    rt.mode = "eval"
    rt.route_mode = "prompt_max"
    br.keys[0] = keys["bracket"]
    rt.sim_thresholds[br.module_id] = report["gates"]["bracket"]["thr"]
    nids = tok(PPL_NEUTRAL, return_tensors="pt").input_ids.to(rt.device)
    with torch.no_grad():
        base = float(torch.exp(model(input_ids=nids, labels=nids).loss))
    rt.unmount(br.module_id)
    rt.mount(br)
    with torch.no_grad():
        mount = float(torch.exp(model(input_ids=nids, labels=nids).loss))
    drift = abs(mount - base) / base
    report["ppl"] = {"base": base, "mounted": mount, "drift": drift,
                     "gate": float(rt.last_prompt_scores.get(br.module_id, -1.0))}
    report["cofire"] = sum(all(gtask[n][i] > report["gates"][n]["thr"]
                               for n in ("bracket", "ops", "pol"))
                           for i in range(len(hg))) / len(hg)
    print(f"[cofire] {report['cofire']*100:.0f}% | ppl drift={drift*100:.4f}% "
          f"gate={report['ppl']['gate']:.4f}", flush=True)

    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
