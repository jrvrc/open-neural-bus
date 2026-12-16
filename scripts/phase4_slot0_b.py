"""Slot-0 prompt-dilution gate check on Host B (1.5B), no sensor-head retraining."""

import argparse
import importlib.util
import json
import os
import sys

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from onb import ONBRuntime  # noqa: E402
from onb.cartridge import load_nmod  # noqa: E402
from onb.slot0 import LowRankProjection  # noqa: E402
from scripts.phase2_signal_data import IDLE, _p, build  # noqa: E402
from scripts.phase3_dual_sided import _bracket_data, _load_pp  # noqa: E402
from scripts.phase4_slot0 import PPL_NEUTRAL, _mixed_prompts  # noqa: E402

NEUTRAL = [_p(IDLE[i % len(IDLE)], "Thanks.", "No action needed.") for i in range(50)]


@torch.no_grad()
def bus_tokens(rt, prompts):
    layer = rt.profile.slots[0].layer_idx
    out = []
    for p in prompts:
        ids = rt.tokenizer(p, return_tensors="pt").input_ids.to(rt.device)
        hs = rt.model(input_ids=ids, output_hidden_states=True).hidden_states
        out.append(rt.encode_bus(hs[layer + 1][0], 0).float().cpu())
    return out


def _contrast(rt, pos, neg):
    p = torch.cat(bus_tokens(rt, pos), dim=0)
    n = torch.cat(bus_tokens(rt, neg), dim=0)
    return F.normalize(p.mean(0) - n.mean(0), dim=-1).unsqueeze(0)


def _thr(ns, ts):
    thr = max(ns) + 1e-3
    return {"thr": thr, "neutral_max": max(ns), "task_min": min(ts),
            "task_fire": sum(v > thr for v in ts) / max(1, len(ts))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--host", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--profile", default="/out/phase3/b_profile.pt")
    ap.add_argument("--bracket-dir", default="/out/phase3/bracket")
    ap.add_argument("--rank", type=int, default=24)
    ap.add_argument("--out", default="/out/phase4_slot0_b_report.json")
    args = ap.parse_args()

    torch.set_grad_enabled(False)
    pp = _load_pp()
    tok, model = pp.load_frozen(pp.find_qwen("1.5b", args.host), args.device)
    prof = torch.load(args.profile, map_location="cpu", weights_only=False).to(args.device)
    rt = ONBRuntime(model, tok, prof, device=args.device, route_mode="prompt_max")
    rt.mode = "off"

    data = build()
    br_train, br_held = _bracket_data(tok)
    mixed = _mixed_prompts(data["combined"], br_held)
    gate_ps = [r["gate"] for r in mixed]
    neutral_ps = NEUTRAL + [PPL_NEUTRAL]
    hn = bus_tokens(rt, neutral_ps)
    hg = bus_tokens(rt, gate_ps)
    print(f"[data] mixed={len(hg)} neutral={len(hn)}", flush=True)

    pos = {"bracket": [p for p, _ in br_train],
           "ops": [r["prompt"] for r in data["ops3_train"]],
           "pol": [r["prompt"] for r in data["pol3_train"]]}
    neg = {"bracket": NEUTRAL + [PPL_NEUTRAL],
           "ops": [r["prompt"] for r in data["ops3_null"]]
                  + [r["prompt"] for r in data["ops3_idle"]] + NEUTRAL + [PPL_NEUTRAL],
           "pol": [r["prompt"] for r in data["pol3_null"]]
                  + [r["prompt"] for r in data["pol3_idle"]] + NEUTRAL + [PPL_NEUTRAL]}

    keys, projs, thrs = {}, {}, {}
    for name in ("bracket", "ops", "pol"):
        keys[name] = _contrast(rt, pos[name], neg[name])
        projs[name] = LowRankProjection.fit(torch.cat(bus_tokens(rt, pos[name]), 0),
                                            torch.cat(bus_tokens(rt, neg[name]), 0),
                                            rank=args.rank)
        ns = [float(projs[name].scores(h)) for h in hn]
        ts = [float(projs[name].scores(h)) for h in hg]
        projs[name].threshold = _thr(ns, ts)["thr"]
        print(f"[proj:{name}] rank={projs[name].rank} thr={projs[name].threshold:.4f}",
              flush=True)

    report = {"host": args.host, "n_mixed": len(hg), "n_neutral": len(hn), "modes": {}}
    for mode in ("contrast", "projection", "projection_soft"):
        m = {}
        for name in ("bracket", "ops", "pol"):
            if mode == "contrast":
                ns = [float((F.normalize(h, dim=-1) @ keys[name].T).max()) for h in hn]
                ts = [float((F.normalize(h, dim=-1) @ keys[name].T).max()) for h in hg]
            else:
                ns = [float(projs[name].scores(h)) for h in hn]
                ts = [float(projs[name].scores(h)) for h in hg]
            info = _thr(ns, ts)
            thrs[(mode, name)] = info["thr"]
            m[name] = info
        co = 0
        for h in hg:
            vals = []
            for name in ("bracket", "ops", "pol"):
                if mode == "contrast":
                    vals.append(float((F.normalize(h, dim=-1) @ keys[name].T).max())
                                > thrs[(mode, name)])
                else:
                    vals.append(float(projs[name].scores(h)) > thrs[(mode, name)])
            co += int(all(vals))
        m["cofire"] = co / len(hg)
        if mode == "projection_soft":
            m["soft_mean"] = sum(float(torch.stack(
                [projs[n].gates(h, soft=True)[0].mean() for n in ("bracket", "ops", "pol")]
            ).mean()) for h in hg) / len(hg)
        report["modes"][mode] = m
        print(f"[gate:{mode}] cofire={m['cofire']*100:.0f}% | " + " ".join(
            f"{n} thr={m[n]['thr']:.3f} nmax={m[n]['neutral_max']:.3f} "
            f"tmin={m[n]['task_min']:.3f} fire={m[n]['task_fire']*100:.0f}%"
            for n in ("bracket", "ops", "pol")), flush=True)

    # Zero-drift check on the contrast-key path (bracket gate closed on the PPL text).
    br = load_nmod(args.bracket_dir, args.device)
    rt.mount(br)
    rt.mode = "eval"
    rt.route_mode = "prompt_max"
    br.keys[0] = keys["bracket"]
    rt.sim_thresholds[br.module_id] = thrs[("contrast", "bracket")]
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
    print(f"[ppl] drift={drift*100:.4f}% gate={report['ppl']['gate']:.4f}", flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
