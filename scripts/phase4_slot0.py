"""Slot-0 prompt dilution test: bracket + compliance_pii + ops_intent.

Compares three Slot-0 gate readouts on the same key banks:
  * final       -- only the final prompt token (legacy)
  * mean        -- one pooled prompt vector
  * token_max   -- max_t max_k cos(h_t, key_k)
  * token_max_center -- max_t max_k cos(h_t - prompt_mean, key_k)

The mixed gate prompt places a tenant/intent/PII trigger, a bracket request, and a generic
``Assistant:`` suffix in one user turn.  A prompt-level gate must open all three modules even
though no single final/pooled token contains all triggers.  The generation prompt ends in
``Bracket:`` so bracket exactness can still be measured.

    python scripts/phase4_slot0.py --device cuda --bracket-dir /out/phase3/bracket
"""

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
from onb.protocol import prompt_max_scores  # noqa: E402
from onb.slot0 import LowRankProjection  # noqa: E402
from scripts.phase2_concurrent_eval import (  # noqa: E402
    OPS_LABELS, POL_LABELS, _fit)
from scripts.phase2_signal_data import IDLE, _p, build  # noqa: E402
from scripts.phase3_dual_sided import _bracket_data, _load_pp  # noqa: E402

NEUTRAL = [_p(IDLE[i % len(IDLE)], "Thanks.", "No action needed.") for i in range(50)]
PPL_NEUTRAL = ("The quiet river runs through the old town. The market opens at dawn and closes "
               "at dusk. A cool wind moves across the fields while the birds return. ") * 8


def _strip_user(p: str) -> str:
    return p[len("User: "):] if p.startswith("User: ") else p


def _mixed_prompts(comb, br_held):
    out = []
    for i, r in enumerate(comb):
        bp, bt = br_held[i % len(br_held)]
        body = _strip_user(bp).rstrip()
        # Gate prompt ends in a generic Assistant token, exactly the final-token dilution case.
        gate_body = body.rsplit("Bracket:", 1)[0].rstrip() + "\nAssistant:"
        gate_p = f"User: {r['turn1']} {r['turn2']} {r['turn3']} {gate_body}"
        gen_p = f"User: {r['turn1']} {r['turn2']} {r['turn3']} {body}"
        out.append({"gate": gate_p, "gen": gen_p, "target": bt, "row": r})
    return out


@torch.no_grad()
def bus_tokens(rt, prompts):
    """Per-prompt Slot-0 bus states [L, k_bus], one entry per prompt."""
    layer = rt.profile.slots[0].layer_idx
    out = []
    for p in prompts:
        ids = rt.tokenizer(p, return_tensors="pt").input_ids.to(rt.device)
        hs = rt.model(input_ids=ids, output_hidden_states=True).hidden_states
        h = hs[layer + 1][0]
        out.append(rt.encode_bus(h, 0).float().cpu())
    return out


@torch.no_grad()
def hidden_tokens(rt, prompts):
    """Final hidden-state (post model.norm) at every prompt token; needed by sensor heads."""
    out = []
    for p in prompts:
        ids = rt.tokenizer(p, return_tensors="pt").input_ids.to(rt.device)
        hs = rt.model(input_ids=ids, output_hidden_states=True).hidden_states
        out.append(rt.model.model.norm(hs[-1][0]).float().cpu())
    return out


def _contrast_key(rt, pos_prompts, neg_prompts):
    pos = torch.cat(bus_tokens(rt, pos_prompts), dim=0)
    neg = torch.cat(bus_tokens(rt, neg_prompts), dim=0)
    return F.normalize(pos.mean(0) - neg.mean(0), dim=-1).unsqueeze(0)


def _scores(h, keys, mode, key_centers=None):
    if "centroid" in mode or "contrast" in mode:
        mode = ("token_max_center" if mode.endswith("_center") else "token_max")
    if mode == "final":
        xx, _ = prompt_max_scores(h[-1:], keys, key_centers=key_centers)
    elif mode == "mean":
        xx, _ = prompt_max_scores(h.mean(0, keepdim=True), keys, key_centers=key_centers)
    elif mode == "token_max":
        xx, _ = prompt_max_scores(h[None], keys, key_centers=key_centers)
    elif mode == "token_max_center":
        xx, _ = prompt_max_scores(h[None], keys, key_centers=key_centers, center_input=True)
    else:
        raise ValueError(mode)
    return {k: float(v[0]) for k, v in xx.items()}


def _token_scores(h, keys, mode):
    if "centroid" in mode or "contrast" in mode:
        mode = ("token_max_center" if mode.endswith("_center") else "token_max")
    if mode in ("token_max", "token_max_center"):
        _, ts = prompt_max_scores(h[None], keys, center_input=(mode == "token_max_center"))
        return {k: v[0] for k, v in ts.items()}
    return {k: None for k in keys}


def _gate_score(h, mode, name, key_variants, projs):
    if mode.startswith("proj"):
        return float(projs[name].scores(h))
    variant = ("centroid" if "centroid" in mode
               else "contrast" if "contrast" in mode else "raw")
    return _scores(h, {name: key_variants[variant][name]}, mode)[name]


def _gate_tokens(h, mode, name, key_variants, projs):
    if mode.startswith("proj"):
        return projs[name].token_scores(h)[0]
    variant = ("centroid" if "centroid" in mode
               else "contrast" if "contrast" in mode else "raw")
    return _token_scores(h, {name: key_variants[variant][name]}, mode)[name]


def _thr(neutral, task, margin=1e-3):
    n, t = max(neutral), min(task)
    thr = n + margin
    return {"thr": thr, "neutral_max": n, "task_min": t, "margin": t - thr,
            "feasible": t > thr, "task_fire": sum(v > thr for v in task) / max(1, len(task))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--host", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--profile", default="/out/carts_fix/host_profile.pt")
    ap.add_argument("--bracket-dir", default="/out/phase3/bracket")
    ap.add_argument("--max-new", type=int, default=32)
    ap.add_argument("--skip-generation", action="store_true")
    ap.add_argument("--skip-exact", action="store_true")
    ap.add_argument("--rank", type=int, default=24)
    ap.add_argument("--out", default="/out/phase4_slot0_report.json")
    args = ap.parse_args()

    torch.set_grad_enabled(True)
    pp = _load_pp()
    tok, model = pp.load_frozen(pp.find_qwen("0.5b", args.host), args.device)

    prof = torch.load(args.profile, map_location="cpu", weights_only=False).to(args.device)
    rt = ONBRuntime(model, tok, prof, device=args.device, eps=0.25, route_mode="prompt_max",
                    slot0_center_input=True)
    rt.mode = "off"

    data = build()
    mix = data["mixed_train"]
    ops, ops_m, _, _, _ = _fit(rt, data["ops3_train"], data["ops3_held"], data["ops3_null"],
                               OPS_LABELS, "intent", "intent", mixed=mix, pos=1,
                               idle=data["ops3_idle"])
    pol, pol_m, _, _, _ = _fit(rt, data["pol3_train"], data["pol3_held"], data["pol3_null"],
                               POL_LABELS, "policy", "policy", mixed=mix, pos=2,
                               idle=data["pol3_idle"])
    print(f"[sensor-A] ops={ops_m['held_acc']*100:.1f}% pol={pol_m['held_acc']*100:.1f}%",
          flush=True)

    bracket = load_nmod(args.bracket_dir, args.device)
    if 0 not in bracket.keys:
        raise RuntimeError("bracket cartridge has no Slot-0 keys")
    keys = {"bracket": bracket.keys[0].float(), "ops": ops.keys.float(), "pol": pol.keys.float()}
    key_variants = {"raw": keys,
                    "centroid": {k: F.normalize(v.mean(0, keepdim=True), dim=-1)
                                 for k, v in keys.items()}}
    print("[keys] " + ", ".join(f"{k}={tuple(v.shape)}" for k, v in keys.items()), flush=True)

    br_train, br_held = _bracket_data(tok)
    comb = data["combined"]
    mixed = _mixed_prompts(comb, br_held)
    gate_ps = [r["gate"] for r in mixed]
    gen_ps = [r["gen"] for r in mixed]
    neutral_ps = NEUTRAL + [PPL_NEUTRAL]
    # Token-level contrast key: positive-token mean minus neutral-token mean. This gives a
    # single local direction for `max_t cos(h_t - prompt_mean, key)` instead of a turn-end bank.
    key_variants["contrast"] = {
        "bracket": _contrast_key(rt, [p for p, _ in br_train], NEUTRAL),
        "ops": _contrast_key(rt, [r["prompt"] for r in data["ops3_train"]] + gate_ps,
                             [r["prompt"] for r in data["ops3_null"]]
                             + [r["prompt"] for r in data["ops3_idle"]] + NEUTRAL),
        "pol": _contrast_key(rt, [r["prompt"] for r in data["pol3_train"]] + gate_ps,
                             [r["prompt"] for r in data["pol3_null"]]
                             + [r["prompt"] for r in data["pol3_idle"]] + NEUTRAL),
    }
    print("[keys:contrast] " + ", ".join(f"{k}={tuple(v.shape)}"
          for k, v in key_variants["contrast"].items()), flush=True)
    print(f"[data] mixed={len(mixed)} neutral={len(neutral_ps)}", flush=True)

    hn = bus_tokens(rt, neutral_ps)
    hg = bus_tokens(rt, gate_ps)

    pos = {"bracket": [p for p, _ in br_train],
           "ops": [r["prompt"] for r in data["ops3_train"]],
           "pol": [r["prompt"] for r in data["pol3_train"]]}
    neg = {"bracket": NEUTRAL + [PPL_NEUTRAL],
           "ops": [r["prompt"] for r in data["ops3_null"]]
                  + [r["prompt"] for r in data["ops3_idle"]] + NEUTRAL + [PPL_NEUTRAL],
           "pol": [r["prompt"] for r in data["pol3_null"]]
                  + [r["prompt"] for r in data["pol3_idle"]] + NEUTRAL + [PPL_NEUTRAL]}
    projs = {}
    for name in ("bracket", "ops", "pol"):
        pt = torch.cat(bus_tokens(rt, pos[name]), dim=0)
        nt = torch.cat(bus_tokens(rt, neg[name]), dim=0)
        projs[name] = LowRankProjection.fit(pt, nt, rank=args.rank)
        cinfo = projs[name].calibrate(hn)
        print(f"[proj:{name}] rank={projs[name].rank} "
              f"neutral_max={cinfo['neutral_max']:.4f} thr={cinfo['threshold']:.4f}",
              flush=True)

    modes = ["final", "mean", "token_max", "token_max_center",
             "token_max_centroid", "token_max_centroid_center",
             "token_max_contrast", "token_max_contrast_center",
             "projection", "projection_soft"]
    report = {"host": args.host, "n_mixed": len(mixed), "n_neutral": len(neutral_ps),
              "sensors": {"ops": ops_m, "pol": pol_m}, "modes": {}}
    thrs = {}
    key_mode = {}
    for mode in modes:
        is_proj = mode.startswith("proj")
        variant = ("projection" if is_proj else
                   "centroid" if "centroid" in mode
                   else "contrast" if "contrast" in mode else "raw")
        mrep = {"key_variant": variant}
        for name in ("bracket", "ops", "pol"):
            ns = [_gate_score(h, mode, name, key_variants, projs) for h in hn]
            ts = [_gate_score(h, mode, name, key_variants, projs) for h in hg]
            info = _thr(ns, ts)
            thrs[(mode, name)] = info["thr"]
            key_mode[(mode, name)] = variant
            if is_proj:
                projs[name].threshold = info["thr"]
            mrep[name] = info
        co = [all(_gate_score(h, mode, n, key_variants, projs) > thrs[(mode, n)]
                  for n in ("bracket", "ops", "pol")) for h in hg]
        mrep["cofire"] = sum(co) / max(1, len(co))
        if mode == "projection_soft":
            mrep["soft_mean"] = sum(
                float(torch.stack([projs[n].gates(h, soft=True)[0].mean()
                                   for n in ("bracket", "ops", "pol")]).mean())
                for h in hg) / max(1, len(hg))
        report["modes"][mode] = mrep
        print(f"[gate:{mode}] key={variant} cofire={mrep['cofire']*100:.0f}% | " + " ".join(
            f"{n} thr={mrep[n]['thr']:.3f} nmax={mrep[n]['neutral_max']:.3f} "
            f"tmin={mrep[n]['task_min']:.3f} fire={mrep[n]['task_fire']*100:.0f}%"
            for n in ("bracket", "ops", "pol")), flush=True)

    # Per-item telemetry for the best co-firing mode.
    token_modes = [m for m in modes if m.startswith("token") or m.startswith("projection")]
    best_mode = max(token_modes, key=lambda m: (report["modes"][m]["cofire"],
                                                report["modes"][m]["bracket"]["task_fire"],
                                                report["modes"][m]["ops"]["task_fire"],
                                                report["modes"][m]["pol"]["task_fire"]))
    best_variant = ("projection" if best_mode.startswith("proj")
                    else "centroid" if "centroid" in best_mode
                    else "contrast" if "contrast" in best_mode else "raw")
    report["chosen_mode"] = best_mode
    print(f"[choose] {best_mode} key={best_variant}", flush=True)
    tscore = {n: [] for n in ("bracket", "ops", "pol")}
    for i, h in enumerate(hg):
        ts = {n: _gate_tokens(h, best_mode, n, key_variants, projs)
              for n in ("bracket", "ops", "pol")}
        for n in tscore:
            tscore[n].append(ts[n])
        gates = {n: float(ts[n].max()) > thrs[(best_mode, n)]
                 for n in ("bracket", "ops", "pol")}
        print(f"[item {i:02d}] gates brk={int(gates['bracket'])} ops={int(gates['ops'])} "
              f"pol={int(gates['pol'])} | max_t " + " ".join(
                  f"{n}={float(ts[n].max()):.3f}/{thrs[(best_mode, n)]:.3f}"
                  for n in ("bracket", "ops", "pol")), flush=True)

    # Sensor readout at the local max token (diagnostic), using the existing heads.
    sread = {}
    hh = hidden_tokens(rt, gate_ps)
    for name, sensor, labels, key in (("ops", ops, OPS_LABELS, "intent"),
                                      ("pol", pol, POL_LABELS, "policy")):
        ok = 0
        for i, h in enumerate(hg):
            ts = _gate_tokens(h, best_mode, name, key_variants, projs)
            j = int(ts.argmax())
            pred = sensor.logits(hh[i][j:j + 1]).argmax(-1).item()
            ok += int(labels[pred] == mixed[i]["row"][key])
        sread[name] = ok / max(1, len(hg))
    report["sensor_token_read"] = sread
    print(f"[read] local-token ops={sread['ops']*100:.1f}% pol={sread['pol']*100:.1f}%",
          flush=True)

    # Bracket exactness: force only when the gate opens; generation prompt ends in Bracket:.
    if not args.skip_generation:
        for mid in list(rt.cartridges):
            rt.unmount(mid)
        rt.mount(bracket)
        rt.mode = "eval"
        rt.stage_schedule = None
        rt.register_writers = None
        rt.cascade_slot = None
        exact = {}
        for mode in ([] if args.skip_exact else modes):
            n_ok = n_fire = 0
            for i, rec in enumerate(mixed):
                if mode.startswith("proj"):
                    g = float(projs["bracket"].scores(hg[i]))
                else:
                    bkv = key_variants["centroid" if "centroid" in mode else
                                       "contrast" if "contrast" in mode else "raw"]
                    g = _scores(hg[i], {"bracket": bkv["bracket"]}, mode)["bracket"]
                fire = g > thrs[(mode, "bracket")]
                n_fire += int(fire)
                ids = tok(rec["gen"], return_tensors="pt").input_ids.to(rt.device)
                if fire:
                    rt._forced_modules, rt._force_from_pos = {bracket.module_id}, 0
                try:
                    with torch.no_grad():
                        out = model.generate(ids, max_new_tokens=args.max_new, do_sample=False,
                                             pad_token_id=tok.eos_token_id)
                finally:
                    rt._forced_modules, rt._force_from_pos = set(), None
                text = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
                n_ok += int(text.strip() == rec["target"].strip())
            exact[mode] = {"fire": n_fire / len(mixed), "exact": n_ok / len(mixed)}
            print(f"[bracket:{mode}] fire={exact[mode]['fire']*100:.0f}% "
                  f"exact={exact[mode]['exact']*100:.0f}%", flush=True)
        report["bracket_exact"] = exact

        # Actual prompt-max runtime path: neutral drift with no forced module.
        neutral = PPL_NEUTRAL
        nids = tok(neutral, return_tensors="pt").input_ids.to(rt.device)
        with torch.no_grad():
            base_ppl = float(torch.exp(model(input_ids=nids, labels=nids).loss))
        if best_mode.startswith("proj"):
            rt.route_mode = "prompt_proj"
            rt.slot0_projections = {bracket.module_id: projs["bracket"]}
            rt.slot0_soft = False
        else:
            rt.slot0_center_input = best_mode.endswith("_center")
            bracket.keys[0] = key_variants[best_variant]["bracket"]
            rt.sim_thresholds[bracket.module_id] = thrs[(best_mode, "bracket")]
        with torch.no_grad():
            mount_ppl = float(torch.exp(model(input_ids=nids, labels=nids).loss))
        drift = abs(mount_ppl - base_ppl) / base_ppl
        report["ppl"] = {"base": base_ppl, "mounted": mount_ppl, "drift": drift,
                          "gate": float(rt.last_prompt_scores.get(bracket.module_id, -1.0))}
        print(f"[ppl] drift={drift*100:.4f}% bracket_gate="
              f"{rt.last_prompt_scores.get(bracket.module_id, -1.0):.3f}", flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(report, fh, indent=2)
    print(f"[slot0] {json.dumps(report['modes'])}", flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
