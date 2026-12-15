"""Phase 1 (CPU, $0): `org_resolver` contextual sensor diagnostics + baselines.

Answers three questions before any GPU spend:
  1. Can a prefill sensor resolve held-out *contextual* templates (coref / negation) that the
     last turn alone cannot?
  2. Does the routing gate need slot 0, or a deeper contextualized slot?
  3. What do the naive baselines cost/score (last-turn embedder; prompt + JSON tool calling)?

Everything here runs on the frozen host; the probe is trained on cached hidden states.
"""

import argparse
import json
import os
import re
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from onb import ONBRuntime  # noqa: E402
from scripts.org_resolver_data import TENANTS, build  # noqa: E402


def _features(rt, prompts, slot):
    """Last-token representation at ``slot`` (bus-encoded) or the final normed hidden."""
    tok, model = rt.tokenizer, rt.model
    layer = None if slot == "final" else rt.profile.slots[slot].layer_idx
    feats = []
    for p in prompts:
        ids = tok(p, return_tensors="pt").input_ids.to(rt.device)
        out = model(input_ids=ids, output_hidden_states=True)
        if slot == "final":
            h = model.model.norm(out.hidden_states[-1][:, -1, :])
        else:
            h = out.hidden_states[layer + 1][:, -1, :]
            h = rt.encode_bus(h, slot)
        feats.append(h[0].float())
    return torch.stack(feats)


def _probe(Xtr, ytr, Xte, yte, hidden=0, steps=700, lr=1e-2, wd=1e-4, seed=0):
    torch.manual_seed(seed)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    d, k = A.shape[1], int(ytr.max()) + 1
    model = nn.Linear(d, k) if hidden == 0 else nn.Sequential(
        nn.Linear(d, hidden), nn.GELU(), nn.Dropout(0.1), nn.Linear(hidden, k))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    with torch.enable_grad():
        for _ in range(steps):
            opt.zero_grad()
            loss = F.cross_entropy(model(A), ytr)
            loss.backward()
            opt.step()
    with torch.no_grad():
        pred = model(B).argmax(-1)
    return float((pred == yte).float().mean()), model, (mu, sd)


def _gate(keys, queries):
    keys = F.normalize(keys.float(), dim=-1)
    queries = F.normalize(queries.float(), dim=-1)
    return (queries @ keys.T).max(-1).values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cart-dir", default=os.environ.get("ONB_CART_DIR", "/tmp/onb_vol2/carts_fix"))
    ap.add_argument("--json-eval", type=int, default=12)
    ap.add_argument("--hf", default=os.environ.get("ONB_HF", "Qwen/Qwen2.5-0.5B"))
    ap.add_argument("--save-sensor", default="/tmp/org_resolver_sensor.pt")
    args = ap.parse_args()

    torch.set_grad_enabled(False)
    import importlib.util

    abi_path = os.path.join(ROOT, "scripts", "kaggle_register_abi.py")
    spec = importlib.util.spec_from_file_location("abi_helpers", abi_path)
    phelp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(phelp)
    tok, model = phelp.pp.load_frozen(phelp.pp.find_qwen("0.5b", args.hf), "cpu")
    prof = torch.load(os.path.join(args.cart_dir, "host_profile.pt"), map_location="cpu",
                      weights_only=False)
    rt = ONBRuntime(model, tok, prof, device="cpu", eps=0.25)
    rt.mode = "off"

    data = build()
    tr, ho, nu = data["train"], data["held"], data["null"]
    ids = {t[0]: i for i, t in enumerate(TENANTS)}
    ytr = torch.tensor([ids[r["tenant"]] for r in tr])
    yho = torch.tensor([ids[r["tenant"]] for r in ho])

    full_tr = [r["full"] for r in tr]
    full_ho = [r["full"] for r in ho]
    last_tr = [r["last"] for r in tr]
    last_ho = [r["last"] for r in ho]
    full_nu = [r["full"] for r in nu]
    last_nu = [r["last"] for r in nu]

    slots = [0, 2, 4, "final"]
    report = {"n_train": len(tr), "n_held": len(ho), "slots": {}}
    for slot in slots:
        Xtr = _features(rt, full_tr, slot)
        Xho = _features(rt, full_ho, slot)
        Ltr = _features(rt, last_tr, slot)
        Lho = _features(rt, last_ho, slot)
        acc_ctx, _, _ = _probe(Xtr, ytr, Xho, yho, hidden=0)
        acc_mlp, model_m, stats = _probe(Xtr, ytr, Xho, yho, hidden=128)
        acc_last, _, _ = _probe(Ltr, ytr, Lho, yho, hidden=0)
        g_ho = _gate(Xtr, Xho)
        g_nu = _gate(Xtr, _features(rt, full_nu, slot))
        g_last = _gate(Xtr, Lho)
        thr = float(g_nu.max())
        report["slots"][str(slot)] = {
            "full_linear_held": acc_ctx,
            "full_mlp_held": acc_mlp,
            "last_turn_held": acc_last,
            "gate_held_mean": float(g_ho.mean()),
            "gate_held_min": float(g_ho.min()),
            "gate_null_max": thr,
            "gate_held_fire_rate": float((g_ho > thr).float().mean()),
            "gate_held_fire_rate_lastturn": float((g_last > thr).float().mean()),
        }
        print(f"[slot {slot}] full_lin={acc_ctx*100:5.1f}% full_mlp={acc_mlp*100:5.1f}% "
              f"last_turn={acc_last*100:5.1f}% | gate held_mean={g_ho.mean():.3f} "
              f"null_max={thr:.3f} fire={float((g_ho > thr).float().mean())*100:.0f}% "
              f"(last-turn-only fire={float((g_last > thr).float().mean())*100:.0f}%)", flush=True)

    from onb.sensors import PrefillSensor

    Xtr_f = _features(rt, full_tr, "final")
    Xho_f = _features(rt, full_ho, "final")
    Xnu_f = _features(rt, full_nu, "final")
    Gtr0, Gho0, Gnu0 = (_features(rt, full_tr, 0), _features(rt, full_ho, 0),
                        _features(rt, full_nu, 0))
    sensor = PrefillSensor.fit(Xtr_f, ytr, Xnu_f, labels=[t[0] for t in TENANTS],
                               slot="final", gate_X=Gtr0, gate_null=Gnu0)
    sens_acc, _ = sensor.accuracy(Xho_f, yho)
    s_ho, s_nu = sensor.read(Xho_f, Gho0), sensor.read(Xnu_f, Gnu0)
    report["sensor"] = {
        "slot": "final", "gate_slot": 0, "held_acc": sens_acc,
        "held_fire_rate": float(s_ho["fired"].float().mean()),
        "null_fire_rate": float(s_nu["fired"].float().mean()),
        "gate_threshold": sensor.gate_threshold,
        "saved": args.save_sensor,
    }
    sensor.save(args.save_sensor)
    print(f"[sensor final-readout/slot0-gate] held_acc={sens_acc*100:.1f}% | held_fire="
          f"{float(s_ho['fired'].float().mean())*100:.0f}% | null_fire="
          f"{float(s_nu['fired'].float().mean())*100:.0f}% | saved={args.save_sensor}", flush=True)

    # JSON tool-calling baseline: all aliases in context, one JSON reply.
    alias_lines = "\n".join(f"- {tid}: {name} (aliases: {short}, the {ind} group)"
                            for tid, name, short, ind in TENANTS)
    picks = ho[:: max(1, len(ho) // args.json_eval)][: args.json_eval]
    ok, lat, toks = 0, [], []
    for r in picks:
        prompt = ("You resolve the tenant for a support dialogue. Reply with JSON only: "
                  '{"tenant": "<id>"}.\nTenants:\n' + alias_lines +
                  "\nDialogue:\n" + "\n".join(f"User: {t}" for t in r["turns"]) + "\nJSON:")
        toks.append(len(tok.encode(prompt)))
        t0 = time.time()
        out = model.generate(tok(prompt, return_tensors="pt").input_ids, max_new_tokens=20,
                             do_sample=False, pad_token_id=tok.eos_token_id)
        lat.append(time.time() - t0)
        txt = tok.decode(out[0], skip_special_tokens=True)
        m = re.search(r'"tenant"\s*:\s*"([a-z]+)"', txt)
        ok += int(bool(m) and m.group(1) == r["tenant"])
    report["json_baseline"] = {
        "n": len(picks), "acc": ok / max(1, len(picks)),
        "prompt_tokens_mean": sum(toks) / max(1, len(toks)),
        "latency_s_mean": sum(lat) / max(1, len(lat)),
    }
    print(json.dumps(report, indent=2))
    print(f"[JSON baseline] acc={ok}/{len(picks)} | prompt_tokens~{sum(toks)/max(1,len(toks)):.0f} "
          f"| {sum(lat)/max(1,len(lat)):.2f}s/req", flush=True)


if __name__ == "__main__":
    main()
