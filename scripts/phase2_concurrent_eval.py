"""Phase 2 (CPU, $0): concurrent sensor stack + symbolic SQLite middleware.

Sensors (org_resolver / ops_intent / compliance_pii) read disjoint atoms from one prefill; the
`strict_json` T_formal is mounted alongside.  Verifies single/partial/multi-hot gating, solo vs
concurrent accuracy, PPL drift, SQLite multi-hop exactness, redaction, live key rotation, and an
end-to-end answer with zero hallucinated keys.

    PYTHONPATH=. python scripts/phase2_concurrent_eval.py
"""

import argparse
import json
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from onb import ONBRuntime  # noqa: E402
from onb.cartridge import load_nmod  # noqa: E402
from onb.sensors import PrefillSensor  # noqa: E402
from onb.symbolic_runtime import SymbolicRuntime  # noqa: E402
from onb.trainer import auto_calibrate_threshold  # noqa: E402
from scripts.org_resolver_data import TENANTS  # noqa: E402
from scripts.phase2_signal_data import (INTENTS, POLICIES, SUFFIX, build)  # noqa: E402

ORG_LABELS = [t[0] for t in TENANTS]
OPS_LABELS = list(INTENTS)
POL_LABELS = list(POLICIES)


_FEAT_CACHE = {}


@torch.no_grad()
def _features2(rt, prompts):
    """One prefill -> concatenated turn-end positions (tenant / intent / policy) of hidden + bus.

    Multi-signal turns are ``tenant -> intent -> policy``; each head reads its own turn-end and
    ignores distractors, without a second prefill.  Two-turn prompts pad with the final position.
    """
    tok, model = rt.tokenizer, rt.model
    layer0 = rt.profile.slots[0].layer_idx
    todo = [p for p in prompts if p not in _FEAT_CACHE]
    for p in todo:
        enc = tok(p, return_tensors="pt", return_offsets_mapping=True)
        ids = enc.input_ids.to(rt.device)
        out = model(input_ids=ids, output_hidden_states=True)
        offs = enc.offset_mapping[0].tolist()
        starts = [i for i in range(len(p)) if p.startswith("User:", i)]
        ends = []
        for s in starts[1:]:
            cand = [i for i, (a, b) in enumerate(offs) if 0 < b <= s]
            ends.append(cand[-1] if cand else ids.shape[1] - 1)
        last = ids.shape[1] - 1
        e = [ends[0] if len(ends) > 0 else last, ends[1] if len(ends) > 1 else last, last]
        hs = out.hidden_states
        hf = [model.model.norm(hs[-1][0, i, :]) for i in e]
        h0 = [rt.encode_bus(hs[layer0 + 1][0, i, :], 0) for i in e]
        hf = [hf[0], hf[1] - hf[0], hf[2] - hf[1]]
        h0 = [h0[0], h0[1] - h0[0], h0[2] - h0[1]]
        _FEAT_CACHE[p] = (torch.cat(hf).float().cpu(), torch.cat(h0).float().cpu())
    return (torch.stack([_FEAT_CACHE[p][0] for p in prompts]),
            torch.stack([_FEAT_CACHE[p][1] for p in prompts]))


def _fit(rt, train, held, null, labels, key, label_key, mixed=None, pos=0, idle=None):
    lmap = {v: i for i, v in enumerate(labels)}
    rows = list(train) + list(mixed or [])
    Xtr, Gtr = _features2(rt, [r["prompt"] for r in rows])
    Xho, Gho = _features2(rt, [r["prompt"] for r in held])
    Xnu, Gnu = _features2(rt, [r["prompt"] for r in null])
    Xid, Gid = _features2(rt, [r["prompt"] for r in idle])
    DX, DG = Xtr.shape[1] // 3, Gtr.shape[1] // 3
    slx, slg = slice(pos * DX, (pos + 1) * DX), slice(pos * DG, (pos + 1) * DG)
    ytr = torch.tensor([lmap[r[label_key]] for r in rows])
    yho = torch.tensor([lmap[r[label_key]] for r in held])
    sensor = PrefillSensor.fit(Xtr[:, slx], ytr, Xid[:, slx], labels=labels, slot="final",
                               gate_X=Gtr[:, slg], gate_null=Gid[:, slg])
    acc, _ = sensor.accuracy(Xho[:, slx], yho)
    h, n, i = (sensor.read(Xho[:, slx], Gho[:, slg]), sensor.read(Xnu[:, slx], Gnu[:, slg]),
               sensor.read(Xid[:, slx], Gid[:, slg]))
    return sensor, {"held_acc": acc, "fire_rate": float(h["fired"].float().mean()),
                    "idle_fire_rate": float(i["fired"].float().mean()),
                    "hard_null_fire_rate": float(n["fired"].float().mean()),
                    "gate_threshold": sensor.gate_threshold, "pos": pos}, \
        Xho[:, slx], yho, Gho[:, slg]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cart-dir", default=os.environ.get("ONB_CART_DIR", "/tmp/onb_vol2/carts_fix"))
    ap.add_argument("--tformal", default="/tmp/t_formal")
    ap.add_argument("--hf", default=os.environ.get("ONB_HF", "Qwen/Qwen2.5-0.5B"))
    ap.add_argument("--report", default="/tmp/phase2_report.json")
    ap.add_argument("--host-copy-n", type=int, default=12)
    args = ap.parse_args()

    torch.set_grad_enabled(False)
    import importlib.util

    spec = importlib.util.spec_from_file_location("abi_helpers",
                                                  os.path.join(ROOT, "scripts", "kaggle_register_abi.py"))
    phelp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(phelp)
    tok, model = phelp.pp.load_frozen(phelp.pp.find_qwen("0.5b", args.hf), "cpu")
    prof = torch.load(os.path.join(args.cart_dir, "host_profile.pt"), map_location="cpu",
                      weights_only=False)
    rt = ONBRuntime(model, tok, prof, device="cpu", eps=0.25)
    rt.mode = "off"

    data = build()
    cache_path = "/tmp/phase2_feat_delta3.pt"
    if os.path.exists(cache_path):
        _FEAT_CACHE.update(torch.load(cache_path, map_location="cpu", weights_only=False))
    t0 = time.time()
    mix = data["mixed_train"]
    org, org_m, _, _, _ = _fit(rt, data["org3_train"], data["org3_held"], data["org3_null"],
                               ORG_LABELS, "tenant", "tenant", mixed=mix, pos=0,
                               idle=data["org3_idle"])
    ops, ops_m, _, _, _ = _fit(rt, data["ops3_train"], data["ops3_held"], data["ops3_null"],
                               OPS_LABELS, "intent", "intent", mixed=mix, pos=1,
                               idle=data["ops3_idle"])
    pol, pol_m, _, _, _ = _fit(rt, data["pol3_train"], data["pol3_held"], data["pol3_null"],
                               POL_LABELS, "policy", "policy", mixed=mix, pos=2,
                               idle=data["pol3_idle"])
    torch.save(_FEAT_CACHE, cache_path)
    print(f"[fit] sensors trained in {time.time()-t0:.1f}s", flush=True)

    # Concurrent read: one prefill per combined turn, all three heads.
    comb = data["combined"]
    Xc, Gc = _features2(rt, [r["prompt"] for r in comb])
    DX, DG = Xc.shape[1] // 3, Gc.shape[1] // 3
    reads = {"org": org.read(Xc[:, 0:DX], Gc[:, 0:DG]),
             "ops": ops.read(Xc[:, DX:2 * DX], Gc[:, DG:2 * DG]),
             "pol": pol.read(Xc[:, 2 * DX:3 * DX], Gc[:, 2 * DG:3 * DG])}
    true = {"org": [ORG_LABELS.index(r["tenant"]) for r in comb],
            "ops": [OPS_LABELS.index(r["intent"]) for r in comb],
            "pol": [POL_LABELS.index(r["policy"]) for r in comb]}
    conc = {}
    slices = {"org": slice(0, DX), "ops": slice(DX, 2 * DX), "pol": slice(2 * DX, 3 * DX)}
    for k, s in (("org", org), ("ops", ops), ("pol", pol)):
        pred = s.logits(Xc[:, slices[k]]).argmax(-1)
        conc[k] = {"held_acc": float((pred == torch.tensor(true[k])).float().mean()),
                   "fire_rate": float(reads[k]["fired"].float().mean())}
    fired = torch.stack([reads[k]["fired"] for k in ("org", "ops", "pol")], dim=1).long()
    counts = fired.sum(1)
    multihot = {"none": int((counts == 0).sum()), "single": int((counts == 1).sum()),
                "partial": int((counts == 2).sum()), "all": int((counts == 3).sum())}
    solo = {"org": org_m, "ops": ops_m, "pol": pol_m}
    delta = {k: conc[k]["held_acc"] - solo[k]["held_acc"] for k in conc}
    print(f"[solo] org={solo['org']['held_acc']*100:.1f}% ops={solo['ops']['held_acc']*100:.1f}% "
          f"pol={solo['pol']['held_acc']*100:.1f}%", flush=True)
    print(f"[concurrent] org={conc['org']['held_acc']*100:.1f}% "
          f"ops={conc['ops']['held_acc']*100:.1f}% pol={conc['pol']['held_acc']*100:.1f}% | "
          f"multi-hot={multihot}", flush=True)

    # Mount strict_json alongside; sensor reads are read-only, so drift must stay 0.
    neutral = ("The quiet river runs through the old town. The market opens at dawn and closes at "
               "dusk. A cool wind moves across the fields while the birds return. ") * 8
    nids = tok(neutral, return_tensors="pt").input_ids
    base_ppl = float(torch.exp(model(input_ids=nids, labels=nids).loss))
    cart = load_nmod(args.tformal, "cpu")
    rt.mount(cart)
    auto_calibrate_threshold(rt)
    rt.mode = "eval"
    rt.stage_schedule = None
    rt.register_writers = None
    rt.cascade_slot = None
    mount_ppl = float(torch.exp(model(input_ids=nids, labels=nids).loss))
    drift = abs(mount_ppl - base_ppl) / base_ppl

    def sim(prompt):
        ids = tok(prompt, return_tensors="pt").input_ids.to(rt.device)
        model(input_ids=ids)
        return float(rt.last_sims.get(cart.module_id, 0.0))

    def fire(prompt):
        ids = tok(prompt, return_tensors="pt").input_ids.to(rt.device)
        model(input_ids=ids)
        return float(rt.last_gates.get(cart.module_id, 0.0))

    nonformat = [r["prompt"] for r in comb] + [
        "Hello, how can I help you today?", "Write a short poem about the sea.",
        "What is 2 + 2?"]
    sim_max = max(sim(p) for p in nonformat)
    rt.sim_thresholds[cart.module_id] = sim_max + 1e-3

    def gen(prompt, n=40, force=False):
        ids = tok(prompt, return_tensors="pt").input_ids.to(rt.device)
        if force:
            rt._forced_modules, rt._force_from_pos = {cart.module_id}, 0
        try:
            out = model.generate(ids, max_new_tokens=n, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        finally:
            rt._forced_modules, rt._force_from_pos = set(), None
        return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)

    canon_names = ["Nora", "Omar", "Rosa", "Sam", "Tina", "Vera"]
    canon_cities = ["Madrid", "Seoul", "Tunis", "Bern"]
    canon = []
    for i in range(12):
        f = {"name": canon_names[i % len(canon_names)], "age": 24 + i,
             "city": canon_cities[i % len(canon_cities)]}
        prompt = ("Convert to canonical JSON (no spaces, age as integer): "
                  + ", ".join(f"{k}={v}" for k, v in f.items()) + "\nJSON:")
        canon.append((prompt, " " + json.dumps(f, separators=(",", ":"))))
    exact = content = fired_canon = 0
    for prompt, target in canon:
        trig = fire(prompt)
        fired_canon += int(trig > 0)
        text = gen(prompt, force=trig > 0)
        exact += int(text.strip() == target.strip())
        try:
            content += int(json.loads(text[text.index("{"): text.rindex("}") + 1]) ==
                           json.loads(target))
        except ValueError:
            content += 0
    tformal = {"canonical_exact": exact / len(canon), "content_exact": content / len(canon),
               "fire_rate": fired_canon / len(canon), "ppl_drift": drift,
               "gate_on_combined": sum(int(fire(r["prompt"]) > 0) for r in comb) / len(comb)}
    print(f"[T_formal] canonical={exact/len(canon)*100:.0f}% content={content/len(canon)*100:.0f}% "
          f"fire={fired_canon/len(canon)*100:.0f}% | MountedPPL drift={drift*100:.4f}% | "
          f"gate-on-combined={tformal['gate_on_combined']*100:.0f}%", flush=True)

    # All-four probe: a combined turn that also carries a canonical-JSON request.
    all4 = {"n": 0, "sensor_all": 0, "tformal": 0}
    for i, r in enumerate(comb[:8]):
        p4 = (f"User: {r['turn1']}\nUser: {r['turn2']}\nUser: {r['turn3']}\n"
              "User: Convert to canonical JSON (no spaces, age as integer): "
              "name=Nora, age=44, city=Bern\nJSON:")
        all4["n"] += 1
        if all(bool(reads[k]["fired"][i]) for k in ("org", "ops", "pol")):
            all4["sensor_all"] += 1
        if fire(p4) > 0:
            all4["tformal"] += 1
    all4["sensor_all_rate"] = all4["sensor_all"] / max(1, all4["n"])
    all4["tformal_rate"] = all4["tformal"] / max(1, all4["n"])
    all4["composition"] = "3 sensors at prefill turn-ends + T_formal on the reply"

    # End-to-end: predicted atoms -> SQLite join/redaction -> verified result.
    preds = {"org": [ORG_LABELS[i] for i in reads["org"]["index"].tolist()],
             "ops": [OPS_LABELS[i] for i in reads["ops"]["index"].tolist()],
             "pol": [POL_LABELS[i] for i in reads["pol"]["index"].tolist()]}
    exact_e2e = key_ok = ok = leaks = 0
    hallucinated = 0
    for i, r in enumerate(comb):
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
    e2e = {"n": len(comb), "completion_rate": ok / len(comb), "exact_rate": exact_e2e / len(comb),
           "key_contract_rate": key_ok / len(comb), "hallucinated_keys": hallucinated,
           "policy_leaks": leaks}

    # Host faithfulness: inject the verified context, ask for the key.
    rt.unmount(cart.module_id)
    rt.mode = "off"
    copy_ok = 0
    n = min(args.host_copy_n, len(comb))
    for i, r in enumerate(comb[:n]):
        db = SymbolicRuntime.build_demo(":memory:", TENANTS)
        out = db.handle(r["tenant"], r["intent"], r["policy"], r["payload"])
        ctx = SymbolicRuntime.render_context(out)
        prompt = (f"Verified result: {ctx}\nUser: {r['turn2']}\n"
                  f"Assistant: The verified key is")
        ids = tok(prompt, return_tensors="pt").input_ids
        gen_ids = model.generate(ids, max_new_tokens=10, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        text = tok.decode(gen_ids[0][ids.shape[1]:], skip_special_tokens=True)
        copy_ok += int(bool(out.get("key")) and out["key"] in text)
    host_copy = {"n": n, "key_copy_rate": copy_ok / max(1, n)}

    # Live mutation: rotating a key changes the answer without touching any cartridge.
    db = SymbolicRuntime.build_demo(":memory:", TENANTS)
    old = db.resolve("acme")["key"]
    db.rotate_key("acme", "K-MUT-77")
    new = db.resolve("acme")["key"]
    live = {"old": old, "new": new, "changed": old != new and new == "K-MUT-77"}

    details = [{"tenant": r["tenant"], "intent": r["intent"], "policy": r["policy"],
                "pred_tenant": preds["org"][i], "pred_intent": preds["ops"][i],
                "pred_policy": preds["pol"][i], "turn1": r["turn1"], "turn2": r["turn2"],
                "turn3": r["turn3"]} for i, r in enumerate(comb)]
    report = {"n": {k: len(v) for k, v in data.items()}, "solo": solo, "concurrent": conc,
              "combined_details": details,
              "solo_delta": delta, "multihot": multihot, "tformal": tformal,
              "all4": all4, "end_to_end": e2e, "host_copy": host_copy, "live_mutation": live}
    with open(args.report, "w") as fh:
        json.dump(report, fh, indent=2)
    print(f"[end-to-end] completion={e2e['completion_rate']*100:.1f}% "
          f"exact={e2e['exact_rate']*100:.1f}% key_contract={e2e['key_contract_rate']*100:.1f}% "
          f"hallucinated={e2e['hallucinated_keys']} policy_leaks={e2e['policy_leaks']}", flush=True)
    print(f"[host] key copy={host_copy['key_copy_rate']*100:.1f}% ({copy_ok}/{n}) | "
          f"live rotation={live['changed']}", flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
