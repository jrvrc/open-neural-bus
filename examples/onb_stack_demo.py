"""End-to-end ONB concurrent stack: compliance_pii + ops_intent + bracket + SQLite.

One prefill routes two 256-d sensor heads and one procedural bracket cartridge.  The sensor atoms
are executed against a live SQLite database; rotating a key mutates the DB, not a cartridge.
The script also measures the ONB prefill/decision path against a JSON-tool-calling prompt on the
same host (prompt tokens and time-to-first-token).

Example (Qwen2.5-1.5B artifacts from the public Modal runs):

    python examples/onb_stack_demo.py \
      --model Qwen/Qwen2.5-1.5B \
      --profile /out/phase3/b_profile.pt \
      --bracket /out/phase3/bracket \
      --device cuda

If ``--profile`` is omitted, the host is calibrated onto ``ONB-Canon-v1`` on the fly.
"""

import argparse
import bisect
import json
import os
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from onb import ONBRuntime, auto_calibrate_threshold, calibrate_host, load_canon, load_nmod
from onb.anchors import CALIBRATION_TEXTS
from onb.sensors import PrefillSensor
from onb.slot0 import contrast_span_pool
from onb.symbolic_runtime import SymbolicRuntime
from scripts.org_resolver_data import TENANTS
from scripts.phase2_concurrent_eval import OPS_LABELS, POL_LABELS
from scripts.phase2_signal_data import _p, build
from scripts.phase3_dual_sided import _bracket_data, adapt_grad, eval_bracket

PPL_NEUTRAL = ("The quiet river runs through the old town. The market opens at dawn and closes "
               "at dusk. A cool wind moves across the fields while the birds return. ") * 8
TOOL_SCHEMA = (
    'Tools: [{"name":"rotate_key","args":{"tenant":"string"}},'
    '{"name":"list_channels","args":{"tenant":"string"}},'
    '{"name":"revoke_access","args":{"tenant":"string"}},'
    '{"name":"audit_log","args":{"tenant":"string"}},'
    '{"name":"send_invite","args":{"tenant":"string","payload":"string"}}]'
)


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


def _bus_tokens(rt, prompts):
    layer = rt.profile.slots[0].layer_idx
    out = []
    for p in prompts:
        ids = rt.tokenizer(p, return_tensors="pt").input_ids.to(rt.device)
        hs = rt.model(input_ids=ids, output_hidden_states=True).hidden_states
        out.append(rt.encode_bus(hs[layer + 1][0], 0).float().cpu())
    return out


def _cache_bus(rt, prompts, cache):
    todo = [p for p in dict.fromkeys(prompts) if p not in cache]
    for p, h in zip(todo, _bus_tokens(rt, todo)):
        cache[p] = h


def _section_tokens(rt, prompt, idx, cache):
    if prompt not in cache:
        _cache_bus(rt, [prompt], cache)
    enc = rt.tokenizer(prompt, return_tensors="pt", return_offsets_mapping=True)
    starts = [i for i in range(len(prompt)) if prompt.startswith("User:", i)]
    if not starts:
        return cache[prompt]
    offs = enc.offset_mapping[0].tolist()
    keep = [j for j, (a, b) in enumerate(offs)
            if b > a and bisect.bisect_right(starts, a) - 1 == idx]
    return cache[prompt][keep] if keep else cache[prompt]


def _turns_from_prompt(p):
    return " ".join(ln[6:] for ln in p.splitlines() if ln.startswith("User: "))


def _augment(rows, br_train):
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


def _span_key(rt, pos_rows, neg_rows, idx, cache):
    """Trigger-only local key: the module turn minus tokens shared with the tenant turn."""
    def collect(rows):
        out = []
        for r in rows:
            p = r["prompt"]
            if p not in cache:
                _cache_bus(rt, [p], cache)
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
        return torch.cat(out, dim=0).mean(0)

    return torch.nn.functional.normalize(collect(pos_rows) - collect(neg_rows), dim=-1).unsqueeze(0)


def _pool(rows, key, cache, mode="top5"):
    return torch.stack([contrast_span_pool(cache[r["prompt"]], key, mode) for r in rows])


def fit_sensors(rt, data, br_train):
    """Fit 256-d, trigger-anchored top-5 span heads for ops and pol on the target host."""
    mix = data["mixed_train"]
    cache = {}
    all_rows = []
    for rows in data.values():
        all_rows += [r for r in rows if "prompt" in r]
    neutral = [_p(t, "Thanks.") for t in CALIBRATION_TEXTS] + [PPL_NEUTRAL]
    all_rows += [{"prompt": p} for p in neutral]
    for split in ("ops3", "pol3"):
        all_rows += _augment(list(data[f"{split}_train"]) + list(mix), br_train)
    _cache_bus(rt, [r["prompt"] for r in all_rows], cache)

    def fit(split, labels, key, idx):
        train_rows = _augment(list(data[f"{split}_train"]) + list(mix), br_train)
        held_rows = list(data[f"{split}_held"])
        null_rows = list(data[f"{split}_null"]) + list(data[f"{split}_idle"])
        keyvec = _span_key(rt, data[f"{split}_train"], [{"prompt": p} for p in neutral],
                           idx, cache)
        lmap = {v: i for i, v in enumerate(labels)}
        Xtr = _pool(train_rows, keyvec, cache)
        Xho = _pool(held_rows, keyvec, cache)
        Xnu = _pool(null_rows, keyvec, cache)
        ytr = torch.tensor([lmap[r[key]] for r in train_rows])
        yho = torch.tensor([lmap[r[key]] for r in held_rows])
        sensor = PrefillSensor.fit(Xtr, ytr, Xnu, labels, slot=f"span{idx}")
        acc, _ = sensor.accuracy(Xho, yho)
        return sensor, keyvec, acc

    ops, ops_key, ops_acc = fit("ops3", OPS_LABELS, "intent", 1)
    pol, pol_key, pol_acc = fit("pol3", POL_LABELS, "policy", 2)
    return (ops, pol), (ops_key, pol_key), {"ops_held": ops_acc, "pol_held": pol_acc}, cache

def measure_ppl(model, tok, device, prompt=PPL_NEUTRAL):
    ids = tok(prompt, return_tensors="pt").input_ids.to(device)
    with torch.no_grad():
        return float(torch.exp(model(input_ids=ids, labels=ids).loss))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--profile", default=None)
    ap.add_argument("--bracket", default="/out/phase3/bracket")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])
    ap.add_argument("--bracket-steps", type=int, default=5)
    ap.add_argument("--json-baseline", action="store_true")
    ap.add_argument("--report", default="/out/onb_stack_demo.json")
    args = ap.parse_args()

    dtype = getattr(torch, args.dtype)
    tok, model = load_host(args.model, args.device, dtype)
    if args.profile and os.path.exists(args.profile):
        prof = torch.load(args.profile, map_location="cpu", weights_only=False).to(args.device)
    else:
        canon = load_canon("ONB-Canon-v1")
        prof = calibrate_host(model, tok, args.device, args.model, k_kernel=48, k_bus=256,
                              n_slots=6, reference_anchors=canon.anchors,
                              probes=canon.probes, canon_id=canon.canon_id)
    rt = ONBRuntime(model, tok, prof, device=args.device, eps=0.25)
    rt.mode = "off"

    data = build()
    br_train, br_held = _bracket_data(tok)
    sensors, sensor_keys, sensor_metrics, cache = fit_sensors(rt, data, br_train)
    comb = data["combined"]
    print(f"[sensors] ops={sensor_metrics['ops_held']*100:.1f}% "
          f"pol={sensor_metrics['pol_held']*100:.1f}%", flush=True)

    # A single prompt, two trigger-anchored top-5 readouts.
    Xc_ops = _pool(comb, sensor_keys[0], cache)
    Xc_pol = _pool(comb, sensor_keys[1], cache)
    reads = {"ops": sensors[0].read(Xc_ops), "pol": sensors[1].read(Xc_pol)}
    preds = {"ops": [OPS_LABELS[i] for i in reads["ops"]["index"].tolist()],
             "pol": [POL_LABELS[i] for i in reads["pol"]["index"].tolist()]}

    # Exact SQLite execution + live mutation. The tenant is supplied by the demo data; the
    # behavior under test is the ops/pol readout and the bracket route.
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

    db = SymbolicRuntime.build_demo(":memory:", TENANTS)
    old = db.resolve("acme")["key"]
    db.rotate_key("acme", "K-MUT-77")
    new = db.resolve("acme")["key"]
    live = {"old": old, "new": new, "changed": old == "K-ACME-00" and new == "K-MUT-77"}

    # Bracket: 5-step up.weight re-seat, then exactness and idle drift.
    br = load_nmod(args.bracket, args.device)
    adapt_grad(rt, br, br_train, steps=args.bracket_steps, lr=5e-3)
    bracket = eval_bracket(rt, br, br_held, 32)

    rt.mode = "off"
    base_ppl = measure_ppl(model, tok, args.device)
    rt.mount(br)
    auto_calibrate_threshold(rt, per_cartridge=True, margin=0.02)
    rt.mode = "eval"
    mount_ppl = measure_ppl(model, tok, args.device)
    drift = abs(mount_ppl - base_ppl) / base_ppl
    idle_gate = float(rt.last_prompt_scores.get(br.module_id, -1.0))
    rt.unmount(br.module_id)
    rt.mode = "off"

    # ONB decision latency vs. a JSON tool-calling prompt on the same host.
    def timed(fn):
        if args.device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = fn()
        if args.device.startswith("cuda"):
            torch.cuda.synchronize()
        return out, time.perf_counter() - t0

    onb_tokens, onb_times = [], []
    json_tokens, json_times = [], []
    for r in comb:
        ids = tok(r["prompt"], return_tensors="pt").input_ids.to(args.device)
        onb_tokens.append(int(ids.shape[1]))

        def onb_step():
            bus = _bus_tokens(rt, [r["prompt"]])[0]
            xo = contrast_span_pool(bus, sensor_keys[0], "top5")
            xp = contrast_span_pool(bus, sensor_keys[1], "top5")
            ops = sensors[0].read(xo.unsqueeze(0))
            pol = sensors[1].read(xp.unsqueeze(0))
            db = SymbolicRuntime.build_demo(":memory:", TENANTS)
            return db.handle(r["tenant"], OPS_LABELS[int(ops["index"][0])],
                             POL_LABELS[int(pol["index"][0])], r["payload"])

        _, dt = timed(onb_step)
        onb_times.append(dt)

        if args.json_baseline:
            jp = (f"System: You are a strict tool router. {TOOL_SCHEMA}\n"
                  f"User: {r['turn1']} {r['turn2']} {r['turn3']}\nAssistant:")
            jids = tok(jp, return_tensors="pt").input_ids.to(args.device)
            json_tokens.append(int(jids.shape[1]))

            def json_step():
                with torch.no_grad():
                    return model.generate(jids, max_new_tokens=1, do_sample=False,
                                          pad_token_id=tok.eos_token_id)
            _, jt = timed(json_step)
            json_times.append(jt)

    bench = {
        "onb_prompt_tokens_mean": sum(onb_tokens) / len(onb_tokens),
        "onb_ttft_ms_mean": 1000 * sum(onb_times) / len(onb_times),
        "onb_ttft_ms_p50": 1000 * sorted(onb_times)[len(onb_times) // 2],
        "json_prompt_tokens_mean": (sum(json_tokens) / len(json_tokens)) if json_tokens else None,
        "json_ttft_ms_mean": (1000 * sum(json_times) / len(json_times)) if json_times else None,
        "json_ttft_ms_p50": (1000 * sorted(json_times)[len(json_times) // 2]) if json_times else None,
        "n": len(comb),
    }

    report = {
        "model": args.model,
        "n": len(comb),
        "sensor_solo": sensor_metrics,
        "sensor_gate_fire": {
            "ops": int(reads["ops"]["fired"].sum()),
            "pol": int(reads["pol"]["fired"].sum()),
        },
        "sqlite": {
            "completion_rate": completion / len(comb),
            "exact_rate": exact / len(comb),
            "key_contract_rate": key_ok / len(comb),
            "pii_leaks": leaks,
            "hallucinated_keys": hallucinated,
        },
        "live_mutation": live,
        "bracket": bracket,
        "idle_drift": {"base_ppl": base_ppl, "mounted_ppl": mount_ppl,
                       "drift": drift, "gate_score": idle_gate},
        "latency": bench,
    }
    os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
    with open(args.report, "w") as fh:
        json.dump(report, fh, indent=2)

    print(f"[sqlite] completion={completion/len(comb)*100:.1f}% "
          f"exact={exact/len(comb)*100:.1f}% key_contract={key_ok/len(comb)*100:.1f}% "
          f"pii_leaks={leaks} hallucinated={hallucinated}", flush=True)
    print(f"[live] {old} -> {new} changed={live['changed']}", flush=True)
    print(f"[bracket] exact={bracket['bracket_exact']*100:.1f}%", flush=True)
    print(f"[idle] PPL {base_ppl:.6f} -> {mount_ppl:.6f} drift={drift*100:.4f}% "
          f"gate={idle_gate:.4f}", flush=True)
    print(f"[tokens] ONB={bench['onb_prompt_tokens_mean']:.1f} "
          f"JSON={bench['json_prompt_tokens_mean']} | "
          f"ONB TTFT={bench['onb_ttft_ms_mean']:.1f}ms "
          f"JSON TTFT={bench['json_ttft_ms_mean']}", flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
