"""Phase 3: dual-sided calibration (shared-vocabulary logit pullback).

Solves a per-slot bus map ``T_pullback`` from Host A to Host B using only shared single-token
anchors in the two unembeddings (no task prompts), composes it into each cartridge's ``up.weight``
and measures cross-host transfer:
  * ``strict_json`` (procedural T_formal) -> canonical JSON on Host B
  * ``h1`` (factual proper-noun KV)        -> held entity->country on Host B
  * ``org_resolver`` (sensor)              -> canonical-bus zero-shot on Host B

Variants: Host A baseline, Host B zero-shot, anchor-only (64/128/256), full-vocab reference, and a
permuted-anchor control.  Also reports the held-vocabulary residual of each map.

    python scripts/phase3_dual_sided.py --device cuda --host-b Qwen/Qwen2.5-1.5B
"""

import argparse
import importlib.util
import json
import os
import random
import re
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from onb import ONBRuntime, calibrate_host  # noqa: E402
from onb.align import _solve_alignment, decode_linear_map, get_unembedding_weight  # noqa: E402
from onb.anchors import ANCHOR_PROBES, CONCEPT_WORDS  # noqa: E402
from onb.cartridge import load_nmod, save_nmod  # noqa: E402
from onb.sensors import PrefillSensor  # noqa: E402
from onb.trainer import (  # noqa: E402
    _build_training_variants, _sequence_example, _sequence_loss,
    adapt_cartridge, auto_calibrate_threshold, freeze_for_adaptation, train_cartridge)
from scripts.org_resolver_data import TENANTS, build as build_org  # noqa: E402


def _load_pp():
    spec = importlib.util.spec_from_file_location(
        "pp", os.path.join(ROOT, "scripts", "kaggle_paraphrase_transfer.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def shared_pairs(tok_a, tok_b):
    words = list(CONCEPT_WORDS) + [str(d) for d in range(10)] + [
        "{", "}", "[", "]", ":", ",", '"', "true", "false", "null", " ", "\n",
        "the", "and", "of", "to", "in", "is", "for", "on", "with", "not"]
    out, seen = [], set()

    def add(a, b, w):
        if len(a) == 1 and len(b) == 1 and tok_a.decode(a) == tok_b.decode(b):
            if (a[0], b[0]) not in seen:
                out.append((a[0], b[0], w))
                seen.add((a[0], b[0]))

    for w in words:
        add(tok_a.encode(w, add_special_tokens=False), tok_b.encode(w, add_special_tokens=False), w)
    vocab = min(tok_a.vocab_size, tok_b.vocab_size, 151936)
    for i in range(vocab):
        s = tok_a.decode([i])
        if re.fullmatch(r"[A-Za-z]{2,}", s) and tok_b.decode([i]) == s:
            add([i], [i], s)
            if len(out) >= 1200:
                break
    return out


def bus_features(rt, prompts, slots=(2, 3, 4, 5)):
    tok, model = rt.tokenizer, rt.model
    layers = [rt.profile.slots[s].layer_idx for s in slots]
    feats = []
    with torch.no_grad():
        for p in prompts:
            ids = tok(p, return_tensors="pt").input_ids.to(rt.device)
            out = model(input_ids=ids, output_hidden_states=True)
            feats.append(torch.cat([rt.encode_bus(out.hidden_states[l + 1][:, -1, :], s)[0]
                                    for s, l in zip(slots, layers)]).float())
    return torch.stack(feats)


def reseat(cart, prof_a, prof_b, u_a, u_b, anchors=None, perm=None, ridge=1e-4):
    """Compose a bus pullback into ``up``; returns held-row residual diagnostics."""
    t_ids = [a for a, _, _ in anchors] if anchors else None
    s_ids = [b for _, b, _ in anchors] if anchors else None
    if perm is not None and anchors:
        t_ids = [t_ids[i] for i in perm]
    rels = []
    for s in sorted(prof_a.slots):
        sa, sb = prof_a.slots[s], prof_b.slots[s]
        M = _solve_alignment(u_a, u_b, sa, sb, ridge=ridge, teacher_row_ids=t_ids,
                             student_row_ids=s_ids)
        up = cart.slot_mlps[str(s)].up.weight.data
        cart.slot_mlps[str(s)].up.weight.data = (M.to(up.device, up.dtype) @ up)
    return cart


def held_residual(prof_a, prof_b, u_a, u_b, anchors, n=256, seed=0):
    t_ids = [a for a, _, _ in anchors]
    s_ids = [b for _, b, _ in anchors]
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(u_a.shape[0], generator=g).tolist()
    held = [i for i in perm if i not in set(t_ids)][:n]
    rels = []
    for s in sorted(prof_a.slots):
        sa, sb = prof_a.slots[s], prof_b.slots[s]
        M = _solve_alignment(u_a, u_b, sa, sb, ridge=1e-4, teacher_row_ids=t_ids,
                             student_row_ids=s_ids)
        J_t = u_a.float() @ decode_linear_map(sa).to(u_a.device).float()
        J_s = u_b.float() @ decode_linear_map(sb).to(u_b.device).float()
        rels.append(float((J_s[held] @ M - J_t[held]).norm() / J_t[held].norm()))
    return sum(rels) / len(rels)


def _canonical_data(tok, n_train=160, n_held=40):
    spec = importlib.util.spec_from_file_location(
        "tf", os.path.join(ROOT, "scripts", "t_formal_cpu.py"))
    tf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tf)

    def single(ws):
        return [w for w in ws if len(tok.encode(" " + w, add_special_tokens=False)) == 1]

    rng = random.Random(0)
    train = [tf._example(rng, single(tf.TRAIN_NAMES), single(tf.TRAIN_CITIES))
             for _ in range(n_train)]
    held = [tf._example(rng, single(tf.HELD_NAMES), single(tf.HELD_CITIES))
            for _ in range(n_held)]
    return train, held


def _bracket_data(tok, n_train=160, n_held=40):
    spec = importlib.util.spec_from_file_location(
        "tf", os.path.join(ROOT, "scripts", "t_formal_cpu.py"))
    tf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tf)

    def single(ws):
        return [w for w in ws if len(tok.encode(" " + w, add_special_tokens=False)) == 1]

    def example(rng, names, cities):
        f = {"name": rng.choice(names), "age": rng.randint(18, 70), "city": rng.choice(cities)}
        prompt = ("Convert to bracket form [key=value] with no spaces: "
                  + ", ".join(f"{k}={v}" for k, v in f.items()) + "\nBracket:")
        target = " " + "".join(f"[{k}={f[k]}]" for k in ("name", "age", "city"))
        return prompt, target

    rng = random.Random(0)
    tn, tc = single(tf.TRAIN_NAMES), single(tf.TRAIN_CITIES)
    hn, hc = single(tf.HELD_NAMES), single(tf.HELD_CITIES)
    return ([example(rng, tn, tc) for _ in range(n_train)],
            [example(rng, hn, hc) for _ in range(n_held)])


def full_residual(prof_a, prof_b, u_a, u_b, n=256, seed=0):
    g = torch.Generator().manual_seed(seed)
    held = torch.randperm(u_a.shape[0], generator=g).tolist()[:n]
    rels = []
    for s in sorted(prof_a.slots):
        sa, sb = prof_a.slots[s], prof_b.slots[s]
        M = _solve_alignment(u_a, u_b, sa, sb, ridge=1e-4)
        J_t = u_a.float() @ decode_linear_map(sa).to(u_a.device).float()
        J_s = u_b.float() @ decode_linear_map(sb).to(u_b.device).float()
        rels.append(float((J_s[held] @ M - J_t[held]).norm() / J_t[held].norm()))
    return sum(rels) / len(rels)


def eval_tformal(rt, cart, held, max_new=40):
    for mid in list(rt.cartridges):
        rt.unmount(mid)
    if cart is not None:
        rt.mount(cart)
    rt.mode = "eval"
    rt.sim_threshold, rt.sim_thresholds = (-1.0, {}) if cart is not None else (0.6, {})
    rt.stage_schedule = None
    rt.register_writers = None
    rt.cascade_slot = None
    exact = content = 0
    for prompt, target in held:
        ids = rt.tokenizer(prompt, return_tensors="pt").input_ids.to(rt.device)
        with torch.no_grad():
            out = rt.model.generate(ids, max_new_tokens=max_new, do_sample=False,
                                    pad_token_id=rt.tokenizer.eos_token_id)
        text = rt.tokenizer.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
        exact += int(text.strip() == target.strip())
        try:
            got = json.loads(text[text.index("{"): text.rindex("}") + 1])
            content += int(got == json.loads(target))
        except ValueError:
            pass
    return {"canonical_exact": exact / len(held), "content_exact": content / len(held)}


def eval_bracket(rt, cart, held, max_new=32):
    for mid in list(rt.cartridges):
        rt.unmount(mid)
    if cart is not None:
        rt.mount(cart)
    rt.mode = "eval"
    rt.sim_threshold, rt.sim_thresholds = (-1.0, {}) if cart is not None else (0.6, {})
    rt.stage_schedule = None
    exact = 0
    for prompt, target in held:
        ids = rt.tokenizer(prompt, return_tensors="pt").input_ids.to(rt.device)
        with torch.no_grad():
            out = rt.model.generate(ids, max_new_tokens=max_new, do_sample=False,
                                    pad_token_id=rt.tokenizer.eos_token_id)
        text = rt.tokenizer.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
        exact += int(text.strip() == target.strip())
    return {"bracket_exact": exact / len(held)}


def _h1_facts(tok):
    from scripts.kaggle_register_chain3 import ENTITIES
    from scripts.kaggle_register_abi import COUNTRIES
    countries = [c for c in COUNTRIES if len(tok.encode(" " + c, add_special_tokens=False)) == 1]
    n_chains, variants = 14, 4
    triples = [(ENTITIES[v * n_chains + i], countries[i])
               for v in range(variants) for i in range(n_chains)]
    facts = [(f"The homeland of {e} is", f" {c}") for e, c in triples]
    held = facts[3 * n_chains:]
    return facts, held


def eval_factual(rt, cart, cases):
    for mid in list(rt.cartridges):
        rt.unmount(mid)
    rt.mount(cart)
    rt.mode = "eval"
    rt.sim_threshold, rt.sim_thresholds = -1.0, {}
    ok = 0
    for prompt, target in cases:
        with torch.no_grad():
            pred, _ = rt.predict_next_token(prompt)
        ok += int(pred.strip() == target.strip())
    return ok / max(1, len(cases))


def adapt_grad(rt, cart, data, steps, lr=5e-3):
    rt.mount(cart)
    rt.train_module_id = cart.module_id
    rt.mode = "train"
    up = freeze_for_adaptation(cart)
    opt = torch.optim.AdamW(up, lr=lr, weight_decay=0.0)
    variants = _build_training_variants(rt, data)
    for step in range(1, steps + 1):
        opt.zero_grad()
        for v in variants:
            ids, labels = _sequence_example(random.choice(v.prompt_variants), v.target_ids)
            loss = _sequence_loss(rt, ids, labels) / len(variants)
            loss.backward()
        torch.nn.utils.clip_grad_norm_(up, 1.0)
        opt.step()
    rt.mode = "off"
    rt.train_module_id = None
    return cart


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--host-a", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--host-b", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--a-profile", default="/tmp/onb_vol2/carts_fix/host_profile.pt")
    ap.add_argument("--b-profile", default="/tmp/phase3/b_profile.pt")
    ap.add_argument("--carts", default="/tmp/onb_vol2/carts_fix")
    ap.add_argument("--tformal-dir", default="/tmp/phase3/t_formal")
    ap.add_argument("--out", default="/tmp/phase3_report.json")
    ap.add_argument("--probes", type=int, default=512)
    ap.add_argument("--max-new", type=int, default=40)
    ap.add_argument("--sensor-slots", default="5")
    ap.add_argument("--adapt-steps", default="5,10")
    ap.add_argument("--ridge", type=float, default=1e-4)
    args = ap.parse_args()

    pp = _load_pp()
    tok_a, model_a = pp.load_frozen(pp.find_qwen("0.5b", args.host_a), args.device)
    tok_b, model_b = pp.load_frozen(pp.find_qwen("1.5b", args.host_b), args.device)
    prof_a = torch.load(args.a_profile, map_location="cpu", weights_only=False)
    os.makedirs(os.path.dirname(args.b_profile) or ".", exist_ok=True)
    if os.path.exists(args.b_profile):
        prof_b = torch.load(args.b_profile, map_location="cpu", weights_only=False)
        print(f"[hosts] B profile <- {args.b_profile}", flush=True)
    else:
        ref = {k: v.detach().float().cpu() for k, v in prof_a.reference_anchors.items()}
        probes = ANCHOR_PROBES[: args.probes] if (args.probes and not ref) else None
        prof_b = calibrate_host(model_b, tok_b, args.device, "qwen2.5-1.5b",
                                k_kernel=prof_a.k_kernel, k_bus=prof_a.k_bus,
                                n_slots=len(prof_a.slots), reference_anchors=ref,
                                probes=probes)
        torch.save(prof_b, args.b_profile)
        print(f"[hosts] B profile saved -> {args.b_profile}", flush=True)
    prof_a = prof_a.to(args.device)
    prof_b = prof_b.to(args.device)
    rt_a = ONBRuntime(model_a, tok_a, prof_a, device=args.device, eps=0.25)
    rt_b = ONBRuntime(model_b, tok_b, prof_b, device=args.device, eps=0.25)

    u_a = get_unembedding_weight(model_a).detach().float()
    u_b = get_unembedding_weight(model_b).detach().float()
    pairs = shared_pairs(tok_a, tok_b)
    print(f"[anchors] shared single-token anchors={len(pairs)} | vocab A={u_a.shape[0]} "
          f"B={u_b.shape[0]}", flush=True)
    n_anchor = min(1024, len(pairs))
    anchors = pairs[:n_anchor]

    train, held = _canonical_data(tok_a)
    if os.path.isdir(args.tformal_dir) and os.path.exists(
            os.path.join(args.tformal_dir, "manifest.json")):
        tformal = load_nmod(args.tformal_dir, args.device)
        print(f"[tformal] loaded {args.tformal_dir}", flush=True)
    else:
        os.makedirs(args.tformal_dir, exist_ok=True)
        tformal = train_cartridge(rt_a, "org.onb.strict_json", train, rank=64, steps=200,
                                  lr=3e-3, batch_size=8, verbose=True)
        save_nmod(tformal, args.tformal_dir)
        print(f"[tformal] trained+saved {args.tformal_dir}", flush=True)

    br_train, br_held = _bracket_data(tok_a)
    br_dir = os.path.join(os.path.dirname(args.tformal_dir) or ".", "bracket")
    if os.path.exists(os.path.join(br_dir, "manifest.json")):
        bracket = load_nmod(br_dir, args.device)
        print(f"[bracket] loaded {br_dir}", flush=True)
    else:
        bracket = train_cartridge(rt_a, "org.onb.bracket", br_train, rank=64, steps=200,
                                  lr=3e-3, batch_size=8, verbose=True)
        os.makedirs(br_dir, exist_ok=True)
        save_nmod(bracket, br_dir)
        print(f"[bracket] trained+saved {br_dir}", flush=True)

    facts, h1_held = _h1_facts(tok_a)
    h1_path = os.path.join(args.carts, "h1")
    h1 = load_nmod(h1_path, args.device) if os.path.isdir(h1_path) else None

    # Sensor: train on Host A's canonical late-slot bus, read Host B bus zero-shot.
    org = build_org()
    tr_p = [r["full"] for r in org["train"]]
    ho_p = [r["full"] for r in org["held"]]
    nu_p = [r["full"] for r in org["null"]]
    lmap = {t[0]: i for i, t in enumerate(TENANTS)}
    ytr = torch.tensor([lmap[r["tenant"]] for r in org["train"]])
    yho = torch.tensor([lmap[r["tenant"]] for r in org["held"]])
    slots = tuple(int(x) for x in args.sensor_slots.split(",") if x != "")
    Xtr = bus_features(rt_a, tr_p, slots).cpu()
    Xho = bus_features(rt_a, ho_p, slots).cpu()
    Xnu = bus_features(rt_a, nu_p, slots).cpu()
    sensor = PrefillSensor.fit(Xtr, ytr, Xnu, labels=[t[0] for t in TENANTS],
                               slot=str(slots), gate_X=Xtr, gate_null=Xnu)
    sensor_a, _ = sensor.accuracy(Xho, yho)
    Xho_b = bus_features(rt_b, ho_p, slots).cpu()
    sensor_b, _ = sensor.accuracy(Xho_b, yho)
    sb = sensor.read(Xho_b)
    anchor_prompts = ANCHOR_PROBES[:512]
    XA = bus_features(rt_a, anchor_prompts, slots).cpu()
    XB = bus_features(rt_b, anchor_prompts, slots).cpu()
    R = torch.linalg.solve(XB.T @ XB + 1e-2 * torch.eye(XB.shape[1]), XB.T @ XA)
    Xho_b_map = Xho_b @ R
    sensor_map, _ = sensor.accuracy(Xho_b_map, yho)
    sb_map = sensor.read(Xho_b_map)
    print(f"[sensor] bus A={sensor_a*100:.1f}% B_zero={sensor_b*100:.1f}% "
          f"B_anchor_map={sensor_map*100:.1f}% (fire {float(sb_map['fired'].float().mean())*100:.0f}%)",
          flush=True)

    results = {"hosts": {"A": args.host_a, "B": args.host_b}, "n_anchors": n_anchor,
               "sensor": {"A_bus": sensor_a, "B_bus_zero_shot": sensor_b,
                          "B_bus_anchor_map": sensor_map,
                          "B_bus_fire": float(sb["fired"].float().mean())}}
    variants = {"A": None, "B_base": "base", "B_none": None, "B_full": None,
                "B_shuffle": "shuffle", f"B_anchor{n_anchor}": "anchor"}
    for n in (64, 128, 256, 512, 1024):
        if n <= n_anchor:
            variants[f"B_anchor{n}"] = "anchor"

    specs = (("tformal", tformal, held, eval_tformal, args.tformal_dir),
             ("bracket", bracket, br_held, eval_bracket, br_dir),
             ("h1", h1, h1_held, eval_factual, h1_path))
    for name, base, cases, eval_fn, path in specs:
        if base is None:
            continue
        table = {}
        for vname, kind in variants.items():
            if kind == "base":
                cart = None
            else:
                cart = load_nmod(path, args.device)
                if kind in ("anchor", "shuffle", "full"):
                    if kind == "anchor":
                        n = int(vname.split("anchor")[1])
                        cart = reseat(cart, prof_a, prof_b, u_a, u_b, anchors=anchors[:n],
                                      ridge=args.ridge)
                    elif kind == "shuffle":
                        perm = torch.randperm(len(anchors)).tolist()
                        cart = reseat(cart, prof_a, prof_b, u_a, u_b, anchors=anchors,
                                      perm=perm, ridge=args.ridge)
                    else:
                        cart = reseat(cart, prof_a, prof_b, u_a, u_b, ridge=args.ridge)
            rt = rt_a if vname == "A" else rt_b
            if name == "h1":
                val = eval_fn(rt, cart, cases) if cart is not None else 0.0
            else:
                val = eval_fn(rt, cart, cases, args.max_new)
            table[vname] = val
        results[name] = table
        resid = held_residual(prof_a, prof_b, u_a, u_b, anchors, n=128)
        fres = full_residual(prof_a, prof_b, u_a, u_b, n=128)
        results[f"{name}_held_vocab_residual"] = resid
        results[f"{name}_full_vocab_residual"] = fres
        print(f"[{name}] {json.dumps(table)} | anchor_res={resid:.4f} full_res={fres:.4f}",
              flush=True)
    import gc
    del rt_a, model_a
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    steps = [int(x) for x in args.adapt_steps.split(",") if x]
    adapt = {}
    for st in steps:
        c = load_nmod(br_dir, args.device)
        adapt_grad(rt_b, c, br_train, steps=st, lr=5e-3)
        adapt[st] = eval_bracket(rt_b, c, br_held)
    results["bracket_adapt_B"] = adapt
    adapt_pb = {}
    for st in (5, 10):
        c = load_nmod(br_dir, args.device)
        c = reseat(c, prof_a, prof_b, u_a, u_b, anchors=anchors, ridge=args.ridge)
        adapt_grad(rt_b, c, br_train, steps=st, lr=5e-3)
        adapt_pb[st] = eval_bracket(rt_b, c, br_held)
    results["bracket_pullback_then_adapt_B"] = adapt_pb
    print(f"[bracket-adapt] B={json.dumps(adapt)} | pullback+adapt={json.dumps(adapt_pb)}",
          flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(results, fh, indent=2)
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
