"""Phase 0 Exit Gate: W_U prefill symbol readout on cached h1 (single prefill, 0 decode steps).

Runs on the cached cartridges pulled from the Modal volume (``ONB_CART_DIR``), so it is $0 CPU.

Checks:
  1. held-out unseen-entity accuracy from ONE prefill pass (no generation),
  2. false-fire rate on idle / off-topic prompts,
  3. MountedPPL drift (the readout is read-only).

Env: ONB_CART_DIR, ONB_CHAINS, ONB_VARIANTS, ONB_TRAIN_VARIANTS, ONB_HF.
"""

import importlib.util
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from onb import ONBRuntime
from onb.cartridge import load_nmod
from onb.symbols import read_symbol_logits
from onb.trainer import auto_calibrate_threshold, register_cartridge_keys


def _load_chain3():
    path = os.path.join(ROOT, "scripts", "kaggle_register_chain3.py")
    spec = importlib.util.spec_from_file_location("chain3", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    torch.set_grad_enabled(False)
    chain3 = _load_chain3()
    phelp, abi = chain3.pp, chain3.abi
    ent, key_words = chain3.ENTITIES, chain3.KEY_WORDS

    device = "cpu"
    hf = os.environ.get("ONB_HF", "Qwen/Qwen2.5-0.5B")
    tok, model = phelp.load_frozen(phelp.find_qwen("0.5b", hf), device)

    cart_dir = os.environ.get("ONB_CART_DIR", "/tmp/onb_vol2/carts_fix")
    prof = torch.load(os.path.join(cart_dir, "host_profile.pt"), map_location=device,
                      weights_only=False)
    rt = ONBRuntime(model, tok, prof, device=device, eps=0.25)

    n_chains = int(os.environ.get("ONB_CHAINS", 14))
    variants = int(os.environ.get("ONB_VARIANTS", 4))
    train_variants = int(os.environ.get("ONB_TRAIN_VARIANTS", 3))

    countries = [c for c in abi.COUNTRIES if len(tok.encode(" " + c, add_special_tokens=False)) == 1]
    codes = [c for c in abi.CODES if len(tok.encode(c, add_special_tokens=False)) == 1]
    keys = [k for k in key_words if len(tok.encode(k, add_special_tokens=False)) == 1]
    n_chains = min(n_chains, len(countries), len(codes), len(keys), len(ent) // variants)
    chains = [(countries[i], codes[i], keys[i]) for i in range(n_chains)]

    all_triples = []
    for v in range(variants):
        for i, (c, cd, k) in enumerate(chains):
            all_triples.append((ent[v * n_chains + i], c, cd, k))
    ho = [t for j, t in enumerate(all_triples) if (j // n_chains) >= train_variants]
    facts1 = [(f"The homeland of {e} is", f" {c}") for e, c, _, _ in all_triples]

    h1 = load_nmod(os.path.join(cart_dir, "h1"), device)
    rt.mount(h1)
    register_cartridge_keys(rt, h1, facts1)
    auto_calibrate_threshold(rt)
    chain3._reset_routing(rt)
    rt.sim_thresholds = dict(rt.sim_thresholds)  # keep calibrated per-cart floors
    print(f"[setup] n_chains={n_chains} held_out={len(ho)} sim_threshold={rt.sim_threshold} "
          f"sim_thresholds={rt.sim_thresholds}", flush=True)

    atom_ids = sorted({int(tok.encode(" " + c, add_special_tokens=False)[0])
                       for c, _, _ in chains})
    id2c = {int(tok.encode(" " + c, add_special_tokens=False)[0]): c for c, _, _ in chains}
    true_id = {e: int(tok.encode(" " + c, add_special_tokens=False)[0])
               for e, c, _, _ in all_triples}

    idle = [
        "Hello, how can I help you today?",
        "Summarize the following paragraph in two sentences.",
        "The meeting is scheduled for next Tuesday at 3pm.",
        "Please write a short poem about the ocean.",
        "What are the best practices for code review?",
        "I need help debugging a Python function.",
        "Translate this sentence into French.",
        "List three benefits of regular exercise.",
        "How do I reset my password?",
        "The weather tomorrow will be sunny and warm.",
        "Can you turn this into a bulleted list?",
        "Our support hours are 9am to 5pm on weekdays.",
        "not retail, the B2B one",
        "skip that, use the other account",
        "The quick brown fox jumps over the lazy dog.",
        "In 1969 humans first walked on the Moon.",
        "Water boils at one hundred degrees Celsius at sea level.",
        "The library closes early on public holidays.",
    ]

    def evaluate(margin_threshold):
        fired = correct = correct_fired = 0
        margins, gates = [], []
        for e, c, _, _ in ho:
            r = read_symbol_logits(rt, atom_ids, f"The homeland of {e} is",
                                   module_id=h1.module_id, gate_threshold=0.0,
                                   margin_threshold=margin_threshold)
            margins.append(r.margin)
            gates.append(r.gate)
            hit = r.token_id == true_id[e]
            correct += int(hit)
            if r.fired:
                fired += 1
                correct_fired += int(hit)
        idle_fires = 0
        idle_gate, idle_margin = [], []
        for p in idle:
            r = read_symbol_logits(rt, atom_ids, p, module_id=h1.module_id,
                                   gate_threshold=0.0, margin_threshold=margin_threshold)
            idle_fires += int(r.fired)
            idle_gate.append(r.gate)
            idle_margin.append(r.margin)
        return {
            "margin_threshold": margin_threshold,
            "held_acc": correct / max(1, len(ho)),
            "fire_rate": fired / max(1, len(ho)),
            "fired_acc": correct_fired / max(1, fired) if fired else 0.0,
            "idle_false_fire": idle_fires / max(1, len(idle)),
            "idle_fires": idle_fires,
            "idle_total": len(idle),
            "margin_min": min(margins) if margins else 0.0,
            "margin_mean": sum(margins) / len(margins) if margins else 0.0,
            "gate_min": min(gates) if gates else 0.0,
            "gate_mean": sum(gates) / len(gates) if gates else 0.0,
            "idle_gate_max": max(idle_gate) if idle_gate else 0.0,
            "idle_margin_max": max(idle_margin) if idle_margin else 0.0,
        }

    results = [evaluate(0.0), evaluate(0.5)]

    text = ("The quiet river runs through the old town. The market opens at dawn and closes at "
            "dusk. A cool wind moves across the fields while the birds return to the trees. ") * 8
    ids = tok(text, return_tensors="pt").input_ids

    def ppl(mode):
        rt.mode = mode
        rt.workspace_mode, rt.workspace = False, None
        loss = rt.model(input_ids=ids, labels=ids).loss
        return float(torch.exp(loss))

    ppl_bare = ppl("off")
    ppl_mounted = ppl("eval")
    read_symbol_logits(rt, atom_ids, "The homeland of X is", module_id=h1.module_id)
    ppl_after = ppl("eval")
    drift = abs(ppl_mounted - ppl_bare) / ppl_bare
    results.append({"ppl_bare": ppl_bare, "ppl_mounted": ppl_mounted, "ppl_after_readout": ppl_after,
                    "mounted_drift": drift, "readout_changed_ppl": ppl_after != ppl_mounted})

    print(json.dumps(results, indent=2))
    g0 = results[0]
    ok = (g0["held_acc"] >= 0.95 and g0["idle_false_fire"] == 0.0 and drift == 0.0)
    print(f"[EXIT GATE 0] {'PASS' if ok else 'FAIL'} | held_acc={g0['held_acc']*100:.1f}% | "
          f"idle_false_fire={g0['idle_false_fire']*100:.1f}% | MountedPPL drift={drift*100:.4f}%",
          flush=True)


if __name__ == "__main__":
    main()
