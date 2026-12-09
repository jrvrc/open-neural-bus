"""Capacity + active co-firing interference benchmark (ROADMAP v0.3.1 #5a).

Pairs the remaining #2 paraphrase gate-recall fix with the #5 capacity question:

  * calibration OFF  -> one absolute global gate floor (legacy behaviour)
  * calibration ON   -> portable per-cartridge z-score floor (``auto_calibrate_threshold(relative=True)``)

and crosses that with capacity ``N`` (facts stored in one cartridge) and co-firing
``K`` (independent, semantically-close cartridges mounted together).  Reports fact recall,
routing recall, top-1 routing, cross-fire (a wrong cartridge opens), neutral false-positive
rate, and WikiText-style PPL drift.

Host A (Qwen2.5-0.5B) does the heavy lifting. A zero-label Host B (1.5B) paraphrase check
closes the original #2 gap: does the portable z-floor transfer without labeled recalibration?

Everything is env-configurable so the container boot overhead is paid once:
  ONB_CAP_FACTS=100,500        capacity N values
  ONB_CAP_STEPS=300            optimizer steps per capacity cartridge (if EPOCHS=0)
  ONB_CAP_EPOCHS=0             fixed epochs per capacity cartridge (overrides STEPS when >0)
  ONB_CAP_BATCH=8              facts sampled per capacity step
  ONB_CAP_RANK=64              cartridge rank for the capacity test
  ONB_CAP_INTERFERENCE=1       run the interference + routing comparison section
  ONB_CAP_K=8                  cartridges co-fired in the interference test
  ONB_CAP_FACTS_PER_CART=32    facts per interference cartridge
  ONB_CAP_INT_STEPS=60         optimizer steps per interference cartridge
  ONB_CAP_INT_BATCH=8          facts sampled per interference step
  ONB_CAP_HOSTB=1              run the Host B paraphrase transfer check
  ONB_CAP_MARGIN_Z=1.0         z-score margin above the neutral p95
"""

import glob
import os
import random

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from onb import ONBRuntime, calibrate_host, train_cartridge
from onb.anchors import CALIBRATION_TEXTS
from onb.trainer import apply_relative_thresholds, auto_calibrate_threshold

# Semantically-close relation templates, one per interference cartridge. They all key on the
# same "code for <entity> is" shape, so their routing banks deliberately overlap.
INT_TEMPLATES = [
    "The secret code for {e} is",
    "The access code for {e} is",
    "The vault code for {e} is",
    "The door code for {e} is",
    "The entry code for {e} is",
    "The locker code for {e} is",
    "The passcode for {e} is",
    "The unlock code for {e} is",
]

CAP_TEMPLATE = "The secret code for {e} is"

# Held-out paraphrase templates (never used for key registration) for the transfer check.
PARAPHRASE_TEMPLATES = [
    "What is the secret code for {e}?",
    "The code assigned to {e} is",
    "{e} uses the code",
]

VALUE_WORDS = [
    "France", "Japan", "Brazil", "Egypt", "Canada", "Italy", "India", "Spain",
    "Norway", "Greece", "Mexico", "Poland", "China", "Germany", "Red", "Blue",
    "Green", "Black", "White", "Gold", "Silver", "Pink", "Brown", "Gray",
    "Yellow", "Orange", "Purple", "Iron", "circle", "square", "triangle", "star",
]

_SYL_A = ["Va", "Kae", "Zor", "Lyr", "Dra", "Nys", "Tor", "Sel", "Gal", "Mir",
          "Ast", "Cor", "Brel", "Fen", "Ori", "Thal", "Rav", "Syl", "Mor", "El"]
_SYL_B = ["en", "ath", "is", "or", "un", "ay", "eth", "ir", "ov", "an", "ex", "ul", "on", "ar", "im"]
_SYL_C = ["dor", "mar", "vik", "lan", "ris", "ton", "gar", "vel", "nia", "sor", "dex", "moth", "quen", "zil", "pax"]


def gen_entities(n: int):
    """Deterministic, distinct pseudo-entity names (index suffix guarantees uniqueness)."""
    return [f"{_SYL_A[i % 20]}{_SYL_B[(i // 20) % len(_SYL_B)]}{_SYL_C[(i // 300) % len(_SYL_C)]}{i}"
            for i in range(n)]


def single_token_values(tok, words):
    """Leading-space words that tokenize to exactly one id on ``tok`` (targets stay single-token)."""
    out = []
    for w in words:
        v = w if w.startswith(" ") else " " + w
        try:
            n = len(tok.encode(v, add_special_tokens=False))
        except Exception:
            n = -1
        if n == 1 and v not in out:
            out.append(v)
    return out


def build_capacity_facts(n_facts: int, values, template: str = CAP_TEMPLATE):
    """``n_facts`` distinct (prompt, single-token target) facts for one cartridge."""
    if not values:
        raise ValueError("Need at least one single-token target value.")
    entities = gen_entities(n_facts)
    return [(template.format(e=e), values[i % len(values)]) for i, e in enumerate(entities)]


def build_interference_sets(k: int, facts_per_cart: int, values, templates=INT_TEMPLATES):
    """``k`` disjoint umbrella terms; each cartridge owns a distinct, semantically-close relation."""
    if k <= 0:
        raise ValueError("k must be positive.")
    if not values:
        raise ValueError("Need at least one single-token target value.")
    entities = gen_entities(k * facts_per_cart)
    sets = {}
    for c in range(k):
        mid = f"org.onb.code{c}"
        template = templates[c % len(templates)]
        chunk = entities[c * facts_per_cart:(c + 1) * facts_per_cart]
        facts = [(template.format(e=e), values[(c * facts_per_cart + i) % len(values)])
                 for i, e in enumerate(chunk)]
        sets[mid] = facts
    return sets


@torch.no_grad()
def _forward(runtime, prompt):
    runtime.mode = "eval"
    enc = runtime.tokenizer(prompt, return_tensors="pt").to(runtime.device)
    logits = runtime.model(**enc).logits[:, -1, :]
    return logits, runtime.last_gates, runtime.last_sims


@torch.no_grad()
def fact_metrics(runtime, facts, correct_mid):
    """Answer / routing / top-1 recall for one cartridge's facts while everything mounted."""
    if not facts:
        return {"answer": 0.0, "route": 0.0, "top1": 0.0}
    ans = route = top1 = 0
    for prompt, target in facts:
        logits, gates, sims = _forward(runtime, prompt)
        pred = runtime.tokenizer.decode([int(logits.argmax(dim=-1).item())])
        ans += int(pred.strip() == target.strip())
        route += int(gates.get(correct_mid, 0.0) > 0)
        other = max((v for k, v in sims.items() if k != correct_mid), default=-2.0)
        top1 += int(sims.get(correct_mid, -2.0) >= other)
    n = len(facts)
    return {"answer": ans / n, "route": route / n, "top1": top1 / n}


@torch.no_grad()
def interference_metrics(runtime, tagged_facts):
    """Aggregate recall plus cross-fire (a wrong cartridge opens) across all cartridges."""
    if not tagged_facts:
        return {"answer": 0.0, "route": 0.0, "top1": 0.0, "crossfire": 0.0}
    ans = route = top1 = cross = 0
    for prompt, target, correct_mid in tagged_facts:
        logits, gates, sims = _forward(runtime, prompt)
        pred = runtime.tokenizer.decode([int(logits.argmax(dim=-1).item())])
        ans += int(pred.strip() == target.strip())
        route += int(gates.get(correct_mid, 0.0) > 0)
        cross += int(any(g > 0 for k, g in gates.items() if k != correct_mid))
        other = max((v for k, v in sims.items() if k != correct_mid), default=-2.0)
        top1 += int(sims.get(correct_mid, -2.0) >= other)
    n = len(tagged_facts)
    return {"answer": ans / n, "route": route / n, "top1": top1 / n, "crossfire": cross / n}


@torch.no_grad()
def neutral_fp(runtime, texts):
    if not texts:
        return 0.0
    fp = 0
    for txt in texts:
        runtime.mode = "eval"
        enc = runtime.tokenizer(txt, return_tensors="pt").to(runtime.device)
        runtime.model(**enc)
        fp += int(any(g > 0 for g in runtime.last_gates.values()))
    return fp / len(texts)


def set_calibration_off(runtime, threshold: float = 0.62):
    runtime.sim_thresholds = {}
    runtime.sim_z_thresholds = {}
    runtime.sim_threshold = threshold


def set_calibration_on(runtime, margin_z: float = 1.0):
    return auto_calibrate_threshold(runtime, relative=True, margin_z=margin_z)


@torch.no_grad()
def measure_ppl(runtime, mode="eval"):
    saved = runtime.mode
    runtime.mode = mode
    nlls = []
    try:
        for txt in CALIBRATION_TEXTS[:4]:
            enc = runtime.tokenizer(txt, return_tensors="pt").to(runtime.device)
            nlls.append(runtime.model(**enc, labels=enc.input_ids).loss.item())
    finally:
        runtime.mode = saved
    import math
    return math.exp(sum(nlls) / len(nlls))


def find_qwen(tag: str, fallback: str) -> str:
    for p in glob.glob("/kaggle/input/**/config.json", recursive=True):
        d = os.path.dirname(p)
        if "qwen" in d.lower() and tag in d.lower() and "gguf" not in d.lower():
            return d
    return fallback


def load_frozen(path: str, device: str):
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32).to(device)
    for p in model.parameters():
        p.requires_grad = False
    return tok, model


def env_list(name: str, default: str):
    raw = os.environ.get(name, default)
    return [int(x) for x in raw.replace(" ", "").split(",") if x]


def env_int(name: str, default: int):
    return int(os.environ.get(name, default))


def env_float(name: str, default: float):
    return float(os.environ.get(name, default))


def env_list_float(name: str, default: str):
    raw = os.environ.get(name, default)
    return [float(x) for x in raw.replace(" ", "").split(",") if x]


def main():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    cap_facts = env_list("ONB_CAP_FACTS", "100,500")
    cap_steps = env_int("ONB_CAP_STEPS", 300)
    cap_epochs = env_int("ONB_CAP_EPOCHS", 0)
    cap_batch = env_int("ONB_CAP_BATCH", 8)
    cap_rank = env_int("ONB_CAP_RANK", 64)
    k = env_int("ONB_CAP_K", 8)
    per_cart = env_int("ONB_CAP_FACTS_PER_CART", 32)
    int_steps = env_int("ONB_CAP_INT_STEPS", 60)
    int_batch = env_int("ONB_CAP_INT_BATCH", 8)
    margin_z = env_float("ONB_CAP_MARGIN_Z", 1.0)
    run_hostb = env_int("ONB_CAP_HOSTB", 1) != 0
    run_interference = env_int("ONB_CAP_INTERFERENCE", 1) != 0

    tok_a, model_a = load_frozen(find_qwen("0.5b", "Qwen/Qwen2.5-0.5B"), device)
    values = single_token_values(tok_a, VALUE_WORDS)
    print(f"[cap] single-token value pool = {len(values)}: {values[:8]} ...")
    if not values:
        raise RuntimeError("No single-token target values available on Host A tokenizer.")

    prof_a = calibrate_host(model_a, tok_a, device, "qwen2.5-0.5b", k_kernel=48, k_bus=256, n_slots=6)
    rt_a = ONBRuntime(model_a, tok_a, prof_a, device=device, eps=0.25)
    neutral_eval = CALIBRATION_TEXTS[12:]

    print("\n=== Capacity (one cartridge, calibration off vs z-score on) ===")
    print(f"  rank={cap_rank}  batch={cap_batch}  epochs={cap_epochs or 'fixed-steps'}")
    print("  N | epochs | calibr | Answer | Route | Top1 | MountedPPL drift")
    capacity_carts = {}
    for n_facts in cap_facts:
        facts = build_capacity_facts(n_facts, values)
        mid = f"org.onb.cap{n_facts}"
        for m in list(rt_a.cartridges):
            rt_a.unmount(m)
        batch = min(cap_batch, len(facts))
        if cap_epochs > 0:
            steps = max(1, -(-cap_epochs * len(facts) // batch))  # ceil(epochs*N/batch)
        else:
            steps = cap_steps
        cart = train_cartridge(
            rt_a, mid, facts, rank=cap_rank, steps=steps, lr=3e-3, verbose=False,
            batch_size=batch,
        )
        capacity_carts[mid] = cart
        rt_a.mount(cart)

        ppl_off = measure_ppl(rt_a, "off")
        for cal in ("off", "on"):
            if cal == "off":
                set_calibration_off(rt_a)
            else:
                set_calibration_on(rt_a, margin_z=margin_z)
            met = fact_metrics(rt_a, facts, mid)
            ppl_on = measure_ppl(rt_a, "eval")
            drift = abs(ppl_on - ppl_off) / max(ppl_off, 1e-9) * 100.0
            epochs = steps * batch / max(1, len(facts))
            print(f"  {n_facts:4d} | {epochs:6.1f} | {cal:5s} | {met['answer']*100:6.1f}% | "
                  f"{met['route']*100:5.1f}% | {met['top1']*100:5.1f}% | {drift:5.2f}%")

    if not run_interference:
        print("\n[cap] interference/Host-B skipped (ONB_CAP_INTERFERENCE=0).")
        return

    print("\n=== Interference (K semantically-close cartridges co-fired) ===")
    for m in list(rt_a.cartridges):
        rt_a.unmount(m)
    fact_sets = build_interference_sets(k, per_cart, values)
    tagged = []
    for mid, facts in fact_sets.items():
        cart = train_cartridge(
            rt_a, mid, facts, rank=64, steps=int_steps, lr=3e-3, verbose=False,
            batch_size=min(int_batch, len(facts)),
        )
        rt_a.mount(cart)
        tagged += [(p, t, mid) for p, t in facts]

    margins = env_list_float("ONB_CAP_MARGIN_Z_SWEEP", str(margin_z))
    print(f"  K={k} x {per_cart} facts = {len(tagged)} total; z-margin sweep (portable floor)")
    print("  margin | Answer | Route | Top1 | CrossFire | NeuFP")
    choose_margin = margins[-1]
    choose_row = None
    for mz in margins:
        set_calibration_on(rt_a, margin_z=mz)
        met = interference_metrics(rt_a, tagged)
        fp = neutral_fp(rt_a, neutral_eval)
        print(f"  {mz:6.2f} | {met['answer']*100:6.1f}% | {met['route']*100:5.1f}% | "
              f"{met['top1']*100:5.1f}% | {met['crossfire']*100:5.1f}% | {fp*100:5.1f}%")
        if fp <= 0.0 and (choose_row is None or met["route"] > choose_row["route"]):
            choose_margin, choose_row = mz, {"route": met["route"]}
    if choose_row is None:
        print(f"  (no margin reached 0% neutral FP; using largest margin {choose_margin:.2f})")
    else:
        print(f"  -> selected portable z-margin = {choose_margin:.2f} (0% neutral FP)")

    print("  -> routing comparison on the same interference bank (default vs winner-take-all)")
    print("  routing | calib | Answer | Route | Top1 | CrossFire | NeuFP")
    for wta in (False, True):
        rt_a.winner_take_all = wta
        for cal in ("off", "safe"):
            if cal == "off":
                set_calibration_off(rt_a)
            else:
                set_calibration_on(rt_a, margin_z=choose_margin)
            met = interference_metrics(rt_a, tagged)
            fp = neutral_fp(rt_a, neutral_eval)
            label = "WTA" if wta else "default"
            print(f"  {label:7s} | {cal:5s} | {met['answer']*100:6.1f}% | {met['route']*100:5.1f}% | "
                  f"{met['top1']*100:5.1f}% | {met['crossfire']*100:5.1f}% | {fp*100:5.1f}%")
    rt_a.winner_take_all = False

    # Re-score the capacity cartridge at the safe margin (portable z), reusing its keys/weights.
    for mid in list(rt_a.cartridges):
        rt_a.unmount(mid)
    safe_facts = build_capacity_facts(cap_facts[0], values)
    safe_mid = f"org.onb.cap{cap_facts[0]}"
    rt_a.mount(capacity_carts[safe_mid])
    set_calibration_on(rt_a, margin_z=choose_margin)
    safe_met = fact_metrics(rt_a, safe_facts, safe_mid)
    safe_fp = neutral_fp(rt_a, neutral_eval)
    print(f"  capacity N={cap_facts[0]} @ safe z-margin {choose_margin:.2f}: "
          f"Answer={safe_met['answer']*100:.1f}% Route={safe_met['route']*100:.1f}% "
          f"Top1={safe_met['top1']*100:.1f}% NeuFP={safe_fp*100:.1f}%")
    hostb_z = dict(rt_a.sim_z_thresholds)

    if not run_hostb:
        print("\n[cap] Host B check disabled (ONB_CAP_HOSTB=0).")
        return

    print("\n=== Host B (1.5B) zero-label paraphrase gate-recall transfer (closes #2) ===")
    rt_a.detach()
    del model_a, rt_a
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    try:
        tok_b, model_b = load_frozen(find_qwen("1.5b", "Qwen/Qwen2.5-1.5B"), device)
    except Exception as exc:
        return print(f"[cap] Skipping Host B: {exc}")
    prof_b = calibrate_host(
        model_b, tok_b, device, "qwen2.5-1.5b", k_kernel=48, k_bus=256, n_slots=6,
        reference_anchors=prof_a.reference_anchors,
    )
    rt_b = ONBRuntime(model_b, tok_b, prof_b, device=device, eps=0.25, gain=1.0)

    n_probe = min(24, env_int("ONB_CAP_HOSTB_PROBES", 24))
    probe_entities = gen_entities(n_probe)
    paraphrase_cases = []
    for i, e in enumerate(probe_entities):
        for tmpl in PARAPHRASE_TEMPLATES:
            paraphrase_cases.append((tmpl.format(e=e), f"org.onb.cap{cap_facts[0]}"))

    for m in list(rt_b.cartridges):
        rt_b.unmount(m)
    cart = capacity_carts[f"org.onb.cap{cap_facts[0]}"]
    rt_b.mount(cart)

    # Absolute: keep Host A's raw manifest floor (loaded on mount). Relative: portable z + Host B stats.
    abs_route = _route_recall(rt_b, paraphrase_cases)
    abs_fp = neutral_fp(rt_b, neutral_eval)
    rt_b.sim_z_thresholds = dict(hostb_z)
    apply_relative_thresholds(rt_b)
    rel_route = _route_recall(rt_b, paraphrase_cases)
    rel_fp = neutral_fp(rt_b, neutral_eval)
    print(f"  Host B paraphrase route: absolute(transferred floor)={abs_route*100:.1f}% "
          f"FP={abs_fp*100:.1f}% | z-score(portable, margin={choose_margin:.2f})="
          f"{rel_route*100:.1f}% FP={rel_fp*100:.1f}%")

    print("\n=== Capacity/interference benchmark complete ===")


@torch.no_grad()
def _route_recall(runtime, cases):
    if not cases:
        return 0.0
    ok = 0
    for prompt, correct_mid in cases:
        _, gates, _ = _forward(runtime, prompt)
        ok += int(gates.get(correct_mid, 0.0) > 0)
    return ok / len(cases)


if __name__ == "__main__":
    main()
