"""Single-pass composition on a *distinct composed query* (redefined 2-Hop 1-Pass).

The old metric scored the hop-1 prompt `p_a` for the hop-2 answer, which contradicts `Solo A`
(same prompt, different target). Here the single-pass input is a composed prompt that expresses the
whole chain, e.g. ``"The homeland of Vaelor has vault code"`` -> code. Solo A/B/KV use their own prompts,
so this is no longer self-contradictory.

Cascade keys are registered from the **post-hop-1 state** (`register_cascade_keys`), and we test:
  * Config A: only the hop-2 cartridge re-routes at stage-2 (homeland stops after stage-1).
  * Config B: both cartridges re-route at stage-2 (homeland keeps writing).

Host A (Qwen2.5-0.5B), N=12. Target: composed 1-Pass > 0.
"""

import importlib.util
import os

import torch

from onb import ONBRuntime, calibrate_host, train_cartridge
from onb.eval import composed_two_hop_accuracy
from onb.trainer import auto_calibrate_threshold, register_cascade_keys

_PP_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kaggle_paraphrase_transfer.py")
_spec = importlib.util.spec_from_file_location("pp_transfer", _PP_PATH)
pp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pp)

COUNTRIES = ["France", "Japan", "Brazil", "Egypt", "Canada", "Italy",
             "India", "Spain", "Norway", "Greece", "Mexico", "Poland"]
CODES = [" Red", " Blue", " Green", " Black", " White", " Gold",
         " Silver", " Pink", " Brown", " Gray", " Yellow", " Orange"]


def _acc(rt, cases):
    ok = 0
    for prompt, target in cases:
        pred, _ = rt.predict_next_token(prompt)
        ok += int(pred.strip() == target.strip())
    return ok / max(1, len(cases))


def _kv_acc(rt, hop_pairs):
    ok = 0
    for p_a, _, ans_b in hop_pairs:
        pred1, _ = rt.predict_next_token(p_a)
        pred2, _ = rt.predict_next_token(f"The vault code for {pred1.strip()} is")
        ok += int(pred2.strip() == ans_b.strip())
    return ok / max(1, len(hop_pairs))


def main():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    tok, model = pp.load_frozen(pp.find_qwen("0.5b", "Qwen/Qwen2.5-0.5B"), device)

    countries = [c for c in COUNTRIES if len(tok.encode(" " + c, add_special_tokens=False)) == 1]
    codes = [c for c in CODES if len(tok.encode(c, add_special_tokens=False)) == 1]
    entities = ["Vaelor", "Kaelen", "Zorath", "Lyris", "Draven", "Nyssa",
                "Torin", "Selene", "Galen", "Mirek", "Astrid", "Corvus"]
    n = min(len(entities), len(countries), len(codes))
    entities, countries, codes = entities[:n], countries[:n], codes[:n]

    facts_a = [(f"The homeland of {e} is", countries[i]) for i, e in enumerate(entities)]
    facts_b = [(f"The vault code for {c} is", codes[i]) for i, c in enumerate(countries)]
    hop_pairs = [(facts_a[i][0], countries[i], codes[i]) for i in range(n)]
    composed = [(f"The homeland of {e} has vault code", codes[i]) for i, e in enumerate(entities)]
    slots = [2, 3, 4]

    print(f"\n=== composed single-pass 2-hop, N={n} ===")
    prof = calibrate_host(model, tok, device, "qwen2.5-0.5b", k_kernel=48, k_bus=256, n_slots=6)
    rt = ONBRuntime(model, tok, prof, device=device, eps=0.25)

    cart_a = train_cartridge(rt, "org.onb.homeland", facts_a, rank=64, steps=250, lr=3e-3, verbose=False)
    rt.unmount("org.onb.homeland")
    cart_b = train_cartridge(rt, "org.onb.vaultcode", facts_b, rank=64, steps=250, lr=3e-3, verbose=False)
    rt.mount(cart_a)
    auto_calibrate_threshold(rt)

    rt.unmount("org.onb.vaultcode")
    banks = register_cascade_keys(rt, cart_b, [p for p, _ in facts_a], slots)
    rt.mount(cart_b)
    print(f"  captured cascade banks: {[banks[s].shape[0] for s in slots]} rows/slot")

    def report(label):
        rt.mode = "eval"
        sa = _acc(rt, facts_a)
        sb = _acc(rt, facts_b)
        kv = _kv_acc(rt, hop_pairs)
        comp = composed_two_hop_accuracy(rt.predict_next_token, composed)
        print(f"[{label}] Solo A={sa*100:5.1f}% | Solo B={sb*100:5.1f}% | KV={kv*100:5.1f}% | "
              f"composed 1-Pass={comp*100:5.1f}%")
        return {"solo_a": sa, "solo_b": sb, "kv": kv, "comp": comp}

    report("baseline (cascade off)")

    rows = []
    print("\n--- Config A: hop-2 only at stage-2 ---")
    for slot in slots:
        for thr in (0.30, 0.50, 0.60, 0.70):
            rt.cascade_slot, rt.cascade_threshold = slot, thr
            rows.append(("A", slot, thr, report(f"A slot={slot} thr={thr:.2f}")))

    print("\n--- Config B: both cartridges at stage-2 ---")
    for s in slots:
        cart_a.keys[s] = banks[s]
    for slot in slots:
        for thr in (0.30, 0.50, 0.60, 0.70):
            rt.cascade_slot, rt.cascade_threshold = slot, thr
            rows.append(("B", slot, thr, report(f"B slot={slot} thr={thr:.2f}")))

    rt.cascade_slot = None
    print("\n=== summary (composed 1-Pass > 0 or full Solo/KV preserved) ===")
    for cfg, slot, thr, r in rows:
        if r["comp"] > 0 or (r["solo_a"] >= 0.95 and r["solo_b"] >= 0.95 and r["kv"] >= 0.90):
            print(f"  {cfg} slot={slot} thr={thr:.2f} -> SoloA={r['solo_a']*100:5.1f}% "
                  f"SoloB={r['solo_b']*100:5.1f}% KV={r['kv']*100:5.1f}% comp={r['comp']*100:5.1f}%")
    print("\n=== composed single-pass 2-hop complete ===")


if __name__ == "__main__":
    main()