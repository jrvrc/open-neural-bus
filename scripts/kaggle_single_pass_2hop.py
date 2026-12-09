"""Single-pass 2-hop via per-slot stage-2 keys, conditioned on the post-stage-1 state.

Prior attempts: (a) rerouting at slot 3 with entry keys collapsed cosines; (b) per-slot keys
registered from *hop-2 prompts* still don't match the state after hop 1 (v42: 1-Pass=0%). This run
registers the hop-2 cartridge's stage-2 keys **from the actual post-hop-1 bus state**: homeland is
mounted and writes hop 1 while we capture the exact per-slot `S_bus` on hop-1 prompts, then those
banks become vaultcode's `keys[slot]`. A cascade at `slot` should now fire on the state that occurs.

Host A (Qwen2.5-0.5B), N=12. Guards: Solo A/B and multi-step `2-Hop KV`. Target: `2-Hop 1-Pass > 0`.
"""

import importlib.util
import os

import torch

from onb import ONBRuntime, calibrate_host, train_cartridge
from onb.eval import single_pass_two_hop_accuracy
from onb.trainer import auto_calibrate_threshold, register_cascade_keys

_PP_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kaggle_paraphrase_transfer.py")
_spec = importlib.util.spec_from_file_location("pp_transfer", _PP_PATH)
pp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pp)

COUNTRIES = ["France", "Japan", "Brazil", "Egypt", "Canada", "Italy",
             "India", "Spain", "Norway", "Greece", "Mexico", "Poland"]
CODES = [" Red", " Blue", " Green", " Black", " White", " Gold",
         " Silver", " Pink", " Brown", " Gray", " Yellow", " Orange"]


def _solo_acc(rt, facts):
    ok = 0
    for prompt, target in facts:
        pred, _ = rt.predict_next_token(prompt)
        ok += int(pred.strip() == target.strip())
    return ok / max(1, len(facts))


def _kv_acc(rt, hop_pairs):
    ok = 0
    for p_a, _ans_a, ans_b in hop_pairs:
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
    stage2_slots = [2, 3, 4]

    print(f"\n=== single-pass 2-hop (conditioned stage-2 keys), N={n} ===")
    prof = calibrate_host(model, tok, device, "qwen2.5-0.5b", k_kernel=48, k_bus=256, n_slots=6)
    rt = ONBRuntime(model, tok, prof, device=device, eps=0.25)

    cart_a = train_cartridge(rt, "org.onb.homeland", facts_a, rank=64, steps=250, lr=3e-3, verbose=False)
    rt.unmount("org.onb.homeland")
    cart_b = train_cartridge(rt, "org.onb.vaultcode", facts_b, rank=64, steps=250, lr=3e-3, verbose=False)
    rt.mount(cart_a)
    auto_calibrate_threshold(rt)

    # Capture the post-hop-1 state on hop-1 prompts (homeland mounted, vaultcode absent) and use it
    # as vaultcode's stage-2 keys.
    rt.unmount("org.onb.vaultcode")
    register_cascade_keys(rt, cart_b, [p for p, _ in facts_a], stage2_slots)
    print(f"  vaultcode keys: {sorted(cart_b.keys)} "
          f"cascade rows/slot={[cart_b.keys[s].shape[0] for s in stage2_slots]}")
    rt.mount(cart_b)

    def report(label):
        rt.mode = "eval"
        sa, sb = _solo_acc(rt, facts_a), _solo_acc(rt, facts_b)
        kv = _kv_acc(rt, hop_pairs)
        op = single_pass_two_hop_accuracy(rt.predict_next_token, hop_pairs)
        print(f"[{label}] Solo A={sa*100:5.1f}% | Solo B={sb*100:5.1f}% | "
              f"2-Hop KV={kv*100:5.1f}% | 2-Hop 1-Pass={op*100:5.1f}%")
        return {"solo_a": sa, "solo_b": sb, "kv": kv, "one_pass": op}

    report("baseline (no cascade)")
    for slot in stage2_slots:
        # diagnostic: stage-2 similarity of vaultcode on hop-1 prompts
        rt.cascade_slot, rt.cascade_threshold = slot, 0.0
        sums, opens = 0.0, 0
        for p_a, _, _ in hop_pairs:
            rt.predict_next_token(p_a)
            v = rt.last_sims.get("org.onb.vaultcode", 0.0)
            sums += v
            opens += int(rt.last_gates.get("org.onb.vaultcode", 0.0) > 0)
        print(f"  [diag slot={slot}] vaultcode stage-2 sim mean={sums/n:.3f} open={opens}/{n}")

    rows = []
    for slot in stage2_slots:
        for thr in (0.30, 0.40, 0.50, 0.60, 0.70):
            rt.cascade_slot, rt.cascade_threshold = slot, thr
            rows.append((slot, thr, report(f"cascade slot={slot} thr={thr:.2f}")))

    rt.cascade_slot = None
    print("\n=== summary (1-Pass > 0, or full Solo/KV preserved) ===")
    for slot, thr, r in rows:
        if r["one_pass"] > 0 or (r["solo_a"] >= 0.95 and r["solo_b"] >= 0.95 and r["kv"] >= 0.90):
            print(f"  slot={slot} thr={thr:.2f} -> SoloA={r['solo_a']*100:5.1f}% "
                  f"SoloB={r['solo_b']*100:5.1f}% KV={r['kv']*100:5.1f}% 1-Pass={r['one_pass']*100:5.1f}%")
    print("\n=== single-pass 2-hop complete ===")


if __name__ == "__main__":
    main()