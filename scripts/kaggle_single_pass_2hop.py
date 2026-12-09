"""Single-pass 2-hop via per-slot stage-2 keys (ROADMAP Two-Stage Bus Cascade revisit).

Prior attempt (`exp/two-stage-cascade`) re-routed at slot 3 with **entry-slot** keys, so cosines
collapsed and conformance broke. This registers keys *at each slot* and re-routes the stage-2 slot
with that slot's own keys, then sweeps the stage-2 slot + threshold.

Host A (Qwen2.5-0.5B), N=12 hop pairs:

  * homeland  -- "The homeland of {e} is" -> country        (hop 1)
  * vaultcode -- "The vault code for {country} is" -> code  (hop 2)

Metrics: Solo A/B (regression guards), multi-step `2-Hop KV`, and single-pass `2-Hop 1-Pass`
(predict the hop-2 answer from the hop-1 prompt alone in one pass).
"""

import importlib.util
import os

import torch

from onb import ONBRuntime, calibrate_host, train_cartridge
from onb.eval import evaluate_single_pass_two_hop
from onb.trainer import auto_calibrate_threshold

_PP_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kaggle_paraphrase_transfer.py")
_spec = importlib.util.spec_from_file_location("pp_transfer", _PP_PATH)
pp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pp)

COUNTRIES = ["France", "Japan", "Brazil", "Egypt", "Canada", "Italy",
             "India", "Spain", "Norway", "Greece", "Mexico", "Poland"]
CODES = [" Red", " Blue", " Green", " Black", " White", " Gold",
         " Silver", " Pink", " Brown", " Gray", " Yellow", " Orange"]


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
    key_slots = [0, 2, 3, 4]

    print(f"\n=== single-pass 2-hop: N={n} hop pairs, per-slot keys {key_slots} ===")
    prof = calibrate_host(model, tok, device, "qwen2.5-0.5b", k_kernel=48, k_bus=256, n_slots=6)
    rt = ONBRuntime(model, tok, prof, device=device, eps=0.25)

    cart_a = train_cartridge(rt, "org.onb.homeland", facts_a, rank=64, steps=250, lr=3e-3,
                             verbose=False, key_slots=key_slots)
    rt.unmount("org.onb.homeland")
    cart_b = train_cartridge(rt, "org.onb.vaultcode", facts_b, rank=64, steps=250, lr=3e-3,
                             verbose=False, key_slots=key_slots)
    rt.mount(cart_a)
    rt.mount(cart_b)
    auto_calibrate_threshold(rt)

    print(f"  key_slots stored: homeland={sorted(cart_a.keys)} vaultcode={sorted(cart_b.keys)}")
    evaluate_single_pass_two_hop(rt, facts_a, facts_b, hop_pairs, "baseline (no cascade)")

    rows = []
    for slot in (2, 3, 4):
        for thr in (0.40, 0.50, 0.60, 0.70, 0.80):
            rt.cascade_slot = slot
            rt.cascade_threshold = thr
            res = evaluate_single_pass_two_hop(
                rt, facts_a, facts_b, hop_pairs, f"cascade slot={slot} thr={thr:.2f}"
            )
            rows.append((slot, thr, res))

    rt.cascade_slot = None
    print("\n=== summary (only configs with 2-Hop 1-Pass > 0 or full Solo/KV preserved) ===")
    for slot, thr, r in rows:
        if r["one_pass"] > 0 or (r["solo_a"] >= 0.95 and r["solo_b"] >= 0.95 and r["kv"] >= 0.90):
            print(f"  slot={slot} thr={thr:.2f} -> SoloA={r['solo_a']*100:5.1f}% "
                  f"SoloB={r['solo_b']*100:5.1f}% KV={r['kv']*100:5.1f}% "
                  f"1-Pass={r['one_pass']*100:5.1f}%")

    best = max(rows, key=lambda x: (x[2]["one_pass"], x[2]["solo_a"] + x[2]["solo_b"]), default=None)
    if best and best[2]["one_pass"] > 0:
        slot, thr, _ = best
        rt.cascade_slot, rt.cascade_threshold = slot, thr
        sums = {mid: 0.0 for mid in rt.cartridges}
        for p_a, _, _ in hop_pairs:
            rt.predict_next_token(p_a)
            for mid, v in rt.last_sims.items():
                sums[mid] += v
        means = {mid: v / len(hop_pairs) for mid, v in sums.items()}
        print(f"\n  best slot={slot} thr={thr:.2f}; mean stage-2 sims: "
              + ", ".join(f"{m}={v:.3f}" for m, v in means.items()))

    print("\n=== single-pass 2-hop complete ===")


if __name__ == "__main__":
    main()