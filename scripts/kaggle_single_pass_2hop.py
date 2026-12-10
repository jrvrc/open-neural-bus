"""Trained cascade adapter for single-pass composition on a distinct composed query.

Keys alone fire the stage-2 gate (v43/v45) but the hop-2 MLP cannot map the post-hop-1 bus to the
hop-2 target (1/12). This fine-tunes the hop-2 cartridge's `up.weight` (slots >= stage-2 only) on the
composed prompt with stage-1 active, then re-evaluates Solo/KV guards and composed 1-Pass.

Host A (Qwen2.5-0.5B), N=12. Composed query: "The homeland of {e} has vault code" -> code.
"""

import importlib.util
import os

import torch

from onb import ONBRuntime, calibrate_host, train_cartridge
from onb.eval import composed_two_hop_accuracy
from onb.trainer import adapt_cascade_cartridge, auto_calibrate_threshold, register_cascade_keys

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
    composed_ds = [(f"The homeland of {e} has vault code", codes[i]) for i, e in enumerate(entities)]
    slots = [2, 3, 4]

    print(f"\n=== trained cascade adapter, N={n} composed cases ===")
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
    print(f"  cascade banks rows/slot: {[banks[s].shape[0] for s in slots]}")

    def report(label):
        rt.mode = "eval"
        sa = _acc(rt, facts_a)
        sb = _acc(rt, facts_b)
        kv = _kv_acc(rt, hop_pairs)
        comp = composed_two_hop_accuracy(rt.predict_next_token, composed_ds)
        print(f"[{label}] Solo A={sa*100:5.1f}% | Solo B={sb*100:5.1f}% | KV={kv*100:5.1f}% | "
              f"composed 1-Pass={comp*100:5.1f}%")
        return {"solo_a": sa, "solo_b": sb, "kv": kv, "comp": comp}

    report("baseline (cascade off)")
    for slot in slots:
        rt.cascade_slot, rt.cascade_threshold = slot, 0.30
        report(f"pre-adapt slot={slot}")

    orig = {k: v.detach().clone() for k, v in cart_b.slot_mlps.state_dict().items()}
    results = []
    for slot in slots:
        cart_b.slot_mlps.load_state_dict(orig)
        print(f"\n--- adapt hop-2 up.weight on post-hop-1 state (stage2_slot={slot}) ---")
        adapt_cascade_cartridge(
            rt, "org.onb.vaultcode", composed_ds, stage2_slot=slot,
            steps=80, lr=5e-3, batch_size=4, verbose=True,
            train_slots=range(slot, 6),
        )
        for thr in (0.30, 0.50, 0.70):
            rt.cascade_slot, rt.cascade_threshold = slot, thr
            results.append((slot, thr, report(f"post-adapt slot={slot} thr={thr:.2f}")))

    cart_b.slot_mlps.load_state_dict(orig)
    rt.cascade_slot = None

    print("\n=== summary (composed 1-Pass > 0 with Solo A/B preserved) ===")
    for slot, thr, r in results:
        if r["comp"] > 0:
            flag = "OK" if (r["solo_a"] >= 0.95 and r["solo_b"] >= 0.95) else "SoloA/B regress"
            print(f"  slot={slot} thr={thr:.2f} -> SoloA={r['solo_a']*100:5.1f}% "
                  f"SoloB={r['solo_b']*100:5.1f}% KV={r['kv']*100:5.1f}% comp={r['comp']*100:5.1f}% [{flag}]")
    print("\n=== trained cascade adapter complete ===")


if __name__ == "__main__":
    main()