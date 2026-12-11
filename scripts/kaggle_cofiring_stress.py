"""Active co-firing stress test: K=4/8/16 semantically-close cartridges on Host A (Qwen2.5-0.5B).

Each cartridge maps a disjoint set of similar-looking entities to the SAME small country set, so their
routing keys are close and their outputs overlap. We train Kmax cartridges once, then evaluate subsets
of size K in {4, 8, 16}:

  - single-cart accuracy (upper bound)
  - all-mounted accuracy (winner-take-all off/on), mean fired carts, top-1 routing correctness
  - forced all-fire with the decorrelation lambda in {0.0, 0.5, 0.85, 1.0}

Kmax = ONB_KMAX (default 16), facts/cart = ONB_F (default 4), training steps = ONB_STEPS (default 120).
"""

import importlib.util
import os

import torch

from onb import ONBRuntime, calibrate_host, train_cartridge
from onb.trainer import auto_calibrate_threshold

_PP_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kaggle_paraphrase_transfer.py")
_spec = importlib.util.spec_from_file_location("pp_transfer", _PP_PATH)
pp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pp)

COUNTRIES = [" France", " Japan", " Brazil", " Egypt", " Canada", " Italy", " India", " Spain"]
PREFIXES = ["Ael", "Bael", "Cael", "Dael", "Eol", "Fael", "Gael", "Hael",
            "Iel", "Jael", "Kael", "Lael", "Mael", "Nael", "Oel", "Pael"]
SUFFIXES = ["or", "en", "is", "ar"]


def _entities(k, n):
    out = []
    for i in range(k):
        for j in range(n):
            out.append(PREFIXES[i % len(PREFIXES)] + SUFFIXES[(i + j) % len(SUFFIXES)] + str(j))
    return out


def _acc(rt, cases):
    ok = 0
    for p, t in cases:
        pred, _ = rt.predict_next_token(p)
        ok += int(pred.strip() == t.strip())
    return ok / max(1, len(cases))


def _mount(rt, carts, k):
    for mid in list(rt.cartridges):
        rt.unmount(mid)
    for c in carts[:k]:
        rt.mount(c)


def main():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    tok, model = pp.load_frozen(pp.find_qwen("0.5b", "Qwen/Qwen2.5-0.5B"), device)
    prof = calibrate_host(model, tok, device, "qwen2.5-0.5b", k_kernel=48, k_bus=256, n_slots=6)
    rt = ONBRuntime(model, tok, prof, device=device, eps=0.25)

    k_max = int(os.environ.get("ONB_KMAX", "16"))
    f = int(os.environ.get("ONB_F", "4"))
    steps = int(os.environ.get("ONB_STEPS", "120"))
    rel = int(os.environ.get("ONB_REL", "1"))
    lam0 = float(os.environ.get("ONB_LAM", "0.0"))
    countries = [c for c in COUNTRIES if len(tok.encode(c, add_special_tokens=False)) == 1][:f]
    f = len(countries)
    ents = _entities(k_max, f)

    facts = []
    for i in range(k_max):
        chunk = ents[i * f:(i + 1) * f]
        facts.append([(f"The homeland of {e} is", countries[j]) for j, e in enumerate(chunk)])

    print(f"\n=== co-firing stress: Kmax={k_max}, facts/cart={f}, steps={steps}, "
          f"relative={bool(rel)}, lam={lam0} ===")

    def calibrate():
        if rel:
            auto_calibrate_threshold(rt, per_cartridge=True, relative=True, margin_z=1.0)
        else:
            auto_calibrate_threshold(rt)
    carts = []
    for i in range(k_max):
        c = train_cartridge(rt, f"org.cofire.{i:02d}", facts[i], rank=64, steps=steps,
                            lr=3e-3, batch_size=8, verbose=False)
        rt.unmount(c.module_id)
        carts.append(c)
    print(f"trained {len(carts)} cartridges")

    for k in (4, 8, 16):
        if k > k_max:
            continue
        single = []
        for i in range(k):
            _mount(rt, carts, 0)
            rt.mount(carts[i])
            rt.mode = "eval"
            rt.lam = lam0
            calibrate()
            single.append(_acc(rt, facts[i]))
        single_acc = sum(single) / len(single)

        _mount(rt, carts, k)
        rt.mode = "eval"
        rt.lam = lam0
        calibrate()

        def eval_all(wta):
            rt.winner_take_all = wta
            ok, fired, top1 = 0, 0, 0
            n = 0
            for i in range(k):
                for p, t in facts[i]:
                    pred, _ = rt.predict_next_token(p)
                    ok += int(pred.strip() == t.strip())
                    fired += sum(1 for g in rt.last_gates.values() if g > 0)
                    if rt.last_sims:
                        best = max(rt.last_sims, key=rt.last_sims.get)
                        top1 += int(best == carts[i].module_id)
                    n += 1
            return ok / n, fired / n, top1 / n

        acc_off, fired, top1 = eval_all(False)
        acc_on, fired_on, _ = eval_all(True)

        forced = {}
        for lam in (0.0, 0.5, 0.85, 1.0):
            rt.winner_take_all = False
            rt.lam = lam
            rt.sim_threshold = -1.0
            rt.sim_thresholds = {}
            ok, n = 0, 0
            for i in range(k):
                for p, t in facts[i]:
                    pred, _ = rt.predict_next_token(p)
                    ok += int(pred.strip() == t.strip())
                    n += 1
            forced[lam] = ok / n

        print(f"\n[K={k}] single={single_acc*100:5.1f}% | all(WTA off)={acc_off*100:5.1f}% | "
              f"all(WTA on)={acc_on*100:5.1f}% | fired={fired:.2f}/{fired_on:.2f} | "
              f"top1={top1*100:5.1f}%")
        rt.lam = lam0
        calibrate()
        print(f"      forced-all-fire lam: " +
              " | ".join(f"lam={lam:.2f}:{v*100:5.1f}%" for lam, v in forced.items()))

    print("\n=== co-firing stress complete ===")


if __name__ == "__main__":
    main()