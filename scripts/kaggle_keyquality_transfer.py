"""#2 key-quality follow-up: does more paraphrase anchors / no clustering close the gap?

v36 showed Host B held-out paraphrase recall caps at 77% @0% FP with overlapping tails; the
residual is a *key-quality* problem, not a floor tweak. This sweep tests key-bank variants:

  * ``plain``        -- no paraphrase key prompts (template keys only)
  * ``pp4-proto8``   -- 4 dev templates clustered to 8 prototypes (the v35/v36 cart)
  * ``pp4-full``     -- 4 dev templates, full key bank (no clustering)
  * ``pp8-full``     -- 8 dev templates, full key bank (more anchors)

All cartridges share the same facts; dev templates are disjoint from the held-out eval templates.
Reported per variant on Host B(1.5B): held-out paraphrase route/top-1 and neutral FP across
z-margins. Goal: lift 0%-FP recall above 77%.
"""

import importlib.util
from pathlib import Path

import torch
import torch.nn.functional as F

_spec = importlib.util.spec_from_file_location(
    "pp", Path(__file__).resolve().parent / "kaggle_paraphrase_transfer.py"
)
pp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pp)

from onb import ONBRuntime, calibrate_host, train_cartridge
from onb.anchors import CALIBRATION_TEXTS
from onb.trainer import auto_calibrate_threshold

DEV8 = [
    "The secret code for {e} is",
    "The access code for {e} is",
    "The vault code for {e} is",
    "The door code for {e} is",
    "The entry code for {e} is",
    "The locker code for {e} is",
    "The unlock code for {e} is",
    "The password for {e} is",
]

CONFIGS = [
    ("plain", None, None),
    ("pp4-proto8", pp.DEV_TEMPLATES, 8),
    ("pp4-full", pp.DEV_TEMPLATES, None),
    ("pp8-full", DEV8, None),
]


def main():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    tok_a, model_a = pp.load_frozen(pp.find_qwen("0.5b", "Qwen/Qwen2.5-0.5B"), device)
    values = pp.single_token_values(tok_a, pp.VALUE_WORDS)
    entities = pp.gen_entities(12)
    facts = [(f"The secret code for {e} is", values[i % len(values)]) for i, e in enumerate(entities)]
    mid = "org.onb.kq"
    eval_cases = [(t.format(e=e), mid) for e in entities for t in pp.EVAL_TEMPLATES]
    neutral_eval = CALIBRATION_TEXTS[12:]

    prof_a = calibrate_host(model_a, tok_a, device, "qwen2.5-0.5b", k_kernel=48, k_bus=256, n_slots=6)
    rt_a = ONBRuntime(model_a, tok_a, prof_a, device=device, eps=0.25)

    print("\n=== #2 key-quality: train key-bank variants on Host A ===")
    carts = []
    for tag, dev, proto in CONFIGS:
        if dev is None:
            cart = train_cartridge(rt_a, mid, facts, rank=64, steps=200, lr=3e-3, verbose=False)
        else:
            key_prompts = [t.format(e=e) for e in entities for t in dev]
            cart = train_cartridge(
                rt_a, mid, facts, rank=64, steps=200, lr=3e-3, verbose=False,
                key_prompts=key_prompts, key_prototypes=proto,
            )
        rt_a.unmount(mid)
        carts.append((tag, cart))
        print(f"  trained {tag:12s} (keys={cart.keys[0].shape[0]} per slot)")

    rt_a.detach()
    del model_a, rt_a
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("\n=== #2 key-quality: Host B (1.5B) held-out paraphrase ===")
    tok_b, model_b = pp.load_frozen(pp.find_qwen("1.5b", "Qwen/Qwen2.5-1.5B"), device)
    prof_b = calibrate_host(model_b, tok_b, device, "qwen2.5-1.5b", k_kernel=48, k_bus=256, n_slots=6,
                            reference_anchors=prof_a.reference_anchors)
    rt_b = ONBRuntime(model_b, tok_b, prof_b, device=device, eps=0.25, gain=1.0)

    print("  variant      mode      route   top1   NeuFP")
    for tag, cart in carts:
        for m in list(rt_b.cartridges):
            rt_b.unmount(m)
        rt_b.mount(cart)
        r, t1 = pp.route_stats(rt_b, eval_cases)
        fp = pp.neutral_fp(rt_b, neutral_eval)
        print(f"  {tag:12s} absolute {r*100:5.1f}% {t1*100:5.1f}% {fp*100:5.1f}%")
        for mz in (0.75, 1.0, 1.25):
            auto_calibrate_threshold(rt_b, relative=True, margin_z=mz)
            r, t1 = pp.route_stats(rt_b, eval_cases)
            fp = pp.neutral_fp(rt_b, neutral_eval)
            print(f"  {tag:12s} z({mz:.2f})  {r*100:5.1f}% {t1*100:5.1f}% {fp*100:5.1f}%")

    print("\n=== #2 key-quality complete ===")


if __name__ == "__main__":
    main()