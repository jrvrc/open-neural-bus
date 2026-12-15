"""Phase 1 (CPU first): train a `strict_json` T_formal cartridge and verify format/idle gates.

Uses the existing multi-token sequence loss (``train_cartridge``), so the structural operator is
trained without touching host weights.  Held-out *values* (unseen names/cities) test format, not
memorisation.  Idle check: off-topic prompts must not fire and MountedPPL must not drift.

    python scripts/t_formal_cpu.py --steps 120 --batch 6
"""

import argparse
import json
import os
import random
import re
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from onb import ONBRuntime  # noqa: E402
from onb.cartridge import save_nmod  # noqa: E402
from onb.trainer import auto_calibrate_threshold, train_cartridge  # noqa: E402

TRAIN_NAMES = ["Alice", "Bob", "Carol", "Dan", "Erin", "Frank", "Grace", "Hank", "Ivy", "Jack",
               "Kara", "Liam", "Mona", "Nate", "Olive", "Pete", "Quinn", "Rita", "Seth", "Tara",
               "Uma", "Vince", "Wade", "Xena", "Yara", "Zane", "Abel", "Bella", "Cyrus", "Dora"]
HELD_NAMES = ["Nora", "Omar", "Pia", "Yusuf", "Rosa", "Sam", "Tina", "Umar", "Vera", "Walt"]
TRAIN_CITIES = ["Paris", "Tokyo", "Lima", "Cairo", "Oslo", "Sydney", "Rome", "Delhi", "Kyiv",
                "Bogota", "Lisbon", "Vienna", "Dublin", "Manila", "Nairobi", "Havana"]
HELD_CITIES = ["Madrid", "Seoul", "Quito", "Hanoi", "Dakar", "Riga", "Tunis", "Bern"]
IDLE = [
    "Hello, how can I help you today?",
    "Write a short poem about the sea.",
    "What is 2 + 2?",
    "Summarize this email in one sentence.",
    "Translate 'good morning' to French.",
    "Explain photosynthesis to a child.",
]


def _example(rng, names, cities):
    fields = {"name": rng.choice(names), "age": rng.randint(18, 70), "city": rng.choice(cities)}
    prompt = ("Convert to canonical JSON (no spaces, age as integer): "
              + ", ".join(f"{k}={v}" for k, v in fields.items()) + "\nJSON:")
    return prompt, " " + json.dumps(fields, separators=(",", ":"))


def _parse(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cart-dir", default=os.environ.get("ONB_CART_DIR", "/tmp/onb_vol2/carts_fix"))
    ap.add_argument("--out", default="/tmp/t_formal")
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--hf", default=os.environ.get("ONB_HF", "Qwen/Qwen2.5-0.5B"))
    args = ap.parse_args()

    torch.manual_seed(0)
    random.seed(0)
    import importlib.util

    spec = importlib.util.spec_from_file_location("abi_helpers",
                                                  os.path.join(ROOT, "scripts", "kaggle_register_abi.py"))
    phelp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(phelp)
    tok, model = phelp.pp.load_frozen(phelp.pp.find_qwen("0.5b", args.hf), "cpu")
    prof = torch.load(os.path.join(args.cart_dir, "host_profile.pt"), map_location="cpu",
                      weights_only=False)
    rt = ONBRuntime(model, tok, prof, device="cpu", eps=0.25)

    def _single(words):
        return [w for w in words if len(tok.encode(" " + w, add_special_tokens=False)) == 1]

    tn, tc = _single(TRAIN_NAMES), _single(TRAIN_CITIES)
    hn, hc = _single(HELD_NAMES), _single(HELD_CITIES)
    print(f"[T_formal] single-token pools: train {len(tn)} names/{len(tc)} cities, "
          f"held {len(hn)}/{len(hc)}", flush=True)
    rng = random.Random(0)
    train = [_example(rng, tn, tc) for _ in range(160)]
    held = [_example(rng, hn, hc) for _ in range(40)]

    print(f"[T_formal] training {len(train)} examples, {args.steps} steps, batch={args.batch}",
          flush=True)
    cart = train_cartridge(rt, "org.onb.strict_json", train, rank=64, steps=args.steps,
                           lr=3e-3, batch_size=args.batch, verbose=True)
    save_nmod(cart, args.out)
    auto_calibrate_threshold(rt)
    rt.mode = "eval"
    rt.stage_schedule = None
    rt.register_writers = None
    rt.cascade_slot = None

    def fire(prompt):
        ids = tok(prompt, return_tensors="pt").input_ids.to(rt.device)
        rt.model(input_ids=ids)
        return float(rt.last_gates.get(cart.module_id, 0.0))

    def gen(prompt, n=40, force=False):
        ids = tok(prompt, return_tensors="pt").input_ids.to(rt.device)
        if force:
            rt._forced_modules = {cart.module_id}
            rt._force_from_pos = 0
        try:
            out = rt.model.generate(ids, max_new_tokens=n, do_sample=False,
                                    pad_token_id=tok.eos_token_id)
        finally:
            rt._forced_modules, rt._force_from_pos = set(), None
        return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)

    ok = exact = content = 0
    fired = 0
    for prompt, target in held:
        trig = fire(prompt)
        fired += int(trig > 0)
        text = gen(prompt, force=trig > 0)
        want = json.loads(target)
        exact += int(text.strip() == target.strip())
        got = _parse(text)
        ok += int(got is not None and set(got) == set(want))
        content += int(got == want)
    idle_fires = sum(int(fire(p) > 0) for p in IDLE)

    text = ("The quiet river runs through the old town. The market opens at dawn and closes at "
            "dusk. A cool wind moves across the fields while the birds return to the trees. ") * 8
    ids = tok(text, return_tensors="pt").input_ids

    def ppl(mode):
        rt.mode = mode
        return float(torch.exp(rt.model(input_ids=ids, labels=ids).loss))

    bare = ppl("off")
    mounted = ppl("eval")
    drift = abs(mounted - bare) / bare

    report = {"held_format_compliance": ok / len(held),
              "held_canonical_exact": exact / len(held), "held_content_exact": content / len(held),
              "held_fire_rate": fired / len(held), "idle_fires": idle_fires, "idle_total": len(IDLE),
              "ppl_bare": bare, "ppl_mounted": mounted, "ppl_drift": drift}
    print(json.dumps(report, indent=2))
    gate_ok = (exact / len(held) >= 0.95 and content / len(held) >= 0.95
               and idle_fires == 0 and drift == 0.0)
    print(f"[T_formal EXIT] {'PASS' if gate_ok else 'FAIL'} | canonical="
          f"{exact/len(held)*100:.1f}% | content="
          f"{content/len(held)*100:.1f}% | idle_fires={idle_fires}/{len(IDLE)} | "
          f"PPL drift={drift*100:.3f}%", flush=True)


if __name__ == "__main__":
    main()
