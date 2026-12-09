"""Cross-host paraphrase gate-recall transfer (ROADMAP v0.3.1 #2, remaining half).

Trains two Host-A cartridges over the same facts:

  * ``plain``            -- keys registered from the training prompt template only
  * ``paraphrase-keys``  -- keys additionally registered from a *disjoint* set of unlabeled
                            paraphrase templates (dev split; never used for evaluation)

Then transfers each to Host B (1.5B) and measures held-out paraphrase **route recall** and
neutral **false positive rate** under:

  * absolute  -- the floor stored in the cartridge manifest
  * relative  -- per-host z-floor recomputed from Host B neutral texts, margin swept

The eval templates are held out from the key-registration templates, so the z + paraphrase-key
recipe is a legitimate zero-label cross-host calibration (no target labels, no test prompts used
for calibration). Goal: lift Host B paraphrase route recall from the ~58% z-only baseline toward
100% at 0% neutral FP.
"""

import glob
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from onb import ONBRuntime, calibrate_host, train_cartridge
from onb.anchors import CALIBRATION_TEXTS
from onb.trainer import auto_calibrate_threshold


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


VALUE_WORDS = [
    "France", "Japan", "Brazil", "Egypt", "Canada", "Italy", "India", "Spain",
    "Norway", "Greece", "Mexico", "Poland", "China", "Germany", "Red", "Blue",
    "Green", "Black", "White", "Gold", "Silver", "Pink", "Brown", "Gray",
]

_SYL_A = ["Va", "Kae", "Zor", "Lyr", "Dra", "Nys", "Tor", "Sel", "Gal", "Mir",
          "Ast", "Cor", "Brel", "Fen", "Ori", "Thal", "Rav", "Syl", "Mor", "El"]
_SYL_B = ["en", "ath", "is", "or", "un", "ay", "eth", "ir", "ov", "an", "ex", "ul", "on", "ar", "im"]


def gen_entities(n):
    return [f"{_SYL_A[i % 20]}{_SYL_B[(i // 20) % len(_SYL_B)]}{i}" for i in range(n)]


def single_token_values(tok, words):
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


# DEV paraphrase templates registered as routing keys (unlabeled, never evaluated on).
DEV_TEMPLATES = [
    "The secret code for {e} is",
    "The access code for {e} is",
    "The vault code for {e} is",
    "The door code for {e} is",
]
# Held-out paraphrase templates used for evaluation only.
EVAL_TEMPLATES = [
    "What is the secret code for {e}?",
    "The code assigned to {e} is",
    "{e} uses the code",
    "The passcode for {e} is",
]


@torch.no_grad()
def route_stats(rt, cases):
    ok = top1 = 0
    for prompt, mid in cases:
        rt.mode = "eval"
        enc = rt.tokenizer(prompt, return_tensors="pt").to(rt.device)
        rt.model(**enc)
        gates = rt.last_gates
        sims = rt.last_sims
        ok += int(gates.get(mid, 0.0) > 0)
        other = max((v for k, v in sims.items() if k != mid), default=-2.0)
        top1 += int(sims.get(mid, -2.0) >= other)
    n = max(1, len(cases))
    return ok / n, top1 / n


@torch.no_grad()
def neutral_fp(rt, texts):
    fp = 0
    for txt in texts:
        rt.mode = "eval"
        enc = rt.tokenizer(txt, return_tensors="pt").to(rt.device)
        rt.model(**enc)
        fp += int(any(g > 0 for g in rt.last_gates.values()))
    return fp / max(1, len(texts))


def main():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    tok_a, model_a = load_frozen(find_qwen("0.5b", "Qwen/Qwen2.5-0.5B"), device)
    values = single_token_values(tok_a, VALUE_WORDS)
    entities = gen_entities(12)
    facts = [(f"The secret code for {e} is", values[i % len(values)]) for i, e in enumerate(entities)]
    mid = "org.onb.pp"
    eval_cases = [(t.format(e=e), mid) for e in entities for t in EVAL_TEMPLATES]
    dev_key_prompts = [t.format(e=e) for e in entities for t in DEV_TEMPLATES]
    neutral_eval = CALIBRATION_TEXTS[12:]

    prof_a = calibrate_host(model_a, tok_a, device, "qwen2.5-0.5b", k_kernel=48, k_bus=256, n_slots=6)
    rt_a = ONBRuntime(model_a, tok_a, prof_a, device=device, eps=0.25)

    print("\n=== #2 paraphrase transfer: train plain vs paraphrase-key cartridges (Host A) ===")
    cart_plain = train_cartridge(rt_a, mid, facts, rank=64, steps=200, lr=3e-3, verbose=False)
    rt_a.unmount(mid)
    cart_pp = train_cartridge(
        rt_a, mid, facts, rank=64, steps=200, lr=3e-3, verbose=False,
        key_prompts=dev_key_prompts, key_prototypes=8,
    )
    for tag, cart in [("plain", cart_plain), ("paraphrase-keys", cart_pp)]:
        rt_a.mount(cart)
        auto_calibrate_threshold(rt_a, relative=True, margin_z=1.5)
        r, t1 = route_stats(rt_a, eval_cases)
        fp = neutral_fp(rt_a, neutral_eval)
        print(f"  [Host A] {tag:15s} held-out paraphrase route={r*100:5.1f}% top1={t1*100:5.1f}% NeuFP={fp*100:5.1f}%")
        rt_a.unmount(mid)

    rt_a.detach()
    del model_a, rt_a
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("\n=== #2 transfer to Host B (1.5B): zero-label held-out paraphrase recall ===")
    try:
        tok_b, model_b = load_frozen(find_qwen("1.5b", "Qwen/Qwen2.5-1.5B"), device)
    except Exception as exc:
        return print(f"[pp] Skipping Host B: {exc}")
    prof_b = calibrate_host(model_b, tok_b, device, "qwen2.5-1.5b", k_kernel=48, k_bus=256, n_slots=6,
                            reference_anchors=prof_a.reference_anchors)
    rt_b = ONBRuntime(model_b, tok_b, prof_b, device=device, eps=0.25, gain=1.0)

    for tag, cart in [("plain", cart_plain), ("paraphrase-keys", cart_pp)]:
        for m in list(rt_b.cartridges):
            rt_b.unmount(m)
        rt_b.mount(cart)
        r, t1 = route_stats(rt_b, eval_cases)
        fp = neutral_fp(rt_b, neutral_eval)
        print(f"  [Host B] {tag:15s} absolute   route={r*100:5.1f}% top1={t1*100:5.1f}% NeuFP={fp*100:5.1f}%")
        for thr in (0.40, 0.45, 0.50, 0.55, 0.60, 0.65):
            rt_b.sim_thresholds = {}
            rt_b.sim_z_thresholds = {}
            rt_b.sim_threshold = thr
            r, t1 = route_stats(rt_b, eval_cases)
            fp = neutral_fp(rt_b, neutral_eval)
            print(f"  [Host B] {tag:15s} floor={thr:.2f} route={r*100:5.1f}% top1={t1*100:5.1f}% NeuFP={fp*100:5.1f}%")
        for mz in (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5):
            auto_calibrate_threshold(rt_b, relative=True, margin_z=mz)
            r, t1 = route_stats(rt_b, eval_cases)
            fp = neutral_fp(rt_b, neutral_eval)
            print(f"  [Host B] {tag:15s} z(m={mz:.2f}) route={r*100:5.1f}% top1={t1*100:5.1f}% NeuFP={fp*100:5.1f}%")

    print("\n=== #2 paraphrase transfer complete ===")


if __name__ == "__main__":
    main()
