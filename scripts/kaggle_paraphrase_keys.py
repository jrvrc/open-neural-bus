"""Paraphrase-robust key routing benchmark (Qwen2.5-0.5B -> 1.5B).

Held-out paraphrase prompts are never used for weight training or key registration. We compare:
  base       original prompts + PREFIX_POOL
  multi      + disjoint paraphrase templates (no labels)
  proto16/32 spherical k-means prototypes of the multi bank
Routing recall, top-1 routing, answer recall, and neutral false-positive rate are reported on
Host A and zero-shot Host B.
"""

import glob
import os
import tempfile

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from onb import ONBRuntime, adapt_cartridge, calibrate_host, load_nmod, save_nmod, train_cartridge
from onb.protocol import cluster_key_bank
from onb.trainer import auto_calibrate_threshold, register_cartridge_keys
from onb.anchors import CALIBRATION_TEXTS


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


def build_tasks(tok):
    entities = ["Vaelor", "Kaelen", "Zorath", "Lyris", "Draven", "Nyssa",
                "Torin", "Selene", "Galen", "Mirek", "Astrid", "Corvus"]
    c_pool = [" France", " Japan", " Brazil", " Egypt", " Canada", " Italy",
              " India", " Spain", " Norway", " Greece", " Mexico", " Poland", " China", " Germany"]
    w_pool = [" Red", " Blue", " Green", " Black", " White", " Gold",
              " Silver", " Pink", " Brown", " Gray", " Yellow", " Orange", " Purple", " Iron"]
    countries = [c for c in c_pool if len(tok.encode(c, add_special_tokens=False)) == 1][:12]
    codes = [w for w in w_pool if len(tok.encode(w, add_special_tokens=False)) == 1][:12]
    facts_a = [(f"The homeland of {e} is", c) for e, c in zip(entities, countries)]
    facts_b = [(f"The vault code for{c} is", w) for c, w in zip(countries, codes)]

    reg_a = [f"The home country of {e} is" for e in entities] + [f"{e} is originally from" for e in entities]
    eval_a = [f"Where does {e} come from? {e} is from" for e in entities] + [f"{e}'s homeland is" for e in entities]
    reg_b = [f"The code needed to unlock{c} is" for c in countries] + [f"For{c}, the vault code is" for c in countries]
    eval_b = [f"What is the vault code for{c}? The vault code is" for c in countries] + [
        f"What code does{c} use for its vault? The code is" for c in countries
    ]
    eval_cases = (
        [(p, facts_a[i % 12][1], "org.onb.homeland") for i, p in enumerate(eval_a)]
        + [(p, facts_b[i % 12][1], "org.onb.vaultcode") for i, p in enumerate(eval_b)]
    )
    originals = (
        [(p, t, "org.onb.homeland") for p, t in facts_a]
        + [(p, t, "org.onb.vaultcode") for p, t in facts_b]
    )
    return facts_a, facts_b, reg_a + reg_b, eval_cases, originals


@torch.no_grad()
def routing_metrics(runtime, cases, neutral_texts):
    route = top1 = answer = 0
    for prompt, target, correct_mid in cases:
        runtime.mode = "eval"
        enc = runtime.tokenizer(prompt, return_tensors="pt").to(runtime.device)
        logits = runtime.model(**enc).logits[:, -1, :]
        gates, sims = runtime.last_gates, runtime.last_sims
        route += int(gates.get(correct_mid, 0.0) > 0)
        other = max((v for k, v in sims.items() if k != correct_mid), default=-2.0)
        top1 += int(sims.get(correct_mid, -2.0) >= other)
        pred = runtime.tokenizer.decode([int(logits.argmax(dim=-1).item())])
        answer += int(pred.strip() == target.strip())

    fp = 0
    for txt in neutral_texts:
        runtime.mode = "eval"
        enc = runtime.tokenizer(txt, return_tensors="pt").to(runtime.device)
        runtime.model(**enc)
        fp += int(any(g > 0 for g in runtime.last_gates.values()))
    n = max(1, len(cases))
    return route / n, top1 / n, answer / n, fp / max(1, len(neutral_texts))


def set_variant(runtime, banks, calibrate=True, **calib_kwargs):
    for mid, bank in banks.items():
        runtime.cartridges[mid].keys[0] = bank.clone()
    if calibrate:
        auto_calibrate_threshold(runtime, per_cartridge=True, **calib_kwargs)
    else:
        runtime.sim_thresholds = {
            mid: float(runtime.cartridges[mid].manifest.get("sim_threshold", runtime.sim_threshold))
            for mid in banks
        }


NEUTRAL_CALIB = CALIBRATION_TEXTS[:12]
NEUTRAL_EVAL = CALIBRATION_TEXTS[12:]


def report(host, name, keys, cases, originals, neutral=NEUTRAL_EVAL):
    r, t1, a, fpr = routing_metrics(host, cases, neutral)
    orig, _, _, _ = routing_metrics(host, originals, neutral)
    print(f"[{host_name(host)}] {name:9s} keys={keys:3d} | Heldout Route={r*100:.1f}% | "
          f"Top1={t1*100:.1f}% | Ans={a*100:.1f}% | OrigRoute={orig*100:.1f}% | FP={fpr*100:.1f}%")


HOST_LABEL = "Host A (0.5B)"


def host_name(host):
    return getattr(host, "_bench_label", "Host")


def main():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    tmp = tempfile.mkdtemp(prefix="onb_para_")

    tok_a, model_a = load_frozen(find_qwen("0.5b", "Qwen/Qwen2.5-0.5B"), device)
    facts_a, facts_b, reg_prompts, eval_cases, originals = build_tasks(tok_a)
    prof_a = calibrate_host(model_a, tok_a, device, "qwen2.5-0.5b", k_kernel=48, k_bus=256, n_slots=6)
    rt_a = ONBRuntime(model_a, tok_a, prof_a, device=device, eps=0.25)
    rt_a._bench_label = HOST_LABEL

    cart_a = train_cartridge(rt_a, "org.onb.homeland", facts_a, rank=64, steps=250, lr=3e-3, verbose=False)
    rt_a.unmount("org.onb.homeland")
    cart_b = train_cartridge(rt_a, "org.onb.vaultcode", facts_b, rank=64, steps=250, lr=3e-3, verbose=False)
    rt_a.mount(cart_a)
    rt_a.mount(cart_b)

    base = {mid: cart.keys[0].detach().clone() for mid, cart in rt_a.cartridges.items()}
    set_variant(rt_a, base)
    report(rt_a, "base", base["org.onb.homeland"].shape[0], eval_cases, originals)

    original_prompts_a = [p for p, _ in facts_a]
    original_prompts_b = [p for p, _ in facts_b]
    reg_a = reg_prompts[:24]
    reg_b = reg_prompts[24:]
    register_cartridge_keys(rt_a, cart_a, prompts=original_prompts_a + reg_a)
    register_cartridge_keys(rt_a, cart_b, prompts=original_prompts_b + reg_b)
    multi = {mid: cart.keys[0].detach().clone() for mid, cart in rt_a.cartridges.items()}
    set_variant(rt_a, multi)
    report(rt_a, "multi", multi["org.onb.homeland"].shape[0], eval_cases, originals)

    variants = {"base": base, "multi": multi}
    for n_proto in (16, 32):
        proto = {
            mid: cluster_key_bank(bank, n_proto, seed=0)
            for mid, bank in multi.items()
        }
        variants[f"proto{n_proto}"] = proto
        set_variant(rt_a, proto)
        report(rt_a, f"proto{n_proto}", proto["org.onb.homeland"].shape[0], eval_cases, originals)

    for name, banks in variants.items():
        set_variant(rt_a, banks)
        for mid, cart in rt_a.cartridges.items():
            save_nmod(cart, os.path.join(tmp, f"{name}__{mid}.nmod"))

    rt_a.detach()
    del model_a, rt_a
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    try:
        tok_b, model_b = load_frozen(find_qwen("1.5b", "Qwen/Qwen2.5-1.5B"), device)
    except Exception as exc:
        return print(f"Skipping 1.5B: {exc}")

    prof_b = calibrate_host(model_b, tok_b, device, "qwen2.5-1.5b", k_kernel=48, k_bus=256, n_slots=6,
                            reference_anchors=prof_a.reference_anchors)
    rt_b = ONBRuntime(model_b, tok_b, prof_b, device=device, eps=0.25, gain=1.0)
    rt_b._bench_label = "Host B (1.5B, zero-shot)"

    for name, banks in variants.items():
        for mid in banks:
            rt_b.mount(load_nmod(os.path.join(tmp, f"{name}__{mid}.nmod"), device=device))
        set_variant(rt_b, banks, calibrate=False)
        report(rt_b, f"{name}+port", banks["org.onb.homeland"].shape[0], eval_cases, originals)
        set_variant(rt_b, banks)
        report(rt_b, name, banks["org.onb.homeland"].shape[0], eval_cases, originals)
        set_variant(rt_b, banks, floor=0.40, margin=0.10)
        report(rt_b, f"{name}+loose", banks["org.onb.homeland"].shape[0], eval_cases, originals)
        if name in {"base", "multi", "proto16"}:
            adapt_cartridge(rt_b, rt_b.cartridges["org.onb.homeland"], facts_a, steps=30, lr=5e-3, verbose=False)
            adapt_cartridge(rt_b, rt_b.cartridges["org.onb.vaultcode"], facts_b, steps=30, lr=5e-3, verbose=False)
            set_variant(rt_b, banks)
            report(rt_b, f"{name}+adapt", banks["org.onb.homeland"].shape[0], eval_cases, originals)
            set_variant(rt_b, banks, floor=0.40, margin=0.10)
            report(rt_b, f"{name}+adaptL", banks["org.onb.homeland"].shape[0], eval_cases, originals)
        for mid in list(banks):
            rt_b.unmount(mid)


if __name__ == "__main__":
    main()