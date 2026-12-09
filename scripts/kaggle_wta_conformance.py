"""Host A conformance guard for winner-take-all routing (ROADMAP v0.3.1 #5a).

Trains the standard 2-cartridge conformance pair (homeland / vaultcode), then runs
``evaluate_conformance`` twice on the *same* mounted runtime:

  * ``winner_take_all=False`` -- baseline per-token competitive routing
  * ``winner_take_all=True``  -- mutual exclusion (only the top-similarity cartridge fires)

Reports BarePPL -> MountedPPL drift, Solo A, Solo B and 2-Hop KV for both. The guard passes
iff drift <= 1.0%, Solo A >= 95%, Solo B >= 95%, and 2-Hop KV >= 90% with WTA on.
"""

import glob
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from onb import ONBRuntime, calibrate_host, train_cartridge
from onb.eval import evaluate_conformance
from onb.trainer import auto_calibrate_threshold


def find_qwen(tag: str, fallback: str) -> str:
    for p in glob.glob("/kaggle/input/**/config.json", recursive=True):
        d = os.path.dirname(p)
        if "qwen" in d.lower() and tag in d.lower() and "gguf" not in d.lower():
            return d
    return fallback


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
    hops = [(pa, a.strip(), b.strip()) for (pa, a), (_, b) in zip(facts_a, facts_b)]
    return facts_a, facts_b, hops


def load_frozen(path: str, device: str):
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32).to(device)
    for p in model.parameters():
        p.requires_grad = False
    return tok, model


def main():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    tok_a, model_a = load_frozen(find_qwen("0.5b", "Qwen/Qwen2.5-0.5B"), device)
    facts_a, facts_b, hops = build_tasks(tok_a)

    prof_a = calibrate_host(model_a, tok_a, device, "qwen2.5-0.5b", k_kernel=48, k_bus=256, n_slots=6)
    rt_a = ONBRuntime(model_a, tok_a, prof_a, device=device, eps=0.25)

    cart_a = train_cartridge(rt_a, "org.onb.homeland", facts_a, rank=64, steps=250, lr=3e-3, concept_weight=0.0)
    rt_a.unmount("org.onb.homeland")
    train_cartridge(rt_a, "org.onb.vaultcode", facts_b, rank=64, steps=250, lr=3e-3, concept_weight=0.0)
    rt_a.mount(cart_a)
    auto_calibrate_threshold(rt_a)

    print("\n=== WTA conformance guard (Host A 0.5B) ===")
    rt_a.winner_take_all = False
    evaluate_conformance(rt_a, facts_a, facts_b, hops, "WTA=off (baseline)")
    rt_a.winner_take_all = True
    evaluate_conformance(rt_a, facts_a, facts_b, hops, "WTA=on  (mutual exclusion)")
    print("\n=== WTA conformance guard complete ===")


if __name__ == "__main__":
    main()
