"""Compact ONB-0.1 certification + 0.5B -> 1.5B cross-host Procrustes diagnostic."""

import glob, os, tempfile, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from onb import ONBRuntime, adapt_cartridge, calibrate_host, load_nmod, save_nmod, train_cartridge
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
    cart_b = train_cartridge(rt_a, "org.onb.vaultcode", facts_b, rank=64, steps=250, lr=3e-3, concept_weight=0.0)
    rt_a.mount(cart_a)
    auto_calibrate_threshold(rt_a)
    evaluate_conformance(rt_a, facts_a, facts_b, hops, "Host A (0.5B Native)")

    rt_a.stage_split = 3
    evaluate_conformance(rt_a, facts_a, facts_b, hops, "Host A (0.5B two-stage, split=3)", show_diag=True)
    rt_a.stage_split = None

    tmp = tempfile.mkdtemp(prefix="onb_demo_")
    save_nmod(cart_a, os.path.join(tmp, "homeland.nmod"))
    save_nmod(cart_b, os.path.join(tmp, "vaultcode.nmod"))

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
    print(f"Host B alignment_cos: {prof_b.alignment_cos}")

    rt_b = ONBRuntime(model_b, tok_b, prof_b, device=device, eps=0.25, gain=1.0)
    b_homeland = load_nmod(os.path.join(tmp, "homeland.nmod"), device=device)
    b_vaultcode = load_nmod(os.path.join(tmp, "vaultcode.nmod"), device=device)
    rt_b.mount(b_homeland)
    rt_b.mount(b_vaultcode)
    auto_calibrate_threshold(rt_b)

    for g, e in [(1.0, 0.25), (2.5, 0.45)]:
        rt_b.gain, rt_b.eps = g, e
        evaluate_conformance(rt_b, facts_a, facts_b, hops, f"Host B (1.5B gain={g}, eps={e})", show_diag=(g == 2.5))

    rt_b.gain, rt_b.eps = 1.0, 0.25
    rt_b.stage_split = 3
    evaluate_conformance(rt_b, facts_a, facts_b, hops, "Host B (1.5B zero-shot two-stage, split=3)")
    rt_b.stage_split = None

    print("\n=== onb adapt: 1-shot cross-host re-seating on Host B ===")
    adapt_cartridge(rt_b, b_homeland, facts_a, steps=30, lr=5e-3)
    adapt_cartridge(rt_b, b_vaultcode, facts_b, steps=30, lr=5e-3)
    evaluate_conformance(
        rt_b, facts_a, facts_b, hops,
        "Host B (1.5B adapted, gain=1.0, eps=0.25)", show_diag=True,
    )

    rt_b.stage_split = 3
    evaluate_conformance(
        rt_b, facts_a, facts_b, hops,
        "Host B (1.5B adapted two-stage, split=3)", show_diag=True,
    )
    rt_b.stage_split = None


if __name__ == "__main__":
    main()
