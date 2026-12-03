"""
End-to-end ONB-0.1 Demonstration:
  1. Calibrates Host A (Qwen2.5-0.5B) & trains two independent .nmod cartridges (A & B).
  2. Certifies 0.5B Solo, Base Fluency (PPL), and 2-Hop KV-cache composition.
  3. (If Qwen2.5-1.5B is available) Aligns Host B via closed-form Procrustes on shared
     canonical anchors and sweeps (gain, eps) for ZERO-SHOT transfer onto 1.5B.
"""

import glob
import math
import os
import tempfile
import torch

from transformers import AutoModelForCausalLM, AutoTokenizer

from onb import ONBRuntime, calibrate_host, load_nmod, save_nmod, train_cartridge
from onb.anchors import PPL_EVAL_TEXTS
from onb.trainer import auto_calibrate_threshold


def find_qwen_path(size_tag: str, hf_fallback: str) -> str:
    cands = glob.glob("/kaggle/input/**/config.json", recursive=True)
    for p in cands:
        d = os.path.dirname(p)
        if "qwen" in d.lower() and size_tag in d.lower() and "gguf" not in d.lower():
            return d
    return hf_fallback


def build_disjoint_tasks(tokenizer):
    entities = [
        "Vaelor", "Kaelen", "Zorath", "Lyris", "Draven", "Nyssa",
        "Torin", "Selene", "Galen", "Mirek", "Astrid", "Corvus",
    ]
    country_pool = [
        " France", " Japan", " Brazil", " Egypt", " Canada", " Italy",
        " India", " Spain", " Norway", " Greece", " Mexico", " Poland",
        " China", " Germany", " Sweden", " Turkey",
    ]
    code_pool = [
        " Red", " Blue", " Green", " Black", " White", " Gold",
        " Silver", " Pink", " Brown", " Gray", " Yellow", " Orange",
        " Purple", " Iron", " Steel", " Glass",
    ]
    countries = [c for c in country_pool if len(tokenizer.encode(c, add_special_tokens=False)) == 1][:12]
    codes = [w for w in code_pool if len(tokenizer.encode(w, add_special_tokens=False)) == 1][:12]

    facts_a = [(f"The homeland of {e} is", c) for e, c in zip(entities, countries)]
    facts_b = [(f"The vault code for{c} is", w) for c, w in zip(countries, codes)]
    hop_pairs = [(pa, a.strip(), b.strip()) for (pa, a), (_, b) in zip(facts_a, facts_b)]
    return facts_a, facts_b, hop_pairs


@torch.no_grad()
def evaluate_runtime(
    runtime: ONBRuntime,
    facts_a,
    facts_b,
    hop_pairs,
    label: str,
    show_diag: bool = False,
):
    def calc_ppl(mode_name: str) -> float:
        runtime.mode = mode_name
        nlls = []
        for txt in PPL_EVAL_TEXTS:
            enc = runtime.tokenizer(txt, return_tensors="pt").to(runtime.device)
            nlls.append(runtime.model(**enc, labels=enc.input_ids).loss.item())
        return math.exp(sum(nlls) / len(nlls))

    ppl_off = calc_ppl("off")
    ppl = calc_ppl("eval")

    def solo(ds):
        ok = 0
        for p, t in ds:
            pred, _ = runtime.predict_next_token(p)
            if pred.strip() == t.strip():
                ok += 1
        return ok / len(ds)

    acc_a = solo(facts_a)
    acc_b = solo(facts_b)

    ok_2hop = 0
    for p_a, _, ans_b in hop_pairs:
        pred1, _ = runtime.predict_next_token(p_a, entropy_thresh=0.25)
        hop2_prompt = f"{p_a}{pred1}. The vault code for{pred1} is"
        pred2, _ = runtime.predict_next_token(hop2_prompt, entropy_thresh=0.25)
        if pred2.strip() == ans_b:
            ok_2hop += 1
    acc_2hop = ok_2hop / len(hop_pairs)

    print(
        f"[{label}] BarePPL={ppl_off:.2f} -> MountedPPL={ppl:.2f} | "
        f"Solo A={acc_a*100:.1f}% | Solo B={acc_b*100:.1f}% | 2-Hop KV={acc_2hop*100:.1f}%"
    )

    if show_diag:
        print(f"  sim_threshold = {runtime.sim_threshold:.3f}")
        for tag, sample in [("A", facts_a[:3]), ("B", facts_b[:3])]:
            for p, target in sample:
                t_id = runtime.tokenizer.encode(target, add_special_tokens=False)[0]
                enc = runtime.tokenizer(p, return_tensors="pt").to(runtime.device)

                runtime.mode = "off"
                logits_off = runtime.model(**enc).logits[0, -1]
                rank_off = int((logits_off > logits_off[t_id]).sum().item()) + 1

                runtime.mode = "eval"
                logits_on = runtime.model(**enc).logits[0, -1]
                rank_on = int((logits_on > logits_on[t_id]).sum().item()) + 1
                top3 = [
                    runtime.tokenizer.decode([i]).strip()
                    for i in logits_on.topk(3).indices.tolist()
                ]
                sims_fmt = {k: round(v, 3) for k, v in runtime.last_sims.items()}
                gates_fmt = {k: round(v, 3) for k, v in runtime.last_gates.items()}

                print(
                    f"  [{tag}] '{p}' -> target '{target.strip()}' | "
                    f"rank {rank_off}->{rank_on} | "
                    f"sims={sims_fmt} | gates={gates_fmt} | top3={top3}"
                )


def main():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    path_05b = find_qwen_path("0.5b", "Qwen/Qwen2.5-0.5B")
    print(f"Loading Host A (0.5B): {path_05b} on {device}")

    tok_a = AutoTokenizer.from_pretrained(path_05b)
    model_a = AutoModelForCausalLM.from_pretrained(path_05b, torch_dtype=torch.float32).to(device)
    for p in model_a.parameters():
        p.requires_grad = False

    facts_a, facts_b, hop_pairs = build_disjoint_tasks(tok_a)

    profile_a = calibrate_host(
        model_a,
        tok_a,
        device,
        model_name="qwen2.5-0.5b",
        k_kernel=48,
        k_bus=256,
        n_slots=6,
    )
    rt_a = ONBRuntime(model_a, tok_a, profile_a, device=device, eps=0.25)

    cart_a = train_cartridge(rt_a, "org.onb.homeland", facts_a, rank=64, steps=250, lr=3e-3)
    # Train B cleanly in isolation, then mount both
    rt_a.unmount("org.onb.homeland")
    cart_b = train_cartridge(rt_a, "org.onb.vaultcode", facts_b, rank=64, steps=250, lr=3e-3)
    rt_a.mount(cart_a)
    auto_calibrate_threshold(rt_a)

    evaluate_runtime(rt_a, facts_a, facts_b, hop_pairs, "Host A (0.5B Native)", show_diag=False)

    # Save portable .nmod bundles
    tmp_dir = tempfile.mkdtemp(prefix="onb_demo_")
    save_nmod(cart_a, os.path.join(tmp_dir, "homeland.nmod"))
    save_nmod(cart_b, os.path.join(tmp_dir, "vaultcode.nmod"))
    print(f"Exported portable .nmod bundles to {tmp_dir}")

    # Free Host A VRAM before attempting Cross-Host Transfer onto 1.5B
    rt_a.detach()
    del model_a, rt_a
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    path_15b = find_qwen_path("1.5b", "Qwen/Qwen2.5-1.5B")
    print(f"\nAttempting Cross-Host Transfer onto Host B (1.5B): {path_15b}")
    try:
        tok_b = AutoTokenizer.from_pretrained(path_15b)
        model_b = AutoModelForCausalLM.from_pretrained(path_15b, torch_dtype=torch.float32).to(device)
    except Exception as exc:
        print(f"Skipping 1.5B cross-host transfer (model not attached/online): {exc}")
        return

    for p in model_b.parameters():
        p.requires_grad = False

    profile_b = calibrate_host(
        model_b,
        tok_b,
        device,
        model_name="qwen2.5-1.5b",
        k_kernel=48,
        k_bus=256,
        n_slots=6,
        reference_anchors=profile_a.reference_anchors,
    )
    print(f"Host B Procrustes held-out anchor cosine similarity: {profile_b.alignment_cos}")

    rt_b = ONBRuntime(model_b, tok_b, profile_b, device=device, eps=0.25, gain=1.0)
    rt_b.mount(load_nmod(os.path.join(tmp_dir, "homeland.nmod"), device=device))
    rt_b.mount(load_nmod(os.path.join(tmp_dir, "vaultcode.nmod"), device=device))
    auto_calibrate_threshold(rt_b)

    for g, e in [(1.0, 0.25), (2.5, 0.45), (4.0, 0.60)]:
        rt_b.gain = g
        rt_b.eps = e
        evaluate_runtime(
            rt_b,
            facts_a,
            facts_b,
            hop_pairs,
            f"Host B (1.5B gain={g}, eps={e})",
            show_diag=(g in (2.5, 4.0)),
        )


if __name__ == "__main__":
    main()
