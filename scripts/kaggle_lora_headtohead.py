"""#5b LoRA head-to-head: .nmod cartridge vs merged/unmerged LoRA on the same facts.

Host A (Qwen2.5-0.5B), N=100 synthetic single-token facts. Measures fact recall and WikiText-style
PPL drift for:

  * ``.nmod cartridge``      -- native train_cartridge (rank=64)
  * ``LoRA unmerged``        -- minimal LoRA (rank=16, q_proj+v_proj), adapter active
  * ``LoRA merged``          -- adapter baked into base weights (eval must match unmerged)
  * ``base (no adapter)``    -- reference recall / PPL

LoRA is host-locked (``d_model``/layer-count bound), so unlike the cartridge it has no
`0.5B -> 1.5B` re-seat path. The PPL-drift columns show whether each method perturbs base fluency.
"""

import glob
import math
import os
import random

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from onb import ONBRuntime, calibrate_host, train_cartridge
from onb.anchors import CALIBRATION_TEXTS
from onb.lora import attach_lora, lora_parameters, merge_lora


def find_qwen(tag, fallback):
    for p in glob.glob("/kaggle/input/**/config.json", recursive=True):
        d = os.path.dirname(p)
        if "qwen" in d.lower() and tag in d.lower() and "gguf" not in d.lower():
            return d
    return fallback


def load_frozen(path, device):
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32).to(device)
    for p in model.parameters():
        p.requires_grad = False
    return tok, model


VALUE_WORDS = ["France", "Japan", "Brazil", "Egypt", "Canada", "Italy", "India", "Spain",
               "Norway", "Greece", "Mexico", "Poland", "China", "Germany", "Red", "Blue"]
_SYL_A = ["Va", "Kae", "Zor", "Lyr", "Dra", "Nys", "Tor", "Sel", "Gal", "Mir",
          "Ast", "Cor", "Brel", "Fen", "Ori", "Thal", "Rav", "Syl", "Mor", "El"]
_SYL_B = ["en", "ath", "is", "or", "un", "ay", "eth", "ir", "ov", "an", "ex", "ul", "on", "ar", "im"]


def gen_entities(n):
    return [f"{_SYL_A[i % 20]}{_SYL_B[(i // 20) % len(_SYL_B)]}{i}" for i in range(n)]


def single_token_values(tok, words):
    out = []
    for w in words:
        v = w if w.startswith(" ") else " " + w
        if len(tok.encode(v, add_special_tokens=False)) == 1 and v not in out:
            out.append(v)
    return out


@torch.no_grad()
def lm_recall(model, tok, facts, device):
    model.eval()
    ok = 0
    for prompt, target in facts:
        enc = tok(prompt, return_tensors="pt").to(device)
        pred = model(**enc).logits[0, -1].argmax().item()
        ok += int(tok.decode([pred]).strip() == target.strip())
    return ok / max(1, len(facts))


@torch.no_grad()
def lm_ppl(model, tok, device):
    model.eval()
    nlls = []
    for txt in CALIBRATION_TEXTS[:4]:
        enc = tok(txt, return_tensors="pt").to(device)
        nlls.append(model(**enc, labels=enc.input_ids).loss.item())
    return math.exp(sum(nlls) / len(nlls))


@torch.no_grad()
def rt_recall(rt, facts):
    rt.mode = "eval"
    ok = 0
    for prompt, target in facts:
        enc = rt.tokenizer(prompt, return_tensors="pt").to(rt.device)
        pred = rt.model(**enc).logits[0, -1].argmax().item()
        ok += int(rt.tokenizer.decode([pred]).strip() == target.strip())
    return ok / max(1, len(facts))


@torch.no_grad()
def rt_ppl(rt, mode):
    saved = rt.mode
    rt.mode = mode
    nlls = []
    try:
        for txt in CALIBRATION_TEXTS[:4]:
            enc = rt.tokenizer(txt, return_tensors="pt").to(rt.device)
            nlls.append(rt.model(**enc, labels=enc.input_ids).loss.item())
    finally:
        rt.mode = saved
    return math.exp(sum(nlls) / len(nlls))


def train_lora(model, tok, facts, loras, device, steps=300, lr=1e-3, batch=8, seed=0):
    params = lora_parameters(loras)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    rng = random.Random(seed)
    model.train()
    for step in range(1, steps + 1):
        chosen = rng.sample(facts, min(batch, len(facts)))
        opt.zero_grad()
        total = 0.0
        for prompt, target in chosen:
            enc = tok(prompt, return_tensors="pt").to(device)
            tid = tok.encode(target, add_special_tokens=False)[0]
            logits = model(**enc).logits[0, -1, :]
            total = total + F.cross_entropy(logits, torch.tensor(tid, device=device))
        loss = total / len(chosen)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step % 100 == 0 or step == steps:
            print(f"  [lora] step {step:3d}/{steps} loss={loss.item():.4f}")
    model.eval()


def main():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    n_facts = int(os.environ.get("ONB_LORA_FACTS", "100"))
    lora_rank = int(os.environ.get("ONB_LORA_RANK", "16"))
    lora_steps = int(os.environ.get("ONB_LORA_STEPS", "300"))

    tok, model = load_frozen(find_qwen("0.5b", "Qwen/Qwen2.5-0.5B"), device)
    values = single_token_values(tok, VALUE_WORDS)
    entities = gen_entities(n_facts)
    facts = [(f"The secret code for {e} is", values[i % len(values)]) for i, e in enumerate(entities)]
    mid = "org.onb.cart"

    print(f"\n=== #5b LoRA head-to-head (Host A 0.5B, N={n_facts}) ===")
    base_ppl = lm_ppl(model, tok, device)

    prof = calibrate_host(model, tok, device, "qwen2.5-0.5b", k_kernel=48, k_bus=256, n_slots=6)
    rt = ONBRuntime(model, tok, prof, device=device, eps=0.25)
    ppl_off = rt_ppl(rt, "off")
    cart = train_cartridge(rt, mid, facts, rank=64, steps=375, lr=3e-3, verbose=False, batch_size=8)
    rt.mount(cart)
    cart_recall = rt_recall(rt, facts)
    ppl_cart = rt_ppl(rt, "eval")
    rt.detach()
    del rt

    print("\n  method            recall   PPL     drift(vs base %.2f)" % base_ppl)
    print(f"  base               {lm_recall(model, tok, facts, device)*100:5.1f}%  {base_ppl:6.2f}")
    print(f"  .nmod cartridge    {cart_recall*100:5.1f}%  {ppl_cart:6.2f}  {abs(ppl_cart-ppl_off)/ppl_off*100:5.2f}%")

    loras = attach_lora(model, rank=lora_rank)
    print(f"  [lora] wrapped {len(loras)} projections (rank={lora_rank})")
    train_lora(model, tok, facts, loras, device, steps=lora_steps)
    ppl_lora = lm_ppl(model, tok, device)
    rec_lora = lm_recall(model, tok, facts, device)
    print(f"  LoRA unmerged      {rec_lora*100:5.1f}%  {ppl_lora:6.2f}  {abs(ppl_lora-base_ppl)/base_ppl*100:5.2f}%")

    merge_lora(loras)
    ppl_merged = lm_ppl(model, tok, device)
    rec_merged = lm_recall(model, tok, facts, device)
    print(f"  LoRA merged        {rec_merged*100:5.1f}%  {ppl_merged:6.2f}  {abs(ppl_merged-base_ppl)/base_ppl*100:5.2f}%")
    print(f"  merge delta |recall {rec_merged-rec_lora:+.3f}| |ppl {ppl_merged-ppl_lora:+.4f}| (should be ~0)")
    print("\n  note: LoRA is host-locked (no 0.5B->1.5B re-seat); .nmod re-seats (prior: 91.7/100/91.7).")

    print("\n=== #5b LoRA head-to-head complete ===")


if __name__ == "__main__":
    main()