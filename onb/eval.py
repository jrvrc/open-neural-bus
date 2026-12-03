"""ONB-0.1 conformance evaluation & rank diagnostics."""

from __future__ import annotations

import math
from typing import List, Tuple

import torch

from .anchors import PPL_EVAL_TEXTS
from .host import ONBRuntime


@torch.no_grad()
def evaluate_conformance(
    runtime: ONBRuntime,
    facts_a: List[Tuple[str, str]],
    facts_b: List[Tuple[str, str]],
    hop_pairs: List[Tuple[str, str, str]],
    label: str,
    hop2_template: str = "{p_a}{pred1}. The vault code for{pred1} is",
    show_diag: bool = False,
) -> None:
    def calc_ppl(mode_name: str) -> float:
        runtime.mode = mode_name
        nlls = []
        for txt in PPL_EVAL_TEXTS:
            enc = runtime.tokenizer(txt, return_tensors="pt").to(runtime.device)
            nlls.append(runtime.model(**enc, labels=enc.input_ids).loss.item())
        return math.exp(sum(nlls) / len(nlls))

    ppl_off = calc_ppl("off")
    ppl_on = calc_ppl("eval")

    def solo(ds):
        return sum(runtime.predict_next_token(p)[0].strip() == t.strip() for p, t in ds) / len(ds)

    acc_a, acc_b = solo(facts_a), solo(facts_b)

    ok_2hop = 0
    for p_a, _, ans_b in hop_pairs:
        pred1, _ = runtime.predict_next_token(p_a, entropy_thresh=0.25)
        pred2, _ = runtime.predict_next_token(hop2_template.format(p_a=p_a, pred1=pred1), entropy_thresh=0.25)
        if pred2.strip() == ans_b:
            ok_2hop += 1
    acc_2hop = ok_2hop / len(hop_pairs)

    ok_1pass = 0
    for p_a, _, ans_b in hop_pairs:
        pred, _ = runtime.predict_next_token(p_a)
        if pred.strip() == ans_b:
            ok_1pass += 1
    acc_1pass = ok_1pass / len(hop_pairs)

    print(
        f"[{label}] BarePPL={ppl_off:.2f} -> MountedPPL={ppl_on:.2f} | "
        f"Solo A={acc_a*100:.1f}% | Solo B={acc_b*100:.1f}% | "
        f"2-Hop KV={acc_2hop*100:.1f}% | 2-Hop 1-Pass={acc_1pass*100:.1f}%"
    )

    if show_diag:
        print(f"  sim_threshold = {runtime.sim_threshold:.3f}")
        for tag, sample in [("A", facts_a[:3]), ("B", facts_b[:3])]:
            for p, target in sample:
                t_id = runtime.tokenizer.encode(target, add_special_tokens=False)[0]
                enc = runtime.tokenizer(p, return_tensors="pt").to(runtime.device)

                runtime.mode = "off"
                l_off = runtime.model(**enc).logits[0, -1]
                r_off = int((l_off > l_off[t_id]).sum().item()) + 1

                runtime.mode = "eval"
                l_on = runtime.model(**enc).logits[0, -1]
                r_on = int((l_on > l_on[t_id]).sum().item()) + 1
                top3 = [runtime.tokenizer.decode([i]).strip() for i in l_on.topk(3).indices.tolist()]
                sims = {k: round(v, 3) for k, v in runtime.last_sims.items()}
                gates = {k: round(v, 3) for k, v in runtime.last_gates.items()}
                print(f"  [{tag}] '{p}' -> '{target.strip()}' | rank {r_off}->{r_on} | sims={sims} | gates={gates} | top3={top3}")
