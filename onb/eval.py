"""ONB-0.1 conformance evaluation & rank diagnostics."""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch

from .anchors import PPL_EVAL_TEXTS
from .host import ONBRuntime


def _accuracy(predict, dataset: List[Tuple[str, str]], entropy_thresh=None) -> float:
    """Direct next-token recall, optionally with the entropy gate enabled."""
    if not dataset:
        return 0.0
    ok = 0
    for prompt, target in dataset:
        pred, _ = predict(prompt, entropy_thresh=entropy_thresh)
        ok += pred.strip() == target.strip()
    return ok / len(dataset)


@torch.no_grad()
def measure_ppl(runtime: ONBRuntime, mode: str = "eval") -> float:
    """Perplexity on PPL_EVAL_TEXTS with the runtime in ``mode`` (restores the prior mode)."""
    saved_mode = runtime.mode
    runtime.mode = mode
    nlls = []
    try:
        for txt in PPL_EVAL_TEXTS:
            enc = runtime.tokenizer(txt, return_tensors="pt").to(runtime.device)
            nlls.append(runtime.model(**enc, labels=enc.input_ids).loss.item())
    finally:
        runtime.mode = saved_mode
    return math.exp(sum(nlls) / len(nlls))


@torch.no_grad()
def _sequence_accuracy(predict_ids, tokenize, dataset: List[Tuple[str, str]], entropy_thresh=None):
    """Greedy sequence exact-match and token accuracy for multi-token targets."""
    if not dataset:
        return 0.0, 0.0
    exact = token_ok = token_total = 0
    for prompt, target in dataset:
        t_ids = tokenize(target)
        gen = predict_ids(prompt, len(t_ids), entropy_thresh)
        exact += int(list(gen) == list(t_ids))
        token_total += len(t_ids)
        token_ok += sum(int(a == b) for a, b in zip(gen, t_ids))
    return exact / len(dataset), (token_ok / token_total if token_total else 0.0)


@torch.no_grad()
def teacher_forced_sequence_accuracy(
    runtime: ONBRuntime,
    dataset: List[Tuple[str, str]],
    module_id: str,
) -> Tuple[float, float]:
    """Sequence exact/token accuracy with the trained cartridge forced on target positions."""
    saved_mode, saved_train = runtime.mode, runtime.train_module_id
    runtime.mode, runtime.train_module_id = "train", module_id
    exact = token_ok = token_total = 0
    try:
        for prompt, target in dataset:
            t_ids = runtime.tokenizer.encode(target, add_special_tokens=False)
            p_ids = runtime.tokenizer(prompt, return_tensors="pt").input_ids.to(runtime.device)
            ids = torch.cat([p_ids, torch.tensor([t_ids[:-1]], device=runtime.device)], dim=1)
            labels = torch.cat([
                torch.full((p_ids.shape[1] - 1,), -100, dtype=torch.long, device=runtime.device),
                torch.tensor(t_ids, device=runtime.device),
            ])
            runtime._train_token_mask = (labels != -100).view(1, -1, 1)
            logits = runtime.model(input_ids=ids).logits
            preds = logits[0, p_ids.shape[1] - 1 : p_ids.shape[1] - 1 + len(t_ids)].argmax(dim=-1)
            exact += int(preds.tolist() == list(t_ids))
            token_total += len(t_ids)
            token_ok += sum(int(a == b) for a, b in zip(preds.tolist(), t_ids))
    finally:
        runtime._train_token_mask = None
        runtime.mode, runtime.train_module_id = saved_mode, saved_train
    return exact / len(dataset), token_ok / token_total


def evaluate_sequence_targets(
    runtime: ONBRuntime,
    dataset: List[Tuple[str, str]],
    label: str,
    entropy_thresh=None,
    tf_module_id: Optional[str] = None,
) -> None:
    """Reports multi-token sequence recall plus the native PPL drift guard."""
    runtime.mode = "eval"
    acc, tok_acc = _sequence_accuracy(
        runtime.generate_ids,
        lambda t: runtime.tokenizer.encode(t, add_special_tokens=False),
        dataset,
        entropy_thresh=entropy_thresh,
    )
    tf_text = ""
    if tf_module_id is not None:
        tf_exact, tf_tok = teacher_forced_sequence_accuracy(runtime, dataset, tf_module_id)
        tf_text = f" | TFSeqExact={tf_exact*100:.1f}% | TFTokenAcc={tf_tok*100:.1f}%"
    ppl_off = measure_ppl(runtime, "off")
    ppl_on = measure_ppl(runtime, "eval")
    runtime.mode = "eval"
    drift = abs(ppl_on - ppl_off) / ppl_off * 100.0
    print(
        f"[{label}] SeqExact={acc*100:.1f}% | TokenAcc={tok_acc*100:.1f}%{tf_text} | "
        f"BarePPL={ppl_off:.2f} -> MountedPPL={ppl_on:.2f} (drift={drift:.2f}%)"
    )


# Two ways to build the Hop-2 prompt. ``prefix`` is the naive carried-context composition
# (the original first-hop question remains in front of the second-hop question); ``clean``
# passes only the intermediate answer. The cross-family v25/v26 diagnosis showed the carried
# prefix is what breaks Hop-2 emission, independent of cartridge routing, so ``clean`` is the
# composition default (``prefix`` is kept for historical/ablation comparison).
HOP2_PREFIX_TEMPLATE = "{p_a}{pred1}. The vault code for{pred1} is"
HOP2_CLEAN_TEMPLATE = "The vault code for {pred1} is"
HOP2_CONTEXTS = {
    "prefix": HOP2_PREFIX_TEMPLATE,
    "clean": HOP2_CLEAN_TEMPLATE,
}


def hop2_prompt(prompt_a: str, pred1: str, context: str = "clean") -> str:
    """Builds the Hop-2 prompt for ``context`` (``"prefix"`` or ``"clean"``)."""
    try:
        template = HOP2_CONTEXTS[context]
    except KeyError:
        raise ValueError(f"Unknown hop2 context {context!r}.") from None
    return template.format(p_a=prompt_a, pred1=pred1)


def _two_hop_accuracy(predict, hop_pairs: List[Tuple[str, str, str]], hop2_template: str, entropy_thresh=None) -> float:
    """Two-step composition through the host KV path, optionally entropy-gated."""
    if not hop_pairs:
        return 0.0
    ok = 0
    for p_a, _, ans_b in hop_pairs:
        pred1, _ = predict(p_a, entropy_thresh=entropy_thresh)
        pred2, _ = predict(hop2_template.format(p_a=p_a, pred1=pred1), entropy_thresh=entropy_thresh)
        ok += pred2.strip() == ans_b
    return ok / len(hop_pairs)


def single_pass_two_hop_accuracy(predict, hop_pairs: List[Tuple[str, str, str]]) -> float:
    """Fraction of hop pairs whose *second-hop* answer is produced from the first-hop prompt alone.

    This is the single-pass composition metric (`2-Hop 1-Pass`): one forward pass over `p_a` must
    emit `ans_b`, with both cartridges mounted and (optionally) a stage-2 cascade reroute.
    """
    if not hop_pairs:
        return 0.0
    ok = 0
    for p_a, _, ans_b in hop_pairs:
        pred, _ = predict(p_a)
        ok += int(pred.strip() == ans_b.strip())
    return ok / len(hop_pairs)


@torch.no_grad()
def evaluate_single_pass_two_hop(
    runtime: ONBRuntime,
    facts_a: List[Tuple[str, str]],
    facts_b: List[Tuple[str, str]],
    hop_pairs: List[Tuple[str, str, str]],
    label: str,
    hop2_template: str = HOP2_CLEAN_TEMPLATE,
) -> dict:
    """Reports Solo A/B, multi-step `2-Hop KV`, and single-pass `2-Hop 1-Pass` for one config."""
    runtime.mode = "eval"
    predict = runtime.predict_next_token
    acc_a = _accuracy(predict, facts_a)
    acc_b = _accuracy(predict, facts_b)
    kv = _two_hop_accuracy(predict, hop_pairs, hop2_template)
    one_pass = single_pass_two_hop_accuracy(predict, hop_pairs)
    print(
        f"[{label}] Solo A={acc_a*100:.1f}% | Solo B={acc_b*100:.1f}% | "
        f"2-Hop KV={kv*100:.1f}% | 2-Hop 1-Pass={one_pass*100:.1f}%"
    )
    return {"solo_a": acc_a, "solo_b": acc_b, "kv": kv, "one_pass": one_pass}


def composed_two_hop_accuracy(predict, cases: List[Tuple[str, str]]) -> float:
    """Single-pass composition on a *distinct* composed query (not the hop-1 prompt).

    ``cases`` are ``(composed_prompt, hop2_target)`` pairs, e.g.
    ``("The homeland of Vaelor has vault code", " Blue")``. Because the prompt differs from the
    ``Solo A`` prompt, this does not contradict hop-1 recall.
    """
    if not cases:
        return 0.0
    ok = 0
    for prompt, target in cases:
        pred, _ = predict(prompt)
        ok += int(pred.strip() == target.strip())
    return ok / len(cases)


def _two_hop_breakdown(predict, hop_pairs: List[Tuple[str, str, str]], hop2_template: str, entropy_thresh=None):
    """Per-hop breakdown: Hop-1 answer recall, final 2-hop recall, and P(final | Hop-1)."""
    rows = []
    hop1_ok = final_ok = 0
    for p_a, ans_a, ans_b in hop_pairs:
        pred1, _ = predict(p_a, entropy_thresh=entropy_thresh)
        h1 = pred1.strip() == ans_a.strip()
        prompt2 = hop2_template.format(p_a=p_a, pred1=pred1)
        pred2, _ = predict(prompt2, entropy_thresh=entropy_thresh)
        h2 = pred2.strip() == ans_b.strip()
        hop1_ok += int(h1)
        final_ok += int(h2)
        rows.append({
            "p_a": p_a, "ans_a": ans_a, "pred1": pred1, "hop1": h1,
            "ans_b": ans_b, "pred2": pred2, "hop2": h2, "prompt2": prompt2,
        })
    n = len(hop_pairs)
    cond = (sum(r["hop1"] and r["hop2"] for r in rows) / hop1_ok) if hop1_ok else 0.0
    return {
        "n": n,
        "hop1": (hop1_ok / n) if n else 0.0,
        "final": (final_ok / n) if n else 0.0,
        "cond": cond,
    }, rows


@torch.no_grad()
def evaluate_conformance(
    runtime: ONBRuntime,
    facts_a: List[Tuple[str, str]],
    facts_b: List[Tuple[str, str]],
    hop_pairs: List[Tuple[str, str, str]],
    label: str,
    hop2_template: str = HOP2_CLEAN_TEMPLATE,
    show_diag: bool = False,
    entropy_thresh: float = 0.25,
) -> None:
    ppl_off = measure_ppl(runtime, "off")
    ppl_on = measure_ppl(runtime, "eval")
    runtime.mode = "eval"

    predict = runtime.predict_next_token
    acc_a = _accuracy(predict, facts_a)
    acc_b = _accuracy(predict, facts_b)
    acc_a_g = _accuracy(predict, facts_a, entropy_thresh=entropy_thresh)
    acc_b_g = _accuracy(predict, facts_b, entropy_thresh=entropy_thresh)
    acc_2hop = _two_hop_accuracy(predict, hop_pairs, hop2_template, entropy_thresh=entropy_thresh)
    acc_2hop_raw = _two_hop_accuracy(predict, hop_pairs, hop2_template, entropy_thresh=None)

    print(
        f"[{label}] BarePPL={ppl_off:.2f} -> MountedPPL={ppl_on:.2f} | "
        f"Solo A={acc_a*100:.1f}% | Solo B={acc_b*100:.1f}% | 2-Hop KV={acc_2hop*100:.1f}%"
    )
    print(
        f"  parity: gated(Solo A={acc_a_g*100:.1f}% | Solo B={acc_b_g*100:.1f}% | "
        f"2-Hop KV={acc_2hop*100:.1f}%) | ungated(Solo A={acc_a*100:.1f}% | "
        f"Solo B={acc_b*100:.1f}% | 2-Hop KV={acc_2hop_raw*100:.1f}%)"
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


@torch.no_grad()
def evaluate_two_hop_diagnostics(
    runtime: ONBRuntime,
    hop_pairs: List[Tuple[str, str, str]],
    hop2_template: str = HOP2_CLEAN_TEMPLATE,
    entropy_thresh: float = 0.25,
    sim_scales=(1.0, 0.8, 0.6, 0.4, 0.0),
    show_rows: int = 6,
) -> None:
    """Separates 2-hop gate failure from token-emission failure.

    Sweeps the per-cartridge similarity thresholds (``scale=1`` uses the calibrated floors, ``0``
    disables the similarity gate) and reports Hop-1 recall, final 2-hop recall, and conditional
    Hop-2 recall. Then prints per-pair Hop-2 key sims, gate values, and target ranks.
    """
    predict = runtime.predict_next_token
    saved_thr = runtime.sim_threshold
    saved_thrs = dict(runtime.sim_thresholds)
    runtime.mode = "eval"

    print("[2-hop diag] sim-threshold sweep (gated vs ungated entropy):")
    try:
        for scale in sim_scales:
            runtime.sim_threshold = saved_thr * scale
            runtime.sim_thresholds = {k: v * scale for k, v in saved_thrs.items()}
            gated, _ = _two_hop_breakdown(predict, hop_pairs, hop2_template, entropy_thresh=entropy_thresh)
            ungated, _ = _two_hop_breakdown(predict, hop_pairs, hop2_template, entropy_thresh=None)
            print(
                f"  scale={scale:.2f} | gated hop1={gated['hop1']*100:.1f}% "
                f"final={gated['final']*100:.1f}% cond={gated['cond']*100:.1f}% | "
                f"ungated final={ungated['final']*100:.1f}% cond={ungated['cond']*100:.1f}%"
            )
    finally:
        runtime.sim_threshold = saved_thr
        runtime.sim_thresholds = saved_thrs

    _, rows = _two_hop_breakdown(predict, hop_pairs, hop2_template, entropy_thresh=entropy_thresh)
    print(f"[2-hop diag] per-hop rows (scale=1.00, entropy={entropy_thresh}):")
    for row in rows[:show_rows]:
        enc = runtime.tokenizer(row["prompt2"], return_tensors="pt").to(runtime.device)
        ans_id = runtime.tokenizer.encode(row["ans_b"], add_special_tokens=False)[0]

        runtime.mode = "off"
        l_off = runtime.model(**enc).logits[0, -1]
        r_off = int((l_off > l_off[ans_id]).sum().item()) + 1

        runtime.mode = "eval"
        l_on = runtime.model(**enc).logits[0, -1]
        r_on = int((l_on > l_on[ans_id]).sum().item()) + 1
        pred2 = runtime.tokenizer.decode([int(l_on.argmax().item())])
        sims = {k: round(v, 3) for k, v in runtime.last_sims.items()}
        gates = {k: round(v, 3) for k, v in runtime.last_gates.items()}
        print(
            f"  hop1 '{row['pred1'].strip()}' ({'OK' if row['hop1'] else 'MISS'}) -> "
            f"'{row['ans_b'].strip()}' pred2='{pred2.strip()}' ({'OK' if row['hop2'] else 'MISS'}) | "
            f"rank {r_off}->{r_on} | sims={sims} | gates={gates}"
        )
    runtime.mode = "eval"


@torch.no_grad()
def evaluate_hop2_variants(
    runtime: ONBRuntime,
    hop_pairs: List[Tuple[str, str, str]],
    entropy_thresh: float = 0.25,
) -> None:
    """Separates carried-prefix contamination from cartridge-routing contamination on Hop-2.

    Crosses the hop-2 prompt context (``prefix`` = carried first-hop text, ``clean`` = isolated
    second-hop question) with the route mode (``per_token`` re-fires the first-hop cartridge on
    the carried prefix; ``final_query`` keeps only the cartridge that owns the final token).
    """
    predict = runtime.predict_next_token
    saved_mode = runtime.mode
    saved_route = runtime.route_mode
    runtime.mode = "eval"
    print("[hop2 variant] context x route_mode (hop1 / final / P(final|hop1)):")
    try:
        for ctx_label, template in HOP2_CONTEXTS.items():
            for route_mode in ("per_token", "final_query"):
                runtime.route_mode = route_mode
                summary, _ = _two_hop_breakdown(
                    predict, hop_pairs, template, entropy_thresh=entropy_thresh
                )
                print(
                    f"  context={ctx_label:<6} route={route_mode:<11} "
                    f"hop1={summary['hop1']*100:.1f}% final={summary['final']*100:.1f}% "
                    f"cond={summary['cond']*100:.1f}%"
                )
    finally:
        runtime.mode = saved_mode
        runtime.route_mode = saved_route
