"""Split R/W bus: S_read at slot 0, S_write immediately before lm_head.

Stage 1 builds host-local S_write frames from shared-token W_U anchors and solves the closed-form
teacher->student pullback. Stage 2 checks Host A parity for h1/bracket after moving ``up`` to the
late write. Stage 3 applies the zero-step pullback on Host B and optionally polishes with 5 steps.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from onb import ONBRuntime, get_unembedding_weight, load_nmod
from onb.align import _solve_alignment
from onb.write_bus import (WriteBasis, apply_pullback, build_write_basis,
                           solve_write_pullback)
from scripts.phase3_dual_sided import _bracket_data, _h1_facts, adapt_grad, eval_bracket, eval_factual

PPL_NEUTRAL = ("The quiet river runs through the old town. The market opens at dawn and closes "
               "at dusk. A cool wind moves across the fields while the birds return. ") * 8


def load_host(path, device, dtype):
    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=dtype, low_cpu_mem_usage=True).to(device)
    for p in model.parameters():
        p.requires_grad = False
    model.eval()
    return tok, model


def shared_vocab_pairs(tok_a, tok_b):
    va, vb = tok_a.get_vocab(), tok_b.get_vocab()
    a_ids, b_ids = [], []
    for s, j in vb.items():
        i = va.get(s)
        if i is None:
            continue
        if tok_a.decode([i]) == tok_b.decode([j]):
            a_ids.append(i)
            b_ids.append(j)
    return a_ids, b_ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--a", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--b", default="HuggingFaceTB/SmolLM2-1.7B")
    ap.add_argument("--a-profile", default="/out/carts_fix/host_profile.pt")
    ap.add_argument("--b-profile", default="/out/smollm2_profile.pt")
    ap.add_argument("--carts", default="/out/carts_fix")
    ap.add_argument("--bracket", default="/out/phase3/bracket")
    ap.add_argument("--report", default="/out/split_rw_cross.json")
    args = ap.parse_args()

    tok_a, model_a = load_host(args.a, args.device, torch.float32)
    prof_a = torch.load(args.a_profile, map_location="cpu", weights_only=False)
    u_a = get_unembedding_weight(model_a).detach().float().cpu()
    h1_facts, h1_held = _h1_facts(tok_a)
    br_train_a, br_held_a = _bracket_data(tok_a)

    tok_b_probe = AutoTokenizer.from_pretrained(args.b)
    a_ids, b_ids = shared_vocab_pairs(tok_a, tok_b_probe)
    print(f"[anchors] shared={len(a_ids)}", flush=True)
    n_train = 1000 if len(a_ids) > 1200 else max(1, int(0.8 * len(a_ids)))
    a_anchor, b_anchor = a_ids[:1200], b_ids[:1200]
    a_tr, b_tr = a_anchor[:n_train], b_anchor[:n_train]

    basis_a = build_write_basis(model_a, tok_a, a_anchor, k_bus=prof_a.k_bus,
                                k_kernel=prof_a.k_kernel, device=args.device)
    print(f"[A write] S={tuple(basis_a.S.shape)} kernel={tuple(basis_a.Q_kernel.shape)}", flush=True)
    rt_a = ONBRuntime(model_a, tok_a, prof_a.to(args.device), device=args.device,
                      write_mode="pre_lm_head", write_basis=basis_a, route_mode="prompt_max")
    rt_a.mode = "off"

    h1_a = load_nmod(os.path.join(args.carts, "h1"), args.device)
    mid_rt = ONBRuntime(model_a, tok_a, prof_a.to(args.device), device=args.device,
                        route_mode="prompt_max")
    mid_rt.mode = "off"
    base_h1 = eval_factual(mid_rt, h1_a, h1_held)
    mid_rt.detach()
    split_h1 = eval_factual(rt_a, h1_a, h1_held)
    adapt_grad(rt_a, h1_a, h1_facts, steps=100, lr=5e-3)
    split_h1_100 = eval_factual(rt_a, h1_a, h1_held)
    print(f"[A h1] mid={base_h1*100:.1f}% split0={split_h1*100:.1f}% "
          f"split100={split_h1_100*100:.1f}%", flush=True)
    br_a = load_nmod(args.bracket, args.device)
    base_br = eval_bracket(rt_a, br_a, br_held_a, 32)["bracket_exact"]
    adapt_grad(rt_a, br_a, br_train_a, steps=40, lr=5e-3)
    split_br = eval_bracket(rt_a, br_a, br_held_a, 32)["bracket_exact"]
    print(f"[A bracket] mid={base_br*100:.1f}% split40={split_br*100:.1f}%", flush=True)
    del rt_a, model_a, prof_a
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    tok_b, model_b = load_host(args.b, args.device, torch.float16)
    prof_b = torch.load(args.b_profile, map_location="cpu", weights_only=False)
    u_b = get_unembedding_weight(model_b).detach().float().cpu()
    basis_b = build_write_basis(model_b, tok_b, b_anchor, k_bus=prof_b.k_bus,
                                k_kernel=prof_b.k_kernel, device=args.device)
    print(f"[B write] S={tuple(basis_b.S.shape)} kernel={tuple(basis_b.Q_kernel.shape)}", flush=True)
    pull = solve_write_pullback(basis_a, basis_b, u_a, u_b, a_tr, b_tr)
    T = pull["T"]
    all_pull = solve_write_pullback(basis_a, basis_b, u_a, u_b, a_anchor, b_anchor)
    print(f"[pullback] train={pull['train_residual']:.4f} held={pull['held_residual']:.4f} "
          f"all_held={all_pull['held_residual']:.4f}", flush=True)
    rt_b = ONBRuntime(model_b, tok_b, prof_b.to(args.device), device=args.device,
                      write_mode="pre_lm_head", write_basis=basis_b, route_mode="prompt_max")
    rt_b.mode = "off"
    h1_b_facts, h1_b_held = _h1_facts(tok_b)
    h1_b = load_nmod(os.path.join(args.carts, "h1"), args.device)
    apply_pullback(h1_b, T)
    h1_zero = eval_factual(rt_b, h1_b, h1_b_held)
    adapt_grad(rt_b, h1_b, h1_b_facts, steps=5, lr=5e-3)
    h1_five = eval_factual(rt_b, h1_b, h1_b_held)
    print(f"[B h1] pullback0={h1_zero*100:.1f}% pullback5={h1_five*100:.1f}%", flush=True)
    br_train_b, br_held_b = _bracket_data(tok_b)
    br_b = load_nmod(args.bracket, args.device)
    apply_pullback(br_b, T)
    br_zero = eval_bracket(rt_b, br_b, br_held_b, 32)["bracket_exact"]
    adapt_grad(rt_b, br_b, br_train_b, steps=30, lr=5e-3)
    br_thirty = eval_bracket(rt_b, br_b, br_held_b, 32)["bracket_exact"]
    print(f"[B bracket] pullback0={br_zero*100:.1f}% pullback30={br_thirty*100:.1f}%", flush=True)

    # Drift check with the late write cart mounted and all gates forced closed.
    ids = tok_b(PPL_NEUTRAL, return_tensors="pt").input_ids.to(args.device)
    rt_b.mode = "eval"
    rt_b.mount(h1_b)
    rt_b.sim_threshold, rt_b.sim_thresholds = 2.0, {}
    mount_ppl = float(torch.exp(model_b(input_ids=ids, labels=ids).loss))
    rt_b.mode = "off"
    base_ppl = float(torch.exp(model_b(input_ids=ids, labels=ids).loss))
    drift = abs(mount_ppl - base_ppl) / base_ppl

    report = {
        "a": args.a, "b": args.b,
        "anchors": {"shared": len(a_ids), "train": n_train},
        "write": {"a_S": list(basis_a.S.shape), "b_S": list(basis_b.S.shape)},
        "pullback": {k: pull[k] if k == "T" else float(pull[k]) for k in pull},
        "pullback_all": {k: all_pull[k] if k == "T" else float(all_pull[k]) for k in all_pull},
        "host_a": {"h1_mid": float(base_h1), "h1_split0": float(split_h1), "h1_split100": float(split_h1_100),
                   "bracket_mid": float(base_br), "bracket_split40": float(split_br)},
        "host_b": {"h1_pullback0": float(h1_zero), "h1_pullback5": float(h1_five),
                   "bracket_pullback0": float(br_zero), "bracket_pullback30": float(br_thirty)},
        "idle_drift": {"base_ppl": base_ppl, "mounted_ppl": mount_ppl, "drift": drift},
    }
    report["pullback"].pop("T", None)
    report["pullback_all"].pop("T", None)
    os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
    with open(args.report, "w") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
