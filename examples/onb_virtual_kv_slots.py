"""Gated Virtual-KV slots: simultaneous multi-behaviour composition on 1.5B.

This is the architectural follow-up to ``onb_multibehavior_cofire.py``.  Instead of summing
active behavioural deltas into the residual stream, each independently trained writer appends
its own canonical bus slots to the host K/V sequence.  The host attention heads then blend the
slots; inactive writers append nothing, so idle host drift is exactly zero.

    python examples/onb_virtual_kv_slots.py --model Qwen/Qwen2.5-1.5B \
      --profile /out/phase3/b_profile.pt --device cuda \
      --report /out/virtual_kv_slots.json
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import defaultdict

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from examples.onb_hardened_stack import load_host, measure_ppl, neutral_corpus
from examples.onb_multibehavior_cofire import (
    EXEC, SECURITY, VERIFY, held_prompts, leaked, traits, train_rows,
)
from onb import calibrate_host, load_canon
from onb.arch import get_hidden_layers
from onb.virtual_kv import GatedVirtualKV, VirtualKVCache

BEHAVIOUR_IDS = (SECURITY, EXEC, VERIFY)
SHORT = {SECURITY: "security", EXEC: "executive", VERIFY: "verification"}


def sequence_example(tok, prompt: str, target: str) -> tuple[torch.Tensor, torch.Tensor]:
    p = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids
    t = tok(target, return_tensors="pt", add_special_tokens=False).input_ids
    ids = torch.cat([p, t[:, :-1]], dim=1)
    labels = torch.cat([torch.full((1, p.shape[1] - 1), -100, dtype=t.dtype), t], dim=1)
    return ids, labels


def batch_examples(tok, rows: list[tuple[str, str]], pad_id: int
                   ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    examples = [sequence_example(tok, prompt, target) for prompt, target in rows]
    width = max(ids.shape[1] for ids, _ in examples)
    input_ids, labels, attention = [], [], []
    for ids, lab in examples:
        pad = width - ids.shape[1]
        input_ids.append(F.pad(ids[0], (0, pad), value=pad_id))
        labels.append(F.pad(lab, (0, pad), value=-100))
        attention.append(F.pad(torch.ones_like(ids[0]), (0, pad), value=0))
    return (torch.stack(input_ids), torch.stack(attention), torch.stack(labels))


def train_writer(controller: GatedVirtualKV, model, tok, module_id: str,
                 rows: list[tuple[str, str]], steps: int, lr: float,
                 batch_size: int = 4, seed: int = 0) -> dict:
    writer = controller.writers[module_id]
    for p in writer.parameters():
        p.requires_grad_(True)
    opt = torch.optim.AdamW(writer.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1),
                                                       eta_min=lr * 0.1)
    controller.set_active({module_id})
    rng = random.Random(seed)
    first_loss = None
    last_loss = None
    for step in range(1, steps + 1):
        take = rows if batch_size >= len(rows) else rng.sample(rows, batch_size)
        ids, attention, labels = batch_examples(tok, take, tok.pad_token_id)
        ids, attention, labels = (ids.to(model.device), attention.to(model.device),
                                  labels.to(model.device))
        cache = VirtualKVCache(controller)
        opt.zero_grad()
        out = model(input_ids=ids, attention_mask=attention, labels=labels,
                    past_key_values=cache, use_cache=True)
        loss = out.loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(writer.parameters(), 1.0)
        opt.step()
        sched.step()
        if first_loss is None:
            first_loss = float(loss.detach())
        last_loss = float(loss.detach())
        if step % 10 == 0 or step == steps:
            print(f"[train:{SHORT[module_id]}] step={step} loss={last_loss:.4f}", flush=True)
    return {"steps": steps, "first_loss": first_loss, "last_loss": last_loss}


@torch.no_grad()
def generate(controller: GatedVirtualKV, model, tok, prompt: str,
             active: set[str], max_new_tokens: int = 32) -> str:
    controller.set_active(active)
    cache = VirtualKVCache(controller)
    ids = tok(prompt, return_tensors="pt").input_ids.to(model.device)
    attention = torch.ones_like(ids)
    out = model(input_ids=ids, attention_mask=attention, past_key_values=cache,
                use_cache=True)
    generated: list[int] = []
    for _ in range(max_new_tokens):
        next_id = out.logits[:, -1, :].argmax(dim=-1)
        token = int(next_id.item())
        if token == tok.eos_token_id:
            break
        generated.append(token)
        ids = torch.cat([ids, next_id.view(1, 1)], dim=1)
        attention = torch.ones_like(ids)
        out = model(input_ids=next_id.view(1, 1), attention_mask=attention,
                    past_key_values=cache, use_cache=True)
    controller.set_active(set())
    return tok.decode(generated, skip_special_tokens=True)


def trait_recall(rows: list[dict]) -> dict:
    required = defaultdict(int)
    hits = defaultdict(int)
    for row in rows:
        wanted = {SHORT[mid] for mid in row["expected"]}
        for name in wanted:
            required[name] += 1
            if row["traits"][name]:
                hits[name] += 1
    return {name: {"hits": hits[name], "required": required[name],
                   "recall": hits[name] / required[name] if required[name] else 0.0}
            for name in required}


@torch.no_grad()
def evaluate(controller: GatedVirtualKV, model, tok, rows: list[dict],
             mode: str, gate_active: list[set[str]] | None, max_new_tokens: int) -> dict:
    out_rows = []
    for i, row in enumerate(rows):
        if mode == "oracle":
            active = set(row["expected"])
        elif mode == "routed" and gate_active is not None:
            active = set(gate_active[i])
        else:
            active = set()
        text = generate(controller, model, tok, row["prompt"], active, max_new_tokens)
        tr = traits(text)
        required = {SHORT[mid] for mid in row["expected"]}
        out_rows.append({
            "kind": row["kind"],
            "expected": sorted(row["expected"]),
            "active": sorted(active),
            "text": text.strip(),
            "traits": tr,
            "required_ok": all(tr[name] for name in required),
            "leak": leaked(text),
        })
    by_kind = defaultdict(lambda: {"contract": 0, "n": 0})
    for row in out_rows:
        by_kind[row["kind"]]["n"] += 1
        by_kind[row["kind"]]["contract"] += int(row["required_ok"])
    return {
        "contract": sum(row["required_ok"] for row in out_rows),
        "n": len(out_rows),
        "leaks": sum(row["leak"] for row in out_rows),
        "by_kind": dict(by_kind),
        "trait_recall": trait_recall(out_rows),
        "rows": out_rows,
    }


@torch.no_grad()
def virtual_ppl(controller: GatedVirtualKV, model, tok, text: str, active: set[str]) -> float:
    controller.set_active(active)
    ids = tok(text, return_tensors="pt").input_ids.to(model.device)
    cache = VirtualKVCache(controller)
    out = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=ids,
                past_key_values=cache, use_cache=True)
    controller.set_active(set())
    return float(torch.exp(out.loss))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--profile", default="/out/phase3/b_profile.pt")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])
    ap.add_argument("--steps", type=int, default=140)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--n-slots", type=int, default=2)
    ap.add_argument("--layer-start", type=int, default=0)
    ap.add_argument("--k-bus", type=int, default=256)
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--report", default="/out/virtual_kv_slots.json")
    ap.add_argument("--artifact-dir", default="/out/virtual_kv_slots")
    ap.add_argument("--gate-report", default="/out/multibehavior_cofire_eps10.json")
    args = ap.parse_args()

    dtype = getattr(torch, args.dtype)
    tok, model = load_host(args.model, args.device, dtype)
    # SDPA may drop the additive causal mask when there is no padding; eager keeps the 4-D mask
    # visible so the appended slot entries are actually attended to.
    model.config._attn_implementation = "eager"
    model.eval()

    if args.profile and os.path.exists(args.profile):
        prof = torch.load(args.profile, map_location="cpu", weights_only=False).to(args.device)
    else:
        canon = load_canon("ONB-Canon-v1")
        prof = calibrate_host(model, tok, args.device, args.model, k_kernel=48,
                              k_bus=args.k_bus, n_slots=6, reference_anchors=canon.anchors,
                              probes=canon.probes, canon_id=canon.canon_id)

    n_host_layers = len(get_hidden_layers(model))
    if not 0 <= args.layer_start < n_host_layers:
        raise ValueError(f"--layer-start must be in [0, {n_host_layers})")
    slot_layers = list(range(args.layer_start, n_host_layers))
    controller = GatedVirtualKV(model, k_bus=args.k_bus, n_slots=args.n_slots,
                                layer_indices=slot_layers)
    for mid in BEHAVIOUR_IDS:
        controller.add_writer(mid, device=model.device)
    controller.install()
    print(f"[vkv] layers={controller.n_layers} start={args.layer_start} "
          f"kv_heads={controller.kv_heads} head_dim={controller.head_dim} "
          f"slots={args.n_slots} bus={args.k_bus}", flush=True)

    rows = held_prompts()
    gate_active = None
    gate = None
    if os.path.exists(args.gate_report):
        with open(args.gate_report) as fh:
            prior = json.load(fh)
        gate = prior.get("gate")
        gate_active = []
        for row in prior.get("gate_rows", []):
            gate_active.append(set(row.get("active", [])))
        if len(gate_active) != len(rows):
            gate_active = None
        print(f"[gate] loaded prior routing: {gate}", flush=True)

    train_report = {}
    state_path = os.path.join(args.artifact_dir, "virtual_kv_writers.pt")
    if args.eval_only:
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        controller.load_state_dict(state["writers"])
        train_report = state.get("train", {})
    else:
        for kind, mid in (("security", SECURITY), ("executive", EXEC),
                          ("verification", VERIFY)):
            train_report[mid] = train_writer(controller, model, tok, mid,
                                              train_rows(kind), args.steps, args.lr,
                                              args.batch_size, seed=len(train_report))
        os.makedirs(args.artifact_dir, exist_ok=True)
        torch.save({"writers": controller.state_dict(), "train": train_report,
                    "n_layers": controller.n_layers, "kv_heads": controller.kv_heads,
                    "head_dim": controller.head_dim, "k_bus": args.k_bus,
                    "n_slots": args.n_slots}, state_path)
        print(f"[saved] {state_path}", flush=True)

    all_active = set(BEHAVIOUR_IDS)
    base_ppl = measure_ppl(model, tok, args.device, neutral_corpus(300)[-1])
    idle_ppl = virtual_ppl(controller, model, tok, neutral_corpus(300)[-1], set())
    active_ppl = virtual_ppl(controller, model, tok, neutral_corpus(300)[-1], all_active)
    idle_drift = abs(idle_ppl - base_ppl) / base_ppl
    print(f"[idle] base={base_ppl:.4f} idle={idle_ppl:.4f} all_active={active_ppl:.4f} "
          f"drift={idle_drift*100:.4f}%", flush=True)

    oracle = evaluate(controller, model, tok, rows, "oracle", None, args.max_new_tokens)
    routed = None
    if gate_active is not None:
        routed = evaluate(controller, model, tok, rows, "routed", gate_active,
                          args.max_new_tokens)
        print(f"[routed] contract={routed['contract']}/{routed['n']} "
              f"leaks={routed['leaks']}", flush=True)
    print(f"[oracle] contract={oracle['contract']}/{oracle['n']} leaks={oracle['leaks']}",
          flush=True)
    for name, rec in oracle["trait_recall"].items():
        print(f"[oracle:{name}] recall={rec['recall']*100:.1f}% "
              f"({rec['hits']}/{rec['required']})", flush=True)

    report = {
        "model": args.model,
        "mechanism": "gated virtual-KV slots (append, not residual add)",
        "protocol": {
            "writers": "3 independent canonical [n_slots, k_bus] slot banks + per-layer K/V",
            "routing": "prior phrase-span gate report; oracle active set also reported",
            "holdout": "28 combinations: 12 single, 12 pair, 4 all-three",
            "generation": f"greedy {args.max_new_tokens} tokens, eager attention",
        },
        "k_bus": args.k_bus,
        "n_slots": args.n_slots,
        "n_layers": controller.n_layers,
        "layer_start": args.layer_start,
        "kv_heads": controller.kv_heads,
        "head_dim": controller.head_dim,
        "train": train_report,
        "gate": gate,
        "idle_drift": {"base_ppl": base_ppl, "mounted_ppl": idle_ppl,
                       "drift": idle_drift},
        "all_active_ppl": active_ppl,
        "oracle": oracle,
        "routed": routed,
    }
    os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
    with open(args.report, "w") as fh:
        json.dump(report, fh, indent=2)
    print(f"[report] {args.report}", flush=True)


if __name__ == "__main__":
    main()
