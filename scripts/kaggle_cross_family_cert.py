"""Full cross-family / cross-tokenizer certification (ROADMAP v0.3 #4).

Trains ``Qwen2.5-0.5B`` cartridges once, then re-seats them onto unseen families:

* ``EleutherAI/pythia-1.4b``  — GPT-NeoX: ``gpt_neox.layers``, LayerNorm, parallel blocks, fp32.
* ``ibm-granite/granite-3.3-2b-base`` — independent IBM pretraining + tokenizer, fp16.
* ``microsoft/Phi-4-mini-instruct`` — 3.8B scale + ~200K vocab cross-tokenizer, fp16.

Every host follows the verified SmolLM2 recipe: ONB-Canon-v1 alignment, target-host prompt-only
key recalibration, per-cartridge gate floors, then 30-step ``onb adapt`` of ``up.weight`` only.

Host selection: ``ONB_CERT_HOSTS=pythia,granite,phi`` (default: all present targets).
"""

import gc
import glob
import os
import tempfile

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from onb import ONBRuntime, adapt_cartridge, calibrate_host, load_canon, load_nmod, save_nmod, train_cartridge
from onb.cross_tokenizer import build_cross_tokenizer_facts, resolve_torch_dtype
from onb.eval import (
    HOP2_PREFIX_TEMPLATE,
    evaluate_conformance,
    evaluate_hop2_variants,
    evaluate_two_hop_diagnostics,
)
from onb.trainer import (
    adapt_cartridge_prompt_only,
    auto_calibrate_threshold,
    collect_prompt_teacher_completions,
    register_cartridge_keys,
)

HOMELAND = "org.onb.homeland"
VAULTCODE = "org.onb.vaultcode"


def benchmark_generation(runtime, prompts, max_new_tokens=8):
    """Measure KV-cache and batched-decode speedups and check greedy equivalence."""
    import time

    runtime.mode = "eval"

    def _run(fn):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = fn()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return out, time.perf_counter() - t0

    seq_nocache, t_nocache = _run(
        lambda: [runtime.generate_ids(p, max_new_tokens=max_new_tokens, use_cache=False) for p in prompts]
    )
    seq_cache, t_cache = _run(
        lambda: [runtime.generate_ids(p, max_new_tokens=max_new_tokens, use_cache=True) for p in prompts]
    )
    batched, t_batch = _run(
        lambda: runtime.generate_ids_batch(prompts, max_new_tokens=max_new_tokens, use_cache=True)
    )

    print("\n--- KV-cache / batched generation benchmark ---")
    print(f"  prompts={len(prompts)} max_new_tokens={max_new_tokens}")
    print(f"  sequential (no cache): {t_nocache:.3f}s")
    print(f"  sequential (KV-cache): {t_cache:.3f}s  ({t_nocache / t_cache:.2f}x)")
    print(f"  batched    (KV-cache): {t_batch:.3f}s  ({t_nocache / t_batch:.2f}x vs seq/no-cache)")
    same_cache = seq_nocache == seq_cache
    same_batch = seq_nocache == batched
    print(f"  greedy identical (no-cache vs cache): {same_cache}")
    print(f"  greedy identical (no-cache vs batch): {same_batch}")
    if not (same_cache and same_batch):
        print("  !! WARNING: cached/batched greedy decode diverged from the no-cache baseline")
    return {
        "t_seq_nocache": t_nocache,
        "t_seq_cache": t_cache,
        "t_batch": t_batch,
        "same_cache": same_cache,
        "same_batch": same_batch,
    }


HOST_SPECS = [
    {
        "key": "pythia",
        "name": "Pythia-1.4B",
        "tag": "pythia",
        "hf": "EleutherAI/pythia-1.4b",
        "dtype": "fp32",
    },
    {
        "key": "granite",
        "name": "Granite-3.3-2B-base",
        "tag": "granite-3.3-2b-base",
        "hf": "ibm-granite/granite-3.3-2b-base",
        "dtype": "fp16",
    },
    {
        "key": "phi",
        "name": "Phi-4-mini-instruct",
        "tag": "phi-4-mini",
        "hf": "microsoft/Phi-4-mini-instruct",
        "dtype": "fp16",
    },
]


def find_model(tag: str, fallback: str) -> str:
    for p in glob.glob("/kaggle/input/**/config.json", recursive=True):
        d = os.path.dirname(p)
        dl = d.lower()
        if tag.lower() in dl and "gguf" not in dl:
            return d
    return fallback


def load_tokenizer(path: str, fallback: str):
    try:
        tok = AutoTokenizer.from_pretrained(path)
    except Exception as exc:
        if path != fallback:
            print(f"  tokenizer load from {path} failed ({exc}); retrying {fallback}")
            tok = AutoTokenizer.from_pretrained(fallback)
        else:
            raise
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_frozen(path: str, device: str, dtype_name: str):
    dtype = resolve_torch_dtype(dtype_name, device)
    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=dtype, low_cpu_mem_usage=True
    ).to(device)
    for p in model.parameters():
        p.requires_grad = False
    model.eval()
    return tok, model


def selected_specs() -> list[dict]:
    raw = os.environ.get("ONB_CERT_HOSTS", "pythia,granite,phi")
    wanted = {k.strip().lower() for k in raw.split(",") if k.strip()}
    return [s for s in HOST_SPECS if s["key"] in wanted]


def cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_variant(runtime, facts_a, facts_b, hops, label, debias, per_cart, margin, diag=False):
    runtime.debias_keys = debias
    runtime.sim_thresholds = {}
    if per_cart:
        thresholds = auto_calibrate_threshold(runtime, per_cartridge=True, margin=margin)
        print(f"  per-cartridge thresholds: { {k: round(v, 3) for k, v in thresholds.items()} }")
    else:
        auto_calibrate_threshold(runtime, per_cartridge=False)
        print(f"  global sim_threshold: {runtime.sim_threshold:.3f}")
    evaluate_conformance(runtime, facts_a, facts_b, hops, label, show_diag=diag)


def certify_target(spec, path, device, facts_a, facts_b, hops, tmp, canon, prof_a, adapt_steps,
                   completions_a=None, completions_b=None):
    print(f"\n=== {spec['name']} ({spec['dtype']}) from {path} ===")
    tok_b, model_b = load_frozen(path, device, spec["dtype"])

    if canon is not None:
        bridge_kwargs = dict(
            reference_anchors=canon.anchors,
            probes=canon.probes,
            canon_id=canon.canon_id,
        )
    else:
        bridge_kwargs = dict(reference_anchors=prof_a.reference_anchors)

    prof_b = calibrate_host(
        model_b,
        tok_b,
        device,
        spec["key"],
        k_kernel=48,
        k_bus=256,
        n_slots=6,
        **bridge_kwargs,
    )
    print(f"  alignment_cos: {prof_b.alignment_cos}")

    rt_b = ONBRuntime(model_b, tok_b, prof_b, device=device, eps=0.25, gain=1.0)
    rt_b.mount(load_nmod(os.path.join(tmp, "homeland.nmod"), device=device))
    rt_b.mount(load_nmod(os.path.join(tmp, "vaultcode.nmod"), device=device))

    print(f"\n--- {spec['name']}: weights-only transfer (keys from Host A) ---")
    run_variant(rt_b, facts_a, facts_b, hops, f"{spec['name']} transfer raw/global",
                debias=False, per_cart=False, margin=0.25)

    print(f"\n--- {spec['name']}: target-host prompt-only key recalibration ---")
    register_cartridge_keys(rt_b, rt_b.cartridges[HOMELAND], facts_a)
    register_cartridge_keys(rt_b, rt_b.cartridges[VAULTCODE], facts_b)
    run_variant(rt_b, facts_a, facts_b, hops, f"{spec['name']} recal per-cart (m=0.20)",
                debias=False, per_cart=True, margin=0.20, diag=True)

    if completions_a is not None and completions_b is not None:
        print(f"\n--- {spec['name']}: cross-tokenizer prompt-only adapt (Host A completions, no target labels) ---")
        saved_up = {
            mid: {k: m.up.weight.detach().clone() for k, m in cart.slot_mlps.items()}
            for mid, cart in rt_b.cartridges.items()
        }
        adapt_cartridge_prompt_only(
            rt_b, rt_b.cartridges[HOMELAND], [p for p, _ in facts_a], completions_a, steps=adapt_steps,
        )
        adapt_cartridge_prompt_only(
            rt_b, rt_b.cartridges[VAULTCODE], [p for p, _ in facts_b], completions_b, steps=adapt_steps,
        )
        run_variant(rt_b, facts_a, facts_b, hops, f"{spec['name']} prompt-only adapted (cross-tokenizer)",
                    debias=False, per_cart=True, margin=0.20, diag=True)
        for mid, cart in rt_b.cartridges.items():
            for k, module in cart.slot_mlps.items():
                with torch.no_grad():
                    module.up.weight.copy_(saved_up[mid][k])
        print(f"  (restored recalibrated baseline for the labeled-adapt leg)")

    print(f"\n--- {spec['name']}: onb adapt (up.weight only, {adapt_steps} steps) ---")
    adapt_cartridge(rt_b, rt_b.cartridges[HOMELAND], facts_a, steps=adapt_steps, lr=5e-3)
    adapt_cartridge(rt_b, rt_b.cartridges[VAULTCODE], facts_b, steps=adapt_steps, lr=5e-3)
    run_variant(rt_b, facts_a, facts_b, hops, f"{spec['name']} adapted recal per-cart (m=0.20)",
                debias=False, per_cart=True, margin=0.20, diag=True)

    if os.environ.get("ONB_CERT_DIAG", "1") == "1":
        evaluate_two_hop_diagnostics(rt_b, hops)
        evaluate_hop2_variants(rt_b, hops)

    rt_b.route_mode = "final_query"
    evaluate_conformance(
        rt_b, facts_a, facts_b, hops,
        f"{spec['name']} adapted + final-query isolation",
    )
    rt_b.route_mode = "per_token"

    evaluate_conformance(
        rt_b, facts_a, facts_b, hops,
        f"{spec['name']} adapted + carried-prefix (legacy)",
        hop2_template=HOP2_PREFIX_TEMPLATE,
    )

    rt_b.detach()
    del model_b, tok_b, rt_b, prof_b
    cleanup()


def main():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    qwen_path = find_model("0.5b", "Qwen/Qwen2.5-0.5B")
    specs = selected_specs()
    if not specs:
        print("No target hosts selected (ONB_CERT_HOSTS).")
        return

    print(f"Host A: {qwen_path}")
    target_paths = {s["key"]: find_model(s["tag"], s["hf"]) for s in specs}
    for s in specs:
        print(f"  target {s['name']}: {target_paths[s['key']]}")

    tok_a = load_tokenizer(qwen_path, "Qwen/Qwen2.5-0.5B")
    target_tokenizers = {}
    for s in specs:
        try:
            target_tokenizers[s["key"]] = load_tokenizer(target_paths[s["key"]], s["hf"])
        except Exception as exc:
            print(f"  Skipping {s['name']}: tokenizer unavailable ({exc})")

    available = [s for s in specs if s["key"] in target_tokenizers]
    if not available:
        print("No target tokenizers available; aborting after Host A would be pointless.")

    all_tokenizers = [tok_a] + [target_tokenizers[s["key"]] for s in available]
    facts_a, facts_b, hops, meta = build_cross_tokenizer_facts(all_tokenizers, n_facts=12)
    print(f"\nCross-tokenizer benchmark: {len(facts_a)} homeland / {len(facts_b)} vault facts")
    print(f"  intermediates: {meta['intermediates']}")
    print(f"  codes: {meta['codes']}")
    for word in meta["intermediates"][:4] + meta["codes"][:4]:
        print(f"  token_ids[{word!r}]: {meta['target_ids'][word]}")
    print(f"  vocab sizes: {[t.vocab_size for t in all_tokenizers]}")

    try:
        canon = load_canon("ONB-Canon-v1")
        if canon.k_bus != 256 or canon.n_slots != 6:
            raise ValueError(f"Unexpected canon shape k_bus={canon.k_bus}, n_slots={canon.n_slots}")
        print(f"\nCalibrating onto {canon.canon_id} ({len(canon.probes)} probes)")
    except Exception as exc:
        canon = None
        print(f"\nCanon unavailable; using pairwise anchors from Host A: {exc}")

    tok_a, model_a = load_frozen(qwen_path, device, "fp32")
    if canon is not None:
        prof_a = calibrate_host(
            model_a, tok_a, device, "qwen2.5-0.5b", k_kernel=48, k_bus=256, n_slots=6,
            reference_anchors=canon.anchors, probes=canon.probes, canon_id=canon.canon_id,
        )
    else:
        prof_a = calibrate_host(model_a, tok_a, device, "qwen2.5-0.5b", k_kernel=48, k_bus=256, n_slots=6)
    rt_a = ONBRuntime(model_a, tok_a, prof_a, device=device, eps=0.25)

    cart_a = train_cartridge(rt_a, HOMELAND, facts_a, rank=64, steps=250, lr=3e-3)
    rt_a.unmount(HOMELAND)
    cart_b = train_cartridge(rt_a, VAULTCODE, facts_b, rank=64, steps=250, lr=3e-3)
    rt_a.mount(cart_a)
    auto_calibrate_threshold(rt_a)
    evaluate_conformance(rt_a, facts_a, facts_b, hops, "Host A (Qwen2.5-0.5B native)")
    evaluate_conformance(
        rt_a, facts_a, facts_b, hops,
        "Host A (Qwen2.5-0.5B native) + carried-prefix (legacy)",
        hop2_template=HOP2_PREFIX_TEMPLATE,
    )

    tmp = tempfile.mkdtemp(prefix="onb_cross_family_cert_")
    save_nmod(cart_a, os.path.join(tmp, "homeland.nmod"))
    save_nmod(cart_b, os.path.join(tmp, "vaultcode.nmod"))

    completions_a = completions_b = None
    if os.environ.get("ONB_PROMPT_ONLY_CERT", "1") == "1":
        max_new = int(os.environ.get("ONB_PROMPT_MAX_NEW_TOKENS", "1"))
        for mid in list(rt_a.cartridges):
            rt_a.unmount(mid)
        rt_a.mount(cart_a)
        completions_a = collect_prompt_teacher_completions(
            rt_a, [p for p, _ in facts_a], max_new_tokens=max_new
        )
        rt_a.unmount(HOMELAND)
        rt_a.mount(cart_b)
        completions_b = collect_prompt_teacher_completions(
            rt_a, [p for p, _ in facts_b], max_new_tokens=max_new
        )
        rt_a.unmount(VAULTCODE)
        rt_a.mount(cart_a)
        print(f"\nTeacher completions (max_new_tokens={max_new}):")
        print(f"  homeland: {completions_a[:4]} ...")
        print(f"  vaultcode: {completions_b[:4]} ...")

    if os.environ.get("ONB_KV_BENCH", "1") == "1":
        benchmark_generation(rt_a, [p for p, _ in facts_a] + [p for p, _ in facts_b])

    rt_a.detach()
    del model_a, rt_a, cart_a, cart_b, tok_a
    cleanup()

    adapt_steps = int(os.environ.get("ONB_CERT_ADAPT_STEPS", "30"))
    for s in available:
        try:
            certify_target(s, target_paths[s["key"]], device, facts_a, facts_b, hops, tmp, canon, prof_a,
                           adapt_steps, completions_a=completions_a, completions_b=completions_b)
        except Exception as exc:
            print(f"\n!! {s['name']} certification failed: {exc}")
            import traceback
            traceback.print_exc()

    print("\n=== Cross-family certification complete ===")


if __name__ == "__main__":
    main()