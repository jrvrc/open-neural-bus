"""Residency-split benchmark: pinned vs streamed cartridge weights (Host A, Qwen2.5-0.5B).

Measures GPU memory and single-token latency for N mounted cartridges under:
  - residency="gpu"      : every slot MLP pinned on device (legacy)
  - residency="streamed" : keys resident; slot MLPs streamed on fire behind an LRU cache
Also checks greedy-output equivalence between the two modes for one cartridge.

N = ONB_N (default 128), cache size = ONB_CACHE (default 4), fire = ONB_FIRE (0 = all fire;
>0 = only that many carts fire, the realistic sparse multi-tenant case). No training needed: random weights of
the same shape are sufficient for a memory/overhead benchmark.
"""

import importlib.util
import os

import torch
import torch.nn.functional as F

from onb import ONBRuntime, calibrate_host
from onb.cartridge import Cartridge

_PP_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kaggle_paraphrase_transfer.py")
_spec = importlib.util.spec_from_file_location("pp_transfer", _PP_PATH)
pp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pp)


def _random_cart(module_id, k_bus, rank, n_slots, n_keys=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    cart = Cartridge.create(module_id, k_bus=k_bus, rank=rank, n_slots=n_slots)
    with torch.no_grad():
        for m in cart.slot_mlps.values():
            m.down.weight.normal_(0.0, 0.1, generator=g)
            m.up.weight.normal_(0.0, 0.1, generator=g)
        cart.keys = {0: F.normalize(torch.randn(n_keys, k_bus, generator=g), dim=-1)}
    return cart


def _clone(base, module_id, seed):
    c = Cartridge.create(module_id, k_bus=base.k_bus, rank=base.rank, n_slots=base.n_slots)
    c.slot_mlps.load_state_dict(base.slot_mlps.state_dict())
    c.keys = {k: v.clone() for k, v in base.keys.items()}
    return c


def _mb(x):
    return round(x / 1e6, 2)


def main():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    tok, model = pp.load_frozen(pp.find_qwen("0.5b", "Qwen/Qwen2.5-0.5B"), device)
    prof = calibrate_host(model, tok, device, "qwen2.5-0.5b", k_kernel=48, k_bus=256, n_slots=6)

    n = int(os.environ.get("ONB_N", "128"))
    cache = int(os.environ.get("ONB_CACHE", "4"))
    fire = int(os.environ.get("ONB_FIRE", "0"))
    base = _random_cart("org.bench.base", prof.k_bus, 64, len(prof.slots))
    carts = [base] + [_clone(base, f"org.bench.{i}", seed=i) for i in range(1, n)]
    prompt = "The homeland of Vaelor is"
    print(f"\n=== residency bench: N={n}, cache={cache}, fire={fire or 'all'}, device={device} ===")

    def run(mode, cache_size):
        rt = ONBRuntime(model, tok, prof, device=device, eps=0.25, residency=mode,
                        residency_cache_size=cache_size)
        for c in carts:
            rt.mount(c)
        rt.mode = "eval"
        if fire > 0:
            # Sparse multi-tenant: only the first ``fire`` carts open; the rest stay closed.
            rt.sim_thresholds = {c.module_id: (-1.0 if i < fire else 2.0) for i, c in enumerate(carts)}
        else:
            rt.sim_threshold = -1.0  # force all mounted cartridges to fire
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            mount_alloc = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            t0 = torch.cuda.Event(enable_timing=True)
            t1 = torch.cuda.Event(enable_timing=True)
            t0.record()
        else:
            mount_alloc = 0
            t0 = t1 = None
            import time
            wall0 = time.perf_counter()
        pred, _ = rt.predict_next_token(prompt)
        if torch.cuda.is_available():
            t1.record()
            torch.cuda.synchronize()
            ms = t0.elapsed_time(t1)
            peak = torch.cuda.memory_allocated()
            peak_all = torch.cuda.max_memory_allocated()
        else:
            ms = (time.perf_counter() - wall0) * 1000.0
            peak = peak_all = 0
        resident = len(rt.resident_cartridges)
        fired = sum(1 for g in rt.last_gates.values() if g > 0)
        print(f"[{mode:8s}] mount_alloc={_mb(mount_alloc)} MB | after_predict={_mb(peak)} MB | "
              f"peak={_mb(peak_all)} MB | resident={resident} | fired={fired} | "
              f"predict={ms:.1f} ms | pred={pred!r}")
        for c in carts:
            rt.unmount(c.module_id)
        rt.detach()
        del rt
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return pred

    pred_pinned = run("gpu", cache)
    pred_stream = run("streamed", cache)
    print(f"\nequivalence: pinned={pred_pinned!r} streamed={pred_stream!r} "
          f"match={pred_pinned.strip() == pred_stream.strip()}")
    print("=== residency bench complete ===")


if __name__ == "__main__":
    main()