"""A/B GPU latency benchmark for lazy on-demand slot-MLP execution (ROADMAP v0.2.0 #1)."""

import glob, os, time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from onb import ONBRuntime, calibrate_host
from onb.anchors import CALIBRATION_TEXTS, PPL_EVAL_TEXTS
from onb.cartridge import Cartridge


def find_qwen(tag: str, fallback: str) -> str:
    for p in glob.glob("/kaggle/input/**/config.json", recursive=True):
        d = os.path.dirname(p)
        if "qwen" in d.lower() and tag in d.lower() and "gguf" not in d.lower():
            return d
    return fallback


def load_frozen(path: str, device: str):
    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32).to(device)
    for p in model.parameters():
        p.requires_grad = False
    model.eval()
    return tok, model


def _sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()


@torch.no_grad()
def bench(runtime, model, enc, mode: str, device: str, repeats: int = 10, warmup: int = 3) -> float:
    runtime.mode = mode
    for _ in range(warmup):
        model(**enc)
    _sync(device)
    start = time.perf_counter()
    for _ in range(repeats):
        model(**enc)
    _sync(device)
    return (time.perf_counter() - start) / repeats


def main() -> None:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)

    tok, model = load_frozen(find_qwen("0.5b", "Qwen/Qwen2.5-0.5B"), device)
    profile = calibrate_host(model, tok, device, "qwen2.5-0.5b", k_kernel=48, k_bus=256, n_slots=6)
    runtime = ONBRuntime(model, tok, profile, device=device, sim_threshold=0.99)

    texts = CALIBRATION_TEXTS[:12] + PPL_EVAL_TEXTS
    enc = tok(texts, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
    n_tokens = int(enc.input_ids.numel())

    carts = []
    for i in range(32):
        cart = Cartridge.create(f"org.bench.{i}", k_bus=profile.k_bus, rank=64, n_slots=len(profile.slots))
        cart.keys[0] = torch.nn.functional.normalize(torch.randn(8, profile.k_bus), dim=-1)
        cart.to(device)
        carts.append(cart)

    off_ms = bench(runtime, model, enc, "off", device) * 1000.0
    print(f"[LAZY-BENCH] device={device} tokens={n_tokens} off_ms={off_ms:.3f}")

    mounted = 0
    for target in (1, 8, 32):
        while mounted < target:
            runtime.mount(carts[mounted])
            mounted += 1
        runtime.sim_threshold = 0.99

        runtime.mode = "eval"
        model(**enc)
        modes = list(runtime._active_modes.values())
        closed = sum(m == "skip" for m in modes)

        runtime.lazy = False
        eager_ms = bench(runtime, model, enc, "eval", device) * 1000.0
        eager_logits = model(**enc).logits.clone()
        runtime.lazy = True
        lazy_ms = bench(runtime, model, enc, "eval", device) * 1000.0
        lazy_logits = model(**enc).logits
        max_diff = float((eager_logits - lazy_logits).abs().max().item())

        overhead_eager = (eager_ms - off_ms) / off_ms * 100.0
        overhead_lazy = (lazy_ms - off_ms) / off_ms * 100.0
        reduction = (eager_ms - lazy_ms) / eager_ms * 100.0 if eager_ms > 0 else 0.0
        print(
            f"[LAZY-BENCH] N={target:2d} closed_gates={closed}/{len(modes)} | "
            f"eager_ms={eager_ms:.3f} lazy_ms={lazy_ms:.3f} | "
            f"eager_overhead={overhead_eager:.2f}% lazy_overhead={overhead_lazy:.2f}% | "
            f"time_saved={reduction:.2f}% | max_logit_diff={max_diff:.2e}"
        )


if __name__ == "__main__":
    main()