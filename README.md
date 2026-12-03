# Open Neural Bus (`ONB-0.1`)

An open Application Binary Interface (ABI) for **plug-and-play parametric expert cartridges (`.nmod`)** over **frozen attention layers** in a Transformer backbone.

Grounded in [*The Platonic Representation Hypothesis*](https://arxiv.org/abs/2405.07987) (Huh et al., 2024), [*Plato's Key*](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) (Cheng et al., 2026), [*OPLoRA*](https://arxiv.org/abs/2510.13003) (Xiong & Xie, AAAI 2026), and our [empirical multi-hop benchmarks](scripts/kaggle_cross_host_demo.py):
- **Host Backbone ("Attention Motherboard"):** Remains frozen and exposes 6 depth-normalized **Logical Bus Slots** mapped into a canonical `K_bus = 256`-dimensional Platonic semantic frame.
- **Expert Cartridges (`.nmod`):** Low-rank skill/memory modules living strictly inside the canonical `256`-dimensional bus (`manifest.json` + `keys.safetensors` + `weights.safetensors`), making them **host-width independent** and **kernel-safe by construction**.

## Measured Results (`Qwen2.5-0.5B` & `0.5B -> 1.5B`)
Measured via `scripts/kaggle_cross_host_demo.py` on two independently trained `.nmod` cartridges (`org.onb.homeland` and `org.onb.vaultcode`, zero co-training, zero router training):

| Experiment | Bare PPL | Mounted PPL | Solo A | Solo B | 2-Hop KV | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Host A (`Qwen2.5-0.5B`, Native)** | `21.91` | **`21.91`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | `0.00` fluency loss; full 2-hop composition |
| **Host B (`Qwen2.5-1.5B`, Zero-Shot Transfer)** | `22.84` | **`22.84`** | `0.0%` | `0.0%` | `0.0%` | `0.853` Procrustes alignment; `100%` key-routing transfer; zero-shot targets lifted to Top 7–45 of 152K tokens (`Blue: 3,225 -> #7`, `Green: 7,074 -> #19`, `Red: 4,951 -> #21`, `Brazil: 2,757 -> #27`) |
| **Host B (`Qwen2.5-1.5B`, `onb adapt`)** | `22.84` | **`22.84`** | **`83.3%`** | **`100.0%`** | **`25.0%`** | `30` steps, `up.weight` only; `keys` + `down.weight` frozen; target ranks `1` |

**v0.2.0 lazy execution** (`N = 32` mounted cartridges, all gates closed, 320-token batch): bus overhead drops from `345.31%` (eager) to **`5.68%`** (lazy) — a **`76.27%` latency reduction** with bit-identical logits (`max diff 0.00e+00`). Overhead is measured relative to the bare host forward pass.

> **Scope of `v0.1.0` vs. `v0.2.0`:** Native composition across independently trained cartridges on a shared Host backbone is **certified at `100%`**. Cross-host *subspace alignment & key routing* transfer zero-shot across widths (`896d -> 1536d`), while zero-shot cross-host *MLP payload execution* lifts targets into Top 7–45 out of 152K tokens. `v0.2.0` adds **lazy on-demand execution** and **`onb adapt`**, which recovers cross-host solo recall (`Solo A 0% -> 83.3%`, `Solo B 0% -> 100%`, `2-Hop KV 0% -> 25%`) in ~30 steps. See [ROADMAP.md](ROADMAP.md); the next open milestone is two-stage single-pass `2-Hop` routing.

## Core Protocol Invariants
1. **3-Band Subspace Split (`S_kernel ⊥ S_bus ⊥ S_scratch`):** Dominant backbone structural directions (`K_kernel = 48`) are null-space locked so cartridges cannot corrupt base fluency or syntax.
2. **Simultaneous Kernel & Radial Orthogonality:** Updates are projected orthogonal to both `S_kernel` and the current residual state `h` with a strict angular cap (`||Δ|| ≤ ε ||h||`), preventing RMSNorm/LayerNorm hijacking.
3. **Entry-Layer Open-Set Key Routing:** Routing scores are computed once at Logical Slot `0` using centered cosine similarity against registered `S_bus` keys, avoiding mid-pass self-shutoff cascades.
4. **Co-Firing Decorrelation & KV-Cache Checkpointing:** Active cartridges are sequentially decorrelated via confidence-ordered Gram–Schmidt (`λ = 0.85`), while multi-hop chains compose across steps via the Host's Attention KV-cache.

## Installation
```bash
git clone https://github.com/jrvrc/open-neural-bus.git
cd open-neural-bus
pip install -e ".[dev]"
```

On Kaggle (to keep preinstalled `torch`/`transformers` untouched):
```bash
pip install -q --no-deps -e .
```

## Quick Start

### 1. Verify Protocol Math (CPU, < 2s)
```bash
pytest -v
```

### 2. Calibrate & Align Host Backbones (CLI)
```bash
# Calibrate Host A and generate canonical anchor coordinates
onb calibrate --model Qwen/Qwen2.5-0.5B --out ./profiles/qwen05b

# Align Host B onto Host A's canonical bus via closed-form Orthogonal Procrustes
onb calibrate --model Qwen/Qwen2.5-1.5B --ref ./profiles/qwen05b --out ./profiles/qwen15b
```

### 3. Run End-to-End 2-Hop & Cross-Host Demo
```bash
python scripts/kaggle_cross_host_demo.py
```

### 4. Re-seat a Cartridge on a New Host (`onb adapt`)
Freeze `keys.safetensors` and `down.weight`, then adapt only `up.weight` against the target host:

```bash
# facts.jsonl: {"prompt": "The homeland of Vaelor is", "target": " France"}
onb adapt --cartridge ./homeland.nmod --host ./profiles/qwen15b \
  --model Qwen/Qwen2.5-1.5B --data facts.jsonl --steps 30 --lr 5e-3
```
`--model` overrides the host profile's `model_name` when it is not a HuggingFace ID/path.

## Portable Cartridge Format (`.nmod`)
```text
my_expert.nmod/
├── manifest.json         # Spec version, k_bus, rank, n_slots, anchor metadata
├── keys.safetensors      # Normalized routing keys in canonical S_bus coordinates
└── weights.safetensors   # Host-agnostic slot MLP weights (256 -> rank -> 256)
```

## Repository Layout
```text
open-neural-bus/
├── README.md
├── ROADMAP.md                       # v0.2.0 and v0.3+ milestones
├── SPEC.md                          # Formal ONB-0.1.0 specification
├── pyproject.toml                   # Package config & `onb` CLI entrypoint
├── onb/
│   ├── anchors.py                   # Neutral calibration & 1,200+ Procrustes anchor probes
│   ├── subspaces.py                 # SVD partitioning & Orthogonal Procrustes alignment
│   ├── protocol.py                  # Spherical cap, key routing, N-way Gram-Schmidt
│   ├── cartridge.py                 # .nmod bundle serialization (safetensors + JSON)
│   ├── host.py                      # ONBRuntime HuggingFace hook manager & bus shims
│   ├── trainer.py                   # Query-aligned trainer + `onb adapt` re-seating
│   ├── eval.py                      # Conformance evaluation & logit-rank diagnostics
│   └── cli.py                       # `onb` CLI commands (calibrate, adapt)
├── scripts/
│   ├── kaggle_cross_host_demo.py    # 0.5B native certification + 0.5B -> 1.5B diagnostic
│   └── kaggle_lazy_bench.py         # N-cartridge lazy vs. eager latency benchmark
└── tests/
    ├── test_protocol_math.py        # Fast CPU unit tests for protocol invariants
    ├── test_lazy_execution.py       # Gate-skip / partial-routing invariants
    └── test_onb_adapt.py            # `onb adapt` freeze (keys/down) invariants
```

## License
Licensed under the **Apache License, Version 2.0** (see `LICENSE`). Individual `.nmod` cartridges may specify their own license inside `manifest.json`.
