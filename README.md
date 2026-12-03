# Open Neural Bus (`ONB-0.1`)

An open Application Binary Interface (ABI) for **plug-and-play parametric expert cartridges (`.nmod`)** over frozen Transformer Attention backbones.

Grounded in [*The Platonic Representation Hypothesis*](https://arxiv.org/abs/2405.07987) (Huh et al., 2024), [*Plato's Key*](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) (Cheng et al., 2026), [*OPLoRA*](https://arxiv.org/abs/2510.13003) (Xiong & Xie, AAAI 2026), and our [empirical multi-hop composition benchmarks](scripts/kaggle_cross_host_demo.py):
- **Host Backbone ("Attention Motherboard"):** Remains frozen and exposes 4 depth-normalized **Logical Bus Slots** mapped into a canonical `K_bus = 128`-dimensional Platonic semantic frame.
- **Expert Cartridges (`.nmod`):** Low-rank skill/memory modules living strictly inside the canonical `128`-dimensional bus (`manifest.json` + `keys.safetensors` + `weights.safetensors`), making them **host-width independent** and **kernel-safe by construction**.

## Core Protocol Invariants
1. **3-Band Subspace Split (`S_kernel ⊥ S_bus ⊥ S_scratch`):** Dominant backbone structural directions are null-space locked so cartridges cannot corrupt base fluency or syntax.
2. **Simultaneous Kernel & Radial Orthogonality:** Updates are projected orthogonal to both `S_kernel` and the current residual state `h` with a strict angular cap (`||Δ|| ≤ ε ||h||`), preventing RMSNorm/LayerNorm hijacking.
3. **Entry-Layer Open-Set Key Routing:** Routing scores are computed once at the entry slot using centered cosine similarity against registered `S_bus` keys, avoiding mid-pass self-shutoff cascades.
4. **Co-Firing Decorrelation & KV-Cache Checkpointing:** Active cartridges are sequentially decorrelated via confidence-ordered Gram–Schmidt (`λ = 0.85`), while multi-hop chains compose across steps via the Host's Attention KV-cache.

## Installation
```bash
git clone https://github.com/<your-username>/open-neural-bus.git
cd open-neural-bus
pip install -e ".[dev]"
```

## Quick Start

### 1. Verify Protocol Math (CPU, < 1s)
```bash
pytest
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

## Portable Cartridge Format (`.nmod`)
```text
my_expert.nmod/
├── manifest.json         # Spec version, k_bus, rank, n_slots, anchor metadata
├── keys.safetensors      # Normalized routing keys in canonical S_bus coordinates
└── weights.safetensors   # Host-agnostic slot MLP weights (128 -> rank -> 128)
```

## Repository Layout
```text
open-neural-bus/
├── README.md
├── SPEC.md                          # Formal ONB-0.1.0 specification
├── pyproject.toml                   # Package config & `onb` CLI entrypoint
├── onb/
│   ├── anchors.py                   # Neutral calibration & Procrustes anchor probes
│   ├── subspaces.py                 # SVD partitioning & Orthogonal Procrustes alignment
│   ├── protocol.py                  # Spherical cap, key routing, N-way Gram-Schmidt
│   ├── cartridge.py                 # .nmod bundle serialization (safetensors + JSON)
│   ├── host.py                      # ONBRuntime HuggingFace hook manager & bus shims
│   ├── trainer.py                   # Query-aligned, prefix-invariant cartridge trainer
│   └── cli.py                       # `onb` CLI commands
├── scripts/
│   └── kaggle_cross_host_demo.py    # 0.5B native certification + 0.5B -> 1.5B transfer
└── tests/
    └── test_protocol_math.py        # Fast CPU unit tests for protocol invariants
```

## License
Licensed under the **Apache License, Version 2.0** (see `LICENSE`). Individual `.nmod` cartridges may specify their own license inside `manifest.json`.
