# Open Neural Bus Roadmap (`v0.2.0` and Beyond)

`v0.1.0` establishes **100.0% native multi-hop composition** (`0.00` base PPL drift) and **zero-shot cross-host subspace alignment (`0.853` cosine) + key-routing transfer (`0.5B -> 1.5B`)**, lifting target tokens into the Top 7–45 out of 152K vocabulary tokens without retraining.

`v0.2.x` closes the remaining execution, memory, and onboarding gaps across hosts, while `v0.3+` cements ONB's structural advantages over LoRA: **data-free motherboard swapping, multi-token skill cartridges, and cross-family portability**.

---

## Target Scope for `v0.2.0`

### 1. Lazy Execution & On-Demand Streaming
**Status: COMPLETED** (`2026-12-03`, branch `exp/lazy-execution`, commit `034a5db`)
- **Problem:** Mounted cartridges previously ran `slot_mlps` at every token before multiplying by `gate = 0.0`.
- **Plan:** Skip MLP execution whenever `gate <= 0` at Logical Slot `0` (only `keys.safetensors` stays hot in VRAM), enabling `N = 20+` mounted `.nmod` cartridges with near-zero inference overhead on unrelated tokens.
- **Result:** Gate routing is classified once per forward (`skip` / `partial` / `full`); closed cartridges never touch slot MLP weights and partial cartridges run only on triggered tokens. At `N = 32`, total latency dropped `76.27%` (overhead above bare host: `345.31%` eager -> `5.68%` lazy) with bit-identical logits (`max diff 0.00e+00`) and zero conformance regression. See `EXPERIMENTS.md`.

### 2. `onb adapt`: 1-Shot Cross-Host Cartridge Re-Seating
**Status: COMPLETED** (`2026-12-03`, branch `exp/onb-adapt`, commit `1b27230`)
- **Problem:** Zero-shot cross-host execution (`0.5B -> 1.5B`) transfers key routing (`100%`) and semantic neighborhoods (Top 7–45), but compounds `15–23%` Procrustes residual mismatch across 6 sequential layers against a new Host's unembedding priors.
- **Plan:** Add `onb adapt --cartridge <path.nmod> --host <profile_dir>` to freeze `keys.safetensors` and `down.weight`, and adapt **only `up.weight`** (`64 × 256` per slot; `98,304` params total) in ~20–30 steps against the target Host's readout geometry.
- **Result:** Added `adapt_cartridge()` + `onb adapt` CLI (JSONL facts). In 30 steps at lr `5e-3`, Host B (`1.5B`) improved from `Solo A 0% -> 83.3%`, `Solo B 0% -> 100%`, `2-Hop KV 0% -> 25%`, with target ranks `Top 7–45 -> 1` and no Host A / PPL regression. Keys and `down.weight` verified bit-identical. See `EXPERIMENTS.md`.

### 3. Two-Stage Bus Cascade (Single-Pass `2-Hop` Composition)
**Status: PLANNED**
- **Problem:** Single entry-layer routing at Slot `0` locks out downstream experts for all 6 slots (`0..5`), forcing `2-Hop` handoffs to checkpoint through the KV-cache between tokens (`2-Hop 1-Pass = 0%`).
- **Plan:** Split the 6 slots into two routing stages:
  - **Stage 1 (`slots 0..2`):** Routes at Slot `0` and writes intermediate concepts onto `S_bus`.
  - **Stage 2 (`slots 3..5`):** Re-evaluates `competitive_route` at Slot `3` on the updated `S_bus` state, enabling single-pass expert chaining without intra-stage self-shutoff.

---

## `v0.2.x` Runtime Hardening & Developer Experience

- **Prefix-Augmented Key Registration (`onb/trainer.py`):** Update `register_cartridge_keys()` to capture `PREFIX_POOL`-augmented keys rather than bare prompts alone, improving `Slot 0` recall on long multi-hop contexts (targeting the cross-host `2-Hop KV` gap of `25.0% -> 80%+`).
- **Memory-Safe SVD Calibration (`onb/subspaces.py`):** Switch `torch.linalg.svd(..., full_matrices=False)` in `calibrate_host()` to avoid $O(N_{\text{tokens}}^2)$ memory spikes when calibrating `7B+` backbones or larger anchor sets.
- **Architecture-Agnostic Layer Resolver:** Replace hardcoded `model.model.layers` lookups in `onb/host.py`, `onb/subspaces.py`, and `onb/trainer.py` with a unified `_get_layers(model)` helper supporting GPT-2 (`transformer.h`), Phi, Gemma, and Falcon hierarchies.
- **Evaluation Parity & Versioning (`onb/eval.py`, `onb/__init__.py`):** Report both entropy-gated (`entropy_thresh=0.25`) and ungated scores consistently across `Solo` and `2-Hop KV` evals; bump package `__version__` to `0.2.0` while keeping `onb_spec: "0.1.0"` in `.nmod` manifests.
- **`onb train` CLI & Minimal Python API:** Expose `train_cartridge()` via `onb train` in `onb/cli.py` and document a 10-line Python inference + cartridge creation quickstart in `README.md`.

---

## `v0.3`: Core Differentiators Beyond LoRA

- **Data-Free / Anchor-Only `onb adapt` (Zero-Dataset Motherboard Swaps):** Re-seat `up.weight` on a new Host Backbone using only public `ANCHOR_PROBES`, unembedding alignment, or Host A $\to$ Host B logit distillation—eliminating the need to retain the cartridge's original private `facts.jsonl` when upgrading base models.
- **Multi-Token & Skill Cartridge Training (`onb/trainer.py`):** Lift the single-token target restriction in `_build_training_variants()` to support sequence-level cross-entropy for multi-token completions, reasoning patterns, structured formatting, and tool-use skills.
- **Paraphrase-Robust Key Routing:** Multi-template / clustered prototype keys in `keys.safetensors` plus per-cartridge calibrated similarity thresholds in `manifest.json`.
- **Cross-Family & Cross-Tokenizer Portability Benchmark:** Certify Procrustes `S_bus` alignment and `onb adapt` across distinct model families and tokenizers (e.g., `Qwen2.5` <-> `Llama-3.2` / `Gemma-2`) using final-token `ANCHOR_PROBES`.

---

## `v0.4+`: Real-World Benchmarks & Scale Certification

- **Standard Knowledge & Multi-Hop Benchmarks:** Evaluate native and cross-host `.nmod` cartridges on established public benchmarks (**MQuAKE**, **CounterFact**) beyond synthetic entity/vault-code pairs.
- **Active Co-Firing & LoRA/Multi-LoRA Head-to-Head Suite:** Benchmark latency, base PPL drift, and recall when $K = 4, 8, 16+$ cartridges **co-fire simultaneously** on overlapping tokens, alongside direct comparisons against merged/unmerged LoRA and RAG baselines.
- **Scale & Fluency Stress Suite:** Certify `N >= 10` (and `N = 32`) mounted cartridges against a held-out WikiText-2 perplexity slice and general reasoning benchmarks.

---

## Ecosystem, Packaging & Community Adoption

- **Zero-Friction Distribution:**
  - Publish `open-neural-bus` to **PyPI** (`pip install open-neural-bus`).
  - Host pre-calibrated Host Profiles (`Qwen2.5-0.5B`, `Qwen2.5-1.5B`) and sample `.nmod` cartridges (`org.onb.homeland`, `org.onb.vaultcode`) on **Hugging Face Hub** / GitHub Releases.
  - Add 1-click **Open in Kaggle** and **Open in Colab** notebook badges for `scripts/kaggle_cross_host_demo.py`.
- **Documentation & Visual Storytelling:**
  - Add a Mermaid architecture diagram, a 45-second terminal demo GIF (bare failure -> `.nmod` mount -> 2-hop pass + `5.68%` lazy overhead), a concrete 2-hop prompt/output snippet, and a LoRA/PEFT/RAG comparison table to `README.md`.
  - Add a custom GitHub Social Preview banner and `good first issue` / `help wanted` GitHub Issues tied to `v0.2.x` and `v0.3` milestones.
- **Technical Write-Up & Launch:**
  - Publish an engineering deep-dive / technical report covering the 3-band subspace lock, Slot `0` open-set routing vs. mid-pass shutoff cascades, and cross-width Procrustes alignment.
  - Share reproducible demos and results with `r/LocalLLaMA`, `Show HN`, Hugging Face Papers, `r/MachineLearning`, and relevant open-source AI Discords/newsletters.