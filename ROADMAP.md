# Open Neural Bus Roadmap (`v0.2.0` and Beyond)

`v0.1.0` establishes **100.0% native multi-hop composition** (`0.00` base PPL drift) and **zero-shot cross-host subspace alignment (`0.853` cosine) + key-routing transfer (`0.5B -> 1.5B`)**, lifting target tokens into the Top 7–45 out of 152K vocabulary tokens without retraining.

`v0.2.0` focuses on closing the remaining execution gap across hosts, phrasings, and scale.

---

## Target Scope for `v0.2.0`

### 1. Lazy Execution & On-Demand Streaming
**Status: COMPLETED** (`2026-12-03`, branch `exp/lazy-execution`, commit `034a5db`)
- **Problem:** Mounted cartridges currently run `slot_mlps` at every token before multiplying by `gate = 0.0`.
- **Plan:** Skip MLP execution whenever `gate <= 0` at Logical Slot `0` (only `keys.safetensors` stays hot in VRAM), enabling `N = 20+` mounted `.nmod` cartridges with near-zero inference overhead on unrelated tokens.
- **Result:** Gate routing is classified once per forward (`skip` / `partial` / `full`); closed cartridges never touch slot MLP weights and partial cartridges run only on triggered tokens. At `N = 32`, bus overhead dropped from `345.31%` (eager) to `5.68%` (lazy), a `76.27%` latency reduction with bit-identical logits (`max diff 0.00e+00`) and zero conformance regression. See `EXPERIMENTS.md`.

### 2. `onb adapt`: 1-Shot Cross-Host Cartridge Re-Seating
**Status: COMPLETED** (`2026-12-03`, branch `exp/onb-adapt`, commit `1b27230`)
- **Problem:** Zero-shot cross-host execution (`0.5B -> 1.5B`) transfers key routing (`100%`) and semantic neighborhoods (Top 7–45), but compounds `15–23%` Procrustes residual mismatch across 6 sequential layers against a new Host's unembedding priors.
- **Plan:** Add `onb adapt --cartridge <path.nmod> --host <profile_dir>` to freeze `keys.safetensors` and `down.weight`, and adapt **only `up.weight`** (`64 × 256` per slot) in ~20–30 steps against the target Host's readout geometry.
- **Result:** Added `adapt_cartridge()` + `onb adapt` CLI (JSONL facts). In 30 steps at lr `5e-3`, Host B (`1.5B`) improved from `Solo A 0% -> 83.3%`, `Solo B 0% -> 100%`, `2-Hop KV 0% -> 25%`, with target ranks `Top 7–45 -> 1` and no Host A / PPL regression. Keys and `down.weight` verified bit-identical. See `EXPERIMENTS.md`.

### 3. Two-Stage Bus Cascade (Single-Pass `2-Hop` Composition)
- **Problem:** Single entry-layer routing at Slot `0` locks out downstream experts for all 6 slots (`0..5`), forcing `2-Hop` handoffs to checkpoint through the KV-cache between tokens (`2-Hop 1-Pass = 0%`).
- **Plan:** Split the 6 slots into two routing stages:
  - **Stage 1 (`slots 0..2`):** Routes at Slot `0` and writes intermediate concepts onto `S_bus`.
  - **Stage 2 (`slots 3..5`):** Re-evaluates `competitive_route` at Slot `3` on the updated `S_bus` state, enabling single-pass expert chaining without intra-stage self-shutoff.

---

## Future Milestones (`v0.3+`)

- **Paraphrase-Robust Key Routing:** Multi-template / clustered prototype keys in `keys.safetensors` plus per-cartridge calibrated similarity thresholds in `manifest.json`.
- **Architecture-Agnostic Layer Resolver:** Support non-Llama/Qwen module hierarchies (e.g., `transformer.h`) inside `onb/host.py` and `onb/subspaces.py`.
- **Cross-Family Portability Benchmark:** Certify Procrustes `S_bus` alignment and `onb adapt` across distinct model families and tokenizers (e.g., `Qwen2.5` <-> `Llama-3.2` / `Gemma-2`) using final-token `ANCHOR_PROBES`.
- **Scale & Fluency Stress Suite:** Certify `N >= 10` simultaneously mounted cartridges against a held-out WikiText-2 perplexity slice and reasoning benchmarks.
