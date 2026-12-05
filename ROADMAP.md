# Open Neural Bus Roadmap (`v0.2.x` and Beyond)

`v0.1.0` established **100.0% native multi-hop composition** (`0.00` base PPL drift) and **zero-shot cross-host subspace alignment (`0.853` cosine) + key-routing transfer (`0.5B -> 1.5B`)**.

`v0.2.0` shipped **lazy execution (`5.68%` overhead at `N = 32`)**, **`onb adapt` (`30`-step `up.weight` re-seating)**, and the universal 100% Apache 2.0 **`ONB-Canon-v1`** canonical frame—lifting cross-host `0.5B -> 1.5B` `2-Hop KV` composition from **`25.0%` to `91.7%`** at auto-calibrated `sim_threshold = 0.600`.

`v0.2.x` and `v0.3+` focus on single-pass multi-hop routing, cross-family key calibration, **data-free motherboard upgrades**, **multi-token skill cartridges**, and **large-backbone scaling (`7B–70B+`)**.

---

## Shipped in `v0.2.0`

### 1. Lazy Execution & On-Demand Streaming
**Status: COMPLETED** (`2026-12-03`, branch `exp/lazy-execution`, commit `034a5db`)
- **Result:** Gate routing is classified once per forward pass (`skip` / `partial` / `full`); closed cartridges never touch slot MLP weights and partial cartridges run only on triggered tokens. At `N = 32`, total latency dropped **`76.27%`** (bus overhead above bare host: `345.31%` eager -> `5.68%` lazy) with bit-identical logits (`max diff 0.00e+00`).

### 2. `onb adapt`: 1-Shot Cross-Host Cartridge Re-Seating
**Status: COMPLETED** (`2026-12-03`, branch `exp/onb-adapt`, commit `1b27230`)
- **Result:** Added `adapt_cartridge()` + `onb adapt` CLI (`keys.safetensors` and `down.weight` frozen; only `up.weight` [`98,304` params] adapts in `30` steps).

### 3. `ONB-Canon-v1` Multi-Family Frame, `PREFIX_POOL` Keys & Runtime Hardening
**Status: COMPLETED** (`2026-12-04`, releases `canon-v1` & `v0.2.0`)
- **Canonical Frame (`onb/canon.py`):** Built and published 100% Apache 2.0 `ONB-Canon-v1` via Gram-Eigen consensus + Generalized Procrustes Analysis across three model families (`Qwen/Qwen3-4B-Base`, `HuggingFaceTB/SmolLM2-1.7B`, `allenai/OLMo-2-0425-1B`), with `load_canon()`, `save_canon()`, `build_canonical_frame()`, `onb calibrate --canon`, and `onb build-canon`.
- **Runtime & Key Fixes:** Added `PREFIX_POOL` registration in `register_cartridge_keys()` (`onb/trainer.py`), memory-safe `full_matrices=False` SVD + `.contiguous()` serialization (`onb/subspaces.py`), mixed-precision dtype casting (`onb/host.py`), and bumped `__version__ = "0.2.0"`.
- **Verified Cross-Host Result (`0.5B -> 1.5B` via `ONB-Canon-v1`):** Host B alignment `0.8887` (Slot 0) / `0.8903` (Slot 1); after 30-step `onb adapt` at auto-calibrated `sim_threshold = 0.600`: **`BarePPL=22.84 -> 22.84`**, **`Solo A = 91.7%`**, **`Solo B = 100.0%`**, **`2-Hop KV = 91.7%`** (up from `25.0%` pairwise).

---

## `v0.2.x` Next Up: Single-Pass Routing, Cross-Family Calibration & CLI Polish

- **Two-Stage Bus Cascade (Single-Pass `2-Hop` Composition) — PAUSED / hypothesis falsified (`2026-12-03`, `exp/two-stage-cascade`, `ddd99fa`):**
  - **Problem:** Single entry-layer routing at Slot `0` locks out downstream experts for all 6 slots (`0..5`), forcing `2-Hop` handoffs to checkpoint through the KV-cache between tokens (`2-Hop 1-Pass = 0%`).
  - **Attempted:** Split slots into **Stage 1 (`slots 0..2`)** routing at Slot `0` and **Stage 2 (`slots 3..5`)** re-evaluating `competitive_route` at Slot `3` on the updated `S_bus` state.
  - **Result:** No improvement (`2-Hop 1-Pass` stayed `0%`); stage-2 re-routing with entry-slot keys collapsed downstream cosines to `0.20–0.33`, dropping Host A `Solo A` to `8.3%` and `2-Hop KV` to `0%`. See `EXPERIMENTS.md`. Revisit only with per-slot stage-2 keys or a trained cascade adapter.
- **Per-Cartridge Adaptive Thresholds & Cross-Family Key Calibration:** **COMPLETED** (`2026-12-04`, branch `exp/cross-family-keys`, commit `b3f8b50`)
  - **Result:** `Qwen2.5-0.5B -> SmolLM2-1.7B` rises from `0%` to **`Solo A=100%`, `Solo B=100%`, `2-Hop KV=100%`** (`BarePPL=MountedPPL=34.51`) after (1) `ONB-Canon-v1` alignment (`0.954` slot-0 cos), (2) target-host prompt-only key recalibration, (3) per-cartridge thresholds (`homeland=0.609`, `vaultcode=0.538`), and (4) `onb adapt` (30 steps, `up.weight` only). Host A conformance unchanged (`21.91 -> 21.91`, `100/100/100`).
  - **Key finding:** Weights-only transfer stays `0%` even at `0.95` canon alignment; canon aligns subspace anchors but not synthetic fact-prompt keys or host token geometry. Key recalibration fixes routing; `onb adapt` fixes token emission.
  - **Implemented:** `auto_calibrate_threshold(..., per_cartridge=True)` (floors stored in `manifest.json`), runtime `sim_thresholds`, and optional `debias_keys=True` (template-centering; neutral/negative on SmolLM2, `2-Hop KV` fell to `16.7%`, so raw recalibrated keys win).
  - **Follow-up (open):** make key calibration non-transductive (held-out/neutral template probes) and test data-free `onb adapt` (v0.3) so target-host labels are not required.
- **Architecture-Agnostic Layer Resolver:** **COMPLETED** (`2026-12-04`, branch `exp/layer-resolver`)
  - Added `onb/arch.py` with `get_hidden_layers()`, `get_num_layers()`, and `get_hidden_size()`. All hardcoded `model.model.layers` / `hidden_size` / `num_hidden_layers` lookups in `onb/host.py`, `onb/subspaces.py`, and `onb/trainer.py` now go through it.
  - Resolves `model.layers` (Llama/Qwen/Mistral/SmolLM2/OLMo-2/Phi-3/Gemma), `transformer.h` (GPT-2/GPT-J/Falcon/Bloom/Phi-2), `gpt_neox.layers` (GPT-NeoX/Pythia), `model.decoder.layers` (OPT), and `transformer.blocks` (MPT). Config fallbacks: `num_hidden_layers`/`n_layer`/`num_layers`/`n_layers` and `hidden_size`/`n_embd`/`d_model`.
  - CPU tests cover every hierarchy, config fallbacks, unsupported models, and runtime hook attachment on a GPT-2 layout (`tests/test_layer_resolver.py`). Full suite: `31 passed`.
- **`onb train` CLI & Eval Parity (`onb/cli.py`, `onb/eval.py`):** **COMPLETED** (`2026-12-04`, branch `exp/train-cli`)
  - Added `onb train --module-id ... --host ... --data facts.jsonl --out ...` (`--rank`, `--steps`, `--lr`, `--concept-weight`, `--gain`, `--eps`, `--dtype`, `--device`), wired to `train_cartridge()` + `save_nmod()` and validated against a host profile.
  - `evaluate_conformance()` now prints a `parity:` line reporting **gated** (`entropy_thresh=0.25`) and **ungated** `Solo A/B` and `2-Hop KV` together, while the primary line keeps the original convention.
  - CPU tests cover train/adapt parsing and gated-vs-ungated accuracy helpers (`tests/test_train_cli_eval.py`). Full suite: `35 passed`.

---

## `v0.3`: Core Differentiators Beyond LoRA

These milestones close the gap between research prototype and production use cases across both edge SLMs (`0.5B–3B`) and large hosted backbones (`7B–70B+`):

- **Data-Free / Anchor-Only `onb adapt` (Zero-Dataset Motherboard Swaps):** *PARTIAL — prompt-only works; fully prompt-free remains open (`2026-12-04`).*
  - **Prompt-only (VERIFIED, `exp/prompt-only-adapt`, `885bafa`):** keep the cartridge's **prompts but no targets**; Host A labels them with teacher pseudo-labels and Host B is re-seated with frozen `keys`/`down`. Result: `Qwen2.5-0.5B -> 1.5B` **`Solo A = 91.7%`, `Solo B = 100%`, `2-Hop KV = 91.7%`**, exactly matching labeled `onb adapt` with zero target labels. CLI: `onb adapt --prompt-only --teacher-host ... --prompts-file prompts.txt`. See `EXPERIMENTS.md`.
  - **Synthetic template prompts (no private prompts):** `Solo A = 0%`, `Solo B = 41.7%`, `2-Hop KV = 16.7%`; the vaultcode mapping is country-specific, so arbitrary prompts do not transfer it.
  - **Anchor-delta distillation (`exp/data-free-adapt`, `a4945a2`): NEGATIVE.** MSE/cosine/top-k on public `ANCHOR_PROBES`; even at `MSE ≈ 0.27`, Host B stayed `0/0/0`.
  - **Unembedding alignment (`exp/unembed-align`, `4e3ac5f`): NEGATIVE.** Closed-form `W_U_B L_B M ≈ W_U_A L_A`; all/late/last-slot variants stayed `0/0/0` (`vocab >> k_bus` makes the map inconsistent; ignores later layers + `spherical_cap`).
  - **Next direction:** fully prompt-free re-seating is still open. Practical accepted path is prompt-only (drop labels, keep prompts). `--anchor-only/--unembed-align` remain experimental on their branches and are not merged.
- **Multi-Token & Skill Cartridge Training (`onb/trainer.py`):** *COMPLETE (`2026-12-05`, `exp/multi-token-train`, `b89dfff`).*
  - `_build_training_variants()` now accepts arbitrary-length targets; training uses sequence CE with `-100` prompt labels and applies the cartridge delta only at target positions (works for both `onb train` and `onb adapt`).
  - Multi-token generation uses sticky routing: once a cartridge fires on the prompt, it stays active for every generated position (matching the training mask).
  - Results (`Qwen2.5-0.5B -> 1.5B`): Host A `SeqExact = 100% / 100%`; Host B zero-shot `0% / 0%`; Host B after `40`-step `onb adapt` **`100.0% / 91.7%`** (`TokenAcc 100% / 93.1%`) with `0.00` PPL drift. Host A canonical single-token conformance holds at `100/100/100`, `21.91`.
  - Legacy single-token gradient parity is unit-tested against the old last-position CE path. See `EXPERIMENTS.md`.
- **Paraphrase-Robust Key Routing:** *COMPLETE (`2026-12-05`, `exp/paraphrase-keys`, `f19aba9`).*
  - `register_cartridge_keys(prompts=..., n_prototypes=...)` registers paraphrase templates without labels; `cluster_key_bank()` stores spherical k-means prototypes; fixed-prefix behavior is unchanged. CLI: `onb train --key-prompts-file ... --key-prototypes N`.
  - Per-cartridge `sim_threshold` is written to and loaded from `manifest.json`.
  - Host A held-out paraphrases: routing `75% -> 100%`, answer `70.8% -> 91.7%`, `0%` held-out FP; **16 prototypes match the 216-key bank** (`13.5x` smaller).
  - Cross-host zero-shot: paraphrase Top-1 `79.2% -> 100%`; manifest thresholds do **not** transfer, so per-host recalibration is required (`66.7-75%` absolute gate recall). See `EXPERIMENTS.md`.
  - **Follow-up:** relative/adaptive gate calibration to lift cross-host paraphrase recall from `75%` to `100%` without held-out false positives.
- **Full Cross-Family & Cross-Tokenizer Certification:** Build on initial `Qwen2.5-0.5B -> SmolLM2-1.7B` results to certify `100%` solo & multi-hop transfer across unseen families/tokenizers (`Qwen2.5` <-> `Llama-3.2` / `Gemma-2` / `SmolLM2` / `OLMo-2`).

---

## `v0.4+`: Large-Backbone Scaling & Real-World Benchmarks

- **Asymmetric Scaling ("Write Small, Read Big" `1.5B -> 32B/70B+`):**
  - Train `.nmod` cartridges cheaply on a single-GPU `1.5B–3B` host, then transfer and re-seat onto `32B–70B+` backbones in `bf16` (leveraging the `[0.58, 0.86]` depth band so autograd skips the bottom 58% of frozen host layers).
  - Benchmark whether `K_kernel = 48` and `K_bus = 256` remain kernel-safe and expressive at `d_model = 5120–8192` or require an optional `ONB-0.2` wide-bus profile (`K_bus = 512`).
- **Massive Multi-Tenant Cartridge Serving (`N = 1,000+`):** Benchmark holding `1,000+` `256d` key banks resident in `<100 MB` VRAM with on-demand CPU/NVMe streaming of triggered `.nmod` payloads for multi-tenant `7B–70B+` serving.
- **Cartridge Capacity & Active Co-Firing Stress Suite:** Measure storage density (`500–2,000+` facts per `rank=64` cartridge) and accuracy/latency when `K = 4–16` cartridges co-fire simultaneously on overlapping tokens.
- **Standard Knowledge, Multi-Hop & LoRA Head-to-Head Suite:** Certify native and cross-host cartridges on established benchmarks (**MQuAKE**, **CounterFact**, WikiText-2 perplexity slice) alongside direct comparisons against merged/unmerged LoRA and RAG baselines.

---

## Ecosystem, Packaging & Community Adoption

- [x] Publish 100% Apache 2.0 `ONB-Canon-v1` to GitHub Releases (`canon-v1`) and Hugging Face Datasets.
- [x] Release `v0.2.0` (`Latest`) with updated `README.md` benchmarks and `--canon` quickstart.
- [ ] Publish `open-neural-bus` to **PyPI** (`pip install open-neural-bus`).
- [ ] Add 1-click **Open in Kaggle** / **Open in Colab** notebook badges, a 45-second terminal demo GIF, and a GitHub Social Preview banner.
- [ ] Open `good first issue` / `help wanted` GitHub Issues tied to `v0.2.x` and `v0.3` milestones.
- [ ] Publish an architectural deep-dive / technical report and share reproducible demos on `r/LocalLLaMA`, `Show HN`, Hugging Face Papers, `r/MachineLearning`, and open-source AI Discords/newsletters.
