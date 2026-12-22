# ROADMAP Archive (verbatim pre-v0.7.1 roadmap)

> **Historical provenance note.** This file preserves the full pre-rewrite
> `ROADMAP.md` chronology (through the v0.5/v0.6 planning era) verbatim below.
> Commit SHAs in this historical text predate the 2026-12-22 `git filter-repo`
> license-purge history rewrite and are therefore not resolvable in the
> current repository; current rewritten release tags are listed in
> [`../ROADMAP.md`](../ROADMAP.md). See [`../EXPERIMENTS.md`](../EXPERIMENTS.md)
> for the authoritative measured results and [`../CHANGELOG.md`](../CHANGELOG.md)
> for release notes.
>
> Archived 2026-12-22.

---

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
  - **Revisit (`2026-12-09`, `exp/per-slot-cascade`, kernels v42-v43, commits `dfe7db0`/`2ac3a28`) — NEGATIVE + METRIC ILL-POSED:** per-slot keys (`key_slots`) + `cascade_slot`/`cascade_threshold`; registering stage-2 keys from the **actual post-hop-1 state** (`register_cascade_keys`) makes the stage-2 gate fire (`sim≈1.0`, `12/12`) and lifts `2-Hop 1-Pass` to **`8.3%`** (first non-zero), but only at `Solo A = 0%`. **Root cause:** `2-Hop 1-Pass` scores the *same* hop-1 prompt `p_a` for the hop-2 answer, while `Solo A` scores `p_a` for the hop-1 answer — contradictory for a deterministic model, so `1-Pass>0` and `Solo A=100%` are mutually exclusive. **Action:** redefine the milestone to use a **distinct composed query** (e.g. `"The homeland of {e} has vault code"`) or an explicit stage/mode signal before spending more GPU; infrastructure (`key_slots`, cascade routing, `register_cascade_keys`, `single_pass_two_hop_accuracy`) is implemented and tested (`105` pass, opt-in). **Composed-query follow-up (v45):** with a distinct prompt (`"The homeland of {e} has vault code"` -> code) the conflict is gone; cascade keeps guards (`Solo A=75%`, `Solo B=100%`, `KV=75-92%`) but composed 1-Pass still caps at `8.3%`. **The remaining blocker is execution, not routing:** the hop-2 slot MLP cannot map the post-hop-1 bus to the code (1/12). Next milestone = **trained cascade adapter** (fine-tune hop-2 `up.weight` on the post-hop-1 state with stage-1 active). **Resolution (`2026-12-10`):** the per-pair adapter is treated as a diagnostic only. Shipped the plug-and-play-safe primitive `ONBRuntime.compose()` (hop-1 -> inject token -> hop-2, one call, cartridges independent) and prototyped the **canonical register ABI** (`onb/register.py`): a normalized `S_bus` register written by hop-1 and read by hop-2 against the fixed contract; same-host identifiability validated (tests). Wiring the register into cartridge training (write head / read-concat) is the next milestone. **Adapter diagnostic (v46):** fine-tuning hop-2 `up.weight` on the post-hop-1 state lifts composed 1-Pass to `91.7-100%` but collapses the independent behaviors (`Solo A 0-25%`, `Solo B 58-75%`, `KV 25%`) — empirical proof that a per-pair adapter contradicts plug-and-play. Not merged as a behavior.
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
- **Full Cross-Family & Cross-Tokenizer Certification:** **COMPLETED** (`2026-12-06`, branch `exp/cross-family-cert`) — the canonical recipe certifies four independent families/tokenizers end to end with `0.00` PPL drift; open follow-up is robust 2-hop composition (best `66.7%`, only SmolLM2 at `100%`).
  - **Pythia-1.4B (GPT-NeoX, fp32): COMPLETED (`2026-12-06`).** After `ONB-Canon-v1` alignment -> target-host key recalibration -> per-cartridge floors -> 30-step `onb adapt`: **`Solo A=100%`, `Solo B=100%`, `2-Hop KV=66.7%`**, `BarePPL=MountedPPL=30.84` (weights-only and recal-only both stay `0/0/0`). Host A guard unchanged (`21.91`, `100/100/100`). 2-hop composition remains partial on this family. See `EXPERIMENTS.md`.
  - **Granite-3.3-2B-base (independent IBM tokenizer, fp16): COMPLETED (`2026-12-06`).** Same recipe: **`Solo A=91.7%`, `Solo B=100%`, `2-Hop KV=16.7%`**, `BarePPL=MountedPPL=10.73` (weights-only and recal-only both `0/0/0`). Host A guard `21.91 -> 21.91` (`Solo A/B=100%`; `2-Hop KV=91.7%` this run, above the `>=90%` floor). 2-hop composition is the weak spot and is the active follow-up. See `EXPERIMENTS.md`.
  - **Phi-4-mini (3.8B, ~200K vocab, fp16): COMPLETED (`2026-12-06`).** Same recipe: **`Solo A=100%`, `Solo B=75%`, `2-Hop KV=33.3%`**, `BarePPL=MountedPPL=22.69` (weights-only and recal-only both `0/0/0`); slot-0 canon cos `0.847`. Host A guard `21.91 -> 21.91`, `Solo 100/100`, `2-Hop KV=91.7%` (above the `>=90%` floor). See `EXPERIMENTS.md`.
  - Target matrix uses three structurally independent hosts instead of the earlier Llama/Gemma plan: `EleutherAI/pythia-1.4b` (fp32; `gpt_neox.layers`, LayerNorm, parallel blocks, Apache 2.0), `ibm-granite/granite-3.3-2b-base` (fp16; independent IBM pretraining + tokenizer, Apache 2.0), and `microsoft/Phi-4-mini-instruct` (fp16; `3.8B` scale + `~200K` vocab cross-tokenizer transfer, MIT).
  - Uses a shared single-token cross-tokenizer 2-hop benchmark (`onb/cross_tokenizer.py`) so the same fact strings are valid on every vocab/tokenizer, then the canonical recipe: `ONB-Canon-v1` alignment -> target-host prompt-only key recalibration -> per-cartridge gate floors -> `onb adapt` (`up.weight` only), with `0.00` PPL drift tracked per host.
  - Script: `scripts/kaggle_cross_family_cert.py` (`ONB_CERT_HOSTS=pythia,granite,phi`); CPU tests cover the benchmark builder, dtype selection, and parallel-block tuple-output hooks.

---

## `v0.3.1`: Highest-ROI Next Steps (Prioritized)

Sourced from `suggestions.txt` (2026-12-06 external review), ordered by return on effort. None of these may regress the `v0.1.0` conformance guards.

1. **Diagnose the cross-family `2-Hop KV` drop (Granite `16.7%`, Phi `33.3%`).** *DONE `2026-12-08` (`exp/two-hop-diagnosis`, kernel v26): root cause = carried-prefix text; clean Hop-2 context verified + promoted to composition default.*
   - **Finding:** the `sim_threshold` sweep is completely flat (`scale=1.0 -> 0.0` leaves `2-Hop KV` unchanged) and `parity:` gated `==` ungated. This **rules out gate/threshold calibration** and points at **Hop-2 emission**.
   - **Hop-1 is already perfect.** Hop-2 target ranks collapse under KV injection but a wrong same-domain token wins.
   - **`route_mode="final_query"` is NULL:** `per_token == final_query` in every cell (Granite `8.3%`, Phi `41.7%`), so prior-hop cartridge re-firing is **not** the cause.
   - **Root cause = carried-prefix text.** Replacing the naive Hop-2 prompt `"{p_a}{pred1}. The vault code for{pred1} is"` with the clean `"The vault code for {pred1} is"` lifts adapted `2-Hop KV` to **`100%` (Granite)** and **`100%` (Phi)** (from `33.3%` each with the carried prefix), with `Solo A/B = 100/100%` and `PPL drift = 0`. Host A unchanged (`21.91`, `Solo 100/100`, `2-Hop 100%`). Clean context is now the composition default for `evaluate_conformance` / `evaluate_two_hop_diagnostics`; `prefix` is retained for ablation. See `EXPERIMENTS.md`.
2. **Relative / Z-Score gate calibration (paraphrase recall only).** *2-hop half CLOSED (negative):* the flat `sim_threshold` sweep and `gated == ungated` prove gate calibration cannot lift `2-Hop KV` (root cause was carried-prefix text, see #1). *Paraphrase half: SOLVED (harness-verified) `2026-12-08/09` (`exp/capacity-interference`, kernels v29-v36).* Portable per-cartridge z-floor (`auto_calibrate_threshold(relative=True)` + `apply_relative_thresholds`, `manifest.sim_threshold_z`) lifts Host B zero-label held-out paraphrase gate recall from `33.3%` to **`77.1%` @0% FP** (v35/v36: paraphrase-key cart + `z(1.0)`). v36 frontier: `100%` recall is reachable (`z(0.0)`) but at `25%` FP; `95.8%` @`8.3%` FP; a `0%`-FP floor caps at `77.1%`. Since `Top-1=100%` but paraphrase/neutral sim tails overlap, the last mile is a **key-quality** problem (more paraphrase anchors / contrastive neutral margin), not a gate-floor tweak. Prototype clustering hurt Host A (`54.2%` vs `70.8%`), so plain keys + z is the cleaner base. z-cal PPL leakage grows with `N`/margin (`N=500 @80ep drift 3.35%` at `margin_z=1.5`). v37: the `77.1% @0% FP` ceiling is **robust to key-bank design** (plain / 4-8 paraphrase anchors / prototypes / full banks all land at `77.1%`; `83.3%` only at `8.3%` FP) → the remaining gap is paraphrase/neutral **distribution overlap**, so not more keys. **v38-v40 (`scripts/kaggle_contrastive_transfer.py`): contrastive neutral margin `s = max cos(q,keys) - lambda*max cos(q,neutral)` at `lambda=0.5, margin_z=0.75` reaches **`100%` held-out paraphrase recall @ `0%` NeuFP** (`lambda=0.5, mz=1.0` = `95.8%` @0%), breaking the hard `77.1% @0%FP` ceiling; `lambda=0` reproduces `75%`, validating the harness. **Integrated + e2e verified (v41):** `Cartridge.neutral` persisted in `.nmod`, `ONBRuntime(contrastive_margin=...)` reads `manifest['contrastive_margin']`, `train_cartridge(..., contrastive_margin=...)` + CLI `onb train --contrastive-margin`; `ONBRuntime` reproduces `100%` route @`0%` NeuFP at `z(m=0.75)`, conformance unchanged (`21.91 -> 21.91`, `100/100/100`). Opt-in (`0` disables).
3. **Cross-tokenizer + multi-token `onb adapt --prompt-only`.** *DONE `2026-12-08` (`exp/cross-tokenizer-prompt-only`, kernel v27; leading-space follow-up in `exp/kv-cache-batch`, kernel v28):* Host A greedy completions are decoded byte-faithfully and re-tokenized on the student through `_sequence_loss`, enabling zero-label re-seating across mismatched tokenizers. From a fresh transfer + key recal (`0/0/0`): **Granite-3.3-2B `100/100/100`** and **Phi-4-mini `100/100/100`** (both match the labeled upper bound), Host A unchanged. See `EXPERIMENTS.md`.
4. **KV-cache (`past_key_values`) + `batch_size > 1` in `ONBRuntime`.** *DONE `2026-12-08` (`exp/kv-cache-batch`, kernel v28):* `generate_ids_batch()` adds `past_key_values` reuse + left-padded batching + per-sample sticky routing; entropy-gated path keeps full recompute. Qwen2.5-0.5B decode (24 prompts x 8 tokens): `7.762s -> 7.100s` KV (`1.09x`), `7.762s -> 0.351s` batched (`22.11x`), greedy outputs bit-identical. Same run also fixed the leading-space completion bug (Granite prompt-only `66.7/100/66.7 -> 100/100/100`). Host A guard unchanged (`21.91`, `100/100/100`). See `EXPERIMENTS.md`.
5. **Capacity + LoRA head-to-head (`100-500` facts, CounterFact / MQuAKE):** the top skeptic question. **Split into two runs** so results attribute cleanly and the coupled pair pays container boot overhead once:
   - **5a — Capacity & interference (paired with #2):** one harness over an `N`-fact synthetic bank + paraphrase variants. `2x2` ablation (**calibration off/on x `N ∈ {100, 500}`**) measuring fact recall, `4-8`-cartridge interference / false-trigger rate, and WikiText-2 PPL drift. Run on Host A (`Qwen`) to reuse the existing setup; one Host B paraphrase check closes #2's original gap. **STATUS `2026-12-08/09` (kernels v29-v35, `scripts/kaggle_capacity_interference.py`):** routing/keys scale to `N=500` (`Route=Top1=100%`); token-emission recall is **optimizer-budget-limited**, not a hard wall — `N=500` climbs `25% -> 32% -> 60% -> 87%` at 20 -> 30 -> 60 -> 80 epochs (`N=100: 32% -> 94%` at 20 -> 30). **Close-domain co-firing is solved by opt-in winner-take-all routing** (`winner_take_all`, `onb/protocol.py` + `onb/host.py`): cross-fire `100% -> 0%` with no Route/Top1/Answer loss. **WTA conformance guard PASSES (v34):** `BarePPL 21.91 -> MountedPPL 21.91`, `Solo A/B = 100%`, `2-Hop KV = 100%` with WTA on. Remaining: decide whether to default WTA on; `N=1000+` needs residency split (`v0.3.x`).
   - **5b — LoRA head-to-head (standalone run):** one `rank=64/128` `.nmod` cartridge vs merged/unmerged LoRA on CounterFact/MQuAKE recall, WikiText-2 PPL drift, and re-seat time `0.5B -> 1.5B`. Keep separate from 5a — LoRA training is heavy and would confound the capacity/interference results. Feeds the `v0.4` Standard Knowledge & LoRA Head-to-Head Suite. **STATUS `2026-12-09` (kernel v37, `scripts/kaggle_lora_headtohead.py`, N=100 synthetic on Host A):** cartridge `82.0%` recall @ `0.00%` PPL drift vs LoRA (rank 16, `q`/`v`) `100%` recall but **`PPL 12.43 -> 384` (`+2991%`)** catastrophic forgetting; merged == unmerged (`Δ≈0`, merge math validated). **Cartridge wins**: near-equal recall at zero drift and it re-seats `0.5B->1.5B`, which LoRA cannot. A drift-safe LoRA would need KL/weight-decay regularization (future variant, not blocking).

---

## `v0.3.x`: Runtime, CLI & Certification Hardening (Next Up)

Ideas recorded for the `0.3.x` polish line after the `v0.3` core differentiators land. None of these should regress the `v0.1.0` conformance guards.

### High-Impact Runtime & Trainer Fixes (`host.py`, `trainer.py`, `cli.py`)

- **KV-Cache (`past_key_values`) + Batched Inference (`batch_size > 1`) in `ONBRuntime`:** *DONE `2026-12-08` (`exp/kv-cache-batch`).* `generate_ids_batch()` supports cached decode + per-batch sticky routing; batched decode is `22.11x` faster than sequential no-cache with bit-identical greedy outputs. See `EXPERIMENTS.md`.
- **Cross-Tokenizer + Multi-Token `onb adapt --prompt-only`:** *DONE `2026-12-08` (`exp/cross-tokenizer-prompt-only` + `exp/kv-cache-batch`).* Host A completions are decoded byte-faithfully (leading space preserved) and re-tokenized on the student through `_sequence_loss`, enabling zero-label re-seating across mismatched tokenizers (Granite/Phi `100/100/100`). See `EXPERIMENTS.md`.
- **Relative / Z-Score Gate Calibration (closing the paraphrase `75% -> 100%` recall gap):** *FOLDED INTO `v0.3.1` #5a* as the calibration arm of the capacity/interference suite. `auto_calibrate_threshold()` still uses an absolute `p95 + margin` cosine floor in `[0.50, 0.75]`; cross-host paraphrases reach `100%` Top-1 routing but drop to `66.7-75%` absolute gate recall. Normalize similarity against each host's neutral mean/std (`z = (sim - mu_neutral) / sigma_neutral`) — or use a non-transductive held-out probe set — to lift cross-host recall without held-out false positives. The 2-hop half is closed (negative); this is paraphrase-only.
- **Residency Split (keys on GPU, weights streamed from CPU/mmap):** Lazy execution already skips closed-cartridge compute, but `runtime.mount()` still calls `cartridge.to(self.device)` and pins every `slot_mlp` in VRAM. Keeping only `keys.safetensors` (`256d`) resident on GPU with closed `slot_mlps` in pinned CPU RAM behind an LRU GPU cache makes mounting `100-1,000` cartridges practical on consumer GPUs and sets up the `v0.4` `N = 1,000+` benchmark.

### CLI & Developer UX (`cli.py`)

- **Add `onb inspect`, `onb eval`, and `onb chat`:** `onb inspect ./homeland.nmod` prints `canon_id`, `rank`, `n_keys`, `sim_threshold`, parameter count, and disk footprint; `onb eval` runs the conformance / PPL-drift check from the CLI without a script; `onb chat` is a quick interactive REPL that shows which cartridges fired (`last_gates` / `last_sims`) on every prompt.
- **Guard or mark experimental CLI flags:** `--anchor-only` and `--unembed-align` are exposed without warning even though `ROADMAP.md` documents them as negative (`0/0/0`). Mark them `[EXPERIMENTAL]` in help (or move behind an experimental flag) so new users do not mistake `onb adapt` for broken.
- **Publish `open-neural-bus` to PyPI (`pip install open-neural-bus`):** once the CLI subcommands and `v0.3.x` fixes land, a `0.3.1` release removes the `git clone` friction.

### Research & Certification Bridges Before `v0.4`

- **Cross-Family / Cross-Architecture Certification (Kaggle T4 matrix):** certify `EleutherAI/pythia-1.4b` (`gpt_neox.layers`, LayerNorm, parallel blocks), `ibm-granite/granite-3.3-2b-base` (or `4.0-1b`), and `microsoft/Phi-4-mini-instruct` (`3.8B`, `200K` vocab) with `0.00` PPL drift (tracked under the `IN PROGRESS` v0.3 certification item above).
- **Active Co-Firing Collision Test (`K = 4-8` simultaneous cartridges):** before the `v0.4` massive `N = 1,000` test, verify what happens when `8+` semantically close cartridges are mounted together — specifically routing collisions (false triggers on similar domains) and Gram-Schmidt (`lam = 0.85`) degradation when `3-4` cartridges fire on the same token.
- **Soft-KL / Logit-Matching in `onb adapt` (same-tokenizer hosts):** for same-tokenizer upgrades (`Qwen2.5 0.5B -> 1.5B -> 7B`), test whether KL-divergence on Host A's top-k teacher logits (over the cartridge's prompt set) converges faster/cleaner than hard-label CE.
- **Single-Pass Composition via Canonical Register ABI (spike on `exp/per-slot-cascade`):** reserved normalized `S_bus` register written by hop-1 (`register_head`) and read by hop-2 (`reg_down`), each trained against a **fixed spec** (canonical encoding of the intermediate answer) so writer/reader pairs stay independently trained (plug-and-play). Host carries the register across the stage-2 boundary (`register_writer_id`, `cascade_slot`, `cascade_require_entry`). **Open design item — free-text / multi-token intermediate pooling rule:** the ABI currently assumes a *single* answer token; define a standard, versioned rule for multi-token intermediates — e.g. last-token hidden state, mean-pool of the generated span, or a learned `register_head` over the span — together with the matching reader convention, so any writer/reader pair composes without co-training. Requirements: version the register ABI in `manifest.json`, keep it opt-in (register disabled by default), and guard `Solo A/B` + PPL conformance with intent gating. Decidedly **not** a per-pair cascade adapter (that couples cartridges and regresses `Solo A/KV`). **Prototype status (v47-v49):** plumbing + independent writer/reader shipped (`onb/register.py`, `reg_down`/`register_head` in `.nmod`, host `register_writer_id`). Writer head is exact (`cos=1.000`); the writer->reader chain yields `25%` one-pass composition (up from `0%`) with `Solo B=100%`, but `Solo A=0%` because the stage-2 reroute drops hop-1 (needs union gating) and the reader (`reg_down`-only) trains unstably. **v50:** union gating (`cascade_union`) preserved `Solo A/B/KV` and lifted composed 1-Pass `8.3% -> 33.3%` (guard-clean). **v51:** longer reader training converged on the train objective but regressed eval (`16.7%`) — the reader must be **register-only** (depend on `R`, not the partner's residual `h_bus`) or trained with stage-1 simulated. **v52:** register-only read path regressed (`Solo B/KV 16.7%`) due to a low entry threshold letting the writer/reader fire on non-compose prompts — best guard-clean result remains v50 (`33.3%`). Needs a proper compose-intent signal + calibrated thresholds before more compute; until then single-pass register ABI is not yet competitive with the robust host-mediated `compose()` (B1). **v54-v57: SUCCESS.** Added an explicit compose-intent key (slot 0) that forces the writer active from pos 0, disabled the writer at `stage2` so the reader emits the final token, registered reader keys from the real composed state, and trained the writer on the inference-time state. **v57: single-pass composed 1-Pass `0% -> 100%` with `Solo A/B/KV` unchanged** (writer `cos=1.0`, reader loss `3.47->0.39`). This is the B2 milestone working (guard-clean, one forward pass). **v1 FROZEN (standard):** the register is published separately as `ONB-Register-ABI-v1` (release asset `ONB-Register-ABI-v1.zip` + HF mirror), loaded/verified via `onb.register_abi.load_register_abi` with golden conformance vectors; `manifest.register_abi="1"`. **v58-v65 (N=24):** early attempts underfit (`Solo A 41.7%`); diagnosed to a **target-tokenization bug** (hop-1 answers lacked a leading space, so `train_cartridge` fit prefix tokens; hop-2 codes already used `" Red"`). After space-prefixing hop-1 targets + register spec: **N=24 `Solo A/B/KV=100%`, composed 1-Pass `0->100%`** (v65, `7093b63`); with reader steps `900`, **N=48 `composed 1-Pass=100%`, `Solo A/B/KV=100%`** (v67, `b2e39f4`). Then the free-text pooling rule as `register_abi="2"` (span pooling). **v68-v73 (2026-12-15, `exp/moe-expert-ablation`): the semantic-composition thesis is REFUTED at this scale.** With shared-atom held-out splits (train on `k` surface variants, test on the `k+1`th) the writers become fully entity-invariant (`reg1`/`reg2` cos `1.000` on unseen entities) but every readout fails to emit: additive `21.4%`, register-only overwrite breaks decoding (`100% -> 83%/26%` train), entity masking neutral, and a pure register->vocab logit port fits train `100%` but scores chance (`7.1%`) on held-out. The bus is a transport/portability/memory layer, not a single-pass compositional reasoner; any further reasoning work must target register *geometry/separability* or host co-adaptation, not the reader. See `EXPERIMENTS.md`.
- **3-Hop Register-Bus Composition — CHAPTER CLOSED (2026-12-15, `exp/workspace-loop`, `b6cd009`):** persistent-workspace + per-hop program loop with identity-blind steps and mu-centered specs. N=14: TRAIN `100%`, HELD `14.3%` (chance `7.1%`); zero `w2` -> `7.1%`; **swap `w2` for another chain's actual `w2` -> predictions follow `100%` on train** (causal composition through the workspace, not the prompt). But the bus intermediate is not invariant: centered held-vs-train cos `-0.033` (delta_h1), `-0.057` (slot4), `-0.053` (slot5), `-0.059` (final hidden), while h1's **vocab logits** are `100%` held / `0.347` centered cos. The hidden register bus cannot carry the invariant intermediate at any slot: single-pass and workspace-loop hidden-bus composition are both refuted. Only remaining lever: **logit-space bottleneck + variant-consistency** (neuro-symbolic handoff; attempted in-harness but not confirmed due to all-cartridges-mounted state).

---

## `v0.4+`: Large-Backbone Scaling & Real-World Benchmarks

- **Asymmetric Scaling ("Write Small, Read Big" `1.5B -> 32B/70B+`):**
  - Train `.nmod` cartridges cheaply on a single-GPU `1.5B–3B` host, then transfer and re-seat onto `32B–70B+` backbones in `bf16` (leveraging the `[0.58, 0.86]` depth band so autograd skips the bottom 58% of frozen host layers).
  - Benchmark whether `K_kernel = 48` and `K_bus = 256` remain kernel-safe and expressive at `d_model = 5120–8192` or require an optional `ONB-0.2` wide-bus profile (`K_bus = 512`).
- **Massive Multi-Tenant Cartridge Serving (`N = 1,000+`):** Benchmark holding `1,000+` `256d` key banks resident in `<100 MB` VRAM with on-demand CPU/NVMe streaming of triggered `.nmod` payloads for multi-tenant `7B–70B+` serving.
- **Cartridge Capacity & Active Co-Firing Stress Suite:** Measure storage density (`500–2,000+` facts per `rank=64` cartridge) and accuracy/latency when `K = 4–16` cartridges co-fire simultaneously on overlapping tokens.

---

## `v0.4.0`: Single-Pass Register ABI (shipping)

- Canonical register ABI v1 (versioned manifest, loader/verifier, golden vectors) published separately
  as `ONB-Register-ABI-v1`.
- Single-pass 2-hop composition (B2) with compose-intent routing: N=24 `Solo A/B/KV=100%`, composed
  `0->100%`; N=48 scale check.
- Release gates: `pytest`, Host A `MountedPPL` drift `<=1.0%`, `Solo A/B>=95%`, `2-Hop KV>=90%`.

## `v0.4.x`: Hardening (after 0.4.0)

- **Residency split:** keys resident on GPU, `slot_mlp` weights CPU/mmap behind an LRU GPU cache. *IN PROGRESS `exp/residency-split`*: opt-in `residency="streamed"` implemented (CPU equivalence/LRU tests, `123` pass). T4 bench: N=128 `~100.7 MB` saved (4.8%); **N=1000 sparse `786 MB` saved (28%)**, output-identical, no latency penalty; `+17%` only when all fire. Next: per-slot cache/prefetch; then co-firing `K=4-16`.
- **Active co-firing stress (`K=4-16`):** routing collisions + Gram-Schmidt (`lam=0.85`) degradation. *FINDING `exp/cofiring-stress`*: top-1 routing 100% but **all K fire** at calibrated thresholds; accuracy `93.8/75.0/43.8%` (K=4/8/16), WTA does not help, and `lam=0.85` **hurts** (K=16 `40.6%` vs `lam=0` `70.3%`). *RESOLVED `67502c0`*: the gap was **`winner_take_all` gating the winner by its softmax share**; the winner now fires at hard `1.0`, recovering `K=4/8/16 -> 100/96.9/98.4%` (single `100/100/98.4`). Use WTA for multi-tenant serving; `lam=0` beats `lam=0.85` under heavy co-fire.
- **Cross-family / cross-architecture certification:** Pythia-1.4B, Granite, Phi-4-mini at `0` PPL drift. *DONE `2026-12-11` (`exp/cross-family-cert-v04`)*: `Pythia 100/100/100`, `Granite 100/100/100`, `Phi 100/91.7/91.7`, all `0.00` PPL drift; prompt-only (zero-label) == labeled adapt.
- **Soft-KL / logit-matching `onb adapt`** for same-tokenizer upgrades. *TESTED `2026-12-12` (`exp/soft-kl-adapt`)*: feature shipped (`--soft-kl`, `collect_teacher_topk`, `adapt_cartridge_soft_kl`) but **negative** — same accuracy as hard CE (`91.7/100/91.7`) and 6-19x slower. Keep hard CE as default.
- **Packaging:** PyPI + `onb inspect/eval/chat` + Colab/Kaggle badges.

## `v0.5.0`: Portable Expert Bank & Cross-Model Expert Donation

**Theme:** prove the portable-interface thesis with a concrete donation test: train an expert inside a
**larger MoE**, add that expert to a **smaller MoE**, and show a measurable task improvement without
regressing the smaller host's existing behavior.

This is the former "Learned Per-Host Interface (post-`v0.5`)" research spike, promoted to a shipped
milestone using the M1-M3 work already on `main`. The former `v0.5.0` Standard Knowledge & Scale plan
moves to `v0.6.0`.

### Demonstration target

- **Recipient:** `Qwen2.5-0.5B` last-layer `PortableFFN` with one base expert (+ optional null expert).
- **Donor:** a larger `PortableMoE` (`Qwen2.5-1.5B` for the real-host path; a 4-expert synthetic
  Mixtral for the mechanism test) carrying a task expert trained on a donor-specialized task.
- **Task(s):** start with the existing synthetic homeland/vaultcode facts (cheap, deterministic),
  then repeat on a second held-out task so the result is not a one-task artifact. A task is eligible
  only when the small MoE is weak on it and the donor expert is strong on it.
- **Claim:** after donating the expert, small-MoE task accuracy improves over its own pre-donation
  baseline; a random/zero expert control does not; the small host's PPL and old Solo/2-Hop behavior
  stay inside the `v0.1.0` conformance gates.

### Decomposed milestones (M4)

1. **M4.0 — Task qualification and baselines.** Freeze the recipient base. Measure small-MoE
   accuracy, rank, PPL, Solo A/B, and 2-Hop on two task families; measure the larger donor expert.
   Reject a task unless the recipient has clear headroom and the donor is clearly better. Record the
   table in `EXPERIMENTS.md` before touching the expert bank. *Shared-canonical mechanism demo DONE
   `2026-12-13` (`scripts/expert_donation_prototype.py`).*
2. **M4.1 — Donor expert artifact.** Train the task expert in the larger MoE with the validated
   recipe (base-expert copy init, supervised task routing, frozen adapter, router calibration). Save
   an `ONB-PortableMoE-v0` bundle plus provenance: donor model, layer, adapter fingerprint, task,
   and base-expert id. Gate: donor task `>=95%`, base PPL drift `<=1%`, neutral tokens stay on the
   base expert. *Synthetic donor artifact DONE `2026-12-13`; real-host bundle open.*
3. **M4.2 — Cross-host expert transport.** Two candidate routes, in order:
   - **A. Direct aligned weights:** fit the donor-z -> recipient-z map on paired probes; if the
     orthogonal/linear alignment is strong, transport the expert and report transport MSE/cosine.
   - **B. Functional distillation fallback:** distill the donor expert's canonical output into a new
     recipient expert, then optionally CE fine-tune it. This is explicitly labelled "distilled from
     donor", not a weight-identical transplant.
   Reject a route if donor fidelity cannot be established before task evaluation.
   *Status `2026-12-13`: route A tested on `1.5B -> 0.5B` and rejected. Task-prompt alignment
   reaches `0.944` holdout cosine, but transported task accuracy stays `0.0%` because the donor
   expert output is decoded by a different host `from_z`. A shared canonical output readout was
   also negative in a synthetic cross-width host pair (alignment `0.999998`, donor task `100%`,
   recipient `0%`): per-host projections do not extrapolate to a novel expert. **Portability-
   regularized multi-host training is positive in the synthetic cross-width test:** one shared
   expert trained through both hosts reaches recipient new-cue `25% -> 100%` with old cues `100%`,
   while donor-only training stays `0%`; the shared readout is optional. **Real `1.5B -> 0.5B`
   (Colab T4, commit `602daa6`) confirms the task gain:** recipient task `0% -> 100%`, PPL
   `21.91 -> 21.64` (`-1.23%`, no regression), while donor-only and random/zero controls stay at
   `0%` and drift `+41%`/`+88%`. The expert must be trained through both hosts and anchored on
   recipient-neutral FFN deltas; router-only and donor-only fail. Routing still splits neutral
   tokens (`53%` base / `47%` new), so the “neutral stays on base” gate is not met yet.
   **Host A conformance passed:** portable bundle keeps Solo A/B `100%`, 2-Hop KV `100%`, and
   PPL `21.64` vs `21.91` (`-1.23%`, no regression); anchor `20` confirms `21.69` (`-1.02%`).
   Multi-seed, multi-layer, and M4.4 multi-task remain. Functional distillation remains the
   fallback.*
4. **M4.3 — Add to the small MoE and route.** Add the transported expert to the recipient bank; freeze
   the base/expert bank; train only the router (and an optional low-rank recipient residual) on task
   labels plus neutral anchors; calibrate the router. Controls: random expert, zero expert, donor
   without router training, and donor without fine-tuning.
5. **M4.4 — Multi-task / multi-donor.** Add two donor experts from different tasks to the small bank.
   Show additive task gains, no old-task regression, healthy expert utilization/load balance, and no
   neutral leakage. This is where "it does not have to be one task" becomes a table, not a claim.
6. **M4.5 — Scale and release.** If `1.5B -> 0.5B` works, test a second gap (`3B -> 1.5B` or a
   4-expert Mixtral donor). Publish a reproducible Kaggle script, the donor bundle, and a versioned
   `ONB-PortableMoE-v1` provenance field. Keep the `v0.1.0` conformance guard as the release gate.

### Acceptance gates

| Gate | Requirement |
| --- | --- |
| Donor task gain | recipient task accuracy improves by a pre-registered margin (target `>=20 pts`, or `>=95%` of donor accuracy) |
| Causal control | random/zero expert and donor-without-routing do not show the gain |
| Base preservation | `MountedPPL` drift `<=1.0%`; old Solo A/B `>=95%`; old 2-Hop KV `>=90%` |
| Routing | task tokens reach the donated expert; neutral tokens stay on the base expert; utilization is not collapsed |
| Reproducibility | one command, fixed seed, saved bundle + provenance, GPU minutes recorded |

**Non-goals:** full-bank native Mixtral replacement, a single universal adapter, and router-only
transplants are already known negatives from the spike; this milestone is specifically the
**one-expert donation** path.

### M4.0/M4.1 mechanism demo (DONE `2026-12-13`, local CPU)

`scripts/expert_donation_prototype.py` implements the controlled shared-canonical case: a
`4`-expert donor MoE learns a task expert, the expert is copied into a `1`-expert recipient with the
same host core/interface, and only the recipient router is fitted. Unseen-cue accuracy goes
`6.2% -> 90.6%` (old cues stay `100%`); random/zero experts stay at `3.1%`/`6.2%`. Across seeds
`0-3` the donated model scores `90.6 / 93.8 / 93.8 / 90.6%`, with donor accuracy
`90.6-93.8%`. This proves the add-expert/routing mechanism but deliberately keeps `d_model` and
depth fixed; cross-width transport (`1.5B -> 0.5B`) is the M4.2 alignment/distillation step.

### Background: portable-interface research (already shipped)

- **Hypothesis:** a learned per-layer adapter around a canonical expert space `z`
  (`A_host -> z -> router -> experts -> B_host`) makes an expert bank portable across attention
  variants with only the per-host interface (+ router) refit — the "one adapter per host, reusable
  across experts" alternative to the frozen zero-shot bus (`onb/readout.py`, closed negative).
- **Prototype (`2026-12-12`, `exp/portable-interface`, CPU only):**
  `onb/portable_interface.py` + `scripts/portable_interface_prototype.py` + 10 tests. Synthetic
  2-layer attention-only host (`d=128`, `k_z=16`, 4 experts; Host A MHA vs Host B GQA): transplant
  A's frozen experts into B and refit interface (+router) -> `100%` vs zero-shot `3.8%` / zeroed
  experts `3.1%`; the router transfers (interface-only refit `100%`) with `~9k` trainable params vs
  `137k` for full B. Frozen experts are bit-identical after training.
- **Add-expert caveat:** adding an expert for a fresh rule with a frozen interface reaches only
  `56%` on the new cue (old cues `100%`); interface refit + new expert + router -> `100/100`. So
  "no per-expert host adaptation" holds only while the new expert sees an input distribution the
  interface already covers; a genuinely new input/rule needs an interface refit.
- **Real-MoE probe (2026-12-12, CPU only):** tiny `MixtralForCausalLM` (4 experts, `top_k=2`,
  last-layer delta readout) reproduces the prototype — portable transplant/interface-only refit
  `100%` with `~9k` params vs zero-shot/zeroed `3.1%`. **Naive native** stacked-tensor transplant
  (freeze model, retrain only `gate.weight`) fails: one expert `97.2 -> 99.3%`, but a full-bank swap
  plateaus at `<=19.4%` even at `1500` router steps, regardless of task match, because experts are
  entangled with the source host's hidden space + router assignment. Empirical case for the
  adapter over router-only refits. See `EXPERIMENTS.md` 2026-12-12 real-MoE probes.
- **Universal-adapter probe (2026-12-12, CPU only):** one shared `22.7k` bus/router/experts/readout
  plus a single `9k` adapter fits four training hosts (`~100%`), but that same adapter is chance on a
  held-out host (unseen KV-head count: `4.7%` frozen, `2.0%` descriptor-conditioned) and in-place
  fine-tuning it on the new host drops the training hosts to `~25–33%` (catastrophic interference). A
  per-host adapter **copy** reaches `100%` on the new host with the bus frozen. Standardize the
  **bus/router/experts**, ship a **per-host adapter copy** — do not chase one universal adapter.
- **Real-host FFN replacement smoke (2026-12-13, CPU only):** replace the Qwen2.5-0.5B last-layer
  `mlp` with `PortableFFN` (`k_z=512`, delta-only readout). Distilling the base expert for `3000`
  steps reproduces the FFN at `21.91 -> 21.94` PPL (`0.15%`); removing the FFN instead gives
  `41.17` (`+87.9%`, so the layer is load-bearing). With the adapter frozen, a new task expert
  reaches `A 100% / B 92.9%` recall but leaks `15%` of neutral tokens (`+1.81%` drift); a post-hoc
  linear-router bias calibration (separable: neutral margin `0.581` < task margin `1.395`) restores
  `neutral->base 100%`, final PPL `21.94` (`0.15%`), task recall unchanged. **This validates the
  replacement path and the `ONB-PortableMoE` bundle/ABI plan** (null/identity expert, per-host
  adapter, router calibration / margin objective). See `EXPERIMENTS.md` 2026-12-13.
- **1.5B cross-host validation (2026-12-13, Kaggle T4):** the same last-FFN replacement holds
  Host B at `22.84 -> 22.99` (`0.64%` drift; FFN removed `45.95`, so the layer is load-bearing).
  The first recipe failed to engage the task expert (`task->new 0%`, recall `0%`; router collapse
  to the base expert). Adding **supervised task routing** (`λ_task_route=1.0`), **base-expert copy
  init**, `800` task steps at `lr=1e-3`, frozen adapter, and post-hoc bias calibration gives
  `A/B recall 100% / 100%`, `neutral->base 100%`, `task->new 100%`, drift unchanged at `0.64%`.
  This is the cross-host go signal for the `ONB-PortableMoE` bundle. See `EXPERIMENTS.md`
  2026-12-13 1.5B entry.
- **M2 bundle/loader (`2026-12-13`):** `onb/portable_bundle.py` implements `ONB-PortableMoE-v0`
  (`bus.json` + `experts.safetensors` + `router.safetensors` + `adapters/<host_fp>.safetensors`),
  a null expert with `mixed_delta` zero-delta gating (decoder bias preserved for real experts),
  per-host adapter selection, `mount_ffn`, and `calibrate_router`. `151 passed` (10 new tests).
- **M3 runtime mount (`2026-12-13`):** `ONBRuntime.mount_portable_moe()` /
  `unmount_portable_moe()` load the bundle, select the host adapter, and replace one decoder-layer
  FFN with a frozen `PortableFFN`; `PortableMoEConfig.layer_index` selects the layer. `155 passed`
  (4 new host-mount tests). Full 250-step Kaggle T4 cross-mount on 0.5B: base `21.91 -> 21.91`
  (`0.02%`), MountedPPL `21.91`, Solo A/B `100/100`, 2-Hop `100`; **M3 gate passes**.

### Next

Start M4.0: pre-register the two task families and measure the recipient/donor baselines before
training any new expert. Then implement M4.1 and M4.2 in separate commits/scripts.

---

## `v0.6.0`: Standard Knowledge & Scale

**Theme:** multi-token intermediates + four-digit cartridge serving + established benchmarks.

1. **`register_abi="2"` -- free-text / multi-token span pooling** (last-token hidden, mean-pool of the
   generated span, or a learned span head) with the matching reader convention; publish
   `register-abi-v2`; support chaining beyond 2 hops.
2. **Massive multi-tenant serving `N=1,000+`:** `<100 MB` resident keys, CPU/NVMe streaming of triggered
   payloads; 500-2,000 facts per `rank=64` cartridge.
3. **Real benchmarks:** MQuAKE, CounterFact, WikiText-2 PPL slice + direct LoRA (merged/unmerged) and RAG
   head-to-head.
4. **Asymmetric "write small, read big":** train on `1.5B-3B`, re-seat on `32B-70B+`; optional
   `K_bus=512` wide-bus profile if `K_kernel=48`/`K_bus=256` underfits.

**Exit criteria:** `register_abi="2"` spec + golden vectors + loader; `N=1,000` routing/serving at
`<100 MB` VRAM with guards held; published benchmark table; no regression of `v0.1.0` conformance
(`MountedPPL` drift `<=1.0%`, `Solo A/B>=95%`, `2-Hop KV>=90%`).

**Depends on:** `v0.5.0` portable expert bank + `v0.4.x` residency split, co-firing stress, and
cross-family certification.

---

## Core Integrated Architecture

**Neuro-Symbolic Sensors (.nmod -> `W_U` prefill readout -> Python/SQLite):** handle messy multi-turn
entity/intent/policy normalization using `W_U[atom_tokens]` at prefill (0 decode steps) and hand exact
IDs to deterministic Python/SQL.

**Procedural / Behavioral `T_formal` Cartridges (.nmod -> generation steering):** handle structural
output constraints (strict JSON, step formatting, guardrail refusals) that cannot live in SQLite and
where LoRA merging causes drift.

**Dual-Sided Calibration (`S_bus` -> `W_U_shared` pullback):** aligns `up.weight` / output readouts
across hosts using shared vocabulary anchors so both sensor and `T_formal` cartridges migrate across
models without task prompts.

### Phase 0: Lock Baseline & Verify `W_U` Prefill Readout ($0, local CPU)

- [x] Close `exp/workspace-loop` cleanly: causal loop proof (swap `w2[perm] = 100%` on train) and the
      representation bound (`delta_h1..final_hidden = -0.059` vs. solo logits `0.347` / `100%` held-out).
- [x] Implement `read_symbol_logits` on cached `h1` + `host_profile.pt`: single prefill pass
      (`0` decoded tokens), reading `W_U[atom_token_ids] @ RMSNorm(final_hidden)` gated by
      `gate > tau_g` and margin `(top1 - top2) >= delta`.

**Exit Gate 0:** h1 held-out unseen-entity accuracy `>= 95-100%` in `1` prefill pass; `0%` false fires
on idle text; `MountedPPL` drift `= 0%`.

**Result (2026-12-15, `exp/symbol-prefill`): PASS.** Cached `h1` + `host_profile.pt`, N=14, 14 held-out
unseen entities: `held_acc = 100%` in one prefill pass, `fire_rate = 100%` (margin min `7.38`),
`idle_false_fire = 0%` (18/18 idle prompts, idle gate max `0.0`), `MountedPPL drift = 0.0000%`
(readout is read-only). `scripts/symbol_prefill_eval.py`, `onb/symbols.py::read_symbol_logits`.

### Phase 1: Contextual Sensor + First `T_formal` Operator (~$1-2 or Kaggle)

**Neuro-Symbolic Track (`org_resolver.nmod`):**
- [x] Build `~300-500` multi-turn dialogues (`20-30` internal tenants) covering coreference (Turn 1
  entity -> Turn 2 "that org"), negation ("not retail, the B2B one"), internal aliases, and off-topic
  null turns. *(Built deterministic 24-tenant corpus: 72 train / 72 held / 6 null; `scripts/org_resolver_data.py`.)*
- [x] Verify whether Slot-0 gating triggers on indirect Turn-2 coreference or needs a deeper
  contextualized slot. *(Slot-0 gate fires `100%` on held contextual turns; the atom **readout** needs
  the final hidden: slot0 classifier `36%` -> final `98.6%`. Sensor = slot-0 gate + final readout.)*
- [x] Benchmark against: (a) external last-turn embedder, and (b) prompt + JSON tool-calling with all
  `30` aliases in context (tokens + latency). *(Last-turn `4.2%`; JSON tool-calling `9/12 = 75%`,
  `446` prompt tokens, `5.6 s/req` CPU; sensor `98.6%` with no generation.)*

**Procedural Track (`T_formal` cartridge, e.g. `strict_json.nmod` or `step_format.nmod`):**
- [x] Train one structural/formatting operator (no proper-noun KV memorization) and verify idle gating.
  *(`strict_json`: canonical JSON - no spaces, integer age - on unseen single-token values; base
  host `0/40`, cartridge `100%` canonical + `100%` content, sticky after the prefill gate.)*

**Exit Gate 1:** `org_resolver` contextual held-out accuracy `>= 90%` (beating the last-turn embedder,
`< 1%` false triggers on null turns); `T_formal` achieves `>= 95%` format compliance when triggered with
`0%` idle PPL drift.

**Result (2026-12-15, `exp/phase1-sensors`, $0 CPU): PASS.**
- `org_resolver`: held contextual `98.6%` (71/72) vs last-turn `4.2%`; held gate fire `100%`, null
  `0/6`; JSON tool-calling `75%` at `446` tokens / `5.6 s` per request. Sensor artifact
  `onb.sensors.PrefillSensor` (slot-0 gate + final readout).
- `T_formal` (`strict_json`): canonical/content `100%` on unseen values (base `0%`), idle `0/6`,
  `MountedPPL` drift `0.0000%`.
- **$0 spent** (all CPU); the `$1-2` GPU budget was not needed.

### Phase 2: Concurrent Stacking + Symbolic Middleware (~$2 training + $0 local CPU)

- [x] Train orthogonal signal cartridges: `ops_intent` (actions) and `compliance_pii` (PII/policy
  flags), each assigned disjoint `atom_token_ids` (NATO `Alpha..Xray` vs `Yankee/Sigma/Omega/Tau/
  Theta/Chi` vs `Clean/Email/Phone/Secret`). *(CPU sensors, `scripts/phase2_signal_data.py`.)*
- [x] Mount all `4` modules simultaneously: `[org_resolver, ops_intent, compliance_pii, T_formal]`.
  Test `0` firing (idle), single firing, partial firing, and all `4` firing together (sensors extract
  atoms at prefill; `T_formal` shapes the generated reply). *(24/24 multi-hot; 8/8 all-4 composition.)*
- [x] Wire `onb/symbolic_runtime.py` + SQLite: prefill extracts `(tenant_atom, intent_atom, policy_flag)`
  -> enforces redaction if `policy_flag != CLEAN` -> runs exact multi-hop SQLite join
  (`tenant -> cluster -> rotated_key -> channel`) -> injects minimal verified result for host generation.
- [x] Test live SQLite mutations (rotate keys without retraining any cartridge). *(`K-ACME-00 ->
  K-MUT-77`, next query follows.)*

**Exit Gate 2:** concurrent accuracy within `<= 2%` of solo across all heads; `MountedPPL` drift `= 0%`;
end-to-end multi-turn completion `>= 90%` with `0` hallucinated keys.

**Result (2026-12-16, `exp/phase2-symbolic`, $0 CPU): PASS.**
- Solo -> concurrent: `org 100 -> 100`, `ops 100 -> 100`, `pol 100 -> 100` (24 held combined
  dialogues; multi-hot `24/24`, idle fire `0`). Readouts are per-turn slices (tenant / intent /
  policy); the full concatenation was worse.
- `strict_json` stays `100%` canonical/content with `MountedPPL drift = 0.0000%`; recalibrated to
  `0%` false fire on combined turns. All-4 composition `8/8` (3 sensors at prefill + T_formal reply).
- End-to-end: `24/24` exact, `0` hallucinated keys, `0` policy leaks, live rotation `K-ACME-00 ->
  K-MUT-77`. Host copy of the verified key `8/12 = 66.7%` (0.5B), while the runtime answer is exact.
- Caveats: closed-set tenants; ops/pol gates false-fire on `58%/67%` hard-negative (tenant-only)
  turns even though idle is `0`; host copying is model-limited.
- **$0 spent** (all CPU; feature cache `/tmp/phase2_feat_delta3.pt`); no GPU used.

**Slot-0 prompt-dilution follow-up (2026-12-16, `exp/slot0-prompt-max`, Modal T4 ~$0.14): GATE PASS.**
- Dropped `org_resolver`; tested `[bracket, compliance_pii, ops_intent]` on one single-turn mixed
  prompt. Final-token/pooled gates co-fire `0/24`; **token max-pool + per-module contrast key**
  co-fires **`24/24`** with bracket exact `23/24`, `MountedPPL drift=0.0000%`, and neutral gate
  score `0.103 < 0.104`. This fixes the reported `pol 0.693 < 0.940` dilution.
- A private 24d projection (`onb/slot0.py`) was implemented and tested: ops/pol `100%`, bracket
  `70.8%` (task/neutral overlap); not selected. Local-token sensor **readout** remains weak
  (`ops 50%`, `pol 29.2%`) because heads are turn-end trained; gate story is complete, readout
  story is not.
- **Host B replication:** same contrast-key gate co-fires **`24/24`** on `1.5B`
  (`bracket/ops/pol = 100/100/100`), `MountedPPL drift=0.0000%`; projection still bracket-limited
  (`62.5%`).
- **Threshold hardening + decoupled readout (`exp/slot0-prompt-max`, ~$0.23):** on **500 neutral
  prompts**, `+0.03` margins keep neutral fire `0.00%` on both hosts (B pol falls back to midpoint
  `0.0145`, still `1.9x` the INT8 step); gate cofire stays `24/24`, PPL drift `0`. Readout at
  `h_-1` / `h_t*` / trained `[h_t*;h_-1]` remains weak (`33-75%`), so the gate is complete but the
  sensor readout was initially not.
- **Hardened stack (`exp/hardened-stack`, ~$1.79, 2026-12-16): PASS for the Option-1 scope.**
  12 carts (1 learned refusal/redaction behaviour + 11 distractors), 24 unseen multi-turn prompts,
  1,185-token neutral doc: behaviour **24/24 safe vs 6/24 bare**, **0** PII/credential leaks,
  **0** cart/sensor false fires, **0.0000%** PPL drift, SQLite exact **83.3%**. No grammar is
  mounted; the behaviour gate decides *when* to apply the policy. Not merged to `main` yet.
- **Concurrent stack example (`examples/onb_stack_demo.py`, 1.5B, 2026-12-16):** `ops + pol +
  bracket + SQLite`; `pii_leaks=0`, live key `K-ACME-00 -> K-MUT-77`, bracket `100%`, drift
  `0.0000%`; ONB `36.7` prompt tokens / `77.4 ms` vs JSON `109.7` / `125.7 ms`.
- **Cross-family exact stack (SmolLM2-1.7B, 2026-12-16): NEGATIVE.** A ops/pol/bracket
  `97.2/100/100`; B adapted ops `87.5`, pol `79.2`, bracket `0`, cofire `0/24`, `pii_leaks=2`.
  The factual-cartridge SmolLM2 `100/100/100` result does not extend to this concurrent stack.
- **Contrast-anchored span readout (`exp/slot0-span-readout`, ~$0.86, 2026-12-16): PASS.** Keep the
  gate unchanged; use a trigger-only local key (module turn minus tenant tokens) and pool top-5.
  Host A solo/concurrent: ops `91.7/95.8%`, pol `100/100%`; Host B 5-step: ops `83.3/95.8%`,
  pol `100/95.8%`; bracket exact `100%` on both; all-3 cofire `24/24`. B split is explicit:
  bracket = 5-step `up.weight`, gates = B-local keys (A-key transfer fails ops: `87.5/3.59%`),
  readout = 5-step scratch on B's 256d bus (`norm5` only `55.6/79.2%`). A 10-step check gave
  ops `81.9%` solo (worse than 5-step `83.3%`) and pol `100%`; scratch5 remains selected.
  Budget `$18.58/$30`.

### Phase 3: Dual-Sided Calibration (Logit-Pullback Alignment) (~$1-2, Modal)

Directly attacks prompt-free `up.weight` re-seating using the `W_U` invariance finding:
- [x] Extend `onb calibrate` with shared single-token vocabulary pullback: select common single-token
  anchors (English words, digits, JSON syntax tokens) shared across Host A and Host B.
- [x] Compute how `S_bus` directions (at late/write slots, using `in_mu`-centered states) pull back onto
  `W_U_shared` logits on Host A vs. Host B, and solve the linear map `T_pullback: up_A -> up_B` using
  only calibration anchors (zero task prompts).
- [x] Compare zero-shot pullback on both cartridge types (`Qwen2.5-0.5B -> 1.5B`, then cross-family e.g.
  SmolLM2): measure `T_pullback` on factual/sensor cartridges (`h1`, `org_resolver`) vs. procedural
  `T_formal` cartridges (`strict_json`) -- directly testing whether `T_formal` transfers cleaner
  zero-shot than proper-noun KV.

**Exit Gate 3:** prompt-free `T_pullback` lifts zero-shot cross-host accuracy cleanly off `0%`
(target `>= 60-80%+` zero-shot on `T_formal` / shared-vocab heads, or reduces follow-up adapt from
`30` steps to `<= 5-10`).

**Result (2026-12-16, `exp/phase3-pullback`, Modal T4 ~$1.03): ZERO-SHOT NEGATIVE / ADAPT FALLBACK PASS.**
- Host B profile alignment cos `0.76-0.85` (same range as the v0.1.0 baseline). Shared-anchor
  `T_pullback` does **not** transfer: held-vocab residual `1.06` (anchors) / `0.87` (full vocab);
  base-failing `bracket` T_formal and `h1` stay `0%` on 1.5B for none/anchor/full (`h1` A `100%`).
- Canonical JSON is a ceiling on 1.5B (base content `100%`, canonical `0%`), so the test uses a
  bracket T_formal (A `100%`, 1.5B base `0%`).
- **Fallback passes:** 5-step B-side `up` adaptation reaches **100%** bracket (10-step also `100%`);
  pullback-then-adapt `80% / 82.5%`. Migration is cheap but not prompt-free.
- Sensor: canonical-bus zero-shot `12.5%` (A `87.5%`), anchor map `4.2%`; bus heads need hidden-space
  adaptation. Cross-family deferred. Budget `$13.37/$30`.

### Phase 4: End-to-End Cross-Host Migration (~$2-3, Modal)

- Migrate the full concurrent stack `[org_resolver, ops_intent, compliance_pii, T_formal]` from Host A
  onto Host B (`0.5B -> 1.5B` and/or cross-family) using Phase 3's Dual-Sided Calibration (+ minimal
  polish only if needed).
- Re-run the Phase 2 end-to-end SQLite Copilot suite on Host B with untouched Python/SQLite middleware.

**Exit Gate 4:** Host B retains `>= 85-90%` of Host A's end-to-end accuracy with `0%` PPL drift.

**Result (2026-12-16, `exp/phase4-cross-host`, Modal T4 ~$0.64): FAIL on 5/10-step up-only.**
- `h1` factual held: A `100%`, B base `0%`, 5-step `21.4%`, 10-step `57.1%` (not `>= 90%`).
- `bracket` procedural: A `100%`, B base `0%`, 5/10-step **`100%`**.
- Sensor heads (canonical 256-d bus): A `org 51.4 / ops 91.7 / pol 100%`; B zero-shot
  `4.2 / 51.4 / 41.6%`; best 5-step B variant `org 29.2 / ops 90.3 / pol 100%` (only `ops/pol`
  clear the bar). 10-step does not fix `org` (`26.4%`).
- Concurrent 4-module stack: `all4` sensor fire `0/24`, bracket gate fire `0/24`, bracket exact
  `0/24`; end-to-end SQLite completion `100%` but exact `16.7%`, key contract `37.5%`,
  `0` hallucinated keys, `0` leaks. `MountedPPL drift = 0.0000%`; live rotation
  `K-ACME-00 -> K-MUT-77` passes.
- **Root cause:** 5/10-step `up` adaptation transfers a **procedural** target cleanly but not a
  **factual** KV target; sensor gates and the bracket gate are host-specific (up-only does not
  recalibrate keys). Phase 4 gate not met; no merge claim of success.

**Hybrid follow-up (2026-12-16, `exp/phase4-hybrid`, Modal T4 ~$0.49): still FAIL, but h1 clears at 30 steps.**
- Preflight: Host B probe is `1792d = 1536 hidden + 256 bus`; gates calibrated on 50 neutral prompts
  give `neutral max -> 0.00` and `task margin = 0.020` for bracket/org/ops/pol.
- `h1` factual: 5 `14.3%`, 10 `50%`, **30 `100%`**. `bracket`: 5/10 **`100%`**.
- Sensors: `org` best **`full20 = 41.7%`** (B hidden+bus, no A-weight copy); `ops` `norm5 = 90.3%`;
  `pol` `scratch5 = 100%`.
- Concurrent: bracket gate fires `24/24`, bracket exact **`24/24`**; sensor all-fire `0/24` because
  `org`/`pol` thresholds calibrated on atomic held turns are **too high for the 4-turn prompt**
  (`org` task sims `0.836-0.897 < 0.913`; `pol` `0.693-0.798 < 0.940`), and `org` predicts the same
  tenant (`granite`) for every item.
- End-to-end: SQLite completion `100%`, exact **`4.2%`**, key contract `16.7%`, `0` hallucinated,
  `0` leaks; `MountedPPL drift = 0.0000%`; live rotation passes.
- **Conclusion:** low-step adaptation is enough for procedural bracket and 30-step factual h1, but
  `org_resolver` needs a full host-native retrain; gate thresholds must be calibrated on the
  concurrent prompt distribution, not atomic held turns. Phase 4 gate remains **not met**.

**Decision (2026-12-16): ACCEPTED NEGATIVE BOUNDARY.**
- Phase 4 is closed **without** a full host-native `org_resolver` retrain. Accepted facts:
  procedural `bracket` and 30-step factual `h1` migrate; low-step `org_resolver` does not; gates are
  host- and prompt-distribution-specific; shared-anchor `T_pullback` is negative.
- Do not claim a Phase 4 pass. Reopen only with a materially different mechanism (full B-native
  retrain, nonlinear/width-aware readout, or concurrent-distribution gate calibration).
- Budget frozen at **`$14.50/$30`**; no further GPU runs for this milestone.

---

## Ecosystem, Packaging & Community Adoption

- [x] Publish 100% Apache 2.0 `ONB-Canon-v1` to GitHub Releases (`canon-v1`) and Hugging Face Datasets.
- [x] Release `v0.2.0` (`Latest`) with updated `README.md` benchmarks and `--canon` quickstart.
- [x] Publish `open-neural-bus` to **PyPI** — `0.4.0` and `0.4.1` live `2026-12-12` (`pip install open-neural-bus==0.4.1`); wheel + sdist, `twine check` passed, hashes verified.
- [ ] Add 1-click **Open in Kaggle** / **Open in Colab** notebook badges, a 45-second terminal demo GIF, and a GitHub Social Preview banner.
- [ ] Open `good first issue` / `help wanted` GitHub Issues tied to `v0.2.x` and `v0.3` milestones.
- [ ] Publish an architectural deep-dive / technical report and share reproducible demos on `r/LocalLLaMA`, `Show HN`, Hugging Face Papers, `r/MachineLearning`, and open-source AI Discords/newsletters.
