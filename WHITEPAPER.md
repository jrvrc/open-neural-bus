# Open Neural Bus: An Application Binary Interface for Plug-and-Play Parametric Cartridges on Frozen Attention Motherboards

**Version:** `ONB-0.1.0` Spec / `v0.3.0` Reference Runtime (`ONB-Canon-v1`)  
**Date:** December 4, 2026  
**Code:** [github.com/jrvrc/open-neural-bus](https://github.com/jrvrc/open-neural-bus)  
**Canonical Frame:** [github.com/jrvrc/open-neural-bus/releases/tag/canon-v1](https://github.com/jrvrc/open-neural-bus/releases/tag/canon-v1) | [huggingface.co/datasets/jrvr16f84/ONB-Canon-v1](https://huggingface.co/datasets/jrvr16f84/ONB-Canon-v1)  
**License:** Apache 2.0  

---

## Abstract

Low-Rank Adaptation (LoRA) couples learned skills and parametric knowledge to the exact hidden dimension, layer count, and weight matrices of a single base Transformer. Upgrading the base model invalidates existing adapters, while merging independently trained LoRAs introduces weight interference and perplexity degradation. We present **Open Neural Bus (`ONB`)**, an open Application Binary Interface (ABI) that decouples a frozen Transformer backbone (**"Attention Motherboard"**) from portable, low-rank expert cartridges (**`.nmod`**). Rather than modifying weight matrices in place, `ONB` partitions the residual stream at `6` depth-normalized bus slots into three mutually orthogonal subspaces (`S_kernel ⊥ S_bus ⊥ S_scratch`) and maps activations into a canonical `K_bus = 256`-dimensional semantic frame aligned across model scales and families via Gram-Eigen consensus and Generalized Procrustes Analysis (`ONB-Canon-v1`). At runtime, Slot `0` open-set cosine key routing, simultaneous kernel/radial orthogonality (`spherical_cap`), and confidence-ordered Gram–Schmidt decorrelation enable zero-co-training composition and lazy execution. On `Qwen2.5-0.5B` and `Qwen2.5-1.5B`, independently trained cartridges achieve `100.0%` native 2-hop composition with `0.00` base perplexity drift; when ported across widths (`0.5B -> 1.5B`) via `ONB-Canon-v1`, a 30-step `up.weight`-only re-seating (`98,304` parameters) achieves `91.7%` Solo A, `100.0%` Solo B, and `91.7%` 2-hop composition (`22.84 -> 22.84` PPL), while lazy routing across `N = 32` mounted cartridges cuts forward-pass latency by `76.27%` (`5.68%` overhead vs. bare host, `0.00e+00` max logit difference).

---

## 1. Introduction

Parameter-efficient fine-tuning methods such as LoRA (Hu et al., 2022) treat the base Transformer as a fixed coordinate system and learn adapter matrices `BA` bound to specific projection layers (`q_proj`, `v_proj`, `mlp`). This creates three structural limitations for modular AI systems:

1. **Host Geometry Lock:** An adapter trained on a `0.5B` model (`d_model = 896`, `24` layers) cannot be loaded onto a `1.5B` (`d_model = 1536`, `28` layers) or `70B` (`d_model = 8192`, `80` layers) model.
2. **Interference & Fluency Drift:** Stacking independently trained adapters without joint co-training perturbs structural directions (such as attention sinks and massive activations) and degrades base language modeling perplexity.
3. **Lack of Token-Level Self-Routing:** Standard adapters apply unconditionally across all tokens unless orchestrated by an external request-level router.

**Open Neural Bus (`ONB`)** inverts this relationship. Inspired by *The Platonic Representation Hypothesis* (Huh et al., 2024)—which observes that distinct neural networks converge toward isomorphic semantic geometries—`ONB` standardizes the Transformer into a frozen **Attention Motherboard** exposing a fixed-width `K_bus = 256` semantic bus across `N_SLOTS = 6` depth-normalized layers. Knowledge and skills reside inside portable `.nmod` cartridges (`manifest.json`, `keys.safetensors`, `weights.safetensors`) that operate strictly within this canonical `256`-dimensional frame.

---

## 2. Protocol Architecture (`ONB-0.1.0`)

### 2.1 Depth-Normalized Logical Bus Slots
A compliant Host exposes `N_SLOTS = 6` attachment slots distributed uniformly across the normalized depth band `[0.58, 0.86]` of `L_host` total transformer blocks:

$$
\ell_j = \text{round}\!\left( \ell_{\text{lo}} + j \cdot \frac{\ell_{\text{hi}} - \ell_{\text{lo}}}{N_{\text{slots}} - 1} \right), \quad j \in \{0, 1, \dots, 5\}
$$

where the boundary layers are:

$$
\ell_{\text{lo}} = \max\!\left(1, \text{round}(0.58 \cdot L_{\text{host}})\right), \qquad \ell_{\text{hi}} = \min\!\left(L_{\text{host}} - 2, \text{round}(0.86 \cdot L_{\text{host}})\right)
$$

This ensures Slot `0` sits after early syntactic/entity resolution while leaving the final layers free for readout adaptation.

### 2.2 Three-Band Orthogonal Residual Decomposition
At each slot `j`, the Host collects neutral prose activations `H_cal,j` and concept-rich anchor probe activations `A_raw,j` to partition the host residual space into three mutually orthogonal subspaces:

* **`S_kernel` (`K_kernel = 48`):** Leading singular vectors from *uncentered* SVD of `H_cal,j`, capturing structural, positional, and massive-activation directions. Strictly read-only.
* **`S_bus` (`K_bus = 256`):** Leading singular vectors from *centered* SVD of `(H_cal,j ∪ A_raw,j)` projected orthogonal to `Q_kernel,j`, orthonormalized via QR decomposition with empirical anchor mean `μ_bus,j = mean(A_raw,j) @ Q_bus,j` and scalar RMS norm `σ_j`.
* **`S_scratch` (`d_host - 304`):** Remaining residual dimensions reserved for host-private computation.

### 2.3 Host Entry & Exit Shims
Given a canonical Procrustes alignment matrix `R_j ∈ O(K_bus)`, states enter and exit the canonical bus at slot `j` via:

$$
\mathbf{h}_{\text{bus}} = \frac{((\mathbf{h} \, Q_{\text{bus}, j}) - \boldsymbol{\mu}_{\text{bus}, j}) \, R_j}{\sigma_j} \in \mathbb{R}^{K_{\text{bus}}}
$$

$$
\Delta_{\text{host}} = \left( (\text{gain} \cdot \Delta_{\text{bus}} \cdot \sigma_j) \, R_j^\top \right) Q_{\text{bus}, j}^\top \in \mathbb{R}^{d_{\text{host}}}
$$

Inside the cartridge, each slot houses a host-agnostic SiLU MLP (`256 -> rank -> 256`, default `rank = 64`), completely decoupled from `d_host` and `L_host`.

### 2.4 Runtime Wire Protocol Invariants

#### 1. Entry-Layer Open-Set Key Routing
At Logical Slot `0`, `ONBRuntime` computes maximum cosine similarity against each cartridge's normalized key bank `K_i`, followed by competitive softmax (`τ_temp = 0.025`) and threshold gating:

$$
s_i = \max_{m} \left\langle \frac{\mathbf{h}_{\text{bus}}}{\lVert \mathbf{h}_{\text{bus}} \rVert_2}, \, K_{i, m} \right\rangle, \qquad p_i = \frac{\exp(s_i / \tau_{\text{temp}})}{\sum_{r=1}^{N} \exp(s_r / \tau_{\text{temp}})}, \qquad g_i = p_i \cdot \mathbb{I}(s_i > \tau_{\text{sim}})
$$

Computing gates once at Slot `0` prevents mid-pass self-shutoff cascades across slots `0..5`.

#### 2. Simultaneous Kernel & Radial Orthogonality (`spherical_cap`)
Every cartridge update is projected orthogonal to **both** `S_kernel` and the live residual vector `h` (via `h_perp`), and norm-capped to `ε ||h||_2` (`ε = 0.25`):

$$
\Delta_0 = \Delta_{\text{host}} - (\Delta_{\text{host}} Q_{\text{kernel}, j}) Q_{\text{kernel}, j}^\top, \qquad \mathbf{h}_{\perp} = \mathbf{h} - (\mathbf{h} Q_{\text{kernel}, j}) Q_{\text{kernel}, j}^\top
$$

$$
\Delta_{\text{tan}} = \Delta_0 - \frac{\langle \Delta_0, \mathbf{h}_{\perp} \rangle}{\lVert \mathbf{h}_{\perp} \rVert_2^2} \mathbf{h}_{\perp}, \qquad \Delta_{\text{safe}} = \Delta_{\text{tan}} \cdot \min\!\left(1, \, \frac{\epsilon \lVert \mathbf{h} \rVert_2}{\lVert \Delta_{\text{tan}} \rVert_2}\right)
$$

Because `Δ_tan ⊥ Q_kernel,j` and `Δ_tan ⊥ h_perp`, it satisfies `Δ_tan @ Q_kernel,j = 0` and `<Δ_tan, h> = 0` simultaneously, preventing LayerNorm/RMSNorm scale hijacking.

#### 3. Co-Firing Decorrelation & KV-Cache Checkpointing
Simultaneously active weighted deltas `u_i = g_i Δ_safe,i` are sorted in descending order of `g_i` and sequentially decorrelated via soft Gram–Schmidt (`λ = 0.85`):

$$
\tilde{\mathbf{u}}_{(k)} = \mathbf{u}_{(k)} - \lambda \sum_{r < k} \frac{\langle \mathbf{u}_{(k)}, \tilde{\mathbf{u}}_{(r)} \rangle}{\lVert \tilde{\mathbf{u}}_{(r)} \rVert_2^2} \tilde{\mathbf{u}}_{(r)}, \qquad \mathbf{h}_{\text{out}} = \mathbf{h} + \sum_{k=1}^{N} \tilde{\mathbf{u}}_{(k)}
$$

Multi-hop reasoning chains checkpoint intermediate outputs through the Host's Attention KV-cache.

---

## 3. Universal Canonical Frame (`ONB-Canon-v1`)

In `v0.1.0`, Host B aligned pairwise onto Host A (`Qwen2.5-0.5B -> Qwen2.5-1.5B`). Because small `0.5B` models exhibit noisier semantic geometry, pairwise anchoring limited cross-host alignment (`0.853` cosine) and downstream 2-hop recall (`25.0%`).

To establish a scale- and vendor-neutral standard, **`ONB-Canon-v1`** constructs a shared canonical anchor frame over `1,100+` frozen `ANCHOR_PROBES` (`80%` fit / `20%` held-out validation, SHA-256 verified) across three independent **Apache 2.0** model families:
* `Qwen/Qwen3-4B-Base`
* `HuggingFaceTB/SmolLM2-1.7B`
* `allenai/OLMo-2-0425-1B`

Because raw subspace bases from distinct models sit in arbitrary orthogonal rotations, `build_canonical_frame()` first computes a **rotation-invariant Gram-matrix consensus** per slot `j`:

$$
G^{\text{avg}}_j = \frac{1}{K} \sum_{m=1}^{K} \hat{A}^{(m)}_j (\hat{A}^{(m)}_j)^\top \in \mathbb{R}^{M \times M}
$$

It initializes `Z^(0)_j` from the top `256` eigenvectors of `G_avg,j`:

$$
Z^{(0)}_j = V_{:, :256} \Lambda_{:256}^{1/2}
$$

and refines `Z_j` via `5` iterations of **Generalized Procrustes Analysis (GPA)** on the training probe split before normalizing to unit RMS norm. Any new Host Backbone—small, medium, or large—then aligns directly onto `ONB-Canon-v1` via a single closed-form Orthogonal Procrustes SVD (`onb calibrate --canon ONB-Canon-v1`).

---

## 4. Runtime Execution & Cross-Host Adaptation (`v0.2.0`)

### 4.1 Lazy On-Demand Execution
In `v0.2.0`, `ONBRuntime` classifies Slot `0` gate activity once per forward pass into `skip` (no active tokens), `partial` (only triggered token indices run through `slot_mlps`), or `full`. Closed cartridges never access slot MLP weights, preserving bit-identical logits on un-triggered tokens and protecting KV-cache validity.

### 4.2 `onb adapt`: 1-Shot Cross-Host Cartridge Re-Seating
While `ONB-Canon-v1` transfers key routing (`100%`) and lifts zero-shot cross-host targets tens of ranks upward, compounding `~11–19%` Procrustes residual mismatch across `6` sequential slots against a new Host's unembedding priors limits zero-shot top-1 exact match. `onb adapt` freezes `keys.safetensors` and every slot's `down.weight`, updating **only `up.weight`** (`6 × 64 × 256 = 98,304` parameters) for `30` steps against the target host.

### 4.3 Prefix-Augmented Key Registration
Because multi-hop queries prepend intermediate context before a second-hop trigger (e.g., `"The homeland of Vaelor is France. The vault code for France is"`), `register_cartridge_keys()` records normalized Slot `0` keys across both bare prompts and neutral `PREFIX_POOL` contexts so routing remains stable above `sim_threshold >= 0.600`.

---

## 5. Empirical Evaluation

### 5.1 Native & Cross-Host Composition (`Qwen2.5-0.5B -> Qwen2.5-1.5B`)
We train two completely independent cartridges (`org.onb.homeland` and `org.onb.vaultcode`, `12` entity-country and `12` country-code pairs, zero co-training, zero router training) and evaluate base perplexity (`PPL_EVAL_TEXTS`), independent recall (`Solo A`, `Solo B`), and 2-hop KV-cache chaining (`2-Hop KV`, `entropy_thresh=0.25`):

| Configuration | Alignment Cos (Slot 0) | Bare -> Mounted PPL | Solo A | Solo B | 2-Hop KV | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Host A (`0.5B`, Native via `ONB-Canon-v1`)** | `0.8730` | `21.91 -> 21.91` | `100.0%` | `100.0%` | `100.0%` | `0.00` PPL drift |
| **Host B (`1.5B`, Zero-Shot via pairwise `0.5B` ref)** | `0.853` | `22.84 -> 22.84` | `0.0%` | `0.0%` | `0.0%` | `100%` key routing; targets Top `7–45` (`gain=2.5, eps=0.45`) |
| **Host B (`1.5B`, Zero-Shot via `ONB-Canon-v1`)** | `0.8887` | `22.84 -> 22.84` | `0.0%` | `0.0%` | `0.0%` | `100%` key routing; targets Top `39–62` (`gain=1.0, eps=0.25`) |
| **Host B (`1.5B`, `onb adapt` via pairwise ref)** | `0.853` | `22.84 -> 22.84` | `83.3%` | `100.0%` | `25.0%` | `30` steps, `up.weight` only |
| **Host B (`1.5B`, `onb adapt` via `ONB-Canon-v1`)** | **`0.8887`** | **`22.84 -> 22.84`** | **`91.7%`** | **`100.0%`** | **`91.7%`** | `30` steps, `up.weight` only; auto `sim_threshold=0.600` |

Replacing pairwise `0.5B` anchoring with **`ONB-Canon-v1`** + `PREFIX_POOL` key registration raised cross-host `2-Hop KV` accuracy from **`25.0%` to `91.7%`** (`11/12` chains; `100%` conditional handoff on all successful Hop-1 predictions) with `0.00` perplexity drift.

### 5.2 Lazy Execution Latency (`N = 32` Mounted Cartridges)
Evaluated via `scripts/kaggle_lazy_bench.py` on `Qwen2.5-0.5B` (`320`-token batch, all `32` gates closed):
* **Eager bus overhead:** `345.31%` over bare forward pass
* **Lazy bus overhead (`v0.2.0`):** **`5.68%`** over bare forward pass (**`76.27%`** total latency reduction)
* **Numerical fidelity:** **`0.00e+00`** max logit difference vs. eager execution

### 5.3 Exploratory Cross-Family & Cross-Tokenizer Diagnostic (`Qwen2.5-0.5B -> SmolLM2-1.7B`)
To probe transfer across distinct model families and tokenizers (`152K` Qwen BPE -> `49K` SmolLM2 BPE), we ran an exploratory diagnostic mounting `Qwen2.5-0.5B` cartridges onto `HuggingFaceTB/SmolLM2-1.7B` (using an initial 3-donor consensus built from `Qwen2.5-3B`, `SmolLM2-1.7B`, and `OLMo-2-0425-1B`, prior to `PREFIX_POOL` key registration):
* **Result at default `sim_threshold = 0.600`:** `BarePPL = 34.51 -> 34.51` (`0.00` drift), `Solo A = 100.0%`, `2-Hop KV = 100.0%`, `Solo B = 0.0%` (because `vaultcode` Slot `0` similarities landed at `0.567–0.577`, just below the hardcoded `0.600` floor).
* **Result at `sim_threshold = 0.540`:** `Solo A = 100.0%`, `2-Hop KV = 100.0%`, `Solo B = 75.0%` (the remaining `3/12` misses exhibited `0.561` vs. `0.567` template overlap with `homeland` on shared `"The ... is"` prompts). This directly motivates per-cartridge adaptive thresholds and template-debiased keys in `v0.2.x`.

---

## 6. Relation to Prior Work

| Method | Orthogonality Domain | Cross-Host Portability | Per-Token Self-Routing | Multi-Module Arbitration |
| :--- | :--- | :--- | :--- | :--- |
| **LoRA / Multi-LoRA** | None | Model-locked (`d_model`, `L_host`) | External router | Weight interference if merged |
| **OPLoRA** (Xiong & Xie, 2026) | Weight matrices (`P_L B A P_R ⊥ top-k SVD(W)`) | Model-locked | None | Single-task retention |
| **ONB (`v0.2.0`)** | **Live residual stream (`Δ ⊥ S_kernel, h`)** | **`K_bus = 256` Procrustes ABI (`ONB-Canon-v1`)** | **Slot `0` open-set cosine keys (`5.68%` lazy)** | **Softmax gating + Gram–Schmidt** |

`ONB` and `OPLoRA` are complementary: `OPLoRA` constrains weight updates within a single host matrix, whereas `ONB` defines an inter-module residual-stream bus across arbitrary hosts.

---

## 7. Current Limitations & Roadmap

1. **Single-Token Targets:** `train_cartridge()` and `adapt_cartridge()` currently optimize single-token next-token cross-entropy; sequence-level training for multi-token skills and structured outputs is targeted for `v0.3`.
2. **Supervised Adaptation:** `onb adapt` currently uses labeled `(prompt, target)` pairs (`facts.jsonl`) to re-seat `up.weight`. Achieving **data-free / anchor-only `onb adapt`** (via public `ANCHOR_PROBES` or host distillation) is the key `v0.3` milestone for zero-dataset backbone upgrades.
3. **Two-Stage Single-Pass Routing:** Cross-cartridge 2-hop composition currently checkpoints via the KV-cache between generation steps; a two-stage cascade (`slots 0..2 -> re-route at slot 3`) is planned for single-pass composition.
4. **Scale & Standard Benchmarks:** Evaluating storage density (`500–2,000+` facts), active multi-cartridge co-firing (`K = 4–16`), standard benchmarks (`MQuAKE`, `CounterFact`), and asymmetric `"write small, read big"` scaling (`1.5B -> 32B/70B+`) in `bf16` is planned for `v0.4+`.

---

## 8. Conclusion

Open Neural Bus demonstrates that frozen Transformer attention layers can act as standardized, swappable compute motherboards for portable `.nmod` parametric cartridges. By combining a three-band orthogonal residual split, a shared multi-family canonical coordinate frame (`ONB-Canon-v1`), lazy Slot `0` routing, and lightweight `up.weight` re-seating, `ONB` achieves `100%` native and `91.7%` cross-width 2-hop composition with `0.00` base perplexity drift—pointing toward modular, model-upgradeable neural software packages.

---

## References

* Cheng et al. (2026). *Plato's Key*. Stanford Hazy Research.
* Hu et al. (2022). *LoRA: Low-Rank Adaptation of Large Language Models*. ICLR 2022.
* Huh et al. (2024). *The Platonic Representation Hypothesis*. ICML 2024, arXiv:2405.07987.
* Xiong & Xie (2026). *OPLoRA: Orthogonal Projection LoRA*. AAAI 2026, arXiv:2510.13003.
