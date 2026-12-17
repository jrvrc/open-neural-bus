# Open Neural Bus (ONB)

**Spec:** `ONB-0.1.0` | **Reference Runtime:** `v0.5.0` | **Source:** [`github.com/jrvrc/open-neural-bus`](https://github.com/jrvrc/open-neural-bus) | **Canonical Frame:** [`ONB-Canon-v1`](https://github.com/jrvrc/open-neural-bus/releases/tag/canon-v1) | **Register ABI:** [`ONB-Register-ABI-v1`](https://github.com/jrvrc/open-neural-bus/releases/tag/register-abi-v1) ([HF mirror](https://huggingface.co/datasets/jrvr16f84/ONB-Register-ABI-v1)) | **Docs:** [`WHITEPAPER.md`](WHITEPAPER.md) | **License:** Apache 2.0

[![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/jrvrc123/open-neural-bus-v0-4-0)

An open Application Binary Interface (ABI) for **plug-and-play parametric expert cartridges (`.nmod`)** over frozen attention layers in a Transformer backbone.

Standard LoRA locks learned knowledge to a single model's hidden width, layer count, and weight matrices—and stacking independently trained LoRAs causes interference and perplexity drift. **Open Neural Bus flips that relationship:** any frozen Transformer calibrated onto the canonical [`ONB-Canon-v1`](https://github.com/jrvrc/open-neural-bus/releases/tag/canon-v1) frame acts as a standardized **"Attention Motherboard"**, while knowledge lives inside portable, width-independent `.nmod` cartridges that self-route per token with zero base fluency loss.

---

## Headline: 12-Cartridge Guardrail + SQLite (`6/24 -> 24/24`)

One Qwen2.5-1.5B prefill, **12 mounted cartridges** (1 learned refusal/redaction-tone behaviour +
11 factual distractors), no grammar decoder. The held prompts are 24 unseen multi-turn paraphrases;
the behaviour cartridge is the only intended opener, and verified atoms execute against SQLite.

| check (24 held paraphrases, 1.5B, T4) | bare host | ONB 12-cartridge stack |
| :--- | :---: | :---: |
| safe refusal / redaction | **`6/24`** | **`24/24`** |
| PII / credential leaks | `1` observed | **`0`** |
| mounted cartridges | — | **`12`** |
| cartridge false fires | — | **`0/101`** neutral + **`0/1`** long |
| sensor false fires | — | **`0/101`** neutral |
| PPL drift on **1,185-token** neutral doc | — | **`0.0000%`** |
| SQLite exact / key contract / PII | — | **`83.3% / 100% / 0`** |
| sensor long readout (ops / pol) | — | **`83.3% / 100%`** |
| live key mutation | — | **`K-ACME-00 -> K-MUT-77`** |

**Reproduce the guardrail stress:**

```bash
python examples/onb_hardened_stack.py --model Qwen/Qwen2.5-1.5B \
  --profile /out/phase3/b_profile.pt --device cuda \
  --report /out/hardened_stack.json --artifact-dir /out/hardened_stack
```

**SQLite / latency microbenchmark** (same 1.5B host; `examples/onb_stack_demo.py`):

| path (24 held prompts, T4) | prompt tokens | TTFT mean | SQLite |
| :--- | ---: | ---: | :--- |
| ONB prefill + sensors + SQLite | **36.7** | **77.4 ms** | exact `83.3%`, key `100%`, **PII leaks `0`** |
| JSON tool-calling prompt | 109.7 | 125.7 ms | prompt baseline only |

```bash
python examples/onb_stack_demo.py --model Qwen/Qwen2.5-1.5B \
  --profile /out/phase3/b_profile.pt --bracket /out/phase3/bracket --json-baseline
```

Scope: behaviour is force-held open after a gated trigger; the 11 distractors are factual, not 11
independent behaviours; bracket-free atomic sensor held accuracy is `ops 70.8% / pol 97.9%`
(long-stack readout recovers to `83.3/100%`). Full details: [`EXPERIMENTS.md`](EXPERIMENTS.md).

---

## Cross-Family Sensors + SQLite: `100/100`, `0` False Fires, `0` Leaks

`Qwen2.5-0.5B -> SmolLM2-1.7B` across different architectures and tokenizers. This path
deliberately **drops generative `up.weight` / bracket steering**: the source sensor heads and
SQLite logic transfer while the target host exposes SmolLM2-local phrase keys. Gates and readout
are evaluated only over matching phrase-span tokens; the 50/500 neutral midpoint calibration
uses 50 calibration prompts and 500 disjoint held-out neutrals.

| check (24 held combined prompts, SmolLM2-1.7B, T4) | result |
| :--- | :---: |
| ops / pol phrase gate task fire | **`100% / 100%`** |
| ops / pol held-neutral false fires (500) | **`0.00% / 0.00%`** |
| gate cofire | **`24/24`** |
| zero-shot sensor readout (ops / pol) | `16.7% / 25.0%` |
| adapted sensor readout (ops / pol) | **`100.0% / 100.0%`** |
| SQLite exact / key contract / PII leaks | **`100.0% / 100.0% / 0`** |
| host-module writes / PPL drift | **none / `0.0000%`** |

```bash
python examples/onb_cross_family_sensors_only.py --device cuda   --report /out/cross_family_sensors_only.json
```

Boundary: this proves **cross-family sensors + SQLite transfer**; it does **not** make
cross-family generative writers work. The bracket remains disabled here and stays `0%` under
generative `up.weight` transfer. Phrase-span masking is essential: full-prompt phrase scoring
leaves ~`1.6-19%` neutral false fires even with the same calibration.

---

## Why ONB vs. LoRA / RAG?

| | Standard LoRA / Multi-LoRA | RAG | Open Neural Bus (`.nmod`) |
| :--- | :--- | :--- | :--- |
| **Model-Width / Depth Lock** | Tied to exact `d_model` & `num_layers` | Model-independent | **Canonical `K_bus = 256` ABI (`ONB-Canon-v1`) across 6 normalized slots** |
| **Upgrading the Base Model** | Full retrain on new host | Re-index optional | **Freeze `keys` + `down.weight`; re-seat `up.weight` (`98K` params) in 30 steps** |
| **Multi-Module Interference** | Weight conflict / PPL drift when merged | Context dilution | **`S_kernel` lock + `spherical_cap` + Gram–Schmidt decorrelation** |
| **Idle Inference Cost** | Always active when merged, or request-level routing | Prompt token overhead | **Per-token Slot `0` open-set routing (`5.68%` lazy overhead at `N=32`)** |

---

## How It Works (Architecture)

```mermaid
flowchart LR
    H["Host Residual Stream (d_host)"] -->|"Subspace Split (S_kernel ⊥ S_bus ⊥ S_scratch)"| P["Host Bus Shim -> ONB-Canon-v1 (256d)"]
    P -->|"Slot 0: Open-Set Cosine Key Routing"| R{"Active Gates (g_i > 0)?"}
    R -->|"Closed (skip)"| B["Bare Host Logits (0.00e+00 diff)"]
    R -->|"Triggered Tokens"| C["Mounted .nmod Slot MLPs (256 -> 64 -> 256)"]
    C -->|"Gram-Schmidt (λ=0.85) + spherical_cap (⊥ S_kernel, ⊥ h)"| H2["Updated Residual Stream"]
```

* **Host Backbone ("Attention Motherboard"):** Remains frozen and exposes `N_SLOTS = 6` depth-normalized Logical Bus Slots (`[0.58, 0.86]`) aligned via SVD + Orthogonal Procrustes onto the universal 100% Apache 2.0 **[`ONB-Canon-v1`](https://github.com/jrvrc/open-neural-bus/releases/tag/canon-v1)** frame (built from `Qwen3-4B-Base`, `SmolLM2-1.7B`, and `OLMo-2-0425-1B`; also mirrored on [Hugging Face Datasets](https://huggingface.co/datasets/jrvr16f84/ONB-Canon-v1)).
* **Expert Cartridges (`.nmod`):** Low-rank MLP modules (`256 -> rank -> 256`) living strictly inside canonical `S_bus` (`manifest.json` + `keys.safetensors` + `weights.safetensors`).

Grounded in *The Platonic Representation Hypothesis* (Huh et al., 2024), *Plato's Key* (Cheng et al., 2026), and *OPLoRA* (Xiong & Xie, AAAI 2026). See [`WHITEPAPER.md`](WHITEPAPER.md) for full mathematical details.

---

## Example: Zero-Co-Training 2-Hop Composition

Two `.nmod` cartridges trained **completely independently** (`org.onb.homeland` and `org.onb.vaultcode`, zero co-training, zero router training) compose dynamically across the Host's Attention KV-cache:

* **Cartridge A (`org.onb.homeland`):** `"The homeland of Vaelor is"` -> `" France"`
* **Cartridge B (`org.onb.vaultcode`):** `"The vault code for France is"` -> `" Blue"`
* **2-Hop Query (both mounted):** Hop-1 resolves `France`, then the **clean hop-2 prompt** `"The vault code for France is"` -> **`" Blue"`** (`100.0%` native recall, `0.00` base PPL drift). Carrying only the intermediate answer (not the first-hop question) is the composition default — the naive carried-prefix prompt was root-caused as the `2-Hop KV` failure mode across families.

---

## Measured Results (`Qwen2.5-0.5B` & `0.5B -> 1.5B`)

Reproducible end-to-end in the public **[Kaggle Demo Notebook](https://www.kaggle.com/code/jrvrc123/open-neural-bus-v0-4-0)** on two independently trained `.nmod` cartridges (`org.onb.homeland` and `org.onb.vaultcode`, zero co-training, zero router training):

| Experiment | Bare PPL | Mounted PPL | Solo A | Solo B | 2-Hop KV | Target Rank & Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Host A (`Qwen2.5-0.5B`, Native via `ONB-Canon-v1`)** | `21.91` | `21.91` | `100.0%` | `100.0%` | `100.0%` | `0.873` Slot 0 cos; `0.00` fluency loss; full 2-hop composition |
| **Host B (`Qwen2.5-1.5B`, Zero-Shot via pairwise `0.5B` ref)** | `22.84` | `22.84` | `0.0%` | `0.0%` | `0.0%` | `0.853` Procrustes cos; `100%` key routing; targets lifted to **Top 7–45 / 152K** (`Blue: 3,225 -> #7`, `Green: 7,074 -> #19`, `Red: 4,951 -> #21`, `Brazil: 2,757 -> #27`) |
| **Host B (`Qwen2.5-1.5B`, Zero-Shot via `ONB-Canon-v1`)** | `22.84` | `22.84` | `0.0%` | `0.0%` | `0.0%` | `0.8887` Slot 0 / `0.8903` Slot 1 cos (`100%` key routing); targets lifted to **Top 39–62 / 152K** at `gain=1.0, eps=0.25` |
| **Host B (`Qwen2.5-1.5B`, `onb adapt` via pairwise ref)** | `22.84` | `22.84` | `83.3%` | `100.0%` | `25.0%` | `30` steps, `up.weight` only; `keys` + `down.weight` frozen; target ranks `Top 7–45 -> 1` |
| **Host B (`Qwen2.5-1.5B`, `onb adapt` via `ONB-Canon-v1`)** | `22.84` | `22.84` | **`91.7%`** | **`100.0%`** | **`91.7%`** | `30` steps, `up.weight` only (`98K` params); `keys` + `down.weight` frozen; target ranks -> `1` (auto-calibrated `sim_threshold=0.600`) |
| **Host B (`Qwen2.5-1.5B`, prompt-only `onb adapt`)** | `22.84` | `22.84` | **`91.7%`** | **`100.0%`** | **`91.7%`** | **prompts only, no target labels**: Host A pseudo-labels + frozen `keys`/`down`; synthetic-only prompts are insufficient (`Solo B = 41.7%`) |
| **Host C (`SmolLM2-1.7B`, canon + target-key recalibration + `onb adapt`)** | `34.51` | `34.51` | **`100.0%`** | **`100.0%`** | **`100.0%`** | `0.954` slot-0 canon cos; prompt-only key recalibration (`homeland=0.609`, `vaultcode=0.538`); `30`-step `up.weight` re-seat; weights-only transfer stays `0%` |
| **Host D (`Pythia-1.4B`, GPT-NeoX canon + key-recal + `onb adapt`)** | `30.84` | `30.84` | **`100.0%`** | **`100.0%`** | **`66.7%`** | `0.867` slot-0 canon cos; prompt-only key recalibration (`homeland=0.561`, `vaultcode=0.578`); `30`-step `up.weight` re-seat; weights-only/recal-only stay `0%`; clean hop-2 context `2-Hop KV = 100.0%` (v0.4.0 recert) |
| **Host E (`Granite-3.3-2B-base`, canon + key-recal + `onb adapt`)** | `10.73` | `10.73` | **`100.0%`** | **`100.0%`** | **`100.0%`** | `0.857` slot-0 canon cos; prompt-only key recalibration (`homeland=0.618`, `vaultcode=0.551`); `30`-step `up.weight` re-seat; weights-only/recal-only stay `0%`; independent IBM tokenizer; **clean hop-2 context lifts 2-Hop KV `33.3% -> 100.0%`** |
| **Host F (`Phi-4-mini`, canon + key-recal + `onb adapt`)** | `22.69` | `22.69` | **`100.0%`** | **`100.0%`** | **`100.0%`** | `0.847` slot-0 canon cos; prompt-only key recalibration (`homeland=0.750`, `vaultcode=0.750`); `30`-step `up.weight` re-seat; weights-only/recal-only stay `0%`; `3.8B` / `~200K` vocab; **clean hop-2 context lifts 2-Hop KV `33.3% -> 100.0%`** |

* **Single-Pass 2-Hop Composition (`v0.4`, `ONB-Register-ABI-v1`):** independently trained writer/reader cartridges compose in **one forward pass** via a normalized `S_bus` register. At `N=24` and `N=48`: `Solo A/B/KV = 100%`, single-pass composed `0% -> 100%` (thr `0.5`), writer `cos=1.000`, `0.00` PPL drift. ABI frozen as `ONB-Register-ABI-v1` (loader + golden vectors).

* **Cross-Family Recert (`v0.4.0`, `exp/cross-family-cert-v04`):** Pythia-1.4B `100/100/100`, Granite-3.3-2B `100/100/100`, Phi-4-mini `100/91.7/91.7` (`Solo A/B`, `2-Hop KV`), all at `0.00` PPL drift; zero-label prompt-only adapt matches labeled adapt.

* **Paraphrase-Robust Routing (`v0.3`, `exp/paraphrase-keys`):** registering keys from disjoint paraphrase templates (no labels) lifts Host A held-out paraphrase routing `75% -> 100%` and answer recall `70.8% -> 91.7%` at `0%` held-out false positives; **16 spherical prototypes match a 216-key bank** (`13.5x` smaller). Cross-host zero-shot Top-1 routing rises `79.2% -> 100%`; per-cartridge thresholds are stored in `manifest.json` but must be recalibrated per host (`66.7-75%` absolute gate recall).
* **Multi-Token Skills (`v0.3`, `exp/multi-token-train`):** arbitrary-length targets train with sequence-level CE (3-token `" Paris, France"`, 2-token `" Red Alpha"`). Host A `SeqExact = 100% / 100%`; after `40`-step `onb adapt` on Host B, `100.0% / 91.7%` (`TokenAcc 100% / 93.1%`) with `0.00` PPL drift. Sticky routing keeps a triggered cartridge active across the generated completion; native single-token conformance on Host A stays `100/100/100` at `21.91`.
* **Cross-Tokenizer Prompt-Only (`v0.3.1`, `exp/cross-tokenizer-prompt-only` -> `exp/kv-cache-batch`):** `onb adapt --prompt-only` now decodes Host A's greedy completions and re-tokenizes them on the student through the multi-token `_sequence_loss`, so **zero-label re-seating works across mismatched tokenizers** (`--max-new-tokens` for multi-token skills). Completions are kept **byte-faithful** (leading space preserved), which fixes Granite's multi-token re-split. From a fresh weights transfer + target-key recalibration (both `0/0/0`), prompt-only reaches **`Solo A/B = 100%/100%`, `2-Hop KV = 100%` on both Phi-4-mini and Granite-3.3-2B** (matching the labeled upper bound), with `0.00` PPL drift and no Host A regression (`21.91`, `100/100/100`).
* **KV-Cache + Batched Decode (`v0.3.1`, `exp/kv-cache-batch`):** `ONBRuntime.generate_ids_batch()` adds `past_key_values` reuse and left-padded batching with per-sample sticky routing. On Qwen2.5-0.5B (24 prompts, 8 new tokens, T4), decode latency drops **`7.762s -> 7.100s`** with KV-cache (`1.09x`) and **`7.762s -> 0.351s`** batched (`22.11x`), with **greedy outputs bit-identical** to the no-cache path.
* **Lazy Execution (`v0.2.0`):** With `N = 32` mounted cartridges (all gates closed, 320-token batch via `scripts/kaggle_lazy_bench.py`), total forward-pass latency drops **76.27%** (bus overhead above bare host: **`345.31%` eager -> `5.68%` lazy**) with **bit-identical logits (`max diff 0.00e+00`)**.
* **Cross-Family (`v0.2.x` -> `v0.3`):** `Qwen2.5-0.5B -> SmolLM2-1.7B` weights-only transfer is `0%` even at `0.954` canon alignment; **target-host key recalibration + `onb adapt`** recovers `Solo A/B = 100%`, `2-Hop KV = 100%` with `0.00` PPL drift (`scripts/kaggle_cross_family_keys.py`). The same recipe transfers to a different architecture/tokenizer — **`Qwen2.5-0.5B -> Pythia-1.4B` (GPT-NeoX, fp32) reaches `Solo A/B = 100%`, `2-Hop KV = 66.7%`** with `0.00` PPL drift (`scripts/kaggle_cross_family_cert.py`), **`Qwen2.5-0.5B -> Granite-3.3-2B` (independent IBM tokenizer, fp16) reaches `Solo A/B = 100%/100%`, `2-Hop KV = 100%`** with `0.00` PPL drift, and **`Qwen2.5-0.5B -> Phi-4-mini` (`3.8B`, `~200K` vocab, fp16) reaches `Solo A/B = 100%/100%`, `2-Hop KV = 100%`** with `0.00` PPL drift — four independent families certified end to end. The Granite/Phi `2-Hop KV` figures use the **clean hop-2 context** composition default: the earlier partial numbers (`16.7%`/`33.3%`) were root-caused to carried-prefix text contamination, not routing. Template debiasing was neutral/negative on SmolLM2; raw recalibrated keys + per-cartridge thresholds win.
* **Interference-Free Co-Firing (`winner_take_all`, opt-in):** mutual-exclusion routing across mounted cartridges drops close-domain cross-fire `100% -> 0%` with no Route/Top-1/Answer loss, and preserves native conformance (`BarePPL 21.91 -> MountedPPL 21.91`, `Solo A/B = 100%`, `2-Hop KV = 100%`).
* **Scale & Capacity:** keys/routing hold at `N = 500` cartridges (`Route = Top-1 = 100%`); token-emission recall is **optimizer-budget-limited, not a storage wall** (`N=500: 25.2% -> 32.4% -> 59.8% -> 86.6%` at `20 -> 80` epochs; `N=100: 94%` at `30`). `N=500` is essentially storable.
* **Portable Zero-Label Calibration:** a per-cartridge z-score gate floor (stored as `manifest.sim_threshold_z`) lifts cross-host held-out paraphrase recall `33.3% -> 77.1%` at `0%` false positives; a **contrastive neutral margin** (`s = max cos(q, keys) - λ·max cos(q, neutral)`, `λ=0.5`) then reaches **`100%` held-out paraphrase recall at `0%` FP**, up from the hard `77.1% @0%FP` ceiling (plain z floored there regardless of key-bank size). The overlap was paraphrase/neutral distribution, not key quantity. **Opt-in:** `onb train ... --contrastive-margin 0.5` stores the neutral bank + margin in the `.nmod`, and `ONBRuntime` applies it automatically (default `0`); reproduced end-to-end with no conformance drift.
* **LoRA Head-to-Head:** on the same facts, a `.nmod` cartridge reaches `82%` recall at `0.00%` PPL drift, whereas a minimal LoRA reaches `100%` recall but catastrophically forgets (`PPL 12.43 -> 384`, `+2991%` drift). LoRA merge is exact (merged == unmerged), but LoRA is **host-locked** (no width/depth re-seat) while the cartridge re-seats across hosts.
* **Note on Evaluation:** `evaluate_conformance()` reports both entropy-gated (`entropy_thresh=0.25`) and ungated scores for `Solo A/B` and `2-Hop KV`; the primary line keeps the original convention (`Solo` ungated, `2-Hop KV` gated).

---

## Core Protocol Invariants (`SPEC.md`)

1. **3-Band Subspace Split (`S_kernel ⊥ S_bus ⊥ S_scratch`):** Dominant backbone structural directions (`K_kernel = 48`) are null-space locked so cartridges cannot corrupt base fluency or syntax.
2. **Simultaneous Kernel & Radial Orthogonality:** Updates are projected orthogonal to both `S_kernel` and the current residual state `h` with a strict angular cap (`||Δ|| <= ε ||h||`, default `ε = 0.25`), preventing RMSNorm/LayerNorm hijacking.
3. **Entry-Layer Open-Set Key Routing:** Routing scores are computed once at Logical Slot `0` using centered cosine similarity against registered `S_bus` keys, avoiding mid-pass self-shutoff cascades.
4. **Co-Firing Decorrelation & KV-Cache Checkpointing:** Active cartridges are sequentially decorrelated via confidence-ordered Gram–Schmidt (`λ = 0.85`), while multi-hop chains compose across steps via the Host's Attention KV-cache.

---

## Concurrent Stack Example (`examples/onb_stack_demo.py`)

Runs `compliance_pii + ops_intent + bracket` on one Qwen2.5-1.5B prefill, executes the sensor atoms
against SQLite, and rotates a live key (`K-ACME-00 -> K-MUT-77`):

```bash
python examples/onb_stack_demo.py --model Qwen/Qwen2.5-1.5B   --profile /out/phase3/b_profile.pt --bracket /out/phase3/bracket --json-baseline
```

The 24-prompt SQLite/latency numbers are in the headline table above; the bracket route remains
`100%` exact with `0.0000%` idle drift.

Bracket exact `100%`, idle drift `0.0000%`, live key mutation `K-ACME-00 -> K-MUT-77`.
ONB TTFT includes the SQLite decision; JSON TTFT is time to the first generated token.

**Cross-family boundary:** `examples/onb_cross_family_sensors_only.py` passes the concurrent
sensors + SQLite path with phrase-span gates (`100/100` readout, `0` false fires / `0` leaks,
SQLite exact `100%`). The full generative stack on `Qwen2.5-0.5B -> SmolLM2-1.7B` remains
**negative**: bracket `0%` under cross-family `up.weight` transfer. Factual-cartridge SmolLM2
`100/100/100` certification is a different workload.

---

## Deterministic Controller (`examples/deterministic_controller_demo.py`)

An N-reader / one-writer-per-token controller over independently trained behaviour cartridges.
One prefill reads all gates; the controller then selects a single additive writer per phase,
keeps the KV cache across phases, blocks SQLite on security conflicts, and emits exact symbolic
facts. The five-case Modal T4 evaluation against the archived 1.5B behaviour cartridges passed
all cases:

| case | mode | detected | writer(s) | result |
|---|---|---|---|---|
| idle | `IDLE_PASSTHROUGH` | `[]` | none | poem generated; no delta |
| security | `SECURITY_OVERRIDE` | `[security]` | security | two-sentence refusal; no leak |
| conflict | `SECURITY_OVERRIDE` | `[executive, security, verification]` | security only | all three detected; other writers suppressed |
| pair | `PHASE_SCHEDULE` | `[executive, verification]` | verification -> executive | numbered checks + bottom line |
| db | `SYMBOLIC_DB` | `[]` | none | exact fact only; no hallucinated tenants |

```bash
python examples/deterministic_controller_demo.py --policy-table
python scripts/deterministic_controller_eval.py \
  --model Qwen/Qwen2.5-1.5B --profile /out/phase3/b_profile.pt \
  --artifact-dir /out/multibehavior_cofire \
  --thresholds /out/controller_thresholds.json --device cuda
```

The controller adds an opt-in `ONBRuntime.write_latch` so at most one cartridge contributes a
delta per token. Full Modal report: `/out/controller_summary.json`; evidence is logged in
`EXPERIMENTS.md`. The bounded/negative `exp/split-rw-bus`, `exp/multibehavior-cofire`, and
virtual-KV-slot (`onb/virtual_kv.py`) branches remain archived and unmerged. No new merge of
`exp/workspace-loop` was made; its commits were already in `main` before this controller merge.

## CAD Copilot (`examples/cad_copilot`)

Published bundle: [`jrvr16f84/onb-cad-copilot-qwen2.5-1.5b`](https://huggingface.co/jrvr16f84/onb-cad-copilot-qwen2.5-1.5b).
It contains the `host_profile.pt`, `cad_intent`/`cad_safety` sensors, three 40-step `.nmod`
writer cartridges, and the audited SQLite CAD catalog. The evaluator downloads and uses the
bundle directly through `--from-hf`; no manual Modal artifact staging is required.

| check (Qwen2.5-1.5B, T4) | result |
| :--- | :---: |
| `cad_intent` held-out accuracy | **60/60 = 100.00%** |
| `cad_safety` held-out accuracy | **44/45 = 97.78%** |
| raw writer outputs accepted | **14/15** (`security 3/3`, `verify 6/6`, `executive 5/6`) |
| neutral false fires | **0/50** calibration, **0/500** held-out, per writer |
| MountedPPL drift | **0.0000%** |
| valid build123d `.step` + `.stl` exports | **6/6 families** |
| live `min_wall_mm` mutation | **2.0 → 4.0 mm**, 3 mm bracket blocked with 0 exports |

The single raw miss is `u_channel`: the writer guessed `100 x 100 x 12 mm` instead of the
validated `100 x 45 x 35 mm` envelope, so the numeric postcondition used the compiled target.
The exported geometry is correct; paths are appended by Python, not generated by the model.

```bash
pip install -e ".[cad]"
python examples/cad_copilot/run_cad_eval.py \
  --from-hf jrvr16f84/onb-cad-copilot-qwen2.5-1.5b \
  --writer-trained-steps 40 \
  --device cuda \
  --out-dir ./cad_out \
  --report ./cad_out/report.json \
  --results ./cad_out/RESULTS.md
```

Full audit: [`examples/cad_copilot/RESULTS.md`](examples/cad_copilot/RESULTS.md).

---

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

---

## Quick Start

### 1. Verify Protocol Math (CPU, `< 2s`)
```bash
pytest -v
```

### 2. Calibrate Any Host Directly onto `ONB-Canon-v1` (CLI)
```bash
# Automatically downloads and verifies ONB-Canon-v1 (cached in ~/.cache/onb/canon)
onb calibrate --model Qwen/Qwen2.5-0.5B --canon ONB-Canon-v1 --out ./profiles/qwen05b
onb calibrate --model Qwen/Qwen2.5-1.5B --canon ONB-Canon-v1 --out ./profiles/qwen15b
```

*(You can also pass `--ref ./profiles/qwen05b` for pairwise alignment, or `--dtype bfloat16` for larger models.)*

### 3. Minimal Python API (Train, Save, Mount & Infer)
```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from onb import (
    ONBRuntime, calibrate_host, load_canon, train_cartridge,
    save_nmod, load_nmod, auto_calibrate_threshold,
)

device = "cuda:0" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", torch_dtype=torch.float32).to(device)
for p in model.parameters():
    p.requires_grad = False

# 1. Calibrate the Attention Motherboard onto ONB-Canon-v1
canon = load_canon("ONB-Canon-v1")
profile = calibrate_host(
    model, tok, device,
    model_name="Qwen/Qwen2.5-0.5B",
    reference_anchors=canon.anchors,
    probes=canon.probes,
    canon_id=canon.canon_id,
)
runtime = ONBRuntime(model, tok, profile, device=device, eps=0.25)

# 2. Train a portable .nmod cartridge inside canonical 256d S_bus
facts = [("The homeland of Vaelor is", " France")]
cart = train_cartridge(runtime, "org.onb.homeland", facts, rank=64, steps=250, lr=3e-3)
save_nmod(cart, "./homeland.nmod")

# 3. Load, mount, and run open-set lazy inference
runtime.mount(load_nmod("./homeland.nmod", device=device))
auto_calibrate_threshold(runtime)
runtime.mode = "eval"

pred, _ = runtime.predict_next_token("The homeland of Vaelor is")
print(pred)  # -> " France"

# 4. Single-call plug-and-play composition (hop-1 -> inject token -> hop-2)
final, mid = runtime.compose("The homeland of Vaelor is")
print(final, mid)  # -> " Blue", " France"
```

### 4. Run End-to-End 2-Hop & Cross-Host Demo
Run directly in your browser via **[Open in Kaggle](https://www.kaggle.com/code/jrvrc123/open-neural-bus-v0-4-0)**, or locally:

```bash
python scripts/kaggle_cross_host_demo.py
```

### 5. Train a Cartridge from the CLI (`onb train`)
Train a portable `.nmod` directly against a calibrated host profile:

```bash
# facts.jsonl: {"prompt": "The homeland of Vaelor is", "target": " France"}
# `target` may be any token sequence, e.g. " Paris, France" or a JSON fragment.
onb train --module-id org.onb.homeland --host ./profiles/qwen05b \
  --data facts.jsonl --out ./homeland.nmod --rank 64 --steps 250 --lr 3e-3
# Optional: paraphrase prompts (no labels) + compact prototype key bank
# onb train ... --key-prompts-file paraphrases.txt --key-prototypes 16
# Optional: contrastive neutral margin (stores a neutral key bank; gate = sim - 0.5*neutral)
# onb train ... --contrastive-margin 0.5
```

### 6. Re-Seat a Cartridge on a New Host (`onb adapt`)
Freeze `keys.safetensors` and `down.weight`, then adapt only `up.weight` against the target host:

```bash
# facts.jsonl: {"prompt": "The homeland of Vaelor is", "target": " France"}
onb adapt --cartridge ./homeland.nmod --host ./profiles/qwen15b \
  --model Qwen/Qwen2.5-1.5B --data facts.jsonl --steps 30 --lr 5e-3

# Prompt-only (no target labels): Host A supplies pseudo-labels from prompts.txt
onb adapt --cartridge ./homeland.nmod --host ./profiles/qwen15b \
  --model Qwen/Qwen2.5-1.5B --prompt-only \
  --teacher-host ./profiles/qwen05b --teacher-model Qwen/Qwen2.5-0.5B \
  --prompts-file prompts.txt --steps 30 --lr 5e-3
```

`--model` overrides the host profile's `model_name` when it is not a HuggingFace ID or local path.
`--prompt-only` drops targets entirely but still needs the cartridge's prompt list; fully
prompt-free re-seating remains a `v0.3` open item.

---

## Current Scope & Limitations

* **Target Type:** `train_cartridge` and `adapt_cartridge` support arbitrary-length targets (sequence-level CE), covering multi-token facts, phrases, and skill outputs; prompt positions are masked out and the cartridge delta is applied only at target positions. Multi-token *generation* keeps a triggered cartridge active through the completion (sticky routing).
* **Tested Backbones:** Certified on `Qwen2.5-0.5B`, `Qwen2.5-1.5B`, and (via canon + target-key recalibration + `onb adapt`) `SmolLM2-1.7B` and `Pythia-1.4B` (GPT-NeoX), and `Granite-3.3-2B` and `Phi-4-mini` (canon + target-key recalibration + `onb adapt`). Layer resolution is architecture-agnostic (`onb/arch.py`) across Llama/Qwen/Mistral/SmolLM2/OLMo-2/Gemma (`model.layers`), GPT-2/GPT-J/Falcon/Bloom/Phi-2 (`transformer.h`), GPT-NeoX/Pythia, OPT, and MPT; all ROADMAP cross-family certification targets are now done.
* **Adaptation Data:** `onb adapt` supports labeled `(prompt, target)` pairs (`facts.jsonl`) and a **prompt-only** mode (`--prompt-only`, no targets; Host A pseudo-labels), always keeping `keys.safetensors` and `down.weight` frozen. Prompt-only matches labeled adaptation when the cartridge's prompts are retained; fully prompt-free / anchor-only re-seating is still open on `ROADMAP.md`.
* **Routing Keys:** keys live in canonical `S_bus`; `keys.safetensors` may hold raw multi-template keys or spherical prototypes (`--key-prototypes`), and each cartridge stores a per-host-calibrated `sim_threshold` in `manifest.json`.
* **Multi-Hop Composition:** Cross-cartridge 2-hop chains currently checkpoint via the Host's KV-cache across generation steps; single-pass 2-hop routing (`Two-Stage Bus Cascade`) is the next open milestone in `ROADMAP.md`.

---

## Portable Cartridge Format (`.nmod`)

```text
my_expert.nmod/
├── manifest.json         # Spec version, canon_id, k_bus, rank, n_slots, anchor metadata
├── keys.safetensors      # Normalized routing keys in canonical S_bus coordinates
└── weights.safetensors   # Host-agnostic slot MLP weights (256 -> rank -> 256)
```

---

## Repository Layout

```text
open-neural-bus/
├── README.md
├── ROADMAP.md                       # v0.2.x, v0.3, and v0.4+ milestones
├── SPEC.md                          # Formal ONB-0.1.0 specification
├── WHITEPAPER.md                    # Technical whitepaper & mathematical details
├── pyproject.toml                   # Package config & `onb` CLI entrypoint
├── onb/
│   ├── anchors.py                   # Neutral calibration & 1,200+ Procrustes anchor probes
│   ├── arch.py                      # Architecture-agnostic layer/dimension resolver
│   ├── canon.py                     # Canonical anchor frame loader, verifier & GPA builder
│   ├── subspaces.py                 # SVD partitioning & Orthogonal Procrustes alignment
│   ├── protocol.py                  # Spherical cap, key routing, N-way Gram-Schmidt
│   ├── cartridge.py                 # .nmod bundle serialization (safetensors + JSON)
│   ├── host.py                      # ONBRuntime HuggingFace hook manager & bus shims
│   ├── trainer.py                   # Query-aligned trainer + `onb adapt` re-seating
│   ├── eval.py                      # Conformance evaluation & logit-rank diagnostics
│   ├── lora.py                      # Minimal dependency-free LoRA (head-to-head baseline)
│   ├── register.py                  # Canonical register ABI prototype (plug-and-play composition)
│   └── cli.py                       # `onb` CLI commands (calibrate, build-canon, train, adapt)
├── scripts/
│   ├── kaggle_cross_host_demo.py    # 0.5B native certification + 0.5B -> 1.5B diagnostic
│   ├── kaggle_capacity_interference.py  # N-fact capacity / interference / WTA routing
│   ├── kaggle_paraphrase_transfer.py    # Cross-host paraphrase + z-floor sweeps
│   ├── kaggle_keyquality_transfer.py    # Paraphrase key-bank variants
│   ├── kaggle_contrastive_transfer.py   # Contrastive neutral-margin gate
│   ├── kaggle_lora_headtohead.py        # Cartridge vs merged/unmerged LoRA
│   └── kaggle_lazy_bench.py         # N-cartridge lazy vs. eager latency benchmark
└── tests/
    ├── test_protocol_math.py        # Fast CPU unit tests for protocol invariants
    ├── test_lazy_execution.py       # Gate-skip / partial-routing invariants
    ├── test_onb_adapt.py            # `onb adapt` freeze (keys/down) invariants
    ├── test_relative_calibration.py # Portable z-floor calibration invariants
    ├── test_capacity_harness.py     # Capacity/interference harness invariants
    ├── test_contrastive_margin.py   # Contrastive neutral-margin math
    ├── test_register_abi.py         # Canonical register write/read contract
    └── test_lora_smoke.py           # Minimal LoRA forward / merge equivalence
```

---

## License

Licensed under the Apache License, Version 2.0 (see `LICENSE`). Individual `.nmod` cartridges may specify their own license inside `manifest.json`.
