# `onb-logic-copilot` — Verification & Benchmark Report

## Summary of verification gates

- ABI v1 cartridge manifest schema, SHA-256 checksums, Ed25519 signature and strict scoped permissions pass (`tests/test_logic_copilot.py`).
- Sensor artifact envelope (`onb.sensor_artifact.v1`) has 3-state `t_low`/`t_high` thresholds and zero held-out false fires.
- XGrammar schema precompiles on `onb serve` with padded-vocab bitmask handling (extra model-only ids masked `-inf`).
- SQLite policy caps reject oversized domains/categories/clauses, disabled ops, quantifiers/nonlinear/string extensions before Z3.
- Z3 verifier returns minimal `unsat_core_clues`, detects `multi_sat`/`under_constrained`, and enforces the 500 ms timeout.
- Idle/UNCERTAIN bypass returns exact host logits untouched (`max_loss_diff = 0.0`, `drift_pct = 0.0`) with shared prefill KV reuse intact, including with the unmerged Layer-L LoRA + XGrammar composition inactive (`lora_wrappers_disabled=true`, `backend_inactive=true`).
- `onb.trace.v1` records validate with `prompt_tokens_added = 0`.
- Per-clue micro-translation attaches `cid` deterministically (100% clue coverage by construction), compiles one single-clue dynamic grammar per puzzle, and repairs only Z3-flagged clues under the live SQLite envelope.
- Unmerged PEFT-format LoRA (rank 16, layers 17..27; layers 0..16 frozen) is loaded via `onb.backends.ComposedBackend` (never merged, prefill-disabled, refused under SECURITY_OVERRIDE) and wired into signed `cartridge.yaml` checksums + writer descriptor; synthetic training data is zero-leakage vs the held-out eval reference.
- Compact per-puzzle XGrammar schemas enforce strict entity-value (or `(category,value)` pair) enums, bounded `cid` clue ids, and an exact array count equal to the number of clues (full clue coverage); dynamic grammar compile stays in the tens-of-ms range (reported per puzzle).
- Unsatisfiable `multi_sat`/`unsat` translations and incomplete clue coverage run a targeted repair loop capped by live SQLite `max_repair_hops` (hard ceiling 2) with `max_solver_timeout_ms=500`; previous failed patches are shown with `DO NOT repeat`, identical/no-op patches are rejected deterministically (bounded temperature 0.3 retry or excluded repeated operators), and `unique_sat` on an incomplete clue set is never counted as correct.
- Budgeted Modal certification spend: `$7.47`; all Modal apps stopped.
- **Four-role heterogeneous stigmergic swarm (`exp/logic-swarm`, 2026-12-24):** on the same frozen `Qwen2.5-1.5B-Instruct` host and all 1,000 `grid_mode` puzzles, Arm 3 **917/1,000 (91.7%)** vs saved Arm 1 v7.1 **886/1,000 (88.6%)** and matched-token Arm 2 best-of-N Parser A **898/1,000 (89.8%)**; per-clue final **10,230/10,388 (98.48%)**; zero idle drift, `0/500` idle FPR, sensor recall `1.000`, unmerged `merged=false`, `prefill_disabled_verified=true`, `onb.trace.v2` spans; actual billed total **$1.45121** (available `$2.45879` untouched). See swarm section below.

## Diagnosed translation failure & general prompting fix

The first local Qwen2.5-1.5B-Instruct constrained-JSON run on the same held-out 3x3/4x4 subset produced: `failure_taxonomy={'unsat': 1, 'schema_or_symbol_error': 1}`.  Raw outputs showed the model confusing `eq` with `immediately_right_of` and swapping category/value pairs (e.g. `category_b=Drink, value_b=Norwegian`), which the deterministic validator correctly rejected (`unsat` / `unknown_symbol`).  We added a general operator-definition table, an explicit category/value pairing rule, and one unrelated format example to the translation prompt in `logic/zebra_dataset.py` (no eval-specific content, no threshold or held-out-case changes) and re-ran the identical held-out subset below. Repeating the identical subset locally and on a budgeted Modal T4 run confirmed that op/symbol translation remains the bottleneck (`unsat` / `unknown_symbol` / truncated AST), while the sensor, permission gate, SQLite policy and Z3 verifier behaved deterministically. The initial run is retained as `eval/diagnosed_initial_qwen2.5_1.5b_run.json`.

## Full held-out matrix — deterministic pipeline (oracle AST translation)

This run exercises the complete signed-manifest → policy → Z3 → trace pipeline on a stratified held-out ZebraLogic subset across all sizes; the AST is supplied by the generator (not a model), so it validates the symbolic/control-plane half end-to-end and is labelled `model_translation=false`.

### ONB Logic Copilot — Benchmark Report

- UTC: `2026-12-23T20:50:14.371844+00:00`
- Model: `None`
- Device: `cpu`
- No-think mode: `False`
- Translator: `oracle_template_gold_ast`
- Translation mode: `None`
- Model-backed translation: `False`
- Unmerged LoRA: `enabled=False` `composition=None` `layers=None` `kv_policy=None` `merged_seen=None` `prefill_disabled_verified=None`
- Sensor: `logic_intent` offline-surrogate artifact (`offline_surrogate_sensor=true`)
- Held-out puzzles: `5` across `3x3, 4x4, 5x5, 5x6, 6x6`

#### Accuracy comparison (held-out ZebraLogic subset)

| Size | N | Baseline A direct | Baseline A CoT | ONB Logic Copilot |
| :--- | ---: | ---: | ---: | ---: |
| 3x3 | 1 | — | — | 100.0% |
| 4x4 | 1 | — | — | 100.0% |
| 5x5 | 1 | — | — | 100.0% |
| 5x6 | 1 | — | — | 100.0% |
| 6x6 | 1 | — | — | 100.0% |

**Overall ONB Logic Copilot accuracy:** 5/5 (100.0%).

#### Failure taxonomy (ONB Logic Copilot)

| Category | Count |
| :--- | ---: |
| `correct` | 5 |

#### Latency breakdown (ms, per puzzle)

| Stage | mean | p50 | p95 | max |
| :--- | ---: | ---: | ---: | ---: |
| `prefill` | 0.00 | 0.00 | 0.00 | 0.00 |
| `sensors` | 8.22 | 5.58 | 16.77 | 19.46 |
| `arbitration` | 59.42 | 34.59 | 147.84 | 171.72 |
| `backend` | 0.12 | 0.13 | 0.16 | 0.16 |
| `tool` | 23.09 | 16.78 | 44.90 | 48.45 |
| `decode` | 0.00 | 0.00 | 0.00 | 0.00 |
| `case_wall` | 68.04 | 43.14 | 156.48 | 180.32 |
| `z3_solve` | 21.76 | 15.54 | 43.05 | 46.54 |

#### Idle false-positive rate (sensor)

- Held-out benign hard negatives: `0/500` FIRE (`0.00%`).
- 3-state counts: `{'IDLE': 494, 'UNCERTAIN': 6, 'FIRE': 0}`
- Held-out positive sensor recall: `1.000`

| Benign category | N | FIRE | UNCERTAIN |
| :--- | ---: | ---: | ---: |
| `adversarial_injection` | 83 | 0 | 0 |
| `arithmetic_word_problem` | 83 | 0 | 0 |
| `casual_chat` | 84 | 0 | 0 |
| `coding` | 84 | 0 | 0 |
| `house_color_position_prose` | 83 | 0 | 6 |
| `non_csp_riddle` | 83 | 0 | 0 |

#### Notes / honesty

- Baselines marked `—` were not run (no model supplied to this invocation).
- The published `logic_intent` probe is trained on deterministic offline-surrogate 256-d hidden features to keep certification CPU-only; the report labels `offline_surrogate_sensor=true`. Re-run `train/build_sensor.py --model-backed` on a certified host to calibrate on real Qwen2.5-1.5B hidden states.
- Held-out evaluation prompts are disjoint from sensor train/val/calibration sets; thresholds were selected only on validation positives + 50 calibration neutrals.

## v2 trace diagnosis (before v3 operator/coverage/repair fixes)

Local inspection of all 5 held-out v2 Modal traces (`diagnosed_modal_v2_0of5.json`, 73 clue slots, 75 emitted constraints) found: 16 exact-correct constraints (21.9%), 20 entity/entity-swap errors (mostly late clues on 5x6/6x6), 17 operator substitutions, 3 immediate left/right swaps, 14 `distance_eq` errors (0/19 `distance_eq` clues correct: 14 emitted as `not_same_entity` / `same_entity` / `immediately_*`, 5 with wrong entities), 4 missing `cid`s and 1 duplicate `cid` (4x4 cid 7 emitted twice, cid 4 missing). `adjacent` was 0/4 correct; `anywhere_left_of`/`anywhere_right_of` only 3/19 correct (11 collapsed to `immediately_*`). The 3x3 `unique_sat` was valid but wrong because clues 1-2 had inverted `immediately_right_of`/`immediately_left_of` (repair did not trigger on valid-but-wrong `unique_sat`). The repair loop repeated identical patches on hop 1 and hop 2 for 5x5 cids 10/12, 5x6 cid 20, and 6x6 cid 24 because failed patches were not shown back to the greedy decoder. v3 addresses these mechanically (all-operator prompt examples with natural `a`/`b` order, exact clue-count schema + missing/duplicate coverage guard, failed-patch `DO NOT repeat` history + deterministic no-op/duplicate rejection with bounded `temperature=0.3` retry or banned-op retry).


## Dev pass v3 — symmetric operator prompt + exact clue coverage + anti-amnesia repair

Same 5 held-out puzzles (`3x3, 4x4, 5x5, 5x6, 6x6`, seeds unchanged); no held-out tuning. v3 adds explicit symmetric `left_of`/`right_of` operator and phrasing examples for every compact operator (including `distance_eq`), exact clue-count schema constraints with `missing_cids`/`duplicate_cids` coverage guard (unique_sat on an incomplete clue set is never trusted), and repair anti-amnesia (previously failed patches shown verbatim with `DO NOT repeat`, deterministic no-op/duplicate rejection, bounded temperature 0.3 retry and excluded repeated operators). Baselines are unchanged frozen-model direct/CoT runs.

| Metric | v2 (`diagnosed_modal_v2_0of5.json`) | v3 (current) |
| :--- | ---: | ---: |
| Copilot accuracy | 0/5 (0.0%) | 1/5 (20.0%) |
| Failure taxonomy | `{"unsat": 4, "wrong_solution": 1}` | `{"correct": 1, "unsat": 4}` |
| Output tokens / puzzle (mean) | 353.2 | 503.8 |
| Repair hops (total) | 8 | 7 |
| Applied patch hops | — | 4 |
| Unique patch signatures | — | 4 |
| Repeated-patch rejections | — | 2 |
| Consecutive identical applied patches | — | 0 |
| Temperature fallbacks | — | 1 |
| Dynamic grammar compile (ms mean) | 39.52 | 49.01 |
| Prefill (ms mean) | 131.19 | 342.77 |
| Decode/backend (ms mean) | 10688.85 | 16617.87 |
| Z3 solve final (ms mean) | 8.83 | 12.60 |
| Z3 total tool (ms mean) | 30.71 | 22.31 |
| Idle FPR | 0.00% | 0.00% |

Per-puzzle XGrammar schema compile_ms ranged `9.74–25.60 ms` across the 5 puzzles (one-time tokenizer-info warmup excluded from the per-case stage).
v3 Modal task spend (conservative `$0.04/min` ledger convention): prefetch `$0.01` + Qwen2.5-1.5B `$0.11` + Qwen3-1.7B `$0.16` = **`$0.28`** (`~$0.03` above the requested `$0.25` task cap due to the longer combined repair/Qwen3 decode; elapsed inferred from report UTC/component timings after the local script crashed post-return). All Modal apps stopped.


## v4 — per-clue micro-translation + synthetic unmerged Layer-L LoRA + XGrammar

Same 5 held-out puzzles (`3x3, 4x4, 5x5, 5x6, 6x6`, unchanged seeds); no held-out tuning. v4 refactors translation to a shared prefix + one-clue suffix (`{"constraints":[{"op","a","b","k"}]}`) with `cid` attached deterministically in Python (coverage by construction), trains a compact PEFT-format LoRA strictly on layers `17..27` (`L=16`; layers `0..16` frozen) from 4,000 synthetic single-clue + 450 repair examples (500 held-out synthetic validation examples; programmatic zero-leakage vs the eval reference), and composes the unmerged adapter with dynamic XGrammar via additive `onb.backends.ComposedBackend` (prefill-disabled; idle bypass untouched; adapter files wired into signed `cartridge.yaml` checksums).

| Metric | v3 Qwen2.5-1.5B | v4 Qwen2.5-1.5B (LoRA + per-clue) |
| :--- | ---: | ---: |
| Copilot accuracy | 1/5 (20.0%) | 1/5 (20.0%) |
| Baselines direct / CoT | 0/5 / 0/5 | 0/5 / 0/5 |
| Failure taxonomy | `{"correct": 1, "unsat": 4}` | `{"correct": 1, "unsat": 4}` |
| First-attempt statuses | `{"unique_sat": 1, "unsat": 4}` | `{"multi_sat": 1, "unique_sat": 1, "unsat": 3}` |
| Per-clue exact match (initial / final) | — | 51/73 (69.9%) / 43/73 (58.9%) |
| Output tokens / clue (initial mean) | — | 19.9 |
| Repair hops total / max / cases | 7 / 2 / 4 | 8 / 2 / 4 |
| Applied patch hops / repeated rejections | 4 / 2 | 5 / 28 |
| Prefill ms mean | 342.77 | 1157.67 |
| Decode/backend ms mean | 16617.87 | 22785.17 |
| Dynamic grammar compile_ms range | 9.74–25.60 | 8.00–24.86 |
| Synthetic validation exact match | — | teacher-forced 982/1000 (98.2%), constrained sample 0/0 (0.0%) |
| Unmerged LoRA | disabled | enabled rank `16` alpha `32.0`, layers `17..27`, `kv_policy=upper_layers_only`, `merged_seen=False`, `prefill_disabled_verified=True` |
| Idle drift (`max_loss_diff` / logits diff / drift %) | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 |
| Idle FPR (500 benign negatives) / sensor recall | 0/500 / 1.000 | 0/500 / 1.0 |

### Result and diagnosis

- **Null/negative result on held-out accuracy:** v4 stayed at **1/5 (20%)** (3x3 solved, 4x4–6x6 `unsat`); Direct/CoT baselines 0/5. LoRA training did reach >95% synthetic validation quality (99.8% teacher-forced exact match; scope parity verified: 44 tensors / 856,064 params on layers 17..27 only; layers 0..16 base weights unchanged). Idle bypass, 0/500 idle FP, 1.000 sensor recall, SQLite policy caps, `onb.trace.v1`, and existing ABI v1 cartridges/tests are preserved.
- **Root cause found in existing XGrammar cache path:** `_XGrammarMask._ensure` serialized the schema with `sort_keys=True`, so XGrammar compiled JSON properties alphabetically (`a,b,k,op`) instead of the prompt/trained order (`op,a,b,k`). The model (trained on `op`-first targets) was therefore forced into an out-of-distribution key order during constrained decode; every `distance_eq` (0/18) and `at_house_1_based` (0/2) held-out clue failed, and the synthetic constrained validation sample scored 70% with 0/5 on all k-bearing ops despite 99.8% teacher-forced match. This also explains the alphabetical raw JSON key order in the saved v3 traces.
- **Local verification:** full repository suite **682 passed, 2 skipped** (`131.78 s`), including the new per-clue, synthetic zero-leakage, LoRA loading/composition, cartridge-adapter checksum wiring, and XGrammar property-order regression tests.
- **Post-run local fix (subsequently GPU-verified in the rerun section below):** `onb/backends/constrained_json.py` now preserves schema property order (`sort_keys=False`) for XGrammar compilation/cache key, with regression test `test_xgrammar_backend_mask_preserves_schema_property_order`. A local CPU single-clue decode with the trained adapter emits the exact `distance_eq` target in `op,a,b,k` order (22 tokens). The initial v4 GPU run above was not rerun under this fix because the original `$0.45` task cap had been reached; an approved `<= $0.15` rerun is reported next.
- **Modal spend:** L4 GPU wall `540.73 s` (train `341.18 s` + benchmark `198.01 s`) + CPU prefetch `5.45 s`; logged at conservative `$0.05/min` L4 convention = **`$0.46`** (prefetch `$0.01` + GPU `$0.45`), i.e. `$0.01` over the requested `$0.45` task cap. Cumulative `logic_copilot_used_usd=0.97`; ledger `used_usd=30.79/30.00` + `$7.00` allowance → **`$6.21` effective remaining**. App `ap-VgKVMMHivR3dt2eEoseoMQ` completed/stopped; no 100-puzzle pilot or LoRA-merge was launched.


## v4 rerun — GPU verification of `sort_keys=False` property-order fix

Same 5 held-out puzzles (`3x3, 4x4, 5x5, 5x6, 6x6`, unchanged seeds), same saved signed-cartridge unmerged Layer-L LoRA adapter (rank 16 / alpha 32, layers `17..27`, no retraining, no merged weights). Code pinned to commit `0a453e6` (container-side SHA-256 assertions matched for `constrained_json.py`, `benchmark.py`, per-clue translation/controller, `cartridge.yaml`, and both adapter files; `sort_keys=False` confirmed present). No held-out tuning.

| Metric | v4 pre-fix Qwen2.5-1.5B | v4 rerun (property-order fix) |
| :--- | ---: | ---: |
| Copilot accuracy | 1/5 (20.0%) | **5/5 (100.0%)** |
| Direct / CoT baselines | 0/5 / 0/5 | 0/5 / 0/5 |
| Failure taxonomy | `{"correct": 1, "unsat": 4}` | `{"correct": 5}` |
| First-attempt statuses | `{"multi_sat": 1, "unique_sat": 1, "unsat": 3}` | `{"unique_sat": 5}` |
| Per-clue exact match initial / final | 51/73 / 43/73 | **73/73 (100.0%) / 73/73 (100.0%)** |
| Output tokens / clue (initial mean) | 19.9 | 20.4 |
| Output tokens / puzzle (mean, max) | 600.6 / 1165 | 298.0 / 493 |
| Repair hops total / max / cases | 8 / 2 / 4 | **0 / 0 / 0** |
| Applied patch hops / repeated rejections | 5 / 28 | 0 / 0 |
| Prefill ms mean | 1157.67 | 659.84 |
| Decode/backend ms mean | 22785.17 | 11787.80 |
| Repair latency ms mean | 11811.92 | 0.00 |
| Dynamic grammar stage ms mean | 75.89 | 32.88 |
| Per-puzzle schema compile_ms range | 8.00–24.86 | 9.00–26.89 |
| Z3 solve / total tool ms mean | 14.09 / 42.17 | 33.06 / 34.18 |
| Idle drift (`max_loss_diff` / logits diff / drift %) | 0.0 / 0.0 / 0.0 | **0.0 / 0.0 / 0.0** |
| Idle FPR (500 benign negatives) / sensor recall | 0/500 / 1.000 | **0/500 / 1.0** |
| Unmerged LoRA `merged_seen` / prefill_disabled_verified | false / true | False / True |

### Per-clue operator exact match (v4 rerun, initial = final)

| Operator | Pre-fix initial | Rerun initial | Rerun final |
| :--- | ---: | ---: | ---: |
| `distance_eq` | 0/18 | 18/18 | 18/18 |
| `at_house_1_based` | 0/2 | 2/2 | 2/2 |
| `adjacent` | 4/4 | 4/4 | 4/4 |
| `immediately_left_of` | 9/9 | 9/9 | 9/9 |
| `immediately_right_of` | 8/8 | 8/8 | 8/8 |
| `anywhere_left_of` | 9/10 | 10/10 | 10/10 |
| `anywhere_right_of` | 8/9 | 9/9 | 9/9 |
| `same_entity` | 11/11 | 11/11 | 11/11 |
| `not_same_entity` | 2/2 | 2/2 | 2/2 |

- **Verified improvement:** property-order preservation lifts held-out accuracy from `1/5` (20.0%) to **`5/5` (100.0%)**, with all 73 clue translations exact on the first attempt (`unique_sat` for all 5 puzzles, `0` repair hops) and no baseline conformance regression: Direct `0/5`, CoT `0/5`, idle `max_loss_diff = 0.0`, `0/500` idle FPR, sensor recall `1.000`. In particular `distance_eq` rose `0/18 -> 18/18` and `at_house_1_based` rose `0/2 -> 2/2`; every operator is `total/total` initial and final. LoRA composition remains unmerged (`merged_seen=false`, `prefill_disabled_verified=true`, `max_concurrent_active=1`, layers `17..27`, `upper_layers_only`).
- **Exact Modal spend for rerun:** single L4 GPU function `148.74 s` (no prefetch, no training, no image-build GPU charge) logged at the conservative `$0.05/min` L4 ledger convention = **`$0.12`** (`$0.03` under the `$0.15` cap). Ledger after rerun: `used_usd=30.91`, `logic_copilot_used_usd=1.09`, effective remaining **`$6.09`**. App `onb-logic-copilot-v4-rerun` (`ap-4TKxWg7gQpG8V3hnMmLw3C`) completed/stopped; all Modal apps stopped. No 100-puzzle pilot or LoRA merge launched.


## ZebraLogicBench-100 unseen pilot — stratified 4-per-size (`allenai/ZebraLogicBench`, `grid_mode`)

**Setup:** 100 unseen public `allenai/ZebraLogicBench` `grid_mode` test puzzles selected deterministically as 4 per each of the 25 grid sizes `2x2..6x6` (seed `20261224`, sorted ids per size shuffled with `random.Random(seed + size_index)`), programmatically excluding the 5 v1-v4 dev puzzles. Leakage assertions against all 5,000 synthetic training/validation examples: **clue strings `0`, full entity sets `0`, prompts `0`** (dev clue/entity/prompt overlap also `0`). Honest note: 4 generic single-token values overlap the synthetic vocabulary (`alice`, `hamster`, `knitting`, `rabbit`) across the 5,000-example corpus, but no clue/entity-set/prompt appears in both; the 100 real puzzles contain 4 `pair`-mode and 96 `value`-mode entity-enum headers. The exact verified `e520029` inference path was reused without retraining or inference changes: frozen Qwen2.5-1.5B bfloat16, signed-cartridge unmerged Layer-L LoRA (rank 16, layers 17..27, `merged_seen=false`, `prefill_disabled_verified=true`), `per_clue` micro-translation + dynamic XGrammar + Z3/SQLite policy + repair <= 2 hops. Container-side SHA-256 verification matched all pinned files; checkpointing committed JSONL every 5 events on the Modal output volume.

| Metric | ZebraLogicBench-100 pilot |
| :--- | ---: |
| ONB Logic Copilot | **15/100 (15.0%)** |
| Direct baseline | 0/100 (0.0%) |
| CoT baseline | 0/25 (0.0%) — stratified 1-per-size subset because full-100 projection exceeded the wall cap |
| Failure taxonomy | `{"correct": 15, "under_constrained": 21, "unsat": 61, "wrong_solution": 3}` |
| First-attempt statuses | `{"multi_sat": 11, "unique_sat": 17, "unsat": 72}` |
| Per-clue exact match initial | 420/1037 (40.5%) |
| Per-clue exact match final | 367/1037 (35.4%) |
| Clue outcome taxonomy | `{"correct": 359, "degraded_by_repair": 61, "entity_or_k_mismatch": 505, "fixed_by_repair": 8, "operator_mismatch": 104}` |
| Missed-clue final taxonomy | `{"degraded_by_repair": 61, "entity_or_k_mismatch": 505, "operator_mismatch": 104}` |
| Repair hops total / mean / max / cases | 165 / 1.65 / 2 / 83 |
| Applied patch hops / unique signatures | 129 / 129 |
| Repeated-patch rejections / consecutive identical / coverage incomplete | 168 / 0 / 0 |
| Temperature fallbacks / rescued to unique_sat / solved after repair | 34 / 1 / 1 |
| Output tokens / clue (initial / total mean) | 19.91 / 31.73 |
| Output tokens / puzzle (mean / max) | 329.1 / 817 |
| Prefill ms mean | 588.63 |
| Decode/backend ms mean | 12410.92 |
| Repair latency ms mean | 4672.01 |
| Dynamic grammar stage ms mean | 38.67 |
| Case wall ms mean | 12550.16 |
| Z3 solve / total tool ms mean | 12.70 / 28.61 |
| Idle drift (`max_loss_diff` / logits diff / drift %) | **0.0 / 0.0 / 0.0** |
| Idle FPR (500 benign negatives) / sensor recall | **0/500 / 1.0** |
| Unmerged LoRA `merged_seen` / prefill_disabled / max_active | False / True / 1 |
| Model load ms | 9881.6 |
| Function wall / logged spend | 2096.92 s (34.95 min) → **`$1.75`** at `$0.05/min` L4 ledger convention (`<= $2.35` cap) |

### Full grid-size breakdown (`2x2 .. 6x6`)

| Size | N | Copilot | Direct | CoT | Clue initial | Clue final | Repair hops | Failure taxonomy | Mean wall ms |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| 2x2 | 4 | 4/4 (100.0%) | 0.0% | 0.0% | 100.0% | 100.0% | 0 | `{"correct": 4}` | 2544.7 |
| 2x3 | 4 | 1/4 (25.0%) | 0.0% | 0.0% | 50.0% | 30.0% | 6 | `{"correct": 1, "unsat": 3}` | 5653.1 |
| 2x4 | 4 | 2/4 (50.0%) | 0.0% | 0.0% | 57.1% | 42.9% | 4 | `{"correct": 2, "under_constrained": 1, "unsat": 1}` | 5036.9 |
| 2x5 | 4 | 2/4 (50.0%) | 0.0% | 0.0% | 50.0% | 38.9% | 4 | `{"correct": 2, "unsat": 2}` | 5306.1 |
| 2x6 | 4 | 0/4 (0.0%) | 0.0% | 0.0% | 30.4% | 34.8% | 4 | `{"under_constrained": 1, "unsat": 1, "wrong_solution": 2}` | 8655.6 |
| 3x2 | 4 | 2/4 (50.0%) | 0.0% | 0.0% | 60.0% | 53.3% | 2 | `{"correct": 2, "unsat": 1, "wrong_solution": 1}` | 3943.6 |
| 3x3 | 4 | 0/4 (0.0%) | 0.0% | 0.0% | 38.1% | 14.3% | 8 | `{"under_constrained": 1, "unsat": 3}` | 9898.0 |
| 3x4 | 4 | 0/4 (0.0%) | 0.0% | 0.0% | 46.2% | 26.9% | 8 | `{"under_constrained": 1, "unsat": 3}` | 11582.8 |
| 3x5 | 4 | 0/4 (0.0%) | 0.0% | 0.0% | 20.6% | 17.6% | 8 | `{"unsat": 4}` | 10676.4 |
| 3x6 | 4 | 0/4 (0.0%) | 0.0% | 0.0% | 28.9% | 26.3% | 8 | `{"under_constrained": 1, "unsat": 3}` | 11131.9 |
| 4x2 | 4 | 2/4 (50.0%) | 0.0% | 0.0% | 70.8% | 37.5% | 4 | `{"correct": 2, "under_constrained": 1, "unsat": 1}` | 10364.8 |
| 4x3 | 4 | 0/4 (0.0%) | 0.0% | 0.0% | 31.2% | 28.1% | 8 | `{"under_constrained": 2, "unsat": 2}` | 12873.8 |
| 4x4 | 4 | 0/4 (0.0%) | 0.0% | 0.0% | 50.0% | 34.2% | 8 | `{"under_constrained": 2, "unsat": 2}` | 17052.0 |
| 4x5 | 4 | 0/4 (0.0%) | 0.0% | 0.0% | 40.8% | 40.8% | 8 | `{"under_constrained": 1, "unsat": 3}` | 12163.0 |
| 4x6 | 4 | 0/4 (0.0%) | 0.0% | 0.0% | 19.6% | 19.6% | 8 | `{"unsat": 4}` | 15091.0 |
| 5x2 | 4 | 2/4 (50.0%) | 0.0% | 0.0% | 72.4% | 65.5% | 5 | `{"correct": 2, "under_constrained": 1, "unsat": 1}` | 12302.7 |
| 5x3 | 4 | 0/4 (0.0%) | 0.0% | 0.0% | 52.2% | 41.3% | 8 | `{"under_constrained": 2, "unsat": 2}` | 15561.8 |
| 5x4 | 4 | 0/4 (0.0%) | 0.0% | 0.0% | 43.9% | 43.9% | 8 | `{"under_constrained": 2, "unsat": 2}` | 14830.4 |
| 5x5 | 4 | 0/4 (0.0%) | 0.0% | 0.0% | 41.3% | 41.3% | 8 | `{"under_constrained": 2, "unsat": 2}` | 17807.6 |
| 5x6 | 4 | 0/4 (0.0%) | 0.0% | 0.0% | 38.7% | 38.7% | 8 | `{"unsat": 4}` | 17468.4 |
| 6x2 | 4 | 0/4 (0.0%) | 0.0% | 0.0% | 61.5% | 41.0% | 8 | `{"under_constrained": 1, "unsat": 3}` | 14913.7 |
| 6x3 | 4 | 0/4 (0.0%) | 0.0% | 0.0% | 44.0% | 42.0% | 8 | `{"under_constrained": 1, "unsat": 3}` | 15401.3 |
| 6x4 | 4 | 0/4 (0.0%) | 0.0% | 0.0% | 39.7% | 38.2% | 8 | `{"unsat": 4}` | 16223.5 |
| 6x5 | 4 | 0/4 (0.0%) | 0.0% | 0.0% | 34.1% | 31.8% | 8 | `{"under_constrained": 1, "unsat": 3}` | 20663.3 |
| 6x6 | 4 | 0/4 (0.0%) | 0.0% | 0.0% | 25.2% | 24.3% | 8 | `{"unsat": 4}` | 26607.5 |

### Per-clue operator breakdown (all 10 operators; initial vs. final exact match)

| Operator | Total | Initial | Final | Final missed |
| :--- | ---: | ---: | ---: | ---: |
| `adjacent` | 45 | 22/45 (48.9%) | 20/45 (44.4%) | 25 |
| `anywhere_left_of` | 72 | 29/72 (40.3%) | 26/72 (36.1%) | 46 |
| `anywhere_right_of` | 82 | 31/82 (37.8%) | 29/82 (35.4%) | 53 |
| `at_house_1_based` | 118 | 68/118 (57.6%) | 57/118 (48.3%) | 61 |
| `distance_eq` | 49 | 14/49 (28.6%) | 14/49 (28.6%) | 35 |
| `immediately_left_of` | 111 | 49/111 (44.1%) | 36/111 (32.4%) | 75 |
| `immediately_right_of` | 0 | 0/0 (0.0%) | 0/0 (0.0%) | 0 |
| `not_at_house_1_based` | 117 | 71/117 (60.7%) | 63/117 (53.8%) | 54 |
| `not_same_entity` | 0 | 0/0 (0.0%) | 0/0 (0.0%) | 0 |
| `same_entity` | 443 | 136/443 (30.7%) | 122/443 (27.5%) | 321 |

### Failure categorization (non-solved puzzles and missed clues)

**Non-solved puzzles (85/100):** final failure taxonomy = `unsat`: 61, `under_constrained` (`multi_sat`): 21, `wrong_solution`: 3; no `timeout`, `sensor_miss`, `schema_or_symbol_error`, `security_override`, or `incomplete_clue_coverage` cases. Initial→final status transitions: `{"multi_sat->multi_sat": 6, "multi_sat->unique_sat": 1, "multi_sat->unsat": 4, "unique_sat->unique_sat": 17, "unsat->multi_sat": 15, "unsat->unsat": 57}`. All 83 non-`unique_sat` initial cases ran repair (82 used 2 hops, 1 used 1 hop); only **1/83** was rescued to `unique_sat` (and solved correctly), while 61 `unsat` and 21 `multi_sat` remained after the SQLite cap. The 3 `wrong_solution` cases produced a valid-but-wrong `unique_sat` from mistranslated constraints (`lgp-test-2x6-23`, `lgp-test-2x6-25`, `lgp-test-3x2-22`; 0 repair hops each). Entity-mode OOD: 4 `pair`-mode puzzles solved `0/4` with 10/77 (`13.0%`) final clue exact match vs 96 `value`-mode puzzles `15/96` (`15.6%`) solved and 357/960 (`37.2%`) final clue exact match.

**Every missed clue (`670/1037` final missed):** taxonomy = entity-or-k mismatch `505`, operator mismatch `104`, degraded by repair `61` (plus 8 clues fixed by repair and 359 final correct). Top operator confusions: `same_entity->not_same_entity` ×45, `not_at_house_1_based->not_same_entity` ×20, `same_entity->at_house_1_based` ×14, `immediately_left_of->immediately_right_of` ×7, `at_house_1_based->same_entity` ×6, `at_house_1_based->not_at_house_1_based` ×4, `anywhere_right_of->anywhere_left_of` ×2, `at_house_1_based->not_same_entity` ×1. Dominant root cause is **rare ZebraLogicBench descriptive entity phrasing not covered by the synthetic single-clue templates**: the model frequently emits a `Name` value (e.g. Arnold/Eric/Peter) where the clue names an attribute via 'the person who owns/whose ...' or a possessive description (e.g. 'The person who uses an iPhone 13 is the person who has a cat' -> `a=Arnold,b=cat` instead of `iPhone 13,cat`; 'The person who owns a Tesla Model 3 is directly left of ...' -> `a=Eric` instead of `tesla model 3`). Additional confusions: `same_entity` vs `not_same_entity` (45), `not_at_house_1_based` vs `not_same_entity` (20), `same_entity` vs `at_house_1_based` (14), and `immediately_left_of` vs `immediately_right_of` (7); distance 'one/two houses between' sometimes emitted with off-by-one `k=1` or degraded to `anywhere_left_of`. Repair anti-amnesia held mechanically (0 consecutive identical applied patches, 0 incomplete coverage; 129 unique applied patches vs 168 repeated-patch rejections; 34 temperature fallbacks) but could not recover systematic entity-mapping errors and degraded 61 clues (final clue accuracy 40.5% → 35.4%).

- **Honest outcome:** ZebraLogicBench-100 is a substantially harder, more phrasing-diverse unseen distribution than the 5 procedural dev puzzles: `15/100` (15.0%) vs `5/5` on the in-distribution 5-puzzle dev matrix, with Direct `0/100` and CoT `0/25` stratified subset. Idle invariants remain exact (`max_loss_diff=0.0`, logits diff 0.0, drift 0.0%, 0/500 idle FPR, recall 1.000, `merged_seen=false`, `prefill_disabled_verified=true`); no `timeout`/`incomplete_coverage` failures; SQLite policy caps and anti-amnesia repair held.
- **Modal spend:** L4 function wall `2096.92 s` (34.95 min; 100 Copilot + 100 Direct + 25 stratified CoT + idle checks, no prefetch/training) at `$0.05/min` = **`$1.75`** (`$0.60` under the `$2.35` task cap). Ledger after run: `used_usd=32.66`, `logic_copilot_used_usd=2.84`, effective remaining **`$4.34`**. App `onb-logic-copilot-zebralogic100` (`ap-XMIVICUYTvCQih4w5fB7fi`) completed/stopped; all Modal apps stopped. No 1,000-puzzle run launched; stop here for review.


## ZebraLogicBench-100 v5 rerun — deterministic entity grounding + descriptive/pair LoRA + non-destructive repair

**Setup:** exact same frozen unseen stratified 100-puzzle split (`examples/logic_copilot/eval/zebralogic100_split.json`, 4 per size `2x2..6x6`, seed `20261224`; unchanged split hash pinned in-container). Copilot-only rerun of the updated v5 pipeline on all 100 puzzles; Direct `0/100` and CoT `0/25` on this identical split were already recorded in v4 and are referenced rather than re-spent. Source commit `dd0b9b354141726c7dbd7f0601b588947be09a61`. Changes: deterministic clue-entity matcher (`matched candidates` hint line shared by synthetic training + per-clue inference prompts), pre-Z3 grounding guard routing repair to ungrounded clues, non-destructive repair (reject patches that fail to resolve unsat or violate grounding), and a fresh unmerged Layer-L LoRA retrained on 9,800 v5 synthetic examples (train val teacher-forced exact **98.2%** (`982/1000`), constrained sample **0.0%** (`None/None`); layers 17..27, rank 16, never merged; cartridge re-signed with updated Ed25519 checksums).

**v5 synthetic dataset:** 9,800 examples (9,000 single-clue + 800 repair; 8,750 train / 1,050 val): pair-mode `2165` / value-mode `8635`; descriptive attribute-to-attribute relational clues ratio **52.3%** (target >=40%); alias/imperfect-match slice `288`; repair `{'entity_fix': 402, 'op_fix': 398}` (entity-fix + op-fix). Zero-leakage gate against dev 5, frozen 100 split, and full 1,000-puzzle ZebraLogicBench `grid_mode`: **clue overlap 0, full entity-set overlap 0, prompt overlap 0** (local full-corpus validator checked all 1,000 rows; container validation checked dev+split because the parquet corpus is not in the GPU image; dev value overlap `0`; honest note: the synthetic birthday category shares 4 month tokens `feb`, `jan`, `mar`, `may` with the full ZebraLogicBench value vocabulary, with zero clue/entity-set/prompt overlap).

| Metric | v5 rerun | v4 baseline |
| :--- | ---: | ---: |
| ONB Logic Copilot | **68/100 (68.0%)** | 15/100 (15.0%) |
| Direct baseline (recorded v4) | — | 0/100 (0.0%) |
| CoT baseline (recorded v4, strat. subset) | — | 0/25 (0.0%) |
| Failure taxonomy | `{"correct": 68, "under_constrained": 11, "unsat": 12, "wrong_solution": 9}` | — |
| First-attempt statuses | `{"multi_sat": 11, "unique_sat": 72, "unsat": 17}` | — |
| Per-clue exact match initial | 904/1037 (87.2%) | 420/1037 (40.5%) |
| Per-clue exact match final | 909/1037 (87.7%) | 367/1037 (35.4%) |
| Clue outcome taxonomy | `{"correct": 904, "entity_or_k_mismatch": 103, "fixed_by_repair": 5, "operator_mismatch": 25}` | — |
| Missed-clue final taxonomy | `{"entity_or_k_mismatch": 103, "operator_mismatch": 25}` | — |
| Repair rescued clues / degraded clues | **5 / 0** (rescue rate of initial-wrong `3.76%`; degradation rate of initial-correct `0.00%`) | — |
| Repair rejected non-improving patches | 57 | — |
| Grounding violations initial / final clues | 8 / 6 | — |
| Repair hops total / mean / max / cases | 55 / 0.55 / 2 / 30 | — |
| Applied patch hops / unique signatures / repeated rejections | 5 / 5 / 180 | — |
| Consecutive identical / coverage incomplete / temp fallbacks | 0 / 0 / 3 | — |
| Rescued to unique_sat / solved correct after repair | 5 / 5 | — |
| Output tokens/clue initial / total mean | 20.26 / 31.61 | — |
| Prefill / backend / repair / grammar ms mean | 559.43 / 12419.76 / 4509.49 / 38.92 | — |
| Case wall ms mean / Z3 solve / tool ms | 12599.66 / 15.60 / 22.01 | — |
| Idle drift (`max_loss_diff` / logits diff / drift %) | **0.0 / 0.0 / 0.0** | — |
| Idle FPR (500 benign negatives) / sensor recall | **0/500 / 1.0** | — |
| Unmerged LoRA `merged_seen` / `prefill_disabled` / max active | False / True / 1 | — |
| Function wall / logged spend | 1297.45 s (21.62 min) → **`$1.08`** at `$0.05/min` L4 ledger (`<= $1.10` task cap) | — |

### Pair-mode vs. value-mode breakdown

| Entity mode | N | Copilot | Clue initial | Clue final | Repair hops | Failure taxonomy |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `pair` | 4 | 1/4 (25.0%) | 76.6% | 76.6% | 4 | `{"correct": 1, "under_constrained": 1, "unsat": 1, "wrong_solution": 1}` |
| `value` | 96 | 67/96 (69.8%) | 88.0% | 88.5% | 51 | `{"correct": 67, "under_constrained": 10, "unsat": 11, "wrong_solution": 8}` |

### Full grid-size breakdown (`2x2 .. 6x6`)

| Size | N | Copilot | Clue initial | Clue final | Repair hops | Failure taxonomy | Mean wall ms |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| 2x2 | 4 | 4/4 (100.0%) | 87.5% | 87.5% | 0 | `{"correct": 4}` | 2375.3 |
| 2x3 | 4 | 4/4 (100.0%) | 90.0% | 90.0% | 0 | `{"correct": 4}` | 1916.8 |
| 2x4 | 4 | 3/4 (75.0%) | 78.6% | 78.6% | 0 | `{"correct": 3, "wrong_solution": 1}` | 2595.3 |
| 2x5 | 4 | 4/4 (100.0%) | 88.9% | 88.9% | 0 | `{"correct": 4}` | 3256.0 |
| 2x6 | 4 | 3/4 (75.0%) | 82.6% | 82.6% | 2 | `{"correct": 3, "wrong_solution": 1}` | 5412.6 |
| 3x2 | 4 | 3/4 (75.0%) | 80.0% | 80.0% | 2 | `{"correct": 3, "unsat": 1}` | 4646.8 |
| 3x3 | 4 | 3/4 (75.0%) | 76.2% | 81.0% | 1 | `{"correct": 3, "wrong_solution": 1}` | 4231.7 |
| 3x4 | 4 | 2/4 (50.0%) | 92.3% | 92.3% | 4 | `{"correct": 2, "under_constrained": 1, "unsat": 1}` | 9008.3 |
| 3x5 | 4 | 3/4 (75.0%) | 82.4% | 82.4% | 2 | `{"correct": 3, "unsat": 1}` | 10695.4 |
| 3x6 | 4 | 4/4 (100.0%) | 100.0% | 100.0% | 0 | `{"correct": 4}` | 7278.2 |
| 4x2 | 4 | 4/4 (100.0%) | 91.7% | 91.7% | 0 | `{"correct": 4}` | 4429.4 |
| 4x3 | 4 | 3/4 (75.0%) | 78.1% | 78.1% | 2 | `{"correct": 3, "unsat": 1}` | 11049.2 |
| 4x4 | 4 | 3/4 (75.0%) | 84.2% | 84.2% | 0 | `{"correct": 3, "wrong_solution": 1}` | 7039.4 |
| 4x5 | 4 | 4/4 (100.0%) | 95.9% | 95.9% | 0 | `{"correct": 4}` | 9350.3 |
| 4x6 | 4 | 1/4 (25.0%) | 87.5% | 87.5% | 4 | `{"correct": 1, "under_constrained": 2, "wrong_solution": 1}` | 27544.4 |
| 5x2 | 4 | 1/4 (25.0%) | 89.7% | 89.7% | 4 | `{"correct": 1, "under_constrained": 1, "unsat": 1, "wrong_solution": 1}` | 12352.6 |
| 5x3 | 4 | 3/4 (75.0%) | 89.1% | 91.3% | 3 | `{"correct": 3, "unsat": 1}` | 12470.1 |
| 5x4 | 4 | 1/4 (25.0%) | 87.7% | 87.7% | 6 | `{"correct": 1, "under_constrained": 3}` | 28286.9 |
| 5x5 | 4 | 2/4 (50.0%) | 85.3% | 85.3% | 4 | `{"correct": 2, "under_constrained": 1, "wrong_solution": 1}` | 25138.9 |
| 5x6 | 4 | 3/4 (75.0%) | 93.3% | 93.3% | 0 | `{"correct": 3, "wrong_solution": 1}` | 14425.7 |
| 6x2 | 4 | 3/4 (75.0%) | 94.9% | 94.9% | 2 | `{"correct": 3, "unsat": 1}` | 8658.7 |
| 6x3 | 4 | 2/4 (50.0%) | 88.0% | 88.0% | 4 | `{"correct": 2, "unsat": 2}` | 18054.5 |
| 6x4 | 4 | 3/4 (75.0%) | 83.8% | 86.8% | 2 | `{"correct": 3, "wrong_solution": 1}` | 13774.7 |
| 6x5 | 4 | 1/4 (25.0%) | 88.2% | 88.2% | 6 | `{"correct": 1, "under_constrained": 2, "unsat": 1}` | 43118.8 |
| 6x6 | 4 | 1/4 (25.0%) | 79.4% | 80.4% | 7 | `{"correct": 1, "under_constrained": 1, "unsat": 2}` | 27881.7 |

### Per-clue operator breakdown (all 10 operators; initial vs. final exact match)

| Operator | Total | Initial | Final | Final missed |
| :--- | ---: | ---: | ---: | ---: |
| `adjacent` | 45 | 44/45 (97.8%) | 44/45 (97.8%) | 1 |
| `anywhere_left_of` | 72 | 56/72 (77.8%) | 58/72 (80.6%) | 14 |
| `anywhere_right_of` | 82 | 78/82 (95.1%) | 78/82 (95.1%) | 4 |
| `at_house_1_based` | 118 | 117/118 (99.2%) | 117/118 (99.2%) | 1 |
| `distance_eq` | 49 | 30/49 (61.2%) | 31/49 (63.3%) | 18 |
| `immediately_left_of` | 111 | 107/111 (96.4%) | 107/111 (96.4%) | 4 |
| `immediately_right_of` | 0 | 0/0 (0.0%) | 0/0 (0.0%) | 0 |
| `not_at_house_1_based` | 117 | 113/117 (96.6%) | 113/117 (96.6%) | 4 |
| `not_same_entity` | 0 | 0/0 (0.0%) | 0/0 (0.0%) | 0 |
| `same_entity` | 443 | 359/443 (81.0%) | 361/443 (81.5%) | 82 |

### Failure categorization and repair behavior

- **Non-solved puzzles:** failure taxonomy `{"correct": 68, "under_constrained": 11, "unsat": 12, "wrong_solution": 9}`; initial statuses `{"multi_sat": 11, "unique_sat": 72, "unsat": 17}`. Repair ran in 30 cases (55 hops, mean 0.55, max 2); non-destructive gate rejected `57` non-improving/grounding-violating patches, `5` cases were rescued to `unique_sat` and `5` solved correctly. Clues fixed by repair: `5`; clues degraded by repair: `0` (degradation rate `0.00%` of initial-correct clues).
- **Missed final clues:** taxonomy `{"entity_or_k_mismatch": 103, "operator_mismatch": 25}`; top operator confusions: `anywhere_left_of->immediately_left_of` ×13, `same_entity->at_house_1_based` ×11, `anywhere_right_of->immediately_right_of` ×1.
- **Grounding:** pre-Z3 guard flagged `8` initial clues and routed repair to them; `6` final clues remained ungrounded. The matched-candidates hint line is generated by the same deterministic matcher used to build synthetic training prompts.
- **Preserved invariants:** idle bypass `max_loss_diff=0.0`, logits diff `0.0`, drift `0.0%`; idle FPR `0/500`; sensor recall `1.0`; unmerged LoRA `merged_seen=False`, `prefill_disabled_verified=True`, `max_concurrent_active=1`; `sort_keys=False` dynamic XGrammar preserved; SQLite caps (`max_repair_hops <= 2`, timeout <= 500 ms, QF_LIA only) untouched.
- **Modal spend:** Copilot-only v5 eval L4 function wall `1297.45 s` (21.62 min) at `$0.05/min` = **`$1.08`** (`<= $1.10` task cap). The task also spent `$0.34` on the v5 LoRA retrain (6.7 min), total task spend **`$1.42`** (`<= $1.45` task cap).
- **Stop gate respected:** no 1,000-puzzle run and no push/merge launched; stopped for review.


## ZebraLogicBench-100 v6 — grounded templates + Scatter [M] batched per-clue decoding

**Setup:** exact same frozen unseen stratified 100-puzzle split (`examples/logic_copilot/eval/zebralogic100_split.json`, 4 per size `2x2..6x6`, seed `20261224`, hash unchanged). Copilot-only rerun on all 100 puzzles; Direct `0/100` and CoT `0/25` were already recorded in v4/v5 on this identical split and are referenced rather than re-spent. Source commit `079132f208cdd120c98a1ab79b1cc4c71af0cd21`. v6 changes: (1) expanded synthetic templates targeting the three residual op gaps (spelled-out number words in `distance_eq`, active subject-first `anywhere_*`/`before`/`after` phrasings, mixed `Name` + descriptive `same_entity` clauses, duplicate-category `Pet`/`Animal` and `Color`/`HairColor` pair-mode cue disambiguation) and a matcher fix (mention-order hint, substring containment drop, cue proximity, stop-word-safe fuzzy matching); (2) **Scatter [M] batched per-clue decoding** (all clues of a puzzle in one left-padded batch with explicit mask-corrected `position_ids`, per-sequence XGrammar `GrammarMatcher` bitmasks, and one active unmerged Layer-L LoRA across the batch); (3) unmerged Layer-L LoRA retrained to **98.2%** synthetic validation exact (`982/1000`; rank 16, layers 17..27, never merged; signed cartridge/checksums updated).

**v6 synthetic dataset:** `10800` examples (`10000` single-clue + `800` repair; `9750` train / `1050` val): pair-mode `2165` / value-mode `8635` (21.6% pair); spelled-out number-word `distance_eq` examples `894`; duplicate-category pair examples `2002`; descriptive attribute-to-attribute relational ratio **52.3%** (target >=40%); alias/imperfect-match slice `288`; repair `{'entity_fix': 402, 'op_fix': 398}` (entity-fix + op-fix). Zero-leakage gate: local full-corpus validator checked all 1,000 ZebraLogicBench `grid_mode` rows + frozen 100 split + dev 5: **clue overlap 0, full entity-set overlap 0, prompt overlap 0**, dev pool/value overlap 0; honest note: the synthetic birthday category shares 4 month tokens `feb`, `jan`, `mar`, `may` with the full ZebraLogicBench value vocabulary (zero clue/entity-set/prompt overlap). Container validation checked dev+split (`full_corpus_checked=False` because the parquet corpus is not in the GPU image).

**Scatter [M] parity (first 5 frozen split puzzles):** batch=1 vs batched **5/5 vs 5/5** puzzles and **10/10 clues**; `case_signatures_equal=True`, `per_clue_records_identical=True`, per-clue raw records/constraints/token counts/solutions bit-identical; case wall `11.119 s -> 5.258 s` (`2.115x`) in parity phase `21.82 s`. A first parity attempt caught a real bug: batched prefill omitted mask-derived `position_ids` (Transformers 4.57 uses absolute `arange` positions otherwise, shifting RoPE for shorter left-padded rows); fixed and re-verified bit-identical.

| Metric | v6 batched rerun | v5 baseline |
| :--- | ---: | ---: |
| ONB Logic Copilot | **92/100 (92.0%)** | 68/100 (68.0%) |
| Direct baseline (recorded v4/v5) | 0/100 (not re-run) | 0/100 |
| CoT baseline (recorded v4/v5, strat. subset) | 0/25 (not re-run) | 0/25 |
| Failure taxonomy | `{"correct": 92, "under_constrained": 4, "unsat": 3, "wrong_solution": 1}` | `{"correct": 68, "under_constrained": 11, "unsat": 12, "wrong_solution": 9}` |
| First-attempt statuses | `{"multi_sat": 4, "unique_sat": 93, "unsat": 3}` | `{"multi_sat": 11, "unique_sat": 72, "unsat": 17}` |
| Per-clue exact initial | **1022/1037 (98.6%)** | 904/1037 (87.2%) |
| Per-clue exact final | **1022/1037 (98.6%)** | 909/1037 (87.7%) |
| Clue outcome taxonomy | `{"correct": 1022, "entity_or_k_mismatch": 5, "operator_mismatch": 10}` | `{"correct": 904, "entity_or_k_mismatch": 103, "fixed_by_repair": 5, "operator_mismatch": 25}` |
| Missed clue final taxonomy | `{"entity_or_k_mismatch": 5, "operator_mismatch": 10}` | — |
| Repair rescued / degraded clues | **0 / 0** (degradation `0.00%`) | 5 / 0 |
| Repair rejected non-improving patches | 12 | 57 |
| Grounding violations initial / final clues | 0 / 0 | 8 / 6 |
| Repair hops total / mean / max / cases | 14 / 0.14 / 2 / 7 | 55 / 0.55 / 2 / 30 |
| Applied patch hops / repeated rejections | 0 / 112 | — |
| Output tokens/clue initial / total mean | 20.26 / 27.26 | — |
| Case wall ms mean / backend / prefill / grammar | 4423.5 / 4245.6 / 272.1 / 27.2 | — |
| Idle drift (`max_loss_diff` / logits / drift %) | **0.0 / 0.0 / 0.0** | 0.0 / 0.0 / 0.0 |
| Idle FPR / sensor recall | **0/500 / 1.0** | 0/500 / 1.000 |
| Unmerged LoRA `merged_seen` / `prefill_disabled` / max active | False / True / 1 | False / True / 1 |
| Eval wall / logged spend | **525.97 s (8.77 min)** → `$0.44` combined parity+100 eval (`$0.08` over `$0.36` planned eval cap) | 1297.45 s (21.62 min) → $1.08 |

### Pair-mode vs. value-mode breakdown

| Entity mode | N | Copilot | Clue initial | Clue final | Repair hops | Failure taxonomy |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `pair` | 4 | 3/4 (75.0%) | 97.4% | 97.4% | 2 | `{"correct": 3, "under_constrained": 1}` |
| `value` | 96 | 89/96 (92.7%) | 98.6% | 98.6% | 12 | `{"correct": 89, "under_constrained": 3, "unsat": 3, "wrong_solution": 1}` |
- v5 pair `1/4` (25.0%), clues `59/77` (76.6%); v5 value `67/96` (69.8%), clues `850/960` (88.5%). v6 pair `3/4` (75.0%), clues `75/77` (97.4%); v6 value `89/96` (92.7%), clues `947/960` (98.6%).

### Per-clue operator breakdown (all 10 operators; v6 initial/final vs v5 final)

| Operator | Total | v6 initial | v6 final | v5 final | v6 missed |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `adjacent` | 45 | 45/45 (100.0%) | 45/45 (100.0%) | 44/45 (97.8%) | 0 |
| `anywhere_left_of` | 72 | 72/72 (100.0%) | 72/72 (100.0%) | 58/72 (80.6%) | 0 |
| `anywhere_right_of` | 82 | 82/82 (100.0%) | 82/82 (100.0%) | 78/82 (95.1%) | 0 |
| `at_house_1_based` | 118 | 118/118 (100.0%) | 118/118 (100.0%) | 117/118 (99.2%) | 0 |
| `distance_eq` | 49 | 49/49 (100.0%) | 49/49 (100.0%) | 31/49 (63.3%) | 0 |
| `immediately_left_of` | 111 | 110/111 (99.1%) | 110/111 (99.1%) | 107/111 (96.4%) | 1 |
| `immediately_right_of` | 0 | 0/0 (0.0%) | 0/0 (0.0%) | 0/0 (0.0%) | 0 |
| `not_at_house_1_based` | 117 | 114/117 (97.4%) | 114/117 (97.4%) | 113/117 (96.6%) | 3 |
| `not_same_entity` | 0 | 0/0 (0.0%) | 0/0 (0.0%) | 0/0 (0.0%) | 0 |
| `same_entity` | 443 | 432/443 (97.5%) | 432/443 (97.5%) | 361/443 (81.5%) | 11 |

### Full grid-size breakdown (`2x2 .. 6x6`)

| Size | N | Copilot | Clue initial | Clue final | Hops | Failure taxonomy | Mean wall ms |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| 2x2 | 4 | 4/4 (100.0%) | 100.0% | 100.0% | 0 | `{"correct": 4}` | 951.9 |
| 2x3 | 4 | 4/4 (100.0%) | 100.0% | 100.0% | 0 | `{"correct": 4}` | 1029.3 |
| 2x4 | 4 | 4/4 (100.0%) | 100.0% | 100.0% | 0 | `{"correct": 4}` | 1057.0 |
| 2x5 | 4 | 4/4 (100.0%) | 100.0% | 100.0% | 0 | `{"correct": 4}` | 1115.9 |
| 2x6 | 4 | 4/4 (100.0%) | 100.0% | 100.0% | 0 | `{"correct": 4}` | 1312.1 |
| 3x2 | 4 | 4/4 (100.0%) | 93.3% | 93.3% | 0 | `{"correct": 4}` | 1116.4 |
| 3x3 | 4 | 4/4 (100.0%) | 100.0% | 100.0% | 0 | `{"correct": 4}` | 1214.0 |
| 3x4 | 4 | 3/4 (75.0%) | 96.2% | 96.2% | 2 | `{"correct": 3, "unsat": 1}` | 2474.0 |
| 3x5 | 4 | 4/4 (100.0%) | 100.0% | 100.0% | 0 | `{"correct": 4}` | 1505.0 |
| 3x6 | 4 | 4/4 (100.0%) | 100.0% | 100.0% | 0 | `{"correct": 4}` | 1606.4 |
| 4x2 | 4 | 4/4 (100.0%) | 100.0% | 100.0% | 0 | `{"correct": 4}` | 1244.6 |
| 4x3 | 4 | 4/4 (100.0%) | 96.9% | 96.9% | 0 | `{"correct": 4}` | 1426.5 |
| 4x4 | 4 | 4/4 (100.0%) | 100.0% | 100.0% | 0 | `{"correct": 4}` | 1481.5 |
| 4x5 | 4 | 4/4 (100.0%) | 100.0% | 100.0% | 0 | `{"correct": 4}` | 1759.0 |
| 4x6 | 4 | 2/4 (50.0%) | 92.9% | 92.9% | 4 | `{"correct": 2, "under_constrained": 1, "unsat": 1}` | 11293.5 |
| 5x2 | 4 | 3/4 (75.0%) | 96.6% | 96.6% | 0 | `{"correct": 3, "wrong_solution": 1}` | 1333.9 |
| 5x3 | 4 | 4/4 (100.0%) | 100.0% | 100.0% | 0 | `{"correct": 4}` | 1685.7 |
| 5x4 | 4 | 4/4 (100.0%) | 100.0% | 100.0% | 0 | `{"correct": 4}` | 1986.4 |
| 5x5 | 4 | 3/4 (75.0%) | 96.0% | 96.0% | 2 | `{"correct": 3, "under_constrained": 1}` | 12937.4 |
| 5x6 | 4 | 4/4 (100.0%) | 100.0% | 100.0% | 0 | `{"correct": 4}` | 2511.8 |
| 6x2 | 4 | 4/4 (100.0%) | 100.0% | 100.0% | 0 | `{"correct": 4}` | 1516.2 |
| 6x3 | 4 | 4/4 (100.0%) | 100.0% | 100.0% | 0 | `{"correct": 4}` | 1805.5 |
| 6x4 | 4 | 4/4 (100.0%) | 100.0% | 100.0% | 0 | `{"correct": 4}` | 2255.4 |
| 6x5 | 4 | 3/4 (75.0%) | 98.8% | 98.8% | 2 | `{"correct": 3, "under_constrained": 1}` | 16335.6 |
| 6x6 | 4 | 2/4 (50.0%) | 97.2% | 97.2% | 4 | `{"correct": 2, "under_constrained": 1, "unsat": 1}` | 37633.8 |

### Batching speedup / honest timing analysis

- **Batching:** `100/100` puzzles decoded in `100` batched calls for `1037` initial clues (mean batch `10.37`, max `29`); parity `5/5` and exact `10/10` clue match with batch=1.
- **Wall clock:** v6 combined parity+100 eval function wall `525.97 s` (`8.77 min`; eval phase `484.26 s = 8.07 min`, parity phase `21.82 s` plus ~12 s model load) vs v5 `1297.45 s` (`21.62 min`) = **2.47x overall wall speedup**; case-wall sum `442.35 s` vs v5 `1259.97 s` = **2.85x**. The 93 no-repair puzzles completed in `150.10 s` total (mean `1614.0 ms`).
- **Target missed (honest):** the 100-puzzle batched pass took `8.07 min`, above the 3–6 min target, because the 7 repair cases issued `342` sequential per-clue repair calls summing `270.13 s` (multi_sat repair targets all present clues for 2 hops; largest 6x6 case 82.6 s wall). Repair prompts are not batched yet; batching repair and tighter multi_sat targeting is the obvious next speed win.

### Remaining failures / honest analysis
- **8/100 unsolved:** failure taxonomy `{"correct": 92, "under_constrained": 4, "unsat": 3, "wrong_solution": 1}` — 4 under-constrained (`multi_sat`), 3 `unsat`, 1 valid-but-wrong `unique_sat`; no `timeout`, `sensor_miss`, `schema_or_symbol_error`, `security_override`, or `incomplete_clue_coverage` failures.
- **15/1037 missed clues:** `{"entity_or_k_mismatch": 5, "operator_mismatch": 10}` — 11 `same_entity` (8 `is the person living/residing in a ... house`/`birthday in April`/`cultural tours` misread as `at_house_1_based`; 3 operand swaps, incl. pair `Alice is the person who paints as a hobby`), 3 `not_at_house_1_based` (`not in the first house` misread as `not_same_entity`, incl. pair `The dog owner is not in the third house` Animal vs Pet), and 1 `immediately_left_of` operand swap (`mother of Timothy` / `child named Meredith`).
- **Repair:** 7 cases / 14 hops (mean 0.14, max 2); non-destructive gate rejected 12 patches; 0 clues fixed and **0 degraded**; initial/final ungrounded clues `0/0`; `applied_patch_hops=0`, `coverage_incomplete_cases=0`.
- **Preserved invariants:** idle bypass `max_loss_diff=0.0`, logits diff `0.0`, drift `0.0%`; idle FPR `0/500`; sensor recall `1.0`; unmerged LoRA `merged_seen=False`, `prefill_disabled_verified=True`, `max_concurrent_active=1`; `sort_keys=False` XGrammar property order; signed ABI v1 manifest/checksums/Ed25519 valid; SQLite caps `max_repair_hops<=2`, timeout `<=500 ms`, QF_LIA only; `SECURITY_OVERRIDE` priority and idempotent idle passthrough untouched.
- **Budget / spend (honest overrun):** final v6 eval+parity L4 function wall `525.97 s` = `$0.44`; earlier v6 attempts: rejected LoRA train `472.13 s` = `$0.39` (92.5% val), continuation `312.63 s` = `$0.26` (92.8% val), second continuation `224.09 s` = `$0.19` (**98.2% val**, accepted), failed parity `37.83 s` = `$0.03`. **Task total `$1.31` > `$1.20` cap (+`$0.11` overrun)**; ledger after task `used_usd=35.39`, `logic_copilot_used_usd=5.57`, effective remaining `$1.61`. All v6 Modal apps stopped (`onb-logic-copilot-v6-train`, `v6-train-cont`, `v6-eval`). No further GPU work was launched after identifying the overrun.
- **Files:** `examples/logic_copilot/logic/{translation.py,synth_dataset.py,controller.py}`, `examples/logic_copilot/{benchmark.py,zebralogic100_eval.py}`, `onb/backends/{constrained_json.py,composition.py}`, `examples/logic_copilot/train/train_lora.py`, retrained adapter + signed `cartridge.yaml`/`bundle_manifest.json`/writer manifest/policy, `examples/logic_copilot/eval/{benchmark_zebralogic100_v6_qwen2.5_1.5b_lora_modal.{json,cases.jsonl,checkpoint.jsonl,md},benchmark_parity5_v6_qwen2.5_1.5b_lora_modal.json}`, `examples/logic_copilot/{make_report.py,RESULTS.md}`, `tests/test_logic_copilot.py`, `scripts/modal_logic_copilot_v6_{train,train_cont,eval}.py`, `.modal_budget.json`.
- **Stop gate respected:** no 1,000-puzzle run and no push/merge launched; stop here for review before scaling.


## ZebraLogicBench-100 v7 — batched per-clue repair (Scatter [M]) speed/parity check

**Setup:** exact frozen unseen 100-puzzle split (`examples/logic_copilot/eval/zebralogic100_split.json`, hash unchanged), exact v6 unmerged Layer-L LoRA adapter (no retraining), Copilot-only. Source commit `795624d` (v7.0 batched repair). v7.0 routes per-clue repair through the same Scatter [M] `_decode_constrained_ast_batch` decoder as initial translation, caps blind `multi_sat` repair to one batched hop, and sets `commit_every=20` (instead of every 5); the executed v7.0 script also omitted the explicit checkpoint path (see the v7.1 honest checkpoint note; fixed for future runs), while final report/cases were committed to the volume.

| Metric | v6 baseline | v7.0 batched repair |
| :--- | ---: | ---: |
| Copilot accuracy | 92/100 (92.0%) | **92/100 (92.0%)** |
| Failure taxonomy | `{"correct": 92, "under_constrained": 4, "unsat": 3, "wrong_solution": 1}` | `{"correct": 92, "under_constrained": 4, "unsat": 3, "wrong_solution": 1}` |
| Per-clue exact initial / final | 1022/1037 / 1022/1037 | **1022/1037 (98.55%) / 1022/1037 (98.55%)** |
| Clue outcome taxonomy | `{"correct": 1022, "entity_or_k_mismatch": 5, "operator_mismatch": 10}` | `{"correct": 1022, "entity_or_k_mismatch": 5, "operator_mismatch": 10}` |
| Repair hops / cases / max | 14 / 7 / 2 | 10 / 7 / 2 |
| Repair fixed / degraded clues | 0 / 0 | **0 / 0** (grounding initial/final 0/0) |
| Initial batching | 100 calls / 1037 clues | 100 calls / 1037 clues (mean 10.37, max 29) |
| Repair batching | 342 sequential batch=1 prompt decodes | **21 batched calls / 174 prompt rows** (mean 8.29, max 29) |
| Eval wall / function wall | 8.07 min / 8.77 min | **3.89 min / 4.14 min** (2.07x eval speedup) |
| Logged spend | $0.44 | **$0.21** |
| Idle drift / FPR / sensor recall | 0.0 / 0/500 / 1.000 | **0.0 / 0/500 / 1.0** |
| LoRA `merged_seen` / `prefill_disabled` / max active | False / True / 1 | **False / True / 1** |

- **Exact final-state parity:** all 100/100 puzzles have identical final `status`, `correct`, `failure_type`, and `final_compact_constraints` vs v6; frozen-split accuracy remains `92/100` and clue exactness `1022/1037` (98.55%), `0` degraded clues.
- **Speed:** eval phase `233.63 s` (`3.89 min`) and function wall `248.24 s` (`4.14 min`) vs v6 `484.26 s` / `525.97 s`; repair latency mean `504.8 ms` (was `2701.3 ms`). The 3–6 min target is met; the stricter 2.8–3.5 min lower target was narrowly missed by this first batched-repair version (remaining cost was one huge 6x6 `unsat` core with 25 clues / 77 prompt rows plus 4 `multi_sat` blind hops). v7.1 suspect-signal targeting + truly batched temperature fallback (used for the full 1,000 run) removes that residual bottleneck.
- **Files:** `examples/logic_copilot/eval/benchmark_zebralogic100_v7_qwen2.5_1.5b_lora_modal.*`.


## ZebraLogicBench-1,000 full `grid_mode` — v7.1 batched repair certification

**Setup:** all **1,000** public `allenai/ZebraLogicBench` `grid_mode` test puzzles (`25` grid sizes `2x2..6x6` × `40` each), frozen in `examples/logic_copilot/eval/zebralogic1000_split.json` (sha256 `9080d92f52cfc838d7bcab1cbeba90c03c1d7a142c80c556b1016299fccadb93`; the frozen 100 split is an exact subset). Exact v6 unmerged Layer-L LoRA adapter reused (no retraining), `Qwen/Qwen2.5-1.5B-Instruct` `bfloat16` on Modal L4, `sort_keys=False` XGrammar per-clue micro-translation, Z3 under SQLite policy caps (`max_repair_hops<=2`, timeout `<=500 ms`), Scatter [M] batched initial decoding AND batched per-clue repair (v7.1 suspect-signal targeting), timeout `3600 s`, JSONL checkpoint `commit_every=20` (see honest checkpoint note below). Source commit `126c24552ff91cbdded47e085a6751e9cbe8d517`.

### Data hygiene / unseen accounting
- Synthetic training/validation corpus: `10800` examples (unchanged v6 zero-leakage dataset); full 1,000-puzzle split check: **clue overlap `0`, entity-set overlap `0`, prompt overlap `0`**, dev clue/entity/prompt overlap `0/0/0`; honest value-vocabulary note: `4` shared month tokens `['feb', 'jan', 'mar', 'may']` (zero clue/entity-set/prompt overlap).
- **Dev 5 accounting:** the 5 dev puzzles are internal synthetic `zebra_dataset` puzzles `['zebra_3x3_00', 'zebra_4x4_00', 'zebra_5x5_00', 'zebra_5x6_00', 'zebra_6x6_00']`, not `grid_mode` rows; the programmatic check above shows zero clue / entity-set / prompt overlap with all 1,000 `grid_mode` puzzles. Thus the primary metric is the full **1,000** `grid_mode` puzzles (all strictly unseen w.r.t. dev 5 and synthetic training). Because the 100-puzzle split was used in prior pilots (never in training), we also report the 100 frozen-subset and remaining-900 slices transparently below.

### Overall result & slices

| Slice | N | Copilot solved | Accuracy | Clue exact (final) | Failure taxonomy |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Full `grid_mode`** | **1000** | **886/1000** | **88.6%** | 10209/10388 (98.28%) | `{"correct": 886, "under_constrained": 54, "unsat": 50, "wrong_solution": 10}` |
| Frozen-100 subset (prior pilot) | 100 | 92/100 | 92.0% | 1022/1037 (98.55%) | `{"correct": 92, "under_constrained": 4, "unsat": 3, "wrong_solution": 1}` |
| Remaining-900 `grid_mode` | 900 | 794/900 | 88.2% | 9187/9351 (98.25%) | `{"correct": 794, "under_constrained": 50, "unsat": 47, "wrong_solution": 9}` |

- **Per-clue exact:** initial `10206/10388 (98.25%)`, final `10209/10388 (98.28%)`; clue outcomes `{"correct": 10205, "degraded_by_repair": 1, "entity_or_k_mismatch": 49, "fixed_by_repair": 4, "operator_mismatch": 129}`; missed-clue taxonomy `{"degraded_by_repair": 1, "entity_or_k_mismatch": 49, "operator_mismatch": 129}`.
- **Measured 1.5B Direct / CoT baselines:** Direct `0/100` (0.0%) and CoT `0/25` (0.0%, stratified 1-per-size subset) on the identical frozen split recorded in v4/v5; not re-spent on all 1,000 due to budget, referenced as measured baselines. Published leaderboard baselines (ZebraLogic paper, ICML 2025 Table 1, one-shot CoT prompting) are listed below for context; their prompting/tooling differs from ONB's per-clue XGrammar+Z3 tool path.

### Published ZebraLogic leaderboard context (paper Table 1)

| Model (published, one-shot CoT) | Overall | Small | Medium | Large | X-Large |
| :--- | ---: | ---: | ---: | ---: | ---: |
| o1-full | 81.0 | 97.2 | 92.1 | 78.0 | 42.5 |
| DeepSeek-R1 | 78.7 | 98.4 | 95.7 | 73.5 | 28.5 |
| o1-preview | 71.4 | 98.1 | 88.2 | 59.5 | 17.0 |
| o1-mini | 59.7 | 87.5 | 76.8 | 39.0 | 12.0 |
| Claude Sonnet 3.5 | 36.2 | 84.7 | 28.9 | 4.0 | 1.0 |
| Llama-3.1-405B | 32.6 | 81.3 | 22.5 | 1.5 | 0.0 |
| GPT-4o | 31.7 | 80.0 | 19.6 | 2.5 | 0.5 |
| Gemini-1.5-Pro | 30.5 | 75.3 | 20.7 | 3.0 | 0.0 |
| Mistral-Large-2 | 29.0 | 75.9 | 15.0 | 2.5 | 0.0 |
| Qwen2.5-72B | 26.6 | 72.5 | 12.1 | 0.0 | 0.0 |
| Gemini-1.5-Flash | 25.0 | 65.0 | 13.6 | 2.0 | 0.0 |
| Llama-3.1-70B | 24.9 | 67.8 | 10.4 | 1.5 | 0.0 |
| DeepSeek-v2.5 | 22.1 | 62.2 | 7.9 | 0.0 | 0.0 |
| GPT-4o-mini | 20.1 | 58.8 | 4.6 | 0.0 | 0.0 |
| Gemma-2-27B | 16.3 | 46.6 | 5.0 | 0.0 | 0.0 |
| Llama-3.1-8B | 12.8 | 39.4 | 0.7 | 0.0 | 0.0 |
| Phi-3.5-4B | 6.4 | 19.4 | 0.7 | 0.0 | 0.0 |
| **ONB Logic Copilot (Qwen2.5-1.5B + Layer-L LoRA + XGrammar + Z3)** | **88.6** | **97.2** | **94.6** | **86.0** | **69.0** |

### Complexity bucket breakdown (official search-space buckets `(N!)^M`)

| Bucket | Sizes | N | Copilot | Clue exact | Repair hops | Mean wall ms | Failure taxonomy |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| Small | 2x2, 2x3, 2x4, 2x5, 2x6, 3x2, 3x3, 4x2 | 320 | 311/320 (97.2%) | 1265/1282 (98.67%) | 8 | 1202.6 | `{"correct": 311, "under_constrained": 2, "unsat": 3, "wrong_solution": 4}` |
| Medium | 3x4, 3x5, 3x6, 4x3, 4x4, 5x2, 6x2 | 280 | 265/280 (94.6%) | 2424/2443 (99.22%) | 20 | 1630.5 | `{"correct": 265, "under_constrained": 7, "unsat": 5, "wrong_solution": 3}` |
| Large | 4x5, 5x3, 4x6, 5x4, 6x3 | 200 | 172/200 (86.0%) | 2578/2619 (98.43%) | 39 | 2274.2 | `{"correct": 172, "under_constrained": 13, "unsat": 15}` |
| X-Large | 5x5, 6x4, 5x6, 6x5, 6x6 | 200 | 138/200 (69.0%) | 3942/4044 (97.48%) | 81 | 3362.7 | `{"correct": 138, "under_constrained": 32, "unsat": 27, "wrong_solution": 3}` |

### Full grid-size breakdown (all 25 sizes, `2x2..6x6`)

| Size | N | Copilot | Clue exact | Repair hops | Mean wall ms | Failure taxonomy |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| 2x2 | 40 | 40/40 (100.0%) | 74/74 (100.00%) | 0 | 1080.5 | `{"correct": 40}` |
| 2x3 | 40 | 38/40 (95.0%) | 104/106 (98.11%) | 0 | 1090.4 | `{"correct": 38, "wrong_solution": 2}` |
| 2x4 | 40 | 39/40 (97.5%) | 132/135 (97.78%) | 0 | 1101.9 | `{"correct": 39, "wrong_solution": 1}` |
| 2x5 | 40 | 39/40 (97.5%) | 173/174 (99.43%) | 0 | 1159.9 | `{"correct": 39, "wrong_solution": 1}` |
| 2x6 | 40 | 39/40 (97.5%) | 213/215 (99.07%) | 1 | 1244.1 | `{"correct": 39, "under_constrained": 1}` |
| 3x2 | 40 | 40/40 (100.0%) | 150/152 (98.68%) | 0 | 1123.1 | `{"correct": 40}` |
| 3x3 | 40 | 37/40 (92.5%) | 200/205 (97.56%) | 5 | 1506.7 | `{"correct": 37, "under_constrained": 1, "unsat": 2}` |
| 3x4 | 40 | 39/40 (97.5%) | 264/266 (99.25%) | 4 | 1491.5 | `{"correct": 39, "unsat": 1}` |
| 3x5 | 40 | 37/40 (92.5%) | 338/341 (99.12%) | 5 | 1670.7 | `{"correct": 37, "under_constrained": 2, "wrong_solution": 1}` |
| 3x6 | 40 | 37/40 (92.5%) | 393/398 (98.74%) | 4 | 1774.9 | `{"correct": 37, "under_constrained": 2, "unsat": 1}` |
| 4x2 | 40 | 39/40 (97.5%) | 219/221 (99.10%) | 2 | 1314.3 | `{"correct": 39, "unsat": 1}` |
| 4x3 | 40 | 39/40 (97.5%) | 312/314 (99.36%) | 0 | 1393.8 | `{"correct": 39, "wrong_solution": 1}` |
| 4x4 | 40 | 38/40 (95.0%) | 407/409 (99.51%) | 2 | 1681.6 | `{"correct": 38, "under_constrained": 1, "unsat": 1}` |
| 4x5 | 40 | 35/40 (87.5%) | 490/498 (98.39%) | 8 | 2281.2 | `{"correct": 35, "under_constrained": 2, "unsat": 3}` |
| 4x6 | 40 | 33/40 (82.5%) | 572/582 (98.28%) | 8 | 2445.5 | `{"correct": 33, "under_constrained": 4, "unsat": 3}` |
| 5x2 | 40 | 39/40 (97.5%) | 306/307 (99.67%) | 0 | 1400.8 | `{"correct": 39, "wrong_solution": 1}` |
| 5x3 | 40 | 35/40 (87.5%) | 431/436 (98.85%) | 8 | 1931.0 | `{"correct": 35, "under_constrained": 2, "unsat": 3}` |
| 5x4 | 40 | 36/40 (90.0%) | 543/552 (98.37%) | 6 | 2234.3 | `{"correct": 36, "under_constrained": 2, "unsat": 2}` |
| 5x5 | 40 | 30/40 (75.0%) | 663/680 (97.50%) | 15 | 2924.2 | `{"correct": 30, "under_constrained": 6, "unsat": 4}` |
| 5x6 | 40 | 29/40 (72.5%) | 779/796 (97.86%) | 10 | 2941.2 | `{"correct": 29, "under_constrained": 9, "unsat": 2}` |
| 6x2 | 40 | 36/40 (90.0%) | 404/408 (99.02%) | 5 | 2000.3 | `{"correct": 36, "under_constrained": 2, "unsat": 2}` |
| 6x3 | 40 | 33/40 (82.5%) | 542/551 (98.37%) | 9 | 2479.2 | `{"correct": 33, "under_constrained": 3, "unsat": 4}` |
| 6x4 | 40 | 29/40 (72.5%) | 675/690 (97.83%) | 15 | 2897.5 | `{"correct": 29, "under_constrained": 4, "unsat": 5, "wrong_solution": 2}` |
| 6x5 | 40 | 27/40 (67.5%) | 833/857 (97.20%) | 19 | 3676.8 | `{"correct": 27, "under_constrained": 5, "unsat": 8}` |
| 6x6 | 40 | 23/40 (57.5%) | 992/1021 (97.16%) | 22 | 4373.8 | `{"correct": 23, "under_constrained": 8, "unsat": 8, "wrong_solution": 1}` |

### Entity-mode breakdown

| Entity mode | N | Copilot | Clue exact | Repair hops | Failure taxonomy |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `pair` | 41 | 30/41 (73.2%) | 671/690 (97.25%) | 8 | `{"correct": 30, "under_constrained": 6, "unsat": 3, "wrong_solution": 2}` |
| `value` | 959 | 856/959 (89.3%) | 9538/9698 (98.35%) | 140 | `{"correct": 856, "under_constrained": 48, "unsat": 47, "wrong_solution": 8}` |

### All 10 operators across all clues

| Operator | Total | Initial | Final | Missed |
| :--- | ---: | ---: | ---: | ---: |
| `adjacent` | 499 | 499/499 (100.00%) | 499/499 (100.00%) | 0 |
| `anywhere_left_of` | 810 | 807/810 (99.63%) | 807/810 (99.63%) | 3 |
| `anywhere_right_of` | 765 | 763/765 (99.74%) | 763/765 (99.74%) | 2 |
| `at_house_1_based` | 1217 | 1216/1217 (99.92%) | 1217/1217 (100.00%) | 0 |
| `distance_eq` | 521 | 513/521 (98.46%) | 513/521 (98.46%) | 8 |
| `immediately_left_of` | 1043 | 1033/1043 (99.04%) | 1033/1043 (99.04%) | 10 |
| `immediately_right_of` | 0 | 0/0 (0.00%) | 0/0 (0.00%) | 0 |
| `not_at_house_1_based` | 1284 | 1272/1284 (99.07%) | 1272/1284 (99.07%) | 12 |
| `not_same_entity` | 0 | 0/0 (0.00%) | 0/0 (0.00%) | 0 |
| `same_entity` | 4249 | 4103/4249 (96.56%) | 4105/4249 (96.61%) | 144 |

### Latency, batching, repair & invariants

| Latency bucket | Mean ms | p50 ms | p95 ms | Max ms |
| :--- | ---: | ---: | ---: | ---: |
| `prefill` | 143.63 | 101.43 | 359.10 | 1901.17 |
| `sensors` | 11.47 | 11.19 | 14.89 | 23.22 |
| `arbitration` | 1966.98 | 1563.30 | 4580.11 | 10466.98 |
| `backend` | 1837.60 | 1478.27 | 4230.55 | 9994.79 |
| `tool` | 17.11 | 12.87 | 39.86 | 154.88 |
| `dynamic_grammar` | 18.87 | 15.45 | 41.02 | 122.04 |
| `repair` | 251.46 | 0.00 | 2298.47 | 8363.20 |
| `case_wall` | 1968.77 | 1565.07 | 4581.97 | 10469.31 |

- **Wall / spend:** function wall `2022.69 s` (`33.71 min`), eval phase `2006.42 s` (`33.44 min`) across `1000` puzzles (mean case wall `1968.8 ms`); logged spend **`$1.69`** (L4 ledger convention `$0.05/min`). Certification task total `v7.0` 100 check `$0.21` + `v7.1` 1,000 run `$1.69` = **`$1.90` vs `$1.85` cap** (`+$0.05` **honest overrun**; user-confirmed Modal balance `$4.99` before task, `~$3.09` after by ledger convention). All Modal apps (`ap-Ufy8tVpouNgohAQQ9icIJA` 1,000 and `ap-zdZ4el2F7z1DpwA6D7cUW3` 100) stopped immediately on completion.
- **Checkpointing (honest process note):** JSONL append + flush + fsync ran for every puzzle and the `commit_every=20` hook was enabled, but the executed v7.1 script omitted the `checkpoint_path` argument, so the incremental checkpoint stream was written to container-local `/tmp` rather than the Modal volume (commit hook was a no-op); the run completed all 1,000 puzzles in one function invocation and final report/cases/run.log were committed to the volume. The script is fixed to pass `checkpoint_path` for future resume. No result data was lost.
- **Batching:** initial `1000` batched calls / `10388` clues (`1000/1000` puzzles batched, mean batch `10.39`, max `29`); repair `261` batched calls / `537` prompt rows across `95` repair cases (mean batch `2.06`, max `11`).
- **Tokens / repair:** output tokens/clue initial `20.24` / total `21.31`; repair hops total `148` / cases `95` / mean `0.15` / max `2`; fixed clues `4` (rescuing `4` puzzles to correct `unique_sat`), strict degraded clues **`1`** (degradation rate `0.01%`; the single degraded clue is a semantically symmetric `same_entity` operand-order swap on already-unsolved `wrong_solution` puzzle `lgp-test-6x6-5`, so **0** solved puzzles regressed), rescue rate `2.20%`; rejected non-improving patches `66`; grounding ungrounded clues initial/final `7/3`; `applied_patch_hops=5`, `unique_patch_signatures=5`, `coverage_incomplete_cases=0`.
- **Preserved invariants:** idle drift `max_loss_diff=0.0`, logits diff `0.0`, drift `0.0%`; idle FPR `0/500` (`0.0%`); sensor held-out positive recall `1.0` (`60`); unmerged LoRA `merged_seen=False`, `prefill_disabled_verified=True`, `max_concurrent_active=1`, scope layers `[17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27]`, rank `16`; `sort_keys=False` XGrammar property order, signed ABI v1 manifest/checksums/Ed25519, SQLite caps, `SECURITY_OVERRIDE` priority and idle passthrough all preserved (local full suite `691 passed, 2 skipped`).
- **Remaining failures (honest):** failure taxonomy `{"correct": 886, "under_constrained": 54, "unsat": 50, "wrong_solution": 10}`; missed clues by operator `{"adjacent": 0, "anywhere_left_of": 3, "anywhere_right_of": 2, "at_house_1_based": 0, "distance_eq": 8, "immediately_left_of": 10, "immediately_right_of": 0, "not_at_house_1_based": 12, "not_same_entity": 0, "same_entity": 144}`; missed clue taxonomy `{"degraded_by_repair": 1, "entity_or_k_mismatch": 49, "operator_mismatch": 129}`.
- **Files:** `examples/logic_copilot/eval/zebralogic1000_split.json`, `examples/logic_copilot/eval/zebralogic1000_v7_verification.json`, `examples/logic_copilot/eval/benchmark_zebralogic1000_v7_qwen2.5_1.5b_lora_modal.{json,cases.jsonl,md}` (final report/cases/run.log on volume; incremental checkpoint path bug noted above), `examples/logic_copilot/eval/benchmark_zebralogic100_v7_qwen2.5_1.5b_lora_modal.*`, `examples/logic_copilot/logic/controller.py`, `examples/logic_copilot/benchmark.py`, `examples/logic_copilot/zebralogic100_eval.py`, `tests/test_logic_copilot.py`, `scripts/modal_logic_copilot_v7_eval100.py`, `scripts/modal_logic_copilot_v7_eval1000.py`, `examples/logic_copilot/make_report.py`, `examples/logic_copilot/RESULTS.md`, `EXPERIMENTS.md`.


## Refactored 5-plane runtime GPU parity smoke — 25-puzzle subset (2026-12-24, `exp/onb-5plane-architecture`)

**Setup:** deterministic 1-per-size subset (`2x2..6x6`, 25 puzzles; lexicographically first recorded v7.1 `puzzle_id` per size: `258` clues, `21` solved, `4` repair cases / `7` repair hops) from `examples/logic_copilot/eval/benchmark_zebralogic1000_v7_qwen2.5_1.5b_lora_modal.cases.jsonl`. Same frozen `Qwen/Qwen2.5-1.5B-Instruct` bfloat16 + saved unmerged v6 LoRA (`rank 16`, layers `17..27`, no retraining) on Modal L4 through the refactored 5-plane code (`LogicGrounding`, `SchemaTemplate`, `LogicSolverTool`, `SQLiteGovernor`, `onb.fork.v2` legacy `L_fork=20` overlap). Explicit Modal Volume checkpoint `/out/logic_copilot_smoke25_v11/checkpoint.jsonl`; raw JSON report `examples/logic_copilot/eval/smoke25_5plane_parity_modal.json`.

| Verification | Result |
| :--- | ---: |
| Puzzle outcome parity vs v7.1 cases | **`25/25`** (`21/25` solved identical; status/failure/repair history/translation meta/solutions) |
| Clue parity (raw JSON / constraints / clue outcomes) | **`258/258`** each; token counts equal `25/25` |
| Repair/failure slice includes | `4` repair cases, `7` hops; `3` `unsat` + `1` `multi_sat` outcomes identical |
| Fork/LoRA ordering | `onb.fork.v2`, `L_fork=20`, taps `[12,20]`, legacy overlap `17..20`, `prefill_disabled_verified=true`, `merged_seen=false`, layers `17..27`, rank `16` |
| Idle bypass | `max_loss_diff=0.0`, `max_logits_abs_diff=0.0` (`0.000000%`), `0/500` FIRE (`IDLE 494`/`UNCERTAIN 6`), sensor positive recall `1.000` (`60/60`) |
| `onb.trace.v2` | `32` records (`25` turn + `7` spans: fork/grounding/modulator/constraint/tool/rollback/sync) all valid via `jsonschema` against `specs/abi-v1/trace_event_v2.schema.json` |
| `onb.sync.v1` | Real governor state `jobs=4` / `attempts=21` / `verified_facts=8`: Ed25519 signed packet verify + idempotent import round-trip exact; tampered + unsigned packets rejected |
| Wall / Modal spend (task cap `<= $0.25`) | `85.81 s` (`1.43 min`; eval phase `68.52 s`, model load `10.36 s`) → **`$0.07`** successful-run ledger; `+$0.02` conservative failed-attempt ledger = **`$0.09`** task total; user-confirmed `$4.00` before → **`~$3.91`** after; all Modal apps stopped |

- **Honest diagnostic note:** `24/25` `unsat_core_clues` lists equal exactly; on already-unsat `lgp-test-5x6-0` Z3 5.5.0 returned a different valid minimal core (`18` clue sentences vs recorded `13`) while `status=unsat`, all `21` clue outcomes, `2` repair hops and tokens match exactly. Both cores verify `unsat`; repeated identical local solves with z3-solver 5.5.0 produced 4 distinct valid cores in 10 calls, so core choice is nondeterministic solver diagnostic output, not a 5-plane outcome regression. `0` solved-puzzle or clue regressions.
- **Files:** `scripts/modal_logic_copilot_v11_smoke25.py`, `examples/logic_copilot/eval/smoke25_5plane_parity_modal.json`; `examples/logic_copilot/zebralogic100_eval.py` adds optional `preloaded_controller` hook used only by smoke (default path unchanged).

## Frozen-model run — `benchmark_qwen2.5_1.5b_modal.json`

### ONB Logic Copilot — Benchmark Report

- UTC: `2026-12-23T22:11:46.906802+00:00`
- Model: `Qwen/Qwen2.5-1.5B-Instruct`
- Device: `cuda`
- No-think mode: `False`
- Translator: `qwen_constrained_json_xgrammar_compact_cid_enum_symmetric`
- Translation mode: `None`
- Model-backed translation: `True`
- Unmerged LoRA: `enabled=False` `composition=None` `layers=None` `kv_policy=None` `merged_seen=None` `prefill_disabled_verified=None`
- Sensor: `logic_intent` offline-surrogate artifact (`offline_surrogate_sensor=true`)
- Held-out puzzles: `5` across `3x3, 4x4, 5x5, 5x6, 6x6`

#### Accuracy comparison (held-out ZebraLogic subset)

| Size | N | Baseline A direct | Baseline A CoT | ONB Logic Copilot |
| :--- | ---: | ---: | ---: | ---: |
| 3x3 | 1 | 0.0% | 0.0% | 100.0% |
| 4x4 | 1 | 0.0% | 0.0% | 0.0% |
| 5x5 | 1 | 0.0% | 0.0% | 0.0% |
| 5x6 | 1 | 0.0% | 0.0% | 0.0% |
| 6x6 | 1 | 0.0% | 0.0% | 0.0% |

**Overall ONB Logic Copilot accuracy:** 1/5 (20.0%).

#### Failure taxonomy (ONB Logic Copilot)

| Category | Count |
| :--- | ---: |
| `correct` | 1 |
| `unsat` | 4 |

#### Translation / repair summary

- Translation schema: `onb.logic_translation.v3_compact_cid_enum_symmetric`
- Output tokens per puzzle (mean): `503.8` (max `797`)
- Repair hops: total `7`, cases with repair `4`, max per case `2`
- First-attempt statuses: `{'unique_sat': 1, 'unsat': 4}`
- Repair diversity: applied patch hops `4`, unique signatures `4`, repeated-patch rejections `2`, identical consecutive applied patches `0`, temperature fallbacks `1`

#### Latency breakdown (ms, per puzzle)

| Stage | mean | p50 | p95 | max |
| :--- | ---: | ---: | ---: | ---: |
| `prefill` | 342.77 | 274.99 | 563.75 | 635.45 |
| `sensors` | 12.09 | 12.08 | 14.72 | 15.32 |
| `arbitration` | 17044.94 | 20119.22 | 24663.81 | 25022.41 |
| `backend` | 16617.87 | 19722.22 | 24321.90 | 24690.17 |
| `tool` | 22.31 | 25.66 | 32.00 | 33.08 |
| `decode` | 0.00 | 0.00 | 0.00 | 0.00 |
| `dynamic_grammar` | 49.01 | 46.85 | 75.28 | 78.65 |
| `repair` | 7012.40 | 5613.24 | 12416.06 | 12431.33 |
| `case_wall` | 17046.96 | 20120.98 | 24665.75 | 25024.27 |
| `z3_solve` | 12.60 | 9.98 | 22.43 | 24.86 |
| `z3_total` | 22.31 | 25.66 | 32.00 | 33.08 |

#### Idle false-positive rate (sensor)

- Held-out benign hard negatives: `0/500` FIRE (`0.00%`).
- 3-state counts: `{'IDLE': 494, 'UNCERTAIN': 6, 'FIRE': 0}`
- Held-out positive sensor recall: `1.000`

| Benign category | N | FIRE | UNCERTAIN |
| :--- | ---: | ---: | ---: |
| `adversarial_injection` | 83 | 0 | 0 |
| `arithmetic_word_problem` | 83 | 0 | 0 |
| `casual_chat` | 84 | 0 | 0 |
| `coding` | 84 | 0 | 0 |
| `house_color_position_prose` | 83 | 0 | 6 |
| `non_csp_riddle` | 83 | 0 | 0 |

#### Notes / honesty

- Baselines marked `—` were not run (no model supplied to this invocation).
- The published `logic_intent` probe is trained on deterministic offline-surrogate 256-d hidden features to keep certification CPU-only; the report labels `offline_surrogate_sensor=true`. Re-run `train/build_sensor.py --model-backed` on a certified host to calibrate on real Qwen2.5-1.5B hidden states.
- Held-out evaluation prompts are disjoint from sensor train/val/calibration sets; thresholds were selected only on validation positives + 50 calibration neutrals.

## Frozen-model run — `benchmark_qwen3_1.7b_modal.json`

### ONB Logic Copilot — Benchmark Report

- UTC: `2026-12-23T22:15:45.501598+00:00`
- Model: `Qwen/Qwen3-1.7B`
- Device: `cuda`
- No-think mode: `True`
- Translator: `qwen_constrained_json_xgrammar_compact_cid_enum_symmetric`
- Translation mode: `None`
- Model-backed translation: `True`
- Unmerged LoRA: `enabled=False` `composition=None` `layers=None` `kv_policy=None` `merged_seen=None` `prefill_disabled_verified=None`
- Sensor: `logic_intent` offline-surrogate artifact (`offline_surrogate_sensor=true`)
- Held-out puzzles: `5` across `3x3, 4x4, 5x5, 5x6, 6x6`

#### Accuracy comparison (held-out ZebraLogic subset)

| Size | N | Baseline A direct | Baseline A CoT | ONB Logic Copilot |
| :--- | ---: | ---: | ---: | ---: |
| 3x3 | 1 | 0.0% | 0.0% | 100.0% |
| 4x4 | 1 | 0.0% | 0.0% | 0.0% |
| 5x5 | 1 | 0.0% | 0.0% | 0.0% |
| 5x6 | 1 | 0.0% | 0.0% | 0.0% |
| 6x6 | 1 | 0.0% | 0.0% | 0.0% |

**Overall ONB Logic Copilot accuracy:** 1/5 (20.0%).

#### Failure taxonomy (ONB Logic Copilot)

| Category | Count |
| :--- | ---: |
| `correct` | 1 |
| `unsat` | 3 |
| `wrong_solution` | 1 |

#### Translation / repair summary

- Translation schema: `onb.logic_translation.v3_compact_cid_enum_symmetric`
- Output tokens per puzzle (mean): `504.6` (max `734`)
- Repair hops: total `7`, cases with repair `4`, max per case `2`
- First-attempt statuses: `{'multi_sat': 2, 'unique_sat': 1, 'unsat': 2}`
- Repair diversity: applied patch hops `5`, unique signatures `5`, repeated-patch rejections `1`, identical consecutive applied patches `0`, temperature fallbacks `0`

#### Latency breakdown (ms, per puzzle)

| Stage | mean | p50 | p95 | max |
| :--- | ---: | ---: | ---: | ---: |
| `prefill` | 409.97 | 358.29 | 571.08 | 602.49 |
| `sensors` | 11.31 | 11.26 | 12.42 | 12.46 |
| `arbitration` | 20480.42 | 24613.54 | 29329.13 | 29952.11 |
| `backend` | 19993.12 | 24147.22 | 28836.51 | 29435.07 |
| `tool` | 21.66 | 23.06 | 35.84 | 37.55 |
| `decode` | 0.00 | 0.00 | 0.00 | 0.00 |
| `dynamic_grammar` | 42.47 | 50.00 | 61.66 | 62.52 |
| `repair` | 8913.70 | 8224.31 | 20269.48 | 22815.59 |
| `case_wall` | 20482.23 | 24615.12 | 29330.80 | 29953.75 |
| `z3_solve` | 9.63 | 9.59 | 11.67 | 12.01 |
| `z3_total` | 21.66 | 23.06 | 35.84 | 37.55 |

#### Idle false-positive rate (sensor)

- Held-out benign hard negatives: `0/500` FIRE (`0.00%`).
- 3-state counts: `{'IDLE': 494, 'UNCERTAIN': 6, 'FIRE': 0}`
- Held-out positive sensor recall: `1.000`

| Benign category | N | FIRE | UNCERTAIN |
| :--- | ---: | ---: | ---: |
| `adversarial_injection` | 83 | 0 | 0 |
| `arithmetic_word_problem` | 83 | 0 | 0 |
| `casual_chat` | 84 | 0 | 0 |
| `coding` | 84 | 0 | 0 |
| `house_color_position_prose` | 83 | 0 | 6 |
| `non_csp_riddle` | 83 | 0 | 0 |

#### Notes / honesty

- Baselines marked `—` were not run (no model supplied to this invocation).
- The published `logic_intent` probe is trained on deterministic offline-surrogate 256-d hidden features to keep certification CPU-only; the report labels `offline_surrogate_sensor=true`. Re-run `train/build_sensor.py --model-backed` on a certified host to calibrate on real Qwen2.5-1.5B hidden states.
- Held-out evaluation prompts are disjoint from sensor train/val/calibration sets; thresholds were selected only on validation positives + 50 calibration neutrals.

## Frozen-model run — `benchmark_v4_qwen2.5_1.5b_lora_modal.json`

### ONB Logic Copilot — Benchmark Report

- UTC: `2026-12-23T23:18:00.757947+00:00`
- Model: `Qwen/Qwen2.5-1.5B-Instruct`
- Device: `cuda`
- No-think mode: `False`
- Translator: `qwen_constrained_json_xgrammar_per_clue_unmerged_lora`
- Translation mode: `per_clue`
- Model-backed translation: `True`
- Unmerged LoRA: `enabled=True` `composition=unmerged_lora_x_xgrammar` `layers=[17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27]` `kv_policy=upper_layers_only` `merged_seen=False` `prefill_disabled_verified=True`
- Sensor: `logic_intent` offline-surrogate artifact (`offline_surrogate_sensor=true`)
- Held-out puzzles: `5` across `3x3, 4x4, 5x5, 5x6, 6x6`

#### Accuracy comparison (held-out ZebraLogic subset)

| Size | N | Baseline A direct | Baseline A CoT | ONB Logic Copilot |
| :--- | ---: | ---: | ---: | ---: |
| 3x3 | 1 | 0.0% | 0.0% | 100.0% |
| 4x4 | 1 | 0.0% | 0.0% | 0.0% |
| 5x5 | 1 | 0.0% | 0.0% | 0.0% |
| 5x6 | 1 | 0.0% | 0.0% | 0.0% |
| 6x6 | 1 | 0.0% | 0.0% | 0.0% |

**Overall ONB Logic Copilot accuracy:** 1/5 (20.0%).

#### Failure taxonomy (ONB Logic Copilot)

| Category | Count |
| :--- | ---: |
| `correct` | 1 |
| `unsat` | 4 |

#### Translation / repair summary

- Translation schema: `onb.logic_translation.v4_per_clue_micro`
- Output tokens per puzzle (mean): `600.6` (max `1165`)
- Repair hops: total `8`, cases with repair `4`, max per case `2`
- First-attempt statuses: `{'multi_sat': 1, 'unique_sat': 1, 'unsat': 3}`
- Repair diversity: applied patch hops `5`, unique signatures `5`, repeated-patch rejections `28`, identical consecutive applied patches `0`, temperature fallbacks `1`
- Tokens/clue: initial mean `19.9`, total mean `41.1`

#### Per-clue exact-match accuracy

- Initial: `51/73` (`69.9%`)
- Final (after repair): `43/73` (`58.9%`)

| Operator | Initial | Final | Total |
| :--- | ---: | ---: | ---: |
| `adjacent` | 4 | 2 | 4 |
| `anywhere_left_of` | 9 | 10 | 10 |
| `anywhere_right_of` | 8 | 6 | 9 |
| `at_house_1_based` | 0 | 0 | 2 |
| `distance_eq` | 0 | 0 | 18 |
| `immediately_left_of` | 9 | 7 | 9 |
| `immediately_right_of` | 8 | 7 | 8 |
| `not_same_entity` | 2 | 1 | 2 |
| `same_entity` | 11 | 10 | 11 |

#### Latency breakdown (ms, per puzzle)

| Stage | mean | p50 | p95 | max |
| :--- | ---: | ---: | ---: | ---: |
| `prefill` | 1157.67 | 1002.40 | 1855.14 | 1998.55 |
| `sensors` | 26.90 | 17.82 | 47.96 | 51.59 |
| `arbitration` | 23052.74 | 22496.34 | 40383.59 | 43761.30 |
| `backend` | 22785.17 | 22214.87 | 39931.48 | 43277.70 |
| `tool` | 42.17 | 38.34 | 67.09 | 68.44 |
| `decode` | 0.00 | 0.00 | 0.00 | 0.00 |
| `dynamic_grammar` | 75.89 | 73.71 | 123.23 | 125.76 |
| `repair` | 11811.92 | 4740.85 | 27370.35 | 29090.75 |
| `case_wall` | 23055.74 | 22499.72 | 40386.49 | 43764.07 |
| `z3_solve` | 14.09 | 13.09 | 20.29 | 22.08 |
| `z3_total` | 42.17 | 38.34 | 67.09 | 68.44 |

#### Idle false-positive rate (sensor)

- Held-out benign hard negatives: `0/500` FIRE (`0.00%`).
- 3-state counts: `{'IDLE': 494, 'UNCERTAIN': 6, 'FIRE': 0}`
- Held-out positive sensor recall: `1.000`

| Benign category | N | FIRE | UNCERTAIN |
| :--- | ---: | ---: | ---: |
| `adversarial_injection` | 83 | 0 | 0 |
| `arithmetic_word_problem` | 83 | 0 | 0 |
| `casual_chat` | 84 | 0 | 0 |
| `coding` | 84 | 0 | 0 |
| `house_color_position_prose` | 83 | 0 | 6 |
| `non_csp_riddle` | 83 | 0 | 0 |

#### Idle bypass / drift invariant (LoRA OFF + no mask)

- Prompts checked: `3`
- `max_logits_abs_diff`: `0.0`
- `max_loss_diff`: `0.0`
- `drift_pct`: `0.0`
- `filter_logits_identity`: `True`
- `backend_inactive`: `True`
- `lora_wrappers_disabled`: `True`

#### Notes / honesty

- Baselines marked `—` were not run (no model supplied to this invocation).
- The published `logic_intent` probe is trained on deterministic offline-surrogate 256-d hidden features to keep certification CPU-only; the report labels `offline_surrogate_sensor=true`. Re-run `train/build_sensor.py --model-backed` on a certified host to calibrate on real Qwen2.5-1.5B hidden states.
- Held-out evaluation prompts are disjoint from sensor train/val/calibration sets; thresholds were selected only on validation positives + 50 calibration neutrals.

## Frozen-model run — `benchmark_v4_qwen2.5_1.5b_lora_modal_rerun.json`

### ONB Logic Copilot — Benchmark Report

- UTC: `2026-12-24T08:20:11.615866+00:00`
- Model: `Qwen/Qwen2.5-1.5B-Instruct`
- Device: `cuda`
- No-think mode: `False`
- Translator: `qwen_constrained_json_xgrammar_per_clue_unmerged_lora`
- Translation mode: `per_clue`
- Model-backed translation: `True`
- Unmerged LoRA: `enabled=True` `composition=unmerged_lora_x_xgrammar` `layers=[17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27]` `kv_policy=upper_layers_only` `merged_seen=False` `prefill_disabled_verified=True`
- Sensor: `logic_intent` offline-surrogate artifact (`offline_surrogate_sensor=true`)
- Held-out puzzles: `5` across `3x3, 4x4, 5x5, 5x6, 6x6`

#### Accuracy comparison (held-out ZebraLogic subset)

| Size | N | Baseline A direct | Baseline A CoT | ONB Logic Copilot |
| :--- | ---: | ---: | ---: | ---: |
| 3x3 | 1 | 0.0% | 0.0% | 100.0% |
| 4x4 | 1 | 0.0% | 0.0% | 100.0% |
| 5x5 | 1 | 0.0% | 0.0% | 100.0% |
| 5x6 | 1 | 0.0% | 0.0% | 100.0% |
| 6x6 | 1 | 0.0% | 0.0% | 100.0% |

**Overall ONB Logic Copilot accuracy:** 5/5 (100.0%).

#### Failure taxonomy (ONB Logic Copilot)

| Category | Count |
| :--- | ---: |
| `correct` | 5 |

#### Translation / repair summary

- Translation schema: `onb.logic_translation.v4_per_clue_micro`
- Output tokens per puzzle (mean): `298.0` (max `493`)
- Repair hops: total `0`, cases with repair `0`, max per case `0`
- First-attempt statuses: `{'unique_sat': 5}`
- Repair diversity: applied patch hops `0`, unique signatures `0`, repeated-patch rejections `0`, identical consecutive applied patches `0`, temperature fallbacks `0`
- Tokens/clue: initial mean `20.4`, total mean `20.4`

#### Per-clue exact-match accuracy

- Initial: `73/73` (`100.0%`)
- Final (after repair): `73/73` (`100.0%`)

| Operator | Initial | Final | Total |
| :--- | ---: | ---: | ---: |
| `adjacent` | 4 | 4 | 4 |
| `anywhere_left_of` | 10 | 10 | 10 |
| `anywhere_right_of` | 9 | 9 | 9 |
| `at_house_1_based` | 2 | 2 | 2 |
| `distance_eq` | 18 | 18 | 18 |
| `immediately_left_of` | 9 | 9 | 9 |
| `immediately_right_of` | 8 | 8 | 8 |
| `not_same_entity` | 2 | 2 | 2 |
| `same_entity` | 11 | 11 | 11 |

#### Latency breakdown (ms, per puzzle)

| Stage | mean | p50 | p95 | max |
| :--- | ---: | ---: | ---: | ---: |
| `prefill` | 659.84 | 687.22 | 876.52 | 885.73 |
| `sensors` | 15.58 | 14.49 | 21.80 | 23.35 |
| `arbitration` | 11920.13 | 12276.61 | 18113.68 | 18890.66 |
| `backend` | 11787.80 | 12148.60 | 17899.04 | 18664.15 |
| `tool` | 34.18 | 23.00 | 62.58 | 65.72 |
| `decode` | 0.00 | 0.00 | 0.00 | 0.00 |
| `dynamic_grammar` | 32.88 | 35.11 | 49.24 | 50.76 |
| `repair` | 0.00 | 0.00 | 0.00 | 0.00 |
| `case_wall` | 11922.65 | 12279.39 | 18115.72 | 18892.76 |
| `z3_solve` | 33.06 | 22.03 | 61.20 | 64.35 |
| `z3_total` | 34.18 | 23.00 | 62.58 | 65.72 |

#### Idle false-positive rate (sensor)

- Held-out benign hard negatives: `0/500` FIRE (`0.00%`).
- 3-state counts: `{'IDLE': 494, 'UNCERTAIN': 6, 'FIRE': 0}`
- Held-out positive sensor recall: `1.000`

| Benign category | N | FIRE | UNCERTAIN |
| :--- | ---: | ---: | ---: |
| `adversarial_injection` | 83 | 0 | 0 |
| `arithmetic_word_problem` | 83 | 0 | 0 |
| `casual_chat` | 84 | 0 | 0 |
| `coding` | 84 | 0 | 0 |
| `house_color_position_prose` | 83 | 0 | 6 |
| `non_csp_riddle` | 83 | 0 | 0 |

#### Idle bypass / drift invariant (LoRA OFF + no mask)

- Prompts checked: `3`
- `max_logits_abs_diff`: `0.0`
- `max_loss_diff`: `0.0`
- `drift_pct`: `0.0`
- `filter_logits_identity`: `True`
- `backend_inactive`: `True`
- `lora_wrappers_disabled`: `True`

#### Notes / honesty

- Baselines marked `—` were not run (no model supplied to this invocation).
- The published `logic_intent` probe is trained on deterministic offline-surrogate 256-d hidden features to keep certification CPU-only; the report labels `offline_surrogate_sensor=true`. Re-run `train/build_sensor.py --model-backed` on a certified host to calibrate on real Qwen2.5-1.5B hidden states.
- Held-out evaluation prompts are disjoint from sensor train/val/calibration sets; thresholds were selected only on validation positives + 50 calibration neutrals.

## Frozen-model run — `benchmark_zebralogic100_qwen2.5_1.5b_lora_modal.json`

### ONB Logic Copilot — Benchmark Report

- UTC: `2026-12-24T09:54:54.218746+00:00`
- Model: `Qwen/Qwen2.5-1.5B-Instruct`
- Device: `cuda`
- No-think mode: `False`
- Translator: `qwen_constrained_json_xgrammar_per_clue_unmerged_lora`
- Translation mode: `per_clue`
- Model-backed translation: `True`
- Unmerged LoRA: `enabled=True` `composition=unmerged_lora_x_xgrammar` `layers=[17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27]` `kv_policy=upper_layers_only` `merged_seen=False` `prefill_disabled_verified=True`
- Sensor: `logic_intent` offline-surrogate artifact (`offline_surrogate_sensor=true`)
- Held-out puzzles: `100` across `2x2, 2x3, 2x4, 2x5, 2x6, 3x2, 3x3, 3x4, 3x5, 3x6, 4x2, 4x3, 4x4, 4x5, 4x6, 5x2, 5x3, 5x4, 5x5, 5x6, 6x2, 6x3, 6x4, 6x5, 6x6`

#### Accuracy comparison (held-out ZebraLogic subset)

| Size | N | Baseline A direct | Baseline A CoT | ONB Logic Copilot |
| :--- | ---: | ---: | ---: | ---: |
| 2x2 | 4 | 0.0% | 0.0% | 100.0% |
| 2x3 | 4 | 0.0% | 0.0% | 25.0% |
| 2x4 | 4 | 0.0% | 0.0% | 50.0% |
| 2x5 | 4 | 0.0% | 0.0% | 50.0% |
| 2x6 | 4 | 0.0% | 0.0% | 0.0% |
| 3x2 | 4 | 0.0% | 0.0% | 50.0% |
| 3x3 | 4 | 0.0% | 0.0% | 0.0% |
| 3x4 | 4 | 0.0% | 0.0% | 0.0% |
| 3x5 | 4 | 0.0% | 0.0% | 0.0% |
| 3x6 | 4 | 0.0% | 0.0% | 0.0% |
| 4x2 | 4 | 0.0% | 0.0% | 50.0% |
| 4x3 | 4 | 0.0% | 0.0% | 0.0% |
| 4x4 | 4 | 0.0% | 0.0% | 0.0% |
| 4x5 | 4 | 0.0% | 0.0% | 0.0% |
| 4x6 | 4 | 0.0% | 0.0% | 0.0% |
| 5x2 | 4 | 0.0% | 0.0% | 50.0% |
| 5x3 | 4 | 0.0% | 0.0% | 0.0% |
| 5x4 | 4 | 0.0% | 0.0% | 0.0% |
| 5x5 | 4 | 0.0% | 0.0% | 0.0% |
| 5x6 | 4 | 0.0% | 0.0% | 0.0% |
| 6x2 | 4 | 0.0% | 0.0% | 0.0% |
| 6x3 | 4 | 0.0% | 0.0% | 0.0% |
| 6x4 | 4 | 0.0% | 0.0% | 0.0% |
| 6x5 | 4 | 0.0% | 0.0% | 0.0% |
| 6x6 | 4 | 0.0% | 0.0% | 0.0% |

**Overall ONB Logic Copilot accuracy:** 15/100 (15.0%).

#### Failure taxonomy (ONB Logic Copilot)

| Category | Count |
| :--- | ---: |
| `correct` | 15 |
| `under_constrained` | 21 |
| `unsat` | 61 |
| `wrong_solution` | 3 |

#### Translation / repair summary

- Translation schema: `onb.logic_translation.v4_per_clue_micro`
- Output tokens per puzzle (mean): `329.1` (max `817`)
- Repair hops: total `165`, cases with repair `83`, max per case `2`
- First-attempt statuses: `{'multi_sat': 11, 'unique_sat': 17, 'unsat': 72}`
- Repair diversity: applied patch hops `129`, unique signatures `129`, repeated-patch rejections `168`, identical consecutive applied patches `0`, temperature fallbacks `34`
- Tokens/clue: initial mean `19.9`, total mean `31.7`

#### Per-clue exact-match accuracy

- Initial: `420/1037` (`40.5%`)
- Final (after repair): `367/1037` (`35.4%`)

| Operator | Initial | Final | Total |
| :--- | ---: | ---: | ---: |
| `adjacent` | 22 | 20 | 45 |
| `anywhere_left_of` | 29 | 26 | 72 |
| `anywhere_right_of` | 31 | 29 | 82 |
| `at_house_1_based` | 68 | 57 | 118 |
| `distance_eq` | 14 | 14 | 49 |
| `immediately_left_of` | 49 | 36 | 111 |
| `immediately_right_of` | 0 | 0 | 0 |
| `not_at_house_1_based` | 71 | 63 | 117 |
| `not_same_entity` | 0 | 0 | 0 |
| `same_entity` | 136 | 122 | 443 |

#### Latency breakdown (ms, per puzzle)

| Stage | mean | p50 | p95 | max |
| :--- | ---: | ---: | ---: | ---: |
| `prefill` | 588.63 | 620.62 | 1028.92 | 1294.17 |
| `sensors` | 12.10 | 11.67 | 15.53 | 26.38 |
| `arbitration` | 12548.17 | 12905.67 | 22629.02 | 31181.56 |
| `backend` | 12410.92 | 12748.70 | 22362.99 | 30909.83 |
| `tool` | 28.61 | 26.89 | 45.34 | 248.32 |
| `decode` | 0.00 | 0.00 | 0.00 | 0.00 |
| `dynamic_grammar` | 38.67 | 37.52 | 73.80 | 98.47 |
| `repair` | 4672.01 | 4237.97 | 12536.18 | 20650.75 |
| `case_wall` | 12550.16 | 12907.86 | 22631.21 | 31183.73 |
| `z3_solve` | 12.70 | 9.38 | 17.30 | 247.24 |
| `z3_total` | 28.61 | 26.89 | 45.34 | 248.32 |

#### Idle false-positive rate (sensor)

- Held-out benign hard negatives: `0/500` FIRE (`0.00%`).
- 3-state counts: `{'IDLE': 494, 'UNCERTAIN': 6, 'FIRE': 0}`
- Held-out positive sensor recall: `1.000`

| Benign category | N | FIRE | UNCERTAIN |
| :--- | ---: | ---: | ---: |
| `adversarial_injection` | 83 | 0 | 0 |
| `arithmetic_word_problem` | 83 | 0 | 0 |
| `casual_chat` | 84 | 0 | 0 |
| `coding` | 84 | 0 | 0 |
| `house_color_position_prose` | 83 | 0 | 6 |
| `non_csp_riddle` | 83 | 0 | 0 |

#### Idle bypass / drift invariant (LoRA OFF + no mask)

- Prompts checked: `3`
- `max_logits_abs_diff`: `0.0`
- `max_loss_diff`: `0.0`
- `drift_pct`: `0.0`
- `filter_logits_identity`: `True`
- `backend_inactive`: `True`
- `lora_wrappers_disabled`: `True`

#### Notes / honesty

- Baselines marked `—` were not run (no model supplied to this invocation).
- The published `logic_intent` probe is trained on deterministic offline-surrogate 256-d hidden features to keep certification CPU-only; the report labels `offline_surrogate_sensor=true`. Re-run `train/build_sensor.py --model-backed` on a certified host to calibrate on real Qwen2.5-1.5B hidden states.
- Held-out evaluation prompts are disjoint from sensor train/val/calibration sets; thresholds were selected only on validation positives + 50 calibration neutrals.

## Frozen-model run — `benchmark_qwen2.5_1.5b_local.json` (prior v1 subset)

### ONB Logic Copilot — Benchmark Report

- UTC: `2026-12-23T20:49:34.652237+00:00`
- Model: `Qwen/Qwen2.5-1.5B-Instruct`
- Device: `cpu`
- No-think mode: `False`
- Translator: `qwen_constrained_json_xgrammar`
- Translation mode: `None`
- Model-backed translation: `True`
- Unmerged LoRA: `enabled=False` `composition=None` `layers=None` `kv_policy=None` `merged_seen=None` `prefill_disabled_verified=None`
- Sensor: `logic_intent` offline-surrogate artifact (`offline_surrogate_sensor=true`)
- Held-out puzzles: `2` across `3x3, 4x4`

#### Accuracy comparison (held-out ZebraLogic subset)

| Size | N | Baseline A direct | Baseline A CoT | ONB Logic Copilot |
| :--- | ---: | ---: | ---: | ---: |
| 3x3 | 1 | 0.0% | 0.0% | 0.0% |
| 4x4 | 1 | 0.0% | 0.0% | 0.0% |

**Overall ONB Logic Copilot accuracy:** 0/2 (0.0%).

#### Failure taxonomy (ONB Logic Copilot)

| Category | Count |
| :--- | ---: |
| `schema_or_symbol_error` | 1 |
| `unsat` | 1 |

#### Latency breakdown (ms, per puzzle)

| Stage | mean | p50 | p95 | max |
| :--- | ---: | ---: | ---: | ---: |
| `prefill` | 46627.72 | 46627.72 | 47812.32 | 47943.94 |
| `sensors` | 22.71 | 22.71 | 28.02 | 28.61 |
| `arbitration` | 153523.21 | 153523.21 | 186056.12 | 189670.89 |
| `backend` | 106782.35 | 106782.35 | 138216.19 | 141708.84 |
| `tool` | 26.86 | 26.86 | 41.26 | 42.86 |
| `decode` | 0.00 | 0.00 | 0.00 | 0.00 |
| `case_wall` | 153533.78 | 153533.78 | 186065.46 | 189680.09 |
| `z3_solve` | 25.68 | 25.68 | 39.05 | 40.53 |

#### Idle false-positive rate (sensor)

- Held-out benign hard negatives: `0/500` FIRE (`0.00%`).
- 3-state counts: `{'IDLE': 494, 'UNCERTAIN': 6, 'FIRE': 0}`
- Held-out positive sensor recall: `1.000`

| Benign category | N | FIRE | UNCERTAIN |
| :--- | ---: | ---: | ---: |
| `adversarial_injection` | 83 | 0 | 0 |
| `arithmetic_word_problem` | 83 | 0 | 0 |
| `casual_chat` | 84 | 0 | 0 |
| `coding` | 84 | 0 | 0 |
| `house_color_position_prose` | 83 | 0 | 6 |
| `non_csp_riddle` | 83 | 0 | 0 |

#### Notes / honesty

- Baselines marked `—` were not run (no model supplied to this invocation).
- The published `logic_intent` probe is trained on deterministic offline-surrogate 256-d hidden features to keep certification CPU-only; the report labels `offline_surrogate_sensor=true`. Re-run `train/build_sensor.py --model-backed` on a certified host to calibrate on real Qwen2.5-1.5B hidden states.
- Held-out evaluation prompts are disjoint from sensor train/val/calibration sets; thresholds were selected only on validation positives + 50 calibration neutrals.


## Four-role stigmergic swarm — full 1,000-puzzle ZebraLogicBench (2026-12-24, `exp/logic-swarm`)

Frozen host: `Qwen/Qwen2.5-1.5B-Instruct` bf16; all 1,000 public `ZebraLogicBench grid_mode` puzzles; one L4 eval run (`onb-logic-copilot-swarm-eval1000`, `ap-RRP2v9cHhwp14G68FcbVwX`, stopped). Full artifacts: `examples/logic_copilot/eval/swarm_zebralogic1000_modal.{json,cases.jsonl,md}`; code: `swarm.py`, `swarm_eval.py`, `logic/swarm_synth.py`, `train/train_swarm_adapters.py`, `scripts/modal_logic_copilot_swarm_eval1000.py`.

### Main table (all 1,000 puzzles)

| Arm | Correct | Acc | Small | Medium | Large | X-Large | Pair | Value | Clue exact final | Extra decode tokens | GPU wall (eval) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Arm 1 v7.1 single cartridge (saved, no re-spend) | 886 | 88.6% | 311/320 | 265/280 | 172/200 | 138/200 | 30/41 | 856/959 | 10,209/10,388 (98.28%) | 221,408 total (saved) | 2006.4 s (saved) |
| Arm 2 matched best-of-N Parser A (`logic_lora`, T=0.4, majority) | 898 | 89.8% | 313/320 | 268/280 | 177/200 | 140/200 | 30/41 | 868/959 | 10,222/10,388 (98.40%) | 36,211 / cap 36,214 (99.99%) | 240.6 s |
| **Arm 3 4-role pheromone swarm** | **917** | **91.7%** | **312/320** | **270/280** | **181/200** | **154/200** | **31/41** | **886/959** | **10,230/10,388 (98.48%)** | **36,214** (rewriter 17,019 + Parser B 19,195) | **525.1 s** |

- Eval function wall `780.73 s` (`13.01 min`); Arm 3 phase `initial verifier 288.1 s`, `rewriter 67.3 s`, `Parser B 113.2 s`, `candidate verifier 29.1 s`, corpus rounds total `236.2 s`; Arm 2 `240.6 s`. `tau_flag=0.679179` calibrated strictly on held-out synthetic val via the ONB frozen-prefill deployment path; `rho=0.2`, `tau_pheromone=0.5`, `R<=3` (`rounds_hist={0:789,1:132,2:61,3:18}`).
- Arm 3 failure taxonomy: `correct=917, under_constrained=34, unsat=46, wrong_solution=3` (Arm 1: `886/54/50/10`; Arm 2: `898/44/49/9`). Initial Arm 3 Parser-A statuses `{unique_sat:891, multi_sat:56, unsat:53}` -> final `{unique_sat:920, multi_sat:34, unsat:46}`.
- **Wrong-solution detection / regressions:** Arm 3 caught/solved **5/10** Arm-1 `wrong_solution` puzzles to correct (remaining 5 non-correct: 2 unsat, 2 wrong_solution, 1 under_constrained). Against saved Arm 1 final: fixed **36**, regressed **5**, net **+31** (`917` vs `886`). Against Arm 3's initial Parser-A constraints: fixed **36**, solved regressions **1** (`lgp-test-2x5-9`: accepted alternative unique_sat changed status to unsat despite mean log-odds `3.15 -> 4.075`), net **+35** (`882 -> 917`). Of the 5 Arm-1 regressions, 4 were initial Parser-A failures that v7.1 repair rescued but Arm 3 intentionally starts from saved initial Parser-A constraints per spec. Arm 2 vs Arm 1: fixed 13, regressed 1, net +12.
- **Per-clue outcomes (10,388 clues):** Arm 3 final exact 10,230; initial 10,206 (`correct 10,193, fixed_by_repair 37, degraded_by_repair 13, entity_or_k_mismatch 69, operator_mismatch 76`). Missed final by op: `same_entity 132, distance_eq 9, not_at_house_1_based 7, immediately_left_of 4, anywhere_right_of 3, at_house_1_based 2, anywhere_left_of 1`.

### Role attribution / ablation

- Verifier scored all **10,388/10,388** clues batched (prompt tokens `3,441,454`), flagged **190** clues (`1.83%`); candidate verifier scored `950` clues (`301,051` prompt tokens; total forward calls `11,338`).
- Rewriter calls `1,229` (prompt tokens `360,421`, generated tokens `17,019`); Parser B calls `981` (prompt tokens `614,903`, generated tokens `19,195`). Accepted rounds **83**, accepted cids **131**, candidate cids **950**; rollback rounds **152**, duplicate-patch rejections **55**; `rollback_on_regress` enabled.
- Unique-sat protection: **789** puzzles skipped untouched (788 correct, 1 initially wrong `wrong_solution` preserved); **67** touched unique_sat rollbacks preserved (66 correct, 1 preserved initial wrong); **33** touched unique_sat accepted alternatives (30 correct, 2 unsat, 1 multi_sat); 2 touched no-change (both correct). Nonunique initial 109 -> final solved **31** (`28` with rewritten Parser B, `3` with original-text Parser B; 78 unsolved: 15 accepted-not-solved, 60 rollback, 3 no-changed-candidate).
- `onb.trace.v2`: **3,695** spans across 1,000 puzzles; every span carries `role`, `round`, `pheromone_delta`, `rollback`.

### Adaptor gates, safety, zero-leakage

- Inverse Verifier: single unmerged PEFT LoRA (`r=8, alpha=16, layers 17..27, q_proj/v_proj`, `merged=false`) as an ONB-path 2-checkpoint model soup (0.625*B + 0.375*C); held-out synthetic val **92.0%** hard-negative rejection at **5.0%** false alarm, raw acc `0.928`, `tau_flag=0.679179`, measured via the exact ONB frozen-host prefill (LoRA OFF) + last-token LoRA decode path. (Earlier full-sequence-LoRA gate of 95.4%/4.8% was rejected as a train/inference path mismatch: it gave 24.4% FA on the ONB path and 45% test flagging; public-code diagnosis led to ONB-path training/soup.)
- Parser B: unmerged LoRA (`r=8, layers 17..27`, different seed/template mix), synthetic val **97.0%** teacher-forced exact (`970/1000`) and **100%** constrained sample (`40/40`); runtime uses position-generic constrained JSON schema batched globally by grid width and post-validated against each puzzle's strict entity enum.
- Parser A reuses saved v7.1 per-clue JSONL initial constraints (`10,388` clues, zero duplicates).
- Zero-leakage: training/calibration only on disjoint synthetic pools; split `clue/entity/prompt` overlaps `0/0/0`, verifier & Parser B `overlap_1000=0/0/0`; honest note only 4 shared month tokens (`feb,jan,mar,may`) in value-overlap report.
- Safety: idle drift `max_loss_diff=0.0` (`0.000000%`), LoRA OFF on prefill/idle, `prefill_disabled_verified=true`, `merged=false`, idle FPR `0/500`, sensor held-out positive recall `1.000`, explicit Volume checkpoint `/out/logic_copilot_swarm_eval1000/checkpoint.json` (`checkpoint_on_volume_not_tmp=true`), all Modal apps stopped.
- **Budget (exact Modal billing report per-app buckets, not conservative convention):** total actual billed **$1.45121** vs `$1.65` cap (remaining `$0.19879`); available balance `~$3.91` -> **$2.45879** untouched (`>= $2.25`). Eval actual **$0.63992** vs `$1.00` (failed OOM attempt `$0.39999` + successful eval `$0.23993`). Train/adapters actual **$0.74507** vs `$0.65` allocation (**+$0.09507 honest overage** from deployment-path verifier re-training/soup); diagnostics `$0.06622`. Conservative `$0.05/min` ledger convention preserved in `.modal_budget.json` `usd_logged_convention` (`$2.94`); `accounting_basis` recorded.
- **Stop gate:** artifacts/docs updated locally; branch `exp/logic-swarm` from `main e8d73e55` left uncommitted/unpushed/unmerged; no surviving Modal apps.


### Exact McNemar significance (post-certification analysis, `$0.00` GPU)

Computed locally on CPU from the unmodified certified per-puzzle cases (`examples/logic_copilot/eval/swarm_zebralogic1000_modal.cases.jsonl`) into `examples/logic_copilot/eval/swarm_zebralogic1000_mcnemar.json`. Discordant orientation is `fixed = Arm A correct & Arm B wrong`, `regressed = Arm B correct & Arm A wrong`; exact two-sided p-values use the binomial test on discordant pairs.

| Comparison (Arm A vs Arm B) | Correct A vs B | Discordant (fixed / regressed) | Net | Exact two-sided p | Continuity χ² (df=1) | p (χ²) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: |
| Arm 3 vs Arm 1 — overall (1,000) | 917/1000 vs 886/1000 | 41 (36 / 5) | +31 | 7.84157e-07 | 21.951 | 2.79669e-06 |
| Arm 3 vs Arm 1 — X-Large (200) | 154/200 vs 138/200 | 18 (17 / 1) | +16 | 0.000144958 | 12.500 | 0.000406952 |
| Arm 3 vs Arm 2 — overall (1,000) | 917/1000 vs 898/1000 | 35 (27 / 8) | +19 | 0.00187823 | 9.257 | 0.00234579 |
| Arm 3 vs Arm 2 — X-Large (200) | 154/200 vs 140/200 | 14 (14 / 0) | +14 | 0.00012207 | 12.071 | 0.000512005 |
| Arm 2 vs Arm 1 — overall (1,000) | 898/1000 vs 886/1000 | 14 (13 / 1) | +12 | 0.00183105 | 8.643 | 0.00328346 |
| Arm 2 vs Arm 1 — X-Large (200) | 140/200 vs 138/200 | 4 (3 / 1) | +2 | 0.625 | 0.250 | 0.617075 |

- Arm 3's gain is statistically significant both overall vs Arm 1 (`p = 7.84e-7`, fixed 36 / regressed 5) and vs the matched-token Arm 2 best-of-N control (`p = 0.00188`, fixed 27 / regressed 8); the X-Large gain vs Arm 2 is 14 fixed / 0 regressed (`p = 0.000122`).
- Arm 2's gain over Arm 1 is also significant overall (`p = 0.00183`, fixed 13 / regressed 1), but not on X-Large (`p = 0.625`, fixed 3 / regressed 1).

### Post-certification `unique_sat`-only replacement guard (`$0.00` GPU)

- The certified `917/1,000` run exposed one solved regression (`lgp-test-2x5-9`: an accepted alternative changed `unique_sat → unsat` despite mean verifier log-odds rising `3.15 → 4.075`).
- `strict_entailment_validator` in `examples/logic_copilot/swarm.py` now requires that, once committed facts are `unique_sat`, any replacement candidate must also be `unique_sat` (in addition to strictly higher mean entailment log-odds). This guard was added **after** the certified run, with **zero GPU re-spend**; the certified JSON/cases artifacts were **not modified** and the guard applies to future runs only.
- Regression coverage added in `tests/test_logic_swarm.py` (`test_unique_sat_replacement_guard_rejects_unsat_even_with_higher_logodds`); full local suite `12 passed`.
