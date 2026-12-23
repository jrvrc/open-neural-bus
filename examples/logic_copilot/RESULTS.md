# `onb-logic-copilot` — Verification & Benchmark Report

## Summary of verification gates

- ABI v1 cartridge manifest schema, SHA-256 checksums, Ed25519 signature and strict scoped permissions pass (`tests/test_logic_copilot.py`).
- Sensor artifact envelope (`onb.sensor_artifact.v1`) has 3-state `t_low`/`t_high` thresholds and zero held-out false fires.
- XGrammar schema precompiles on `onb serve` with padded-vocab bitmask handling (extra model-only ids masked `-inf`).
- SQLite policy caps reject oversized domains/categories/clauses, disabled ops, quantifiers/nonlinear/string extensions before Z3.
- Z3 verifier returns minimal `unsat_core_clues`, detects `multi_sat`/`under_constrained`, and enforces the 500 ms timeout.
- Idle/UNCERTAIN bypass returns exact host logits untouched (`max_loss_diff = 0.0`, `drift_pct = 0.0`) with shared prefill KV reuse intact.
- `onb.trace.v1` records validate with `prompt_tokens_added = 0`.
- Compact per-puzzle XGrammar schemas enforce strict entity-value (or `(category,value)` pair) enums and bounded `cid` clue ids; dynamic grammar compile stays in the tens-of-ms range (reported per puzzle).
- Unsatisfiable `multi_sat`/`unsat` translations run a targeted repair loop capped by live SQLite `max_repair_hops` (hard ceiling 2) with `max_solver_timeout_ms=500`.
- Budgeted Modal T4 certification spend: `$0.23`; all Modal apps stopped.

## Diagnosed translation failure & general prompting fix

The first local Qwen2.5-1.5B-Instruct constrained-JSON run on the same held-out 3x3/4x4 subset produced: `failure_taxonomy={'unsat': 1, 'schema_or_symbol_error': 1}`.  Raw outputs showed the model confusing `eq` with `immediately_right_of` and swapping category/value pairs (e.g. `category_b=Drink, value_b=Norwegian`), which the deterministic validator correctly rejected (`unsat` / `unknown_symbol`).  We added a general operator-definition table, an explicit category/value pairing rule, and one unrelated format example to the translation prompt in `logic/zebra_dataset.py` (no eval-specific content, no threshold or held-out-case changes) and re-ran the identical held-out subset below. Repeating the identical subset locally and on a budgeted Modal T4 run confirmed that op/symbol translation remains the bottleneck (`unsat` / `unknown_symbol` / truncated AST), while the sensor, permission gate, SQLite policy and Z3 verifier behaved deterministically. The initial run is retained as `eval/diagnosed_initial_qwen2.5_1.5b_run.json`.

## Full held-out matrix — deterministic pipeline (oracle AST translation)

This run exercises the complete signed-manifest → policy → Z3 → trace pipeline on a stratified held-out ZebraLogic subset across all sizes; the AST is supplied by the generator (not a model), so it validates the symbolic/control-plane half end-to-end and is labelled `model_translation=false`.

### ONB Logic Copilot — Benchmark Report

- UTC: `2026-12-23T20:50:14.371844+00:00`
- Model: `None`
- Device: `cpu`
- Translator: `oracle_template_gold_ast`
- Model-backed translation: `False`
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

## Dev pass v2 — compact per-puzzle translation + bounded repair

Same 5 held-out puzzles (`3x3, 4x4, 5x5, 5x6, 6x6`, seeds unchanged); no held-out tuning. v2 adds deterministic header parsing, per-puzzle XGrammar schemas with strict entity/clue-id enums, `cid`-only compact constraints with self-explanatory operators, 1-based -> 0-based position normalization, compiler symbol canonicalization, and a SQLite-capped repair loop (`max_repair_hops <= 2`). Baselines are unchanged frozen-model direct/CoT runs.

| Metric | v1 (`diagnosed_modal_v1_0of5.json`) | v2 (current) |
| :--- | ---: | ---: |
| Copilot accuracy | 0/5 (0.0%) | 0/5 (0.0%) |
| Failure taxonomy | `{"schema_or_symbol_error": 4, "unsat": 1}` | `{"unsat": 4, "wrong_solution": 1}` |
| Output tokens / puzzle (mean) | 971.2 | 353.2 |
| Repair hops (total) | — | 8 |
| Dynamic grammar compile (ms mean) | — | 39.52 |
| Prefill (ms mean) | 135.64 | 131.19 |
| Decode/backend (ms mean) | 30239.69 | 10688.85 |
| Z3 solve final (ms mean) | 3.46 | 8.83 |
| Z3 total tool (ms mean) | 3.66 | 30.71 |
| Idle FPR | 0.00% | 0.00% |

Per-puzzle XGrammar schema compile_ms ranged `7.94–23.16 ms` across the 5 puzzles (one-time tokenizer-info warmup excluded from the per-case stage).


## Frozen-model run — `benchmark_qwen2.5_1.5b_modal.json`

### ONB Logic Copilot — Benchmark Report

- UTC: `2026-12-23T21:47:05.511101+00:00`
- Model: `Qwen/Qwen2.5-1.5B-Instruct`
- Device: `cuda`
- Translator: `qwen_constrained_json_xgrammar_compact_cid_enum`
- Model-backed translation: `True`
- Sensor: `logic_intent` offline-surrogate artifact (`offline_surrogate_sensor=true`)
- Held-out puzzles: `5` across `3x3, 4x4, 5x5, 5x6, 6x6`

#### Accuracy comparison (held-out ZebraLogic subset)

| Size | N | Baseline A direct | Baseline A CoT | ONB Logic Copilot |
| :--- | ---: | ---: | ---: | ---: |
| 3x3 | 1 | 0.0% | 0.0% | 0.0% |
| 4x4 | 1 | 0.0% | 0.0% | 0.0% |
| 5x5 | 1 | 0.0% | 0.0% | 0.0% |
| 5x6 | 1 | 0.0% | 0.0% | 0.0% |
| 6x6 | 1 | 0.0% | 0.0% | 0.0% |

**Overall ONB Logic Copilot accuracy:** 0/5 (0.0%).

#### Failure taxonomy (ONB Logic Copilot)

| Category | Count |
| :--- | ---: |
| `unsat` | 4 |
| `wrong_solution` | 1 |

#### Translation / repair summary

- Translation schema: `onb.logic_translation.v2_compact_cid_enum`
- Output tokens per puzzle (mean): `353.2` (max `520`)
- Repair hops: total `8`, cases with repair `4`, max per case `2`
- First-attempt statuses: `{'multi_sat': 1, 'unique_sat': 1, 'unsat': 3}`

#### Latency breakdown (ms, per puzzle)

| Stage | mean | p50 | p95 | max |
| :--- | ---: | ---: | ---: | ---: |
| `prefill` | 131.19 | 80.04 | 281.79 | 329.99 |
| `sensors` | 9.45 | 9.17 | 11.80 | 12.24 |
| `arbitration` | 10903.36 | 12259.80 | 15098.52 | 15797.99 |
| `backend` | 10688.85 | 12104.31 | 14873.37 | 15557.25 |
| `tool` | 30.71 | 29.07 | 54.27 | 60.37 |
| `decode` | 0.00 | 0.00 | 0.00 | 0.00 |
| `dynamic_grammar` | 39.52 | 38.93 | 64.74 | 70.40 |
| `repair` | 1941.04 | 2006.48 | 3449.12 | 3658.47 |
| `case_wall` | 10904.77 | 12261.11 | 15099.90 | 15799.39 |
| `z3_solve` | 8.83 | 9.09 | 10.57 | 10.89 |
| `z3_total` | 30.71 | 29.07 | 54.27 | 60.37 |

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

## Frozen-model run — `benchmark_qwen2.5_1.5b_local.json` (prior v1 subset)

### ONB Logic Copilot — Benchmark Report

- UTC: `2026-12-23T20:49:34.652237+00:00`
- Model: `Qwen/Qwen2.5-1.5B-Instruct`
- Device: `cpu`
- Translator: `qwen_constrained_json_xgrammar`
- Model-backed translation: `True`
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
