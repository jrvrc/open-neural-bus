# ONB Logic Copilot — Benchmark Report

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

## Accuracy comparison (held-out ZebraLogic subset)

| Size | N | Baseline A direct | Baseline A CoT | ONB Logic Copilot |
| :--- | ---: | ---: | ---: | ---: |
| 3x3 | 1 | 0.0% | 0.0% | 100.0% |
| 4x4 | 1 | 0.0% | 0.0% | 0.0% |
| 5x5 | 1 | 0.0% | 0.0% | 0.0% |
| 5x6 | 1 | 0.0% | 0.0% | 0.0% |
| 6x6 | 1 | 0.0% | 0.0% | 0.0% |

**Overall ONB Logic Copilot accuracy:** 1/5 (20.0%).

## Failure taxonomy (ONB Logic Copilot)

| Category | Count |
| :--- | ---: |
| `correct` | 1 |
| `unsat` | 4 |

## Translation / repair summary

- Translation schema: `onb.logic_translation.v4_per_clue_micro`
- Output tokens per puzzle (mean): `600.6` (max `1165`)
- Repair hops: total `8`, cases with repair `4`, max per case `2`
- First-attempt statuses: `{'multi_sat': 1, 'unique_sat': 1, 'unsat': 3}`
- Repair diversity: applied patch hops `5`, unique signatures `5`, repeated-patch rejections `28`, identical consecutive applied patches `0`, temperature fallbacks `1`
- Tokens/clue: initial mean `19.9`, total mean `41.1`

## Per-clue exact-match accuracy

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

## Latency breakdown (ms, per puzzle)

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

## Idle false-positive rate (sensor)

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

## Idle bypass / drift invariant (LoRA OFF + no mask)

- Prompts checked: `3`
- `max_logits_abs_diff`: `0.0`
- `max_loss_diff`: `0.0`
- `drift_pct`: `0.0`
- `filter_logits_identity`: `True`
- `backend_inactive`: `True`
- `lora_wrappers_disabled`: `True`

## Notes / honesty

- Baselines marked `—` were not run (no model supplied to this invocation).
- The published `logic_intent` probe is trained on deterministic offline-surrogate 256-d hidden features to keep certification CPU-only; the report labels `offline_surrogate_sensor=true`. Re-run `train/build_sensor.py --model-backed` on a certified host to calibrate on real Qwen2.5-1.5B hidden states.
- Held-out evaluation prompts are disjoint from sensor train/val/calibration sets; thresholds were selected only on validation positives + 50 calibration neutrals.

