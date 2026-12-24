# ONB Logic Copilot — Benchmark Report

- UTC: `2026-12-24T13:00:17.854546+00:00`
- Model: `Qwen/Qwen2.5-1.5B-Instruct`
- Device: `cuda`
- No-think mode: `False`
- Translator: `qwen_constrained_json_xgrammar_per_clue_unmerged_lora_scatter_batch`
- Translation mode: `per_clue`
- Model-backed translation: `True`
- Unmerged LoRA: `enabled=True` `composition=unmerged_lora_x_xgrammar` `layers=[17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27]` `kv_policy=upper_layers_only` `merged_seen=False` `prefill_disabled_verified=True`
- Sensor: `logic_intent` offline-surrogate artifact (`offline_surrogate_sensor=true`)
- Held-out puzzles: `100` across `2x2, 2x3, 2x4, 2x5, 2x6, 3x2, 3x3, 3x4, 3x5, 3x6, 4x2, 4x3, 4x4, 4x5, 4x6, 5x2, 5x3, 5x4, 5x5, 5x6, 6x2, 6x3, 6x4, 6x5, 6x6`

## Accuracy comparison (held-out ZebraLogic subset)

| Size | N | Baseline A direct | Baseline A CoT | ONB Logic Copilot |
| :--- | ---: | ---: | ---: | ---: |
| 2x2 | 4 | — | — | 100.0% |
| 2x3 | 4 | — | — | 100.0% |
| 2x4 | 4 | — | — | 100.0% |
| 2x5 | 4 | — | — | 100.0% |
| 2x6 | 4 | — | — | 100.0% |
| 3x2 | 4 | — | — | 100.0% |
| 3x3 | 4 | — | — | 100.0% |
| 3x4 | 4 | — | — | 75.0% |
| 3x5 | 4 | — | — | 100.0% |
| 3x6 | 4 | — | — | 100.0% |
| 4x2 | 4 | — | — | 100.0% |
| 4x3 | 4 | — | — | 100.0% |
| 4x4 | 4 | — | — | 100.0% |
| 4x5 | 4 | — | — | 100.0% |
| 4x6 | 4 | — | — | 50.0% |
| 5x2 | 4 | — | — | 75.0% |
| 5x3 | 4 | — | — | 100.0% |
| 5x4 | 4 | — | — | 100.0% |
| 5x5 | 4 | — | — | 75.0% |
| 5x6 | 4 | — | — | 100.0% |
| 6x2 | 4 | — | — | 100.0% |
| 6x3 | 4 | — | — | 100.0% |
| 6x4 | 4 | — | — | 100.0% |
| 6x5 | 4 | — | — | 75.0% |
| 6x6 | 4 | — | — | 50.0% |

**Overall ONB Logic Copilot accuracy:** 92/100 (92.0%).

## Failure taxonomy (ONB Logic Copilot)

| Category | Count |
| :--- | ---: |
| `correct` | 92 |
| `under_constrained` | 4 |
| `unsat` | 3 |
| `wrong_solution` | 1 |

## Translation / repair summary

- Translation schema: `onb.logic_translation.v4_per_clue_micro`
- Output tokens per puzzle (mean): `246.4` (max `2076`)
- Repair hops: total `10`, cases with repair `7`, max per case `2`
- First-attempt statuses: `{'multi_sat': 4, 'unique_sat': 93, 'unsat': 3}`
- Repair diversity: applied patch hops `0`, unique signatures `0`, repeated-patch rejections `111`, identical consecutive applied patches `0`, temperature fallbacks `0`
- Tokens/clue: initial mean `20.3`, total mean `23.8`

## Per-clue exact-match accuracy

- Initial: `1022/1037` (`98.6%`)
- Final (after repair): `1022/1037` (`98.6%`)

| Operator | Initial | Final | Total |
| :--- | ---: | ---: | ---: |
| `adjacent` | 45 | 45 | 45 |
| `anywhere_left_of` | 72 | 72 | 72 |
| `anywhere_right_of` | 82 | 82 | 82 |
| `at_house_1_based` | 118 | 118 | 118 |
| `distance_eq` | 49 | 49 | 49 |
| `immediately_left_of` | 110 | 110 | 111 |
| `immediately_right_of` | 0 | 0 | 0 |
| `not_at_house_1_based` | 114 | 114 | 117 |
| `not_same_entity` | 0 | 0 | 0 |
| `same_entity` | 432 | 432 | 443 |

## Latency breakdown (ms, per puzzle)

| Stage | mean | p50 | p95 | max |
| :--- | ---: | ---: | ---: | ---: |
| `prefill` | 210.03 | 102.13 | 789.43 | 2468.12 |
| `sensors` | 11.77 | 11.31 | 15.58 | 19.83 |
| `arbitration` | 2238.30 | 1548.42 | 4903.43 | 35897.88 |
| `backend` | 2093.64 | 1461.68 | 4524.27 | 34277.60 |
| `tool` | 18.51 | 13.16 | 43.51 | 158.74 |
| `decode` | 0.00 | 0.00 | 0.00 | 0.00 |
| `dynamic_grammar` | 18.84 | 15.06 | 31.10 | 191.92 |
| `repair` | 504.84 | 0.00 | 2294.45 | 31869.01 |
| `case_wall` | 2240.13 | 1550.21 | 4905.64 | 35901.03 |
| `z3_solve` | 16.40 | 11.93 | 34.66 | 157.80 |
| `z3_total` | 18.51 | 13.16 | 43.51 | 158.74 |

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

