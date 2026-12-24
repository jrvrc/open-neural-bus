# ONB Logic Copilot — Benchmark Report

- UTC: `2026-12-24T10:52:17.453102+00:00`
- Model: `Qwen/Qwen2.5-1.5B-Instruct`
- Device: `cuda`
- No-think mode: `False`
- Translator: `qwen_constrained_json_xgrammar_per_clue_unmerged_lora`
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
| 2x4 | 4 | — | — | 75.0% |
| 2x5 | 4 | — | — | 100.0% |
| 2x6 | 4 | — | — | 75.0% |
| 3x2 | 4 | — | — | 75.0% |
| 3x3 | 4 | — | — | 75.0% |
| 3x4 | 4 | — | — | 50.0% |
| 3x5 | 4 | — | — | 75.0% |
| 3x6 | 4 | — | — | 100.0% |
| 4x2 | 4 | — | — | 100.0% |
| 4x3 | 4 | — | — | 75.0% |
| 4x4 | 4 | — | — | 75.0% |
| 4x5 | 4 | — | — | 100.0% |
| 4x6 | 4 | — | — | 25.0% |
| 5x2 | 4 | — | — | 25.0% |
| 5x3 | 4 | — | — | 75.0% |
| 5x4 | 4 | — | — | 25.0% |
| 5x5 | 4 | — | — | 50.0% |
| 5x6 | 4 | — | — | 75.0% |
| 6x2 | 4 | — | — | 75.0% |
| 6x3 | 4 | — | — | 50.0% |
| 6x4 | 4 | — | — | 75.0% |
| 6x5 | 4 | — | — | 25.0% |
| 6x6 | 4 | — | — | 25.0% |

**Overall ONB Logic Copilot accuracy:** 68/100 (68.0%).

## Failure taxonomy (ONB Logic Copilot)

| Category | Count |
| :--- | ---: |
| `correct` | 68 |
| `under_constrained` | 11 |
| `unsat` | 12 |
| `wrong_solution` | 9 |

## Translation / repair summary

- Translation schema: `onb.logic_translation.v4_per_clue_micro`
- Output tokens per puzzle (mean): `327.8` (max `1739`)
- Repair hops: total `55`, cases with repair `30`, max per case `2`
- First-attempt statuses: `{'multi_sat': 11, 'unique_sat': 72, 'unsat': 17}`
- Repair diversity: applied patch hops `5`, unique signatures `5`, repeated-patch rejections `180`, identical consecutive applied patches `0`, temperature fallbacks `3`
- Tokens/clue: initial mean `20.3`, total mean `31.6`

## Per-clue exact-match accuracy

- Initial: `904/1037` (`87.2%`)
- Final (after repair): `909/1037` (`87.7%`)

| Operator | Initial | Final | Total |
| :--- | ---: | ---: | ---: |
| `adjacent` | 44 | 44 | 45 |
| `anywhere_left_of` | 56 | 58 | 72 |
| `anywhere_right_of` | 78 | 78 | 82 |
| `at_house_1_based` | 117 | 117 | 118 |
| `distance_eq` | 30 | 31 | 49 |
| `immediately_left_of` | 107 | 107 | 111 |
| `immediately_right_of` | 0 | 0 | 0 |
| `not_at_house_1_based` | 113 | 113 | 117 |
| `not_same_entity` | 0 | 0 | 0 |
| `same_entity` | 359 | 361 | 443 |

## Latency breakdown (ms, per puzzle)

| Stage | mean | p50 | p95 | max |
| :--- | ---: | ---: | ---: | ---: |
| `prefill` | 559.43 | 344.49 | 1956.20 | 2815.17 |
| `sensors` | 11.68 | 11.15 | 15.51 | 22.80 |
| `arbitration` | 12597.86 | 7604.27 | 43422.20 | 66881.27 |
| `backend` | 12419.76 | 7516.29 | 42795.32 | 65822.79 |
| `tool` | 22.01 | 14.54 | 59.65 | 158.09 |
| `decode` | 0.00 | 0.00 | 0.00 | 0.00 |
| `dynamic_grammar` | 38.92 | 22.92 | 133.18 | 233.00 |
| `repair` | 4509.49 | 0.00 | 32669.97 | 50353.54 |
| `case_wall` | 12599.66 | 7606.04 | 43424.86 | 66883.31 |
| `z3_solve` | 15.60 | 11.81 | 32.45 | 157.17 |
| `z3_total` | 22.01 | 14.54 | 59.65 | 158.09 |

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

