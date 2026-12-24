# ONB Logic Copilot — Benchmark Report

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

## Accuracy comparison (held-out ZebraLogic subset)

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

## Failure taxonomy (ONB Logic Copilot)

| Category | Count |
| :--- | ---: |
| `correct` | 15 |
| `under_constrained` | 21 |
| `unsat` | 61 |
| `wrong_solution` | 3 |

## Translation / repair summary

- Translation schema: `onb.logic_translation.v4_per_clue_micro`
- Output tokens per puzzle (mean): `329.1` (max `817`)
- Repair hops: total `165`, cases with repair `83`, max per case `2`
- First-attempt statuses: `{'multi_sat': 11, 'unique_sat': 17, 'unsat': 72}`
- Repair diversity: applied patch hops `129`, unique signatures `129`, repeated-patch rejections `168`, identical consecutive applied patches `0`, temperature fallbacks `34`
- Tokens/clue: initial mean `19.9`, total mean `31.7`

## Per-clue exact-match accuracy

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

## Latency breakdown (ms, per puzzle)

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

