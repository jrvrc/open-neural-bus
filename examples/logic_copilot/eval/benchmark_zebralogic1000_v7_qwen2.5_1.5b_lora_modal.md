# ONB Logic Copilot — Benchmark Report

- UTC: `2026-12-24T13:42:57.098726+00:00`
- Model: `Qwen/Qwen2.5-1.5B-Instruct`
- Device: `cuda`
- No-think mode: `False`
- Translator: `qwen_constrained_json_xgrammar_per_clue_unmerged_lora_scatter_batch`
- Translation mode: `per_clue`
- Model-backed translation: `True`
- Unmerged LoRA: `enabled=True` `composition=unmerged_lora_x_xgrammar` `layers=[17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27]` `kv_policy=upper_layers_only` `merged_seen=False` `prefill_disabled_verified=True`
- Sensor: `logic_intent` offline-surrogate artifact (`offline_surrogate_sensor=true`)
- Held-out puzzles: `1000` across `2x2, 2x3, 2x4, 2x5, 2x6, 3x2, 3x3, 3x4, 3x5, 3x6, 4x2, 4x3, 4x4, 4x5, 4x6, 5x2, 5x3, 5x4, 5x5, 5x6, 6x2, 6x3, 6x4, 6x5, 6x6`

## Accuracy comparison (held-out ZebraLogic subset)

| Size | N | Baseline A direct | Baseline A CoT | ONB Logic Copilot |
| :--- | ---: | ---: | ---: | ---: |
| 2x2 | 40 | — | — | 100.0% |
| 2x3 | 40 | — | — | 95.0% |
| 2x4 | 40 | — | — | 97.5% |
| 2x5 | 40 | — | — | 97.5% |
| 2x6 | 40 | — | — | 97.5% |
| 3x2 | 40 | — | — | 100.0% |
| 3x3 | 40 | — | — | 92.5% |
| 3x4 | 40 | — | — | 97.5% |
| 3x5 | 40 | — | — | 92.5% |
| 3x6 | 40 | — | — | 92.5% |
| 4x2 | 40 | — | — | 97.5% |
| 4x3 | 40 | — | — | 97.5% |
| 4x4 | 40 | — | — | 95.0% |
| 4x5 | 40 | — | — | 87.5% |
| 4x6 | 40 | — | — | 82.5% |
| 5x2 | 40 | — | — | 97.5% |
| 5x3 | 40 | — | — | 87.5% |
| 5x4 | 40 | — | — | 90.0% |
| 5x5 | 40 | — | — | 75.0% |
| 5x6 | 40 | — | — | 72.5% |
| 6x2 | 40 | — | — | 90.0% |
| 6x3 | 40 | — | — | 82.5% |
| 6x4 | 40 | — | — | 72.5% |
| 6x5 | 40 | — | — | 67.5% |
| 6x6 | 40 | — | — | 57.5% |

**Overall ONB Logic Copilot accuracy:** 886/1000 (88.6%).

## Failure taxonomy (ONB Logic Copilot)

| Category | Count |
| :--- | ---: |
| `correct` | 886 |
| `under_constrained` | 54 |
| `unsat` | 50 |
| `wrong_solution` | 10 |

## Translation / repair summary

- Translation schema: `onb.logic_translation.v4_per_clue_micro`
- Output tokens per puzzle (mean): `221.4` (max `797`)
- Repair hops: total `148`, cases with repair `95`, max per case `2`
- First-attempt statuses: `{'multi_sat': 56, 'unique_sat': 891, 'unsat': 53}`
- Repair diversity: applied patch hops `5`, unique signatures `5`, repeated-patch rejections `205`, identical consecutive applied patches `0`, temperature fallbacks `2`
- Tokens/clue: initial mean `20.2`, total mean `21.3`

## Per-clue exact-match accuracy

- Initial: `10206/10388` (`98.2%`)
- Final (after repair): `10209/10388` (`98.3%`)

| Operator | Initial | Final | Total |
| :--- | ---: | ---: | ---: |
| `adjacent` | 499 | 499 | 499 |
| `anywhere_left_of` | 807 | 807 | 810 |
| `anywhere_right_of` | 763 | 763 | 765 |
| `at_house_1_based` | 1216 | 1217 | 1217 |
| `distance_eq` | 513 | 513 | 521 |
| `immediately_left_of` | 1033 | 1033 | 1043 |
| `immediately_right_of` | 0 | 0 | 0 |
| `not_at_house_1_based` | 1272 | 1272 | 1284 |
| `not_same_entity` | 0 | 0 | 0 |
| `same_entity` | 4103 | 4105 | 4249 |

## Latency breakdown (ms, per puzzle)

| Stage | mean | p50 | p95 | max |
| :--- | ---: | ---: | ---: | ---: |
| `prefill` | 143.63 | 101.43 | 359.10 | 1901.17 |
| `sensors` | 11.47 | 11.19 | 14.89 | 23.22 |
| `arbitration` | 1966.98 | 1563.30 | 4580.11 | 10466.98 |
| `backend` | 1837.60 | 1478.27 | 4230.55 | 9994.79 |
| `tool` | 17.11 | 12.87 | 39.86 | 154.88 |
| `decode` | 0.00 | 0.00 | 0.00 | 0.00 |
| `dynamic_grammar` | 18.87 | 15.45 | 41.02 | 122.04 |
| `repair` | 251.46 | 0.00 | 2298.47 | 8363.20 |
| `case_wall` | 1968.77 | 1565.07 | 4581.97 | 10469.31 |
| `z3_solve` | 14.70 | 11.64 | 32.78 | 154.00 |
| `z3_total` | 17.11 | 12.87 | 39.86 | 154.88 |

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

