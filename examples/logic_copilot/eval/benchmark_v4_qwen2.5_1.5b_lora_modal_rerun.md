# ONB Logic Copilot — Benchmark Report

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

## Accuracy comparison (held-out ZebraLogic subset)

| Size | N | Baseline A direct | Baseline A CoT | ONB Logic Copilot |
| :--- | ---: | ---: | ---: | ---: |
| 3x3 | 1 | 0.0% | 0.0% | 100.0% |
| 4x4 | 1 | 0.0% | 0.0% | 100.0% |
| 5x5 | 1 | 0.0% | 0.0% | 100.0% |
| 5x6 | 1 | 0.0% | 0.0% | 100.0% |
| 6x6 | 1 | 0.0% | 0.0% | 100.0% |

**Overall ONB Logic Copilot accuracy:** 5/5 (100.0%).

## Failure taxonomy (ONB Logic Copilot)

| Category | Count |
| :--- | ---: |
| `correct` | 5 |

## Translation / repair summary

- Translation schema: `onb.logic_translation.v4_per_clue_micro`
- Output tokens per puzzle (mean): `298.0` (max `493`)
- Repair hops: total `0`, cases with repair `0`, max per case `0`
- First-attempt statuses: `{'unique_sat': 5}`
- Repair diversity: applied patch hops `0`, unique signatures `0`, repeated-patch rejections `0`, identical consecutive applied patches `0`, temperature fallbacks `0`
- Tokens/clue: initial mean `20.4`, total mean `20.4`

## Per-clue exact-match accuracy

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

## Latency breakdown (ms, per puzzle)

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

