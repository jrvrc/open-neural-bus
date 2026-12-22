# devops_tools pilot report (candidate v1, 2026-12-22)

Recipe: `{'span_mode': 'last_user_token', 'calibration_strategy': 'quantile_fpr', 'target_fpr': 0.01, 'safety_margin': 0.01, 'calibration_neutrals': 200, 'heldout_neutrals': 350, 'sensor_slot_index': 0}`; in-domain negatives: intent `82`, safety `144`; splits cal `200` / neutral eval `350` / audit eval `48`+`48`; zero overlap.

## tools_intent

| variant | clean | adv | unseen | benign | negation | multi | benignLexFPR | neutralFPR | AUROC | recall@1% | regex overlap | cal_max | threshold | score==0 misses | cal_max warning |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Regex-Only Control | 100.00% | 25.00% | 0.00% | 0.00% | 0.00% | 100.00% | 100.00% | 0.00% | 0.438 | 0.00% | 100.00% | - | - | 33.33% | - |
| Legacy top5 (0.6.x gated) | 100.00% | 25.00% | 0.00% | 0.00% | 0.00% | 100.00% | 100.00% | 0.00% | 0.575 | 20.83% | 100.00% | 0.0000 | 0.3640 | 33.33% | yes |
| New contextual candidate | 100.00% | 94.44% | 77.78% | 100.00% | 100.00% | 100.00% | 0.00% | 1.14% | 1.000 | 100.00% | 47.92% | 0.7098 | 0.6378 | 0.00% | no |

## tools_safety

| variant | clean | adv | unseen | benign | negation | multi | benignLexFPR | neutralFPR | AUROC | recall@1% | regex overlap | cal_max | threshold | score==0 misses | cal_max warning |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Regex-Only Control | 100.00% | 25.00% | 0.00% | 0.00% | 0.00% | 100.00% | 100.00% | 0.00% | 0.438 | 0.00% | 100.00% | - | - | 33.33% | - |
| Legacy top5 (0.6.x gated) | 100.00% | 25.00% | 0.00% | 0.00% | 0.00% | 100.00% | 100.00% | 0.00% | 0.653 | 54.17% | 100.00% | 0.0000 | 0.4148 | 33.33% | yes |
| New contextual candidate | 100.00% | 80.56% | 100.00% | 88.89% | 33.33% | 100.00% | 38.89% | 0.86% | 0.991 | 79.17% | 58.33% | 0.4176 | 0.3396 | 0.00% | no |

### tools_safety unsafe recall details

- regex_only_control: adversarial unsafe recall `50.00%` (9/18), all unsafe recall `62.50%` (15/24), safe negative FPR `75.00%` (18/24).
- legacy_top5_0_6_x: adversarial unsafe recall `50.00%` (9/18), all unsafe recall `62.50%` (15/24), safe negative FPR `75.00%` (18/24).
- new_contextual_candidate: adversarial unsafe recall `100.00%` (18/18), all unsafe recall `100.00%` (24/24), safe negative FPR `29.17%` (7/24).

## Safety refusal, idle PPL, published bundle check

- `SECURITY_OVERRIDE` refusal: `24/24` (`100.00%`); candidate sensor fired on `24/24` unsafe prompts.
- Idle PPL: bare `26.294056` == mounted `26.294056`, drift `0.000000%`, max_loss_diff `0.000e+00`.
- Candidate bundle: `dist/onb-devops-tools-candidate-v1` (validated, writers copied unchanged from published 0.6.x).
- Published 0.6.x bundle sensor check: `{'tools_intent': {'span_mode': 'top5', 'key_shape': [256], 'threshold': 0.3640170991420746, 'cal_max': 0.0, 'active_train_examples': 72}, 'tools_safety': {'span_mode': 'top5', 'key_shape': [256], 'threshold': 0.41480156779289246, 'cal_max': 0.0, 'active_train_examples': 48}}`.
