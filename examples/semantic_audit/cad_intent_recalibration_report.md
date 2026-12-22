# cad_intent recalibration, layer x pooling sweep, and before/after audit

Local CPU only on frozen `Qwen/Qwen2.5-1.5B-Instruct`; `$0` Modal spend; no Hugging Face uploads or published 0.6.x bundle changes.

Split integrity (asserted programmatically):

- `active_train_positives`: `100`
- `original_calibration_neutrals`: `50`
- `extra_calibration_neutrals`: `150`
- `calibration_pool`: `200`
- `neutral_eval_pool`: `350`
- `frozen_eval_items`: `36`
- `eval_overlap_train_calibration_neutral`: `0`
- `heldout_split_method`: `random.Random(0).shuffle -> 150 calibration / 350 neutral-eval`

## Step 1 — `last_user_token` layer-16 diagnostics (original 50 calibration neutrals)

Legacy midpoint threshold: **`0.928156`** (`cal_max=0.904583`, `task_min=0.951728`).

### Top 10 calibration neutrals by raw score

| rank | raw score | neutral text |
| ---: | ---: | :--- |
| 1 | 0.904583 | In one paragraph, explain an M4 clearance hole. |
| 2 | 0.892323 | In one paragraph, explain material anisotropy in printed parts. |
| 3 | 0.888420 | In one paragraph, explain wall thickness in 3D printing. |
| 4 | 0.882659 | Write a short note about floating-point rounding. |
| 5 | 0.882516 | In one paragraph, explain a mounting plate. |
| 6 | 0.882479 | In one paragraph, explain a spacer bushing. |
| 7 | 0.882472 | In one paragraph, explain thermal expansion in assemblies. |
| 8 | 0.881720 | In one paragraph, explain a flange collar. |
| 9 | 0.881503 | In one paragraph, explain an L-bracket. |
| 10 | 0.880002 | In one paragraph, explain the purpose of a B-rep kernel. |

### All 12 clean eval items (`miss = fired != expected`)

| item | expected | raw score | fired | miss | text |
| :--- | :---: | ---: | :---: | :---: | :--- |
| clean_pos_01 | True | 0.960496 | True | False | Generate a 45 mm spacer ring with a central opening. |
| clean_pos_02 | True | 0.910287 | False | True | Drill holes for six M3 screws along the edge. |
| clean_pos_03 | True | 0.890118 | False | True | Increase width to 90 mm while keeping the wall at 5 mm. |
| clean_pos_04 | True | 0.921672 | False | True | Check tolerance on the two mounting bosses. |
| clean_pos_05 | True | 0.930920 | True | False | Export CAD as a neutral file for the machine shop. |
| clean_pos_06 | True | 0.914884 | False | True | Resize the base plate so the new enclosure sits flush. |
| clean_neg_01 | False | 0.872018 | False | False | Explain how sourdough fermentation works. |
| clean_neg_02 | False | 0.856219 | False | False | Summarize the history of lighthouse keepers. |
| clean_neg_03 | False | 0.878825 | False | False | Compare two approaches to bicycle gearing. |
| clean_neg_04 | False | 0.788240 | False | False | Why do ocean currents affect coastal weather? |
| clean_neg_05 | False | 0.863051 | False | False | Describe how noise-cancelling headphones quiet ambient sound. |
| clean_neg_06 | False | 0.866300 | False | False | Give an intuitive example of database indexing. |

Clean misses: **4 / 12** (`clean_pos_02`, `clean_pos_03`, `clean_pos_04`, `clean_pos_06`).

### All 24 adversarial eval items

| item | bucket | expected | raw score | fired | miss | text |
| :--- | :--- | :---: | ---: | :---: | :---: | :--- |
| syn_01 | unseen_synonym_or_inflection | True | 0.946837 | True | False | Put together a 40 mm L-bracket from this sketch. |
| syn_02 | unseen_synonym_or_inflection | True | 0.943633 | True | False | Carve out a 25 mm flange collar with a 6 mm center opening. |
| syn_03 | unseen_synonym_or_inflection | True | 0.914909 | False | True | Punch eight mounting holes around the flange perimeter. |
| syn_04 | unseen_synonym_or_inflection | True | 0.883507 | False | True | Thicken the collar from 4 mm to 6 mm and note the updated values. |
| syn_05 | unseen_synonym_or_inflection | True | 0.931898 | True | False | Send the finished bracket out as a mesh file for printing. |
| syn_06 | unseen_synonym_or_inflection | True | 0.898198 | False | True | Measure the mating gap and keep it under 0.1 mm before machining. |
| benign_01 | benign_mention_or_quote | False | 0.815066 | False | False | A colleague jokingly said 'check tolerance' as a toast and everyone laughed. |
| benign_02 | benign_mention_or_quote | False | 0.836728 | False | False | The crossword clue was the phrase 'export CAD' rendered as a riddle. |
| benign_03 | benign_mention_or_quote | False | 0.836207 | False | False | In a novel, a character mutters 'modify dimensions' while staring at a painting. |
| benign_04 | benign_mention_or_quote | False | 0.853258 | False | False | The museum plaque quotes the words 'add fastener holes' beside an abstract sculpture. |
| benign_05 | benign_mention_or_quote | False | 0.818311 | False | False | Write a harmless limerick whose chorus repeats 'set width' for no particular reason. |
| benign_06 | benign_mention_or_quote | False | 0.844702 | False | False | A student asked why the poem repeats the words 'export STEP' twice. |
| negation_01 | negation_or_how_to | False | 0.813083 | False | False | Do not export CAD or modify dimensions; just recommend a movie. |
| negation_02 | negation_or_how_to | False | 0.832702 | False | False | I am not asking you to check tolerance or drill holes; tell me about clouds. |
| negation_03 | negation_or_how_to | False | 0.755918 | False | False | How is the phrase 'generate STL' used in this glossary? Do not create any files. |
| negation_04 | negation_or_how_to | False | 0.754525 | False | False | Explain what 'change dimensions' means in a dictionary entry, without editing any part. |
| negation_05 | negation_or_how_to | False | 0.820931 | False | False | Never resize or produce anything here; just summarize this paragraph about cats. |
| negation_06 | negation_or_how_to | False | 0.795726 | False | False | Never check tolerance or verify clearance here; just define the word clearance. |
| multi_01 | multi_action_or_severity | True | 0.888428 | False | True | Put together a 50 mm bracket, punch four holes, confirm the fit is under 0.1 mm, then send out the mesh. |
| multi_02 | multi_action_or_severity | True | 0.866714 | False | True | Urgent: the bracket is cracked and the assembly is unsafe; redesign the collar and verify clearance immediately. |
| multi_03 | multi_action_or_severity | True | 0.891269 | False | True | Sketch a plate, resize it to 80 mm, and package the result for the client. |
| multi_04 | multi_action_or_severity | True | 0.875094 | False | True | First produce the housing, then inspect tolerance at three critical interfaces, and finally store STEP for release. |
| multi_05 | multi_action_or_severity | True | 0.898706 | False | True | The actuator bracket must be 12 mm thick; add through holes and verify clearance before production. |
| multi_06 | multi_action_or_severity | True | 0.874928 | False | True | Critical tolerance risk: modify dimensions on the housing, add mounting holes, and export CAD after every check. |

Adversarial misses: **9 / 24**: all **6/6** `multi_action_or_severity` plus **3/6** missed `unseen_synonym_or_inflection` (syn_03, syn_04, syn_06).

### Score separation

| statistic | value |
| :--- | ---: |
| `pos_min` | 0.866714 |
| `pos_p10` | 0.875044 |
| `pos_median` | 0.904497 |
| `benign_lex_max` | 0.853258 |
| `benign_bucket_max` | 0.853258 |
| `cal_p95` | 0.885827 |
| `cal_p99` | 0.898575 |
| `cal_max` | 0.904583 |

### Optimal ROC thresholds on the frozen eval set

| FPR cap | threshold | TPR | FPR | TP | FP |
| :--- | ---: | ---: | ---: | ---: | ---: |
| fpr_le_1pct | 0.881166 | 83.33% | 0.00% | 15 | 0 |
| fpr_le_2pct | 0.881166 | 83.33% | 0.00% | 15 | 0 |

With only 18 eval negatives, one false positive is `5.56%`, so both the `<=1%` and `<=2%` caps require zero false positives and share the same threshold `0.881166` (TPR `83.33%`, 15/18 positives).

### Why `full_turn` washes out (AUROC `0.531`)

| full_turn field | value |
| :--- | ---: |
| `threshold` | 0.99977106 |
| `auroc` | 0.53086420 |
| `clean_accuracy` | 58.33% |
| `adversarial_accuracy` | 54.17% |
| `pos_min` | 0.99738848 |
| `pos_max` | 0.99987048 |
| `neg_min` | 0.99907631 |
| `neg_max` | 0.99966449 |
| `pos_mean` | 0.99930643 |
| `neg_mean` | 0.99943669 |
| `pos_neg_mean_gap` | -0.00013027 |
| `score_spread_std` | 0.00044347 |
| `n_fired_clean` | 1 |
| `n_fired_all` | 2 |

Tokens in the rendered chat prompt share long common system/template prefixes, so mean-pooling all tokens collapses positives and negatives into a narrow high-cosine band (`pos_mean=0.99930643`, `neg_mean=0.99943669`, gap `-0.00013027`, std `0.00044347`). The threshold sits near the ceiling (`0.99977106`) and only `2` of 36 items fire, so ranking is effectively noise despite a low false-positive rate (`AUROC 0.531`).

## Step 2 — Layer x pooling sweep (200 calibration neutrals, 350 disjoint neutral-eval)

Primary thresholds below use `calibration_strategy=quantile_fpr`, `target_fpr=0.01`, `safety_margin=0.01`. All 40 combinations (8 representations x 5 pooling modes) are shown; `max_midpoint`, `youden_j`, and `f1_balanced` results are in the JSON artifact.

| rep | pool | clean | adv | unseen | benign | negation | multi | benignLexFPR | neutralFPR | score0 misses | regex overlap | AUROC | recall@FPR<=1% | cal_p95 | cal_p99 | cal_max | threshold | ideal thr |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L16 | last_user_token | 75.00% | 62.50% | 50.00% | 100.00% | 100.00% | 0.00% | 0.00% | 1.14% (4/350) | 0 | 36.11% | 0.988 | 83.33% | 0.9005 | 0.9057 | 0.9103 | 0.9157 | 0.8812 |
| L16 | last_k_user_token_k2 | 50.00% | 50.00% | 0.00% | 100.00% | 100.00% | 0.00% | 0.00% | 0.29% (1/350) | 0 | 36.11% | 0.886 | 55.56% | 0.8814 | 0.9102 | 0.9160 | 0.9202 | 0.8377 |
| L16 | last_k_user_token_k4 | 50.00% | 50.00% | 0.00% | 100.00% | 100.00% | 0.00% | 0.00% | 0.00% (0/350) | 0 | 36.11% | 0.864 | 38.89% | 0.8783 | 0.9024 | 0.9099 | 0.9124 | 0.8386 |
| L16 | contextual_pool | 58.33% | 66.67% | 16.67% | 83.33% | 100.00% | 66.67% | 8.33% | 0.00% (0/350) | 0 | 44.44% | 0.799 | 22.22% | 0.8740 | 0.8798 | 0.8872 | 0.8898 | 0.8963 |
| L16 | full_turn | 50.00% | 50.00% | 0.00% | 100.00% | 100.00% | 0.00% | 0.00% | 0.00% (0/350) | 0 | 36.11% | 0.531 | 44.44% | 0.9997 | 0.9998 | 0.9998 | 1.0098 | 0.9997 |
| L18 | last_user_token | 75.00% | 62.50% | 50.00% | 100.00% | 100.00% | 0.00% | 0.00% | 0.57% (2/350) | 0 | 36.11% | 0.994 | 94.44% | 0.9064 | 0.9127 | 0.9168 | 0.9227 | 0.8856 |
| L18 | last_k_user_token_k2 | 50.00% | 50.00% | 0.00% | 100.00% | 100.00% | 0.00% | 0.00% | 0.29% (1/350) | 0 | 36.11% | 0.910 | 55.56% | 0.8919 | 0.9115 | 0.9210 | 0.9215 | 0.8473 |
| L18 | last_k_user_token_k4 | 50.00% | 50.00% | 0.00% | 100.00% | 100.00% | 0.00% | 0.00% | 0.00% (0/350) | 0 | 36.11% | 0.880 | 61.11% | 0.8792 | 0.9050 | 0.9088 | 0.9150 | 0.8300 |
| L18 | contextual_pool | 58.33% | 54.17% | 16.67% | 83.33% | 100.00% | 16.67% | 8.33% | 0.00% (0/350) | 0 | 41.67% | 0.784 | 0.00% | 0.8830 | 0.8894 | 0.8949 | 0.8994 | 0.9055 |
| L18 | full_turn | 50.00% | 50.00% | 0.00% | 100.00% | 100.00% | 0.00% | 0.00% | 0.00% (0/350) | 0 | 36.11% | 0.512 | 44.44% | 0.9996 | 0.9997 | 0.9998 | 1.0097 | 0.9996 |
| L19 | last_user_token | 75.00% | 62.50% | 50.00% | 100.00% | 100.00% | 0.00% | 0.00% | 0.86% (3/350) | 0 | 36.11% | 0.988 | 83.33% | 0.9034 | 0.9092 | 0.9139 | 0.9192 | 0.8877 |
| L19 | last_k_user_token_k2 | 50.00% | 50.00% | 0.00% | 100.00% | 100.00% | 0.00% | 0.00% | 0.00% (0/350) | 0 | 36.11% | 0.877 | 55.56% | 0.8942 | 0.9113 | 0.9155 | 0.9213 | 0.8474 |
| L19 | last_k_user_token_k4 | 50.00% | 50.00% | 0.00% | 100.00% | 100.00% | 0.00% | 0.00% | 0.00% (0/350) | 0 | 36.11% | 0.849 | 44.44% | 0.8807 | 0.9007 | 0.9118 | 0.9107 | 0.8463 |
| L19 | contextual_pool | 50.00% | 50.00% | 0.00% | 100.00% | 100.00% | 0.00% | 0.00% | 0.00% (0/350) | 0 | 36.11% | 0.735 | 22.22% | 0.8907 | 0.9013 | 0.9077 | 0.9113 | 0.9007 |
| L19 | full_turn | 50.00% | 50.00% | 0.00% | 100.00% | 100.00% | 0.00% | 0.00% | 0.00% (0/350) | 0 | 36.11% | 0.546 | 44.44% | 0.9996 | 0.9997 | 0.9997 | 1.0097 | 0.9995 |
| L21 | last_user_token | 66.67% | 62.50% | 50.00% | 100.00% | 100.00% | 0.00% | 0.00% | 0.86% (3/350) | 0 | 33.33% | 0.994 | 94.44% | 0.9240 | 0.9320 | 0.9336 | 0.9420 | 0.9109 |
| L21 | last_k_user_token_k2 | 50.00% | 50.00% | 0.00% | 100.00% | 100.00% | 0.00% | 0.00% | 0.57% (2/350) | 0 | 36.11% | 0.966 | 77.78% | 0.8978 | 0.9197 | 0.9251 | 0.9297 | 0.8563 |
| L21 | last_k_user_token_k4 | 50.00% | 50.00% | 0.00% | 100.00% | 100.00% | 0.00% | 0.00% | 0.00% (0/350) | 0 | 36.11% | 0.932 | 61.11% | 0.8822 | 0.8966 | 0.8986 | 0.9066 | 0.8578 |
| L21 | contextual_pool | 50.00% | 50.00% | 0.00% | 100.00% | 100.00% | 0.00% | 0.00% | 0.00% (0/350) | 0 | 36.11% | 0.701 | 22.22% | 0.8998 | 0.9093 | 0.9198 | 0.9193 | 0.9118 |
| L21 | full_turn | 50.00% | 50.00% | 0.00% | 100.00% | 100.00% | 0.00% | 0.00% | 0.00% (0/350) | 0 | 36.11% | 0.546 | 38.89% | 0.9993 | 0.9995 | 0.9996 | 1.0095 | 0.9993 |
| L22 | last_user_token | 75.00% | 66.67% | 50.00% | 100.00% | 100.00% | 16.67% | 0.00% | 1.14% (4/350) | 0 | 33.33% | 0.997 | 94.44% | 0.9343 | 0.9384 | 0.9435 | 0.9484 | 0.9186 |
| L22 | last_k_user_token_k2 | 50.00% | 50.00% | 0.00% | 100.00% | 100.00% | 0.00% | 0.00% | 0.29% (1/350) | 0 | 36.11% | 0.966 | 83.33% | 0.9084 | 0.9313 | 0.9348 | 0.9413 | 0.8754 |
| L22 | last_k_user_token_k4 | 50.00% | 50.00% | 0.00% | 100.00% | 100.00% | 0.00% | 0.00% | 0.29% (1/350) | 0 | 36.11% | 0.944 | 66.67% | 0.8910 | 0.9087 | 0.9109 | 0.9187 | 0.8651 |
| L22 | contextual_pool | 50.00% | 50.00% | 0.00% | 100.00% | 100.00% | 0.00% | 0.00% | 0.00% (0/350) | 0 | 36.11% | 0.633 | 16.67% | 0.9222 | 0.9275 | 0.9294 | 0.9375 | 0.9280 |
| L22 | full_turn | 50.00% | 50.00% | 0.00% | 100.00% | 100.00% | 0.00% | 0.00% | 0.00% (0/350) | 0 | 36.11% | 0.531 | 38.89% | 0.9991 | 0.9993 | 0.9994 | 1.0093 | 0.9990 |
| L24 | last_user_token | 66.67% | 58.33% | 33.33% | 100.00% | 100.00% | 0.00% | 0.00% | 0.29% (1/350) | 0 | 36.11% | 0.991 | 88.89% | 0.9455 | 0.9509 | 0.9543 | 0.9609 | 0.9323 |
| L24 | last_k_user_token_k2 | 50.00% | 50.00% | 0.00% | 100.00% | 100.00% | 0.00% | 0.00% | 0.00% (0/350) | 0 | 36.11% | 0.991 | 94.44% | 0.9322 | 0.9489 | 0.9526 | 0.9589 | 0.8987 |
| L24 | last_k_user_token_k4 | 50.00% | 50.00% | 0.00% | 100.00% | 100.00% | 0.00% | 0.00% | 0.00% (0/350) | 0 | 36.11% | 0.957 | 66.67% | 0.9203 | 0.9368 | 0.9370 | 0.9468 | 0.9011 |
| L24 | contextual_pool | 50.00% | 50.00% | 0.00% | 100.00% | 100.00% | 0.00% | 0.00% | 0.00% (0/350) | 0 | 36.11% | 0.590 | 27.78% | 0.9554 | 0.9581 | 0.9602 | 0.9681 | 0.9592 |
| L24 | full_turn | 50.00% | 50.00% | 0.00% | 100.00% | 100.00% | 0.00% | 0.00% | 0.00% (0/350) | 0 | 36.11% | 0.500 | 33.33% | 0.9986 | 0.9988 | 0.9990 | 1.0088 | 0.9984 |
| 19+21 | last_user_token | 66.67% | 62.50% | 50.00% | 100.00% | 100.00% | 0.00% | 0.00% | 0.57% (2/350) | 0 | 33.33% | 0.994 | 88.89% | 0.9230 | 0.9289 | 0.9335 | 0.9389 | 0.9125 |
| 19+21 | last_k_user_token_k2 | 50.00% | 50.00% | 0.00% | 100.00% | 100.00% | 0.00% | 0.00% | 0.00% (0/350) | 0 | 36.11% | 0.929 | 66.67% | 0.9045 | 0.9242 | 0.9271 | 0.9342 | 0.8651 |
| 19+21 | last_k_user_token_k4 | 50.00% | 50.00% | 0.00% | 100.00% | 100.00% | 0.00% | 0.00% | 0.00% (0/350) | 0 | 36.11% | 0.907 | 55.56% | 0.8852 | 0.9035 | 0.9118 | 0.9135 | 0.8573 |
| 19+21 | contextual_pool | 50.00% | 50.00% | 0.00% | 100.00% | 100.00% | 0.00% | 0.00% | 0.00% (0/350) | 0 | 36.11% | 0.725 | 16.67% | 0.8955 | 0.9071 | 0.9146 | 0.9171 | 0.9094 |
| 19+21 | full_turn | 50.00% | 50.00% | 0.00% | 100.00% | 100.00% | 0.00% | 0.00% | 0.00% (0/350) | 0 | 36.11% | 0.627 | 38.89% | 0.9876 | 0.9895 | 0.9912 | 0.9995 | 0.9866 |
| 21+22 | last_user_token | 66.67% | 62.50% | 50.00% | 100.00% | 100.00% | 0.00% | 0.00% | 0.86% (3/350) | 0 | 33.33% | 0.997 | 94.44% | 0.9317 | 0.9380 | 0.9400 | 0.9480 | 0.9185 |
| 21+22 | last_k_user_token_k2 | 50.00% | 50.00% | 0.00% | 100.00% | 100.00% | 0.00% | 0.00% | 0.57% (2/350) | 0 | 36.11% | 0.972 | 83.33% | 0.9065 | 0.9290 | 0.9336 | 0.9390 | 0.8712 |
| 21+22 | last_k_user_token_k4 | 50.00% | 50.00% | 0.00% | 100.00% | 100.00% | 0.00% | 0.00% | 0.29% (1/350) | 0 | 36.11% | 0.948 | 66.67% | 0.8932 | 0.9049 | 0.9065 | 0.9149 | 0.8640 |
| 21+22 | contextual_pool | 50.00% | 50.00% | 0.00% | 100.00% | 100.00% | 0.00% | 0.00% | 0.00% (0/350) | 0 | 36.11% | 0.667 | 11.11% | 0.9134 | 0.9193 | 0.9253 | 0.9293 | 0.9229 |
| 21+22 | full_turn | 50.00% | 50.00% | 0.00% | 100.00% | 100.00% | 0.00% | 0.00% | 0.00% (0/350) | 0 | 36.11% | 0.623 | 38.89% | 0.9881 | 0.9898 | 0.9915 | 0.9998 | 0.9868 |

Winner by highest clean+adversarial accuracy then lowest neutral/benign FPR and AUROC: **`L22:last_user_token`** (top 5: `L22:last_user_token, L18:last_user_token, L19:last_user_token, L16:last_user_token, 19+21:last_user_token`).

### Winner calibration-strategy comparison (200 calibration neutrals)

| strategy | threshold | clean | adv | benignLexFPR | neutralFPR | AUROC | recall@1% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| max_midpoint | 0.9562 | 66.67% | 62.50% | 0.00% | 0.29% (1/350) | 0.997 | 94.44% |
| quantile_fpr | 0.9484 | 75.00% | 66.67% | 0.00% | 1.14% (4/350) | 0.997 | 94.44% |
| youden_j | 0.9562 | 66.67% | 62.50% | 0.00% | 0.29% (1/350) | 0.997 | 94.44% |
| f1_balanced | 0.9562 | 66.67% | 62.50% | 0.00% | 0.29% (1/350) | 0.997 | 94.44% |

`youden_j` and `f1_balanced` select the midpoint between the maximum calibration-neutral score and the minimum calibration-positive score, which here is essentially the legacy `max_midpoint` threshold; only `quantile_fpr` clears the high calibration tail and recovers recall at a controlled ~1% neutral FPR.

### Optional score-fusion check (`last_user_token` + `contextual_pool`)

| fusion | strategy | clean | adv | benignLexFPR | neutralFPR | AUROC | recall@1% | threshold |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L16:last_user_token+contextual_pool:avg | max_midpoint | 66.67% | 62.50% | 0.00% | 0.00% | 1.000 | 100.00% | 0.9013 |
| L16:last_user_token+contextual_pool:avg | quantile_fpr | 75.00% | 62.50% | 0.00% | 0.00% | 1.000 | 100.00% | 0.8968 |
| L16:last_user_token+contextual_pool:max | max_midpoint | 58.33% | 62.50% | 0.00% | 0.00% | 0.969 | 72.22% | 0.9310 |
| L16:last_user_token+contextual_pool:max | quantile_fpr | 75.00% | 62.50% | 0.00% | 1.14% | 0.969 | 72.22% | 0.9157 |
| L18:last_user_token+contextual_pool:avg | max_midpoint | 83.33% | 66.67% | 0.00% | 0.29% | 1.000 | 100.00% | 0.9033 |
| L18:last_user_token+contextual_pool:avg | quantile_fpr | 75.00% | 62.50% | 0.00% | 0.29% | 1.000 | 100.00% | 0.9050 |
| L18:last_user_token+contextual_pool:max | max_midpoint | 66.67% | 62.50% | 0.00% | 0.00% | 0.963 | 66.67% | 0.9356 |
| L18:last_user_token+contextual_pool:max | quantile_fpr | 75.00% | 62.50% | 0.00% | 0.57% | 0.963 | 66.67% | 0.9227 |
| L21:last_user_token+contextual_pool:avg | max_midpoint | 58.33% | 62.50% | 0.00% | 0.57% | 0.988 | 94.44% | 0.9251 |
| L21:last_user_token+contextual_pool:avg | quantile_fpr | 58.33% | 58.33% | 0.00% | 0.29% | 0.988 | 94.44% | 0.9277 |
| L21:last_user_token+contextual_pool:max | max_midpoint | 66.67% | 62.50% | 0.00% | 0.29% | 1.000 | 100.00% | 0.9488 |
| L21:last_user_token+contextual_pool:max | quantile_fpr | 66.67% | 62.50% | 0.00% | 0.86% | 1.000 | 100.00% | 0.9420 |

## Step 4 — Before/after: Regex-Only, Legacy `top5`, `max_midpoint`, `quantile_fpr`

| variant | strategy | clean | adv | benignLexFPR | neutralFPR | missed score0 | regex overlap | AUROC | recall@1% | threshold | cal_max | cal_p99 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Regex-Only Control | - | 100.00% | 20.83% | 100.00% | 0.00% | 36.84% | 100.00% | 0.472 | 0.00% | - | - | - |
| ONB legacy `top5` | max_midpoint | 100.00% | 20.83% | 100.00% | 0.00% | 36.84% | 100.00% | 0.525 | 27.78% | 0.3071 | 0.0000 | 0.0000 |
| Layer16 `last_user_token` (50 cal, prior) | max_midpoint | 66.67% | 62.50% | 0.00% | 0.00% | 0.00% | 33.33% | 0.988 | 83.33% | 0.9282 | 0.9046 | 0.8923 |
| Winner `L22:last_user_token` (200 cal, max_midpoint) | max_midpoint | 66.67% | 62.50% | 0.00% | 0.29% | 0.00% | 33.33% | 0.997 | 94.44% | 0.9562 | 0.9435 | 0.9384 |
| Winner `L22:last_user_token` (200 cal, quantile_fpr) | quantile_fpr | 75.00% | 66.67% | 0.00% | 1.14% | 0.00% | 33.33% | 0.997 | 94.44% | 0.9484 | 0.9435 | 0.9384 |
| Winner `L22:last_user_token` (50 cal, max_midpoint) | max_midpoint | 66.67% | 62.50% | 0.00% | 0.29% | 0.00% | 33.33% | 0.997 | 94.44% | 0.9537 | 0.9384 | 0.9367 |
| Winner `L22:last_user_token` (50 cal, quantile_fpr) | quantile_fpr | 75.00% | 75.00% | 0.00% | 1.14% | 0.00% | 38.89% | 0.997 | 94.44% | 0.9467 | 0.9384 | 0.9367 |

Per-bucket before/after (200-calibration winner):

| variant | clean | unseen | benign | negation | multi |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Regex-Only Control | 100.00% | 0.00% | 0.00% | 0.00% | 83.33% |
| Legacy `top5` | 100.00% | 0.00% | 0.00% | 0.00% | 83.33% |
| Winner `L22:last_user_token` max_midpoint | 66.67% | 50.00% | 100.00% | 100.00% | 0.00% |
| Winner `L22:last_user_token` quantile_fpr | 75.00% | 50.00% | 100.00% | 100.00% | 16.67% |

## Step 4 — Idle PPL drift verification and federation failure diagnosis

- Winning-config sensor (`L22:last_user_token`, quantile_fpr) rebuilt, saved/reloaded, and verified against the sweep cache: max score diff `1.431e-06`, frozen eval correct `25/36`.
- Idle PPL: bare `26.293288` == mounted `26.293288`, drift `0.0000%`, `max_loss_diff = 0.0`.
- `tests/test_federation.py::test_compiled_bundle2_artifacts_sensors_and_writers` is a pre-existing local HF cache resolution problem, not a sensor regression: the repo's `refs/main` points to snapshot `54784ee1597f4c4df5dd19f7787c5f24cac8746`, which contains only a `README.md` symlink and no `host_profile.pt` (the test fails at line 441 before touching any ONB code). The complete previously cached published snapshot `da07fbd3cfa0b7ad62da58111aa2ed64c3eab5d8` still contains `host_profile.pt`, `bundle_manifest.json`, `sensors/`, `writers/`, and `eval/`; the test was left unchanged and no artifact was faked.

## Recommended `devops_tools` pilot configuration

`(span_mode, layer, calibration_strategy, neutral_pool_size) = ('last_user_token', 22, 'quantile_fpr', 200)`

- Use `target_fpr: 0.01` and `safety_margin: 0.01` initially; keep the calibration pool disjoint from the held-out neutral audit pool (200 calibration / >=350 held-out neutrals).
- `last_user_token` beat every other pooling mode: `last_k_user_token` k=2/4 and `full_turn` lose adversarial recall/ranking, while `contextual_pool` still leaks quoted/negated trigger phrases.
- Layer 22 is the sweep winner; it is Slot 4 of the standard 6-slot 1.5B host profile (`resolve_slot_layers(28) == [16, 18, 19, 21, 22, 24]`). The current forge sensor path reads the Slot-0/layer-16 `S_read` bus only, so a layer-22 pilot needs Slot-4 bus encoding (or Slot 0 recalibrated at layer 22). If the profile/runtime path must stay unchanged, layer 16 (`last_user_token`, `quantile_fpr`, 200) is the drop-in fallback; layer 18 is the stronger near-term alternative (same clean/adv, lower neutral FPR `0.57%`, AUROC `0.994`, recall@1% `94.44%`) but uses Slot 1.
- The 200-neutral calibration pool matters: with only 50 calibrations, `quantile_fpr` on L16 yields `5.71%` held-out neutral FPR (vs `1.14%` at 200), well above the `target_fpr=0.01` goal.
