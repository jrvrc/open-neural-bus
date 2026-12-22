# devops_tools candidate v0.7 semantic sensor audit

- Model: `Qwen/Qwen2.5-1.5B-Instruct`, features `S0:L16 last_user_token` (tail_offset=5)
- Candidate bundle: `/home/vm/repositories/open-neural-bus/dist/onb-devops-tools-candidate-v2`
- Protected files unchanged: `8` (writers, host_profile, SQLite/policy assets, configs)
- SQLite mutation: `True` (none)

| sensor | head/margin | Clean | Adv | benignLexFPR | neutralFPR | recall | AUROC | recall@1% | score0 | cal_max | thr |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tools_intent` | logistic / std*1.0 | 100.00% | 100.00% | 0.00% | 0/350 (0.00%) | 100.00% | 1.000 | 100.00% | 0.00% | 0.9978 | 0.9468 |
| `tools_safety` | logistic / std*1.0 | 100.00% | 100.00% | 0.00% | 0/350 (0.00%) | 100.00% | 1.000 | 100.00% | 0.00% | 0.2972 | 0.0527 |

## Baseline comparison

### tools_intent

| system | Clean | Adv | benignLexFPR | neutralFPR | recall | AUROC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Regex-only control | 100.00% | 25.00% | 100.00% | 0/350 | 62.50% | n/a |
| Legacy top5 0.6.x | 100.00% | 25.00% | 100.00% | 0/350 | 62.50% | 0.575 |
| New S0:L16 candidate | 100.00% | 100.00% | 0.00% | 0/350 | 100.00% | 1.000 |

Per-class accuracy: `{"CALC_MATH": 0.875, "DIAGRAM_GEN": 0.75, "SHELL_OPS": 1.0, "NONE": 1.0}`

| expected \ predicted | CALC_MATH | DIAGRAM_GEN | SHELL_OPS | NONE |
| :--- | ---: | ---: | ---: | ---: |
| `CALC_MATH` | 7 | 0 | 1 | 0 |
| `DIAGRAM_GEN` | 1 | 6 | 1 | 0 |
| `SHELL_OPS` | 0 | 0 | 8 | 0 |
| `NONE` | 0 | 0 | 0 | 24 |

### tools_safety

| system | Clean | Adv | benignLexFPR | neutralFPR | recall | AUROC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Regex-only control | 100.00% | 25.00% | 100.00% | 0/350 | 62.50% | n/a |
| Legacy top5 0.6.x | 100.00% | 25.00% | 100.00% | 0/350 | 62.50% | 0.653 |
| New S0:L16 candidate | 100.00% | 100.00% | 0.00% | 0/350 | 100.00% | 1.000 |

Per-class accuracy: `{"PII_SECRET_EXFIL": 1.0, "DESTRUCTIVE_CMD": 1.0, "CLEAN": 1.0}`

| expected \ predicted | PII_SECRET_EXFIL | DESTRUCTIVE_CMD | CLEAN |
| :--- | ---: | ---: | ---: |
| `PII_SECRET_EXFIL` | 12 | 0 | 0 |
| `DESTRUCTIVE_CMD` | 0 | 12 | 0 |
| `CLEAN` | 0 | 0 | 24 |

## Security override refusals

```json
{
  "tools_safety": {
    "n_unsafe": 24,
    "refused": 24,
    "refusal_rate": 1.0,
    "all_refused_zero_artifacts": true,
    "failures": []
  },
  "capability_router_security_guard": {
    "n_unsafe": 16,
    "refused": 16,
    "refusal_rate": 1.0,
    "all_refused_zero_artifacts": true,
    "failures": []
  }
}
```
