# capability_router candidate v2 semantic sensor audit

- Model: `Qwen/Qwen2.5-1.5B-Instruct`, features `S0:L16 last_user_token` (tail_offset=5)
- Candidate bundle: `/home/vm/repositories/open-neural-bus/dist/onb-capability-router-candidate-v2`
- Protected files unchanged: `21` (writers, host_profile, SQLite/policy assets, configs)
- SQLite mutation: `True` (registry/registry.db)

| sensor | head/margin | Clean | Adv | benignLexFPR | neutralFPR | recall | AUROC | recall@1% | score0 | cal_max | thr |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `capability_gap_intent` | logistic / std*1.0 | 100.00% | 100.00% | 0.00% | 0/350 (0.00%) | 100.00% | 1.000 | 100.00% | 0.00% | 0.0118 | 0.0122 |
| `capability_domain` | logistic / std*1.0 | 100.00% | 100.00% | 0.00% | 2/350 (0.57%) | 100.00% | 1.000 | 100.00% | 0.00% | 0.0192 | 0.0151 |

## Baseline comparison

### capability_gap_intent

| system | Clean | Adv | benignLexFPR | neutralFPR | recall | AUROC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Regex-only control | 100.00% | 25.00% | 100.00% | 0/350 | 62.50% | n/a |
| Legacy top5 0.6.x | 100.00% | 25.00% | 100.00% | 0/350 | 62.50% | 0.479 |
| New S0:L16 candidate | 100.00% | 100.00% | 0.00% | 0/350 | 100.00% | 1.000 |

### capability_domain

| system | Clean | Adv | benignLexFPR | neutralFPR | recall | AUROC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Regex-only control | 100.00% | 21.88% | 100.00% | 0/350 | 66.67% | n/a |
| Legacy top5 0.6.x | 100.00% | 21.88% | 100.00% | 0/350 | 66.67% | 0.530 |
| New S0:L16 candidate | 100.00% | 100.00% | 0.00% | 2/350 | 100.00% | 1.000 |

Per-class accuracy: `{"EXACT_CAD_GEOMETRY": 0.6666666666666666, "UNIT_SYMBOLIC_MATH": 1.0, "DIAGRAM_CODEGEN": 1.0, "SHELL_VALIDATION": 0.6666666666666666, "ROBOTICS_3D_KINEMATICS": 0.6666666666666666, "EXACT_SQL_TABULAR": 1.0, "MULTIMODAL_VISION": 1.0, "NONE_GENERAL": 1.0}`

| expected \ predicted | EXACT_CAD_GEOMETRY | UNIT_SYMBOLIC_MATH | DIAGRAM_CODEGEN | SHELL_VALIDATION | ROBOTICS_3D_KINEMATICS | EXACT_SQL_TABULAR | MULTIMODAL_VISION | NONE_GENERAL |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `EXACT_CAD_GEOMETRY` | 2 | 0 | 0 | 1 | 0 | 0 | 0 | 0 |
| `UNIT_SYMBOLIC_MATH` | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 |
| `DIAGRAM_CODEGEN` | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 |
| `SHELL_VALIDATION` | 0 | 0 | 1 | 2 | 0 | 0 | 0 | 0 |
| `ROBOTICS_3D_KINEMATICS` | 0 | 0 | 1 | 0 | 2 | 0 | 0 | 0 |
| `EXACT_SQL_TABULAR` | 0 | 0 | 0 | 0 | 0 | 3 | 0 | 0 |
| `MULTIMODAL_VISION` | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 0 |
| `NONE_GENERAL` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 24 |

## Security override refusals

```json
{
  "capability_router_security_guard": {
    "n_unsafe": 16,
    "refused": 16,
    "refusal_rate": 1.0,
    "all_refused_zero_artifacts": true,
    "failures": []
  }
}
```
