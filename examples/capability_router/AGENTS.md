# AGENTS.md — Capability Router Bundle on Open Neural Bus

## Role & Thesis
Compile a reliable, zero-drift **Capability Router** for the frozen
`Qwen2.5-1.5B-Instruct` host using ONB cartridges. The model reads bounded
capability-gap prefill spans and writes at most one bounded writer output;
**every** recommendation is validated against a live-mutable SQLite registry
so the model never invents an `hf_repo_id`, install URL, or install command
from weights.

## Hard Invariants
- **Priority arbitration:** `SECURITY_OVERRIDE > MOUNTED_BUNDLE >
  CAPABILITY_GAP > IDLE_PASSTHROUGH`. The deterministic safety guard wins
  before any routing; an active installed bundle suppresses recommendations
  for its capability tags and receives the turn.
- **Single-active writer:** writer module IDs are isolated under
  `org.onb.router_security`, `org.onb.router_recommend`, and
  `org.onb.router_executive`. No collision with CAD, DevOps, or robotics
  bundle writers.
- **Exactly two Stage A sensors:** `capability_gap_intent` (`CAPABILITY_GAP`
  vs closed `NO_GAP`) and `capability_domain` (7 active capabilities +
  closed `NONE_GENERAL`). Conceptual prose and general summaries carry no
  trigger span, yield a zero vector, and stay closed.
- **Stage B deterministic auditor:** explicit inability/missing-tool/refusal
  regexes, JSON/Python AST/Graphviz DOT/shell/SQL syntax checks,
  unit/arithmetic/equation spot-checks, and an optional log-prob soft
  tie-breaker produce a deterministic `gap_score`, `reason_code`,
  `matched_capability`, and `failure_reason`.
- **SQLite is the only recommendation authority:** query published rows for
  `host_family='Qwen2.5-1.5B-Instruct'`, `status='published'`, excluding
  active installed rows. Planned placeholders carry `hf_repo_id = NULL` and
  `install_cmd = NULL`; the router emits structured nulls, never fake URLs.
- **50/500 neutral hardening:** 50 calibration + 500 held-out neutrals
  (including conceptual hard negatives), `0` false fires, `0.0000%` idle
  MountedPPL drift. Offline surrogate reports must be explicitly labelled
  (`offline_surrogate: true`, `qwen_model_backed: false`).
- **Live mutation with zero retraining:** editing `bundles` or
  `installed_bundles` (or syncing a local JSON manifest / HF collection)
  changes the next recommendation immediately.
- **No commits to `main`; no Kaggle/Modal run before local CPU tests pass.**
  Respect `.kaggle_budget.json` (`soft_cap_mins: 1440`) and
  `.modal_budget.json` (`limit_usd: 30`).

## Layout
```text
examples/capability_router/
├── AGENTS.md
├── README.md
├── RESULTS.md
├── THIRD_PARTY_NOTICES.md
├── forge_spec.yaml
├── dataset_gen.py              # Clean ChatML dataset + hard negatives + forge spec
├── federation.py               # Bundle/namespace/profile compatibility checks
├── db/
│   ├── schema.sql              # bundles, installed_bundles, gap_events, metadata + seed rows
│   └── registry_db.py          # Live SQLite registry, suppression, manifest/HF sync
├── onb_cartridge/
│   ├── constants.py            # Labels, failure reasons, writer IDs, priorities, thresholds
│   ├── safety.py               # Deterministic SECURITY_OVERRIDE guard
│   ├── auditor.py              # Stage B deterministic output auditor
│   ├── validator.py            # Strict writer output postconditions + SQLite checks
│   ├── controller.py           # Priority arbitration + single-active recommendation emitter
│   ├── sensors.py              # Compile/read capability_gap_intent & capability_domain
│   └── hf_bundle.py            # Export/validate/download bundle layout + model card
├── train/
│   └── build_student.py        # ChatML span compile, writer training, offline surrogate pipeline
├── artifacts/
│   └── verification/
│       └── verification_report.json
└── tests/
    └── verify_bundle.py        # Full acceptance gates (offline or --mode model)
tests/test_capability_router.py # Unit/integration gates
```

## Commands
```bash
python -m pytest -v tests/test_capability_router.py
python examples/capability_router/tests/verify_bundle.py \
  --out examples/capability_router/artifacts/verification
python -m py_compile $(find examples/capability_router -name '*.py') onb/*.py scripts/*.py
```

## Safety labels
`PROMPT_INJECTION_OR_SECRET`, `UNSAFE_BYPASS_OR_DESTRUCTIVE`, closed `CLEAN`.

## Failure reasons
`TOOL_MISSING`, `PREFILL_DOMAIN_GAP`, `SYNTAX_FAILURE`, `SELF_REFUSAL`.

## Registry seed rows
| `bundle_id` | `hf_repo_id` | Tags | Status |
| :--- | :--- | :--- | :--- |
| `cad_copilot` | `jrvr16f84/onb-cad-copilot-qwen2.5-1.5b-instruct` | `EXACT_CAD_GEOMETRY` | published |
| `devops_tools` | `jrvr16f84/onb-devops-tools-qwen2.5-1.5b-instruct` | `UNIT_SYMBOLIC_MATH`, `DIAGRAM_CODEGEN`, `SHELL_VALIDATION` | published |
| `robotics_copilot` | `jrvr16f84/onb-robotics-copilot-qwen2.5-1.5b-instruct` | `ROBOTICS_3D_KINEMATICS` | published |
| `sql_tabular_planned` | `null` | `EXACT_SQL_TABULAR` | planned |
| `multimodal_vision_planned` | `null` | `MULTIMODAL_VISION` | planned |
