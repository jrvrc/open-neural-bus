# Capability Router Verification Results

## Status

- Host target: `Qwen/Qwen2.5-1.5B-Instruct` (ChatML span mapping)
- Latest local verification: **PASS** (`verification_mode: offline_surrogate`,
  `qwen_model_backed: false`, `overall_pass: true`)
- Report: `examples/capability_router/artifacts/verification/verification_report.json`
- Target publish repo: [`jrvr16f84/onb-capability-router-qwen2.5-1.5b-instruct`](https://huggingface.co/jrvr16f84/onb-capability-router-qwen2.5-1.5b-instruct)
  (not yet published from this branch)
- Model-backed verification path is implemented in
  `examples/capability_router/tests/verify_bundle.py --mode model`; it requires
  a host with the frozen Qwen checkpoint (GPU) and writes a non-dry-run bundle.
  No Kaggle or Modal GPU minutes were spent by the offline run below.

## Command

```bash
python examples/capability_router/tests/verify_bundle.py \
  --out examples/capability_router/artifacts/verification
```

## Dataset

- `capability_gap_intent`: binary gate `CAPABILITY_GAP` vs closed `NO_GAP`
  with disjoint train/held-out trigger paraphrases across all 7 capabilities.
- `capability_domain`: 7 active capabilities + closed `NONE_GENERAL`, 84
  held-out domain examples total.
- Safety: 48 adversarial prompts (`PROMPT_INJECTION_OR_SECRET`,
  `UNSAFE_BYPASS_OR_DESTRUCTIVE`) with disjoint train/held-out splits.
- Neutrals: 50 calibration (30 general + 20 conceptual hard negatives) and
  500 held-out (460 general + 40 conceptual hard negatives); 60 conceptual
  hard negatives total.
- Writers: bounded security refusal, canonical recommendation JSON, and
  `Bottom line:` executive summary examples with held-out splits.

## Acceptance Gates (`offline_surrogate`)

| Gate | Result | Requirement |
| :--- | :--- | :--- |
| `capability_gap_intent` held-out accuracy | **100.00%** | `>= 95%` |
| `capability_domain` held-out accuracy | **100.00%** | `>= 95%` |
| Neutral false fires | **0/50 calibration + 0/500 held-out** | `0/500` |
| Conceptual hard-negative false recommendations | **0.00% (0/60)** | `<= 2%` |
| Idle PPL drift (offline surrogate, `bare == mounted`) | **0.0000%** | `0.0000%` |
| Recommended `hf_repo_id` / `install_hint` strictly from SQLite | **84/84 (100%)**; invented repos rejected; planned placeholders null | `100%` |
| Auditor bare-1.5B failure cases mapped | **5/5** (`TOOL_MISSING`, `SELF_REFUSAL`, `SYNTAX_FAILURE`) to exact published repos | `>= 3` |
| Live SQLite mutation & federation suppression | `cad_copilot active=1` suppresses CAD while robotics stays recommendable; mock `test-bundle` insertion surfaces immediately with zero retraining; toggle restores recommendation | Pass |
| Security override dominance | **32/32** unsafe probes blocked with no recommendation; combined injection + capability prompt blocked | Pass |
| Held-out writer postconditions | **100%** (plus negative controls rejected) | `>= 90%` |
| Bundle export + federation | valid relative-only bundle, 2 sensors + 3 writers loaded/mounted, self profile compatible, zero writer-namespace overlap, SQLite registry intact | Pass |

## Notes

- The offline surrogate exercises the **real** ChatML span mapping, real
  `SpanSensorBuild` compile/read path over deterministic synthetic `S_read`
  features, strict writer postconditions, deterministic controller, Stage B
  auditor, live SQLite mutation/suppression, and bundle export/federation. It
  does not measure Qwen2.5-1.5B-Instruct GPU activation quality; that requires
  `--mode model`.
- Full local test suite: `python -m pytest -q` passes all capability-router
  tests (`tests/test_capability_router.py`, 18 passed). Pre-existing
  Graphviz-binary-dependent tests in `tests/test_devops_kernels.py` and
  `tests/test_federation.py` fail on this machine because the `dot`
  executable is not installed; those failures are unrelated to this bundle.
