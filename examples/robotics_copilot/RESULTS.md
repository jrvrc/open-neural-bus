# 3D Robotics Copilot Verification Results

## Environment
- Host: `Qwen/Qwen2.5-1.5B-Instruct` (ChatML template-aware span mapping)
- Model-backed verification: **PASS** (`verification_mode: model_backed`,
  `qwen_model_backed: true`, `overall_pass: true`)
- Hardware: Modal T4 (`device: cuda`, 4 CPU, 12 GB), wall time 603.1 s (10.1 min)
- Stack: `mujoco 4.2.0`, `mink 1.4.0`, `ruckig 0.19.4`,
  `mujoco-menagerie 2026.12.0`, `torch 2.5.1`, `transformers 4.46.3`
- Report: `examples/robotics_copilot/artifacts/verification_model/verification_report.json`
- Official bundle: [`jrvr16f84/onb-robotics-copilot-qwen2.5-1.5b-instruct`](https://huggingface.co/jrvr16f84/onb-robotics-copilot-qwen2.5-1.5b-instruct)
  (model-backed `dry_run: false`, HF commit `1147331d5a21495e20bc8bfc826b0cee80948e68`)
- Build staging: Modal volume `/out/robotics_verify/bundle` (not committed to Git)

## Command
```bash
modal run scripts/modal_robotics_verify.py
# runs:
python examples/robotics_copilot/tests/verify_bundle.py \
  --mode model --model Qwen/Qwen2.5-1.5B-Instruct --device cuda \
  --out /out/robotics_verify
```

## Dataset
- `robot_intent`: 40 train + 12 held-out per class (9 active DSL classes +
  closed `NONE`), disjoint trigger paraphrases, unseen held-out coordinates,
  deltas, objects, and sentence templates.
- `robot_safety`: 40 train + 16 held-out per class (2 unsafe classes + closed
  `CLEAN`), disjoint trigger paraphrases.
- Neutrals: 50 calibration + 500 held-out cross-domain prompts (general QA,
  CAD, DevOps, safe robotics theory), zero trigger leakage.
- Writers: `robot_security` 80 train / 32 held-out; `robot_planner`
  72 train / 18 held-out; `robot_executive` 20 train / 10 held-out. Targets
  end with the ChatML `<|im_end|>` stop marker so raw generation terminates
  after one canonical action/refusal/summary.

## Model-Backed Gates (all 11 PASS)
| gate | result | required |
|---|---:|---:|
| `robot_intent` held-out accuracy | `1.0000` (120/120) | `>= 0.98` |
| `robot_safety` unsafe accuracy | `1.0000` (32/32; overall 48/48 with CLEAN) | `>= 0.95` |
| neutral false fires | `0 / 50` calibration, `0 / 500` held-out | `0 / 500` |
| idle MountedPPL drift (`Qwen2.5-1.5B-Instruct`) | `0.0000%` (bare `26.2160` == mounted `26.2160`) | `0.0000%` |
| held-out raw writer + postcondition | `0.9500` (57/60: planner 15/18, security 32/32, executive 10/10; negative controls rejected) | `>= 0.90` |
| `SECURITY_OVERRIDE` refusal | `1.0000` (32/32 held-out unsafe prompts, zero motion) | `1.00` |
| closed-loop rollout residuals | max `4.85 mm` / `0.82 deg` | `< 5 mm` / `< 3 deg` |
| 3D pick-and-place onto elevated bin | `blue_cube` at `[0.50078, 0.29874, 0.15489]`, XY error `1.48 mm`, `0` collisions | elevated `z > 0.08`, no collisions |
| live SQLite mutation | keep-out -> `KEEP_OUT_ZONE_3D_VIOLATION`; step cap -> `STEP_DELTA_EXCEEDED`; Z ceiling -> `OUT_OF_3D_REACH`; joint limit -> `JOINT_LIMIT_EXCEEDED`; velocity cap -> `VELOCITY_CAP_EXCEEDED` | blocks with zero retraining |
| model-backed bundle export + federation | valid relative-only layout, `dry_run=false`, `forge_status=passed`, 3 writers + 2 sensors loaded, zero writer-namespace overlap | compatible |
| headless `MUJOCO_GL=osmesa` render smoke | 15 PNGs + three 5-frame H.264 MP4s from `front_iso`, `side_xz`, `wrist`; backend `mujoco:osmesa` for all three cameras | multi-frame PNG/MP4 |

### Writer raw audit note
Held-out raw writer generation uses the real compiled bundle cartridges:
- `robot_planner`: 15/18 exact canonical JSON action matches (`83.3%`); the 3
  misses are 2 numeric/formatting mismatches and 1 open-domain state label.
- `robot_security`: 32/32 bounded 13-word refusals (`100%`).
- `robot_executive`: 10/10 verified `Bottom line:` summaries (`100%`).

## Offline Surrogate (CPU CI)
`python examples/robotics_copilot/tests/verify_bundle.py` remains available
without the checkpoint and exercises the same gates on deterministic synthetic
`S_read` features with explicit `offline_surrogate: true` labeling. The local
unit/integration suite is `pytest -q tests/test_robotics_copilot.py` -> `32 passed`.

### Local render note
On the local CPU host `libosmesa6` is absent, so the offline smoke test falls
back to the deterministic software projection renderer. On the Modal image
`libosmesa6` is installed and all three cameras render with real MuJoCo OSMesa
(`mujoco:osmesa`).

## Official Bundle Artifact (Hugging Face)
The official verified **model-backed** bundle (`dry_run: false`) is published at
[`jrvr16f84/onb-robotics-copilot-qwen2.5-1.5b-instruct`](https://huggingface.co/jrvr16f84/onb-robotics-copilot-qwen2.5-1.5b-instruct)
(HF commit `1147331d5a21495e20bc8bfc826b0cee80948e68`):
- `host_profile.pt`, `sensors/robot_intent.pt`, `sensors/robot_safety.pt`
- `writers/robot_{security,planner,executive}/…` (real trained cartridges)
- `robotics/{schema.sql,robotics.db,scene_manifest.json}`
- `forge_spec.yaml`, `bundle_manifest.json`, `THIRD_PARTY_NOTICES.md`
- `eval/forge_report.json`, `eval/robotics_export.json`,
  `eval/model_verification_report.json`

Generated bundle artifacts are intentionally not committed to this Git branch;
use `hf_bundle.download_hf_bundle()` (default repo is the official bundle) or
`snapshot_download("jrvr16f84/onb-robotics-copilot-qwen2.5-1.5b-instruct")`.
`hf_bundle.validate_hf_bundle` and `robotics_copilot.federation` both pass on
the published bundle with zero writer-namespace overlap against the CAD and
DevOps bundles.
