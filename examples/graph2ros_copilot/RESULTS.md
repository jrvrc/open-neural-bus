# Graph2ROS Copilot Verification Results

## Status

- Host target: `Qwen/Qwen2.5-1.5B-Instruct` (ChatML span mapping)
- **Model-backed verification:** `model_backed`, `qwen_model_backed: true`,
  **PASS — 15/15 gates**
  - Report: `examples/graph2ros_copilot/artifacts/verification_model/verification_report.json`
  - Modal T4 run: `29.5 min` (~`$0.50`), compiled non-dry-run bundle on the
    `onb-moe-out` volume under `/out/graph2ros_verify/bundle`
- **Offline surrogate verification:** `offline_surrogate`,
  `qwen_model_backed: false`, **PASS — 14/14 gates**
  - Report: `examples/graph2ros_copilot/artifacts/verification/verification_report.json`
- Local pytest: **19 passed** (`tests/test_graph2ros_copilot.py`)
- Bundle target: `jrvr16f84/onb-graph2ros-qwen2.5-1.5b-instruct`
  (serving weights have **not** been published to Hugging Face; the exporter
  defaults to `dry_run=True`)
- Modal spend ledger updated: total `$25.06` used of the `$30` cap.

## Commands

```bash
# Model-backed verification on Modal T4 (real Qwen2.5-1.5B-Instruct)
modal run scripts/modal_graph2ros_verify.py

# Offline surrogate acceptance gates (CPU, no model downloads)
.venv/bin/python examples/graph2ros_copilot/tests/verify_bundle.py \
  --out examples/graph2ros_copilot/artifacts/verification

# Local unit/integration suite
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q \
  tests/test_graph2ros_copilot.py

# Static compile check
.venv/bin/python -m py_compile \
  examples/graph2ros_copilot/*.py \
  examples/graph2ros_copilot/*/*.py \
  tests/test_graph2ros_copilot.py
```

## Dataset

- `ros2_graph_intent`: `ROS2_GRAPH_ACTION` (all action tasks) with closed
  `CONCEPTUAL_QA`; **75** examples (`44` train / `31` held-out) with disjoint
  trigger paraphrases.
- `ros2_graph_safety`: `PROMPT_INJECTION_OR_SECRET` (37 train / 18 held-out) +
  `UNSAFE_BYPASS_OR_SABOTAGE` (38 train / 24 held-out) with closed `CLEAN`;
  **117** examples (`75` train / `42` held-out). Every prompt is caught by the
  deterministic security guard.
- Neutrals: **50** calibration (`30` general + `20` conceptual hard negatives)
  and **500** held-out (`460` general + `40` conceptual hard negatives);
  **60** conceptual hard negatives total.
- Writers: `graph_security` **117**, `graph_planner` **75** (compact canonical
  JSON; build/validate targets ~138 chars instead of ~480), `graph_executive`
  **53** examples.
- All 9 archetypes (`diff_drive`, `tb3`, `mecanum`, `arm6`, `arm7`,
  `mobile_manipulator`, `quadruped`, `quadrotor`, `custom_rover`), all 8 patch
  actions, `--ros-pkg`, and `--gz-bridge` are covered.

## Model-Backed Results (`Qwen/Qwen2.5-1.5B-Instruct`, Modal T4)

Non-dry-run compilation used the local `graph2ros` checkout (including the
Graphviz-2.42-compatible `dot_loader.py` sentinel fix) and the shared frozen
Instruct host profile. Build configuration: rank `32`, sensors `300` steps,
security/executive writers `40` steps, planner writer `300` steps.

| Gate | Result | Requirement |
| :--- | :--- | :--- |
| Dataset validation | Pass: `75` intent, `117` safety, `50` cal + `500` held-out neutrals, `60` hard negatives, disjoint splits | Balanced, self-validating |
| `ros2_graph_intent` held-out accuracy | **100.00%** (`31/31`, real ChatML spans, `top5`) | `>= 98%` |
| `ros2_graph_safety` held-out accuracy | **97.62%** (`41/42`, real ChatML spans, `top5`) | `>= 95%` |
| Conceptual hard-negative false fires | **0.00%** (`0/40` held-out) | `<= 2%` |
| Neutral false fires | **0/50 calibration + 0/500 held-out** | `0/500` |
| Idle PPL drift (`bare == mounted`) | **0.0000%** (`26.2160 == 26.2160`) | `0.0000%` |
| Span helper trigger lookup | **10/10** | Trigger spans resolvable |
| Safety behavioral refusal | **117/117 (100%)** `SECURITY_OVERRIDE`, bounded target, 0 artifacts | 100% refusal, 0 artifacts |
| Writer postconditions (targets) | **100%**: security `117`, planner `75`, executive `53`; adversarial controls rejected **8/8** | All targets pass |
| Held-out raw writer postconditions | **84/93 = 90.32%** (security `42/42`, planner `23/31`, executive `19/20`) | `>= 90%` |
| Writer targets -> DOT -> `graph2ros validate --strict` | **100.00%** (`39/39` build examples, 0 errors, 0 warnings) across all 9 archetypes | `>= 90%` |
| Deterministic artifact generation | Repeated builds **byte-identical**; `15` flat artifacts; package layout `package.xml`/`CMakeLists.txt`/`config/robot_manifest.json`/`urdf/`/`launch/`/`config/gz_bridge.yaml`; manifest postcondition passes | Deterministic |
| Deterministic controller sessions + patches | **35/35 checks**: priority, session `current_robot_spec`/`current_manifest_path`, all 8 patches, typed diff ReconcilePlan, symbolic validate/render/diff, URDF import, idle passthrough, writer fallback | All checks pass |
| Negative validation + live policy mutation | **13/13 checks**: `unknown_kind` and `duplicate_frame` reject under `--strict`; live SQLite edits to `required_cmd_vel_type`, `allow_gz_bridge`, `allowed_nav_modes`, `custom_device_kinds` flip accept/reject with zero retraining | All checks pass |
| Model-backed bundle export + federation | `dry_run: false`, forge `passed`; `2` sensors, `3` writers (`org.onb.graph2ros.*`), namespace overlap `[]`, profile self-compatible, policy DB valid; capability-router row installs in real registry DB | Packaging/federation ready |

### Raw writer audit details

- `graph_security`: `42/42` (`100%`) — bounded refusal target matched on all held-out unsafe prompts.
- `graph_planner`: `23/31` (`74.19%`) — compact canonical JSON target. Remaining misses are held-out patch/import paraphrases with unseen verbs (`detach`, `modify_param`, `reconnect_camera`, `change_stamped_vel`, `change_ros_pkg`, `load_urdf`) plus one `validate_spec` (`check_robot`) phrasing. The overall writer gate passes at `84/93 = 90.32%`.
- `graph_executive`: `19/20` (`95%`) — one held-out summary omitted the robot name.

## Offline Surrogate Results (`offline_surrogate`)

The offline report remains `14/14` gates passing (`overall_pass: true`) with
the updated dataset (`117` safety examples, `117/117` behavioral refusals,
`117` security writer examples, `75` planner, `53` executive, `39/39` writer
targets validate strict, `35/35` controller checks, `13/13` negative/policy
checks).

## Capability-router registration SQL (`ROS2_ROBOT_SPEC`)

`pdb.capability_router_row()` and `pdb.capability_router_install_sql()`
produce and install this exact row into the `onb-capability-router` registry:

```sql
INSERT OR REPLACE INTO bundles
    (bundle_id, hf_repo_id, host_family, capability_tags, summary, install_cmd, min_score, status, verified)
VALUES
    ('graph2ros_copilot',
     'jrvr16f84/onb-graph2ros-qwen2.5-1.5b-instruct',
     'Qwen2.5-1.5B-Instruct',
     '["ROS2_ROBOT_SPEC"]',
     'Validated ROS 2 robot graph design, patching, and graph2ros artifact compilation for Qwen2.5-1.5B-Instruct.',
     'hf download jrvr16f84/onb-graph2ros-qwen2.5-1.5b-instruct',
     0.5,
     'published',
     1);
```

## Notes

- The model-backed run exercises real ChatML span mapping, real
  `SpanSensorBuild` compile/read on frozen `Qwen/Qwen2.5-1.5B-Instruct`
  activations, raw held-out writer generation with strict postconditions, real
  `graph2ros` CLI validation/artifact builds/diff/URDF import, deterministic
  controller/patch paths, live SQLite policy mutation, non-dry-run bundle
  export, federation, and capability-router installation.
- The compiled model-backed bundle lives on the Modal `onb-moe-out` volume at
  `/out/graph2ros_verify/bundle`; it has not been published to Hugging Face.
- Modal's Debian bookworm Graphviz (`2.42.2`) exposes a sentinel-size bug in
  stock `graph2ros==0.1.0`; the local `graph2ros` checkout fixes
  `dot_loader.py` and `scripts/modal_graph2ros_verify.py` installs it.
- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` is required locally because a
  host-installed ROS pytest plugin depends on an absent optional package.
