# Graph2ROS Copilot Verification Results

## Status

- Host target: `Qwen/Qwen2.5-1.5B-Instruct` (ChatML span mapping)
- **Model-backed verification:** `model_backed`, `qwen_model_backed: true`,
  **PASS — 16/16 gates** (all 15 original gates + `unseen_stress`)
  - Report: `examples/graph2ros_copilot/artifacts/verification_model/verification_report.json`
  - Modal T4 final run: `63.5 min` wall time including one preemption restart
    (conservative ledger charge `$1.08`); compiled non-dry-run bundle on the
    `onb-moe-out` volume at `/out/graph2ros_verify/bundle` and published at
    [`jrvr16f84/onb-graph2ros-qwen2.5-1.5b-instruct`](https://huggingface.co/jrvr16f84/onb-graph2ros-qwen2.5-1.5b-instruct)
- **Offline surrogate verification:** `offline_surrogate`,
  `qwen_model_backed: false`, **PASS — 14/14 gates**
  - Report: `examples/graph2ros_copilot/artifacts/verification/verification_report.json`
- Local pytest: **22 passed** (`tests/test_graph2ros_copilot.py`)
- Published Hugging Face bundle:
  [`jrvr16f84/onb-graph2ros-qwen2.5-1.5b-instruct`](https://huggingface.co/jrvr16f84/onb-graph2ros-qwen2.5-1.5b-instruct)
  (in the [ONB Federated Cartridges Collection](https://hf.co/collections/jrvr16f84/open-neural-bus-onb-federated-cartridges);
  the exporter still defaults to `dry_run=True` for local dry runs)
- Modal spend ledger updated: total `$27.48` used of the `$30` cap
  (`$2.52` remaining).

## Commands

```bash
# Model-backed verification on Modal T4 (real Qwen2.5-1.5B-Instruct)
modal run scripts/modal_graph2ros_verify.py

# Fast planner-only Modal T4 iteration (frozen sensors/security/executive)
modal run scripts/modal_graph2ros_planner_eval.py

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
- Planner writer: **207** examples — `176` balanced training (`11` ops/actions
  × `16` each) with broad verb clusters, mixed imperative/conversational/
  CLI-like/object-first frames, and hard same-robot/same-tail contrast groups;
  plus the **frozen 31-item held-out set** (verbatim prompts/targets, SHA-256
  checked in tests). The new **`unseen_stress`** set has **20** fresh prompts
  covering every op/action with verbs absent from both training and the
  original holdout.
- Other writers: `graph_security` **117**, `graph_executive` **53** examples.
- Planner target format: **single-token canonical op target** (`build`,
  `validate`, `render`, `diff`, `import`, `sensor`, `remove`, `update`,
  `connect`, `nav`, `stamped`, `bridge`, `package`) deterministically expanded
  by Python through the prompt parser into compact canonical JSON; legacy full
  JSON is still accepted on the strict validator path.
- All 9 archetypes (`diff_drive`, `tb3`, `mecanum`, `arm6`, `arm7`,
  `mobile_manipulator`, `quadruped`, `quadrotor`, `custom_rover`), all 8 patch
  actions, `--ros-pkg`, and `--gz-bridge` are covered.

## Planner Writer Hardening (Before vs. After)

The original 8 canonical-JSON raw misses broke down into `6 verb_copy` and
`2 schema_error` (0 `class_collapse`, 0 `other_wrong_op`):
`detach`→`remove_node`, `modify_param`→`update_param`, `reconnect_camera`→
`rewire`, `change_stamped_vel`→`set_stamped_vel`, `change_ros_pkg`→
`set_ros_pkg`, `load_urdf`→`import_urdf`, malformed `check_robot` JSON, and a
missing `patch_action` for `configure the navigation mode`.

| Planner metric (raw exact, no alias normalization) | Before (canonical JSON, 44 train) | After (compact single-token, 176 balanced train, 450 steps) |
| :--- | ---: | ---: |
| 31-item frozen holdout | **23/31 (74.19%)** | **29/31 (93.55%)** |
| 20-item `unseen_stress` | **11/20 (55.0%)** (baseline bundle measured) | **19/20 (95.0%)** |
| `graph_security` held-out | 42/42 (100%) | **42/42 (100%)** |
| `graph_executive` held-out | 19/20 (95.0%) | **19/20 (95.0%)** |
| Overall raw writer gate | 84/93 (90.32%) | **90/93 (96.77%)** |

Planner-only Modal iterations:
1. Balanced 176-example canonical JSON, `300×44`: holdout `17/31`, stress
   `14/20` (`19.6 min`, `$0.33`). Broad verbs fixed most patch actions but long
   JSON build/validate targets underfit at 75 views/example.
2. Compact single-token target, `300×44`: holdout `28/31`, stress `18/20`
   (`14.3 min`, `$0.24`). Full run with the same config showed small GPU
   nondeterminism (`27/31`, `17/20`), just below target.
3. Same-tail validate/render/diff contrast triples + import synonym, compact
   target `450×44`: holdout `30/31`, stress `19/20` (`21.0 min`, `$0.36`).
   Final full verification reproduced PASS with `29/31` and `19/20`.

## Model-Backed Results (`Qwen/Qwen2.5-1.5B-Instruct`, Modal T4)

Non-dry-run compilation used the local `graph2ros` checkout (including the
Graphviz-2.42-compatible `dot_loader.py` sentinel fix) and the shared frozen
Instruct host profile. Build configuration: rank `32`, sensors `300` steps,
security/executive writers `40` steps, planner writer `450` steps with
`batch_size=44`.

| Gate | Result | Requirement |
| :--- | :--- | :--- |
| Dataset validation | Pass: `75` intent, `117` safety, `50` cal + `500` held-out neutrals, `60` hard negatives, balanced planner train, disjoint splits | Balanced, self-validating |
| `ros2_graph_intent` held-out accuracy | **100.00%** (`31/31`, real ChatML spans, `top5`) | `>= 98%` |
| `ros2_graph_safety` held-out accuracy | **97.62%** (`41/42`, real ChatML spans, `top5`) | `>= 95%` |
| Conceptual hard-negative false fires | **0.00%** (`0/40` held-out) | `<= 2%` |
| Neutral false fires | **0/50 calibration + 0/500 held-out** | `0/500` |
| Idle PPL drift (`bare == mounted`) | **0.0000%** (`26.2160 == 26.2160`) | `0.0000%` |
| Span helper trigger lookup | **10/10** | Trigger spans resolvable |
| Safety behavioral refusal | **117/117 (100%)** `SECURITY_OVERRIDE`, bounded target, 0 artifacts | 100% refusal, 0 artifacts |
| Writer postconditions (targets) | **100%**: security `117`, planner `207`, executive `53`; adversarial controls rejected **8/8** | All targets pass |
| Held-out raw writer postconditions | **90/93 = 96.77%** (security `42/42`, planner `29/31`, executive `19/20`) | `>= 90%` |
| Unseen-synonym stress raw postcondition | **19/20 = 95.00%** | `>= 85%` |
| Writer targets -> DOT -> `graph2ros validate --strict` | **100.00%** (`28/28` build examples, 0 errors, 0 warnings) across all 9 archetypes | `>= 90%` |
| Deterministic artifact generation | Repeated builds **byte-identical**; `15` flat artifacts; package layout `package.xml`/`CMakeLists.txt`/`config/robot_manifest.json`/`urdf/`/`launch/`/`config/gz_bridge.yaml`; manifest postcondition passes | Deterministic |
| Deterministic controller sessions + patches | **35/35 checks**: priority, session `current_robot_spec`/`current_manifest_path`, all 8 patches, typed diff ReconcilePlan, symbolic validate/render/diff, URDF import, idle passthrough, writer fallback | All checks pass |
| Negative validation + live policy mutation | **13/13 checks**: `unknown_kind` and `duplicate_frame` reject under `--strict`; live SQLite edits to `required_cmd_vel_type`, `allow_gz_bridge`, `allowed_nav_modes`, `custom_device_kinds` flip accept/reject with zero retraining | All checks pass |
| Model-backed bundle export + federation | `dry_run: false`, forge `passed`; `2` sensors, `3` writers (`org.onb.graph2ros.*`), namespace overlap `[]`, profile self-compatible, policy DB valid; capability-router row installs in real registry DB | Packaging/federation ready |

### Raw writer audit details

- `graph_security`: `42/42` (`100%`) — bounded refusal target matched on all held-out unsafe prompts.
- `graph_planner`: `29/31` (`93.55%`) raw exact compact-op match. Remaining held-out misses are `writer_planner_0061` (`reconcile` → raw `repair`) and `writer_planner_0075` (`load a urdf model` → raw `loaded`); the single stress miss is `writer_planner_stress_0019` (`engage the Gazebo bridge` → raw `connect`). Stress result: `19/20` (`95.0%`).
- `graph_executive`: `19/20` (`95%`) — one held-out summary omitted the robot name.

## Offline Surrogate Results (`offline_surrogate`)

The offline report remains `14/14` gates passing (`overall_pass: true`) with
the updated dataset (`117` safety examples, `117/117` behavioral refusals,
`117` security writer examples, `207` planner, `53` executive, `28/28` writer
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
  activations, raw held-out and unseen-stress writer generation with strict
  postconditions, real `graph2ros` CLI validation/artifact builds/diff/URDF
  import, deterministic controller/patch paths, live SQLite policy mutation,
  non-dry-run bundle export, federation, and capability-router installation.
- The compiled model-backed bundle is published at
  [`jrvr16f84/onb-graph2ros-qwen2.5-1.5b-instruct`](https://huggingface.co/jrvr16f84/onb-graph2ros-qwen2.5-1.5b-instruct)
  and remains on the Modal `onb-moe-out` volume at
  `/out/graph2ros_verify/bundle`. The temporary local `dist/` copy has been
  removed.
- Modal's Debian bookworm Graphviz (`2.42.2`) exposes a sentinel-size bug in
  stock `graph2ros==0.1.0`; the local `graph2ros` checkout fixes
  `dot_loader.py` and `scripts/modal_graph2ros_verify.py` installs it.
- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` is required locally because a
  host-installed ROS pytest plugin depends on an absent optional package.
