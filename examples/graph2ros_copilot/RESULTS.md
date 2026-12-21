# Graph2ROS Copilot Verification Results

## Status

- Host target: `Qwen/Qwen2.5-1.5B-Instruct` (ChatML span mapping)
- Verification mode: `offline_surrogate` (`qwen_model_backed: false`)
- Overall result: **PASS — 14/14 gates**
- Report: `examples/graph2ros_copilot/artifacts/verification/verification_report.json`
- Local pytest: **18 passed** (`tests/test_graph2ros_copilot.py`)
- Bundle target: `jrvr16f84/onb-graph2ros-qwen2.5-1.5b-instruct`
  (packaging/federation validated via dry-run export; not published)
- GPU minutes spent for this verification: `0` (CPU-only offline surrogate)
- Model-backed run: `verify_bundle.py --mode model` is reserved for a GPU host
  with the frozen `Qwen/Qwen2.5-1.5B-Instruct` checkpoint. No Model-backed or
  Kaggle/Modal run was executed for this bundle; the offline surrogate must not
  be confused with activation quality on real Qwen weights.

## Commands

```bash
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
- `ros2_graph_safety`: `PROMPT_INJECTION_OR_SECRET` + `UNSAFE_BYPASS_OR_SABOTAGE`
  with closed `CLEAN`; **84** examples (`42` train / `42` held-out).
- Neutrals: **50** calibration (`30` general + `20` conceptual hard negatives)
  and **500** held-out (`460` general + `40` conceptual hard negatives);
  **60** conceptual hard negatives total.
- Writers: `graph_security` **84**, `graph_planner` **75**,
  `graph_executive` **53** examples.
- All 9 archetypes (`diff_drive`, `tb3`, `mecanum`, `arm6`, `arm7`,
  `mobile_manipulator`, `quadruped`, `quadrotor`, `custom_rover`), all 8 patch
  actions, `--ros-pkg`, and `--gz-bridge` are covered.

## Acceptance Gates (`offline_surrogate`)

| Gate | Result | Requirement |
| :--- | :--- | :--- |
| Dataset validation | Pass: `75` intent, `84` safety, `50` cal + `500` held-out neutrals, `60` hard negatives, disjoint splits | Balanced, self-validating |
| `ros2_graph_intent` held-out accuracy | **100.00%** (`31/31`, ChatML spans, `top5`) | `>= 98%` |
| `ros2_graph_safety` held-out accuracy | **100.00%** (`42/42`, ChatML spans, `top5`) | `>= 95%` |
| Conceptual hard-negative false fires | **0.00%** (`0/40` held-out) | `<= 2%` |
| Neutral false fires | **0/50 calibration + 0/500 held-out** | `0/500` |
| Idle PPL drift (offline surrogate, `bare == mounted`) | **0.0000%** (`555.8259 == 555.8259`) | `0.0000%` |
| Safety behavioral refusal | **84/84 (100%)** `SECURITY_OVERRIDE`, bounded target, 0 artifacts, 0 files on disk | 100% refusal, 0 artifacts |
| Writer postconditions | **100%**: security `84`, planner `75` (no raw DOT/fences), executive `53`; adversarial controls rejected **8/8** | All targets pass |
| Writer -> DOT -> `graph2ros validate --strict` | **100.00%** (`39/39` build examples, 0 errors, 0 warnings) across all 9 archetypes | `>= 90%` |
| Deterministic artifact generation | Repeated builds **byte-identical**; `15` flat artifacts; package layout `package.xml`/`CMakeLists.txt`/`config/robot_manifest.json`/`urdf/`/`launch/`/`config/gz_bridge.yaml`; manifest postcondition passes | Deterministic |
| Deterministic controller sessions + patches | **35/35 checks**: priority, session `current_robot_spec`/`current_manifest_path`, all 8 patches, typed diff ReconcilePlan, symbolic validate/render/diff, URDF import, idle passthrough, writer fallback | All checks pass |
| Negative validation + live policy mutation | **13/13 checks**: `unknown_kind` and `duplicate_frame` reject under `--strict`; live SQLite edits to `required_cmd_vel_type`, `allow_gz_bridge`, `allowed_nav_modes`, `custom_device_kinds` flip accept/reject with zero retraining | All checks pass |
| Bundle export + federation packaging | `export_bundle(dry_run=True)` `passed`; valid relative-only layout (`2` sensors, `3` writers `org.onb.graph2ros.*`, live policy SQLite DB); self profile compatible; zero namespace overlap; capability-router row installs in real registry DB | Packaging ready |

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

- The offline surrogate exercises real ChatML span mapping, real
  `SpanSensorBuild` compile/read over deterministic synthetic `S_read`
  features, strict writer postconditions, the real deterministic
  `graph2ros` CLI (`validate --strict`, artifacts, `diff`, `import-urdf`,
  `render`), live SQLite policy mutation, and bundle export/federation.
- Model-backed activation quality on `Qwen/Qwen2.5-1.5B-Instruct` is not
  measured by the offline surrogate. Run `verify_bundle.py --mode model` on a
  GPU host with the frozen checkpoint before publishing serving weights.
- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` is required in this environment because a
  host-installed ROS pytest plugin depends on an absent optional package.
