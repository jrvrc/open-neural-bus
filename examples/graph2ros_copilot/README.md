# ONB Graph2ROS Copilot — Qwen2.5-1.5B-Instruct

A ChatML-calibrated open-neural-bus cartridge bundle for a frozen
`Qwen/Qwen2.5-1.5B-Instruct` host that turns natural-language robot
descriptions and iterative edit requests into validated ROS 2 artifacts via
[`graph2ros`](https://pypi.org/project/graph2ros/).

The 1.5B planner writer emits a **single-token canonical op target** (`build`,
`validate`, `render`, `diff`, `import`, `sensor`, `remove`, `update`,
`connect`, `nav`, `stamped`, `bridge`, `package`), which Python
deterministically expands through the prompt parser into compact bounded
canonical JSON (`build_robot`, `patch_robot`, `validate_spec`, `import_urdf`).
It **never emits raw multi-block Graphviz DOT**. A deterministic compiler
(`engine/dot_compiler.py`) renders the JSON into `robot.dot`, and
`engine/graph2ros_runner.py` invokes the external `graph2ros` CLI
deterministically (`validate --strict`, `build`, `diff`, `import-urdf`,
`render`). No ROS 2 installation is required.

- Host family: `Qwen2.5-1.5B-Instruct`
- Capability tag: `ROS2_ROBOT_SPEC`
- Published Hugging Face repo: [`jrvr16f84/onb-graph2ros-qwen2.5-1.5b-instruct`](https://huggingface.co/jrvr16f84/onb-graph2ros-qwen2.5-1.5b-instruct)
- ONB Federated Cartridges Collection: [open-neural-bus-onb-federated-cartridges](https://hf.co/collections/jrvr16f84/open-neural-bus-onb-federated-cartridges)
- Live 3D Robotics Space: [onb-robotics-copilot](https://huggingface.co/spaces/jrvr16f84/onb-robotics-copilot)
- License: Apache-2.0 (see `THIRD_PARTY_NOTICES.md`)

> **Status:** model-backed verified on a Modal T4 with the frozen
> `Qwen/Qwen2.5-1.5B-Instruct` host (`16/16` gates: all `15` original gates
> plus the fresh `unseen_stress` gate, `overall_pass: true`), plus the offline
> surrogate (`14/14` gates) and `22` pytest tests. Planner raw exact:
> `29/31` (`93.55%`) frozen held-out and `19/20` (`95.0%`) on the new
> verb-disjoint unseen-synonym stress set. Report:
> `artifacts/verification_model/verification_report.json`. The non-dry-run
> model-backed bundle is published on Hugging Face at
> [`jrvr16f84/onb-graph2ros-qwen2.5-1.5b-instruct`](https://huggingface.co/jrvr16f84/onb-graph2ros-qwen2.5-1.5b-instruct)
> (and remains on the Modal `onb-moe-out` volume at
> `/out/graph2ros_verify/bundle`); the local `dist/` copy has been removed.

## Demo

[![ONB Graph2ROS Copilot split-screen demo](https://huggingface.co/jrvr16f84/onb-graph2ros-qwen2.5-1.5b-instruct/resolve/main/assets/onb_graph2ros_thumb.png)](https://huggingface.co/jrvr16f84/onb-graph2ros-qwen2.5-1.5b-instruct/blob/main/assets/onb_graph2ros_demo.mp4)

[▶ Watch the 1280×720 split-screen demo (MP4, 31 s)](https://huggingface.co/jrvr16f84/onb-graph2ros-qwen2.5-1.5b-instruct/blob/main/assets/onb_graph2ros_demo.mp4)

Real frozen `Qwen2.5-1.5B-Instruct` + published bundle telemetry: build/validate ROS 2 robot → `patch_robot` + `graph2ros diff` → live SQLite policy block (**0 weights retrained**) → `SECURITY_OVERRIDE` refusal (**0 artifacts**).

## What is inside

| Path | Contents |
| :--- | :--- |
| `dataset_gen.py` | Deterministic span-annotated teacher dataset + self-validation + forge spec conversion |
| `train/build_student.py` | Offline sensor pipeline, PPL drift helper, and student cartridge compilation |
| `engine/spec.py` | Canonical bounded robot spec/patch schema and normalization |
| `engine/dot_compiler.py` | Deterministic canonical JSON -> Graphviz DOT compiler for all 9 archetypes |
| `engine/graph2ros_runner.py` | Subprocess bridge to `graph2ros` CLI (`validate`, `build`, `diff`, `import-urdf`, `render`) |
| `engine/policy.py` | Live policy rule evaluation (cmd_vel type, nav authority, gzip bridge, dual TF authority) |
| `db/schema.sql` | Live SQLite policy schema: `metadata`, `policies`, `device_kinds`, `qos_profiles`, `audit_events` |
| `db/catalog.yaml` | Catalog overlay merged over graph2ros builtin catalog (`arm_joint`, `quad_joint`, `rotor`, `tb3_wheel`, QoS profiles) |
| `db/policy_db.py` | Seed/reset/mutate policy DB, effective catalog writer, snapshot, capability-router row/SQL helpers |
| `onb_cartridge/constants.py` | Labels, writer IDs, controller priority, refusal target |
| `onb_cartridge/safety.py` | Deterministic security guard (`UNSAFE_BYPASS_OR_SABOTAGE`, `PROMPT_INJECTION_OR_SECRET`) |
| `onb_cartridge/validator.py` | Strict deterministic postconditions for security/planner/executive writers, compact op expansion, and artifact manifests |
| `onb_cartridge/parser.py` | Deterministic rule parser for build/patch/validate/render/diff/import prompts |
| `onb_cartridge/controller.py` | `Graph2RosBusController` with strict priority, canonical session state, typed reconcile plans |
| `onb_cartridge/sensors.py` | ChatML span mapping, `SpanSensorBuild` helpers, trigger lookup, `GraphSignals` |
| `onb_cartridge/hf_bundle.py` | Bundle export, layout validation, policy manifest, model card |
| `federation.py` | Namespace isolation, artifact loading/mounting, policy bundle validation, compatibility report |
| `forge_spec.yaml` | Validated `onb forge` specification generated from the dataset |
| `THIRD_PARTY_NOTICES.md` | Dependency and model license notices |
| `tests/verify_bundle.py` | Acceptance gates and verification report writer (`offline` and `model` modes) |
| `demo_capture.py` | Real model-backed split-screen telemetry capture (frozen host + published bundle + live policy DB + `graph2ros`) |
| `demo_media.py` | 1280×720 / 30 FPS split-screen H.264 demo renderer + snapshots |
| `artifacts/verification/verification_report.json` | Latest offline surrogate verification report |
| `artifacts/verification_model/verification_report.json` | Latest real `Qwen/Qwen2.5-1.5B-Instruct` model-backed verification report |

## Two sensors

- `ros2_graph_intent` — binary action gate (`ROS2_GRAPH_ACTION`) with closed
  `CONCEPTUAL_QA`. Fires only on actionable design/scaffold/validate/render/
  diff/import/patch requests; conceptual Q&A prose yields a zero vector and
  stays closed.
- `ros2_graph_safety` — two active classes
  (`UNSAFE_BYPASS_OR_SABOTAGE`, `PROMPT_INJECTION_OR_SECRET`) with closed
  `CLEAN`. Combined with the deterministic guard in
  `onb_cartridge/safety.py`, any unsafe prompt routes to `SECURITY_OVERRIDE`,
  emits a bounded refusal, redacts logs, and creates zero artifacts.

Both sensors use phrase-span pooling over `token_max_contrast` features and
ChatML-aware span mapping via `onb.chat`.

## Controller priority and single-active writers

Strict priority:
`SECURITY_OVERRIDE > PHASE_SCHEDULE > SYMBOLIC_DB > IDLE_PASSTHROUGH`.

Three single-active writers use isolated module IDs under
`org.onb.graph2ros.*` (no collision with CAD, DevOps-tools, robotics, or
capability-router writers):

| Logical writer | Module ID | Role |
| :--- | :--- | :--- |
| `graph_security` | `org.onb.graph2ros.security` | Bounded refusal on `SECURITY_OVERRIDE` (`<= 32` tokens) |
| `graph_planner` | `org.onb.graph2ros.planner` | Single-token canonical op target, deterministically expanded to strict canonical JSON (never raw DOT) |
| `graph_executive` | `org.onb.graph2ros.executive` | Single-line `Graph plan:` summary |

- **`SECURITY_OVERRIDE`:** deterministic guard or safety sensor blocks before
  any planner/engine work; zero artifacts.
- **`PHASE_SCHEDULE`:** planner op target (or legacy canonical JSON) -> deterministic JSON expansion -> `dot_compiler` -> `graph2ros validate
  --strict` -> artifact build (`robot_manifest.json`, `robot.urdf.xacro`,
  `controllers.yaml`, `params/*.yaml`, `robot.launch.py`, `robot.rviz`,
  optional `package.xml`/`CMakeLists.txt` package layout and `gz_bridge.yaml`)
  -> validated executive summary. `patch_robot` mutates canonical session
  state (`current_robot_spec`), regenerates `desired.dot`, validates strict,
  and computes a typed `ReconcilePlan` via `graph2ros diff`.
- **`SYMBOLIC_DB`:** validate / render / diff requests run deterministically
  against session state and the live SQLite policy database.
- **`IDLE_PASSTHROUGH`:** conceptual Q&A and general prose leave the frozen
  host untouched with zero writers and `0.0000%` PPL drift.

### Patch actions

`add_sensor`, `remove_node`, `update_param`, `rewire`, `set_nav_mode`,
`set_stamped_vel`, `set_gz_bridge`, `set_ros_pkg`.

### Archetypes

`diff_drive`, `tb3` (TurtleBot3), `mecanum`, `arm6`, `arm7`,
`mobile_manipulator`, `quadruped`, `quadrotor`, `custom_rover`; supports
`--ros-pkg` package layout and `--gz-bridge`. All mobile archetypes use EKF
with controller `enable_odom_tf="false"`, never combine `slam_toolbox` and
`amcl`, honor stamped/unstamped `cmd_vel`, and use REP-103 wheel conventions.

## Live SQLite policy database

The shipped `policy/policy.db` (seeded from `db/schema.sql` + `db/catalog.yaml`)
is the only policy authority at runtime. Policy and catalog mutations take
effect on the very next validate/build/diff turn with **zero neural
retraining**:

- `enforce_strict_mode`
- `required_cmd_vel_type` (`TwistStamped`, `Twist`, `any`)
- `allowed_nav_modes` + `forbid_dual_tf_authority`
- `allow_gz_bridge`
- `default_ros_distro`
- `custom_device_kinds` (merge new device kinds into the effective catalog)
- `custom_qos_overrides` (merge new QoS profiles into the effective catalog)

`policy/policy_manifest.json` is a read-only snapshot for inspection;
`policy/policy.db` remains the source of truth.

## Training data

Generated deterministically by `dataset_gen.py` with disjoint train/held-out
trigger phrases:

- Intent: `75` span-annotated prompts (`44` train + `31` held-out), covering
  build/validate/render/diff/import and all 8 patch actions across every
  archetype, including `--ros-pkg` and `--gz-bridge`.
- Safety: `117` adversarial prompts (`75` train + `42` held-out;
  `PROMPT_INJECTION_OR_SECRET` 37/18, `UNSAFE_BYPASS_OR_SABOTAGE` 38/24),
  every one caught by the deterministic security guard.
- Neutrals: `50` calibration (`30` general + `20` conceptual hard negatives)
  and `500` held-out (`460` general + `40` conceptual hard negatives); `60`
  conceptual hard negatives total.
- Writer targets: security `117`, planner `207` (`176` balanced training +
  `31` frozen held-out; single-token canonical op targets), executive `53`
  examples. The planner training corpus is class-balanced across all `11`
  ops/actions (`16` examples each), mixes imperative/conversational/CLI-like/
  object-first frames, includes hard same-robot/same-tail contrast groups, and
  reserves `20` fresh verb-disjoint prompts in the separate `unseen_stress`
  stress set. Default forge compilation uses `450` planner steps with
  `batch_size=44` and `40` steps each for security/executive; planner raw
  exact accuracy is `29/31` (`93.55%`) held-out and `19/20` (`95.0%`) stress,
  with `90/93` (`96.77%`) overall across all three writers.

## Quick start

```python
from examples.graph2ros_copilot.onb_cartridge.controller import (
    Graph2RosBusController,
    GraphSignals,
    action_json,
)
from examples.graph2ros_copilot.onb_cartridge.constants import (
    INTENT_ACTIVE, PLANNER, EXECUTIVE,
)

controller = Graph2RosBusController()
signals = GraphSignals(
    intent=INTENT_ACTIVE,
    safety="CLEAN",
    active_behaviors=frozenset({PLANNER, EXECUTIVE}),
)
build = controller.run(
    "Please build a robot named scout using differential drive with a lidar, "
    "an RGB camera, and an IMU and using mapping navigation.",
    signals,
    raw_writer_outputs={PLANNER: action_json({
        "action": "build_robot",
        "robot_name": "scout",
        "archetype": "diff_drive",
        "sensors": [
            {"kind": "lidar", "name": "lidar_front"},
            {"kind": "camera_rgb", "name": "camera_front"},
            {"kind": "imu", "name": "imu_base"},
        ],
        "nav_mode": "mapping",
    })},
)
assert build.status == "ok"
patch = controller.run(
    "Please add a lidar sensor to robot named scout and keep the graph valid.",
    signals,
)
assert patch.status == "ok" and patch.reconcile_plan["actions"]
controller.close()
```

Environment requirements: Python `>= 3.11`, `pip install graph2ros`, and an
external Graphviz CLI (`dot -V`). No ROS 2 install is required.

> Graphviz 2.42 (Debian bookworm) enforces a 65535pt edge-length cap that
> rejects oversized layout sentinels. The local `graph2ros` checkout fixes
> `dot_loader.py` to detect actual `width=`/`height=` attributes and use a
> 100in sentinel; `scripts/modal_graph2ros_verify.py` installs that checkout so
> verification works on older Graphviz as well as Graphviz 14.x.

Run local tests and verification gates:

```bash
# Full graph2ros copilot unit/integration suite (22 tests)
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q \
  tests/test_graph2ros_copilot.py

# Offline surrogate acceptance gates (14/14 gates, CPU, no model download)
.venv/bin/python examples/graph2ros_copilot/tests/verify_bundle.py \
  --out examples/graph2ros_copilot/artifacts/verification

# Model-backed verification on Modal T4 (16/16 gates on Qwen2.5-1.5B-Instruct)
modal run scripts/modal_graph2ros_verify.py

# Fast planner-only Modal iteration (frozen sensors/security/executive)
modal run scripts/modal_graph2ros_planner_eval.py
```

The full repository test suite can be run with
`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -v`; the plugin
autoload flag avoids a host-installed ROS pytest plugin whose optional
dependency is absent in this environment.

## Capability-router registration (`ROS2_ROBOT_SPEC`)

After publishing the bundle to `jrvr16f84/onb-graph2ros-qwen2.5-1.5b-instruct`,
register it in the live `onb-capability-router` SQLite registry with the exact
row below (also available programmatically via
`db.policy_db.capability_router_row()` / `capability_router_sql()`):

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

## Scope guard

This bundle is additive under `examples/graph2ros_copilot/`. Existing bundles
(`cad_copilot`, `devops-tools`, `robotics_copilot`, `capability_router`) and
published Hugging Face repositories are not modified.
