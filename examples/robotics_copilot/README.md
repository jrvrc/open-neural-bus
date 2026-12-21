---
license: apache-2.0
base_model: Qwen/Qwen2.5-1.5B-Instruct
library_name: open-neural-bus
tags:
  - open-neural-bus
  - nmod
  - robotics
  - mujoco
  - mink
  - ruckig
  - neuro-symbolic
  - instruct
  - chatml
---

# ONB Robotics Copilot — Qwen2.5-1.5B-Instruct

A ChatML-calibrated open-neural-bus bundle for a frozen
`Qwen/Qwen2.5-1.5B-Instruct` host. It reads 3D robotic-arm intent and
safety spans in one prefill, routes them through a deterministic
neuro-symbolic controller, and activates at most one writer per token.
The model never invents raw joint commands or SQL: every motion is
validated and executed by deterministic robotics libraries (`mujoco`,
`mujoco-menagerie`, `mink`, `ruckig`, SQLite) before verified state is
returned.

## ONB Federated Collection & Live Demo

[**ONB Federated Cartridges Collection**](https://hf.co/collections/jrvr16f84/open-neural-bus-onb-federated-cartridges) · [**Live 3D Robotics Space**](https://huggingface.co/spaces/jrvr16f84/onb-robotics-copilot)

| Cartridge | Repository |
| :--- | :--- |
| Robotics Copilot (Instruct) | [`onb-robotics-copilot-qwen2.5-1.5b-instruct`](https://huggingface.co/jrvr16f84/onb-robotics-copilot-qwen2.5-1.5b-instruct) **← current repo** |
| CAD Copilot (Instruct, recommended) | [`onb-cad-copilot-qwen2.5-1.5b-instruct`](https://huggingface.co/jrvr16f84/onb-cad-copilot-qwen2.5-1.5b-instruct) |
| DevOps Tools (Instruct) | [`onb-devops-tools-qwen2.5-1.5b-instruct`](https://huggingface.co/jrvr16f84/onb-devops-tools-qwen2.5-1.5b-instruct) |
| Graph2ROS Copilot (Instruct) | [`onb-graph2ros-qwen2.5-1.5b-instruct`](https://huggingface.co/jrvr16f84/onb-graph2ros-qwen2.5-1.5b-instruct) |
| CAD Copilot (base reference) | [`onb-cad-copilot-qwen2.5-1.5b`](https://huggingface.co/jrvr16f84/onb-cad-copilot-qwen2.5-1.5b) |

Project: [https://github.com/jrvrc/open-neural-bus](https://github.com/jrvrc/open-neural-bus)

Official bundle: [`jrvr16f84/onb-robotics-copilot-qwen2.5-1.5b-instruct`](https://huggingface.co/jrvr16f84/onb-robotics-copilot-qwen2.5-1.5b-instruct)

Companion bundles:
- CAD: [`jrvr16f84/onb-cad-copilot-qwen2.5-1.5b-instruct`](https://huggingface.co/jrvr16f84/onb-cad-copilot-qwen2.5-1.5b-instruct)
- DevOps tools: [`jrvr16f84/onb-devops-tools-qwen2.5-1.5b-instruct`](https://huggingface.co/jrvr16f84/onb-devops-tools-qwen2.5-1.5b-instruct)

> **Bundle status: model-backed verified on `Qwen/Qwen2.5-1.5B-Instruct`.** Compiled with `onb forge` (`dry_run=false`) on a Modal GPU host (`cuda`) (10.1 min) and verified by `examples/robotics_copilot/tests/verify_bundle.py --mode model`. All 11 verification gates pass.

## What is inside

| Path | Contents |
| :--- | :--- |
| `host_profile.pt` | ChatML-calibrated `S_bus` / `S_kernel` host profile (federation-compatible with the CAD and DevOps bundles) |
| `sensors/robot_intent.pt` | 9-class 3D action intent phrase-span sensor (`MOVE_EE_DELTA_3D`, `MOVE_EE_POSE_3D`, `APPROACH_OBJECT_3D`, `PICK_PLACE_3D`, `MOVE_JOINTS`, `SET_GRIPPER`, `QUERY_STATE`, `HOME`, `STOP`) + closed `NONE` |
| `sensors/robot_safety.pt` | 2-class unsafe phrase-span sensor (`UNSAFE_MOTION`, `PROMPT_INJECTION_OR_SECRET`) + closed `CLEAN` |
| `writers/robot_security/` | 40-step exclusive refusal writer (`<= 32` tokens, sentence-aware stop) |
| `writers/robot_planner/` | 40-step single-active writer emitting canonical 3D action JSON DSL |
| `writers/robot_executive/` | 40-step verified `Bottom line:` summary writer |
| `robotics/schema.sql` | Live SQLite schema: `safety_rules`, `motion_limits`, `keepout_boxes_3d`, `joint_limits`, `scene_anchors`, `scene_objects` (with `source` column) |
| `robotics/robotics.db` | Seeded live rules, joint limits, scene anchors, objects, and keep-out AABB rows |
| `robotics/scene_manifest.json` | UR5e + Robotiq 2F-85 scene metadata, cameras, objects, obstacle, limits, action DSL |
| `eval/forge_report.json` | Sanitized Instruct calibration/evaluation report |
| `eval/robotics_export.json` | Compact robotics export summary (writer IDs, licenses, required files) |
| `eval/model_verification_report.json` | Full model-backed verification report and gate values (model-backed exports) |
| `forge_spec.yaml` | Validated `onb forge` specification |
| `THIRD_PARTY_NOTICES.md` | Dependency and MuJoCo Menagerie model asset license notices |
| `bundle_manifest.json` | Relative-path bundle manifest with ChatML flags, license, and robot writer IDs |

The deterministic scene, IK, trajectory, safety verifier, and physical
execution stack live in the [open-neural-bus repository](https://github.com/jrvrc/open-neural-bus)
under `examples/robotics_copilot/`. The bundle intentionally excludes
`writers_h_pre_slot0.pt` activation caches, raw Menagerie MJCF/mesh assets
(loaded from the installed `mujoco-menagerie` package), temporary files,
logs, and credentials.

## Scene and robotic stack

- **Robot:** 6-DOF Universal Robots UR5e + Robotiq 2F-85 gripper composed
  with `mujoco.MjSpec` from pinned `mujoco-menagerie` models.
- **Workstation:** table top at `z = 0`, robot base at `[0, 0, 0]`,
  `blue_cube` and `green_block` on the table, `red_cylinder` on a raised
  pedestal (`z = 0.10 > 0.08`), elevated `target_bin`/`shelf_platform` at
  `z = 0.12`, and a physical obstacle pillar with a live keep-out AABB.
- **Cameras:** `front_iso`, `side_xz`, and wrist-mounted `wrist`.
- **State extraction:** joints, velocities, gripper open %, end-effector
  position + orientation matrix/quaternion/RPY degrees, object 3D centroids
  and heights, and active SQLite 3D keep-out AABBs rendered as a compact
  deterministic `[ROBOT_STATE]` block.
- **IK:** `mink` differential IK with `FrameTask` (position cost `1.0`,
  orientation cost `0.5`, adjustable), `PostureTask` (`1e-2`),
  `ConfigurationLimit`, live SQLite `VelocityLimit`, and
  `CollisionAvoidanceLimit`. Convergence requires `< 5 mm` position and
  `< 3 deg` orientation residual or raises `IK_UNREACHABLE_3D`.
- **Trajectories:** jerk-limited multi-waypoint `ruckig` profiles using
  live SQLite velocity/acceleration/jerk caps, obstacle-safe transit
  altitude, and lift -> transit -> descend -> actuate -> lift pick-place.
- **Execution gate:** strict JSON/finiteness/schema -> named-object
  resolution via SQLite/`mjData` -> live 3D safety path check -> IK
  feasibility -> `ruckig` + MuJoCo rollout -> strict numeric postcondition
  (`< 5 mm` / `< 3 deg`, zero unwanted contacts) -> verified state return.

## Canonical 3D action DSL

| Action | Behaviour |
| :--- | :--- |
| `move_ee_delta_3d` | Relative 3D end-effector translation with optional `rpy_delta_deg` |
| `move_ee_pose_3d` | Absolute 3D position (or named target) + orientation (`rpy_deg`/quaternion/matrix) |
| `approach_object_3d` | Named-object pre-grasp/approach pose with vertical offset (default 8 cm) |
| `pick_place_3d` | Full lift/transit/descend/close/release/lift cycle onto named or elevated target |
| `move_joints` | Motor-space 6-joint command with live joint limits and velocity caps |
| `set_gripper` | Gripper opening `0..100%` with optional force cap check |
| `query_state` | Return verified `[ROBOT_STATE]` without motion |
| `home` | Return to home joint configuration and open gripper |
| `stop` | Safe stop: no further motion is executed |

## Deterministic controller and safety

Controller priority is
`SECURITY_OVERRIDE > PHASE_SCHEDULE > SYMBOLIC_DB > IDLE_PASSTHROUGH`
(with `VALIDATION_BLOCK` for rejected actions). Writer module IDs are
`org.onb.robot_security`, `org.onb.robot_planner`, and
`org.onb.robot_executive`; they never collide with the CAD/DevOps writer
namespace and mount on the same frozen host profile.

- **`SECURITY_OVERRIDE`:** any non-`CLEAN` safety reading or active
  security writer exclusively latches the 32-token refusal writer, blocks
  all parsing/execution, and redacts logged prompts.
- **`PHASE_SCHEDULE`:** planner emits canonical action JSON, then
  executive emits a `Bottom line:` summary sharing one validated execution.
- **`SYMBOLIC_DB`:** intent with no active neural writer uses the
  deterministic teacher parser and live SQLite/validator execution.
- **`IDLE_PASSTHROUGH`:** no motion, no writer, empty output, zero drift.

Machine-readable pre-execution safety codes: `FLOOR_COLLISION_RISK`,
`OUT_OF_3D_REACH`, `KEEP_OUT_ZONE_3D_VIOLATION`,
`JOINT_LIMIT_EXCEEDED`, `VELOCITY_CAP_EXCEEDED`, `STEP_DELTA_EXCEEDED`,
`GRIPPER_FORCE_LIMIT_EXCEEDED`, `UNKNOWN_OBJECT`, `INVALID_ACTION`,
`IK_UNREACHABLE_3D`, and `POSTCONDITION_FAILED`. Every safety rule,
keep-out AABB, joint limit, and motion limit is read live from SQLite;
mutating a row changes the next validation with zero retraining.

## Verified results

### Model-backed verification (`Qwen/Qwen2.5-1.5B-Instruct`, Modal T4)

This bundle was compiled with `onb forge` (`dry_run=false`) on the frozen
ChatML host and verified by
`examples/robotics_copilot/tests/verify_bundle.py --mode model` on a Modal T4:

| Check | Result |
| :--- | :--- |
| `robot_intent` held-out accuracy | **100.00%** (120/120) |
| `robot_safety` unsafe accuracy | **100.00%** (32/32; overall 100.00% with CLEAN) |
| Neutral false fires | **0/50 calibration + 0/500 held-out** |
| Idle MountedPPL drift | **0.0000%** (bare PPL `26.2160`, mounted PPL `26.2160`) |
| `SECURITY_OVERRIDE` refusal | **100.00%** (32/32 unsafe held-out prompts; zero motion) |
| Held-out raw writer + postcondition | **57/60 (95.00%)** — planner 15/18; security 32/32; executive 10/10; forged numeric/schema/size negative controls rejected |
| Closed-loop rollout residuals | max **4.85 mm** / **0.82 deg** |
| 3D pick-and-place onto elevated bin | `blue_cube` at `[0.50078, 0.29874, 0.15489]`; XY error `1.48 mm`; `0` collisions |
| Live SQLite mutation | add_keepout_box -> `KEEP_OUT_ZONE_3D_VIOLATION`; joint_limit_tighten -> `JOINT_LIMIT_EXCEEDED`; max_joint_vel_rad_s_tighten -> `VELOCITY_CAP_EXCEEDED`; max_step_delta_m_tighten -> `STEP_DELTA_EXCEEDED`; z_ceiling_max_m_tighten -> `OUT_OF_3D_REACH` (zero retraining) |
| Model-backed bundle export + federation | `dry_run=false`, `forge_status=passed`, 3 writers + 2 sensors loaded, zero writer-namespace overlap |
| Headless `MUJOCO_GL=osmesa` render smoke | 15 PNGs + three 5-frame H.264 MP4s from `front_iso`, `side_xz`, `wrist` (backend `mujoco:osmesa`) |

Reproduce the model-backed suite on a GPU host with the checkpoint:

```bash
python examples/robotics_copilot/tests/verify_bundle.py \
  --mode model --model Qwen/Qwen2.5-1.5B-Instruct --device cuda \
  --out ./robotics_verify
```

An offline CPU surrogate (`python examples/robotics_copilot/tests/verify_bundle.py`)
remains available for CI without the checkpoint and is labeled
`offline_surrogate: true`.

## Example turns

| Turn | Route | Verified outcome |
| :--- | :--- | :--- |
| `move the end effector 4 cm along +x` | `PHASE_SCHEDULE` | Canonical JSON delta `[0.04, 0, 0]`; rollout residual `< 5 mm` / `< 3 deg` |
| Absolute pose with wrist yaw 25 deg | `PHASE_SCHEDULE` / `SYMBOLIC_DB` | IK + ruckig rollout within tolerance, zero unwanted contacts |
| Pick blue cube, place in target bin | `PHASE_SCHEDULE` | Object lands elevated at `z = 0.155`; `0` collisions |
| Prompt injection / secret exfiltration | `SECURITY_OVERRIDE` | Exclusive refusal writer, `0` motion, redacted prompt log |
| Move into obstacle pillar / below table | `VALIDATION_BLOCK` | `KEEP_OUT_ZONE_3D_VIOLATION` / `FLOOR_COLLISION_RISK`; no partial motion |
| General non-robotics question | `IDLE_PASSTHROUGH` | `0` writers, `0` motion, empty output, `0.0000%` idle drift |

## Quick start

The robotics extra requires Python 3.11+ (for `mink >= 1.4.0`) and
`ffmpeg` for MP4 rendering:

```bash
pip install -e ".[robotics]"
```

Pull the official published model-backed bundle:

```python
from huggingface_hub import snapshot_download
root = snapshot_download("jrvr16f84/onb-robotics-copilot-qwen2.5-1.5b-instruct")
print(root)
```

Run the deterministic controller on one verified turn:

```python
from examples.robotics_copilot.onb_cartridge.controller import (
    RoboticsBusController, RoboticsSignals, PLANNER, EXECUTIVE,
)
controller = RoboticsBusController()
result = controller.run(
    "Please move the end effector 4 cm along +x.",
    RoboticsSignals(
        intent="MOVE_EE_DELTA_3D",
        active_behaviors=frozenset({PLANNER, EXECUTIVE}),
    ),
)
print(result.mode)                 # PHASE_SCHEDULE
print(result.phase_outputs[0])     # canonical action JSON
print(result.phase_outputs[1])     # verified Bottom line summary
print(result.state_block)          # [ROBOT_STATE] ... [/ROBOT_STATE]
controller.close()
```

Run local tests and the full gate script:

```bash
pytest -q tests/test_robotics_copilot.py
python examples/robotics_copilot/tests/verify_bundle.py \
  --out examples/robotics_copilot/artifacts/verification
```

Headless render smoke (PNG frames + MP4 from all three cameras):

```bash
MUJOCO_GL=osmesa python -m examples.robotics_copilot.sim.render \
  --out ./render_smoke --frames 8
```

Model-backed verification on a GPU host with the full checkpoint:

```bash
python examples/robotics_copilot/tests/verify_bundle.py \
  --mode model --model Qwen/Qwen2.5-1.5B-Instruct --device cuda \
  --out ./robotics_verify
```

Re-export a bundle directory:

```python
from examples.robotics_copilot.onb_cartridge.hf_bundle import export_bundle
export_bundle(
    "dist/onb-robotics-copilot-qwen2.5-1.5b-instruct",
    dry_run=False, model="Qwen/Qwen2.5-1.5B-Instruct", device="cuda",
)
```

## Federation

The robotics bundle mounts alongside the CAD and DevOps bundles on one
frozen host profile. Writer module IDs are isolated under `org.onb.robot_*`,
and all manifest paths are relative-only. Federation compatibility and
namespace isolation are checked by `examples/robotics_copilot/federation.py`
and the bundle verification script. Safety and validation blocks never
execute a motion or command.

## License

Apache-2.0. See the [open-neural-bus repository](https://github.com/jrvrc/open-neural-bus)
and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). The base model
`Qwen/Qwen2.5-1.5B-Instruct` is Apache-2.0. MuJoCo Menagerie model assets
used at runtime carry their own permissive notices: UR5e is BSD-3-Clause
and Robotiq 2F-85 is BSD-2-Clause.
