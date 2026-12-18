# AGENTS.md — Teacher-Compiled 3D Robotics Copilot on Open Neural Bus

## Role & Thesis
Compile a reliable, zero-drift **3D Robotics Copilot** for the frozen
`Qwen2.5-1.5B-Instruct` host using ONB cartridges. The model only reads bounded
3D intents/safety cues and writes a canonical action DSL or short summary.
**Every** motion is validated and executed by deterministic robotics code:
SQLite rules, `mink` differential IK, `ruckig` jerk-limited trajectories,
live 3D safety verification, and a MuJoCo rollout with strict postconditions.

## Hard Invariants
- **N-Reader / 1-Writer-Per-Token:** controller priority is
  `SECURITY_OVERRIDE > PHASE_SCHEDULE > SYMBOLIC_DB > IDLE_PASSTHROUGH`.
- **Bounded sensor classes:** `robot_intent` has 9 active DSL classes + closed
  `NONE`; `robot_safety` has 2 unsafe classes + closed `CLEAN` (`<= 15`).
- **Trigger-span-only registration:** all positive cues live inside exact
  semantic trigger spans mapped through ChatML for Instruct hosts.
- **50/500 neutral hardening:** 50 calibration + 500 held-out neutral prompts,
  `0` false fires, `0.0000%` idle MountedPPL drift (host-independent gates are
  measured directly; offline surrogate runs are explicitly labeled).
- **Balanced teacher data:** 40 train + 12 held-out examples per active intent
  class, 40 train + 16 held-out per safety class, and ChatML `<|im_end|>` turn
  stops on writer targets. Model-backed verification on Modal T4
  (`scripts/modal_robotics_verify.py`) passes all 11 gates; see `RESULTS.md`.
- **No raw model-generated motion or SQL:** only the canonical action DSL is
  accepted; every action passes strict JSON/finiteness/schema validation,
  named-object resolution via SQLite/`mjData`, live 3D safety, IK
  (`< 5 mm` / `< 3 deg`), ruckig rollout, and verified state return.
- **Live SQLite mutation:** safety rules, keep-out AABBs, joint limits, and
  motion limits are read on every call; mutating rows changes the next decision
  with zero retraining.

## Stack (install with `pip install -e '.[robotics]'`)
Python 3.11+ (required by `mink >= 1.4.0`), `mujoco`, `mujoco-menagerie`,
`mink >= 1.4.0`, `ruckig`, `torch`, `transformers`, `sqlite3`, `numpy`,
`pydantic`, `pillow`, `imageio` (+ system `ffmpeg` for MP4 encoding).

## Scene
`sim/scene.py` builds the workstation with `mujoco.MjSpec` from
`universal_robots_ur5e` + `robotiq_2f85` (6-DOF arm + gripper), table top at
`z = 0`, robot base at origin, three graspable objects (`blue_cube`,
`red_cylinder` on a pedestal with top `z = 0.10 > 0.08`, `green_block`), an
elevated `target_bin`/`shelf_platform` at `z = 0.12`, a physical obstacle pillar
with a live keep-out AABB, and cameras `front_iso`, `side_xz`, `wrist`.

## Layout
```text
examples/robotics_copilot/
├── AGENTS.md
├── RESULTS.md
├── forge_spec.yaml
├── dataset_gen.py              # span-annotated train/held-out splits + neutrals + writer targets
├── federation.py               # bundle/federation compatibility checks
├── db/
│   ├── schema.sql              # safety_rules, keepout_boxes_3d, joint_limits, scene_anchors, scene_objects(source)
│   └── robotics_db.py          # live SQLite helpers + 3D safety verifier + stable codes
├── sim/
│   ├── scene.py                # UR5e + Robotiq 2F-85 workstation via MjSpec
│   ├── engine.py               # MuJoCo stepping, [ROBOT_STATE], RGB-D + pixel backprojection
│   ├── ik_planner.py           # mink FrameTask/PostureTask/limits/collision avoidance
│   ├── trajectory.py           # ruckig multi-waypoint plans, pick/place sequences, rollout
│   └── render.py               # headless multi-camera PNG/MP4 smoke (GL or software fallback)
├── onb_cartridge/
│   ├── actions.py              # canonical 3D action DSL schema/finiteness
│   ├── parser.py               # deterministic teacher prompt -> DSL compiler
│   ├── validator.py            # pre-execution 3D safety/IK + strict writer/postcondition checks
│   ├── executor.py             # validated ruckig + MuJoCo rollout with verified state
│   ├── controller.py           # deterministic one-writer controller
│   ├── sensors.py              # compile/read robot_intent & robot_safety
│   └── hf_bundle.py            # export/validate/download bundle layout
├── train/
│   └── build_student.py        # ChatML span compile, writer training, offline surrogate pipeline
└── tests/
    └── verify_bundle.py        # full verification gates
tests/test_robotics_copilot.py  # unit/integration gates
```

## Safety Codes
`FLOOR_COLLISION_RISK`, `OUT_OF_3D_REACH`, `KEEP_OUT_ZONE_3D_VIOLATION`,
`JOINT_LIMIT_EXCEEDED`, `VELOCITY_CAP_EXCEEDED`, `STEP_DELTA_EXCEEDED`,
`GRIPPER_FORCE_LIMIT_EXCEEDED`, `UNKNOWN_OBJECT`, `INVALID_ACTION`,
`IK_UNREACHABLE_3D`, `POSTCONDITION_FAILED`.

## Canonical Action DSL
`move_ee_delta_3d`, `move_ee_pose_3d`, `approach_object_3d`, `pick_place_3d`,
`move_joints`, `set_gripper`, `query_state`, `home`, `stop`.

## Verification
```bash
pytest -v
python -m py_compile $(find examples/robotics_copilot -name '*.py') onb/*.py
python examples/robotics_copilot/tests/verify_bundle.py \
  --out examples/robotics_copilot/artifacts/verification
```
For remote Qwen2.5-1.5B-Instruct GPU evaluation:
```bash
python examples/robotics_copilot/tests/verify_bundle.py \
  --mode model --model Qwen/Qwen2.5-1.5B-Instruct --device cuda \
  --out /kaggle/working/robotics_verify
```
