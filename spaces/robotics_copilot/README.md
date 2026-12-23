---
title: ONB Robotics Copilot (3D MuJoCo + mink + ruckig)
emoji: 🦾
colorFrom: indigo
colorTo: blue
tags:
  - open-neural-bus
  - robotics
  - mujoco
  - mink
  - ruckig
  - neuro-symbolic
  - qwen2.5
  - agents
  - zerogpu
  - gradio
sdk: gradio
sdk_version: 6.34.0
app_file: app.py
short_description: 3D robot copilot with ONB one-writer verification
python_version: "3.12"
suggested_hardware: zero-a10g
startup_duration_timeout: 1h
---

**Runtime:** ONB v1.0.1 (`open-neural-bus==1.0.1`, mirrored from release tag `v1.0.1`; v1.0.0 tag preserved).


# ONB Robotics Copilot (3D MuJoCo + mink + ruckig)

A split-screen robotics copilot powered by the **Open Neural Bus (ONB)** one-writer-per-token policy, running a real Qwen2.5-1.5B-Instruct host with compiled span sensors and three writer cartridges (`robot_security`, `robot_planner`, `robot_executive`).

## ONB Federated Collection & Live Demo

[**ONB Federated Cartridges Collection**](https://hf.co/collections/jrvr16f84/open-neural-bus-onb-federated-cartridges) · [**Live 3D Robotics Space**](https://huggingface.co/spaces/jrvr16f84/onb-robotics-copilot)

| Cartridge | Repository |
| :--- | :--- |
| Robotics Copilot (Instruct) | [`onb-robotics-copilot-qwen2.5-1.5b-instruct`](https://huggingface.co/jrvr16f84/onb-robotics-copilot-qwen2.5-1.5b-instruct) **← runs this Space** |
| CAD Copilot (Instruct, recommended) | [`onb-cad-copilot-qwen2.5-1.5b-instruct`](https://huggingface.co/jrvr16f84/onb-cad-copilot-qwen2.5-1.5b-instruct) |
| DevOps Tools (Instruct) | [`onb-devops-tools-qwen2.5-1.5b-instruct`](https://huggingface.co/jrvr16f84/onb-devops-tools-qwen2.5-1.5b-instruct) |
| Capability Router (Instruct) | [`onb-capability-router-qwen2.5-1.5b-instruct`](https://huggingface.co/jrvr16f84/onb-capability-router-qwen2.5-1.5b-instruct) |
| Graph2ROS Copilot (Instruct) | [`onb-graph2ros-qwen2.5-1.5b-instruct`](https://huggingface.co/jrvr16f84/onb-graph2ros-qwen2.5-1.5b-instruct) |
| CAD Copilot (base reference) | [`onb-cad-copilot-qwen2.5-1.5b`](https://huggingface.co/jrvr16f84/onb-cad-copilot-qwen2.5-1.5b) |

The language-model side only proposes signals and writer text. Every motion is compiled by a deterministic teacher parser, validated against live SQLite safety rules (floor, reach, velocity, 3D keep-out AABB), solved with full 3D `mink` IK, planned with `ruckig`, rolled out in MuJoCo, and verified against strict numeric postconditions before it is shown.

- **Left column:** prompt box, separate **✅ Allowed actions** and **⛔ Not allowed actions** example groups (including the new complex `pick_throw_3d` cube-throw-into-bin-with-other-cubes command), per-session SQLite rule mutators (`z_floor_min_m`, `max_reach_m`, `max_joint_vel_rad_s`, `keepout_pillar` toggle, reset), and telemetry (`[ROBOT_STATE]`, ONB sensor scores, controller verdict with allowed/not-allowed classification, canonical 3D JSON action, safety error code, mink IK residual).
- **Right column:** the **verified rollout video at the top** (dual-camera `front_iso | wrist`, 30 FPS MP4; allowed motions only), contact/joint display toggles, initial rendered scene, and a Plotly panel with joint tracking (`q(t)` vs `q_cmd(t)`) plus the 3D end-effector trajectory.
- **Complex action:** `pick_throw_3d` grasps a movable cube/block, lifts it, carries it to a ballistic release pose, opens the gripper clear of the pads, launches it with a verified release velocity, and simulates the free-flight arc and settling inside the target bin among four static cubes already resting there.

## Bundles

- Robotics bundle (host profile, sensors, writers): https://huggingface.co/jrvr16f84/onb-robotics-copilot-qwen2.5-1.5b-instruct
- CAD bundle: https://huggingface.co/jrvr16f84/onb-cad-copilot-qwen2.5-1.5b-instruct
- DevOps bundle: https://huggingface.co/jrvr16f84/onb-devops-tools-qwen2.5-1.5b-instruct
- Capability router bundle: https://huggingface.co/jrvr16f84/onb-capability-router-qwen2.5-1.5b-instruct
- Graph2ROS bundle: https://huggingface.co/jrvr16f84/onb-graph2ros-qwen2.5-1.5b-instruct

## Notes

- Only the ONB inference call is decorated with `@spaces.GPU`; MuJoCo (`osmesa`), `mink`, `ruckig`, and SQLite run on CPU.
- Each browser session has isolated `gr.State` (SQLite rule overrides, keep-out toggle, robot/object pose snapshot). SQLite is recreated in memory per request from that plain state.
- Original robotics code lives in the companion repository `open-neural-bus`; the Space vendors the deterministic robotics subset under `examples/robotics_copilot/`.
