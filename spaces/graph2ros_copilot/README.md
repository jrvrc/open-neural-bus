---
title: ONB Graph2ROS Copilot (NL → Validated ROS 2 Artifacts)
emoji: 🤖
colorFrom: indigo
colorTo: blue
tags:
  - open-neural-bus
  - robotics
  - ros2
  - graph2ros
  - urdf
  - graphviz
  - neuro-symbolic
  - qwen2.5
  - agents
  - zerogpu
  - gradio
sdk: gradio
sdk_version: 6.34.0
app_file: app.py
short_description: NL to validated ROS 2 artifacts with graph2ros
python_version: "3.12"
suggested_hardware: zero-a10g
startup_duration_timeout: 1h
---

**Runtime:** ONB v1.0.1 (`open-neural-bus==1.0.1`, mirrored from release tag `v1.0.1`; v1.0.0 tag preserved).


# ONB Graph2ROS Copilot (NL → Validated ROS 2 Artifacts)

Turn natural-language robot descriptions and iterative edits into validated
ROS 2 artifacts with **ONB** + **[`graph2ros`](https://pypi.org/project/graph2ros/)**
on a frozen `Qwen/Qwen2.5-1.5B-Instruct` host. The published bundle is downloaded
at runtime with `snapshot_download` — no model weights are duplicated in this
Space.

- **Bundle:** [`jrvr16f84/onb-graph2ros-qwen2.5-1.5b-instruct`](https://huggingface.co/jrvr16f84/onb-graph2ros-qwen2.5-1.5b-instruct)
- **Collection:** [ONB Federated Cartridges](https://hf.co/collections/jrvr16f84/open-neural-bus-onb-federated-cartridges)
- **Companion live Space:** [ONB Robotics Copilot](https://huggingface.co/spaces/jrvr16f84/onb-robotics-copilot)

## What runs where

- **ZeroGPU (`@spaces.GPU(duration=30)`):** one frozen-host prefill sensor pass
  (`ros2_graph_intent`, `ros2_graph_safety`) plus forced single-active writers
  (`org.onb.graph2ros.security`, `org.onb.graph2ros.planner`,
  `org.onb.graph2ros.executive`). No `torch.cuda` calls at import or in CPU
  handlers.
- **CPU (deterministic):** canonical spec normalization, `engine/dot_compiler.py`,
  `graph2ros validate --strict` / `build` / `diff` / `render`, the external
  Graphviz `dot` CLI, per-session SQLite `policy/policy.db` validation, SVG
  rendering, ZIP packaging and preview code tabs.

## Features

- **Preloaded verified starter preview** on page load (`rover1` diff-drive,
  3 sensors, mapping, `gz_bridge`) generated with real `graph2ros` + `dot` —
  **0 GPU quota**.
- **One clickable example set** grouped as Allowed / Edit / Conceptual Q&A /
  Unsafe, with no duplicate static list.
- **Sequential state integrity** in isolated `gr.State`: valid `build_robot` →
  follow-up `patch_robot` → another `patch_robot` works without resetting.
  A live-policy rejection or `SECURITY_OVERRIDE` refusal leaves the previous
  valid `current_robot_spec`, `current_dot_path`, and `current_manifest_path`
  intact, so the next valid edit succeeds.
- **Live SQLite policy mutator** per session (`enforce_strict_mode`,
  `required_cmd_vel_type`, `forbid_dual_tf_authority`, `allow_gz_bridge`,
  `default_ros_distro`) with **0 weights retrained**.
- **Unique turn outputs** (`ui_turns/turn_<uuid>` SVG/ZIP/artifacts) and
  per-session isolated policy DB copies for concurrent visitors.
- **Exact diagnostics:** `graph2ros validate --strict` verdict, policy
  violations, and `ReconcilePlan` (`graph2ros diff` JSON) are surfaced verbatim.

## Environment notes

- `packages.txt` installs the Graphviz `dot` CLI; no ROS 2 packages are needed.
- This Space vendors the tiny `graph2ros` runtime with the Graphviz 2.42
  layout-sentinel fix (`dot_loader.py`) so older Debian bookworm `dot` works.
- ZeroGPU requires `python_version` `3.12.12` / `3.10.13`; `3.12` satisfies
  `graph2ros`'s `>=3.11` requirement.
- `gradio`, `spaces`, and `huggingface_hub` are platform-managed on Spaces and
  intentionally omitted from `requirements.txt`; `torch` is left unpinned.
