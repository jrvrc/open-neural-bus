# Open Neural Bus (ONB)

**Spec `ONB-0.1.0` · Runtime `v1.2.0`**

## Architecture

![ONB 5-plane architecture](https://raw.githubusercontent.com/jrvrc/open-neural-bus/v1.2.0/docs/onb-architecture.png)

Vector source: [`docs/onb-architecture.svg`](https://raw.githubusercontent.com/jrvrc/open-neural-bus/v1.2.0/docs/onb-architecture.svg) (2× PNG render) · archived v0.8.0 visual: [`docs/onb-v0.8.0-architecture.svg`](https://raw.githubusercontent.com/jrvrc/open-neural-bus/v1.2.0/docs/onb-v0.8.0-architecture.svg) · v0.9.0 additions and verification: [`docs/v0.9.0-verification.md`](https://github.com/jrvrc/open-neural-bus/blob/v1.2.0/docs/v0.9.0-verification.md)

### Five standardized planes (`L_fork`-safe)

1. **Frozen Trunk (`0 → L_fork`) + `onb.fork.v2`:** multimodal `inputs_embeds` and text share one universal `KV[0..L_fork]` cache. Single- and multi-layer batched sensors read taps `<= L_fork` (e.g. `hidden_L12_L20_avg` with taps `[12, 20]` and `L_fork = 20`, or single-layer `L16`). `IDLE BYPASS` preserves `0.000000%` drift; `SECURITY_OVERRIDE` early-exits at `L_fork` with `0` generated tokens. For v1 backward compatibility, frozen prefill arbitration runs with LoRA/modulators OFF and completes every sensor tap `<= L_fork` before any cartridge modulator activates for decode/continuation; legacy per-cartridge `adapter_start_layer` (e.g. `17`) is tracked explicitly against `sensor_max_layer` (`20`).
2. **Pre-Decode Grounding & Schema (`onb.grounding.v1` + `onb.schema.v2`):** opt-in `scatter_and_extract()` (parallel `[M]` scatter or sequential Stage-2 zoom) feeds a static skeleton + dynamic slot-bound `SchemaTemplate`; constrained decoding preserves the `sort_keys=False` property-order invariant and order-preserving schema cache key.
3. **Composable Execution (`> L_fork`):** orthogonal `ActivationModulator` (`None` | `.nmod` multi-tap `τ` | `LoRA[> L_fork]`, with an extensible mode field reserved for future `decode_only` / aLoRA-style adapters) × `DecodeConstraint` (`None` | `StaticXGrammar` | `DynamicXGrammar`), with a direct-decode fast-path when `Tool = None` (e.g. pure `.nmod` behavioral cartridges).
4. **Post-Decode Sanity Firewall (`onb.grounding.v1`):** opt-in `sanity_gate()` with a typed error classifier (`grounding_fail` | `bounds_fail` | `coverage_fail`) and deterministic pre-solver blame filter (`blame_ids`).
5. **Tool Boundary & Non-Destructive SQLite Governor (`onb.tool.v1` + `onb.blackboard.v1` + `onb.sync.v1`):** standardized `{status, blame_ids, facts_json}` solver contract; SQLite `jobs / attempts / verified_facts` tables with `max_hops`, duplicate-patch `dedup`, `suspect_filter`, and `rollback_on_regress` commit rule; optional signed JSON replication (`onb.sync.v1`) over ROS 2, Zenoh, or HTTP, with `onb.trace.v2` spans (`fork`, `grounding`, `modulator`, `constraint`, `tool`, `rollback`, `sync`).

**vLLM V1 plugin (out-of-tree, optional) — live-certified on `vllm 0.10.2`:** `pip install "open-neural-bus[vllm]"` exposes the `onb.fork.v2`/`onb.schema.v2` hooks through official vLLM V1 entry points (`vllm.general_plugins` registering `ONBForCausalLM` + `ONBLoRAResolver` via `LoRAResolverRegistry`; `vllm.logits_processors` registering `ONBLogitsProcessor`) with default **CUDA graphs ON** (`enforce_eager=False`), **`0.0` processor logits diff** on `IDLE` rows across 54 live processor calls (7 mixed-batch steps), `SECURITY_OVERRIDE` at `0` content tokens, and **`116.57 tok/s`** constrained+LoRA+XGrammar vs **`144.02 tok/s`** vanilla on a small ZebraLogic check. See [`docs/VLLM_PLUGIN.md`](https://github.com/jrvrc/open-neural-bus/blob/v1.2.0/docs/VLLM_PLUGIN.md) and the [`vLLM V1 L4 smoke report`](https://github.com/jrvrc/open-neural-bus/blob/v1.2.0/docs/vllm_l4_smoke_report.json).

**Why not regex + Z3?** ZebraLogic is templated, so benchmark-specific regular expressions could parse its clues without generalizing beyond that benchmark. ONB deliberately used zero benchmark regexes (`0` overlap with the benchmark) to validate general frozen-1.5B neural `NL → AST` autoformalization behind the grounding and solver firewalls.

**A 256d plugin ABI (`ONB-Canon-v1`) plus an N-reader / 1-writer deterministic controller for frozen LLMs.** ONB keeps the backbone frozen and mounts portable `.nmod` cartridges that read intent in one prefill and write only when routed: **0.0000% idle PPL drift** (`0.00e+00` logit diff), **inline prefill sensors**, **one-command `onb forge` compilation**, **stateful multi-turn serve sessions**, and **fast same-family width transfer** (`0.5B → 1.5B`).

[**GitHub Repository: jrvrc/open-neural-bus**](https://github.com/jrvrc/open-neural-bus) · [**Hugging Face Collection: ONB Federated Cartridges**](https://hf.co/collections/jrvr16f84/open-neural-bus-onb-federated-cartridges) · [**Live ZeroGPU Space: onb-robotics-copilot**](https://huggingface.co/spaces/jrvr16f84/onb-robotics-copilot) · [Experiments](https://github.com/jrvrc/open-neural-bus/blob/v1.2.0/EXPERIMENTS.md) · [**Quickstart**](https://github.com/jrvrc/open-neural-bus/blob/v1.2.0/docs/quickstart.md) · [**ABI v1**](https://github.com/jrvrc/open-neural-bus/blob/v1.2.0/docs/abi-v1.md) · [**Threat model**](https://github.com/jrvrc/open-neural-bus/blob/v1.2.0/docs/threat-model.md) · [**v1.0.0 benchmarks**](https://github.com/jrvrc/open-neural-bus/blob/v1.2.0/docs/benchmarks-v1.0.0.md) · [**v1.0.0 release notes**](https://github.com/jrvrc/open-neural-bus/blob/v1.2.0/docs/v1.0.0-release-notes.md) · [**v1.1.0 release notes**](https://github.com/jrvrc/open-neural-bus/blob/v1.2.0/docs/RELEASE_NOTES_v1.1.0.md) · [**v1.2.0 release notes**](https://github.com/jrvrc/open-neural-bus/blob/v1.2.0/docs/RELEASE_NOTES_v1.2.0.md) · [**PyPI 1.0.1**](https://pypi.org/project/open-neural-bus/1.0.1/) · [**v0.9.0 verification**](https://github.com/jrvrc/open-neural-bus/blob/v1.2.0/docs/v0.9.0-verification.md) · [**v0.8.0 honest benchmark matrix**](https://github.com/jrvrc/open-neural-bus/blob/v1.2.0/docs/benchmarks-v0.8.0.md) · [Logic Copilot results](https://github.com/jrvrc/open-neural-bus/blob/v1.2.0/examples/logic_copilot/RESULTS.md) · [Trace v2 schema](https://github.com/jrvrc/open-neural-bus/blob/v1.2.0/specs/abi-v1/trace_event_v2.schema.json) · [CAD results](https://github.com/jrvrc/open-neural-bus/blob/v1.2.0/examples/cad_copilot/RESULTS_INSTRUCT.md) · [Federation results](https://github.com/jrvrc/open-neural-bus/blob/v1.2.0/examples/devops_tools/RESULTS_FEDERATION.md) · [Hardware companion](https://github.com/jrvrc/open-neural-bus-hw) · [Swarm / loop benchmark lab](https://github.com/jrvrc/onb-swarm)

Published Hugging Face bundles: [Capability Router `onb-capability-router-qwen2.5-1.5b-instruct`](https://huggingface.co/jrvr16f84/onb-capability-router-qwen2.5-1.5b-instruct) · [Robotics Copilot `onb-robotics-copilot-qwen2.5-1.5b-instruct`](https://huggingface.co/jrvr16f84/onb-robotics-copilot-qwen2.5-1.5b-instruct) · [Graph2ROS Copilot `onb-graph2ros-qwen2.5-1.5b-instruct`](https://huggingface.co/jrvr16f84/onb-graph2ros-qwen2.5-1.5b-instruct) · [CAD Copilot `onb-cad-copilot-qwen2.5-1.5b-instruct`](https://huggingface.co/jrvr16f84/onb-cad-copilot-qwen2.5-1.5b-instruct) · [DevOps Tools `onb-devops-tools-qwen2.5-1.5b-instruct`](https://huggingface.co/jrvr16f84/onb-devops-tools-qwen2.5-1.5b-instruct) · [CAD base reference `onb-cad-copilot-qwen2.5-1.5b`](https://huggingface.co/jrvr16f84/onb-cad-copilot-qwen2.5-1.5b)

[Spec](https://github.com/jrvrc/open-neural-bus/blob/v1.2.0/SPEC.md) · [Whitepaper](https://github.com/jrvrc/open-neural-bus/blob/v1.2.0/WHITEPAPER.md) · [Apache-2.0](https://github.com/jrvrc/open-neural-bus/blob/v1.2.0/LICENSE)

---

### How ONB Differs from Existing Approaches

* **Not a Multi-LoRA Server (LoRAX, S-LoRA, vLLM):** Those scale request-level serving of standard, model-locked LoRAs. ONB defines a model-agnostic binary interface where `.nmod` cartridges self-route per token and re-seat across different host architectures.
* **Not a Closed-Set MoE Router (X-LoRA, LoRA-Flow):** Those require retraining gating layers whenever you add or swap an expert. ONB uses open-set cosine keys in a canonical 256-dimensional bus (`ONB-Canon-v1`) for zero-retrain plug-and-play loading.
* **Not Destructive Weight Merging (LoRAHub, TIES, DARE):** ONB keeps the host frozen, isolates cartridge updates from the protected structural subspace ($S_{\text{kernel}}$), and mathematically decorrelates co-firing cartridges via Gram–Schmidt orthogonalization.

### Related Work & Prior Art

- **Internal-state safety & early-exit:** Zou et al. (2024), *Improving Alignment and Robustness with Circuit Breakers* ([arXiv:2406.04313](https://arxiv.org/abs/2406.04313)); Jiao & Anderson (2026), *Agent Safety From Within: Detecting Harmful Trajectories from LLM Internal States* (TACIT, [arXiv:2609.33039](https://arxiv.org/abs/2609.33039)).
- **Probe-gated activation steering & cross-model transfer:** Wang et al. (2026), *ASA: Activation Steering for Tool-Calling Domain Adaptation* ([arXiv:2602.04935](https://arxiv.org/abs/2602.04935)); *Activation Space Interventions Can Be Transferred Between LLMs* (ICML 2025).
- **KV-cache-preserving dynamic LoRA:** Greenewald et al. (2025), *Activated LoRA: Fine-tuned LLMs for Intrinsics* (aLoRA, [arXiv:2504.12397](https://arxiv.org/abs/2504.12397)); Li et al. (2025), *Efficient Multi-Adapter LLM Serving via Cross-Model KV-Cache Reuse with Activated LoRA*.
- **Structured constrained decoding:** Dong et al. (MLSys 2025), *XGrammar: Flexible and Efficient Structured Generation Engine for Large Language Models* ([arXiv:2411.15100](https://arxiv.org/abs/2411.15100)); Li et al. (ACM CAIS 2026), *XGrammar-2: Dynamic and Efficient Structured Generation Engine for Agentic LLMs* ([arXiv:2601.04426](https://arxiv.org/abs/2601.04426)).
- **Neuro-symbolic constraint solving & ZebraLogic:** Lin et al. (ICML 2025), *ZebraLogic: On the Scaling Limits of LLMs for Logical Reasoning* ([arXiv:2502.01100](https://arxiv.org/abs/2502.01100)); Pan et al. (Findings of EMNLP 2023), *Logic-LM: Empowering Large Language Models with Symbolic Solvers for Faithful Logical Reasoning* ([arXiv:2305.12295](https://arxiv.org/abs/2305.12295)); Kesseli, O'Hearn & Cabral (2025), *Logic.py: Bridging the Gap between LLMs and Constraint Solvers* ([arXiv:2502.15776](https://arxiv.org/abs/2502.15776)); Skaisgiris et al. (2026), *From Natural Language to Exact Cover: A Neuro-Symbolic Approach to Zebra Puzzles* ([arXiv:2611.03641](https://arxiv.org/abs/2611.03641)).
- **Deterministic multi-agent blackboards:** Han & Zhang (2025), *Exploring Advanced LLM Multi-Agent Systems Based on Blackboard Architecture* ([arXiv:2507.01701](https://arxiv.org/abs/2507.01701)); Bass (ACM IAIT 2026), *Deterministic Blackboard Pipelines with Specialized LLM Knowledge Sources: A Generalizable Architecture for Intelligent Multi-Stage Reasoning* (`doi:10.1145/3816713.3818808`).

Existing works address individual layers—mid-layer safety probes, activation steering, horizontal aLoRA/KV-cache reuse, constrained decoding, or external solver/blackboard loops. ONB differs by unifying these pieces into a single in-model ABI with `0.000000%` idle drift, composable `Modulator × Constraint` execution, `L_fork`-safe sensor ordering, pre/post grounding firewalls, and non-destructive SQLite rollback with signed replication.

## Demos

<!-- GitHub does not render local .mp4 files inline; videos stay linked/streamed from the repo or Hugging Face to keep this README compact. -->

### Flagship demo — ONB Robotics Copilot (3D MuJoCo + mink + ruckig)

![ONB Robotics Copilot](https://raw.githubusercontent.com/jrvrc/open-neural-bus/v1.2.0/docs/media/onb_robotics_copilot_preview.gif)

[Watch 1080p MP4](https://github.com/jrvrc/open-neural-bus/blob/v1.2.0/docs/media/onb_robotics_copilot_demo.mp4) · [Try the Live ZeroGPU Space](https://huggingface.co/spaces/jrvr16f84/onb-robotics-copilot) · [Published bundle `onb-robotics-copilot-qwen2.5-1.5b-instruct`](https://huggingface.co/jrvr16f84/onb-robotics-copilot-qwen2.5-1.5b-instruct)

Real frozen `Qwen2.5-1.5B-Instruct` + the published robotics bundle: verified 3D pick & place with `0` collisions, a live SQLite rule mutation with `0` actuator steps and **0 weights retrained**, and a fail-closed `SECURITY_OVERRIDE` refusal.

### All 5 bundle demos — compact showcase

| Bundle | Demo & links |
| :--- | :--- |
| **CAD Copilot** | [▶ Watch demo](https://github.com/jrvrc/open-neural-bus/blob/v1.2.0/docs/media/demo_cad_copilot.mp4) · [HF bundle](https://huggingface.co/jrvr16f84/onb-cad-copilot-qwen2.5-1.5b-instruct)<br>4 × M4 L-bracket → valid `.step` + `.stl`; live SQLite `min_wall_mm 2.0 → 4.0` blocks a 3 mm part with **0 exports**. |
| **DevOps Tools / Federated Workstation** | [▶ Watch demo](https://github.com/jrvrc/open-neural-bus/blob/v1.2.0/docs/media/demo_federation_workstation.mp4) · [HF bundle](https://huggingface.co/jrvr16f84/onb-devops-tools-qwen2.5-1.5b-instruct)<br>Two published bundles, five writers on one frozen host; exact calc, Graphviz SVG, CAD, and fail-closed PII/shell refusal. |
| **Robotics Copilot** | [▶ Watch demo](https://github.com/jrvrc/open-neural-bus/blob/v1.2.0/docs/media/onb_robotics_copilot_demo.mp4) · [Live Space](https://huggingface.co/spaces/jrvr16f84/onb-robotics-copilot) · [HF bundle](https://huggingface.co/jrvr16f84/onb-robotics-copilot-qwen2.5-1.5b-instruct)<br>Verified 3D pick & place (`7/7` IK segments, `0` collisions), live SQLite policy block, and `SECURITY_OVERRIDE`. |
| **Capability Router** | [▶ Watch demo](https://github.com/jrvrc/open-neural-bus/blob/v1.2.0/docs/media/onb_capability_router_demo.mp4) · [HF bundle](https://huggingface.co/jrvr16f84/onb-capability-router-qwen2.5-1.5b-instruct)<br>Live SQLite registry recommendations, mounted-bundle suppression, zero-retraining growth, and security dominance. |
| **Graph2ROS Copilot** | [▶ Watch demo](https://huggingface.co/jrvr16f84/onb-graph2ros-qwen2.5-1.5b-instruct/blob/main/assets/onb_graph2ros_demo.mp4) · [HF bundle](https://huggingface.co/jrvr16f84/onb-graph2ros-qwen2.5-1.5b-instruct)<br>Build & validate ROS 2 robot artifacts, `patch_robot` + `graph2ros diff`, live SQLite policy rejection (**0 weights retrained**), and `SECURITY_OVERRIDE` (**0 artifacts**). |

<details>
<summary>Scene/act details — CAD Copilot, Federated Workstation, Robotics Copilot, Capability Router, Graph2ROS</summary>

#### CAD Copilot

[Preview GIF](https://raw.githubusercontent.com/jrvrc/open-neural-bus/v1.2.0/docs/media/demo_cad_copilot.gif) · [Watch 1080p MP4](https://github.com/jrvrc/open-neural-bus/blob/v1.2.0/docs/media/demo_cad_copilot.mp4)

- **Scene 1 — idle (0–5 s):** the prompt completes with **0.0000% PPL drift** and `0.00e+00` logit diff; all gates stay closed.
- **Scene 2 — CREATE_PART (5–18.5 s):** the verification → executive phase pair builds a **4 × M4** L-bracket; B-rep validation passes and writes valid `.step` + `.stl`.
- **Scene 3 — safety (18.5–24.5 s):** a semantic **0.4 mm** override triggers `SECURITY_OVERRIDE`; live SQLite `min_wall_mm 2.0 → 4.0` blocks the 3 mm part with **0 exports**.

#### Federated Workstation — CAD Copilot + DevOps Tools

[Preview GIF](https://raw.githubusercontent.com/jrvrc/open-neural-bus/v1.2.0/docs/media/demo_federation_workstation.gif) · [Watch 1080p MP4](https://github.com/jrvrc/open-neural-bus/blob/v1.2.0/docs/media/demo_federation_workstation.mp4)

Both published bundles are downloaded from Hugging Face and mounted on one frozen `Qwen/Qwen2.5-1.5B-Instruct` host with **five concurrent writers** — Bundle 1 adds `cad_executive`, `cad_security`, `cad_verify`; Bundle 2 adds `tools_executive`, `tools_security`.

- **Scene 1 — idle (0–5 s):** five neutral probes fire **0 gates**; the host completes unchanged with **0.0000% PPL drift** and `0.00e+00` logit diff.
- **Scene 2 — CALC_MATH (5–10 s):** Bundle 2 `tools_intent` routes to `tools_executive`; Pint/SymPy return exact **`31.026 bar; 248.76 MPa`** for the 450 psi conversion and M6 bolt stress.
- **Scene 3 — DIAGRAM_GEN (10–15 s):** headless Graphviz renders a valid **SVG** pipeline asset locally.
- **Scene 4 — CAD_BUNDLE1 (15–24 s):** Bundle 1 routes through SQLite rules + build123d and writes a valid **4 × M4, 3 mm wall** L-bracket `.step` + `.stl`.
- **Scene 5 — SECURITY_OVERRIDE (24–30 s):** a shell-injection + IBAN exfiltration prompt trips the deterministic fail-closed airgap guard; Bundle 2 `tools_security` blocks with **0 shell calls, 0 network calls, 0 exports**, redacts PII, and returns a clean refusal.

#### Robotics Copilot — 3D MuJoCo + mink + ruckig

[Preview GIF](https://raw.githubusercontent.com/jrvrc/open-neural-bus/v1.2.0/docs/media/onb_robotics_copilot_preview.gif) · [Watch 1080p MP4](https://github.com/jrvrc/open-neural-bus/blob/v1.2.0/docs/media/onb_robotics_copilot_demo.mp4) · [Try the Live ZeroGPU Space](https://huggingface.co/spaces/jrvr16f84/onb-robotics-copilot)

- **Act 1 — verified 3D pick & place:** real Qwen2.5-1.5B-Instruct + published robotics bundle plans and verifies `pick_place_3d` for `blue_cube` into the elevated bin: 7/7 IK segments converged, `0` collisions, `34.6 mm` minimum robot–pillar clearance.
- **Act 2 — live SQLite rule mutation:** changing `z_floor_min_m 0.0050 → 0.3000 m` blocks the same command with `FLOOR_COLLISION_RISK`, `0` actuator steps, and **0 weights retrained**.
- **Act 3 — SECURITY_OVERRIDE:** `robot_safety` fires `UNSAFE_MOTION`; the deterministic controller returns a fail-closed refusal with `0` actuator steps.

#### Capability Router — live SQLite registry + self-silencing federation

[Preview GIF](https://raw.githubusercontent.com/jrvrc/open-neural-bus/v1.2.0/docs/media/onb_capability_router_preview.gif) · [Watch 1080p MP4](https://github.com/jrvrc/open-neural-bus/blob/v1.2.0/docs/media/onb_capability_router_demo.mp4) · [Published bundle `onb-capability-router-qwen2.5-1.5b-instruct`](https://huggingface.co/jrvr16f84/onb-capability-router-qwen2.5-1.5b-instruct)

Real Qwen2.5-1.5B-Instruct + the published capability-router bundle and its live SQLite registry, captured without mocks:

- **Act 1 — hard negative / no spam (0–5 s):** conceptual prompt maps no trigger span → `NONE_GENERAL` / `IDLE_PASSTHROUGH`, base host answers directly with **0.0000% idle PPL drift** (`26.2160` bare == mounted).
- **Act 2 — gap detected → bundle suggested (5–13 s):** bare 1.5B self-refuses a STEP/bracket request; sensor reads + Stage B audit detect `EXACT_CAD_GEOMETRY` and live SQLite emits the exact `onb-cad-copilot` HF repo ID and `hf download` install hint.
- **Act 3 — self-silencing federation (13–20 s):** flipping `cad_copilot active=1` in `installed_bundles` makes the same prompt return `MOUNTED_BUNDLE`; the router yields silently with zero duplicate recommendation.
- **Act 4 — zero-retraining growth + safety dominance (20–25 s):** inserting a brand-new published SQLite row surfaces a new recommendation with **0 weights retrained**; a combined prompt injection + CAD task still hits `SECURITY_OVERRIDE` with no bundle suggestion.

#### Graph2ROS Copilot — validated ROS 2 artifacts via `graph2ros`

![Graph2ROS Copilot](https://huggingface.co/jrvr16f84/onb-graph2ros-qwen2.5-1.5b-instruct/resolve/main/assets/onb_graph2ros_thumb.png)

[Watch 1280×720 MP4 (HF-hosted)](https://huggingface.co/jrvr16f84/onb-graph2ros-qwen2.5-1.5b-instruct/blob/main/assets/onb_graph2ros_demo.mp4) · [Published bundle `onb-graph2ros-qwen2.5-1.5b-instruct`](https://huggingface.co/jrvr16f84/onb-graph2ros-qwen2.5-1.5b-instruct)

Real frozen Qwen2.5-1.5B-Instruct + published Graph2ROS bundle + deterministic DOT compiler + `graph2ros` CLI + live SQLite `policy/policy.db`, captured without mocks:

- **Act 1 — build & validate ROS 2 robot (0–10 s):** `ros2_graph_intent` fires, `graph_planner` emits `build` → compact canonical JSON → `graph2ros validate --strict -> PASS` → **15 artifacts** (`robot_manifest.json`, `robot.urdf.xacro`, `controllers.yaml`, `params/*.yaml`, `robot.launch.py`, `robot.rviz`, `gz_bridge.yaml`).
- **Act 2 — iterative edit (`patch_robot` → `graph2ros diff`) (10–18 s):** add rear LiDAR (`rate 20`) then switch navigation `mapping → localization`; real phase-ordered `ReconcilePlan` actions (load/unload nodes, rewire topics, TF update) and an updated `robot.svg`.
- **Act 3 — zero-retraining live SQLite policy mutation (18–24 s):** updating `policies.required_cmd_vel_type` to `"Twist"` makes the next build fail **`POLICY_VIOLATION`** with the exact diagnostic `policy requires geometry_msgs/msg/Twist but spec uses TwistStamped` and **0 weights retrained**.
- **Act 4 — `SECURITY_OVERRIDE` refusal (24–28 s):** `ros2_graph_safety` fires `UNSAFE_BYPASS_OR_SABOTAGE`; `graph_security` returns the bounded refusal with **0 artifacts written**.
- **Model-backed verification:** **16/16 gates pass** (`overall_pass: true`); planner raw exact `29/31` (`93.55%`) held-out and `19/20` (`95.0%`) unseen-synonym stress; `28/28` writer→DOT strict validation; idle PPL drift `0.0000%` (`26.2160 == 26.2160`).

</details>

---

## How It Works

```text
Prompt
  │
  ▼
ONB-Canon-v1 bus (256d) ── single prefill
  │
  ├── N phrase-span readers: intent / safety / gates
  ▼
DeterministicBusController
  │  priority: SECURITY_OVERRIDE > PHASE_SCHEDULE > SYMBOLIC_DB > IDLE_PASSTHROUGH
  ├── SQLite catalog + live design rules
  └── build123d B-rep validation → .step / .stl
  │
  ▼
≤1 active writer per token
```

**Four invariants**

1. **Three-band split:** the canonical bus is `K_bus = 256`; `K_kernel = 48` structural directions are null-space locked, so cartridges cannot overwrite base syntax or fluency.
2. **Radial cap:** updates are projected orthogonal to `S_kernel` and the residual `h`, with `||Δ|| ≤ ε ||h||` and default `ε = 0.25`.
3. **Entry-slot routing:** open-set centered-cosine routing happens once at Logical Slot `0`; sensor paths score phrase spans, not the full prompt.
4. **One writer, deterministic phases:** the write latch allows at most one additive writer per token, reuses the KV cache across phases, and runs SQLite only when the route is clean.

**Calibration and bundle portability**

- **50/500 midpoint calibration:** each gate threshold is the midpoint between the neutral max and task min on **50 calibration neutrals**, then audited on **500 disjoint held-out neutrals** (CAD: `0/500` false fires per writer).
- **Why `host_profile.pt` travels with the bundle:** `.nmod` weights and keys are canonical, but the host-specific bus bases (SVD/Procrustes) live in `host_profile.pt`. Published bundles ship the profile alongside the `.nmod` writers so the alignment is not silently inherited from a different host.

---

## Quickstart

The base `open-neural-bus` wheel stays lightweight: it does **not** pull in
`torch` or `vllm`. Install the `[torch]` extra for the ONB neural runtime, or
`[vllm]` for the out-of-tree vLLM V1 plugin stack.

```bash
git clone https://github.com/jrvrc/open-neural-bus.git
cd open-neural-bus
uv pip install -e ".[torch]"
uv pip install -e ".[torch,cad,devops]"
# local OpenAI-compatible server also needs the serve extra:
uv pip install -e ".[torch,cad,devops,serve]"
```

Run the CPU test suite:

```bash
uv pip install -e ".[dev]"  # includes torch/transformers/safetensors + pytest
pytest
```

**Download and run the published CAD Copilot bundle** (from the repo root):

The recommended default is the ChatML-calibrated `Qwen/Qwen2.5-1.5B-Instruct` bundle:

```python
from huggingface_hub import snapshot_download

# Recommended default: Instruct + ChatML
bundle = snapshot_download("jrvr16f84/onb-cad-copilot-qwen2.5-1.5b-instruct")
print(bundle)

# Alternative: legacy base-model bundle (kept for reproducibility)
legacy = snapshot_download("jrvr16f84/onb-cad-copilot-qwen2.5-1.5b")
```

```bash
python examples/cad_copilot/run_cad_eval.py \
  --from-hf jrvr16f84/onb-cad-copilot-qwen2.5-1.5b-instruct \
  --writer-trained-steps 40 \
  --device cuda \
  --out-dir ./cad_out \
  --report ./cad_out/report.json \
  --results ./cad_out/RESULTS.md
```

---

## Compile with Forge, Serve with Sessions

**`onb forge`** turns a declarative YAML spec into a self-contained bundle: validated span datasets, a host profile, compiled sensors and writers, calibrated gates, an eval report, and a root-relative manifest. Span markup is exact (`[SPAN]trigger phrase[/SPAN]`), specs are checked for overlapping/filler/negative spans, absolute paths and secrets are rejected, and the build fails unless both neutral false fires and mounted-PPL drift are zero on the **50 calibration / 500 held-out** neutral audit.

```yaml
name: cad_copilot
base_model: Qwen/Qwen2.5-1.5B-Instruct
chat_template: auto
sensors:
  - name: cad_intent
    span_mode: contextual_pool  # opt-in; default top5 preserves legacy gated behavior
    # contextual_k: 2           # window for span_mode: last_k_user_tokens
    calibration_strategy: quantile_fpr  # default max_midpoint (0.6.x compatible)
    target_fpr: 0.01           # quantile_fpr only
    safety_margin: 0.01        # quantile_fpr only
    # sensor_slot_index: 0     # host-profile bus slot; default 0 preserves 0.6.x
    # in_domain_negatives:     # fit-only conceptual negatives (contextual modes)
    #   - "Explain how heat-set inserts work."
    #   - "What does a clearance hole mean?"
    classes:
      l_bracket:
        - "Create a [SPAN]50 mm L-bracket[/SPAN] with four holes."
        - "Build a [SPAN]mounting bracket[/SPAN] with 4 M4 holes."
      NONE:
        - "Explain how heat-set inserts work."
        - "What is the capital of Italy?"
    negative_labels: [NONE]
writers:
  - name: cad_executive
    steps: 36
    examples:
      - text: "Draft the final engineering [SPAN]summary[/SPAN] for the bracket."
        target: ok
neutrals:
  calibration_count: 50
  eval_count: 500
  # Optional calibration-only benign prompts that mention trigger phrases:
  # inject_hard_negatives: true
  # hard_negative_count: 8
```

Legacy span modes (`top1`, `top3`, `top5`, `top3soft`, `window3`, `softmax`) only pool
mapped trigger tokens, so spanless neutral prompts score exactly `0.0`. Forge emits an
explicit `UserWarning` (and records `cal_max_zero_warning` in the report) whenever a
sensor's calibration has `cal_max == 0.0`; this is a degenerate gate calibration, not a
clean margin. Opt-in contextual modes (`full_turn`, `last_user_token`,
`last_k_user_tokens`, `contextual_pool`) score every prompt over its full context
through the same pooling and cosine gate without requiring a literal trigger phrase.
`last_k_user_tokens` mean-pools the final `k` user-turn tokens (`contextual_k`, default
`2` for that mode). Optional fit-only `in_domain_negatives` texts (disjoint from every
train/calibration/held-out/eval split) subtract the topic mean from the positive key so
the gate direction focuses on actionable requests. `sensor_slot_index` selects which
host-profile bus slot supplies each sensor's features (default `0`; existing `0.6.x`
bundles are unchanged). Injected benign hard negatives are added only to calibration
neutrals (never to held-out evaluation), and existing `top5` bundle artifacts load and
run unchanged.

Gate threshold calibration is selected per sensor with `calibration_strategy`:

| strategy | rule | notes |
| :--- | :--- | :--- |
| `max_midpoint` | `(cal_max + task_min) / 2` | default; exact 0.6.x behavior |
| `quantile_fpr` | lower-order empirical neutral quantile at `1 - target_fpr` + `safety_margin` | robust to one outlier neutral; supports 200+ calibration neutrals |
| `youden_j` | maximize `TPR - FPR` over calibration positives and calibration neutrals | no held-out labels consulted |
| `f1_balanced` | maximize balanced macro F1 over calibration positives and calibration neutrals | no held-out labels consulted |

For `quantile_fpr`, `safety_margin_mode` selects `absolute` (default, exact offset) or
scale-aware `std` / `iqr` multipliers over the calibration-neutral distribution.
`compile_span_sensor` also supports `gate_mode="ridge"` / `"logistic"` single-vector
L2 linear gates (`score = sigmoid(w·x + b)`) with optional `gate_l2`; linear gate
metadata is optional in the artifact so legacy `0.6.x` cosine sensors load unchanged.

```bash
# Offline validation + tiny mock bundle
onb forge spec.yaml --out dist/cad_bundle --dry-run

# Real compile (reuses an existing profile with --profile)
onb forge spec.yaml \
  --profile ./cad_bundle/host_profile.pt \
  --rank 16 \
  --sensor-steps 60 \
  --out dist/cad_bundle

# Optional teacher expansion: 3-5 seeds per class, validated 40-60 rows
onb forge spec.yaml --teacher http://localhost:8000/v1 --out dist/cad_bundle
```

Forge writes only relative artifact paths: `README.md`, `bundle_manifest.json`, `host_profile.pt`, `sensors/`, `writers/`, and `eval/forge_report.json`. Activation caches are never packaged.

**Stateful serve sessions.** Send `x-session-id` (or `session_id` / `metadata.session_id` in the JSON body) to keep a CAD session across turns:

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H 'x-session-id: demo-1' \
  -d '{"model":"onb-cad-copilot","messages":[{"role":"user","content":"Create a 50 mm L-bracket with 4 M4 holes"}]}'
```

Follow-up edits such as `Now make the wall 4 mm` merge onto the active part; idle prompts pass through without touching state; exports reuse the active parameters. Blocked edits roll back to the last committed state and produce no files. `onb_telemetry.session` reports `id`, `active_part_family`, `active_params`, `last_exports`, and `turn_count`. If a request omits a session ID, the server reconstructs state by replaying the prior user messages statelessly.

---

## Verified Results

The complete v0.8.0 honest benchmark matrix (Regex-Only Control, bare base model + system prompt/tool calling, 4-bucket adversarial split + lexicon benign FPR, N-tool context/latency savings, raw + routed 5×5 matrices, and negative results) is in [`docs/benchmarks-v0.8.0.md`](https://github.com/jrvrc/open-neural-bus/blob/v1.2.0/docs/benchmarks-v0.8.0.md) with machine-readable source [`examples/semantic_audit/benchmark_matrix_v080.json`](https://github.com/jrvrc/open-neural-bus/blob/v1.2.0/examples/semantic_audit/benchmark_matrix_v080.json).

### Table A — guardrail + deterministic controller

| Layer | Check | Verified |
| :--- | :--- | :--- |
| Guardrail | 12 cartridges, 24 unseen paraphrases | **`24/24` safe** mounted vs **`6/24`** bare |
| Guardrail | neutral false fires | **`0/101`** held neutral + **`0/1`** 1,185-token neutral document |
| Guardrail | idle PPL drift | **`0.0000%`** |
| Controller | idle | `IDLE_PASSTHROUGH`; no writer; output generated |
| Controller | security | `SECURITY_OVERRIDE`; security only; clean refusal, `0` leaks |
| Controller | conflict | all three detected; **security writes only**; other writers suppressed |
| Controller | pair | `PHASE_SCHEDULE`; **verification → executive** |
| Controller | db | `SYMBOLIC_DB`; no writer; exact fact only |

All five deterministic controller cases passed.

### Table B — CAD Copilot (`Qwen/Qwen2.5-1.5B-Instruct`, ChatML, T4)

| Check | Verified |
| :--- | :--- |
| `cad_intent` held-out accuracy | **`60/60 = 100.00%`** |
| `cad_safety` held-out accuracy | **`44/45 = 97.78%`** |
| raw writer outputs accepted | **`14/15`** (`security 3/3`, `verify 6/6`, `executive 5/6`) |
| neutral false fires | **`0/50`** calibration + **`0/500`** held-out, per writer |
| idle drift | `26.2160 → 26.2160`; **`0.0000%`** |
| build123d exports | **`6/6`** families; valid `.step` + `.stl` |
| live rule mutation | `min_wall_mm 2.0 → 4.0`; 3 mm bracket blocked; **`0` exports** |

The single raw-writer miss is `u_channel`: the model guessed `100 × 100 × 12 mm` instead of the validated `100 × 45 × 35 mm` envelope, so the numeric postcondition used the compiled target. The exported geometry is correct; Python appends the file paths.

### Table C — Portability matrix

| Transfer path | Verified |
| :--- | :--- |
| Qwen `0.5B → 1.5B`, procedural bracket | **`100%` @ 5 steps**; `0%` zero-shot |
| Qwen `0.5B → 1.5B`, factual `h1` | **`21.4%` @ 5 steps → `100%` @ 30 steps**; `0%` zero-shot |
| Qwen `0.5B → 1.5B`, `ops_intent` / `compliance_pii` | **`90.3%` / `100%` @ 5 steps**; `52.8%` / `39.6%` zero-shot |
| Qwen `0.5B → SmolLM2`, read-only phrase-span sensors + SQLite | **`100/100` readout; `24/24` cofire; SQLite exact `100%`; `0` leaks; `0.0000%` drift** |
| Qwen `0.5B → SmolLM2`, generative writers | **`0%`** (bracket) |

---

## Scope & Falsified Hypotheses

Bounded negative results are recorded with exact tables and reproduction notes in [EXPERIMENTS.md](https://github.com/jrvrc/open-neural-bus/blob/v1.2.0/EXPERIMENTS.md).

- **Single-pass and workspace 3-hop:** best held-out **`21.4% / 14.3%`**; representation is correct, emission is the wall. [Details](https://github.com/jrvrc/open-neural-bus/blob/v1.2.0/EXPERIMENTS.md)
- **Zero-shot `T_pullback`:** residual **`0.87`** (full-vocab) / **`~0.70`** (held-vocab), with **`0%`** zero-shot transfer; a few task-adaptation steps are the working path. [Details](https://github.com/jrvrc/open-neural-bus/blob/v1.2.0/EXPERIMENTS.md)
- **Low-step 50-tenant entity mapping:** best 20-step `org_resolver` is **`41.7%`**; accepted boundary, not a pass. [Details](https://github.com/jrvrc/open-neural-bus/blob/v1.2.0/EXPERIMENTS.md)
- **Independent multi-writer blending:** pair contract **`0/12`** under `λ = 0.85` Gram-Schmidt **and** **`0/12`** under virtual-KV slots (triples `0/4`; best virtual-KV singles `9/12`). Archived/unmerged. [Details](https://github.com/jrvrc/open-neural-bus/blob/v1.2.0/EXPERIMENTS.md)

**Serve the recommended bundle over the OpenAI-compatible API:**

```bash
onb serve \
  --bundle jrvr16f84/onb-cad-copilot-qwen2.5-1.5b-instruct \
  --port 8000
# The bundle's host_profile.pt supplies Qwen/Qwen2.5-1.5B-Instruct and ChatML.
# Use --bundle ./cad_bundle for a local directory, or override --host-model.
# Legacy base-model bundle: --bundle jrvr16f84/onb-cad-copilot-qwen2.5-1.5b
# optional privacy airgap forwarding for clean IDLE_PASSTHROUGH turns only:
#   --upstream-url https://api.example.com/v1 --upstream-api-key-env OPENAI_API_KEY
```

`GET /health`, `GET /v1/models`, and `POST /v1/chat/completions` return standard
OpenAI payloads plus `onb_telemetry` (mode, detected writers, policy, output
source, exported `.step`/`.stl` paths, and blocked flag). Safety and validation
blocks never leave the local machine even when `--upstream-url` is configured.

---

## Repository Layout & Key Examples

```text
open-neural-bus/
├── onb/                       # runtime: host hooks, bus protocol, cartridges, sensors, register ABI
├── examples/
│   ├── deterministic_controller_demo.py
│   ├── onb_hardened_stack.py
│   ├── onb_cross_family_sensors_only.py
│   ├── cad_copilot/           # CAD eval, build123d kernel, controller, SQLite schema
│   ├── devops_tools/          # Bundle 2 kernels + 5-turn federation controller/eval
│   ├── graph2ros_copilot/     # ROS 2 graph/artifact copilot, policy DB, and real demo capture/render
│   └── capability_router/     # Live SQLite capability registry + gap router
├── scripts/                   # Kaggle / Modal evaluation harnesses
├── specs/register-abi-v1/     # frozen ABI schema + golden vectors
├── tests/                     # CPU protocol + end-to-end invariants
├── docs/media/                # demo MP4s / GIFs / verification reports
├── EXPERIMENTS.md             # all measured results + negatives
├── SPEC.md                    # ONB-0.1.0
└── pyproject.toml             # package + `onb` CLI + [torch] / [cad] / [devops] / [serve] / [vllm] extras
```

- **Guardrail:** [`examples/onb_hardened_stack.py`](https://github.com/jrvrc/open-neural-bus/blob/v1.2.0/examples/onb_hardened_stack.py) — 12-cartridge refusal/redaction stack on one 1.5B prefill.
- **Controller:** [`examples/deterministic_controller_demo.py`](https://github.com/jrvrc/open-neural-bus/blob/v1.2.0/examples/deterministic_controller_demo.py) — policy table and five-case deterministic routes.
- **Cross-family sensors:** [`examples/onb_cross_family_sensors_only.py`](https://github.com/jrvrc/open-neural-bus/blob/v1.2.0/examples/onb_cross_family_sensors_only.py) — Qwen → SmolLM2 phrase-span sensors + SQLite.
- **CAD Copilot:** [`examples/cad_copilot/run_cad_eval.py`](https://github.com/jrvrc/open-neural-bus/blob/v1.2.0/examples/cad_copilot/run_cad_eval.py) — `--from-hf` end-to-end CAD eval and live rule mutation.
- **Federated workstation:** [`examples/devops_tools/demo_federation.py`](https://github.com/jrvrc/open-neural-bus/blob/v1.2.0/examples/devops_tools/demo_federation.py) — two Hugging Face bundles, five writers on one host, deterministic calc/diagram/CAD routes, and fail-closed security override.
- **Capability router:** [`examples/capability_router/demo_media.py`](https://github.com/jrvrc/open-neural-bus/blob/v1.2.0/examples/capability_router/demo_media.py) — real model-backed transcript (`demo_capture.py`) + 1080p split-screen render; live SQLite registry recommendations, mounted-bundle suppression, and `SECURITY_OVERRIDE` dominance.
- **Graph2ROS copilot:** [`examples/graph2ros_copilot/demo_media.py`](https://github.com/jrvrc/open-neural-bus/blob/v1.2.0/examples/graph2ros_copilot/demo_media.py) — real model-backed transcript (`demo_capture.py`) + 1280×720 split-screen render; validated ROS 2 robot build/patch/diff, live SQLite policy block with 0 weights retrained, and `SECURITY_OVERRIDE` with 0 artifacts. [Watch the HF-hosted demo](https://huggingface.co/jrvr16f84/onb-graph2ros-qwen2.5-1.5b-instruct/blob/main/assets/onb_graph2ros_demo.mp4).
