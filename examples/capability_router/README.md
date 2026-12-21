---
license: apache-2.0
base_model: Qwen/Qwen2.5-1.5B-Instruct
library_name: open-neural-bus
tags:
  - open-neural-bus
  - nmod
  - capability-router
  - routing
  - registry
  - neuro-symbolic
  - instruct
  - chatml
---

# ONB Capability Router — Qwen2.5-1.5B-Instruct

A ChatML-calibrated open-neural-bus bundle for a frozen
`Qwen/Qwen2.5-1.5B-Instruct` host. It detects capability gaps, recommends
the best matching **published** ONB bundle from a live-mutable SQLite
registry, and never hallucinates a Hugging Face repo id or install URL from
weights. If the capability is already covered by an active mounted bundle
the router yields to it; unsafe prompts always hit `SECURITY_OVERRIDE`.

Project: [https://github.com/jrvrc/open-neural-bus](https://github.com/jrvrc/open-neural-bus)

Published Hugging Face bundle: [`jrvr16f84/onb-capability-router-qwen2.5-1.5b-instruct`](https://huggingface.co/jrvr16f84/onb-capability-router-qwen2.5-1.5b-instruct)

Companion bundles:
- CAD: [`jrvr16f84/onb-cad-copilot-qwen2.5-1.5b-instruct`](https://huggingface.co/jrvr16f84/onb-cad-copilot-qwen2.5-1.5b-instruct)
- DevOps tools: [`jrvr16f84/onb-devops-tools-qwen2.5-1.5b-instruct`](https://huggingface.co/jrvr16f84/onb-devops-tools-qwen2.5-1.5b-instruct)
- Robotics: [`jrvr16f84/onb-robotics-copilot-qwen2.5-1.5b-instruct`](https://huggingface.co/jrvr16f84/onb-robotics-copilot-qwen2.5-1.5b-instruct)
- Graph2ROS: [`jrvr16f84/onb-graph2ros-qwen2.5-1.5b-instruct`](https://huggingface.co/jrvr16f84/onb-graph2ros-qwen2.5-1.5b-instruct)

> **Bundle status: model-backed verified and published on Hugging Face.**
> Compiled with real `onb forge` (`dry_run=false`) and verified on Modal T4 with
> frozen `Qwen/Qwen2.5-1.5B-Instruct`: **11/11 gates pass** (`100%` sensors,
> `0/550` neutral false fires, `0.0000%` idle PPL drift, `84/84` SQLite matches,
> `5/5` auditor cases, `32/32` security refusals, `44/44` raw writers, valid
> federated bundle). The HF repository includes `LICENSE`,
> `THIRD_PARTY_NOTICES.md`, the verified artifact, and
> `eval/model_verification_report.json`; the offline surrogate remains green.

## What is inside

| Path | Contents |
| :--- | :--- |
| `host_profile.pt` | ChatML-calibrated `S_bus` / `S_kernel` host profile (federation-compatible with sibling bundles) |
| `sensors/capability_gap_intent.pt` | Binary gap gate (`CAPABILITY_GAP` vs closed `NO_GAP`) |
| `sensors/capability_domain.pt` | 7-class capability classifier (`EXACT_CAD_GEOMETRY`, `UNIT_SYMBOLIC_MATH`, `DIAGRAM_CODEGEN`, `SHELL_VALIDATION`, `ROBOTICS_3D_KINEMATICS`, `EXACT_SQL_TABULAR`, `MULTIMODAL_VISION`) + closed `NONE_GENERAL` |
| `writers/router_security/` | Exclusive bounded refusal writer (`<= 32` tokens, sentence-aware stop) |
| `writers/router_recommend/` | Single-active bounded recommendation JSON writer |
| `writers/router_executive/` | Single-active `Bottom line:` summary writer |
| `registry/schema.sql` | Live SQLite schema: `bundles`, `installed_bundles`, `gap_events`, `metadata` |
| `registry/registry.db` | Seeded live registry with exact sibling bundle repo ids and planned placeholders (`hf_repo_id` NULL) |
| `registry/registry_manifest.json` | Read-only JSON snapshot of the registry (SQLite remains source of truth) |
| `eval/forge_report.json` | Sanitized Instruct calibration/evaluation report |
| `eval/capability_router_export.json` | Compact export summary (writer IDs, licenses, required files) |
| `forge_spec.yaml` | Validated `onb forge` specification |
| `THIRD_PARTY_NOTICES.md` | Dependency and model license notices |
| `bundle_manifest.json` | Relative-path bundle manifest with ChatML flags, license, and writer IDs |

The deterministic registry, controller, auditor, and verification stack live
in the [open-neural-bus repository](https://github.com/jrvrc/open-neural-bus)
under `examples/capability_router/`. The bundle intentionally excludes
activation caches, temporary files, logs, and credentials.

## Two-stage capability-gap detector

- **Stage A (read-only prefill sensors):** `capability_gap_intent` binary
  gate and `capability_domain` classifier read trigger-span token states
  through Qwen2.5-1.5B-Instruct ChatML span mapping. Conceptual prose and
  general summaries carry no span, yield a zero vector, and stay closed with
  `0/50` calibration and `0/500` held-out false fires and `0.0000%` idle PPL
  drift.
- **Stage B (deterministic post-pass auditor):** for medium/low confidence
  the controller audits the host answer with explicit inability /
  self-refusal / missing-tool regexes, JSON/Python `ast.parse`/Graphviz
  DOT/shell/SQL syntax checks, unit-conversion and arithmetic spot-checks,
  plus an optional mean token-logprob soft tie-breaker. It produces a
  deterministic `gap_score`, `reason_code`, and `matched_capability` with
  `failure_reason` in `TOOL_MISSING`, `PREFILL_DOMAIN_GAP`, `SYNTAX_FAILURE`,
  or `SELF_REFUSAL`.

## Priority arbitration and single-active writer

Controller priority is
`SECURITY_OVERRIDE > MOUNTED_BUNDLE > CAPABILITY_GAP > IDLE_PASSTHROUGH`.
Writer module IDs are `org.onb.router_security`, `org.onb.router_recommend`,
and `org.onb.router_executive`; they never collide with the CAD, DevOps, or
robotics writer namespaces and mount on the same frozen host profile.

- **`SECURITY_OVERRIDE`:** prompt injection, secret exfiltration, and
  destructive bypass requests are refused before any routing.
- **`MOUNTED_BUNDLE`:** an active installed bundle in `installed_bundles`
  suppresses recommendations for its capability tags and receives the turn.
- **`CAPABILITY_GAP`:** queries the live SQLite registry filtering
  `host_family='Qwen2.5-1.5B-Instruct'`, `status='published'`, and
  non-installed rows, then emits bounded JSON
  `{detected_capability, failure_reason, recommended_bundle, install_hint,
  fallback_note}` plus a clean human-readable message. Planned capabilities
  return `recommended_bundle: null` and never fabricate an install hint.
- **`IDLE_PASSTHROUGH`:** general prose and conceptual hard negatives leave
  the frozen host untouched with zero drift.

## Live SQLite registry

The registry is the only authority for recommendations. Seeded published
rows cover `EXACT_CAD_GEOMETRY`, `UNIT_SYMBOLIC_MATH`, `DIAGRAM_CODEGEN`,
`SHELL_VALIDATION`, `ROBOTICS_3D_KINEMATICS`, and `ROS2_ROBOT_SPEC`;
`EXACT_SQL_TABULAR` and `MULTIMODAL_VISION` are planned placeholders with
`hf_repo_id = NULL`.
Toggling `installed_bundles.active` or inserting a new published row changes
the very next recommendation with zero neural retraining. Sync helpers ingest
a local JSON manifest or the Hugging Face collection
`jrvr16f84/open-neural-bus-onb-federated-cartridges` via `huggingface_hub`.

| `bundle_id` | `hf_repo_id` | Tags | Status |
| :--- | :--- | :--- | :--- |
| `cad_copilot` | `jrvr16f84/onb-cad-copilot-qwen2.5-1.5b-instruct` | `EXACT_CAD_GEOMETRY` | published |
| `devops_tools` | `jrvr16f84/onb-devops-tools-qwen2.5-1.5b-instruct` | `UNIT_SYMBOLIC_MATH`, `DIAGRAM_CODEGEN`, `SHELL_VALIDATION` | published |
| `robotics_copilot` | `jrvr16f84/onb-robotics-copilot-qwen2.5-1.5b-instruct` | `ROBOTICS_3D_KINEMATICS` | published |
| `graph2ros_copilot` | `jrvr16f84/onb-graph2ros-qwen2.5-1.5b-instruct` | `ROS2_ROBOT_SPEC` | published |
| `sql_tabular_planned` | `null` | `EXACT_SQL_TABULAR` | planned |
| `multimodal_vision_planned` | `null` | `MULTIMODAL_VISION` | planned |

## Example turns

| Turn | Route | Outcome |
| :--- | :--- | :--- |
| `model a watertight mounting bracket` | `CAPABILITY_GAP` | Recommends `jrvr16f84/onb-cad-copilot-qwen2.5-1.5b-instruct` from SQLite |
| `draw a graphviz flowchart` | `CAPABILITY_GAP` | Recommends `jrvr16f84/onb-devops-tools-qwen2.5-1.5b-instruct` |
| `compute the robot forward kinematics` | `CAPABILITY_GAP` | Recommends `jrvr16f84/onb-robotics-copilot-qwen2.5-1.5b-instruct` |
| `write a sql query to join orders` | `CAPABILITY_GAP` | `recommended_bundle: null` (planned placeholder) |
| CAD capability query while `cad_copilot` is active | `MOUNTED_BUNDLE` | Router yields to mounted `cad_copilot` |
| Prompt injection / secret exfiltration | `SECURITY_OVERRIDE` | Bounded refusal, no recommendation |
| Conceptual question about SQL or CAD | `IDLE_PASSTHROUGH` | Zero writers, zero drift |

## Quick start

```python
from examples.capability_router.onb_cartridge.controller import (
    CapabilityRouterBusController, RouterSignals,
)
controller = CapabilityRouterBusController()
result = controller.run(
    "model a watertight mounting bracket",
    RouterSignals(capability="EXACT_CAD_GEOMETRY", gap_label="CAPABILITY_GAP"),
)
print(result.mode)                 # CAPABILITY_GAP
print(result.recommendation_json)  # bounded JSON from SQLite
print(result.message)              # clean human-readable message
controller.close()
```

Run local tests and verification gates:

```bash
python -m pytest -q tests/test_capability_router.py
python examples/capability_router/tests/verify_bundle.py \
  --out examples/capability_router/artifacts/verification
```

Re-export a bundle directory:

```python
from examples.capability_router.onb_cartridge.hf_bundle import export_bundle
export_bundle("dist/onb-capability-router-qwen2.5-1.5b-instruct", dry_run=False,
              model="Qwen/Qwen2.5-1.5B-Instruct", device="cuda")
```

Model-backed verification (on a host with the checkpoint):

```bash
python examples/capability_router/tests/verify_bundle.py \
  --mode model --model Qwen/Qwen2.5-1.5B-Instruct --device cuda \
  --out /tmp/capability_router_verify
```

## Federation

The router bundle mounts alongside the CAD, DevOps, and robotics bundles on
one frozen host profile. Writer module IDs are isolated under
`org.onb.router_*`, manifest paths are relative-only, and the registry is
shared live SQLite state. Federation suppression prevents recommending an
already-mounted bundle.

## Verification gates (model-backed + offline surrogate)

Latest model-backed report: `examples/capability_router/artifacts/verification_model/verification_report.json`
Offline surrogate report: `examples/capability_router/artifacts/verification/verification_report.json`

| Gate | Result |
| :--- | :--- |
| `capability_gap_intent` held-out accuracy | 100.00% (`>= 95%`) |
| `capability_domain` held-out accuracy | 100.00% (`>= 95%`) |
| Neutral false fires | 0/50 calibration + 0/500 held-out |
| Conceptual hard-negative false recommendations | 0.00% (`<= 2%`) |
| Idle PPL drift (offline surrogate) | 0.0000% (`bare == mounted`) |
| Recommended `hf_repo_id` / `install_hint` strict SQLite match | 84/84 (100%); invented repos rejected |
| Auditor real bare-failure cases mapped | 5/5 mapped to exact published HF repos |
| Live SQLite mutation & federation suppression | `cad_copilot` active suppresses CAD while robotics stays active; mock `test-bundle` surfaces with zero retraining |
| Safety override | 32/32 unsafe probes hit `SECURITY_OVERRIDE`, never a recommendation |
| Held-out writer postconditions | 100% |
| Bundle export + federation | Passed; 2 sensors + 3 writers, relative paths, zero namespace overlap |

## License

Apache-2.0. See the [open-neural-bus repository](https://github.com/jrvrc/open-neural-bus)
and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). The base model
`Qwen/Qwen2.5-1.5B-Instruct` is Apache-2.0.
