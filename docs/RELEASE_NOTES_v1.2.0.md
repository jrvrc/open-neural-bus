# ONB v1.2.0 Release Notes (Published 2026-12-25)

**Released:** merged to `main` (`feat/vllm-plugin` feature commits `eb5dd7c`, `c5810f7`, release-prep/version-bump commit `d8bf56e`), annotated tag `v1.2.0` updated to `d8bf56e`, GitHub release **`v1.2.0`** published 2026-12-25. Package/runtime metadata synced to `1.2.0` (`pyproject.toml`, `onb/__init__.py`, `onb/vllm_plugin/__init__.py`, `onb/serve_runtime.py` health/FastAPI metadata, `onb/server.py` FastAPI metadata). PyPI `open-neural-bus==1.2.0`, HF bundle tags, and Space runtime redeployments were **not** performed (PyPI/Space runtime mirrors remain on `1.0.1` until separately approved). No GPU/Modal spend occurred for release prep (`$0.00`).

**Date prepared / released:** 2026-12-25

## 1. Out-of-tree vLLM V1 plugin (`open-neural-bus[vllm]`)

- **Zero-fork, pip-installable plugin:** `pip install "open-neural-bus[vllm]"` installs the optional `vllm>=0.6.0`, `xgrammar>=0.1.10`, and `cryptography>=42.0` extra. The core `onb` package and `onb.vllm_plugin` remain importable without `vllm` installed; `vllm` stays an optional lazy dependency.
- **Official vLLM V1 entry points (`pyproject.toml`):**
  - `vllm.general_plugins` → `onb.vllm_plugin.model_plugin:register_onb_models` registers `ONBForCausalLM` via `ModelRegistry.register_model` and `ONBLoRAResolver` via `LoRAResolverRegistry.register_resolver("onb_lora_resolver", ...)`. Official vLLM has no `vllm.lora.resolver` entry-point group; the non-standard entry point was removed. `VLLM_ALLOW_RUNTIME_LORA_UPDATING=True` enables runtime cartridge resolution by adapter name.
  - `vllm.logits_processors` → `onb.vllm_plugin.logits_processor:ONBLogitsProcessor`: stateful persistent-batch `LogitsProcessor` implementing `update_state(BatchUpdate)` (`removed -> added -> moved`, swaps), per-request state with no stale row indexing, byte-identical `IDLE` passthrough, `SECURITY_OVERRIDE` immediate EOS at decode step 0 (`0` content tokens), and per-row `onb.schema.v2` XGrammar bitmasks with `sort_keys=False` property order preserved.
- **Host-side gateway for Planes 2/4/5 (`onb/vllm_plugin/gateway.py`):** `ONBGateway` wraps a vLLM `LLM` / `AsyncLLM` client outside the GPU worker and runs `onb.grounding.v1` pre/post firewalls, `onb.tool.v1` symbolic tools, `onb.blackboard.v1` SQLite governor commit/rollback, and `onb.trace.v2` spans. GPU worker hooks deliberately avoid importing grounding/tools/blackboard.
- **Signed fail-closed LoRA resolution (`onb/vllm_plugin/lora_resolver.py`):** Ed25519 manifest verification, declared bundle/adapter checksum verification, merged-adapter rejection, host/bundle `onb.fork.v2` descriptor derivation, and strict `L_fork` layer-scope validation; legacy v1 overlaps require explicit prefill-safe registration.
- **Documentation:** [`docs/VLLM_PLUGIN.md`](VLLM_PLUGIN.md) covers entry points, architecture, `SamplingParams.extra_args`, continuous batching, prefix-cache/CUDA-graph safety, signed resolver registration, and the async gateway.

## 2. Live Modal L4 smoke certification (`vllm==0.10.2`)

**Setup:** single Modal L4, CUDA, `vllm==0.10.2` (V1 `EngineCore`), `torch 2.8.0+cu128`, `Qwen/Qwen2.5-1.5B-Instruct` `bfloat16`, signed `onb-logic-copilot` v6 unmerged `LoRA[17..27]` (`L_fork=16`, sensor tap `[16]`, Ed25519 and checksum verification valid), default CUDA-graph mode (`enforce_eager=False`, **no eager fallback**), `max_loras=1`, `max_lora_rank=16`. Full raw report: [`docs/vllm_l4_smoke_report.json`](vllm_l4_smoke_report.json) (`all_passed: true`, `live_vllm.pass: true`).

| Verification | Result |
| :--- | ---: |
| Entry points / discovery | `vllm.general_plugins` registered `ONBForCausalLM` + `onb_lora_resolver`; `vllm.logits_processors` auto-loaded `ONBLogitsProcessor` (subclass of vLLM V1 `LogitsProcessor`); model wrapper exposes `supports_lora=True`, `forward`, `load_weights`, `compute_logits`, `sample`, `get_input_embeddings` |
| Worker startup | `enforce_eager_requested=false`, `enforce_eager_used=false`, `cuda_graph_enabled=true`, `cuda_graph_error=null` for both vanilla baseline and plugin runs |
| Test 1 — IDLE zero drift | Vanilla, solo-plugin, and mixed-batch IDLE greedy token ids matched exactly; live worker probe across `54` logits-processor calls (`7` mixed-batch steps, up to `3` rows) measured IDLE **`max_logits_abs_diff == 0.0`** |
| Test 2 — `SECURITY_OVERRIDE` | Solo and mixed-batch rows emitted `[151645]` (EOS) with **`0` content tokens** and empty text |
| Test 3 — signed `LoRA[>L_fork]` + XGrammar | Exact `22`-token schema-valid JSON `{"constraints":[{"op":"distance_eq","a":"Eric","b":"cat","k":2}]}`, property order `["op","a","b","k"]` (`op` first) |
| Test 4 — mixed batch `[IDLE, ACTIVE+LoRA+XGrammar, OVERRIDE]` | All `3` rows ran concurrently with no leakage: IDLE ids matched baseline, ACTIVE produced the op-first `distance_eq` JSON, OVERRIDE emitted `0` content tokens; live probe observed 3-row mixed-batch steps |
| Test 5 — `onb.trace.v2` & fail-closed tamper | `17` schema-valid v2 records with spans `constraint`, `fork`, `grounding`, `modulator`, `rollback`, `tool`; rollback preserved committed facts; tampered adapter rejected (`cartridge checksum mismatch`) and tampered manifest rejected (`payload_sha256 mismatch (manifest tampered)`) |
| Small ZebraLogic throughput check | `3` frozen split clues, max `24` tokens each, `61` generated tokens total: vanilla **`144.02 tok/s`** vs constrained+LoRA+XGrammar **`116.57 tok/s`** (~`19.1%` overhead, no retraining) |
| Contract suite inside live image | `7 passed, 2 skipped` (live tests deselected) |
| Modal L4 spend | **`$0.19` GPU total** (`$0.02` first contract-only run that caught a vLLM-installed test metadata assumption + `$0.17` full live run; supplemental CPU-only live-image tamper check `$0.00`), within the `$0.25` task cap; all Modal apps stopped |

- **Honest diagnostic notes:**
  - Batched `bfloat16` mixed scheduling shifted top-5 logprobs vs the solo baseline by up to `0.248` (`baseline_vs_mixed_logprobs_max_abs_diff`), consistent with batch-dependent GEMM reduction-order rounding; greedy token ids matched exactly and the `IDLE` row logits tensor itself was untouched at `max_logits_abs_diff == 0.0`.
  - The initial live run's extra manifest-tamper copy helper appended a YAML comment (ignored by YAML parsing), so `test5.tamper_manifest_rejected` was initially `false`. The harness was fixed to mutate the parsed manifest `summary`, and the manifest rejection was reconfirmed against the live image with a supplemental CPU-only Modal check (`$0.00` GPU spend); the report retains both fields transparently (`supplemental_manifest_tamper_check`, `post_run_harness_fix`).

## 3. Backward compatibility and tests

- **Local CPU suite on branch:** **`711 passed, 4 skipped`** (`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -q`), with the `1.2.0` version bump applied. `py_compile` clean; `git diff --check` clean.
- **Preserved `v1.0.0` / `v1.1.0` behavior:** existing ABI v1 schemas/validators, signed cartridge manifest/checksums/permissions, `SECURITY_OVERRIDE` priority/fail-closed behavior, idle passthrough, SQLite policy caps, `onb.trace.v1` default/validation, v2 spans, and all existing v1.0.0/v1.1.0 tests remain green.
- **Optional dependency boundary preserved:** `onb` imports and imports of public `onb.vllm_plugin` symbols work without `vllm` installed (`vllm` not imported); core installs keep the original dependency set.
- **No adapter retraining / no merged weights / no cartridge artifact changes** for this release; `registry/index.json` left untouched at its frozen v1.0.0 state.

## 4. Release checklist (requires explicit user approval)

- [x] Out-of-tree vLLM V1 plugin implemented and unit-tested on CPU
- [x] Live Modal L4 vLLM V1 smoke passed all 5 live tests: `$0.19` total GPU spend (`<= $0.25`), all apps stopped
- [x] Package/runtime metadata bumped to `1.2.0` (`pyproject.toml`, `onb/__init__.py`, `onb/vllm_plugin/__init__.py`, `onb/serve_runtime.py`, `onb/server.py`, version test)
- [x] README highlight added linking [`docs/VLLM_PLUGIN.md`](VLLM_PLUGIN.md) and [`docs/vllm_l4_smoke_report.json`](vllm_l4_smoke_report.json); companion swarm/loop benchmark lab linked
- [x] Full local CPU suite `711 passed, 4 skipped`; relative README/docs link audit clean; `git merge-tree --write-tree main HEAD` exits `0`
- [x] **User approval to fast-forward `main` to `feat/vllm-plugin`, tag `v1.2.0`, and push** — performed 2026-12-25 (`main` fast-forward `e8d73e5..d8bf56e`; tag `v1.2.0` pushed)
- [x] GitHub release `v1.2.0` published 2026-12-25; release notes marked released
- [ ] PyPI `v1.2.0` publish / HF bundle tags / Space runtime redeploy (not performed; PyPI and Space runtime mirrors remain on `1.0.1` until separately approved)

**Verdict:** **Released** — merged to `main`, annotated tag `v1.2.0`, GitHub release published 2026-12-25; package/runtime metadata `1.2.0` synced. PyPI/HF/Space publication remains separate and was not performed.
