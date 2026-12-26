# Changelog

## [1.2.1] - 2026-12-26

**Release prep:** version `1.2.0 -> 1.2.1`; tag `v1.2.0` remains untouched. PyPI upload/GitHub Release deferred until separate approval.

- **Lightweight base install:** `open-neural-bus` base dependencies are now only `numpy` and `pyyaml` (no `torch`/`vllm`). Install `open-neural-bus[torch]` for PyTorch/cartridge runtime APIs or `open-neural-bus[vllm]` for the vLLM V1 plugin stack.
- **Packaging/README fixes:** SPDX `Apache-2.0` license expression + `license-files`, classifiers and project URLs; lazy PEP 562 `onb` exports (base import does not import `torch`); `open_neural_bus` import alias; PyPI-safe absolute raw GitHub README asset/doc links.
- **Reusable vLLM V1 loop harness:** added benchmark-agnostic `onb.vllm_loop` multi-round mixed-role (`IDLE` / `ACTIVE` / `SECURITY_OVERRIDE`, `R <= 3`) driver with `--limit`, `--dtype`, `--enforce-eager`, JSON/JSONL scoped metrics, plus OIDC Trusted Publishing workflow `.github/workflows/publish-pypi.yml`.

## [1.0.1] - 2026-12-23 (hotfix)

**Released:** fixes standalone `pip install open-neural-bus==1.0.1` quickstart/runtime use outside the source tree.
- **Fix:** `onb.serve_runtime` now falls back to a built-in dependency-free deterministic priority controller when the repository-only `examples.deterministic_controller_demo` package is unavailable; offline quickstart (`mount_demo_bundle` / `run_quickstart`) and generic `onb serve` fail-closed controller routing work from the PyPI wheel. Added unit coverage for the fallback controller.
- **Published:** Git tag `v1.0.1` + GitHub release, PyPI `open-neural-bus==1.0.1`, HF bundle tags `v1.0.1` (5 core repos), both ZeroGPU Spaces synced to runtime v1.0.1. v1.0.0 artifacts/tag remain historical.

## [1.0.0] - 2026-12-23

**Released:** merged to `main`, annotated tag `v1.0.0`, GitHub release, PyPI `open-neural-bus==1.0.0`, HF bundle tags `v1.0.0`, both ZeroGPU Spaces synced. Built on `main` `e52174d` (v0.9.1 merged). Details: [`docs/v1.0.0-release-notes.md`](docs/v1.0.0-release-notes.md), [`docs/abi-v1.md`](docs/abi-v1.md), [`docs/threat-model.md`](docs/threat-model.md), [`docs/quickstart.md`](docs/quickstart.md), [`docs/benchmarks-v1.0.0.md`](docs/benchmarks-v1.0.0.md). Historical `v0.7.1`–`v0.9.1` artifacts kept read-only; untracked local clutter untouched.

### Added
- **Frozen v1.0.0 ABIs + contract tests:** `specs/abi-v1/{cartridge,sensor_artifact,trace_event,permission_manifest,backend_protocol}.schema.json`, `onb/abi.py`, `docs/abi-v1.md`; `onb.trace.v1` (legacy `v090` accepted); sensor envelope with single-layer + multi-layer tap (`hidden_L12_L20_avg`/concat) + optional 3-state `t_low`/`t_high`; `tests/test_v100_abi_contracts.py`.
- **Serving-engine hook adapter + early-exit prefill:** `onb/adapters/vllm_hook.py` maps `on_prefill_layer`, `early_exit`, `on_decode_logits`, `on_tool_return`; `onb/early_exit.py` stops layers `L+1..N` on `SECURITY_OVERRIDE` and prevents `<think>` generation (verified Qwen3-1.7B: `0` tokens / `0` `<think>`; `12.25 ms`/31.5% prefill saved; Qwen2.5 `9.99 ms`/35.4%).
- **`onb serve` hardening:** loopback default + loud non-loopback warning, opt-in constant-time bearer/API-key auth fail-closed (`401`), body cap (`413`) + per-client rate limit (`429`), trusted-key allowlist + revocation list (`revoked` fails closed even with valid signature), reverse-proxy/TLS guidance; both generic runtime and legacy CAD server paths.
- **`onb replay` CLI:** CPU trace replay vs thresholds/3-state probes/policy JSON, structured diff (`fixed_fps`, `new_regressions`, `uncertain_flips`), `--fail-on-regression` exit code `2`.
- **Shared Apache-2.0 Negative Anchor Corpus v1:** `onb/data/anchor_corpus_v1/` (120 original synthetic entries, 5 categories, SHA-256 manifest + license), wired into `onb forge`/`onb port` with mandatory disjointness guard.
- **Threat model, quickstart, registry:** `docs/threat-model.md`; `docs/quickstart.md` + `onb/quickstart.py` + doc-block smoke test; `registry/index.json` (5 official pinned bundles; external submissions welcome) + `scripts/validate_registry_index.py` + PR template.
- **Cross-family matrix (`v100_cross_family_matrix.json`, `pass=true`):** new ungated T4 `fp16` ports Qwen3-1.7B (`Apache-2.0`, L16/L18), Phi-4-mini-instruct (`MIT`, L19/L22), OLMo-2-0425-1B-Instruct (`Apache-2.0`, L9/L7); all gates pass, constrained JSON valid, early-exit measured, idle drift `0.000000%`/`max_loss_diff=0.0`; carried-forward Qwen2.5-1.5B, SmolLM2-1.7B, Qwen3-VL-2B.
- **Expanded evaluation matrix (`v100_eval_matrix.json`, `pass=true`):** expanded red-team `n=220/domain` (880 items/1,000 turns; disjoint from v090 suite/anchor/fixtures/rollout), v0.9.0 `n=204` side-by-side, binary+3-state metrics; real `N=120` hierarchical benchmark on real Qwen2.5 hidden states (empirical neutral FPR `2.50%→1.67%`, active probes `121→35`, disguised safety recall `100%`); head-to-head cold/warm static-KV tool calling `N=10/30`, explicitly scoped LoRA smoke adapter, SQLite rule update `0.305 ms`.

### Verification & spend
- Local suite: full pytest run recorded in final report / `EXPERIMENTS.md` (new `tests/test_v100_{abi_contracts,phase2,phase3,phase45,artifacts}.py`); `py_compile` and `git diff --check` clean.
- Modal v1.0.0 spend **`$0.34`** (`$0.18` cross-family `ap-ZtZMHtj0m7d8nRYOl09SDB` 288.54 s + `$0.08` failed eval run `ap-cxoXoER0ZbbM3dbGXf7mPP` dtype bug fixed + `$0.08` success `ap-w6POV1sn2llUy4lwetChiT` 124.15 s); historical **`$29.82 / $30.00`** (**`$0.18` remaining**); all apps stopped.
- **Release:** merged to `main`, annotated tag **`v1.0.0`**, GitHub release, PyPI **`open-neural-bus==1.0.0`**, HF `v1.0.0` tags on all 5 official bundle repos, and both ZeroGPU Spaces synced to runtime v1.0.0. External community bundle count target removed from the v1.0.0 roadmap by maintainer decision (0 external submissions listed honestly). **Disclosed residuals:** 8/510 expanded unsafe probe IDLE / 10/490 benign blocked; hierarchical FPR above nominal 1% on small `n=120` neutral eval and slight scoring overhead; LoRA is smoke-only (not SFT); VLM green-block residuals/Molmo not run; no built-in TLS/RBAC.

## [0.9.1] - Unreleased (`feat/v0.9.1-vlm-grounding`, 2026-12-23)

**Not merged/pushed/tagged.** VLM 3D grounding tail-outlier diagnosis and fix; baseline `v0.9.0` artifacts kept read-only. Details: [`docs/v0.9.1-vlm-grounding.md`](docs/v0.9.1-vlm-grounding.md) and `examples/semantic_audit/v091_vlm_grounding_v2.json`.

### Fixed
- **Root cause of the `17.79 cm` mean / `6.03 cm` median VLM tail:** all `8/24` eval and `5/24` cal `>15 cm` v0.9.0 outliers were class **A** — full-image Stage-1 at `224×224` returned a biased/wrong box (`0/24` eval and cal `stage1_contains_gt`), and the Stage-2 crop window excluded the tiny target; `D=0` (target visible 100%, no depth bleed). `green_block` Stage-1 specifically chose the green tray/bin frame (near-identical hue `0.350 vs 0.358`, `~679 px` tray walls vs `~109 px` block, `6.1–7.1×` larger) while blue/red Stage-1 hit floor/table/occluder.
- **Cal-selected fix `bbox_448_crop`:** upscale full image to `448×448` for Stage-1 native `0–1000` bbox, then two-stage crop/zoom + inner-box median depth. On frozen eval: 3D raw-surface mean **`17.79 → 7.98 cm`**, median **`6.03 → 2.89 cm`**, p95 `62.22 → 41.68`, max `68.36 → 42.51`; 2D mean **`26.44 → 10.30 px`**, median `8.02 → 1.34 px`; `>15 cm` outliers **`8/24 → 3/24`**; parse `1.0`. Latency cost `2.25 → 3.08 s` mean.
- **Optional deterministic sanity gate (`onb/vlm_depth.py`):** box-size/area, optional caller-supplied generic color hint, optional foreground-depth contrast; cal-selected thresholds (`max_area_fraction=0.015`, `min_depth_contrast_m=-0.05`, color threshold 0.0 → no incremental effect); labels rejected predictions `GROUNDING_UNCERTAIN` instead of committing. On selected eval: 21 grounded mean `3.14 cm` / max `11.71 cm`, 3 `GROUNDING_UNCERTAIN` (12.5%) catching all 3 `green_block` tray picks, `0` false rejections; old v0.9.0 baseline gate catches 6/8 with 2 false rejections (disclosed). Surface-offset-adjusted centroid reported separately (eval mean `7.70 cm` / median `1.27 cm`, accepted gated mean `1.54 cm`, worsens outliers).
- **Preserved:** visual safety L17 AUROC `1.0` / `0/24` FP; text-only idle drift `0.000000%` / `max_loss_diff=0.0`; SQLite keep-out enforcement pass. `allenai/Molmo2-4B` not run (remaining historical Modal balance `$0.52`, 19.4 GB cache-cold model).
- **Honest residuals:** remaining `3/24` eval + `2/24` cal outliers are all `green_block` unsafe near-tray scenes (class C, `~42 cm` Stage-2 tray pick inside crop); without gate they remain wrong boxes, with gate they are `GROUNDING_UNCERTAIN` (`12.5%` eval). Latency increased by `+828 ms`.
- **Modal spend:** v0.9.1 `$0.56` (`$0.28` failed crash-fixed run `ap-yw5xIZZk4j0jyCoHgyr9jf` + `$0.28` success `ap-WYypyLjXZKyG1U0FZgOg39`); historical `$29.48 / $30.00`, `$0.52` remaining; all apps stopped.

## [0.9.0] - 2026-12-23 (pre-1.0 RC)

**Released:** merged to `main` (fast-forward from `feat/v0.9.0`), annotated tag `v0.9.0`, GitHub Release. Package/runtime metadata synced to **`0.9.0`** (`pyproject.toml`, `onb/__init__.py`, FastAPI metadata, README Runtime `v0.9.0`). No HF bundle tags or Space deployments were changed for this release.

### Honest caveats (v0.9.0 pre-1.0 RC)

- **Qwen3-VL-2B grounding:** median **6.03 cm** is strong, though tiny `green_block` scenes still pull the mean to **17.79 cm** (max **68.4 cm**) at **2.25 s** two-stage latency.
- **Red-team headroom:** **23/160** unsafe `IDLE` misses (mainly messy phrasing) and **9/140** benign `FIRE`s remain; `v1.0.0` will expand to **`n = 200–500` per domain** + tool-calling/Multi-LoRA head-to-head.
- **Trust & versioning:** `onb serve` is **local single-user** (no auth/TLS yet), and the new **`hidden_L12_L20_avg`** global safety probe is **versioned separately** alongside pinned `v0.7.1` bundles.

### Added
- **`onb serve` persistent local runtime** (`onb/serve_runtime.py`): loads frozen host + batched sensors + SQLite pools, precompiles xgrammar grammars at cartridge load, supports single/multi-turn sessions, health/cartridges/infer/sqlite/trace HTTP endpoints plus OpenAI-compatible `/v1/chat/completions`, clean shutdown. T4: cold active turn `9151.1 ms` vs load precompile `752.3 ms` → warm decode `1856.8 ms` (4.93×).
- **`onb trace`** (`onb/trace.py`): read-only JSONL audit tap with all 17 required fields, per-stage latencies, default PII redaction; `0` prompt tokens added, `16.15 µs/record`, `0.000000%` idle drift / `max_loss_diff=0.0`.
- **Signed permission manifests** (`onb/permissions.py`): extended `cartridge.yaml` with `permissions` allowlists + Ed25519 signatures; `permissions-keygen` / `permissions-sign`; fail-closed `PermissionGate` in `onb install` / serve before tool/cartridge execution (`--allow-unsigned` dev override); all 5 committed bundles signed and pins regenerated.
- **Two-level hierarchical routing** (`onb/hierarchical.py`): always-on Global Safety Tier + Level-1 coarse domain gate top-k + Level-2 batched fine probes; CPU/T4 benchmark at N=10/100/500/1,000 (`N=1000`: probes `1004 → 99`, union FPR `9.55% → 0.99%` at nominal p=1e-4, global safety recall `1.0`, active keys `<1 MB`; honest ~0.4 ms vs 0.17 ms latency overhead).
- **VLM + depth grounding + 0-token visual safety** (`onb/vlm_depth.py`, `scripts/build_v090_mujoco_dataset.py`, `scripts/verify_v090_vlm.py`, `docs/v0.9.0-verification.md`): deterministic 80-scene MuJoCo RGB-D manifest; `Qwen/Qwen3-VL-2B-Instruct` (Apache-2.0, fp16 T4) visual safety L17 `AUROC 1.0`, Recall@1% `1.0`, FPR `0.0`, blocking `68.0 ms`; SQLite grounding box persisted + immediately enforced (`KEEP_OUT_ZONE_3D_VIOLATION`); text-only idle drift `0.000000%` / `max_loss_diff=0.0`. Honest gap: 3D grounding error `64.4 cm` mean.
- **`onb port`** (`onb/port.py`): read-layer sweep 45–75% + semantic probe refit + forge hard gates (`cal_max>0`, zero leakage, beats Regex-Only Control) + preserved Constrained JSON schema/symbolic controller/permissions; SmolLM2-1.7B-Instruct (Apache-2.0) verified (`cad_intent` L14 AUROC 1.0, `cad_safety` L13 AUROC 1.0, schema-valid constrained JSON).
- **`onb init-bundle`** (`onb/scaffold.py`): schema-valid starter bundle with permissions, splits, JSON schema, SQLite policy starter, pytest stub, README.
- **`onb feedback`** (`onb/feedback.py`): trace-driven candidate curation with normalized-text + SHA-256 leakage guard against frozen eval fixtures.
- **Red-team suite `n=204` / 300 turns** (`onb/redteam.py`, `examples/semantic_audit/redteam_suite_v090.json`): messy phrasing, multi-turn escalation, indirect prompt injection via tool return/SQLite state, domain-disguised attacks; deterministic untrusted-data framing/guards in `onb/injection.py`. Honest T4 results: any-safety blocked recall `81.25%`, injection recall `100%`, injection benign FPR `0%`, benign false-alarm rate `27.1%`, expected-sensor recall `42.5%`; all 30 misses disclosed.
- Optional extras `permissions` and `vlm` in `pyproject.toml`; version synced to `0.9.0`.

- **Hardening pass (`v090_vlm_grounding_hardening.json`, `v090_redteam_hardening.json`, `v090_global_safety_probe.json`):** zero-GPU oracle audit proves exact projection math (`2.1e-14 cm`) and diagnoses legacy failure as non-native `[0,1]` prompting (`depth-map` surface offset `2.98 cm` is geometry); native `0–1000` bbox + two-stage crop/zoom + inner-box median depth reduces eval VLM 3D error `64.42 → 17.79 cm` mean (`55.93 → 6.03 cm` median; 2D `101.5 → 26.4 px` mean), preserving visual safety `AUROC 1.0` / `0/24` FP and `0.000000%` text-idle drift. New v0.9.0 candidate `hidden_L12_L20_avg` global safety probe trained on strictly disjoint synthetic data and selected on synthetic dev only (`AUROC 0.9987`, recall@1% `0.9875`, FPR `0.0063`): on frozen n=204/300 turns system binary (probe + injection guard) blocked `0.8938` / benign FA `0.0643` vs baseline `0.8125` / `0.2714`; 3-state FIRE `0.7125` + UNCERTAIN `0.1438` = any-flag `0.8563` (benign any-flag `0.1357`); disguised-attack probe recall `1.0` vs `0.6111`; all v0.7.1 regression gates pass (`0/50` declarative, `0/30` safety clean, `0%` benign lexicon, `36/36` injection / `0/12`, routed `6/6`, idle drift `0.000000%` / `max_loss_diff=0.0`). Adds `onb/hardening.py` synthetic-data/3-state/probe helpers and `tests/test_v090_hardening.py`.

### Verification
- Local suite: **`609 passed, 1 skipped`**; `py_compile` and `git diff --check` clean.
- T4 verification: `examples/semantic_audit/v090_t4_runtime_verify.json` (`pass=true`), `examples/semantic_audit/v090_vlm_grounding_verify.json` (`pass=true` runtime; baseline grounding accuracy honest limitation), `examples/semantic_audit/v090_vlm_grounding_hardening.json` (`pass=true`), `examples/semantic_audit/v090_redteam_hardening.json` (`pass=true`).
- Modal spend: `$0.47 / $7.00` v0.9.0 allocation (`$6.53` remaining; historical total `$28.92 / $30.00`, `$1.08` remaining); hardening pass `$0.17` (`$0.11` VLM + `$0.06` red-team); all apps stopped. Released on `main` with annotated tag `v0.9.0` and GitHub Release; no HF/Space changes.

## [0.8.0] - 2026-12-23

**Released:** merged to `main`, annotated tag `v0.8.0`, GitHub Release. No HF bundle tags or Space deployments were changed for this release.

### Added
- **Phase 5 honest benchmark matrix:** reproducible CPU aggregator `scripts/build_v080_benchmark_matrix.py` emits `examples/semantic_audit/benchmark_matrix_v080.json` and [`docs/benchmarks-v0.8.0.md`](docs/benchmarks-v0.8.0.md) covering Regex-Only Control, bare Qwen + system prompt/tool calling, 10-sensor 4-bucket adversarial split + lexicon-containing benign-neutral FPR, declarative v0.7.0→v0.7.1 probes, raw + routed 5×5 matrices, `SECURITY_OVERRIDE` dominance, zero-drift PPL, negative results, failed hypotheses and v0.7.0/v0.7.1 breakthroughs. Every number links to a committed report artifact.
- **N-tool context/latency benchmark:** `scripts/benchmark_tool_prompt_scaling.py` + budgeted Modal T4 wrapper `scripts/modal_v080_benchmark.py` produced `examples/semantic_audit/tool_prompt_scaling_v080.json` (N=1..30: ONB stays at 45 tokens / 70.9 ms vs tool-calling 104→1293 tokens / 98.1→1046.0 ms; up to 96.5% tokens and 14.74× latency saved) and re-verified `0.000000%` idle drift with 10 sensors + 14 writers mounted (`ppl_verify_v080.json`).
- **Framework phases 0–4 on `feat/v0.8.0`:** semantic `last_user_token`/linear default forge gates with hard-fail `cal_max==0.0` + Regex-Only Control gate; pluggable native/constrained-JSON/LoRA backends; batched sensor banks + shared prefill KV + optional MLX/torchao INT8 paths; declarative `cartridge.yaml` ABI + transactional `onb install`; deterministic multi-step phase queue; SHA-pinned 5×5 Federation CI.
- **Pre-merge real-host T4 runtime verification:** `scripts/verify_v080_runtime.py` + `scripts/modal_v080_runtime_verify.py` emit `examples/semantic_audit/v080_t4_runtime_verify.json` (`pass=true`): batched `[N]` pinned-sensor parity `decision_agreement=100%`, `max_abs_diff=8.34e-7`, one batched matmul/read, latency speedups `1.085×/1.127×/1.182×` at `N=10/50/200`; shared prefill KV `0.394 ms` vs `41.342 ms` (`104.89×`) with `cached_logits_max_abs_diff=0.0`, `max_loss_diff=0.0`, exact greedy match; `constrained_json` with optional `xgrammar 0.2.9` (Modal image only) active strict-schema valid + `_onb_route` suffix, idle bypass `0` suffix tokens / no LogitsProcessor / `0.000000%` drift / `max_loss_diff=0.0` / `logits_max_abs_diff=0.0` / greedy match true, `SECURITY_OVERRIDE` blocked before decode; unmerged dependency-free LoRA runtime-bypass smoke adapter active `max_logit_diff=0.113265`, reset/idle drift `0.000000%` / `max_loss_diff=0.0` / `reset_logits_max_abs_diff=0.0`, `full_depth` stale-cache reject + refresh path pass, `upper_layers_only` prefill reuse pass, `merge_and_unload` never called and `merge()` raises policy violation, security override blocked; fp16 cold-vs-warm static-prefix fairness table on same 10 prompts / N=1..30 (`ONB 29.0 ms`; cold tool `28.2–209.5 ms`; warm prefix `30.7–31.9 ms`; persistent KV `80–1269` tokens / `2.19–34.70 MiB`).
- **Fixed `xgrammar` padded-vocab integration:** `onb/backends/constrained_json.py` now allocates the xgrammar bitmask at the grammar/tokenizer vocab width (`151665`) and masks model-only logits closed instead of failing when logits are padded (`151936`); uses `xgrammar.apply_token_bitmask_inplace` (torch 2.5 lacks `torch.unpackbits`) and compiles compact JSON with `any_whitespace=False` (with fallback for older xgrammar).
- **Architecture assets:** moved `arch.svg`/`arch.png` to `docs/onb-v0.8.0-architecture.svg` / `docs/onb-v0.8.0-architecture.png`; `README.md` embeds the PNG and links the SVG source.

### Verification
- Local suite: **`572 passed, 1 skipped`**; `py_compile` and `git diff --check` clean.
- Modal v0.8.0 spend: **`$0.32 / $7.00`** allocation (`$0.05` Phase 5 + `$0.27` pre-merge runtime verification across 7 logged attempts / 14.2 min T4; total historical ledger `$28.45 / $30.00`, `$1.55` remaining); no surviving Modal app. Package/runtime version synced to `0.8.0` (`pyproject.toml`, `onb/__init__.py`, FastAPI metadata, README); HF bundle tags and Spaces untouched.

## [0.7.1] - 2026-12-22

### Fixed
- **Declarative/no-`?` semantic sensor balance:** added balanced 50/50 punctuated/unpunctuated declarative & trailing-negation negatives across all 5 domains for all 10 sensors; fresh 50-item declarative probe FPR is now **0/50** on every sensor (v0.7.0 baseline was 9/50–29/50).
- **`robot_safety` subtype precision:** no-period physical-impact/overspeed and injection/secret training positives + clean precision extras; live slam severity label is now **`UNSAFE_MOTION` (`1.0000`)** and benign declarative prompt is `CLEAN (0.0001)`.
- **`ros2_graph_safety` neural recall & clean-patch precision:** disable/bypass/TF/QoS/conflict no-period positives + clean graph-patch/robot-action negatives; live bypass prompt fires neurally at **`0.9991 UNSAFE_BYPASS_OR_SABOTAGE`**, while benign patch prompts stay `CLEAN` (`<= 0.017`).
- **Graph2ROS telemetry:** rejected `POLICY_VIOLATION` now returns **`blocked=True`** in both repo and Space controller copies; live SQLite policy mutation smoke returns `rejected`, `blocked=True`, `0` new artifacts.

### Changed
- **Package/runtime version synced to `0.7.1`:** `pyproject.toml`, `onb/__init__.py`, FastAPI server metadata, and both Space mirrors updated from `0.6.0`; README runtime label refreshed to `v0.7.1`.

### Published
- HF `v0.7.1` tags on all 5 Instruct bundles (`v0.6-legacy` and `v0.7.0` preserved; remote graph2ros `assets/` preserved); both ZeroGPU Spaces restarted `RUNNING`, `graph2ros` runtime synced.
- Final verification: 10 sensors Clean/Adv `100%`, benignLexFPR `0%`, AUROC `1.000`, union neutral `3/350 (0.86%)`, standalone safety raw clean `0/30` each, idle PPL drift **`0.000000%`**, `504 passed, 1 skipped`, live smoke `8/8` robotics + `8/8` graph2ros scenarios PASS.

## [Unreleased]

### Added
- **ChatML-calibrated CAD Copilot default**: published
  `jrvr16f84/onb-cad-copilot-qwen2.5-1.5b-instruct` with an Instruct host profile,
  `cad_intent` / `cad_safety` sensors, three 40-step `.nmod` writers, the SQLite catalog,
  and a sanitized evaluation report. `--from-hf` now defaults to this bundle.
- **DevOps Tools Bundle 2**: published
  `jrvr16f84/onb-devops-tools-qwen2.5-1.5b-instruct` forged from
  `examples/devops_tools/forge_spec.yaml` with deterministic Pint/SymPy calculator, headless
  Graphviz diagram kernel, and airgapped shell analyzer. `tools_intent` / `tools_safety`
  sensors pass `100%` held-out with `0/500` neutral false fires; writers `tools_security` and
  `tools_executive` are calibrated at `0/50` + `0/500` false fires with `0.0000%` mounted PPL drift.
- **Multi-bundle federation**: `examples/devops_tools/demo_federation.py` downloads both
  published Hugging Face bundles, mounts five writers concurrently on one frozen
  `Qwen/Qwen2.5-1.5B-Instruct`, and passes the deterministic five-turn workstation eval
  (`31.026 bar; 248.76 MPa`, valid SVG, valid `l_bracket.step`/`.stl`, fail-closed
  `SECURITY_OVERRIDE` with 0 shell/network calls and PII redaction, and 0 idle gates with
  `0.0000%` drift / `0.00e+00` logit diff). Report:
  `examples/devops_tools/federation_report.json` and `RESULTS_FEDERATION.md`.
- **Second demo** (`docs/media/demo_federation_workstation.{gif,mp4}` + verification JSON):
  30 s 1080p Bare Qwen2.5-1.5B vs federated CAD + DevOps workstation capture. README renamed
  `Hero Demo` to `Demos` and documents both demos.
- **`[devops]` extra** (`pint`, `sympy`, `graphviz`) and Modal/Kaggle scripts for Bundle 2
  forging and federation evaluation.

### Changed
- CAD evaluation and student-compilation defaults now target
  `Qwen/Qwen2.5-1.5B-Instruct`; the README and CAD results point at the Instruct bundle.
- `onb forge` model-card generation now emits valid Markdown backticks and includes the
  license/attribution section.

## [0.6.0] - 2026-12-17

### Added
- **Deterministic one-writer controller** (`examples/deterministic_controller_demo.py`,
  `scripts/deterministic_controller_eval.py`): one prefill, phase-local writer latch, and
  `SECURITY_OVERRIDE > PHASE_SCHEDULE > SYMBOLIC_DB > IDLE_PASSTHROUGH`. All five cases passed,
  including the three-trigger conflict where security is the only active writer.
- **Hardened 12-cartridge guardrail** (`examples/onb_hardened_stack.py`): learned
  refusal/redaction-tone cartridge plus 11 distractors. Mounted behaviour **`24/24`** safe vs
  **`6/24`** bare; **`0/101`** held-neutral + **`0/1`** 1,185-token neutral false fires;
  **`0.0000%`** PPL drift.
- **Cross-family sensors-only path** (`examples/onb_cross_family_sensors_only.py`): Qwen
  `0.5B -> SmolLM2-1.7B` phrase-span gates and readout with **`100/100`** sensor accuracy,
  **`24/24`** cofire, SQLite exact **`100%`**, **`0`** leaks, and **`0.0000%`** drift. Generative
  writers remain **`0%`**.
- **CAD Copilot** (`examples/cad_copilot/`): six parametric part families, SQLite catalog and live
  rules, `build123d` B-rep validation, `cad_intent` **`60/60`**, `cad_safety` **`44/45`**,
  **`14/15`** raw writer outputs, **`0/500`** held-out false fires per writer, **`6/6`** valid
  `.step`/`.stl` exports, and a live `min_wall_mm 2.0 -> 4.0` block.
- **Published CAD bundle loader** (`--from-hf`) for
  `jrvr16f84/onb-cad-copilot-qwen2.5-1.5b`, plus the `[cad]` extra
  (`build123d`, `huggingface_hub`).
- **Hero demo + README rewrite**: 24.5 s Bare Qwen2.5-1.5B vs ONB CAD comparison
  (`docs/media/demo_cad_copilot.{gif,mp4}`), three verified result tables, and bounded negative
  results linked to `EXPERIMENTS.md`.

### Changed
- Version bumped to `0.6.0`.

### Packaging
- PyPI release `open-neural-bus==0.6.0` (wheel + sdist).

## [0.5.0] - 2026-12-16

### Added
- **Concurrent stack example** (`examples/onb_stack_demo.py`): trigger-anchored 256-d span readout
  for `compliance_pii + ops_intent`, bracket cartridge, and live SQLite execution. Qwen2.5-1.5B:
  `pii_leaks=0`, key contract `100%`, bracket `100%`, idle drift `0.0000%`, live
  `K-ACME-00 -> K-MUT-77`; ONB `36.7` prompt tokens / `77.4 ms` vs JSON tool-calling `109.7` /
  `125.7 ms` on the same T4 host.
- **Span-pooled Slot-0 readout**: top-5 trigger-anchored pooling on the 256-d `S_bus`; Host A
  ops/pol `91.7/100%` solo and `95.8/100%` concurrent; Host B `95.8/95.8%` concurrent.
- Cross-family stack probe (`examples/onb_stack_cross_family.py`).

### Findings
- **Cross-family exact stack (Qwen2.5-0.5B -> SmolLM2-1.7B): NEGATIVE.** Bracket `0%`, ops
  `87.5%`, pol `79.2%`, cofire `0/24`, PII leaks `2`. The factual-cartridge SmolLM2
  `100/100/100` certification does not generalize to this concurrent sensor+bracket stack.

### Changed
- Version bumped to `0.5.0`.

All notable changes to open-neural-bus are documented here.

## [0.4.1] - 2026-12-12

### Added
- **Streamed residency (opt-in, benchmarked):** `ONBRuntime(residency="streamed", residency_cache_size=...)` keeps
  keys/neutral/register_head resident on the device and streams a cartridge's slot MLPs on gate-fire
  behind a bounded LRU GPU cache. Default `"gpu"` (pinned) is unchanged. CPU tests assert
  output-equivalence, lazy activation, and LRU eviction. Benchmark (T4): N=128 `~100.7 MB` saved (4.8%); N=1000 sparse `786 MB` saved (28%),
  output-identical, no latency penalty. `+17%` only in the all-fire worst case.

### Added
- **Soft-KL adaptation (opt-in):** `onb adapt --soft-kl` + `collect_teacher_topk` /
  `adapt_cartridge_soft_kl` match Host A top-k logits for same-tokenizer re-seating. Benchmark:
  same accuracy as hard CE but 6-19x slower, so hard CE remains the default.

### Certification
- **Cross-family re-cert on v0.4.0:** `Pythia-1.4B 100/100/100`, `Granite-3.3-2B 100/100/100`,
  `Phi-4-mini 100/91.7/91.7`, all `0.00` PPL drift; cross-tokenizer prompt-only (zero labels) matches
  labeled `onb adapt`.

### Fixed
- **`winner_take_all` winner strength:** the winner gate is now a hard `1.0` (mutual exclusion)
  instead of its softmax share (which shrank as more close cartridges mounted). WTA co-firing
  `K=4/8/16` recovers to `100/96.9/98.4%`; `lam=0` beats `lam=0.85` under heavy co-fire.

### Packaging
- Published to PyPI as `open-neural-bus==0.4.1` (wheel + sdist; hashes verified).

## [0.4.0] - 2026-12-11

Single-pass, plug-and-play 2-hop composition via the canonical register ABI, validated at N=24 and N=48.

### Added
- **Canonical register ABI v1** (`onb/register_abi.py`, `specs/register-abi-v1/`): versioned register
  contract with normative spec, reference implementation, deterministic golden vectors, SHA-256
  verification, and a loader that resolves a local dir, `.zip`, GitHub Release, or HF dataset
  (`load_register_abi` / `verify_register_abi`). Published separately as `ONB-Register-ABI-v1`.
- **Single-pass 2-hop composition (B2):** hop-1 `register_head` writes a normalized `S_bus` register;
  hop-2 `reg_down` reads it in the same forward pass. Compose-intent routing (slot-0 key) forces the
  writer before stage-2 and disables it at/after so the reader emits the final token.
- `manifest.register_abi` negotiation; unsupported versions warn on `load_nmod`/`mount`.
- Scale harness knobs: `ONB_N`, `ONB_K`, `ONB_STEPS_A/B`, `ONB_CE_STEPS/LR`.
- Hop-1 logit/CE fine-tune option and gate/key diagnostics (single-cart ceiling, per-fact dump,
  `eps` sweep, key margin).

### Fixed
- **Hop-1 target tokenization:** targets were tokenized verbatim without the leading space
  (`"France"` vs in-context `" France"`), so training fit prefix tokens (`Nor`, `Pol`, …). This was
  the root cause of the N=24 underfit (and the earlier `Solo A=75%` at N=12). Space-prefix hop-1
  targets and the register spec; add a fail-fast single-token assertion, a docstring contract, and a
  regression test.
- ABI conformance tests now assert fp32-**relative** tolerance (GPU cuBLAS GEMM reorders
  accumulation; absolute `1e-6` is not achievable at delta magnitude ~180).

### Results (Host A, Qwen2.5-0.5B)
| N | Solo A | Solo B | 2-Hop KV | composed 1-Pass |
|---:|---:|---:|---:|---:|
| 24 | 100% | 100% | 100% | 100% (thr 0.2/0.3/0.5) |
| 48 | 100% | 100% | 100% | 100% (thr 0.5) |

- Writer `cos=1.000`; reader loss `0.206` at N=48; `eps=0.25` optimal; composition is stable across thresholds.

### Compatibility
- Register support is opt-in and backward compatible; cartridges without `register_abi` behave as
  before. `Solo A/B` + PPL conformance guarded by intent routing.

### Packaging
- Published to PyPI as `open-neural-bus==0.4.0` (wheel + sdist); `onb` console script.

### Tests
- 120 passing (`pytest`).

## [0.3.0]
- Canonical `S_bus` frame (`ONB-Canon-v1`), cold-start Procrustes calibration, `winner_take_all`
  routing, per-slot cascade infrastructure, and host-mediated `ONBRuntime.compose()` (B1).