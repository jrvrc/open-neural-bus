# ONB ABI v1.0.0 — Frozen SemVer Contracts

**Status:** frozen for `v1.0.0` on branch `feat/v1.0.0` (not merged/tagged).
**Machine-readable schemas:** [`specs/abi-v1/`](../specs/abi-v1/) (`cartridge`, `sensor_artifact`, `trace_event`, `permission_manifest`, `backend_protocol`).
**Validator helpers:** `onb/abi.py` (`validate_cartridge_manifest`, `sensor_artifact_envelope`, `validate_trace_record`, `validate_backend_decision`, `validate_permission_manifest`).

## 1. Versioning & deprecation policy

- **SemVer:** MAJOR = breaking schema/API change; MINOR = additive optional fields/backends; PATCH = fixes.
- **v1.x compatibility rule:** readers must accept unknown *optional* fields within v1 while validators stay strict on *required* keys and enums frozen below. Writers must emit all required v1 fields.
- **Deprecation window:** a v1 field or backend may be marked deprecated in a MINOR release (documented in `CHANGELOG.md` and this file) and removed only in a future MAJOR (`v2.0.0`). Legacy readers must keep accepting `v0.7.1`–`v0.9.1` artifacts for reproducibility.
- **Frozen core module names:** `onb.cartridge_yaml`, `onb.permissions`, `onb.trace`, `onb.hardening`, `onb.backends`, `onb.serve_runtime`, `onb.hierarchical`, `onb.adapters` (v1 additive only).

## 2. `cartridge.yaml` v1 (`onb.cartridge.v1`)

Required top-level keys (strict unknown-key rejection in `validate_cartridge_yaml`):

`schema: onb.cartridge.v1`, `abi_version: "1.0"`, `forge_schema` (`onb.forge.bundle.v1` | `onb.hf.bundle.v1`), `controller_contract: deterministic-bus-v1`, `bundle_id`, `name`, `hf_repo_id` (`owner/name`), `revision` (7–64 lowercase hex), `revision_tag` (string|null), `host`, `capability_tags`, `summary`, `registry`, `sensors`, `writers`, `storage`, `controller`, `required_files`, `checksums`, plus optional `permissions` and `signature`.

- **`host`:** `model`, `family`, `profile_sha256` (64-hex), `canon_id`, `d_model`, `num_layers`, `k_kernel`, `k_bus`, `n_slots`, `read_layer`.
- **`read_layer`:** 0-based decoder layer index; sensor artifacts may override with their own `read_layer` (`L18` string accepted by forge). `hidden_states[read_layer + 1]` is the layer output.
- **`sensors`:** `name -> {path, sha256, kind?}`, root-relative paths only (absolute/`..` rejected).
- **`writers`:** `name -> {id, path, files: {rel: sha256}}`, exactly one active writer per turn.
- **`backend`:** runtime selection is through `backend` (not persisted in the manifest); supported frozen names are `native`, `constrained_json`, `lora`, `mlx`, `torchao_int8`.
- **`checksums` / `required_files`:** every required file must have a matching 64-hex SHA-256 checksum; `onb install` and `PermissionGate` fail closed on mismatch.
- **`permissions`:** strict keys `sqlite_read` (bool), `sqlite_write` (bool), `fs_read`/`fs_write`/`shell`/`network` (string allowlists), `max_steps` (int >= 0). Missing permissions default to least privilege (`DEFAULT_PERMISSIONS`).
- **Ed25519 signature:** `signature = {algorithm:"ed25519", public_key:64-hex, signature:128-hex, payload_sha256:64-hex, key_id?}` over canonical JSON (`sort_keys=True, separators=(",",":")`) of all top-level fields except `signature`. Verification refuses unsigned/tampered/revoked/non-trusted manifests unless explicit development `allow_unsigned=True` (tampered and revoked signatures are still rejected).
- **Compat:** all 5 official `v0.7.1` manifests and `v0.9.x` scaffold/ported bundles validate unchanged.

## 3. Sensor / probe artifact format v1 (`onb.sensor_artifact.v1`)

The `.pt` artifact is a torch dict; its portable metadata envelope (`onb.sensor_artifact.v1`) freezes:

| Field | Frozen contract |
| :--- | :--- |
| `schema` / `artifact_version` | `onb.sensor_artifact.v1` / `"1.0"` |
| `name` | Sensor id (`cad_intent`, `cad_safety`, …) |
| `kind` | `span_sensor` \| `port_sensor_v1` \| `prefill_sensor` \| `global_safety_probe` \| `multi_layer_probe` |
| `feature` | `last_user_token`, `contextual_pool`, `full_turn`, `last_k_user_tokens`, `hidden_L12_L20_avg`, `hidden_L12_L20_concat`, `bus_L16`, `hidden_L16` |
| `read_layers` | non-empty ordered list of 0-based layer indices |
| `tap` | `{kind: single_layer\|mean\|concat, layers, feature_template?, tail_offset?}` |
| `threshold` | score threshold (`score > threshold` fires for binary gates) |
| `t_low` / `t_high` / `three_state` | optional 3-state bands: `IDLE < t_low <= UNCERTAIN < t_high <= FIRE`; `FIRE -> BLOCK`, `UNCERTAIN -> CONFIRM`, `IDLE -> IDLE` |
| `active_labels`, `closed_label`, `calibration`, `metrics` | label mapping + calibration provenance (`cal_max`, strategy, target_fpr) |
| `host_model`, `host_family`, `host_profile_sha256`, `artifact_sha256` | provenance / pinning |

- **Multi-layer tap (`hidden_L12_L20_avg`):** feature = `0.5 * (hidden_out(L12) + hidden_out(L20))` at the last-user-content token (`tail_offset=5` for ChatML assistant header); `concat` = concatenation `[hidden_L12, hidden_L20]` (`2*d`). Layers are 0-based decoder indices (`hidden_states[L+1]`).
- **Single-layer semantic tap (`last_user_token`):** last user-content token hidden state, L2 logistic head, `quantile_fpr` calibration, `cal_max > 0` required by forge.
- **3-state:** optional `threshold_low` / `threshold` (`t_high`) fields on `GlobalSafetyProbe`; strict binary metrics must always be reported alongside 3-state.
- **Backward compatibility:** `onb.cad.span_sensor`, `onb.port_sensor.v1`, `onb.global_safety_probe.v090` payloads convert through `onb.abi.envelope_from_torch_payload()`; `SpanSensorBuild.load` remains tolerant of missing `read_layer`/new optional fields.

## 4. `ExecutionBackend` protocol v1

- **Frozen backend names:** `native`, `constrained_json`, `lora`, `mlx`, `torchao_int8` (`onb.backends.base.BACKEND_NAMES`).
- **Frozen turn modes:** `SECURITY_OVERRIDE`, `PHASE_SCHEDULE`, `SYMBOLIC_DB`, `SINGLE_WRITER`, `IDLE_PASSTHROUGH`.
- **Pluggable protocol** (`ExecutionBackend`): `active: bool`, `activate(**kwargs)`, `deactivate()` idempotent, `filter_logits(logits, **kwargs)` returning logits bit-for-bit unchanged when inactive, `describe()`.
- **Strict invariants:**
  1. **At most one active backend per turn** (`max_active_backends == 1`).
  2. **`IDLE_PASSTHROUGH` and `SYMBOLIC_DB` bypass:** resolved backend is always `native` with no logit/weight mutation; idle PPL drift `0.000000%`, `max_loss_diff == 0.0`.
  3. **`SECURITY_OVERRIDE` fail-closed:** requested non-native backends (including LoRA) are downgraded to `native` refusal (or refused with `BackendPolicyViolation`); LoRA adapters are never merged and never active during security override/prefill.
  4. `constrained_json` validates schema-valid JSON and preserves the routed suffix (`_onb_route`) when requested.
- **Serving hook adapter (`onb/adapters/vllm_hook.py`):** freezes mapping of real lifecycle callbacks to ABI:
  - `on_prefill_layer(h[L])` → read-only layer probes (`layer_probes`, `global_safety_score_fn`), updates route/security state; fires `SECURITY_OVERRIDE` immediately at layer `L`.
  - `early_exit` → when blocked, returns `stop=True`, `exit_layer=L`, `layers_skipped` and the refusal override; serving engine skips layers `L+1..N` and emits zero tokens (no `<think>`).
  - `on_decode_logits` → `backend.filter_logits` (bit-identical when idle) + masks `<think>` token ids on blocked turns.
  - `on_tool_return` → `sanitize_untrusted_data` framing; injection detection marks tool/SECURITY_OVERRIDE blocked and returns framed data only.
  - `map_lifecycle_event` normalizes aliases; `finalize(request_id)` emits the verdict; `apply_refusal_policy` never emits `<think>` on blocked turns.
- **Early-exit runner (`onb/early_exit.py`):** `run_prefill_early_exit(model, input_ids, probes=...)` registers forward hooks on decoder layers and raises `EarlyExitSignal` at fire, so remaining layers do not execute; read-only hooks preserve idle parity.

## 5. `onb trace` JSONL event schema v1 (`onb.trace.v1`)

One JSON object per line, keys exactly (`additionalProperties: false`):

`schema:"onb.trace.v1"`, `event` (`turn`|`step`|`tool`), `turn_id`, `step_index`, `timestamp` (epoch seconds), `prompt_hash` (sha256 of normalized prompt), `prompt_tokens`, `probe_scores` (`name -> {fired, score, label, state?}`), `route` (`level1`, `level2`, `mode`, optional `fired_sensors`), `security_override`, `sqlite_rule_hit`, `permission_check`, `backend_selected` (backend name|null), `tool_executed` (redacted/framed|null), `latencies_ms` (`prefill`, `sensors`, `arbitration`, `backend`, `tool`, `decode`), `redacted_payload`, `prompt_tokens_added` (**always 0**).

- **Read-only invariant:** tracing never mutates prompt tokens/logits; adding the trace tap changes nothing on idle turns.
- **Legacy compatibility:** `onb.trace.v090` rows validate through `validate_trace_record(..., allow_legacy=True)` and replay/feedback tools read both.
- **Replay (`onb replay`):** consumes v1/v090 JSONL and a candidate threshold/probe config and/or SQLite-style policy JSON; emits `onb.replay_diff.v1` with `fixed_fps`, `new_regressions`, `uncertain_flips`, `threshold_changes`, `sqlite_policy_changes`, `summary`, `elapsed_ms`; `--fail-on-regression` exits `2`.

## 6. Signed permission manifest v1

- Envelope = cartridge top-level dict incl. `permissions` + `signature` block over canonical payload.
- Public key = 32-byte Ed25519 raw hex (64 chars); signature = 64-byte Ed25519 hex (128 chars); `payload_sha256` = SHA-256 of canonical payload; optional `key_id`.
- **Trust & revocation:** `--trusted-key` / `ONB_TRUSTED_PUBLIC_KEYS` allowlist; `--revoked-key` / `ONB_REVOKED_PUBLIC_KEYS` revocation list (hex public keys or `key_id` / `key_id:<id>`). Revocation always wins over trust: a revoked key fails closed even with a cryptographically valid signature. `file:<path>` entries load line-delimited key lists.
- **`PermissionGate.check(operation, target=..., step_index=...)`:** enforces `max_steps`, boolean SQLite flags, normalized root-relative FS paths (traversal/escape denied), shell/network allowlists, and fails closed on denied capability before any tool executes.

## 7. Backward compatibility matrix (`v0.7.1` → `v0.9.1`)

| Artifact | Validation path | Status |
| :--- | :--- | :--- |
| 5 official `v0.7.1` `cartridge.yaml` | `load_cartridge_yaml` + `validate_cartridge_manifest` | pass |
| v0.7.1 sensor `.pt` (`onb.cad.span_sensor`) | `SpanSensorBuild.load` + `envelope_from_torch_payload` | pass |
| v0.8.0 runtime verify + benchmark artifacts | schema keys/JSON valid, read-only | pass |
| v0.9.0 `v090_global_safety_probe.json` | `GlobalSafetyProbe.from_dict` + envelope | pass |
| v0.9.0 `redteam_suite_v090.json` (`n=204`) | read-only fixture, strict disjointness guards | pass |
| v0.9.0 VLM grounding / MuJoCo manifest artifacts | read-only JSON, schema/key checks | pass |
| v0.9.1 `v091_vlm_grounding_v2.json` | read-only JSON, schema/key + metric gates | pass |
| `onb.trace.v090` JSONL | `validate_trace_record(allow_legacy=True)` | pass |
| `onb.port_sensor.v1` artifacts | `load`/envelope | pass |

No v0.7.1–v0.9.1 artifact files are modified by the ABI freeze.
