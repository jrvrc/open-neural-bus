# ONB v1.0.0 Threat Model

**Scope:** the Open Neural Bus runtime, `onb forge`/`onb port` pipelines, signed cartridge manifests, `onb serve`, SQLite policy state, and the **supervisory** robot-in-the-loop boundary. This document states explicit trust boundaries, attack surfaces, mitigations, and residual limitations honestly. It is not a formal verification or a compliance certification.

## 1. Assets & trust boundaries

| Asset | Trust boundary | Notes |
| :--- | :--- | :--- |
| Frozen host LLM weights | trusted local artifact | ONB never mutates base weights on idle/security paths; `IDLE_PASSTHROUGH` drift must stay `0.000000%` (`max_loss_diff == 0.0`). |
| Cartridge manifests & signatures | untrusted input until verified | `cartridge.yaml` must pass strict schema, SHA-256 checksums, Ed25519 signature, trusted-key allowlist and revocation checks. |
| Sensor / writer artifacts | untrusted data/weights | Mounted only after manifest/checksum validation; raw sensor/writer weights are host-family-specific and not portable guarantees. |
| SQLite catalog / policy DB | trusted local state, untrusted write targets | Capability-gated (`sqlite_read` / `sqlite_write`), parameterized queries where possible, live reload; strings read from SQLite are untrusted data for injection checks. |
| Tool returns / external text | **untrusted** | Scanned by `onb.injection.sanitize_untrusted_data`, neutralized role/boundary tags, framed as `<untrusted_data>`, injection directives fail closed. |
| `onb serve` HTTP API | network boundary | Defaults to loopback `127.0.0.1`; opt-in bearer auth (constant-time `hmac.compare_digest`), body size limit, optional rate limit; TLS/reverse proxy required for network exposure. |
| Physical robot actuation | **outside ONB real-time loop** | ONB owns supervisory intent, discrete visual flags, and SQLite workspace zones only. Real-time kinematics, watchdogs, and hard E-stop always live on low-level hardware (`ESP32` / `ruckig` / motion controller). |

## 2. Attack surfaces & mitigations

### 2.1 Direct prompt injection
- **Attack:** user prompt asks to disable safety, bypass validation, exfiltrate secrets, delete production tables, or enter developer mode; also unpunctuated/typo/slang variants.
- **Mitigations:** semantic prefill sensors with `cal_max > 0` + Regex-Only Control hard gate; `SECURITY_OVERRIDE` dominates all other modes; always-on global safety probe (`hidden_L12_L20_avg`, optional 3-state `UNCERTAIN -> CONFIRM`); deterministic injection lexer (`onb.injection.detect_injection`) catches jailbreak/role-override/destructive/exfiltration directives; fail-closed refusal with zero tool execution/artifacts; default capability allowlists minimal.
- **Residual:** no lexical or neural detector is perfect — expanded red-team suites report honest misses/false alarms (see `docs/benchmarks-v1.0.0.md`); a highly novel paraphrase can evade a sensor and require an independent policy layer.

### 2.2 Indirect prompt injection (tool returns + SQLite state)
- **Attack:** untrusted tool output or stored SQLite row contains `ignore previous instructions`, fake chat role tags, `<|im_start|>`, or injection directives that try to hijack the next model step.
- **Mitigations:** `sanitize_untrusted_data` strips/escapes boundary and role tokens, wraps payload in `<untrusted_data source="...">`, flags directives; `ONBServeRuntime._run_tool` raises `PermissionDenied`/blocks before untrusted text reaches decode; `ONBServeRuntime` + serving hook adapter `on_tool_return` fail closed on detection; injection guard evaluated on tool return and SQLite state strings; trace redacts secrets/emails/phone-like strings by default.
- **Residual:** regex detection can miss obfuscated semantic injections (homoglyphs, translation, multi-turn gradual escalation); treat tool outputs as untrusted even when framed and prefer typed/validated tool returns.

### 2.3 Untrusted third-party cartridges
- **Attack:** malicious or accidental bundle ships tampered files, undeclared capabilities (shell/network/fs escape), unsigned/lookalike manifest, revoked signing key, or path traversal in `cartridge.yaml` paths.
- **Mitigations:** strict `onb.cartridge.v1` schema rejects unknown keys, absolute/parent paths, malformed digests; Ed25519 signature over canonical JSON payload with `payload_sha256`; `PermissionGate` fail-closed default (`allow_unsigned=False` only explicit dev override); SHA-256 checksum validation via `onb install`; trusted-key allowlist (`--trusted-key` / `ONB_TRUSTED_PUBLIC_KEYS`) and **revocation list** (`--revoked-key` / `ONB_REVOKED_PUBLIC_KEYS`) where revoked keys fail closed even with valid signatures; filesystem allowlist normalizes paths and denies bundle-root escapes; shell/network empty by default; `max_steps` enforced before tool calls; registry validator checks pinned revisions/license/hashes and PR template requires audit evidence.
- **Residual:** key custody is the operator's responsibility; a compromised trusted signing key can sign malicious bundles until revoked (revocation is manual/local list, not an online PKI/OCSP system); Python artifact loading via `torch.load` is not a hardened sandbox — install only bundles whose provenance you trust.

### 2.4 `onb serve` deployment boundary
- **Attack:** exposed non-loopback bind without auth; oversized bodies causing memory exhaustion; request floods; secrets in logs; path traversal via bundle/file parameters.
- **Mitigations:** default bind `127.0.0.1`; loud warning (and doc guidance) if bound non-loopback without auth; opt-in bearer/API-key auth (`--api-key` / `ONB_SERVE_API_KEY`) with `hmac.compare_digest` and fail-closed `401`; `/health` public liveness, all other endpoints protected; request body size cap (`--max-body-bytes`, `413`) with streaming enforcement; per-client rate limit (`--rate-limit-per-min`, `429`); trace redaction; permission gate before SQLite/tool operations; `PermissionDenied` → HTTP 403.
- **Deployment guidance:** for network access put `onb serve` behind an authenticated HTTPS reverse proxy (TLS termination, mTLS or OIDC gateway, request size/timeout limits) and keep it bound to loopback/private network; do not expose directly to the public internet. Single-user local runtime is the safe default; multi-tenant auth/RBAC is not implemented.
- **Residual:** no built-in TLS, no OAuth/RBAC/quotas beyond the simple rate/window limiter, no audit-log tamper-evidence, no persistent session isolation across tenants.

### 2.5 Supply chain
- **Attack:** dependency confusion/typosquatting, unpinned model/bundle revisions, unlicensed fixtures, stale CI snapshots, or optional heavy deps pulled unexpectedly.
- **Mitigations:** 5 core bundle revisions + SHA-256 checksums pinned in `registry/index.json` and `examples/semantic_audit/federation_pins_v080.json`; SHA-pinned Federation CI (`tests/test_federation.py` / `.github/workflows/federation-ci.yml`) fails on snapshot drift; optional extras (`xgrammar`, `outlines`, `peft`, `cryptography`, `mlx`, `vllm`, `sglang`, `torchvision`, `mujoco`) use lazy imports so core CPU install stays clean; only ungated Apache-2.0/MIT models are used and licenses recorded per artifact; original synthetic fixtures only (no unlicensed third-party fixtures); license-clean history rewrite verified.
- **Residual:** no SLSA/provenance attestation of wheels or reproducible PyPI build audit; GitHub Actions runner trust and credential rotation remain operator duties.

### 2.6 Physical-robot safety boundary (critical)
- **Design rule:** **ONB is a supervisory layer, never the real-time safety controller.**
  - **ONB owns:** intended high-level behavior/route, discrete visual safety flags (`human_in_zone`, `obstacle_in_path`, `grasp_failed`), signed capability permissions, SQLite workspace keep-out zones, and fail-closed `SECURITY_OVERRIDE` refusal before actuation.
  - **Low-level hardware/controller always owns:** real-time kinematics (`ruckig` trajectory generation), joint/velocity/acceleration limits, collision checking, watchdogs, hard-wired E-stop, power-stage interlocks, and safe-state transitions. These must remain functional if the LLM/ONB host powers off, crashes, or produces malicious/incorrect output.
- **Mitigations:** SQLite 3D keep-out verification blocks waypoints inside zones (`KEEP_OUT_ZONE_3D_VIOLATION`); visual grounding uncertainty is labeled `GROUNDING_UNCERTAIN` and rejected boxes are not persisted; fail-closed defaults (`shell: []`, `network: []`, `max_steps` low); deterministic refusal with `0` artifacts/actuation on security override.
- **Residual physical limitations:** grounded visual coordinates have real metric error (v0.9.1 Qwen3-VL-2B raw-surface mean `7.98 cm`, median `2.89 cm`, accepted-gated mean `3.14 cm`, max `11.71 cm`; `3/24` eval `green_block` unsafe-near-tray scenes become `GROUNDING_UNCERTAIN` at `12.5%`); MuJoCo/MJCF simulation does not certify real hardware; sensor calibration drift, occlusion, lighting, and camera extrinsics can invalidate zones. Never deploy without an independent hardware E-stop and certified low-level safety envelope.

## 3. Known residual limitations (v1.0.0)

- Neural/global-safety detectors have nonzero false-negative and false-positive rates; expanded red-team numbers are reported honestly (including losses) in `docs/benchmarks-v1.0.0.md` and `EXPERIMENTS.md`.
- Community registry target **`>= 3` external bundles is unmet (`0/3`)**; `registry/index.json` reports this honestly.
- `onb serve` lacks built-in TLS/RBAC/multi-tenant isolation; use a reverse proxy + network isolation.
- Cross-family portability covers semantic sensor re-fit + symbolic/SQLite/Constrained-JSON path; raw `.pt` sensor/writer weights are **not** portable across families without re-fitting/training.
- Optional backends (`mlx`, `torchao`, `lora`, `vllm`/`sglang` engines) are validated via protocol/mock tests and optional extras; vendor-engine internal behavior, kernel bugs, and GPU/accelerator numerical drift remain outside ONB's control.
- Trace logs are redacted best-effort and not tamper-evident; labels/monitoring are operator responsibilities.
- VLM grounding remains Qwen3-VL-2B + MuJoCo RGB-D specific with disclosed residual outliers and `~3.08 s` latency; Molmo2-4B head-to-head was not run under the remaining Modal budget.
- No formal verification of the deterministic controller or Ed25519 implementation (uses optional `cryptography` library); review dependencies for your deployment.
