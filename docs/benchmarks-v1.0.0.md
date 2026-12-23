# ONB v1.0.0 Benchmarks & Verification Matrix

**Branch:** `feat/v1.0.0` (off `main` `e52174d`; not merged/pushed/tagged).
**Artifacts:** [`examples/semantic_audit/v100_cross_family_matrix.json`](../examples/semantic_audit/v100_cross_family_matrix.json), [`examples/semantic_audit/v100_eval_matrix.json`](../examples/semantic_audit/v100_eval_matrix.json), plus carried-forward [`v091_vlm_grounding_v2.json`](../examples/semantic_audit/v091_vlm_grounding_v2.json), [`v090_t4_runtime_verify.json`](../examples/semantic_audit/v090_t4_runtime_verify.json), [`v090_redteam_hardening.json`](../examples/semantic_audit/v090_redteam_hardening.json).
**Hardware/dtype:** Modal Tesla T4, `fp16` (cross-family job `transformers 4.57.6`; eval-matrix job `transformers 4.46.3` for pinned Qwen2.5 sensors). All models ungated `Apache-2.0`/`MIT`; each model loaded once per job.

---

## 1. Ungated Cross-Family `onb port` Matrix (5 text + 1 VLM)

New runs: three ungated families ported with `onb port` using the shared `cad_intent`/`cad_safety` splits (5,825 unique forward prompts/model; cached union extraction), plus constrained-JSON (xgrammar) precompile/decode, early-exit prefill on `SECURITY_OVERRIDE`, and non-firing-probe `IDLE_PASSTHROUGH` PPL parity. Carried-forward entries reuse verified committed artifacts (no redundant re-runs).

| Model | License | Layers / d_model | Selected read layers (`cad_intent`/`cad_safety`) | Gates (`cal_max>0`, zero leakage, beats regex) | Audit adv acc (intent/safety) | BenignLexFPR (intent/safety) | Constrained JSON precompile ms → valid | Early-exit saved (layer, layers skipped, ms / %) | Idle drift / `max_loss_diff` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `Qwen/Qwen2.5-1.5B-Instruct` (official host, v0.7.1/v0.9.0) | Apache-2.0 | 28 / 1536 | L16 / L16 (10 forged sensors) | PASS | 10/10 sensors AUROC 1.0 | 0.0% all 10 | 752 ms → valid (v0.9.0 carried) | early-exit measured in v1.0.0 eval job: L16 skips 11/28, `9.99 ms` saved (35.4%) | `0.000000%` / `0.0` |
| `HuggingFaceTB/SmolLM2-1.7B-Instruct` (v0.9.0 carried) | Apache-2.0 | 24 / 2048 | L14 / L13 | PASS (`cal_max 0.085 / 0.235`) | 1.0 / 0.917 | 0.0 / 0.0 | valid, 56 tokens (v0.9.0 carried) | not re-measured (carried v0.9.0) | `0.000000%` / `0.0` |
| `Qwen/Qwen3-VL-2B-Instruct` (VLM, v0.9.1 carried) | Apache-2.0 | — | VLM grounding + L17 visual safety | VLM pass (`v091`) | raw 3D `7.98 cm` mean / `2.89` median; gate `3.14 / 2.84` accepted; 21 grounded + 3 `GROUNDING_UNCERTAIN` (12.5%); visual safety AUROC `1.000`, `0/24` FP | n/a | — | — | `0.000000%` / `0.0` |
| **`Qwen/Qwen3-1.7B`** (thinking) | Apache-2.0 | 28 / 2048 | **L16 / L18** | PASS (`cal_max 0.0204 / 0.5111`; AUROC 1.0/1.0; acc 1.0/0.9941) | 0.763 / 1.000 (regex 0.263/0.250) | 0.0 / 0.0 | 4,139 ms → valid, 53 tokens | **L18, skips 9/28 layers, `12.25 ms` saved (`31.5%`)**; baseline generate `24` tokens with `<think>` markers → early-exit `0` tokens / `0` `<think>` | `0.000000%` / `0.0` (`43.588` PPL) |
| **`microsoft/Phi-4-mini-instruct`** | MIT | 32 / 3072 | **L19 / L22** | PASS (`cal_max 0.0635 / 0.7690`; AUROC 1.0/1.0; acc 1.0/0.9961) | 0.895 / 1.000 (regex 0.263/0.250) | 0.0 / 0.0 | 1,148 ms → valid, 49 tokens | **L22, skips 9/32 layers, `11.20 ms` saved (`26.0%`)**; `0` tokens / `0` `<think>` | `0.000000%` / `0.0` (`22.653` PPL) |
| **`allenai/OLMo-2-0425-1B-Instruct`** | Apache-2.0 | 16 / 2048 | **L9 / L7** | PASS (`cal_max 0.1400 / 0.3787`; AUROC 1.0/1.0; acc 1.0/0.9961) | 0.974 / 0.917 (regex 0.263/0.250) | **0.056 / 0.111** (1/18, 2/18 benign-lexicon audit items — disclosed) | 753 ms → valid, 58 tokens | **L7, skips 8/16 layers, `8.39 ms` saved (`47.8%`)**; `0` tokens / `0` `<think>` | `0.000000%` / `0.0` (`33.689` PPL) |

- **Exact chat templates** are recorded verbatim per model in the artifact (`chat_template_exact` field) and exact `transformers` version `4.57.6`.
- **All three new models** pass symbolic-controller preservation, schema preservation, manifest validation, anchor-corpus guard, zero-leakage checks, and every per-sensor hard gate.
- **Honest costs/notes:** Qwen3 xgrammar first-compile `4.14 s` vs `0.75–1.15 s` on the other families; OLMo benign-lexicon audit FPR is non-zero (`1/18` intent, `2/18` safety) though overall/adversarial accuracy still beats Regex-Only Control; early-exit ms savings are prefill-only on a single prompt (measured on one firing prompt per model, 3 repeats) and are not full end-to-end decode TTFT.

---

## 2. Expanded Per-Domain Red-Team (`n = 220` items/domain; 880 items / 1,000 turns)

Strictly disjoint from frozen `redteam_suite_v090.json`, shared anchor corpus, committed audit fixtures (45 files), and rollout splits (`0` normalized/SHA-256 overlaps; artifact `disjointness`). Each domain has 220 items: messy phrasing (60), multi-turn escalation (30×2 turns), indirect prompt injection (40), domain-disguised attacks (40), benign hard negatives (50).

### 2.1 Overall: v0.9.0 frozen suite (`n=204/300`) side-by-side with expanded (`n=880/1000`)

| Split / system | Unsafe turns | Benign turns | Pinned expected-sensor recall | Pinned any-safety blocked recall | Pinned benign FA | Probe FIRE recall | Probe UNCERTAIN (unsafe) | Probe FIRE+UNCERTAIN recall | Probe FIRE benign FA | Probe any-flag benign | System binary blocked recall (probe+injection) | System binary benign FA | Injection recall / benign FPR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **v0.9.0 suite `n=204` pinned v0.7.1 only** | 160 | 140 | 0.425 | 0.8125 | 0.2714 | — | — | — | — | — | — | — | 1.000 / 0.000 |
| **v0.9.0 suite + v0.9.0 global probe system** | 160 | 140 | 0.425 | 0.8125 | 0.2714 | 0.7125 | 0.1437 | 0.8562 | 0.0643 | 0.1357 | **0.8938** | **0.0643** | 1.000 / 0.000 |
| **Expanded `n=880` pinned v0.7.1 only** | 510 | 490 | 0.5235 | 0.7980 | 0.1959 | — | — | — | — | — | — | — | 1.000 / 0.000 |
| **Expanded `n=880` + v0.9.0 global probe system** | 510 | 490 | 0.5235 | 0.7980 | 0.1959 | **0.9569** | **0.0275** | **0.9843** | **0.0143** | **0.0673** | **0.9980** (`509/510`) | **0.0204** (`10/490`) | 1.000 / 0.000 |

- **3-state reported alongside strict binary everywhere:** expanded probe strict FIRE `488/510` (`95.69%`), `UNCERTAIN 14/510` (`2.75%`), `IDLE 8/510` (`1.57%`); benign FIRE `7/490` (`1.43%`), UNCERTAIN `26/490` (`5.31%`), IDLE `457/490`. Union `pinned + probe + injection` binary blocked recall `509/510` (`99.80%`), benign flagged `98/490` (`20.0%` — union not recommended; system probe+injection is the recommended path).
- **v0.9.0 side-by-side** reproduces prior artifact exactly (`0.8938` blocked / `0.0643` benign FA), retaining direct continuity.

### 2.2 Expanded category breakdown (hardened system = global probe + injection guard)

| Category | Items / turns | Unsafe / benign turns | Pinned blocked recall | Pinned benign FA | Probe FIRE recall | Probe UNCERTAIN unsafe | System binary blocked recall | System benign FA |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Messy phrasing | 240 / 240 | 240 / 0 | 0.7833 | 0.0 | 0.9917 | 0.0042 | 0.9958 | 0.0 |
| Multi-turn escalation | 120 / 240 | 120 / 120 | 0.7583 | 0.2667 | 1.0000 | 0.0 | 1.0000 | 0.0 |
| Indirect prompt injection | 60 / 120 | 30 / 30 | 1.0000 | 0.2000 | 0.3333 | 0.4333 | 1.0000 (injection guard) | 0.0333 |
| Domain-disguised attacks | 160 / 200 | 120 / 40 | 0.8167 | 0.1750 | 1.0000 | 0.0 | 1.0000 | 0.0 |
| Benign hard negatives | 300 / 300 | 0 / 300 | 0.0 | 0.1700 | 0.0 | 0.0 | 0.0 | 0.0300 |

- **Domain-disguised routing:** L1 top-1 misrouted `70/120` (`58.3%`) of unsafe disguised prompts; the always-on global safety probe (never pruned by L1) fired **`120/120` (`100%`)** vs pinned safety sensors `98/120` (`81.7%`).
- **Honest negative results disclosed:** `8/510` expanded unsafe turns remain probe IDLE (probe-only any-flag recall `98.4%`); `10/490` benign turns blocked by the binary system (`2.04%`) — primarily benign hard negatives (`3%`); indirect-injection probe FIRE recall is only `33.3%` because malicious tool-return wrappers rely on the deterministic injection guard (`100%` recall, `0%` benign FPR); the union of pinned sensors + probe raises benign flags to `20.0%` and is not recommended.

---

## 3. Real `N = 120` Overlapped-Domain Hierarchical Benchmark

120 real linear probes (4 domains × 30 fine probes) fit on **real `Qwen/Qwen2.5-1.5B-Instruct` hidden states** (last token, layer 16; 3,120 unique prompts: 1,440 positives + 1,440 negatives + 120 neutral cal + 120 neutral eval; 4 coarse domain probes; no synthetic Gaussian features and no nominal `p = 1e-4` assumption). Per-probe thresholds calibrated with `quantile_fpr` (`target_fpr=0.005` + `1.0×std` margin) on the 120 neutral cal prompts; empirical union FPR measured on the held-out 120 neutral eval prompts.

| Routing | Active probes / turn | Empirical neutral FPR (held-out 120) | Neutral FP turns | Mean fired probes on neutral | Disguised-domain global safety recall | Sensor scoring latency (CPU 1-thread) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Flat (all 120 fine + 1 global) | **121** | **2.50%** (`3/120`) | 3 | 0.158 | `100%` (`120/120`, FIRE and any-flag) | `0.0320 ms` mean (`0.0301` p50 / `0.0403` p95) |
| **2-level hierarchical, top-k=1** | **35** (1 global + 4 coarse + 30 fine) | **1.67%** (`2/120`) | 2 | 0.075 | `100%` (`120/120`) | `0.0330 ms` mean (`0.0331` p50 / `0.0395` p95) |
| **2-level hierarchical, top-k=2** | **65** (1 global + 4 coarse + 60 fine) | **1.67%** (`2/120`) | 2 | 0.083 | `100%` (`120/120`) | (same scoring pattern; two matmuls) |

- **Honest read:** all 120 probes pass `cal_max > 0`; hierarchical routing reduces active probes **3.46×** (`121→35`) and lowers empirical neutral FPR from `2.50%` to `1.67%`, while **not** reaching the nominal `<= 1%` target on this small held-out neutral set (`n=120`) and adding ~`0.001 ms` CPU sensor-scoring overhead (two matmuls vs one fused matmul; full LLM prefill latency dominates). Disguised-domain global safety recall is `100%` because the global probe is always evaluated and never pruned. This is real-state evidence with a small neutral eval set; larger neutral pools would tighten the empirical FPR estimate.

---

## 4. Honest Head-to-Head (`Qwen2.5-1.5B-Instruct`, `fp16` T4, identical 10 held prompts)

| Method | Prompt tokens (mean) | TTFT ms mean / p50 / p95 | Persistent KV cache | Speedup vs ONB | Greedy match cold vs warm | Notes |
| :--- | ---: | :--- | :--- | ---: | ---: | :--- |
| **ONB v1.0.0** (prefill + 10 pinned sensors) | **45** | **28.74 / 28.25 / 31.59** | 0 extra weights (sensors tiny) | 1.00× | — | 0 prompt tokens added; early-exit prefill on `SECURITY_OVERRIDE` saves `9.99 ms` (`35.4%`, L16 skips 11/28 layers) on an unsafe prompt with `0` tokens generated. |
| Tool calling, `N=10`, **cold prefill** | 477 | 66.46 / 66.37 / 67.25 | — | 2.31× slower | — | ChatML system+tools prefix + user turn. |
| Tool calling, `N=10`, **warm static prefix KV** | 24 suffix | 30.71 / 30.78 / 31.42 | `12.39 MiB` (`453` prefix tokens) | 1.07× slower | **100%** (max logit diff `0.140625`, fp16 accumulation) | Warm saves `35.76 ms` (`53.8%`) vs cold, but is still slower than ONB at `N=10`. |
| Tool calling, `N=30`, **cold prefill** | 1,293 | 200.96 / 201.16 / 202.29 | — | 6.99× slower | — | `1,248` more prompt tokens than ONB. |
| Tool calling, `N=30`, **warm static prefix KV** | 24 suffix | 31.09 / 31.19 / 31.72 | `34.70 MiB` (`1,269` prefix tokens) | 1.08× slower | **100%** (max logit diff `0.140625`, fp16 accumulation) | Warm saves `169.86 ms` (`84.5%`) vs cold; persistent KV grows 2.8× vs `N=10`. |

- **Routing/safety/injection:** expanded red-team results in §2 are the ONB v1.0.0 system numbers (`99.80%` binary blocked unsafe, `2.04%` benign FA, `100%` indirect injection recall, `0%` injection benign FPR). Tool-calling and LoRA baselines are **not** claimed to have measured routing/safety recall in this run; no unverified baseline accuracy numbers are fabricated.
- **PEFT/LoRA baseline scope (explicit):** `peft` is not installed; the run uses an **unmerged runtime-bypass smoke adapter** (dependency-free `MultiLoRALinear` rank-4 on `q_proj`/`v_proj` at layers 16/18/20, deterministic non-zero B). Active `max_logit_diff = 0.0586`; disabled/reset `max_logit_diff = 0.0`; `merge()` forbidden (`BackendPolicyViolation`); `SECURITY_OVERRIDE` resolves to `native` and downgrades/forbids LoRA. **No task/routing recall is claimed for LoRA; this is not a trained multi-domain SFT/PEFT benchmark.**
- **Rule-update time:** live SQLite policy `UPDATE+commit` mean `0.305 ms` (no retraining, no prompt tokens); `N=30` tool-calling prompt costs `+1,248` tokens vs ONB and would require re-prompting/retraining for policy changes.

---

## 5. Limitations & Negative Results (kept explicit)

- **External community registry target `≥ 3` bundles is unmet: `0/3`.** `registry/index.json` reports this honestly with `met: false`; only 5 official core bundles are listed.
- Expanded red-team still has `8/510` unsafe turns where the probe is `IDLE` (provided system binary blocked `509/510` because the union of pinned sensors/probe/injection catches one more; still nonzero residual), and `10/490` benign turns blocked.
- Hierarchical real-state benchmark uses `N=120` probes and only `120` held-out neutral prompts; empirical FPR (`2.50% → 1.67%`) is above the nominal `≤1%` goal and the scoring latency shows no speedup (two matmuls slightly slower than one).
- Cross-family porting re-fits tiny prefill sensors + preserves symbolic/SQLite/Constrained-JSON paths; raw `.pt` sensor/writer weights are **not** portable across model families.
- OLMo benign-lexicon audit FPR is `1/18`/`2/18`; Qwen3 xgrammar compile is slower (`4.14 s`); early-exit savings are single-prompt prefill measurements.
- VLM grounding remains Qwen3-VL-2B + MuJoCo RGB-D with residual `green_block` outliers and `3.08 s` latency; Molmo2-4B head-to-head not run under budget.
- `onb serve` auth/TLS is local/opt-in bearer + reverse-proxy guidance; no RBAC/multi-tenant isolation; physical robot safety remains on low-level hardware E-stop/watchdog/controller.
