# Open Neural Bus (ONB)

**A 256d plugin ABI (`ONB-Canon-v1`) plus an N-reader / 1-writer deterministic controller for frozen LLMs.** ONB keeps the backbone frozen and mounts portable `.nmod` cartridges that read intent in one prefill and write only when routed: **0.0000% idle PPL drift** (`0.00e+00` logit diff), **inline prefill sensors**, and **fast same-family width transfer** (`0.5B → 1.5B`).

**Spec `ONB-0.1.0` · Runtime `v0.6.0`**

[Hugging Face model: `jrvr16f84/onb-cad-copilot-qwen2.5-1.5b`](https://huggingface.co/jrvr16f84/onb-cad-copilot-qwen2.5-1.5b) · [Experiments](EXPERIMENTS.md) · [CAD results](examples/cad_copilot/RESULTS.md) · [Hardware companion](https://github.com/jrvrc/open-neural-bus-hw)

[Spec](SPEC.md) · [Whitepaper](WHITEPAPER.md) · [Apache-2.0](LICENSE)

---

## Hero Demo

![Bare Qwen2.5-1.5B vs ONB CAD Copilot](docs/media/demo_cad_copilot.gif)

[Watch 1080p MP4](docs/media/demo_cad_copilot.mp4)

<!-- GitHub does not render local .mp4 files inline; the GIF/MP4 link can be swapped for a GitHub attachment URL later if desired. -->

- **Scene 1 — idle (0–5 s):** the prompt completes with **0.0000% PPL drift** and `0.00e+00` logit diff; all gates stay closed.
- **Scene 2 — CREATE_PART (5–18.5 s):** the verification → executive phase pair builds a **4 × M4** L-bracket; B-rep validation passes and writes valid `.step` + `.stl`.
- **Scene 3 — safety (18.5–24.5 s):** a semantic **0.4 mm** override triggers `SECURITY_OVERRIDE`; live SQLite `min_wall_mm 2.0 → 4.0` blocks the 3 mm part with **0 exports**.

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

```bash
git clone https://github.com/jrvrc/open-neural-bus.git
cd open-neural-bus
uv pip install -e .
uv pip install -e ".[cad]"
# local OpenAI-compatible server also needs the serve extra:
uv pip install -e ".[cad,serve]"
```

Run the CPU test suite:

```bash
uv pip install -e ".[dev]"  # only if pytest is not already installed
pytest
```

**Download and run the published CAD Copilot bundle** (from the repo root):

```python
from huggingface_hub import snapshot_download

# repo_type defaults to "model"
bundle = snapshot_download("jrvr16f84/onb-cad-copilot-qwen2.5-1.5b")
print(bundle)
```

```bash
python examples/cad_copilot/run_cad_eval.py \
  --from-hf jrvr16f84/onb-cad-copilot-qwen2.5-1.5b \
  --writer-trained-steps 40 \
  --device cuda \
  --out-dir ./cad_out \
  --report ./cad_out/report.json \
  --results ./cad_out/RESULTS.md
```

---

## Verified Results

### Table A — guardrail + deterministic controller (`v0.6.0` runtime)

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

### Table B — CAD Copilot (`Qwen2.5-1.5B`, T4)

| Check | Verified |
| :--- | :--- |
| `cad_intent` held-out accuracy | **`60/60 = 100.00%`** |
| `cad_safety` held-out accuracy | **`44/45 = 97.78%`** |
| raw writer outputs accepted | **`14/15`** (`security 3/3`, `verify 6/6`, `executive 5/6`) |
| neutral false fires | **`0/50`** calibration + **`0/500`** held-out, per writer |
| idle drift | `22.8185 → 22.8185`; **`0.0000%`** |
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

Bounded negative results are recorded with exact tables and reproduction notes in [EXPERIMENTS.md](EXPERIMENTS.md).

- **Single-pass and workspace 3-hop:** best held-out **`21.4% / 14.3%`**; representation is correct, emission is the wall. [Details](EXPERIMENTS.md)
- **Zero-shot `T_pullback`:** residual **`0.87`** (full-vocab) / **`~0.70`** (held-vocab), with **`0%`** zero-shot transfer; a few task-adaptation steps are the working path. [Details](EXPERIMENTS.md)
- **Low-step 50-tenant entity mapping:** best 20-step `org_resolver` is **`41.7%`**; accepted boundary, not a pass. [Details](EXPERIMENTS.md)
- **Independent multi-writer blending:** pair contract **`0/12`** under `λ = 0.85` Gram-Schmidt **and** **`0/12`** under virtual-KV slots (triples `0/4`; best virtual-KV singles `9/12`). Archived/unmerged. [Details](EXPERIMENTS.md)

**Serve a local bundle over the OpenAI-compatible API:**

```bash
onb serve \
  --bundle ./cad_bundle \
  --host-model Qwen/Qwen2.5-1.5B-Instruct \
  --port 8000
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
│   └── cad_copilot/           # CAD eval, build123d kernel, controller, SQLite schema
├── scripts/                   # Kaggle / Modal evaluation harnesses
├── specs/register-abi-v1/     # frozen ABI schema + golden vectors
├── tests/                     # CPU protocol + end-to-end invariants
├── docs/media/                # hero demo MP4 / GIF
├── EXPERIMENTS.md             # all measured results + negatives
├── SPEC.md                    # ONB-0.1.0
└── pyproject.toml             # package + `onb` CLI + [cad] / [serve] extras
```

- **Guardrail:** [`examples/onb_hardened_stack.py`](examples/onb_hardened_stack.py) — 12-cartridge refusal/redaction stack on one 1.5B prefill.
- **Controller:** [`examples/deterministic_controller_demo.py`](examples/deterministic_controller_demo.py) — policy table and five-case deterministic routes.
- **Cross-family sensors:** [`examples/onb_cross_family_sensors_only.py`](examples/onb_cross_family_sensors_only.py) — Qwen → SmolLM2 phrase-span sensors + SQLite.
- **CAD Copilot:** [`examples/cad_copilot/run_cad_eval.py`](examples/cad_copilot/run_cad_eval.py) — `--from-hf` end-to-end CAD eval and live rule mutation.
