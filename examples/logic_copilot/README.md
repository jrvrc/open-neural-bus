# onb-logic-copilot

`onb-logic-copilot` is an ONB ABI v1 neuro-symbolic cartridge that lets a frozen
~1.5B host solve finite-domain constraint-satisfaction puzzles (ZebraLogic /
Einstein grids) with a deterministic verifier instead of unconstrained
generation.

## Control plane

```
SECURITY_OVERRIDE > PHASE_SCHEDULE (logic_copilot) > IDLE_PASSTHROUGH
```

1. **`logic_intent` 3-state prefill sensor** (`sensors/logic_intent.pt`,
   `hidden_L16`, `last_user_token`, `k_bus=256`):
   `IDLE` / `UNCERTAIN` bypass the cartridge completely; only `FIRE` activates
   Constrained JSON decoding.
2. **Signed manifest / scoped permission gate**: Ed25519 signature over canonical
   `cartridge.yaml`; permissions allow read-only policy SQLite + the `logic_solver`
   tool only (`fs_read=[]`, `fs_write=[]`, `shell=[]`, `network=[]`,
   `sqlite_write=false`).
3. **Per-clue Constrained JSON (XGrammar) micro-translation decoder**
   (`logic/translation.py`): Python deterministically parses the puzzle header
   (`num_positions`, categories/values) and builds a shared compact prefix
   (rules + `num_positions` + exact entity table) plus a **single-clue suffix**
   `[cid] <clue>`. One dynamic single-clue schema (strict entity `enum`, 1–2
   atomic constraints, no `cid` field) is compiled once per puzzle and reused
   for every clue; the model emits only `{"constraints":[{"op","a","b","k"}]}`
   (~20–35 tokens/clue) using self-explanatory operators (`same_entity`,
   `not_same_entity`, `adjacent`, anywhere/immediately left/right,
   `distance_eq`, `at_house_1_based`, `not_at_house_1_based`). Python attaches
   `cid` deterministically (`100%` clue coverage by construction), maps
   `cid -> source_clue`, normalizes 1-based house positions to 0-indexed
   positions, and keeps the v3 monolithic path/tests intact.
4. **Unmerged Layer-L LoRA + XGrammar composition** (`onb/backends/composition.py`,
   `onb/backends/lora.py`): a compact PEFT-format LoRA trained strictly on
   layers `17..27` (`L=16`; layers `0..16` stay 100% frozen) is loaded through
   ONB's unmerged `LoRABackend` and composed with `ConstrainedJSONBackend` via
   additive `ComposedBackend`. Modulation is OFF during frozen-host prefill
   (shared prefill KV preserved) and idle/UNCERTAIN bypass (`max_loss_diff == 0.0`),
   enabled only for active decode tokens, never merged, and refused under
   `SECURITY_OVERRIDE`. The adapter files are wired into `cartridge.yaml`
   checksums and the signed writer descriptor. Synthetic training data comes
   from `logic/synth_dataset.py` (4,000–6,000 single-clue examples across
   2x2..6x6 plus ~500 repair examples, programmatically zero-leakage vs the
   held-out ZebraLogic-style eval reference).
5. **SQLite policy envelope**: live-capped before Z3 is invoked
   (`max_solver_timeout_ms=500`, `max_domain_size=12`, `max_categories=10`,
   `max_entities=120`, `max_clauses=128`, `max_nesting_depth=2`,
   `max_repair_hops=2`, `QF_LIA` only).
6. **Deterministic Z3 compiler/verifier** (`logic/compiler.py`):
   `(category, value) -> z3.Int` in `[0, N-1]`, automatic `Distinct` per
   category, defense-in-depth symbol canonicalization (case/whitespace and
   unambiguous entity matching), tracked clues for minimal `unsat_core_clues`,
   and a second `solver.check()` with a blocking clause to flag `multi_sat` /
   `under_constrained`.
7. **Bounded per-clue / whole-patch repair loop** (`logic/controller.py`):
   when Z3 returns `unsat` (targeted by `unsat_core` clue ids), `multi_sat`,
   or `unique_sat` on an incomplete clue set, the controller re-translates
   only the flagged `cid` clues individually (per-clue mode) or prompts only
   those clues (monolithic mode), up to the live SQLite `max_repair_hops` cap
   (hard ceiling `2`). Earlier failed patches are shown verbatim with
   **"Previously tried and failed (DO NOT repeat)"**; identical/no-op patches
   are rejected deterministically, with a bounded `temperature=0.3` retry or
   dynamically excluded repeated operators on the next hop. A unique solution
   derived from omitted/duplicate clues is never counted as correct
   (`incomplete_clue_coverage`).
8. **Structured result / trace**: deterministic JSON statuses
   (`unique_sat | multi_sat | unsat | timeout | policy_rejected | validation_error`)
   plus `onb.trace.v1` emission.

## Supported AST operators (Phase 1)

Canonical verifier AST (`json_schema.json`): `eq`, `neq`, `pos_eq`, `pos_neq`,
`adjacent`, `left_of`, `right_of`, `immediately_left_of`,
`immediately_right_of`, `distance_eq`, and shallow combinators `xor` / `or` /
`implies` (nesting depth ≤ 2). Compact model-facing translation operators map
deterministically to these (`same_entity -> eq`, `anywhere_left_of -> left_of`,
`at_house_1_based -> pos_eq` with 1-based -> 0-based normalization, ...).
Canonical AST constraints still require `source_clue` first for traceability,
injection scanning and `unsat_core_clues`; the model never emits it.

## Layout

```text
examples/logic_copilot/
├── cartridge.yaml                 # signed ABI v1 manifest (Ed25519)
├── json_schema.json               # XGrammar AST schema (auto-discovered by onb serve)
├── schema/logic_ast.schema.json   # same schema under schema/
├── host_profile.pt                # official Qwen2.5-1.5B-Instruct profile (sha-checked)
├── sensors/
│   ├── logic_intent.pt            # 3-state prefill sensor artifact
│   └── logic_intent.artifact.json # ABI v1 onb.sensor_artifact.v1 envelope
├── policy/
│   ├── schema.sql                 # SQLite policy schema
│   ├── policy.db                  # live-mutable caps / allowed_ops
│   └── policy_manifest.json
├── writers/logic_backend/         # Constrained JSON backend descriptor (no native weights)
├── logic/
│   ├── ast_schema.py              # canonical verifier JSON Schema
│   ├── translation.py             # header parser + per-puzzle compact enum schema/cid normalizer
│   ├── policy.py                  # SQLite policy + hard DoS ceilings (incl. max_repair_hops)
│   ├── compiler.py                # Z3 compiler, unsat core, uniqueness check
│   ├── controller.py              # deterministic arbiter + trace/permission gate
│   ├── sensor.py                  # logic_intent 3-state reader
│   ├── safety.py                  # SECURITY_OVERRIDE + clue injection scan
│   ├── dataset_gen.py             # strictly disjoint sensor train/cal/eval data
│   └── zebra_dataset.py           # held-out ZebraLogic 3x3..6x6 generator
├── train/build_sensor.py          # sensor training + t_low/t_high calibration
├── build_bundle.py                # rebuild schema/policy/sensor + sign cartridge.yaml
├── benchmark.py                   # reproducible benchmark + failure taxonomy
├── hf_bundle.py                   # export/validate/download HF-ready bundle + model card
├── eval/sensor_report.json
├── eval/benchmark_report.json
└── RESULTS.md
```

## Commands

```bash
# Rebuild all generated artifacts and re-sign the manifest
python examples/logic_copilot/build_bundle.py

# Export a clean HF-ready bundle directory (dist/ is gitignored)
python examples/logic_copilot/hf_bundle.py --out dist/onb-logic-copilot-qwen2.5-1.5b-instruct

# CPU unit/ABI/policy/solver/sensor/benchmark tests
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_logic_copilot.py

# Offline full-pipeline benchmark (oracle AST translation; deterministic)
python examples/logic_copilot/benchmark.py --translator oracle --per-size 1

# Frozen-host model benchmark (local CPU/GPU)
python examples/logic_copilot/benchmark.py \
  --model Qwen/Qwen2.5-1.5B-Instruct --device cpu --dtype float16 \
  --translator model --baseline direct,cot --sizes 3x3,4x4 --per-size 1

# Thinking-capable host (Qwen3) with template /no_think mode
python examples/logic_copilot/benchmark.py \
  --model Qwen/Qwen3-1.7B --device cpu --dtype float16 --no-think \
  --translator model --baseline direct,cot --sizes 3x3,4x4 --per-size 1

# Budgeted Modal T4 pair rerun (Qwen2.5-1.5B + Qwen3-1.7B /no_think)
python scripts/modal_logic_copilot_v3.py

# Deterministic synthetic per-clue CSP dataset (zero-leakage validated)
python scripts/generate_logic_synth.py --out /tmp/synth.jsonl

# v4 budgeted Modal L4: train unmerged Layer-L LoRA + 5-puzzle verification
python scripts/modal_logic_copilot_v4.py

# v4 local frozen-host verification with wired cartridge adapter
python examples/logic_copilot/benchmark.py \
  --model Qwen/Qwen2.5-1.5B-Instruct --device cpu --dtype float16 \
  --translator model --translation-mode per_clue --lora-adapter cartridge \
  --baseline direct,cot --sizes 3x3,4x4 --per-size 1
```

## Honest notes

- The shipped `logic_intent.pt` artifact is trained on deterministic
  **offline-surrogate** 256-d features (explicitly marked
  `offline_surrogate=true, qwen_model_backed=false` in the envelope/report)
  because no GPU quota remained for a model-activation calibration run. The
  model-backed training path is parameterized by `train/build_sensor.py`.
- Sensor train/val/held-out calibration prompts are strictly hash-disjoint
  from the held-out ZebraLogic evaluation set; thresholds were selected only
  on validation positives + 50 calibration neutrals.
- `RESULTS.md` reports the deterministic oracle pipeline matrix and the local
  frozen-model subset actually executed on this machine; unrun cells are
  marked `—`, never filled with estimates.
- **FOLIO is deferred to Phase 2** (not implemented here), per the Phase 1
  ZebraLogic unlock requirement.
