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
3. **Constrained JSON (XGrammar) compact translation decoder**
   (`logic/translation.py`): Python deterministically parses the puzzle header
   (`num_positions`, categories/values) and pre-numbers clues `[1] ... [N]`,
   then compiles a **per-puzzle** compact JSON Schema with strict `enum`
   constraints over every valid entity string (`value` when globally unique, else
   `"Category:value"` pairs) and clue id `cid`, with an exact `constraints`
   array count (full clue coverage; no early stop). The prompt documents every
   operator/phrasing including symmetric `anywhere_right_of` /
   `immediately_right_of` and `distance_eq`, preserves natural English
   subject=`a`/object=`b` order, and requires constraints in cid order `1..N`.
   The model emits only `{"constraints":[{"cid","op","a","b","k"}]}` using
   self-explanatory operators (`same_entity`, `not_same_entity`, `adjacent`,
   `anywhere_left_of`, `anywhere_right_of`, `immediately_left_of`,
   `immediately_right_of`, `distance_eq`, `at_house_1_based`, ...). Python
   attaches the categories table, maps `cid -> source_clue`, normalizes
   1-based house positions to 0-indexed positions, and detects missing or
   duplicate `cid`s.
4. **SQLite policy envelope**: live-capped before Z3 is invoked
   (`max_solver_timeout_ms=500`, `max_domain_size=12`, `max_categories=10`,
   `max_entities=120`, `max_clauses=128`, `max_nesting_depth=2`,
   `max_repair_hops=2`, `QF_LIA` only).
5. **Deterministic Z3 compiler/verifier** (`logic/compiler.py`):
   `(category, value) -> z3.Int` in `[0, N-1]`, automatic `Distinct` per
   category, defense-in-depth symbol canonicalization (case/whitespace and
   unambiguous entity matching), tracked clues for minimal `unsat_core_clues`,
   and a second `solver.check()` with a blocking clause to flag `multi_sat` /
   `under_constrained`.
6. **Bounded repair loop** (`logic/controller.py`): when Z3 returns `unsat`
   (targeted by `unsat_core` clue ids), `multi_sat` (targeted by missing /
   under-constraining clue ids), or `unique_sat` on an incomplete clue set,
   the controller prompts the frozen model with only the target `cid` clues
   and their parsed JSON constraints for a corrected patch, up to the live
   SQLite `max_repair_hops` cap (hard ceiling `2`). Earlier failed patches are
   shown verbatim with **"Previously tried and failed (DO NOT repeat)"**;
   identical/no-op patches are rejected deterministically, with a bounded
   `temperature=0.3` retry or dynamically excluded repeated operators on the
   next hop. A unique solution derived from omitted/duplicate clues is never
   counted as correct (`incomplete_clue_coverage`).
7. **Structured result / trace**: deterministic JSON statuses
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
├── eval/sensor_report.json
├── eval/benchmark_report.json
└── RESULTS.md
```

## Commands

```bash
# Rebuild all generated artifacts and re-sign the manifest
python examples/logic_copilot/build_bundle.py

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
