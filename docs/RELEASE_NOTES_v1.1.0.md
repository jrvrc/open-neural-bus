# ONB v1.1.0 Release Notes (Published 2026-12-24)

**Released:** merged to `main` (feature commits `a1f94eb`, `0c5257d`, version bump `3ac8917`, README/release-notes sync commit), annotated tag `v1.1.0` updated to the release commit, GitHub release **`v1.1.0`** published 2026-12-24. Package/runtime metadata synced to `1.1.0` (`pyproject.toml`, `onb/__init__.py`, `onb/serve_runtime.py`, `onb/server.py`). PyPI `open-neural-bus==1.1.0`, HF bundle tags and Space runtime mirror redeployments were **not** performed (PyPI/Space runtime remains `1.0.1`).

**Date prepared / released:** 2026-12-24

## 1. Standardized 5-plane runtime contracts (`L_fork`-safe)

- **Plane 1 — Frozen trunk + `onb.fork.v2` (`onb/fork.py`):** single universal cache `KV[0..L_fork]`, multi-layer sensor taps `<= L_fork` (Qwen2.5-1.5B: `hidden_L12_L20_avg` taps `[12, 20]`, `L_fork = 20`), `tau_grid = (0.60, 0.73, 0.86, 0.96)` resolved per host (28 layers → `[16, 20, 24, 26]`), `canon_proj`, `inputs_embeds` entry, strict modulator layers `> L_fork`, and explicit legacy v1 overlap (`17..20`, `prefill_lora_off_required`) requiring frozen prefill (LoRA OFF) + completed sensor taps before decode activation.
- **Planes 2 & 4 — Pre-decode grounding + post-decode sanity firewall (`onb/grounding.py`, `onb.grounding.v1`):** `scatter_and_extract()` / `sanity_gate()` contract with typed errors `grounding_fail`, `bounds_fail`, `coverage_fail`, deterministic `blame_ids`, and zero-cost `PassThroughGrounding`.
- **Plane 2 — Schema templates (`onb/backends/constrained_json.py`, `onb.schema.v2`):** `SchemaTemplate` static skeleton + `$onb_slot` dynamic binding, verified `sort_keys=False` property-order invariant, and order-preserving schema cache key/hash (`order_preserving_schema_hash`); legacy sorted `schema_hash` retained for v1 compatibility.
- **Plane 3 — Composable execution (`onb/backends/composition.py`):** orthogonal `ModulatorHandle` (`NativeWriterBackend` multi-tap `tau_taps`, `LoRABackend` `scope="upper_layers_only"`, `modulator_mode="decode_only"`, extensible `available_modulator_modes=("decode_only", "activated_lora")`) × `DecodeConstraint` (`StaticXGrammar` / `DynamicXGrammar`), direct-decode fast path when tool/grounding is absent or no-op.
- **Plane 5 — Tool boundary, non-destructive governor, signed sync, trace v2:**
  - `onb.tool.v1` (`onb/tool.py`): `SymbolicTool` / `ToolOutcome` `{status, blame_ids, facts_json, diagnostics}`.
  - `onb.blackboard.v1` (`onb/blackboard.py`): `SQLiteGovernor` tables `jobs / attempts / verified_facts`, `max_hops`, duplicate-patch `dedup`, `suspect_filter`, `rollback_on_regress`, Ed25519 capability verification.
  - `onb.sync.v1` (`onb/sync.py`): signed portable JSON packet export/import, tamper rejection, idempotent merge.
  - `onb.trace.v2` (`onb/trace.py`, `onb/abi.py`, `specs/abi-v1/trace_event_v2.schema.json`): additive spans `fork`, `grounding`, `modulator`, `constraint`, `tool`, `rollback`, `sync`; v1 remains default/valid.
- **Logic Copilot migration:** `translation.py` uses `SchemaTemplate`; `logic/grounding.py` adds `LogicGrounding`; `compiler.py` adds `LogicSolverTool`; `controller.py` wires grounding/tool/governor with commit-rollback/dedup/suspect filter; `benchmark.py` binds the legacy v1 fork descriptor for the shipped v6 adapter (`layers 17..27`, `sensor_max_layer=20`). Cartridge checksums, adapter files, and v7.1 artifacts were preserved untouched.

## 2. Logic Copilot full 1,000-puzzle `ZebraLogicBench` `grid_mode` certification (preserved v7.1 artifacts)

**Setup:** all `1,000` public `allenai/ZebraLogicBench` `grid_mode` test puzzles (`25` grid sizes `2x2..6x6` × `40` each), frozen in `examples/logic_copilot/eval/zebralogic1000_split.json` (SHA-256 `9080d92f52cfc838d7bcab1cbeba90c03c1d7a142c80c556b1016299fccadb93`; the frozen 100 split is an exact subset). Frozen `Qwen/Qwen2.5-1.5B-Instruct` `bfloat16` on Modal L4 with the saved v6 unmerged Layer-L LoRA (`rank 16`, layers `17..27`, `merged_seen=false`, `prefill_disabled_verified=true`), `sort_keys=False` per-clue XGrammar decoding, Z3 QF_LIA under SQLite policy caps (`max_repair_hops <= 2`, timeout `<= 500 ms`), and v7.1 Scatter `[M]` batched initial decoding + batched suspect-targeted repair. Certification artifacts were committed at `e4c9bff` (run code at `126c245`); no retraining occurred for v7.1.

| Metric | Verified result |
| :--- | ---: |
| Full `grid_mode` accuracy | **`886/1,000` (`88.6%`)** |
| Clue exact match (final) | **`10,209/10,388` (`98.28%`)** |
| Clue exact match (initial) | `10,206/10,388` (`98.25%`) |
| Small (`n=320`) | `311/320` (`97.2%`) |
| Medium (`n=280`) | `265/280` (`94.6%`) |
| Large (`n=200`) | `172/200` (`86.0%`) |
| X-Large (`n=200`) | `138/200` (`69.0%`) |
| Failure taxonomy | `correct 886`, `under_constrained 54`, `unsat 50`, `wrong_solution 10` |
| Repair | `148` hops across `95` cases, max `2`; `4` clues fixed (`4` puzzles rescued to correct `unique_sat`); `1` strict degraded clue (`0.01%`) |
| Latency | eval phase `2,006.42 s` (`33.44 min`, **`2.01 s/puzzle`**; mean case wall `1,968.8 ms`) |
| Modal L4 spend | **`$1.69`** (v7 task total `$1.90` vs `$1.85` cap; `+$0.05` overrun disclosed; all apps stopped) |

- **Zero leakage:** `0` clue-string overlap, `0` full entity-set overlap, `0` prompt overlap with the 10,800-example synthetic corpus/dev-5; honest note: `4` generic birthday month value tokens (`feb`, `jan`, `mar`, `may`) overlap at the value-pool level, with no clue/entity-set/prompt overlap.
- **Measured baselines:** Direct `0/100` (`0.0%`) and CoT `0/25` (`0.0%`, stratified 1-per-size subset) on the identical frozen split (v4/v5; not re-spent on all 1,000 due to budget).
- **Why not regex + Z3?** ZebraLogic clues are templated, so benchmark-specific regex parsing would not demonstrate general neural `NL → AST` autoformalization. ONB uses zero benchmark regexes: the frozen 1.5B model emits constrained JSON ASTs behind the grounding/schema/tool firewalls, and Z3 verifies uniqueness/satisfiability semantically.
- **Honest caveat (v7.1):** the single strict per-clue degraded clue is a semantically symmetric `same_entity` operand-order swap on already-unsolved `wrong_solution` puzzle `lgp-test-6x6-5`; **`0` solved-puzzle regressions**.

## 3. 25-puzzle GPU parity smoke on the refactored 5-plane runtime

**Setup:** deterministic 1-per-size subset (`2x2..6x6`, `25` puzzles; lexicographically first recorded v7.1 `puzzle_id` per size; `258` clues, `21` solved, `4` repair cases / `7` repair hops) from `examples/logic_copilot/eval/benchmark_zebralogic1000_v7_qwen2.5_1.5b_lora_modal.cases.jsonl`. Same frozen `Qwen/Qwen2.5-1.5B-Instruct` `bfloat16` + saved unmerged v6 LoRA (`rank 16`, layers `17..27`, no retraining) on Modal L4 through the refactored 5-plane runtime; explicit Modal Volume checkpoint `/out/logic_copilot_smoke25_v11/checkpoint.jsonl` (never `/tmp`); raw report `examples/logic_copilot/eval/smoke25_5plane_parity_modal.json`.

| Verification | Result |
| :--- | ---: |
| Puzzle outcome parity vs recorded v7.1 cases | **`25/25`** (`21/25` solved identical; status/failure/repair history/translation meta/solutions) |
| Clue-by-clue parity (raw JSON / constraints / clue outcomes) | **`258/258`** each; token counts equal `25/25` |
| Fork/LoRA ordering (`onb.fork.v2`) | `L_fork=20`, taps `[12, 20]`, legacy v1 overlap `17..20`, `prefill_disabled_verified=true`, `merged_seen=false`, layers `17..27`, rank `16` |
| Idle bypass invariants | `max_loss_diff=0.0`, `max_logits_abs_diff=0.0` (`0.000000%` drift), `0/500` idle FIRE (`IDLE 494`/`UNCERTAIN 6`), sensor held-out positive recall `1.000` (`60/60`) |
| `onb.trace.v2` | `32` records (`25` turn + `7` spans covering `fork/grounding/modulator/constraint/tool/rollback/sync`), all validated with `jsonschema` against `specs/abi-v1/trace_event_v2.schema.json` |
| `onb.sync.v1` | Real `SQLiteGovernor` state (`jobs=4`, `attempts=21`, `verified_facts=8`): Ed25519 signed packet verify + idempotent import round-trip exact; tampered and unsigned packets rejected |
| Wall / spend (task cap `<= $0.25`) | `85.81 s` (`1.43 min`; eval phase `68.52 s`, model load `10.36 s`) → **`$0.07`** successful-run ledger + `$0.02` conservative failed-attempt ledger = **`$0.09`** task total; user-confirmed `$4.00` before → remaining `~$3.91`; all Modal apps stopped |

- **Honest diagnostic note:** `24/25` `unsat_core_clues` lists matched exactly; on already-unsat `lgp-test-5x6-0`, Z3 5.5.0 returned a different valid minimal core (`18` clue sentences vs recorded `13`) while `status=unsat`, all `21` clue outcomes, `2` repair hops, and tokens matched exactly. Both cores verify `unsat`, and repeated identical local solves with `z3-solver 5.5.0` produced 4 distinct valid cores in 10 calls; core selection is nondeterministic solver diagnostic output, not an outcome regression. `0` solved-puzzle or clue regressions.
- **Process notes (honest):** two pre-GPU/pre-model attempts failed locally/early (one image snapshot aborted by a docs edit during build with `0` tasks; one container path bug before model load), logged conservatively at `$0.00` + `$0.02`; the successful attempt is the `$0.07` run above. No retraining and no full-1,000 rerun occurred.

## 4. Compatibility, invariants, and tests

- **Local CPU suite on branch:** **`704 passed, 2 skipped`** (691 existing + 13 new standardized-contract tests in `tests/test_standardized_5plane_architecture.py`, plus golden v7.1 parity fixture), re-run after the release-prep code change (`preloaded_controller` hook). `py_compile` clean.
- **Preserved `v1.0.0` backward compatibility:** frozen ABI v1 schemas/validators, signed cartridge manifest/checksums/permissions, `SECURITY_OVERRIDE` priority/fail-closed behavior, idle passthrough, SQLite policy caps, `onb.trace.v1` default/validation, legacy `v0.7.1`–`v0.9.1` artifacts, and existing cartridges/backends remain intact.
- **Idle invariants (v7.1 certification and GPU smoke):** `max_loss_diff = 0.0`, `max_logits_abs_diff = 0.0` (`0.000000%` drift), `0/500` idle FIRE (`0.0%` FP; `IDLE 494`, `UNCERTAIN 6`), sensor held-out positive recall `1.000` (`60/60`), unmerged LoRA `merged_seen=false`, `prefill_disabled_verified=true`.
- **No adapter retraining / no merged weights** for this task; saved v6 LoRA adapter bytes unchanged (SHA-256 pinned in smoke script).

## 5. Registry status (`onb-logic-copilot`)

`registry/index.json` was inspected and left unchanged at its frozen `onb.registry.v1` v1.0.0 state (`5` official core bundles, `0` external community; validator PASS, existing registry test PASS). The Logic Copilot manifest truthfully declares `bundle_id: logic_copilot` and short `revision: 36bdc1f`, whereas the frozen v1 validator requires a full 40-character lowercase hex revision and a `bundle_id` matching the signed manifest; adding it would fail `validate_registry_index.py` (confirmed on a temporary candidate copy) or require editing the signed `cartridge.yaml`/checksums, which would violate artifact-preservation requirements. No fabricated external entry or count change was made.

## 6. Release checklist (requires explicit user approval)

- [x] 5-plane contracts implemented and logic copilot migrated with golden parity
- [x] Full 1,000-puzzle v7.1 metrics preserved and documented
- [x] 25-puzzle GPU parity smoke completed on the refactored runtime: `25/25` puzzle outcomes, `258/258` clues, invariants/trace/sync pass; `$0.09` total task spend (`<= $0.25`) (see §3)
- [x] README relative links/images audited (`35` checked, `0` missing; includes `docs/onb-architecture.png`, `examples/logic_copilot/RESULTS.md`, `specs/abi-v1/trace_event_v2.schema.json`); architecture PNG `2560×2130` valid; `git merge-tree --write-tree main HEAD` exits `0` (clean)
- [x] Registry validator PASS; no unsupported schema changes
- [x] **User approval to merge `exp/onb-5plane-architecture` into `main`, tag `v1.1.0`, push, and create GitHub release** — performed 2026-12-24
- [x] Package version metadata bumped to `1.1.0` (`pyproject.toml`, `onb/__init__.py`, `onb/serve_runtime.py` health/FastAPI metadata, `onb/server.py` FastAPI metadata) to match tag `v1.1.0`
- [x] GitHub release `v1.1.0` published; README runtime version synced to `v1.1.0`
- [ ] PyPI `v1.1.0` publish / HF bundle tags / Space runtime redeploy (not performed; PyPI and Space runtime mirrors remain on `1.0.1` until separately approved)

**Verdict:** **Released** — merged to `main`, annotated tag `v1.1.0`, GitHub release published 2026-12-24; package/runtime metadata `1.1.0` synced. PyPI/HF/Space publication remains separate and was not performed.
