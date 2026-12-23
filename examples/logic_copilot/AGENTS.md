# AGENTS.md — ONB Logic Copilot (`onb-logic-copilot`)

## Role & thesis
Neuro-symbolic finite-domain constraint cartridge for frozen ~1.5B ONB hosts:
`logic_intent` prefill sensor -> Constrained JSON (XGrammar) AST translation ->
deterministic QF_LIA Z3 verifier under a live SQLite policy envelope.

## Non-negotiable invariants
- **Priority:** `SECURITY_OVERRIDE > PHASE_SCHEDULE > IDLE_PASSTHROUGH`.
  Global safety / prompt-injection payloads (including inside `source_clue`)
  always block before any solver/tool invocation.
- **Idle bypass:** `IDLE` and `UNCERTAIN` sensor states never activate a backend;
  logits are returned bit-for-bit untouched (`max_loss_diff = 0.0`, `0.0%` PPL
  drift), and shared prefill KV cache reuse is preserved.
- **Scoped permissions:** signed Ed25519 `cartridge.yaml`; no fs/shell/network;
  SQLite is read-only policy; only `logic_solver` tool allowed; `max_steps = 4`.
- **SQLite DoS envelope enforced before Z3:** timeout <= 500 ms, domain <= 12,
  categories <= 10, entities <= 120, clauses <= 128, nesting <= 2,
  `max_repair_hops <= 2`; `QF_LIA` only (reject quantifiers, nonlinear
  arithmetic, unbounded strings).
- **AST schemas:** canonical verifier AST keeps `source_clue` first in every
  constraint object; the model-facing translation schema is per-clue
  (`{"constraints":[{"op","a","b","k"}]}`, strict entity-value/entity-pair
  enums, 1–2 atomic constraints, `cid` attached deterministically in Python
  for 100% clue coverage by construction) with the v3 monolithic schema kept
  backward-compatible; normalized deterministically before validation. Keep
  XGrammar precompile and padded-vocab bitmask tests green (`onb serve`).
- **Unmerged LoRA + XGrammar composition:** additive `ComposedBackend`
  separates modulation (`LoRABackend`, PEFT-format unmerged adapter, layers
  `L+1..N` = `17..27` on the 28-layer host, never merged) from logits
  constraint (`ConstrainedJSONBackend`); modulation is forced OFF during
  frozen-host prefill and idle bypass (`max_loss_diff == 0.0`), enabled only
  for active decode, refused under `SECURITY_OVERRIDE`, and wired via signed
  `cartridge.yaml` checksums + writer descriptor. Keep existing ABI v1
  backends/cartridges/trace v1 and `.nmod` writer specs unbroken.
- **Synthetic data discipline:** synthetic per-clue/repair training data comes
  only from `logic/synth_dataset.py` with category/entity pools disjoint from
  the held-out ZebraLogic-style eval reference and programmatic zero-leakage
  assertions; never tune on the 5 held-out eval puzzles.
- **Repair loop:** bounded by live SQLite `max_repair_hops` (hard ceiling 2),
  targets only conflicting/missing/duplicate `cid` clues from
  `unsat_core`/`multi_sat`/coverage guard, shows prior failed patches with
  "DO NOT repeat", rejects identical/no-op patches (temperature 0.3 retry or
  excluded repeated ops), records patch diversity, and re-runs the same
  policy-capped deterministic Z3 verifier. A `unique_sat` solution obtained
  with omitted/duplicated clues is never trusted (`incomplete_clue_coverage`).
- **Sensor split discipline:** train/validation/calibration/held-out prompts are
  hash-disjoint from the held-out ZebraLogic evaluation set; thresholds are
  calibrated only on validation positives + 50 calibration neutrals.
- **No gate fudging:** never tune on held-out eval items; report failure taxonomy
  honestly (`sensor_miss`, `schema_or_symbol_error`, `under_constrained`,
  `unsat`, `timeout`).

## Commands
```bash
python examples/logic_copilot/build_bundle.py
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_logic_copilot.py
python examples/logic_copilot/benchmark.py --translator oracle --per-size 1
python examples/logic_copilot/make_report.py
```
