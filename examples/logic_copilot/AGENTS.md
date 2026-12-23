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
  categories <= 10, entities <= 120, clauses <= 128, nesting <= 2; `QF_LIA`
  only (reject quantifiers, nonlinear arithmetic, unbounded strings).
- **AST schema:** `source_clue` must be the first property in every constraint
  object; supported atomic ops + shallow combinators; keep XGrammar precompile
  and padded-vocab bitmask tests green (`onb serve`).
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
