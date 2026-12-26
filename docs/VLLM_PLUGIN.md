# Out-of-Tree vLLM V1 Plugin (`open-neural-bus[vllm]`)

ONB ships a **zero-fork, pip-installable** vLLM V1 plugin exposing the
`onb.fork.v2` frozen-trunk / `L_fork` design on stock vLLM. The core package
never imports `vllm`; it stays an optional lazy dependency.

```bash
pip install "open-neural-bus[vllm]"
# or from a checkout
pip install -e ".[vllm]"
```

The `vllm` extra adds `vllm>=0.6.0`, `xgrammar>=0.1.10`, and
`cryptography>=42.0` (Ed25519 cartridge verification). Core CPU installs keep
working without any of them.

## Entry points

`pyproject.toml` registers two official vLLM V1 plugin entry points:

| Entry point group | Target | Purpose |
| :--- | :--- | :--- |
| `vllm.general_plugins` | `onb.vllm_plugin.model_plugin:register_onb_models` | Registers out-of-tree `ONBForCausalLM` model wrapper via `ModelRegistry.register_model` and registers `ONBLoRAResolver` via `LoRAResolverRegistry.register_resolver("onb_lora_resolver", ...)` when vLLM is present. |
| `vllm.logits_processors` | `onb.vllm_plugin.logits_processor:ONBLogitsProcessor` | Stateful persistent-batch logits processor: IDLE bypass, `SECURITY_OVERRIDE` immediate EOS, dynamic XGrammar. |

Official vLLM has no `vllm.lora.resolver` entry-point group; LoRA resolvers are
registered by a `vllm.general_plugins` callable. Set
`VLLM_ALLOW_RUNTIME_LORA_UPDATING=True` (or `1`) when using dynamic ONB
cartridge resolution by adapter name, as required by vLLM itself:

```bash
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=True
```

The plugin registration function is guarded by `try/except ImportError` and
remains importable/safe when `vllm` is not installed.

## Architecture: GPU worker hooks vs. host gateway

```
vLLM GPU worker (only ONB internal-state hooks)
├── ONBForCausalLM / ONBModelWrapper (model_plugin.py)
│   ├── frozen trunk 0 -> L_fork, LoRA OFF (prefix cache shared)
│   ├── ONBStepBuffers + ONBForkHook: static sensor taps <= L_fork
│   └── step-boundary arbitration -> ModulatorHandle (> L_fork)
├── ONBLogitsProcessor (logits_processor.py)
│   ├── per-request state carried across BatchUpdate add/remove/swap
│   ├── IDLE: exact logits object untouched (0.0 drift)
│   ├── SECURITY_OVERRIDE: EOS only at decode step 0 (0 content tokens)
│   └── onb.schema.v2: per-row XGrammar bitmask (sort_keys=False)
└── ONBLoRAResolver (lora_resolver.py)
    └── signed cartridge.yaml + adapter checksums + layer scope validation

Host / API process (never inside the GPU worker)
└── ONBGateway (gateway.py) wrapping vLLM LLM / AsyncLLM clients
    ├── Plane 2: onb.grounding.v1 scatter_and_extract -> batched generate
    ├── Plane 4: onb.grounding.v1 sanity_gate
    ├── Plane 5: onb.tool.v1 SymbolicTool outcomes
    ├── Plane 5: onb.blackboard.v1 SQLiteGovernor attempt/commit/rollback
    └── onb.trace.v2 spans (fork, grounding, modulator, constraint, tool, rollback)
```

Planes 2, 4, and 5 deliberately live in `gateway.py`, outside the GPU worker.
`onb/vllm_plugin/__init__.py` resolves public symbols lazily so importing the
model hook or logits processor does not pull grounding/tools/blackboard (or
`vllm`) into the worker process.

## Request configuration (`SamplingParams.extra_args`)

Per-request ONB fields are passed through vLLM's custom arguments:

| Key | Meaning |
| :--- | :--- |
| `onb_cartridge` | Cartridge identifier/path (`.nmod` or LoRA cartridge metadata). |
| `onb_schema_template` | Inline `onb.schema.v2` object schema or JSON string. May contain `{"$onb_slot": "name"}` markers. |
| `onb_entity_slots` | Mapping binding `$onb_slot` markers (e.g. entity enum lists for `a`/`b`) or replacing property enums. |
| `onb_override_action` | `"SECURITY_OVERRIDE"` forces immediate EOS at decode step 0 and forbids modulation. |

Behavior is determined per row in a mixed continuous batch `[B]`:

* **IDLE** (no ONB args / overridden ignored): the row is left byte-identical
  to stock vLLM. An all-IDLE step returns the exact input logits tensor
  (`max_logits_abs_diff == 0.0`).
* **SECURITY_OVERRIDE**: every non-EOS token is masked to `-inf`, so decode
  step 0 emits EOS with `0` content tokens; `> L_fork` modulation is skipped.
  Override wins even if a schema/cartridge is also supplied.
* **ACTIVE** (`onb_schema_template` present): a fresh per-request XGrammar
  matcher (or dependency-free builtin fallback when XGrammar is absent) enforces
  the bound schema. Schema compilation and cache keys use `sort_keys=False`, so
  property order such as `op, a, b, k` is preserved rather than alphabetized.

Example:

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="Qwen/Qwen2.5-1.5B-Instruct",
    enable_lora=True,
    logits_processors=["onb.vllm_plugin.logits_processor:ONBLogitsProcessor"],
)

schema = {
    "type": "object",
    "properties": {
        "op": {"type": "string", "enum": ["at_house_1_based", "distance_eq"]},
        "a": {"type": "string", "enum": {"$onb_slot": "a_entities"}},
        "b": {"type": "string", "enum": {"$onb_slot": "b_entities"}},
        "k": {"type": "integer", "minimum": 1, "maximum": 6},
    },
    "required": ["op", "a", "b", "k"],
    "additionalProperties": False,
}
sp = SamplingParams(
    max_tokens=64,
    temperature=0.0,
    extra_args={
        "onb_cartridge": "logic_lora",
        "onb_schema_template": schema,
        "onb_entity_slots": {
            "a_entities": ["red", "green", "blue"],
            "b_entities": ["dog", "cat", "fish"],
        },
    },
)
out = llm.generate(prompt, sp)
```

### Continuous batching / `update_state()`

`ONBLogitsProcessor` implements the vLLM V1 persistent-batch
`LogitsProcessor` interface (`update_state(batch_update)`, `apply(logits)`,
`is_argmax_invariant() == False`, `validate_params()`), processing
`removed -> added -> moved` (unidirectional moves and swaps) exactly as vLLM
describes. Each request owns an independent state object (including its own
grammar matcher and references to its token histories), so reordering slots
moves state with the request and replacement/removal discards it. No mask,
adapter, or grammar state is indexed by stale row position. The processor also
provides best-effort `add_request` / `apply_staged_writes` / optional
`metadata` support for newer Model Runner V2 vLLM builds.

## Prefix-cache preservation and CUDA-graph / `torch.compile` safety

* **Frozen `0 -> L_fork` trunk:** sensor taps (e.g. `hidden_L12_L20_avg` or
  `hidden_L16`) are read-only hooks on layers `<= L_fork`. No layer in the
  frozen prefix is edited.
* **LoRA OFF during prefill:** every modulator/`LoRA[> L_fork]` is disabled
  before the host forward. `ONBModelWrapper.prefill()` verifies this
  (`prefill_lora_off_verified`), so IDLE and active requests share identical
  `0..L_fork` KV/prefill semantics and upper-layer-only adapters can reuse the
  host-frozen prefill cache. Legacy v1 adapters whose layers overlap
  `<= L_fork` are rejected unless explicitly registered as legacy v1
  prefill-safe with `prefill_disabled: true`.
* **Static tap buffers:** `ONBForkHook` only executes `Tensor.copy_` into
  preallocated `ONBStepBuffers` slices. There is no Python `if` on GPU tensor
  values inside a layer forward. Sensor pooling, firing decisions, and
  `ModulatorHandle` activation happen at the prefill/decode step boundary.
* **Mixed-batch reference path:** `ONBModelWrapper.decode_mixed()` runs the
  frozen batch with modulation off and substitutes only ACTIVE rows' upper-layer
  modulated outputs; IDLE and override rows remain bit-identical to stock.
* **Live LoRA provisioning:** in production, vLLM's native LoRA router applies
  per-request adapters above `L_fork`; the wrapper enforces scope validation and
  prefill-off ordering.

## Signed cartridge LoRA resolution

`ONBLoRAResolver` resolves an ONB bundle directory (or `onb:<path>`), verifies
the Ed25519 signature over `cartridge.yaml`, verifies all declared bundle and
adapter file checksums, rejects merged adapters, derives the fork descriptor
from host/bundle sensor metadata, and validates every adapter layer against
`L_fork`. Unsigned or tampered manifests always fail closed (unless an explicit
development `allow_unsigned=True` is passed for unsigned manifests); layer
overlaps `<= L_fork` require explicit legacy prefill-safe registration.

**Registration (official vLLM V1 convention):** `register_onb_models` from
`vllm.general_plugins` calls
`vllm.lora.resolver.LoRAResolverRegistry.register_resolver("onb_lora_resolver", ONBLoRAResolver())`
in addition to registering the model wrapper. Run vLLM with
`VLLM_ALLOW_RUNTIME_LORA_UPDATING=True` so its serving layer actually invokes
registered resolvers for unknown LoRA model names. The resolver name and
runtime-flag status are returned in the registration summary
(`lora_resolver_registered`, `lora_resolver_name`,
`runtime_lora_updating_enabled`).

## Async gateway (Planes 2, 4, 5)

`ONBGateway` wraps a sync vLLM `LLM`, an async `AsyncLLM`, or a test double:

```python
from onb.vllm_plugin.gateway import ONBGateway

gateway = ONBGateway(
    engine=llm_or_async_llm,
    grounding=grounding_plane2_plane4,
    tool=symbolic_tool_plane5,
    governor=sqlite_governor_plane5,
    trace=trace_recorder_v2,
)
result = await gateway.run_grounded(
    raw_input,
    job_id="job-1",
    cartridge="logic_lora",
    schema_template=schema,
    entity_slots=slots,
)
```

The gateway executes `scatter_and_extract -> batched engine.generate ->
sanity_gate`; on a passing gate it invokes the `onb.tool.v1` tool, records
attempts, commits verified facts with `onb.blackboard.v1` rollback-on-regress,
and uses non-destructive SQLite rollback on failed gates/tools. It emits valid
`onb.trace.v2` span events (and a final v2 turn record) for every stage.

## Reusable multi-round loop harness (`onb.vllm_loop`)

`onb/vllm_loop.py` is a benchmark-agnostic driver for mixed-role loops over
**one resident vLLM V1 engine** (`R <= 3` rounds). Importing it never imports
`vllm` or `torch`; CPU tests inject a mock `generate()` engine via
`sampling_params_factory`.

Plan JSON/JSONL records group by `item_id` and `round`:

```jsonl
{"item_id":"p1","round":1,"role":"IDLE","prompt":"..."}
{"item_id":"p1","round":2,"role":"ACTIVE","prompt":"...","adapter":"lora_a","schema_template":{...}}
{"item_id":"p1","round":3,"role":"SECURITY_OVERRIDE","prompt":"..."}
```

Or bundle an item: `{"item_id":"p1","rounds":[[...],[...],[...]]}`.
`--limit N` slices the first `N` distinct items for fast 25-item smoke runs.
`ACTIVE` rows receive `onb_cartridge` + order-preserving `onb_schema_template`
with `onb_schema_sort_keys=False`; `SECURITY_OVERRIDE` rows fail closed with no
adapter; `IDLE` rows receive no ONB extra args and no LoRA request.

```python
from onb.vllm_loop import EngineConfig, MultiRoundLoopHarness, build_vllm_engine

config = EngineConfig(model="Qwen/Qwen2.5-1.5B-Instruct")  # enforce_eager=False
engine = build_vllm_engine(config, adapters_present=True)
run = MultiRoundLoopHarness(engine, config=config, probe_path="/tmp/probe.jsonl").run(
    plan_records, limit=25
)
```

Metrics are JSON/JSONL serializable and include `total_tokens`, `extra_tokens`,
`wall_clock_s`, `tok_per_s`, `idle_drift`, `max_logits_abs_diff`,
`security_override_tokens`, `adapter_switch_count`, and `rounds_executed`,
with explicit scopes (`token_scope`, `full_run_denominator_n`,
`extra_denominator_n`, `extra_spending_items_n`). Content tokens exclude EOS;
EOS tokens are reported separately as `generated_tokens_including_eos`.

CLI (T4 uses `--dtype float16 --enforce-eager`; L4/Ada+ keeps CUDA graphs ON):

```bash
python -m onb.vllm_loop --input plan.jsonl --limit 25 \
  --model Qwen/Qwen2.5-1.5B-Instruct --dtype float16 --enforce-eager \
  --output run25.json --jsonl run25.jsonl
```

## Verification

Local CPU contract tests (no GPU / Modal spend):

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -q tests/test_vllm_plugin.py
# full suite
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -q
```

Live vLLM GPU tests in `tests/test_vllm_plugin.py` auto-skip when the optional
`vllm` package or CUDA is absent. `scripts/modal_vllm_plugin_smoke.py` is the
budgeted single-L4 smoke (launch only with approval; keep the `$30` Modal cap /
remaining balance check).

## Live L4 vLLM V1 certification (2026-12-25)

Full report: [`docs/vllm_l4_smoke_report.json`](vllm_l4_smoke_report.json).

- **Runtime:** `vllm==0.10.2` (V1 `EngineCore`, `torch 2.8.0`, CUDA), single
  Modal L4, `Qwen/Qwen2.5-1.5B-Instruct` `bfloat16`, signed
  `onb-logic-copilot` v6 unmerged `LoRA[17..27]` (`L_fork=16`, Ed25519
  verification valid, checksums verified).
- **Discovery & worker startup:** `vllm.general_plugins` registered
  `ONBForCausalLM` in `ModelRegistry` and `onb_lora_resolver` in
  `LoRAResolverRegistry`; `vllm.logits_processors` auto-loaded
  `ONBLogitsProcessor` (verified subclass of vLLM V1 `LogitsProcessor`).
  Model wrapper exposes `supports_lora=True`, `forward`, `load_weights`,
  `compute_logits`, `sample`, `get_input_embeddings`. Default CUDA-graph mode
  (`enforce_eager=False`) started cleanly for both vanilla baseline and plugin
  runs without falling back to eager.
- **Test 1 — IDLE zero drift:** vanilla vLLM (plugin entry points hidden)
  greedy token ids matched solo-plugin and mixed-batch IDLE token ids exactly.
  Live worker probe across 54 logits-processor calls (7 mixed-batch steps, up
  to 3 rows) measured processor IDLE **`max_logits_abs_diff == 0.0`**. (Batched
  bf16 mixed scheduling shifted top-5 logprobs vs the solo baseline by up to
  `0.248`; the IDLE row tensor itself was untouched at `0.0`.)
- **Test 2 — `SECURITY_OVERRIDE` early exit:** solo and mixed-batch rows
  emitted `[151645]` (EOS) with **`0` content tokens** and empty text.
- **Test 3 — signed `LoRA[>L_fork]` + `sort_keys=False` XGrammar:** live vLLM
  emitted the exact 22-token schema-valid JSON
  `{"constraints":[{"op":"distance_eq","a":"Eric","b":"cat","k":2}]}` with
  property order `["op","a","b","k"]` (`op` first).
- **Test 4 — concurrent mixed batch `[IDLE, ACTIVE+LoRA+XGrammar, OVERRIDE]`:**
  all three rows ran together; IDLE ids remained identical to baseline, ACTIVE
  still produced the `distance_eq` op-first JSON, OVERRIDE emitted `0` content
  tokens, and the live probe observed 3-row mixed-batch steps.
- **Test 5 — `onb.trace.v2` & fail-closed tamper rejection:** gateway emitted
  17 schema-valid v2 records with spans `constraint`, `fork`, `grounding`,
  `modulator`, `rollback`, `tool`; rollback preserved committed facts.
  Tampered manifest rejected (`payload_sha256 mismatch (manifest tampered)`)
  and tampered adapter rejected (`cartridge checksum mismatch`). The initial
  live run's extra manifest-copy helper appended a YAML comment (ignored by the
  parser), so it was fixed to mutate `summary` and reconfirmed with a
  supplemental CPU-only live-image Modal check (`$0.00` GPU spend); the report
  retains both fields transparently.
- **Small ZebraLogic throughput check (3 small split clues, max 24 tokens
  each, 61 generated tokens total):** vanilla `144.02 tok/s` vs
  constrained+LoRA+XGrammar `116.57 tok/s` (~19.1% overhead, no retraining).
- **Contract suite inside image:** `7 passed, 2 skipped` (live tests deselected);
  full local suite: `711 passed, 4 skipped`.
- **Modal spend:** **`$0.19` GPU total** (`$0.02` first contract-only run that
  caught a vLLM-installed test metadata assumption + `$0.17` full live run;
  supplemental CPU-only check `$0.00`), within the `$0.25` task cap. All Modal
  apps stopped.
