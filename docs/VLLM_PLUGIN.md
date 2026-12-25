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

`pyproject.toml` registers three vLLM plugin entry points:

| Entry point group | Target | Purpose |
| :--- | :--- | :--- |
| `vllm.general_plugins` | `onb.vllm_plugin.model_plugin:register_onb_models` | Registers out-of-tree `ONBForCausalLM` model wrapper and (when available) the signed LoRA resolver. |
| `vllm.logits_processors` | `onb.vllm_plugin.logits_processor:ONBLogitsProcessor` | Stateful persistent-batch logits processor: IDLE bypass, `SECURITY_OVERRIDE` immediate EOS, dynamic XGrammar. |
| `vllm.lora.resolver` | `onb.vllm_plugin.lora_resolver:ONBLoRAResolver` | Fail-closed Ed25519 verification and `LoRA[> L_fork]` scope validation for ONB cartridges. |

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

## Verification

Local CPU contract tests (no GPU / Modal spend):

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -q tests/test_vllm_plugin.py
# full suite
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -q
```

Live vLLM GPU tests in `tests/test_vllm_plugin.py` auto-skip when the optional
`vllm` package or CUDA is absent. `scripts/modal_vllm_plugin_smoke.py` is the
prepared, **not-yet-launched**, budgeted single-L4 smoke (do not run without
approval; keep the `$30` Modal cap / remaining balance check).
