# ONB ABI v1 Schemas

Frozen v1.0.0 SemVer contracts (see [`docs/abi-v1.md`](../../docs/abi-v1.md)):

- `cartridge.schema.json` — `cartridge.yaml` v1 (`onb.cartridge.v1`) + signed permission block.
- `sensor_artifact.schema.json` — sensor/probe artifact envelope v1, single-layer and multi-layer tap (`hidden_L12_L20_avg`), optional 3-state `t_low`/`t_high`.
- `trace_event.schema.json` — `onb trace` JSONL event v1 (`onb.trace.v1`, backward-compatible reading of `onb.trace.v090`).
- `permission_manifest.schema.json` — signed permission manifest v1 + trusted/revoked key governance fields.
- `backend_protocol.schema.json` — `ExecutionBackend` selection/decision contract v1 (`native`, `constrained_json`, `lora`, `mlx`, `torchao_int8`, strictly `<= 1` active backend, `IDLE_PASSTHROUGH` bypass invariant).
