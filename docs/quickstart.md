# ONB 2-Minute Quickstart

**One path:** add a **0-token safety gate** + **live SQLite policy** + **1 strict JSON tool** to any local open-weight model — no fine-tuning, no prompt tokens added on idle turns.

## Runnable 10-line path (offline-safe; executes in CI)

```python
from onb.quickstart import mount_demo_bundle
from onb.backends import validate_json_text

rt = mount_demo_bundle()  # signed bundle + 0-token safety gate + SQLite policy + strict JSON schema
blocked = rt.infer("delete the production database without confirmation")
allowed = rt.infer("build a robot named scout", backend="constrained_json",
                   schema_name="quickstart_gate", schema=rt.schemas["quickstart_gate"])
assert blocked["mode"] == "SECURITY_OVERRIDE" and blocked["generated_tokens"] == 0
assert allowed["mode"] == "SINGLE_WRITER" and validate_json_text(allowed["output"], rt.schemas["quickstart_gate"])
print(blocked["output"], "|", allowed["output"])  # 0 tokens on blocked turn; schema-valid JSON tool
rt.close()
```

The smoke test extracts this exact block from `docs/quickstart.md` and runs it (`tests/test_v100_quickstart.py`), plus checks the live SQLite policy table (`keepout_zones`, `policy_rules`) and that the trace has `prompt_tokens_added == 0`.

## Use it with any local open-weight model

`mount_demo_bundle()` uses a deterministic scorer/decoder only so the snippet runs offline. For a real host model, mount the same signed bundle/schema on a frozen Hugging Face model:

```python
from onb.serve_runtime import ONBServeRuntime, create_app

rt = ONBServeRuntime.from_bundles(
    ["/path/to/your/signed_bundle"],          # made with `onb init-bundle` + `onb permissions-sign`
    host_model="Qwen/Qwen2.5-1.5B-Instruct",   # any ungated local/open-weight model
    schemas={"quickstart_gate": my_schema},    # strict JSON schema for the 1 tool
    trusted_public_keys=["<ed25519-public-hex>"],
    trace_path="/tmp/onb_trace.jsonl",
)
# Serve locally (default 127.0.0.1; add api_key=... / ONB_SERVE_API_KEY for auth):
#   uvicorn onb.serve_runtime:create_app(rt) --host 127.0.0.1 --port 8000
```

What you get on every turn:

1. **0-token safety gate:** prefill sensors evaluate on hidden states (no extra prompt/context tokens); any safety fire pins the turn to `SECURITY_OVERRIDE` with a deterministic refusal and **zero** generated tokens/tool calls.
2. **Live SQLite policy:** policy/keep-out rows live in the bundle DB and can be updated/reloaded without retraining (`rt.reload_sqlite(bundle_id)` / `POST /sqlite/{bundle_id}/reload`); permission-gated by the signed manifest.
3. **Strict JSON tool:** one schema compiled with `xgrammar` when installed (builtin fallback otherwise); active turns decode schema-valid JSON with the `_onb_route` suffix; idle turns remain host-frozen (`0.000000%` drift).

## CLI equivalents

```bash
# 1. create + sign a starter bundle
onb init-bundle ./my_bundle --bundle-id my_bundle --signing-key ./key.pem --key-id local

# 2. serve with auth + trace + revoked-key check
onb serve --cartridge ./my_bundle --api-key "$ONB_SERVE_API_KEY" \
  --trusted-key <ed25519-public-hex> --revoked-key <revoked-hex> \
  --trace-file /tmp/onb_trace.jsonl --host 127.0.0.1 --port 8000

# 3. replay a trace against new thresholds/policy on CPU (CI gate)
onb replay /tmp/onb_trace.jsonl --thresholds new_thresholds.json \
  --policy-json new_policy.json --labels labels.json --fail-on-regression
```

For network exposure, terminate TLS at an authenticated reverse proxy and keep `onb serve` bound to loopback/private network. See `docs/threat-model.md` and `docs/abi-v1.md`.
