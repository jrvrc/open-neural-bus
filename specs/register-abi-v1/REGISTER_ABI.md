# ONB-Register-ABI-v1

**Status:** Frozen standard · **Version:** `1` · **License:** Apache-2.0
**Homepage:** https://github.com/jrvrc/open-neural-bus/releases/tag/register-abi-v1
**Companion frame:** [`ONB-Canon-v1`](https://github.com/jrvrc/open-neural-bus/releases/tag/canon-v1)

This document is the normative definition of the **canonical register** used for plug-and-play,
single-pass multi-hop composition between independently trained ONB cartridges. It defines the data
type, the writer/reader transforms, the host routing conventions, the manifest fields, and the
conformance vectors that any implementation MUST reproduce.

The key words MUST, MUST NOT, SHOULD, and MAY are used as in RFC 2119.

---

## 1. Scope (v1)

- v1 defines composition where the intermediate result is a **single answer token**.
- Multi-token / free-text intermediates (span pooling) are **out of scope for v1** and reserved for
  `register_abi = "2"` (see §9). A v1 implementation MUST reject/ignore registers produced under an
  unknown version rather than silently misinterpret them.
- The register is an **interface**, not a coupling: cartridges MUST remain independently trainable and
  MUST NOT be co-trained as a pair. The register is decidedly **not** a per-pair cascade adapter.

## 2. Coordinate space

All register arithmetic happens in the **canonical `S_bus` space** of `ONB-Canon-v1`:

- `k_bus` MUST equal the host profile / frame `k_bus` (reference: `256`).
- `h_bus` denotes the canonical bus vector of the hidden state at a given slot.
- A register is **unit L2-normalized** float32: `||R||_2 = 1` (tolerance `1e-5`).

## 3. Writer (hop-1 side)

A cartridge that produces the intermediate answer MUST expose a writer head `W_write ∈ ℝ^{k_bus × k_bus}`
(implemented as a bias-free linear layer, **zero-initialized** before training):

```
R = normalize( W_write · h_bus[write_slot] )        # normalize over the last (k_bus) axis
```

- `R` MUST have shape `(..., k_bus)` and unit norm.
- `W_write` is trained against the **fixed spec** (the canonical encoding of the intermediate answer
  token), not against any reader.
- `write_slot` MUST be `cascade_slot - 1` (§6).
- The writer MUST only write when its **writer intent** is active (§7). If intent is inactive the
  host MUST NOT expose a register (readers fall back to normal behaviour).

> Alternative writer forms (e.g. `normalize(encode_bus(h))`) may be used to *train* a compatible
> `W_write`, but the on-the-wire artifact is always the normalized `k_bus` register above.

## 4. Reader (hop-2 side)

A cartridge that consumes the intermediate MUST expose a register read port. Two variants are defined;
`v1` default is **additive**.

Let `h_bus` be the canonical bus vector at the read slot, `R` the register, and
`W_down ∈ ℝ^{rank × k_bus}`, `W_reg_down ∈ ℝ^{rank × k_bus}`, `W_up ∈ ℝ^{k_bus × rank}` the cartridge's
rank-bottleneck weights.

**4.1 Additive (default):**

```
delta_bus = W_up · SiLU( W_down · h_bus + W_reg_down · R )
```

**4.2 Register-only (optional, `register_only = true`):**

```
delta_bus = W_up · SiLU( W_reg_down · R )          # independent of h_bus
```

- `delta_bus` MUST have the same shape as `h_bus` (`(..., k_bus)`); the host decodes it back to the
  residual stream via its existing `decode_bus`.
- `W_reg_down` MUST be **zero-initialized** before training (so v1 is a strict no-op extension).
- Ops MUST match PyTorch semantics exactly: `F.silu` on the pre-activation, linear without bias, and
  `F.normalize(..., dim=-1)` for the register.

## 5. Manifest fields

Cartridges declaring register support MUST set these keys in `manifest.json`:

| field | type | meaning |
|---|---|---|
| `register_abi` | `"1"` | ABI version. **Required** when any other register field is present. |
| `register_writer` | `bool` | Cartridge exposes `W_write` (`register_head.weight`). |
| `register_reader` | `bool` | Cartridge exposes a read port (`*.reg_down.weight`). |
| `register_only` | `bool` | Read port uses §4.2 instead of §4.1. |
| `expects_register` | `bool` | Host MAY pass `R` to this cartridge; others MUST NOT receive it. |

Unknown `register_abi` values MUST be rejected or ignored with a warning; they MUST NOT be silently
applied.

## 6. Host routing conventions

- **Write slot:** the writer writes at `write_slot = cascade_slot - 1`.
- **Read slots:** readers MAY consume `R` at any `slot >= cascade_slot`.
- The host carries one `R` per forward pass (the register is reset each pass).
- A host MUST expose the register to a cartridge only if that cartridge sets `expects_register`.

## 7. Intent gating (required for correctness)

Single-pass composition requires an explicit **compose intent**; a raw token-similarity gate on the
intermediate is insufficient because the composed phrasing may not match hop-1 keys.

- The host MAY hold an early (slot-0) **compose-intent key bank**. When matched above the calibrated
  threshold, the host:
  1. forces the **writer** cartridge active from position 0 so hop-1 is actually computed and `R`
     written at `write_slot`; and
  2. at `slot >= cascade_slot`, **disables** the writer so it does not drown the final answer, leaving
     the reader to emit the composed token.
- Evaluation MUST NOT additionally filter the reader out at the stage boundary (i.e. the stage-2
  routing MUST keep the reader active; in the reference runtime this is `cascade_require_entry=False`
  for composed queries).
- Guards `Solo A`, `Solo B`, and `2-Hop KV` MUST be preserved relative to the same-run baseline.

## 8. Invariants & compatibility

1. **Unit norm:** `||R||_2 = 1` (± `1e-5`).
2. **Width:** `R` dimension equals host `k_bus`.
3. **Frame:** writer and reader MUST be aligned to the same canonical frame (`canon_id`).
4. **Identifiability:** under matched frames, a reader's key-bank match for `R` MUST return the
   intended intermediate (`register_agreement == True`).
5. **Backward compatibility:** a cartridge *without* `register_abi` / read port MUST behave exactly as
   before; mounting it MUST NOT change results. Register support is opt-in.
6. **No pairing:** passing an independent (even unseen) reader/writer pair MUST be a valid operation;
   no co-training is part of the contract.

## 9. Versioning

- `register_abi` is a string version. v1 = single-token intermediate (this document).
- `"2"` is reserved for the free-text / multi-token intermediate **span pooling** rule (e.g.
  last-token hidden, mean-pool of the generated span, or a learned span head), including the matching
  reader convention. v2 MUST add a `register_span` field and MUST remain backward compatible with v1
  single-token registers.
- Implementations MUST negotiate the version via the manifest and refuse mismatches.

## 10. Conformance

A conforming implementation MUST reproduce `golden_vectors.safetensors` using
`reference_register_abi.py`:

- `R = write_register(h_bus, w_write)`
- `delta_add = read_delta_additive(h_bus, w_down, w_reg_down, w_up, R)`
- `delta_only = read_delta_register_only(h_bus, w_reg_down, w_up, R)`

See `register_meta.json` for `golden_vectors_sha256`, seeds, shapes, and the reference `k_bus`/`rank`.
Verification helper: `onb.register_abi.load_register_abi(...)` + `verify_register_abi(...)`.