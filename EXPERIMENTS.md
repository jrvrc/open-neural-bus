# Experiments

## 2026-12-03 — `exp/onb-adapt` (commit `1b27230`)

**Milestone:** ROADMAP `v0.2.0` #2 — `onb adapt`: 1-Shot Cross-Host Cartridge Re-Seating
**Hypothesis:** Freezing `keys.safetensors` and `down.weight` while re-seating only `up.weight`
(`64 x 256` per slot) for ~30 steps on the target Host's geometry recovers cross-host execution.

### Implementation
- `onb/trainer.py`: `adapt_cartridge()` + `freeze_for_adaptation()`; keys and `down.weight` frozen,
  only slot `up.weight` receives gradients.
- `onb/cli.py`: `onb adapt --cartridge <dir.nmod> --host <profile_dir> --data <facts.jsonl>`.
- `tests/test_onb_adapt.py`: 4 CPU tests proving only `up.weight` is trainable and that keys/down
  stay bit-identical across an adaptation step and an end-to-end adaptation loop.

### Conformance (no regression)
| Host | BarePPL -> MountedPPL | Solo A | Solo B | 2-Hop KV |
| --- | --- | --- | --- | --- |
| A (`0.5B` native) | `21.91 -> 21.91` | `100.0%` | `100.0%` | `100.0%` |

Host B `alignment_cos` unchanged (`0.853, 0.853, 0.847, 0.828, 0.792, 0.767`).

### Cross-host `1.5B` before vs. after `onb adapt` (30 steps, lr `5e-3`)
| Metric | Zero-shot | After adapt | Delta |
| --- | --- | --- | --- |
| Solo A | `0.0%` | `83.3%` | `+83.3 pts` |
| Solo B | `0.0%` | `100.0%` | `+100.0 pts` |
| 2-Hop KV | `0.0%` | `25.0%` | `+25.0 pts` |
| MountedPPL | `22.84` | `22.84` | `0.00` |
| Diagnostic target rank | Top `7-45` | `1` (all 6 probes) | improved |

**Result: verified improvement.** Cross-host execution now recovers `83.3%` / `100.0%` solo recall
and `25.0%` 2-hop composition on the `1.5B` Host, with zero conformance regression on Host A.
The lazy-execution benchmark was re-verified in the same run (`N = 32`: `319.29% -> 8.90%` eager
overhead, `74.03%` latency saved, logit diff `0`).

### Reproduce
```bash
pytest -v
python scripts/kaggle_cross_host_demo.py
```

### GPU budget
- This run: `10.37 min`
- Weekly used after this milestone: `28.40 / 1800 min`

---

## 2026-12-03 — `exp/lazy-execution` (commit `034a5db`)

**Milestone:** ROADMAP `v0.2.0` #1 — Lazy Execution & On-Demand Streaming
**Hypothesis:** Skipping `CartridgeSlotMLP` execution for cartridges whose entry-slot gate is `<= 0`
removes per-token bus overhead on unrelated tokens while preserving bit-identical outputs.

### Implementation
- `onb/host.py`: classifies gates once per forward (`skip` / `partial` / `full`). Closed cartridges
  never touch slot MLP weights; partially routed cartridges run the slot MLP only on triggered
  token positions.
- `onb/host.py`: `ONBRuntime(..., lazy=True)` ablation switch; `lazy=False` reproduces the `v0.1.0`
  eager execution path for A/B measurement.
- `tests/test_lazy_execution.py`: 6 CPU tests covering classification, skip, partial routing,
  full routing, all-slot skip, and the eager ablation.

### Conformance (Kaggle T4; baseline `v0.1.0` must not regress)
| Host | BarePPL -> MountedPPL | Solo A | Solo B | 2-Hop KV | Baseline |
| --- | --- | --- | --- | --- | --- |
| A (`0.5B` native) | `21.91 -> 21.91` | `100.0%` | `100.0%` | `100.0%` | unchanged |
| B (`1.5B` zero-shot) | `22.84 -> 22.84` | `0.0%` | `0.0%` | `0.0%` | unchanged |

Host B `alignment_cos = {0: 0.853, 1: 0.853, 2: 0.847, 3: 0.828, 4: 0.792, 5: 0.767}` (unchanged).

### Latency A/B (Qwen2.5-0.5B, 320-token batch, T4, all gates closed)
| N mounted | Eager overhead | Lazy overhead | Latency saved | max logit diff |
| --- | --- | --- | --- | --- |
| 1 | `3.07%` | `1.89%` | `1.15%` | `0.00e+00` |
| 8 | `23.67%` | `2.81%` | `16.87%` | `0.00e+00` |
| 32 | `345.31%` | `5.68%` | `76.27%` | `0.00e+00` |

**Result: verified improvement.** `N = 32` mounted cartridges drop from `345.31%` to `5.68%`
bus overhead (`76.27%` latency reduction on closed gates), with bit-identical logits and zero
conformance regression.

### Reproduce
```bash
pytest -v
python scripts/kaggle_cross_host_demo.py
python scripts/kaggle_lazy_bench.py
```

### GPU budget
- Run 1 (conformance): `8.53 min`
- Run 2 (conformance + benchmark): `9.50 min`
- Weekly used after this milestone: `18.03 / 1800 min`