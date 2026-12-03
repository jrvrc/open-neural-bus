# Experiments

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