# R2 / U17 (Protocol v2) — Spiking Multi-Area Scaling Curve (Gate G4 DECISION)

**Kill-gate override:** this run is an **exploratory post-G2 branch**. Gate G2 FAIL under `c1-118207fbc3eaba53` still stands. R2 does **not** reopen the v8 kill-gate; it requires `--enable-r2` / `--override-g2-for r2`.

**Gate G4 is DECISION, not kill.** A GO (healthy, non-plateauing curve with statistically positive slope and above-chance final LCB) justifies exploring the *next order of magnitude* of areas. It is **not** proof the curve continues to 10⁴–10⁶ areas (v7 F6 / v8 U17).

## Substrate & Protocol Metadata

- config hash: `r2-v2-625b2ec4a3f2119e`
- protocol version: 2
- substrate: `binn_engine::Engine` (LIF cells) + `binn_areas::Hub::compose_csr` + `binn_data::LatencyEncoder` + per-area `k_wta` + `binn_learn::ThreeFactor` (`local-three-factor`)
- schedule: **SCIENTIFIC** (quick=false, seeds=8, scientific_n_seeds=8)
- disclosed sweep: 3..=24 step 3 (cells_per_area=16, k_wta=2, n_train=300, n_test=100)
- statistical thresholds: chance_floor=0.55, plateau_abs_eps=0.02, degrade_abs_eps=0.05, z=1.96
- harness validity: positive_control_mean=0.9413 (min 0.70, degenerate=false), mean_activity_sparsity=0.0966 (band [0.01, 0.50])
- log-linear fit (mean curve): capability ≈ 0.0036 · ln(n) + 0.5319 (R²=0.004)
- per-seed slope: mean=0.0036, 95% CI=[-0.0236, 0.0307]
- curve shape: **degenerate**
- G4 decision: **DEGENERATE**

## Capability, 95% CI, ReadoutAudit, and Engine Work Counters

| n_areas | mean cap | 95% CI | ReadoutAudit | min states | mean nnz | source_spikes | synaptic_deliveries | cell_updates | sparsity |
|---:|---:|---|---|---:|---:|---:|---:|---:|---:|
| 3 | 0.5350 | [0.5040, 0.5660] | DEGENERATE | 14 | 416 | 4163 | 29596 | 32754 | 0.1030 |
| 6 | 0.5513 | [0.4531, 0.6494] | DEGENERATE | 33 | 1024 | 7274 | 66026 | 71911 | 0.0979 |
| 9 | 0.5087 | [0.4835, 0.5340] | DEGENERATE | 60 | 1824 | 9318 | 109399 | 117985 | 0.0968 |
| 12 | 0.5987 | [0.5210, 0.6765] | DEGENERATE | 82 | 2976 | 12419 | 165346 | 176602 | 0.0958 |
| 15 | 0.4800 | [0.4572, 0.5028] | DEGENERATE | 95 | 4208 | 14830 | 225010 | 238973 | 0.0952 |
| 18 | 0.5700 | [0.5168, 0.6232] | DEGENERATE | 99 | 5888 | 17959 | 300732 | 317372 | 0.0948 |
| 21 | 0.5013 | [0.4684, 0.5341] | DEGENERATE | 97 | 7552 | 20064 | 376591 | 395938 | 0.0948 |
| 24 | 0.5787 | [0.5449, 0.6126] | DEGENERATE | 99 | 9392 | 23128 | 458395 | 480427 | 0.0948 |

## Per-seed capabilities

| n_areas | seed capabilities |
|---:|---|
| 3 | [0.5300, 0.6000, 0.5000, 0.5300, 0.6000, 0.5400, 0.5000, 0.4800] |
| 6 | [0.5600, 0.3700, 0.6600, 0.5800, 0.5700, 0.6400, 0.7200, 0.3100] |
| 9 | [0.5200, 0.5000, 0.5000, 0.5800, 0.5200, 0.4500, 0.4900, 0.5100] |
| 12 | [0.6300, 0.6900, 0.6500, 0.6200, 0.5900, 0.6400, 0.6400, 0.3300] |
| 15 | [0.4600, 0.4300, 0.5400, 0.4900, 0.4700, 0.4600, 0.4900, 0.5000] |
| 18 | [0.6000, 0.6200, 0.3900, 0.5700, 0.5800, 0.6400, 0.5900, 0.5700] |
| 21 | [0.5800, 0.5300, 0.5200, 0.4900, 0.4300, 0.4500, 0.4900, 0.5200] |
| 24 | [0.5900, 0.6900, 0.5500, 0.5700, 0.5300, 0.5700, 0.5500, 0.5800] |

## Go / no-go interpretation (Protocol v2)

| decision | meaning |
|---|---|
| GO | Valid harness, non-degenerate readouts, final 95% LCB > chance_floor, no mid-curve collapse, and per-seed slope 95% CI strictly > 0 |
| NO-GO | Valid harness and non-degenerate readouts, but curve plateaus, degrades/collapses, or stays at/below chance |
| DEGENERATE | Fatal `ReadoutAudit` defect (constant predictor or stimulus-blind state) |
| INVALID_HARNESS | Positive control below floor or activity sparsity outside band |
| PILOT | Quick / underpowered seed schedule; no scientific GO/NO-GO |

## Reproduce

```bash
cargo run --locked --release -p binn-lab --bin r2 -- --enable-r2 \
--out results/r2_v2_scaling.md
```
