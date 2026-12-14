# C2 / Gate G3 — class-incremental continual learning

**Kill-gate override:** this run is an **exploratory post-G2 branch**. Gate G2 FAIL under `c1-118207fbc3eaba53` still stands. C2 does **not** reopen the v8 kill-gate; it requires `--enable-c2` / `--override-g2-for c2`.

- config hash: `c2-4854307231dd030f`
- protocol version: 1
- quick/PILOT: false
- seeds: 10
- stream: 5 classes, 80 train/class, 40 test/class
- baseline: `C2_CAPACITY_REPLAY_GRADIENT_BASELINE` (replay_capacity=64, lr=0.25)
- plasticity mode: `bounded-homeostatic` (w_min=0.02, w_max=1.5, window=32, target_norm=0.15, rate=0.25, damping=0)
- G3 verdict: **PASS**

## Summary

| metric | value |
|---|---:|
| mean forgetting (local) | 0.1900 |
| forgetting spread (local: std / min / max) | 0.1513 / 0.0000 / 0.5000 |
| mean forgetting (replay baseline) | 0.2725 |
| forgetting spread (baseline: std / min / max) | 0.0116 / 0.2500 / 0.2875 |
| local below baseline | true |
| mean final accuracy (local) | 0.7200 |
| final accuracy spread (local: std / min / max) | 0.1833 / 0.4000 / 1.0000 |
| mean final accuracy (replay baseline) | 0.6575 |
| final accuracy spread (baseline: std / min / max) | 0.0237 / 0.6250 / 0.7050 |
| mean GC7 activity sparsity (cap k/N = 0.0312) | 0.0312 |
| forgetting force-high | 0.4200 |
| forgetting force-low | 0.0700 |
| forgetting shuffle | 0.3600 |
| intervention direction (high > low) | true |

## Per-seed

| seed | forget_local | forget_baseline | high | low | shuffle | overlap | acc_local | acc_base | activity_sparsity | active_phases |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 11400787387090631700 | 0.3000 | 0.2725 | 0.4000 | 0.2000 | 0.3000 | 0.1333 | 0.6000 | 0.6650 | 0.0312 | 5 |
| 4354472259681056811 | 0.2000 | 0.2600 | 0.4000 | 0.0000 | 0.4000 | 0.0333 | 0.8000 | 0.6800 | 0.0312 | 5 |
| 15755472952027477054 | 0.5000 | 0.2825 | 0.5000 | 0.2000 | 0.3000 | 0.0667 | 0.4000 | 0.6400 | 0.0312 | 5 |
| 8709157824617902165 | 0.2000 | 0.2650 | 0.4000 | 0.0000 | 0.5000 | 0.1333 | 0.6000 | 0.6700 | 0.0312 | 5 |
| 1663414443254770792 | 0.2000 | 0.2875 | 0.4000 | 0.0000 | 0.3000 | 0.1333 | 0.6000 | 0.6250 | 0.0312 | 5 |
| 13063843389554747519 | 0.0000 | 0.2850 | 0.6000 | 0.0000 | 0.1000 | 0.0333 | 0.8000 | 0.6300 | 0.0312 | 5 |
| 6018100008191616146 | 0.2000 | 0.2800 | 0.3000 | 0.1000 | 0.4000 | 0.0667 | 0.8000 | 0.6400 | 0.0312 | 5 |
| 17418533352538103977 | 0.0000 | 0.2650 | 0.4000 | 0.0000 | 0.7000 | 0.0000 | 1.0000 | 0.6700 | 0.0312 | 5 |
| 10372781175081950396 | 0.3000 | 0.2500 | 0.4000 | 0.2000 | 0.2000 | 0.0667 | 0.6000 | 0.7050 | 0.0312 | 5 |
| 3326474843765397715 | 0.0000 | 0.2775 | 0.4000 | 0.0000 | 0.4000 | 0.0000 | 1.0000 | 0.6500 | 0.0312 | 5 |

## Preregistered interventions

- `force-high` / `force-low`: bias k-WTA toward / away from earlier class assemblies while holding activity `k` fixed.
- `shuffle-overlap`: randomly reassign the reserved set at the same cardinality.
Predicted direction: **force-high forgetting > force-low forgetting**.

## Full scientific schedule

```bash
cargo run -p binn-lab --release --bin c2 -- --enable-c2 \
--out results/c2_g3.md
```
