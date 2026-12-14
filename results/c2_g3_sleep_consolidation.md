# C2 / Gate G3 — class-incremental continual learning

**Kill-gate override:** this run is an **exploratory post-G2 branch**. Gate G2 FAIL under `c1-118207fbc3eaba53` still stands. C2 does **not** reopen the v8 kill-gate; it requires `--enable-c2` / `--override-g2-for c2`.

- config hash: `c2-4fb1030fbca0d54e`
- protocol version: 1
- sleep consolidation: true
- quick/PILOT: false
- seeds: 10
- stream: 5 classes, 80 train/class, 40 test/class
- baseline: `C2_CAPACITY_REPLAY_GRADIENT_BASELINE` (replay_capacity=64, lr=0.25)
- G3 verdict: **PASS**

## Summary

| metric | value |
|---|---:|
| mean forgetting (local) | 0.1900 |
| mean forgetting (replay baseline) | 0.2725 |
| local below baseline | true |
| mean final accuracy (local) | 0.7400 |
| mean final accuracy (replay baseline) | 0.6575 |
| forgetting force-high | 0.3700 |
| forgetting force-low | 0.0300 |
| forgetting shuffle | 0.5000 |
| intervention direction (high > low) | true |
| wake activity sparsity (GC7, cap k/N=0.0312) | 0.0312 |
| sleep activity sparsity (GC7, cap k/N=0.0312) | 0.0164 |
| min active plastic fraction | 1.0000 |
| trace ring buffer bytes (peak) | 1612 B |
| replay baseline buffer bytes (64 examples) | 3328 B |

## Multi-seed spread

| metric | mean | std | min | max |
|---|---:|---:|---:|---:|
| forgetting (local) | 0.1900 | 0.0994 | 0.0000 | 0.3000 |
| forgetting (replay baseline) | 0.2725 | 0.0122 | 0.2500 | 0.2875 |
| final accuracy (local) | 0.7400 | 0.1350 | 0.6000 | 1.0000 |
| final accuracy (replay baseline) | 0.6575 | 0.0250 | 0.6250 | 0.7050 |

## Per-seed

| seed | forget_local | forget_baseline | high | low | shuffle | overlap | acc_local | acc_base |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 11400787387090631700 | 0.3000 | 0.2725 | 0.4000 | 0.0000 | 0.4000 | 0.1667 | 0.6000 | 0.6650 |
| 4354472259681056811 | 0.2000 | 0.2600 | 0.4000 | 0.0000 | 0.2000 | 0.0333 | 0.8000 | 0.6800 |
| 15755472952027477054 | 0.3000 | 0.2825 | 0.4000 | 0.1000 | 0.7000 | 0.0667 | 0.6000 | 0.6400 |
| 8709157824617902165 | 0.1000 | 0.2650 | 0.4000 | 0.0000 | 0.5000 | 0.1000 | 0.8000 | 0.6700 |
| 1663414443254770792 | 0.3000 | 0.2875 | 0.1000 | 0.1000 | 0.4000 | 0.1667 | 0.6000 | 0.6250 |
| 13063843389554747519 | 0.1000 | 0.2850 | 0.7000 | 0.1000 | 0.4000 | 0.0667 | 0.8000 | 0.6300 |
| 6018100008191616146 | 0.2000 | 0.2800 | 0.2000 | 0.0000 | 0.7000 | 0.0667 | 0.8000 | 0.6400 |
| 17418533352538103977 | 0.0000 | 0.2650 | 0.3000 | 0.0000 | 0.7000 | 0.0333 | 1.0000 | 0.6700 |
| 10372781175081950396 | 0.2000 | 0.2500 | 0.4000 | 0.0000 | 0.5000 | 0.1000 | 0.6000 | 0.7050 |
| 3326474843765397715 | 0.2000 | 0.2775 | 0.4000 | 0.0000 | 0.5000 | 0.0333 | 0.8000 | 0.6500 |

## Preregistered interventions

- `force-high` / `force-low`: bias k-WTA toward / away from earlier class assemblies while holding activity `k` fixed.
- `shuffle-overlap`: randomly reassign the reserved set at the same cardinality.
Predicted direction: **force-high forgetting > force-low forgetting**.

## Full scientific schedule

```bash
cargo run -p binn-lab --release --bin c2 -- --enable-c2 --sleep-consolidation \
--out results/c2_g3_sleep_consolidation.md
```
