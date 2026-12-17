# R1 / U16 — multi-area composition

**Kill-gate override:** this run is an **exploratory post-G2 branch**. Gate G2 FAIL under `c1-118207fbc3eaba53` still stands. R1 does **not** reopen the v8 kill-gate; it requires `--enable-r1` / `--override-g2-for r1`.

- config hash: `r1-5d30383e334b9cbe`
- protocol version: 1
- quick/PILOT: false
- seeds: 8
- area sweep: 3..= 10
- cells/area × k-WTA: 16 × 2
- train / test per point: 2000 / 400
- compound margin: 0.050
- legacy linear compound fraction: 0.000 (verdict: **ADDITIVE**)
- settled predictive hub compound fraction: 0.875 (verdict: **COMPOUNDS**)
- settled predictive hub hyperparams (preregistered grid): `eta_w=0.01, alpha_x=0.05, K=5, lambda=0`
- matched backprop (`PC_MATCHED_PARAMETER_COMPUTE_BACKPROP_BASELINE`) hyperparams: `lr=0.01, lambda=0.0001`

## Composition vs additive vs settled predictive hub vs matched backprop

| n_areas | legacy composed | additive | settled PC hub | ±95% CI | PC compounds | matched BP (1x) | matched BP (compute) | FE ratio | PC MACs/sample | compute vs 1x BP | mean nnz | locality |
|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 3 | 0.9653 | 0.9709 | 0.9994 | 0.0008 | false | 0.9981 | 0.9981 | 0.6866 | 928.0 | 4.14x | 336 | 0.714 |
| 4 | 0.9094 | 0.9453 | 0.9956 | 0.0018 | true | 0.9941 | 0.9909 | 0.6878 | 1056.0 | 4.12x | 480 | 0.667 |
| 5 | 0.8878 | 0.9391 | 0.9903 | 0.0045 | true | 0.9887 | 0.9900 | 0.6700 | 1184.0 | 4.11x | 672 | 0.595 |
| 6 | 0.8381 | 0.9259 | 0.9847 | 0.0042 | true | 0.9841 | 0.9822 | 0.6823 | 1312.0 | 4.10x | 896 | 0.536 |
| 7 | 0.8250 | 0.9259 | 0.9809 | 0.0036 | true | 0.9781 | 0.9716 | 0.6652 | 1440.0 | 4.09x | 1152 | 0.486 |
| 8 | 0.7916 | 0.9116 | 0.9722 | 0.0090 | true | 0.9716 | 0.9634 | 0.6745 | 1568.0 | 4.08x | 1440 | 0.444 |
| 9 | 0.7578 | 0.9162 | 0.9722 | 0.0058 | true | 0.9703 | 0.9656 | 0.6637 | 1908.0 | 4.08x | 1648 | 0.437 |
| 10 | 0.7231 | 0.9000 | 0.9712 | 0.0055 | true | 0.9688 | 0.9575 | 0.6700 | 2280.0 | 4.07x | 1984 | 0.403 |

## Protocol

Task: noisy majority of `n_areas` latent bits (compositional pooling). **Composed** path: hub-routed linear readout (coupling from hub CSR). **Additive** path: identical learner with uniform coupling (no hub structure; matched train/test and learning rates).

Budgets disclosed: cells = `n_areas × cells_per_area`, nnz from hub CSR, train/test counts above.

## Full scientific schedule

```bash
cargo run -p binn-lab --release --bin r1 -- --enable-r1 \
--out results/r1_composition.md
```
