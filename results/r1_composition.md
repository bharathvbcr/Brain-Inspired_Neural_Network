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
- compound fraction: 0.625
- verdict: **COMPOUNDS**
- validation-tuned `ipc-hub-composed`: `eta_ff=0.08, eta_td=0.08, gamma=0.50, lambda=0.0000`
- validation-tuned `matched-backprop`: `eta=0.15, lambda=0.0000`

## Composition vs additive and matched backprop

| n_areas | ipc-hub-composed (mean ± 95% CI) | seed min..max | additive | matched-backprop | compounds | mean nnz | locality | sparsity |
|---:|---|---|---:|---:|---|---:|---:|---:|
| 3 | 1.0000 [1.0000, 1.0000] | 1.0000..1.0000 | 0.9709 | 1.0000 | false | 336 | 0.714 | 0.875 |
| 4 | 1.0000 [1.0000, 1.0000] | 1.0000..1.0000 | 0.9453 | 1.0000 | true | 480 | 0.667 | 0.875 |
| 5 | 1.0000 [1.0000, 1.0000] | 1.0000..1.0000 | 0.9391 | 1.0000 | true | 672 | 0.595 | 0.875 |
| 6 | 0.9900 [0.9798, 1.0002] | 0.9575..1.0000 | 0.9259 | 1.0000 | true | 896 | 0.536 | 0.875 |
| 7 | 0.9837 [0.9716, 0.9959] | 0.9500..1.0000 | 0.9259 | 1.0000 | true | 1152 | 0.486 | 0.875 |
| 8 | 0.9509 [0.9261, 0.9758] | 0.8900..0.9950 | 0.9116 | 0.9969 | false | 1440 | 0.444 | 0.875 |
| 9 | 0.9491 [0.9386, 0.9595] | 0.9300..0.9700 | 0.9162 | 0.9881 | false | 1648 | 0.437 | 0.875 |
| 10 | 0.9531 [0.9279, 0.9784] | 0.8900..0.9950 | 0.9000 | 0.9916 | true | 1984 | 0.403 | 0.875 |

## Matched-backprop gap (`ipc-hub-composed` minus `matched-backprop`)

| n_areas | iPC mean | backprop mean | gap mean | gap variance | gap 95% CI |
|---:|---:|---:|---:|---:|---|
| 3 | 1.0000 | 1.0000 | +0.0000 | 0.000000 | [+0.0000, +0.0000] |
| 4 | 1.0000 | 1.0000 | +0.0000 | 0.000000 | [+0.0000, +0.0000] |
| 5 | 1.0000 | 1.0000 | +0.0000 | 0.000000 | [+0.0000, +0.0000] |
| 6 | 0.9900 | 1.0000 | -0.0100 | 0.000216 | [-0.0202, +0.0002] |
| 7 | 0.9837 | 1.0000 | -0.0162 | 0.000307 | [-0.0284, -0.0041] |
| 8 | 0.9509 | 0.9969 | -0.0459 | 0.001477 | [-0.0726, -0.0193] |
| 9 | 0.9491 | 0.9881 | -0.0391 | 0.000411 | [-0.0531, -0.0250] |
| 10 | 0.9531 | 0.9916 | -0.0384 | 0.000818 | [-0.0583, -0.0186] |

## Protocol

Task: noisy majority of `n_areas` latent bits (compositional pooling). **`ipc-hub-composed`** path: `MultiAreaNetwork` with sparse spoke k-WTA populations, spoke→hub feedforward CSR projections, top-down hub→spoke `PredictiveAreaProjection`s, and strictly local single-step iPC plasticity. **`additive`** path: uniform flat linear late-fusion baseline on identical splits. **`matched-backprop`** path: parameter- and compute-matched hub baseline trained with exact gradient backprop on identical splits and shared validation grid.

Budgets disclosed: cells = `n_areas × cells_per_area`, nnz from hub CSR, event-driven sparsity = `1 - k_wta / cells_per_area`, train/test counts above.

## Full scientific schedule

```bash
cargo run -p binn-lab --release --bin r1 -- --enable-r1 \
--out results/r1_composition.md
```
