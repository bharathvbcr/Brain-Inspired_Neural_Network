# C3 v2 — K-step variational predictive coding vs matched backpropagation

**Exploratory post-G2 preregistration.** Canonical C1 protocol-v2 hash `c1-118207fbc3eaba53` remains a FAIL. Frozen R2 G4 reports are unchanged. Every predictive coding state and weight update is strictly local to adjacent areas `l` and `l+1` with zero global gradient transport and zero intermediate per-layer oracle targets.

- protocol version: 2
- verdict: **MEASURED**
- seeds: 20
- depth: 1..=8
- train/test per depth×seed: 2000/500
- D* accuracy floor: 0.650
- matched backprop label: `PC_MATCHED_PARAMETER_COMPUTE_BACKPROP_BASELINE`
- production forward parity: **PASS**
- wall-clock: 12.68s

## Preregistered hyperparameter grid & validation selection

Grid: `eta_w in {0.01, 0.03, 0.08}`, `alpha_x in {0.05, 0.1, 0.2}`, `K in {5, 10, 20}`, `lambda in {0.0, 1e-4}` tuned on a disjoint validation seed.

| arm | selected hyperparams | val accuracy |
|---|---|---:|
| `variational-pc-k5` | `eta_w=0.08, alpha_x=0.2, K=5, lambda=0.0001` | 0.5480 |
| `variational-pc-k10` | `eta_w=0.08, alpha_x=0.1, K=10, lambda=0.0001` | 0.5560 |
| `variational-pc-k20` | `eta_w=0.08, alpha_x=0.05, K=20, lambda=0.0001` | 0.5500 |
| `matched-backprop` | `lr=0.03, lambda=0.0001` | 0.5320 |

## Summary D* and preregistered kill criteria

| arm | D* (floor 0.650) |
|---|---:|
| `variational-pc-k5` | 3 |
| `variational-pc-k10` | 3 |
| `variational-pc-k20` | 3 |
| `matched-backprop-1x` | 4 |
| `matched-backprop-compute` | 6 |

- max free-energy non-decrease fraction at K=20: `0.0000` (kill threshold: `> 0.1000`)
- preregistered kill criteria (`D* < 6` at `K=20` or non-decrease `> 10%`): **TRIGGERED**

## Accuracy vs compute by depth

| depth | arm | mean | variance | ±95% CI | FE ratio | FE non-dec | MACs/sample | compute vs 1x BP |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | `matched-backprop-1x` | 1.0000 | 0.000000 | 0.0000 | 1.0000 | 0.0000 | 32.0 | 1.00x |
| 1 | `variational-pc-k5` | 1.0000 | 0.000000 | 0.0000 | 1.0000 | 0.0000 | 128.0 | 4.00x |
| 1 | `variational-pc-k10` | 1.0000 | 0.000000 | 0.0000 | 1.0000 | 0.0000 | 208.0 | 6.50x |
| 1 | `variational-pc-k20` | 1.0000 | 0.000000 | 0.0000 | 1.0000 | 0.0000 | 368.0 | 11.50x |
| 1 | `matched-backprop-compute(12x)` | 1.0000 | 0.000000 | 0.0000 | 1.0000 | 0.0000 | 384.0 | 12.00x |
| 2 | `matched-backprop-1x` | 1.0000 | 0.000000 | 0.0000 | 1.0000 | 0.0000 | 80.0 | 1.00x |
| 2 | `variational-pc-k5` | 0.7899 | 0.007497 | 0.0379 | 0.2851 | 0.0000 | 336.0 | 4.20x |
| 2 | `variational-pc-k10` | 0.8084 | 0.011714 | 0.0474 | 0.3065 | 0.0000 | 576.0 | 7.20x |
| 2 | `variational-pc-k20` | 0.8245 | 0.012975 | 0.0499 | 0.3186 | 0.0000 | 1056.0 | 13.20x |
| 2 | `matched-backprop-compute(13x)` | 1.0000 | 0.000000 | 0.0000 | 1.0000 | 0.0000 | 1040.0 | 13.00x |
| 3 | `matched-backprop-1x` | 0.8146 | 0.010558 | 0.0450 | 1.0000 | 0.0000 | 128.0 | 1.00x |
| 3 | `variational-pc-k5` | 0.7518 | 0.000847 | 0.0128 | 0.2300 | 0.0000 | 544.0 | 4.25x |
| 3 | `variational-pc-k10` | 0.7585 | 0.000915 | 0.0133 | 0.2350 | 0.0000 | 944.0 | 7.38x |
| 3 | `variational-pc-k20` | 0.7602 | 0.000721 | 0.0118 | 0.2374 | 0.0000 | 1744.0 | 13.62x |
| 3 | `matched-backprop-compute(14x)` | 1.0000 | 0.000000 | 0.0000 | 1.0000 | 0.0000 | 1792.0 | 14.00x |
| 4 | `matched-backprop-1x` | 0.7675 | 0.006342 | 0.0349 | 1.0000 | 0.0000 | 176.0 | 1.00x |
| 4 | `variational-pc-k5` | 0.5221 | 0.001797 | 0.0186 | 0.2119 | 0.0000 | 752.0 | 4.27x |
| 4 | `variational-pc-k10` | 0.5248 | 0.002569 | 0.0222 | 0.2170 | 0.0000 | 1312.0 | 7.45x |
| 4 | `variational-pc-k20` | 0.5224 | 0.002501 | 0.0219 | 0.2192 | 0.0000 | 2432.0 | 13.82x |
| 4 | `matched-backprop-compute(14x)` | 0.9222 | 0.014958 | 0.0536 | 1.0000 | 0.0000 | 2464.0 | 14.00x |
| 5 | `matched-backprop-1x` | 0.5501 | 0.008343 | 0.0400 | 1.0000 | 0.0000 | 224.0 | 1.00x |
| 5 | `variational-pc-k5` | 0.5336 | 0.001934 | 0.0193 | 0.2050 | 0.0000 | 960.0 | 4.29x |
| 5 | `variational-pc-k10` | 0.5346 | 0.001946 | 0.0193 | 0.2111 | 0.0000 | 1680.0 | 7.50x |
| 5 | `variational-pc-k20` | 0.5321 | 0.002142 | 0.0203 | 0.2140 | 0.0000 | 3120.0 | 13.93x |
| 5 | `matched-backprop-compute(14x)` | 0.7733 | 0.012756 | 0.0495 | 1.0000 | 0.0000 | 3136.0 | 14.00x |
| 6 | `matched-backprop-1x` | 0.5018 | 0.000482 | 0.0096 | 1.0000 | 0.0000 | 272.0 | 1.00x |
| 6 | `variational-pc-k5` | 0.5043 | 0.000451 | 0.0093 | 0.2053 | 0.0000 | 1168.0 | 4.29x |
| 6 | `variational-pc-k10` | 0.5020 | 0.000437 | 0.0092 | 0.2111 | 0.0000 | 2048.0 | 7.53x |
| 6 | `variational-pc-k20` | 0.5055 | 0.000642 | 0.0111 | 0.2136 | 0.0000 | 3808.0 | 14.00x |
| 6 | `matched-backprop-compute(14x)` | 0.6552 | 0.015322 | 0.0542 | 1.0000 | 0.0000 | 3808.0 | 14.00x |
| 7 | `matched-backprop-1x` | 0.4994 | 0.000460 | 0.0094 | 1.0000 | 0.0000 | 320.0 | 1.00x |
| 7 | `variational-pc-k5` | 0.4942 | 0.000743 | 0.0119 | 0.2002 | 0.0000 | 1376.0 | 4.30x |
| 7 | `variational-pc-k10` | 0.4945 | 0.000877 | 0.0130 | 0.2067 | 0.0000 | 2416.0 | 7.55x |
| 7 | `variational-pc-k20` | 0.4930 | 0.000534 | 0.0101 | 0.2096 | 0.0000 | 4496.0 | 14.05x |
| 7 | `matched-backprop-compute(14x)` | 0.5579 | 0.014245 | 0.0523 | 1.0000 | 0.0000 | 4480.0 | 14.00x |
| 8 | `matched-backprop-1x` | 0.5127 | 0.000573 | 0.0105 | 1.0000 | 0.0000 | 368.0 | 1.00x |
| 8 | `variational-pc-k5` | 0.5039 | 0.000516 | 0.0100 | 0.2104 | 0.0000 | 1584.0 | 4.30x |
| 8 | `variational-pc-k10` | 0.5042 | 0.000590 | 0.0106 | 0.2159 | 0.0000 | 2784.0 | 7.57x |
| 8 | `variational-pc-k20` | 0.5046 | 0.000654 | 0.0112 | 0.2183 | 0.0000 | 5184.0 | 14.09x |
| 8 | `matched-backprop-compute(14x)` | 0.5018 | 0.000338 | 0.0081 | 1.0000 | 0.0000 | 5152.0 | 14.00x |

## Forward and leakage contract

| check | passed |
|---|---|
| topology | true |
| initial weights | true |
| frozen examples | true |
| initial predictions | true |
| initial winners | true |
| initial charges | true |
| forward target independence | true |
| no test updates | true |
