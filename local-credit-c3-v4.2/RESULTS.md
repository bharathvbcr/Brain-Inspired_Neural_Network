# Protocol v4.2 (`local-credit-c3-v4.2`) — Strict-Local Clipping, Hard k-WTA Sparsity Sweep & Binary-Spike STE Results

- Frozen `config.json` SHA-256: `6f54cdbd676b8713380902c7494986d6349314e72fcc3179617a7d881c6f05d9`
- Forward architecture: `H = 32`, `beta = 0.5`, strictly matched `P(D) = 2112D + 132` across all arms
- Strict locality: `dkp-pc-opcond-strict-local` clamps every forward and feedback synapse independently to `[-5.0, 5.0]` with zero `global_norm()` coupling
- Validation seeds: `9001..=9003`; Fresh test seeds: `101..=112` (`n = 12`, `t_crit = 2.200985`)
- Splits: strict 75%/25% zero-overlap disjoint splits for `D >= 4`
- Kill gate: `D* >= 6` (95% LCB >= 0.650) OR `>= 80.0%` chance-to-BPTT gap closed at `D = 6`

## Cross-Dynamics Overview (`D = 6`)

| Dynamics | Active Fraction | Arm | Selected LR | D* | D=6 Disjoint Mean ± SD | D=6 95% LCB | Gap Closed @ D=6 | Verdict |
|---|---:|---|---:|---:|---:|---:|---:|---|
| `smooth` | 100.0% | `bptt-terminal` | 0.050 | 6 | 1.0000 ± 0.0000 | 1.0000 | 100.0% | REFERENCE |
| `smooth` | 100.0% | `dfp-2026` | 0.050 | 3 | 0.3021 ± 0.0957 | 0.2413 | 6.9% | KILL |
| `smooth` | 100.0% | `dkp-pc-opcond-strict-local` | 0.150 | 6 | 1.0000 ± 0.0000 | 1.0000 | 100.0% | PASS |
| `hard-wta-k8-ste` | 25.0% (8/32) | `bptt-terminal` | 0.050 | 6 | 0.8815 ± 0.1783 | 0.7682 | 100.0% | REFERENCE |
| `hard-wta-k8-ste` | 25.0% (8/32) | `dfp-2026` | 0.150 | 3 | 0.4010 ± 0.0681 | 0.3578 | 23.9% | KILL |
| `hard-wta-k8-ste` | 25.0% (8/32) | `dkp-pc-opcond-strict-local` | 0.150 | 6 | 0.8932 ± 0.1554 | 0.7945 | 101.9% | PASS |
| `hard-wta-k4-ste` | 12.5% (4/32) | `bptt-terminal` | 0.050 | 5 | 0.4375 ± 0.1466 | 0.3444 | 100.0% | REFERENCE (COLLAPSED) |
| `hard-wta-k4-ste` | 12.5% (4/32) | `dfp-2026` | 0.050 | 3 | 0.3607 ± 0.0743 | 0.3135 | 59.0% | KILL |
| `hard-wta-k4-ste` | 12.5% (4/32) | `dkp-pc-opcond-strict-local` | 0.050 | 4 | 0.3672 ± 0.0675 | 0.3243 | 62.5% | KILL |
| `hard-wta-k2-ste` | 6.25% (2/32) | `bptt-terminal` | 0.050 | 3 | 0.4323 ± 0.0509 | 0.4000 | 100.0% | REFERENCE (COLLAPSED) |
| `hard-wta-k2-ste` | 6.25% (2/32) | `dfp-2026` | 0.005 | 3 | 0.3984 ± 0.0671 | 0.3558 | 81.4% | KILL |
| `hard-wta-k2-ste` | 6.25% (2/32) | `dkp-pc-opcond-strict-local` | 0.050 | 3 | 0.4010 ± 0.0571 | 0.3648 | 82.9% | KILL |
| `hard-wta-k1-ste` | 3.125% (1/32) | `bptt-terminal` | 0.015 | 3 | 0.4414 ± 0.0422 | 0.4146 | 100.0% | REFERENCE (COLLAPSED) |
| `hard-wta-k1-ste` | 3.125% (1/32) | `dfp-2026` | 0.150 | 3 | 0.4583 ± 0.0731 | 0.4119 | 108.8% | KILL |
| `hard-wta-k1-ste` | 3.125% (1/32) | `dkp-pc-opcond-strict-local` | 0.015 | 2 | 0.4414 ± 0.0383 | 0.4170 | 100.0% | KILL |
| `binary-spike-ste` | event-driven {0,1} | `bptt-terminal` | 0.150 | 6 | 0.9948 ± 0.0180 | 0.9833 | 100.0% | REFERENCE |
| `binary-spike-ste` | event-driven {0,1} | `dfp-2026` | 0.150 | 3 | 0.3854 ± 0.0936 | 0.3260 | 18.2% | KILL |
| `binary-spike-ste` | event-driven {0,1} | `dkp-pc-opcond-strict-local` | 0.150 | 6 | 0.9922 ± 0.0156 | 0.9823 | 99.7% | PASS |

## Dynamics: `smooth` (`D = 1..=6`)

### Summary & Kill Gate Verdict

| Arm | Selected LR | Forward Params (D=6) | Extra FB Params (D=6) | D* | D=6 Disjoint Mean ± SD | D=6 95% LCB | D=6 Full-Space Mean | Gap Closed @ D=6 | Readout Audit | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `bptt-terminal` | 0.050 | 12804 | 0 | 6 | 1.0000 ± 0.0000 | 1.0000 | 1.0000 | 100.0% | 72/72 | REFERENCE |
| `dfp-2026` | 0.050 | 12804 | 768 | 3 | 0.3021 ± 0.0957 | 0.2413 | 0.5615 | 6.9% | 72/72 | KILL |
| `dkp-pc-opcond-strict-local` | 0.150 | 12804 | 12416 | 6 | 1.0000 ± 0.0000 | 1.0000 | 1.0000 | 100.0% | 72/72 | PASS |

### Validation LR Grid (Mean Disjoint Accuracy Across `D = 4..=6`, Seeds `9001..=9003`)

| Arm | lr=0.005 | lr=0.015 | lr=0.050 | lr=0.150 | Selected LR |
|---|---:|---:|---:|---:|---:|
| `bptt-terminal` | 0.5990 | 0.9878 | 1.0000 | 1.0000 | 0.050 |
| `dfp-2026` | 0.3212 | 0.3646 | 0.4045 | 0.3611 | 0.050 |
| `dkp-pc-opcond-strict-local` | 0.4965 | 0.7743 | 0.9913 | 1.0000 | 0.150 |

### Disjoint Held-Out & Full-Space Accuracy by Depth (`D = 1..=6`)

| Depth | Forward Params | Arm | Disjoint Mean | SD | 95% LCB | Full-Space Mean |
|---:|---:|---|---:|---:|---:|---:|
| 1 | 2244 | `bptt-terminal` | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| 1 | 2244 | `dfp-2026` | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| 1 | 2244 | `dkp-pc-opcond-strict-local` | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| 2 | 4356 | `bptt-terminal` | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| 2 | 4356 | `dfp-2026` | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| 2 | 4356 | `dkp-pc-opcond-strict-local` | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| 3 | 6468 | `bptt-terminal` | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| 3 | 6468 | `dfp-2026` | 0.9870 | 0.0281 | 0.9691 | 0.9870 |
| 3 | 6468 | `dkp-pc-opcond-strict-local` | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| 4 | 8580 | `bptt-terminal` | 0.9740 | 0.0728 | 0.9277 | 0.9935 |
| 4 | 8580 | `dfp-2026` | 0.4219 | 0.1829 | 0.3056 | 0.8398 |
| 4 | 8580 | `dkp-pc-opcond-strict-local` | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| 5 | 10692 | `bptt-terminal` | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| 5 | 10692 | `dfp-2026` | 0.3958 | 0.1951 | 0.2719 | 0.7253 |
| 5 | 10692 | `dkp-pc-opcond-strict-local` | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| 6 | 12804 | `bptt-terminal` | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| 6 | 12804 | `dfp-2026` | 0.3021 | 0.0957 | 0.2413 | 0.5615 |
| 6 | 12804 | `dkp-pc-opcond-strict-local` | 1.0000 | 0.0000 | 1.0000 | 1.0000 |

## Dynamics: `hard-wta-k8-ste` (`D = 1..=6`)

### Summary & Kill Gate Verdict

| Arm | Selected LR | Forward Params (D=6) | Extra FB Params (D=6) | D* | D=6 Disjoint Mean ± SD | D=6 95% LCB | D=6 Full-Space Mean | Gap Closed @ D=6 | Readout Audit | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `bptt-terminal` | 0.050 | 12804 | 0 | 6 | 0.8815 ± 0.1783 | 0.7682 | 0.9274 | 100.0% | 72/72 | REFERENCE |
| `dfp-2026` | 0.150 | 12804 | 768 | 3 | 0.4010 ± 0.0681 | 0.3578 | 0.5189 | 23.9% | 72/72 | KILL |
| `dkp-pc-opcond-strict-local` | 0.150 | 12804 | 12416 | 6 | 0.8932 ± 0.1554 | 0.7945 | 0.9183 | 101.9% | 72/72 | PASS |

### Validation LR Grid (Mean Disjoint Accuracy Across `D = 4..=6`, Seeds `9001..=9003`)

| Arm | lr=0.005 | lr=0.015 | lr=0.050 | lr=0.150 | Selected LR |
|---|---:|---:|---:|---:|---:|
| `bptt-terminal` | 0.4271 | 0.7292 | 1.0000 | 1.0000 | 0.050 |
| `dfp-2026` | 0.3160 | 0.3663 | 0.3403 | 0.4288 | 0.150 |
| `dkp-pc-opcond-strict-local` | 0.4115 | 0.6684 | 0.8976 | 0.9323 | 0.150 |

### Disjoint Held-Out & Full-Space Accuracy by Depth (`D = 1..=6`)

| Depth | Forward Params | Arm | Disjoint Mean | SD | 95% LCB | Full-Space Mean |
|---:|---:|---|---:|---:|---:|---:|
| 1 | 2244 | `bptt-terminal` | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| 1 | 2244 | `dfp-2026` | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| 1 | 2244 | `dkp-pc-opcond-strict-local` | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| 2 | 4356 | `bptt-terminal` | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| 2 | 4356 | `dfp-2026` | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| 2 | 4356 | `dkp-pc-opcond-strict-local` | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| 3 | 6468 | `bptt-terminal` | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| 3 | 6468 | `dfp-2026` | 0.8750 | 0.0904 | 0.8176 | 0.8750 |
| 3 | 6468 | `dkp-pc-opcond-strict-local` | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| 4 | 8580 | `bptt-terminal` | 0.9635 | 0.0775 | 0.9143 | 0.9909 |
| 4 | 8580 | `dfp-2026` | 0.4323 | 0.2189 | 0.2932 | 0.7448 |
| 4 | 8580 | `dkp-pc-opcond-strict-local` | 0.9792 | 0.0722 | 0.9333 | 0.9948 |
| 5 | 10692 | `bptt-terminal` | 0.9974 | 0.0090 | 0.9917 | 0.9993 |
| 5 | 10692 | `dfp-2026` | 0.3516 | 0.0962 | 0.2904 | 0.6003 |
| 5 | 10692 | `dkp-pc-opcond-strict-local` | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| 6 | 12804 | `bptt-terminal` | 0.8815 | 0.1783 | 0.7682 | 0.9274 |
| 6 | 12804 | `dfp-2026` | 0.4010 | 0.0681 | 0.3578 | 0.5189 |
| 6 | 12804 | `dkp-pc-opcond-strict-local` | 0.8932 | 0.1554 | 0.7945 | 0.9183 |

## Dynamics: `hard-wta-k4-ste` (`D = 1..=6`)

### Summary & Kill Gate Verdict

| Arm | Selected LR | Forward Params (D=6) | Extra FB Params (D=6) | D* | D=6 Disjoint Mean ± SD | D=6 95% LCB | D=6 Full-Space Mean | Gap Closed @ D=6 | Readout Audit | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `bptt-terminal` | 0.050 | 12804 | 0 | 5 | 0.4375 ± 0.1466 | 0.3444 | 0.5557 | 100.0% | 72/72 | REFERENCE (COLLAPSED) |
| `dfp-2026` | 0.050 | 12804 | 768 | 3 | 0.3607 ± 0.0743 | 0.3135 | 0.5075 | 59.0% | 72/72 | KILL |
| `dkp-pc-opcond-strict-local` | 0.050 | 12804 | 12416 | 4 | 0.3672 ± 0.0675 | 0.3243 | 0.5000 | 62.5% | 72/72 | KILL |

### Validation LR Grid (Mean Disjoint Accuracy Across `D = 4..=6`, Seeds `9001..=9003`)

| Arm | lr=0.005 | lr=0.015 | lr=0.050 | lr=0.150 | Selected LR |
|---|---:|---:|---:|---:|---:|
| `bptt-terminal` | 0.3472 | 0.5434 | 0.6337 | 0.6233 | 0.050 |
| `dfp-2026` | 0.3472 | 0.2951 | 0.3628 | 0.3594 | 0.050 |
| `dkp-pc-opcond-strict-local` | 0.3455 | 0.5625 | 0.6806 | 0.6354 | 0.050 |

### Disjoint Held-Out & Full-Space Accuracy by Depth (`D = 1..=6`)

| Depth | Forward Params | Arm | Disjoint Mean | SD | 95% LCB | Full-Space Mean |
|---:|---:|---|---:|---:|---:|---:|
| 1 | 2244 | `bptt-terminal` | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| 1 | 2244 | `dfp-2026` | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| 1 | 2244 | `dkp-pc-opcond-strict-local` | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| 2 | 4356 | `bptt-terminal` | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| 2 | 4356 | `dfp-2026` | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| 2 | 4356 | `dkp-pc-opcond-strict-local` | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| 3 | 6468 | `bptt-terminal` | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| 3 | 6468 | `dfp-2026` | 0.8255 | 0.0645 | 0.7845 | 0.8255 |
| 3 | 6468 | `dkp-pc-opcond-strict-local` | 0.9844 | 0.0452 | 0.9557 | 0.9844 |
| 4 | 8580 | `bptt-terminal` | 0.8750 | 0.1435 | 0.7838 | 0.9453 |
| 4 | 8580 | `dfp-2026` | 0.3594 | 0.1413 | 0.2696 | 0.6458 |
| 4 | 8580 | `dkp-pc-opcond-strict-local` | 0.8333 | 0.1393 | 0.7448 | 0.9128 |
| 5 | 10692 | `bptt-terminal` | 0.7031 | 0.0771 | 0.6541 | 0.7826 |
| 5 | 10692 | `dfp-2026` | 0.3516 | 0.0915 | 0.2934 | 0.5716 |
| 5 | 10692 | `dkp-pc-opcond-strict-local` | 0.6250 | 0.0811 | 0.5735 | 0.7572 |
| 6 | 12804 | `bptt-terminal` | 0.4375 | 0.1466 | 0.3444 | 0.5557 |
| 6 | 12804 | `dfp-2026` | 0.3607 | 0.0743 | 0.3135 | 0.5075 |
| 6 | 12804 | `dkp-pc-opcond-strict-local` | 0.3672 | 0.0675 | 0.3243 | 0.5000 |

## Dynamics: `hard-wta-k2-ste` (`D = 1..=6`)

### Summary & Kill Gate Verdict

| Arm | Selected LR | Forward Params (D=6) | Extra FB Params (D=6) | D* | D=6 Disjoint Mean ± SD | D=6 95% LCB | D=6 Full-Space Mean | Gap Closed @ D=6 | Readout Audit | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `bptt-terminal` | 0.050 | 12804 | 0 | 3 | 0.4323 ± 0.0509 | 0.4000 | 0.5042 | 100.0% | 72/72 | REFERENCE (COLLAPSED) |
| `dfp-2026` | 0.005 | 12804 | 768 | 3 | 0.3984 ± 0.0671 | 0.3558 | 0.5046 | 81.4% | 72/72 | KILL |
| `dkp-pc-opcond-strict-local` | 0.050 | 12804 | 12416 | 3 | 0.4010 ± 0.0571 | 0.3648 | 0.5042 | 82.9% | 72/72 | KILL |

### Validation LR Grid (Mean Disjoint Accuracy Across `D = 4..=6`, Seeds `9001..=9003`)

| Arm | lr=0.005 | lr=0.015 | lr=0.050 | lr=0.150 | Selected LR |
|---|---:|---:|---:|---:|---:|
| `bptt-terminal` | 0.3090 | 0.3889 | 0.4896 | 0.4583 | 0.050 |
| `dfp-2026` | 0.3628 | 0.3594 | 0.3316 | 0.3264 | 0.005 |
| `dkp-pc-opcond-strict-local` | 0.2986 | 0.3507 | 0.4722 | 0.4306 | 0.050 |

### Disjoint Held-Out & Full-Space Accuracy by Depth (`D = 1..=6`)

| Depth | Forward Params | Arm | Disjoint Mean | SD | 95% LCB | Full-Space Mean |
|---:|---:|---|---:|---:|---:|---:|
| 1 | 2244 | `bptt-terminal` | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| 1 | 2244 | `dfp-2026` | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| 1 | 2244 | `dkp-pc-opcond-strict-local` | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| 2 | 4356 | `bptt-terminal` | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| 2 | 4356 | `dfp-2026` | 0.9948 | 0.0180 | 0.9833 | 0.9948 |
| 2 | 4356 | `dkp-pc-opcond-strict-local` | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| 3 | 6468 | `bptt-terminal` | 0.9167 | 0.0973 | 0.8548 | 0.9167 |
| 3 | 6468 | `dfp-2026` | 0.7552 | 0.0593 | 0.7175 | 0.7552 |
| 3 | 6468 | `dkp-pc-opcond-strict-local` | 0.8958 | 0.1000 | 0.8323 | 0.8958 |
| 4 | 8580 | `bptt-terminal` | 0.5833 | 0.1650 | 0.4785 | 0.6927 |
| 4 | 8580 | `dfp-2026` | 0.3177 | 0.1013 | 0.2533 | 0.5547 |
| 4 | 8580 | `dkp-pc-opcond-strict-local` | 0.5312 | 0.0942 | 0.4714 | 0.6953 |
| 5 | 10692 | `bptt-terminal` | 0.5052 | 0.1518 | 0.4087 | 0.6172 |
| 5 | 10692 | `dfp-2026` | 0.3620 | 0.0588 | 0.3246 | 0.5208 |
| 5 | 10692 | `dkp-pc-opcond-strict-local` | 0.4401 | 0.1853 | 0.3223 | 0.6022 |
| 6 | 12804 | `bptt-terminal` | 0.4323 | 0.0509 | 0.4000 | 0.5042 |
| 6 | 12804 | `dfp-2026` | 0.3984 | 0.0671 | 0.3558 | 0.5046 |
| 6 | 12804 | `dkp-pc-opcond-strict-local` | 0.4010 | 0.0571 | 0.3648 | 0.5042 |

## Dynamics: `hard-wta-k1-ste` (`D = 1..=6`)

### Summary & Kill Gate Verdict

| Arm | Selected LR | Forward Params (D=6) | Extra FB Params (D=6) | D* | D=6 Disjoint Mean ± SD | D=6 95% LCB | D=6 Full-Space Mean | Gap Closed @ D=6 | Readout Audit | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `bptt-terminal` | 0.015 | 12804 | 0 | 3 | 0.4414 ± 0.0422 | 0.4146 | 0.5000 | 100.0% | 72/72 | REFERENCE (COLLAPSED) |
| `dfp-2026` | 0.150 | 12804 | 768 | 3 | 0.4583 ± 0.0731 | 0.4119 | 0.4938 | 108.8% | 72/72 | KILL |
| `dkp-pc-opcond-strict-local` | 0.015 | 12804 | 12416 | 2 | 0.4414 ± 0.0383 | 0.4170 | 0.5000 | 100.0% | 72/72 | KILL |

### Validation LR Grid (Mean Disjoint Accuracy Across `D = 4..=6`, Seeds `9001..=9003`)

| Arm | lr=0.005 | lr=0.015 | lr=0.050 | lr=0.150 | Selected LR |
|---|---:|---:|---:|---:|---:|
| `bptt-terminal` | 0.2378 | 0.4167 | 0.3889 | 0.4045 | 0.015 |
| `dfp-2026` | 0.3056 | 0.3299 | 0.3125 | 0.3698 | 0.150 |
| `dkp-pc-opcond-strict-local` | 0.2292 | 0.4201 | 0.3906 | 0.4132 | 0.015 |

### Disjoint Held-Out & Full-Space Accuracy by Depth (`D = 1..=6`)

| Depth | Forward Params | Arm | Disjoint Mean | SD | 95% LCB | Full-Space Mean |
|---:|---:|---|---:|---:|---:|---:|
| 1 | 2244 | `bptt-terminal` | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| 1 | 2244 | `dfp-2026` | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| 1 | 2244 | `dkp-pc-opcond-strict-local` | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| 2 | 4356 | `bptt-terminal` | 0.8594 | 0.1070 | 0.7914 | 0.8594 |
| 2 | 4356 | `dfp-2026` | 0.9948 | 0.0180 | 0.9833 | 0.9948 |
| 2 | 4356 | `dkp-pc-opcond-strict-local` | 0.8958 | 0.0936 | 0.8364 | 0.8958 |
| 3 | 6468 | `bptt-terminal` | 0.7135 | 0.0764 | 0.6650 | 0.7135 |
| 3 | 6468 | `dfp-2026` | 0.7135 | 0.0513 | 0.6809 | 0.7135 |
| 3 | 6468 | `dkp-pc-opcond-strict-local` | 0.6432 | 0.1165 | 0.5692 | 0.6432 |
| 4 | 8580 | `bptt-terminal` | 0.3594 | 0.0805 | 0.3082 | 0.5000 |
| 4 | 8580 | `dfp-2026` | 0.2604 | 0.1026 | 0.1952 | 0.4870 |
| 4 | 8580 | `dkp-pc-opcond-strict-local` | 0.3333 | 0.0814 | 0.2816 | 0.5065 |
| 5 | 10692 | `bptt-terminal` | 0.3984 | 0.0444 | 0.3702 | 0.4993 |
| 5 | 10692 | `dfp-2026` | 0.3646 | 0.0539 | 0.3304 | 0.4928 |
| 5 | 10692 | `dkp-pc-opcond-strict-local` | 0.4036 | 0.0631 | 0.3635 | 0.5007 |
| 6 | 12804 | `bptt-terminal` | 0.4414 | 0.0422 | 0.4146 | 0.5000 |
| 6 | 12804 | `dfp-2026` | 0.4583 | 0.0731 | 0.4119 | 0.4938 |
| 6 | 12804 | `dkp-pc-opcond-strict-local` | 0.4414 | 0.0383 | 0.4170 | 0.5000 |

## Dynamics: `binary-spike-ste` (`D = 1..=6`)

### Summary & Kill Gate Verdict

| Arm | Selected LR | Forward Params (D=6) | Extra FB Params (D=6) | D* | D=6 Disjoint Mean ± SD | D=6 95% LCB | D=6 Full-Space Mean | Gap Closed @ D=6 | Readout Audit | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `bptt-terminal` | 0.150 | 12804 | 0 | 6 | 0.9948 ± 0.0180 | 0.9833 | 0.9971 | 100.0% | 72/72 | REFERENCE |
| `dfp-2026` | 0.150 | 12804 | 768 | 3 | 0.3854 ± 0.0936 | 0.3260 | 0.5120 | 18.2% | 72/72 | KILL |
| `dkp-pc-opcond-strict-local` | 0.150 | 12804 | 12416 | 6 | 0.9922 ± 0.0156 | 0.9823 | 0.9980 | 99.7% | 72/72 | PASS |

### Validation LR Grid (Mean Disjoint Accuracy Across `D = 4..=6`, Seeds `9001..=9003`)

| Arm | lr=0.005 | lr=0.015 | lr=0.050 | lr=0.150 | Selected LR |
|---|---:|---:|---:|---:|---:|
| `bptt-terminal` | 0.6944 | 0.9028 | 0.9653 | 0.9861 | 0.150 |
| `dfp-2026` | 0.3542 | 0.3663 | 0.4028 | 0.4062 | 0.150 |
| `dkp-pc-opcond-strict-local` | 0.5833 | 0.9028 | 0.9618 | 0.9774 | 0.150 |

### Disjoint Held-Out & Full-Space Accuracy by Depth (`D = 1..=6`)

| Depth | Forward Params | Arm | Disjoint Mean | SD | 95% LCB | Full-Space Mean |
|---:|---:|---|---:|---:|---:|---:|
| 1 | 2244 | `bptt-terminal` | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| 1 | 2244 | `dfp-2026` | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| 1 | 2244 | `dkp-pc-opcond-strict-local` | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| 2 | 4356 | `bptt-terminal` | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| 2 | 4356 | `dfp-2026` | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| 2 | 4356 | `dkp-pc-opcond-strict-local` | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| 3 | 6468 | `bptt-terminal` | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| 3 | 6468 | `dfp-2026` | 0.9740 | 0.0563 | 0.9382 | 0.9740 |
| 3 | 6468 | `dkp-pc-opcond-strict-local` | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| 4 | 8580 | `bptt-terminal` | 0.9062 | 0.1177 | 0.8315 | 0.9766 |
| 4 | 8580 | `dfp-2026` | 0.4375 | 0.2149 | 0.3010 | 0.7799 |
| 4 | 8580 | `dkp-pc-opcond-strict-local` | 0.8750 | 0.1162 | 0.8012 | 0.9688 |
| 5 | 10692 | `bptt-terminal` | 0.9792 | 0.0407 | 0.9533 | 0.9948 |
| 5 | 10692 | `dfp-2026` | 0.4401 | 0.1607 | 0.3380 | 0.6589 |
| 5 | 10692 | `dkp-pc-opcond-strict-local` | 0.9896 | 0.0204 | 0.9767 | 0.9941 |
| 6 | 12804 | `bptt-terminal` | 0.9948 | 0.0180 | 0.9833 | 0.9971 |
| 6 | 12804 | `dfp-2026` | 0.3854 | 0.0936 | 0.3260 | 0.5120 |
| 6 | 12804 | `dkp-pc-opcond-strict-local` | 0.9922 | 0.0156 | 0.9823 | 0.9980 |

