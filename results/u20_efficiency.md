# U18-U20 / Gate G5 — throughput and efficiency

**Exploratory post-G2 override.** Historical protocol-v2 Gate G2 FAIL (`c1-118207fbc3eaba53`) remains preserved; this run uses C1 protocol v30.

- schedule: scientific
- C1 config hash: `c1-880e206aacc5aec9`
- upstream G2 verdict: **DEGENERATE**
- G5 verdict: **DEGENERATE**
- seeds aggregated: 20
- activity sparsity (local): 0.0156
- local accuracy: 0.4920
- parameter-matched dense accuracy: 0.5000

## Statistical Gate (G5)

- unified verdict: **DEGENERATE**

### Primary & harness checks (95% Student-t CI)

| Kind | Check | Mean | 95% Student-t CI | Cohen's dz | Threshold | Status |
|---|---|---:|---|---:|---|---|
| harness | upstream_g2_harness_valid | — | G2 verdict=DEGENERATE | — | G2 verdict != INVALID_HARNESS | ok |
| harness | complete_multiseed_budgets | — | seeds=20, local_budgets=20, matched_budgets=20 | — | all seeds have local & comparator budgets | ok |
| primary | upstream_gate_g2_pass | — | upstream G2=DEGENERATE | — | GateG2Verdict::Pass | missed |
| primary | accuracy_non_inferiority (local - dense_matched) | -0.0080 | [-0.0195, 0.0035] (df=19, t=2.093) | -0.325 | CI95_low >= -0.0200 | ok |
| primary | work_per_accuracy_superiority (dense_matched - local) | 287878.9413 | [235827.2207, 339930.6620] (df=19, t=2.093) | 2.588 | CI95_low > 0.0000 | ok |

### Negative controls

| Control | Mean | 95% Student-t CI | Cohen's dz | Criterion | Status |
|---|---:|---|---:|---|---|
| local_accuracy_minus_chance | -0.0080 | [-0.0195, 0.0035] (df=19, t=2.093) | -0.325 | CI95_low > 0.0000 | alert |
| f5_work_vs_activity_ratio | 362101.2121 | [357579.9240, 366622.5003] (df=19, t=2.093) | 37.482 | diagnostic (> 1.0 confirms event overhead) | ok |

### Readout audits

| Arm | Accuracy | 95% CI | Constant-predictor baseline | n | Distinct predictions | Distinct states | Defects |
|---|---:|---|---:|---:|---:|---:|---|
| local-assembly | 0.4920 | [0.4611, 0.5230] | 0.5000 | 1000 | 2 | 1 | ConstantPrediction, StimulusNotDelivered |
| dense-local | 0.5000 | [0.4691, 0.5309] | 0.5000 | 1000 | 1 | 1 | ConstantPrediction, StimulusNotDelivered, EqualsMajorityClass |
| dense-matched | 0.5000 | [0.4691, 0.5309] | 0.5000 | 1000 | 1 | 1 | ConstantPrediction, StimulusNotDelivered, EqualsMajorityClass |

## U18 partitioned delta engine (F1 adaptive)

| parity with sequential | graph cut edges | sequential seconds | adaptive partitioned seconds | always-rayon seconds |
|---|---:|---:|---:|---:|
| true | 0 | 0.000596 | 0.004185 | 0.001989 |

Parallel threshold: `PARALLEL_CELL_THRESHOLD=8` distinct cells/tick.

## U19 reset-aware scan training (F1 barriers)

| scanned steps | reset-free segments | sequential reset barriers | mean seg len | max seg len | barrier fraction | scan headroom | wall seconds |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 250000 | 251 | 250 | 996.02 | 997 | 0.001000 | 0.999000 | 0.004998 |

## U20 measured work disclosure (aggregated across all 20 seeds)

| condition | accuracy | mean modeled work/accuracy | mean wall seconds | max peak RSS bytes |
|---|---:|---:|---:|---:|
| local assembly | 0.4920 | 1522900.5587 | 0.003661 | 7163904 |
| dense local | 0.5000 | 4999292.0000 | 0.007736 | 7163904 |
| dense parameter-matched | 0.5000 | 1810779.5000 | 0.006912 | 7163904 |

## F5 activity≠compute accounting (mean per-seed counters)

| condition | activity sparsity | event_work | naive_activity_work (N×a) | work_vs_activity_ratio | source_spikes | synaptic_deliveries |
|---|---:|---:|---:|---:|---:|---:|
| local assembly | 0.0156 | 746832.0 | 2.1 | 362100.36 | 817 | 14348 |
| dense local | 0.0156 | 2499646.0 | 2.1 | 1211949.58 | 1007 | 66820 |
| dense parameter-matched | 0.0156 | 905388.0 | 2.1 | 438976.00 | 1007 | 44398 |

Modeled work uses disjoint source-spike, delivery, cell-update, and plasticity-update counters. It is a work proxy, **not hardware energy**. Gate G5 requires upstream Gate G2 PASS, paired 95% Student-t accuracy non-inferiority (margin 0.02), paired 95% Student-t work/accuracy superiority, and non-degenerate readout audits. F5 ratio ≫ 1 means sparse activity understates event/queue work.
