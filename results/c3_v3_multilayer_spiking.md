# C3 v3 — multi-layer spiking CSR credit-assignment benchmark

**Exploratory post-G2 protocol (`c3v3-*`).** Canonical C1 protocol-v2 hash `c1-118207fbc3eaba53` remains a FAIL. Frozen `c3-*`, `c3v2-*`, and `c3-bptt-*` presets remain unchanged for historical provenance.

- protocol version: 3
- verdict: **PILOT**
- seeds: 3
- depth sweep: 1..=4
- states / operations: 8 / 16 (chance = 0.1250)
- train / test budget per depth×seed: 120 / 60
- D* accuracy floor (contiguous 95% t-CI lower bound): 0.650
- mean activity sparsity (GC7): 0.003308
- zero oracle pulses in non-oracle arms: true
- negative controls within chance: true
- readout audits non-degenerate: true

> PILOT only: quick schedule validates multi-layer spiking mechanics and controls; run without `--quick` for a scientific D* measurement.

## Arm hashes and CI-gated contiguous D*

| arm | role | hash | D* (95% t-CI) | fatal audit defects |
|---|---|---|---:|---:|
| `broadcast-three-factor` | `local-spiking` | `c3v3-broadcast-three-factor-e8010c41acb8b16a` | none | 0 |
| `rpe-three-factor` | `local-spiking` | `c3v3-rpe-three-factor-8f607632725a92e0` | none | 0 |
| `eprop-postsynaptic` | `local-spiking` | `c3v3-eprop-postsynaptic-096454a401c5860e` | none | 0 |
| `dfa-fixed-feedback` | `local-spiking` | `c3v3-dfa-fixed-feedback-02fac3eea28689b6` | none | 0 |
| `superspike-bptt-baseline` | `C3_V3_MULTILAYER_SUPERSPIKE_BPTT_BASELINE` | `c3v3-superspike-bptt-baseline-13476a4b91215dc4` | none | 0 |
| `control-shuffled-target` | `negative-control` | `c3v3-control-shuffled-target-00de5ab6aced5d11` | none | 0 |
| `control-zero-plasticity` | `negative-control` | `c3v3-control-zero-plasticity-513f56e9d7bd38db` | none | 0 |

## Accuracy, 95% t-CI, readout audit, and sparsity by depth

| depth | arm | mean | 95% t-CI | variance | min n_test | min states | min preds | sparsity | fatal defects |
|---:|---|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | `broadcast-three-factor` | 0.1333 | [0.0505, 0.2161] | 0.001111 | 60 | 60 | 8 | 0.006250 | 0 |
| 1 | `rpe-three-factor` | 0.1333 | [0.0505, 0.2161] | 0.001111 | 60 | 60 | 8 | 0.006250 | 0 |
| 1 | `eprop-postsynaptic` | 0.1333 | [0.0505, 0.2161] | 0.001111 | 60 | 60 | 8 | 0.006250 | 0 |
| 1 | `dfa-fixed-feedback` | 0.1333 | [0.0505, 0.2161] | 0.001111 | 60 | 60 | 8 | 0.006250 | 0 |
| 1 | `superspike-bptt-baseline` | 0.1333 | [0.0505, 0.2161] | 0.001111 | 60 | 60 | 8 | 0.006250 | 0 |
| 1 | `control-shuffled-target` | 0.1333 | [0.0505, 0.2161] | 0.001111 | 60 | 60 | 8 | 0.006250 | 0 |
| 1 | `control-zero-plasticity` | 0.1333 | [0.0505, 0.2161] | 0.001111 | 60 | 60 | 8 | 0.006250 | 0 |
| 2 | `broadcast-three-factor` | 0.1000 | [0.0172, 0.1828] | 0.001111 | 60 | 43 | 8 | 0.003205 | 0 |
| 2 | `rpe-three-factor` | 0.1000 | [0.0000, 0.2095] | 0.001944 | 60 | 42 | 8 | 0.003205 | 0 |
| 2 | `eprop-postsynaptic` | 0.0944 | [0.0000, 0.1986] | 0.001759 | 60 | 46 | 8 | 0.003205 | 0 |
| 2 | `dfa-fixed-feedback` | 0.1222 | [0.0000, 0.2553] | 0.002870 | 60 | 49 | 8 | 0.003205 | 0 |
| 2 | `superspike-bptt-baseline` | 0.1222 | [0.0983, 0.1461] | 0.000093 | 60 | 45 | 8 | 0.003205 | 0 |
| 2 | `control-shuffled-target` | 0.1222 | [0.0590, 0.1855] | 0.000648 | 60 | 45 | 8 | 0.003205 | 0 |
| 2 | `control-zero-plasticity` | 0.0944 | [0.0000, 0.1986] | 0.001759 | 60 | 46 | 8 | 0.003205 | 0 |
| 3 | `broadcast-three-factor` | 0.1278 | [0.0645, 0.1910] | 0.000648 | 60 | 46 | 8 | 0.002155 | 0 |
| 3 | `rpe-three-factor` | 0.1167 | [0.1167, 0.1167] | 0.000000 | 60 | 46 | 8 | 0.002155 | 0 |
| 3 | `eprop-postsynaptic` | 0.1444 | [0.0000, 0.3357] | 0.005926 | 60 | 48 | 8 | 0.002155 | 0 |
| 3 | `dfa-fixed-feedback` | 0.1556 | [0.0000, 0.3598] | 0.006759 | 60 | 45 | 8 | 0.002155 | 0 |
| 3 | `superspike-bptt-baseline` | 0.1500 | [0.0405, 0.2595] | 0.001944 | 60 | 47 | 8 | 0.002155 | 0 |
| 3 | `control-shuffled-target` | 0.1444 | [0.0812, 0.2077] | 0.000648 | 60 | 47 | 8 | 0.002155 | 0 |
| 3 | `control-zero-plasticity` | 0.1000 | [0.0586, 0.1414] | 0.000278 | 60 | 49 | 8 | 0.002155 | 0 |
| 4 | `broadcast-three-factor` | 0.1444 | [0.0583, 0.2306] | 0.001204 | 60 | 44 | 8 | 0.001623 | 0 |
| 4 | `rpe-three-factor` | 0.1111 | [0.0479, 0.1744] | 0.000648 | 60 | 43 | 7 | 0.001623 | 0 |
| 4 | `eprop-postsynaptic` | 0.1000 | [0.1000, 0.1000] | 0.000000 | 60 | 46 | 8 | 0.001623 | 0 |
| 4 | `dfa-fixed-feedback` | 0.0944 | [0.0000, 0.1986] | 0.001759 | 60 | 43 | 8 | 0.001623 | 0 |
| 4 | `superspike-bptt-baseline` | 0.1333 | [0.0919, 0.1747] | 0.000278 | 60 | 49 | 8 | 0.001623 | 0 |
| 4 | `control-shuffled-target` | 0.0944 | [0.0312, 0.1577] | 0.000648 | 60 | 44 | 8 | 0.001623 | 0 |
| 4 | `control-zero-plasticity` | 0.1056 | [0.0817, 0.1295] | 0.000093 | 60 | 47 | 8 | 0.001623 | 0 |

## Substrate and control disclosure

- Every adjacent layer pair `(l, l + 1)` is wired by inter-layer CSR synapses `output(l, s) -> trans(l + 1, s, op)` inside `binn_engine::Engine`.
- Operations are gated by spiking `op_ctx(l, op) -> trans(l, s, op)` coincidence inputs rather than Rust `state = predicted_next` winner re-injection.
- Train and test splits are deterministically partitioned with 0.00% exact `(start, operations)` overlap.
- Zero oracle correction pulses are executed, and `ThreeFactor::reset_pairing_state()` isolates every trial boundary.
