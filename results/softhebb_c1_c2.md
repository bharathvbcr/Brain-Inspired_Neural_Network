# SoftHebb Competitive Assembly Learning with Homeostatic Normalization — C1 & C2 Evaluation

## 1. Preregistered Experiment Design & Kill Gates

- **C1 protocol**: Protocol 30 (`c1-softhebb`), 20 scientific seeds, Stage 1 unsupervised SoftHebb warmup (local Oja normalization + anti-Hebbian suppression + per-unit homeostatic rate tracking + `HomeostaticRenewal`) counted in `EngineWorkCounters`, Stage 2 `ThreeFactor` readout with continuous SoftHebb responsibilities.
- **C2 protocol**: Protocol 2 (`c2-softhebb`, `--enable-c2` override), 10 scientific seeds, 5-class class-incremental stream, no privileged class-ID masking.
- **Shared grid**: 12 preregistered configurations spanning `eta_h ∈ {0.02, 0.05, 0.10}`, `temperature ∈ {0.25, 0.50, 1.00}`, `eta ∈ {0.20, 0.35}`, `lambda ∈ {0.001, 0.002}`, `target_rate ∈ {0.03, 0.05}`.
- **Baselines**: Hard `k_wta` + `ThreeFactor` (C1 v2 / C2 v1), `soft_k_wta` + `ThreeFactor` (C1 v21), `BpttBaseline`, `MatchedGradient`, and `C2ReplayBaseline`.
- **Kill Gates**:
  - **C1 Kill Gate**: 20-seed 95% gap-closed LCB must exceed `0.3127` and reach `0.50` -> **KILL**
  - **C2 Kill Gate**: 10-seed mean assembly overlap `< 0.10` and mean forgetting `< 0.70` -> **KILL**
  - **Activity Kill Gate**: Post-warmup silent-unit fraction `<= 0.10` -> C1: **KILL** (0.8527), C2: **KILL** (mean 0.3609, max 0.4688)

## 2. Shared-Grid Tuning Results (5-Seed C1 / 3-Seed C2 Pilot)

| # | `eta_h` | `T` | `eta` | `lambda` | `target_rate` | C1 acc | C1 gap LCB | C1 silent | C1 Activity Gate | C2 forget | C2 overlap | C2 silent | C2 Activity Gate |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|---:|---:|:---:|
| 0 | 0.02 | 0.25 | 0.20 | 0.001 | 0.03 | 0.5000 | 0.2219 | 0.9062 | KILL | 0.7130 | 0.2778 | 0.4688 | KILL |
| 1 | 0.02 | 0.50 | 0.35 | 0.002 | 0.05 | 0.5500 | 0.3849 | 0.9062 | KILL | 0.8565 | 0.4444 | 0.3333 | KILL |
| 2 | 0.02 | 1.00 | 0.20 | 0.002 | 0.05 | 0.4250 | 0.0000 | 0.9062 | KILL | 0.6667 | 0.1667 | 0.2917 | KILL |
| 3 | 0.05 | 0.25 | 0.35 | 0.001 | 0.03 | 0.5500 | -0.0240 | 0.8875 | KILL | 0.8611 | 0.4444 | 0.2500 | KILL |
| 4 | 0.05 | 0.25 | 0.20 | 0.002 | 0.05 | 0.5000 | 0.4248 | 0.8875 | KILL | 0.8213 | 0.1111 | 0.3438 | KILL |
| 5 | 0.05 | 0.50 | 0.35 | 0.002 | 0.05 | 0.4500 | 0.1981 | 0.9062 | KILL | 0.4444 | 0.3333 | 0.1771 | KILL |
| 6 | 0.05 | 0.50 | 0.20 | 0.001 | 0.03 | 0.4875 | 0.3392 | 0.9062 | KILL | 0.7222 | 0.0556 | 0.3125 | KILL |
| 7 | 0.05 | 1.00 | 0.35 | 0.001 | 0.05 | 0.5125 | 0.4529 | 0.9062 | KILL | 0.6019 | 0.0000 | 0.1771 | KILL |
| 8 | 0.10 | 0.25 | 0.35 | 0.002 | 0.05 | 0.5125 | -0.0720 | 0.8875 | KILL | 0.5787 | 0.1111 | 0.2812 | KILL |
| 9 | 0.10 | 0.50 | 0.20 | 0.001 | 0.03 | 0.4875 | 0.3849 | 0.8875 | KILL | 0.7222 | 0.3333 | 0.1667 | KILL |
| 10 | 0.10 | 0.50 | 0.35 | 0.002 | 0.05 | 0.5125 | 0.4743 | 0.8875 | KILL | 0.7176 | 0.0000 | 0.2292 | KILL |
| 11 | 0.10 | 1.00 | 0.20 | 0.002 | 0.03 | 0.4750 | 0.0000 | 0.8969 | KILL | 0.6389 | 0.3333 | 0.3542 | KILL |

Selected C1 grid point: `eta_h=0.05, T=0.25, eta=0.35, lambda=0.001, target_rate=0.03` (config hash `c1-1dc5b969f31c98f1`).
Selected C2 grid point: `eta_h=0.05, T=0.50, eta=0.35, lambda=0.002, target_rate=0.05` (config hash `c2-3685e084cc6cf6c6`).

## 3. Live C1 Evaluation (20 Seeds)

| Arm | Params (nnz) | Mean Acc | Std | Acc 95% LCB | Gap-Closed 95% LCB | Silent Frac | Source Spikes | Synaptic Deliveries | Cell Updates | Plasticity Updates |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **SoftHebb + ThreeFactor (v30)** | 5781 | 0.5250 | 0.1085 | 0.4774 | **0.0352** | 0.8527 | 22675 | 333113 | 352352 | 14162229 |
| Hard `k_wta` + ThreeFactor (v2) | 5781 | 0.4825 | 0.0501 | — | -0.0048 | — | 15183 | 264888 | 277771 | 14349811 |
| `soft_k_wta` + ThreeFactor (v21) | 5781 | 0.5025 | 0.0499 | — | 0.0331 | — | 16340 | 266157 | 278947 | 9246800 |
| `BpttBaseline` (gradient ref) | 29 | 1.0000 | 0.0000 | 1.0000 | — | — | 0 | — | — | — |
| `MatchedGradient` (dense LIF BPTT) | 16769 | 1.0000 | 0.0000 | 1.0000 | — | — | 0 | — | — | — |

### C1 Per-Seed Results (20 Seeds)

| Seed | SoftHebb Acc | Hard k-WTA Acc | Soft k-WTA Acc | BpttBaseline | MatchedGradient | Activity Sparsity |
|---:|---:|---:|---:|---:|---:|---:|
| 11400784225994701844 | 0.4250 | 0.5000 | 0.5250 | 1.0000 | 1.0000 | 0.0156 |
| 4354472946875824171 | 0.6500 | 0.4500 | 0.4750 | 1.0000 | 1.0000 | 0.0156 |
| 15755469790931547198 | 0.5000 | 0.5000 | 0.5000 | 1.0000 | 1.0000 | 0.0156 |
| 8709160710835925077 | 0.5750 | 0.5000 | 0.5250 | 1.0000 | 1.0000 | 0.0156 |
| 1663413756060003432 | 0.4500 | 0.5000 | 0.5000 | 1.0000 | 1.0000 | 0.0156 |
| 13063846550650677375 | 0.5000 | 0.5000 | 0.4500 | 1.0000 | 1.0000 | 0.0156 |
| 6018099320996848786 | 0.6500 | 0.3750 | 0.5000 | 1.0000 | 1.0000 | 0.0156 |
| 17418529916564267177 | 0.4750 | 0.5000 | 0.4500 | 1.0000 | 1.0000 | 0.0156 |
| 10372782686910438588 | 0.6500 | 0.5000 | 0.5000 | 1.0000 | 1.0000 | 0.0156 |
| 3326471682669467859 | 0.4750 | 0.5000 | 0.5250 | 1.0000 | 1.0000 | 0.0156 |
| 14727610363725173990 | 0.3750 | 0.5000 | 0.5750 | 1.0000 | 1.0000 | 0.0156 |
| 7681300184117924093 | 0.4750 | 0.5000 | 0.5500 | 1.0000 | 1.0000 | 0.0156 |
| 635551854952467728 | 0.6750 | 0.5000 | 0.5000 | 1.0000 | 1.0000 | 0.0156 |
| 12035985749054769447 | 0.5250 | 0.5000 | 0.5250 | 1.0000 | 1.0000 | 0.0156 |
| 4990235495743964474 | 0.3500 | 0.5500 | 0.6250 | 1.0000 | 1.0000 | 0.0156 |
| 16390669389846266193 | 0.5500 | 0.3250 | 0.5500 | 1.0000 | 1.0000 | 0.0156 |
| 9344921060680809828 | 0.5500 | 0.4500 | 0.4250 | 1.0000 | 1.0000 | 0.0156 |
| 2298610881073559931 | 0.7250 | 0.5000 | 0.4500 | 1.0000 | 1.0000 | 0.0156 |
| 13699608824640910734 | 0.3500 | 0.5000 | 0.4500 | 1.0000 | 1.0000 | 0.0156 |
| 6653297820399940005 | 0.5750 | 0.5000 | 0.4500 | 1.0000 | 1.0000 | 0.0156 |

## 4. Live C2 Continual Learning Evaluation (10 Seeds)

| Arm | Mean Forgetting | Std | 95% LCB | Mean Overlap | Std | Mean Final Acc | Std | Mean Silent Frac | Max Silent Frac |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **SoftHebb + ThreeFactor (C2 v2)** | **0.5428** | 0.1956 | 0.4215 | **0.0444** | 0.1073 | 0.2000 | 0.0000 | 0.3609 | 0.4688 |
| Hard `k_wta` + ThreeFactor (C2 v1) | 0.9205 | 0.1052 | — | 0.1967 | 0.0429 | 0.1980 | 0.0042 | — | — |
| `C2ReplayBaseline` (replay=64) | 0.2725 | 0.0122 | — | — | — | 0.6575 | 0.0250 | — | — |

Total C2 SoftHebb `EngineWorkCounters` across 10 seeds (including all warmup passes): `source_spikes=507435`, `synaptic_deliveries=3627769`, `cell_updates=4126801`.
C2 SoftHebb overlap 95% LCB: `-0.0221`; final accuracy 95% LCB: `0.2000`.

### C2 Per-Seed Results (10 Seeds)

| Seed | SoftHebb Forget | Hard k-WTA Forget | Replay Forget | SoftHebb Overlap | Hard k-WTA Overlap | SoftHebb Acc | Hard k-WTA Acc | Silent Frac | Source Spikes | Synaptic Deliveries |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 11400787387090631700 | 0.6609 | 0.9675 | 0.2725 | 0.3333 | 0.2000 | 0.2000 | 0.2000 | 0.3594 | 50769 | 369209 |
| 4354472259681056811 | 0.4000 | 0.9325 | 0.2600 | 0.0000 | 0.2333 | 0.2000 | 0.1900 | 0.4688 | 50049 | 332355 |
| 15755472952027477054 | 0.4000 | 0.6500 | 0.2825 | 0.0000 | 0.2333 | 0.2000 | 0.2000 | 0.3906 | 50191 | 361244 |
| 8709157824617902165 | 0.6692 | 0.9877 | 0.2650 | 0.0000 | 0.1333 | 0.2000 | 0.2000 | 0.3125 | 50639 | 388263 |
| 1663414443254770792 | 0.4000 | 0.9500 | 0.2875 | 0.0000 | 0.2667 | 0.2000 | 0.2000 | 0.3438 | 50131 | 351640 |
| 13063843389554747519 | 0.8000 | 0.9825 | 0.2850 | 0.0000 | 0.1333 | 0.2000 | 0.2000 | 0.2812 | 52611 | 390986 |
| 6018100008191616146 | 0.4000 | 0.9550 | 0.2800 | 0.0000 | 0.2000 | 0.2000 | 0.1900 | 0.3750 | 50079 | 341997 |
| 17418533352538103977 | 0.8975 | 0.9728 | 0.2650 | 0.1111 | 0.2000 | 0.2000 | 0.2000 | 0.3281 | 52831 | 388993 |
| 10372781175081950396 | 0.4000 | 0.9757 | 0.2500 | 0.0000 | 0.1667 | 0.2000 | 0.2000 | 0.3281 | 50139 | 351583 |
| 3326474843765397715 | 0.4000 | 0.8315 | 0.2775 | 0.0000 | 0.2000 | 0.2000 | 0.2000 | 0.4219 | 49996 | 351499 |

## 5. Final Verdicts

- **C1 Gate G2 Kill Gate**: **KILL** (20-seed 95% gap-closed LCB = `0.0352` vs `> 0.3127` and `>= 0.50`; post-warmup silent fraction = `0.8527`).
- **C2 Continual Learning Kill Gate**: **KILL** (10-seed mean overlap = `0.0444` vs `< 0.10`; mean forgetting = `0.5428` vs `< 0.70`; max silent fraction = `0.4688`).
- **Activity Kill Gate (`silent_unit_fraction <= 0.10`)**: C1 = **KILL** (`0.8527`), C2 = **KILL** (`max=0.4688`).
