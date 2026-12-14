# Protocol v149 — Modular Long-Horizon Temporal Suite with Matched Truncated BPTT

Registered 2026-12-14 prior to scientific execution. This preregistration locks
candidate delay horizons, seed families, Segregated Temporal Probe (STP)
shortcut thresholds, and BINN local-learning pass/loss bars against full BPTT
and truncated BPTT. Protocols v145 and v146 remain permanently retired and are
never reused.

## 1. Scientific Motivation

- `CoincidenceTask` (`binn-data/src/datasets.rs:L75-L163`) saturates above
  `0.93` across every passing arm, rendering the 160-cell transfer-gap
  decomposition `NOT EVALUABLE` (`results/MEASUREMENT_2026-09-07_THE_DECOMPOSITION_HAS_NO_TASK.md`).
- `TemporalOrderSplit` (`binn-data/src/temporal_order.rs:L11-L150`) failed v144
  calibration at chance (`results/temporal_calibration_v144.md`) and v147
  eligibility diagnostics (`results/temporal_eligibility_diagnostic_v147.md`).
- Protocol v149 introduces three parameterized binary long-horizon tasks
  (`binn-data/src/temporal_suite.rs`), Segregated Temporal Probe (STP) shortcut
  audits (`binn-data/src/temporal_probe.rs`), and a shared-forward recurrent
  ALIF network (`binn-learn/src/temporal_bptt_baseline.rs`, GC1-exempt) cloned
  with exact parameter parity across local BINN rules, truncated/online BPTT,
  and full BPTT.

## 2. Frozen Candidate Tasks and Delay Horizons

All three tasks are binary (`n_classes = 2`, `chance = 0.50`) with exact class
balance and matched per-channel event counts across classes:

| Task | `n_in` | Cue / Pulse Geometry | Candidate `t_delay` Grid | `decision_duration` |
|---|---:|---|---|---:|
| Delayed Match-to-Sample (DMS) | 12 | `cue_duration = 2`, `distractor_density = 0.25` | `{8, 16, 32}` | 4 |
| Cue Accumulation | 12 | `n_pulses = 5`, `evidence_duration = 20` | `{8, 16, 32}` | 4 |
| Delayed-XOR | 12 | `cue_duration = 2` | `{8, 16, 32}` | 4 |

- **Quick pilot (`--quick`)**: `t_delay ∈ {8, 16}`, `n_train = 80`, `n_test = 60`,
  `hidden = 24`, `epochs = 12`, `n_seeds = 1`. Pilot runs are diagnostic only
  and never emit a scientific freeze file.
- **Scientific calibration (`--calibrate`)**: `t_delay ∈ {8, 16, 32}`,
  `n_train = 240`, `n_test = 120`, `hidden = 48`, `epochs = 25`, `n_seeds = 5`.
- **Scientific benchmark**: `n_train = 400`, `n_test = 200`, `hidden = 64`,
  `epochs = 30`, `n_seeds = 10`.

## 3. Frozen Seed Families

All RNG streams use `binn_core::Rng` (ChaCha12) for GC2/GC3 bit-exact replay:

- **Calibration master seed**: `0x7E4A_5149_CA1B_0001`
- **Scientific benchmark master seed**: `0x7E4A_5149_5C1E_0001`
- Per-seed derivation: `master ^ (seed_index.wrapping_mul(0x1000_0149)) ^ ((task_id as u64) << 40) ^ ((t_delay as u64) << 16)`
- Calibration and scientific seed families are strictly disjoint.

## 4. Shared-Forward Architecture and Matched Arms

One `RecurrentAlifNet` (`W_in`, zero-diagonal `W_rec`, `beta_a = 0.18`,
`tau_a = 20.0`, `tau_m = 20.0`, `threshold = 1.0`, `surrogate_beta = 5.0`,
linear readout `W_out`, `b_out`) is initialized per `(task, t_delay, seed)` and
cloned across all arms with verified bit-identical pre-training forward parity
and identical parameter counts, Adam optimizer (`lr = 5e-3`, `clip_norm = 5.0`),
and epoch budgets:

1. `ALIF_LOCAL_BROADCAST_PM1`: forward-only ALIF eligibility × scalar ±1 reward.
2. `ALIF_LOCAL_DFA`: forward-only ALIF eligibility × frozen scale-matched random feedback.
3. `ALIF_LOCAL_EPROP`: forward-only ALIF eligibility × transported readout error.
4. `ALIF_ONLINE_BPTT_K1`: truncated BPTT with `k = 1` (online BPTT).
5. `ALIF_TRUNCATED_BPTT_K16`: truncated BPTT with `k = 16`.
6. `ALIF_TRUNCATED_BPTT_K32`: truncated BPTT with `k = 32`.
7. `ALIF_FULL_BPTT`: exact reverse-mode full BPTT ceiling.

## 5. Segregated Temporal Probe (STP) Shortcut Gates

Every frozen `(task, t_delay)` configuration MUST pass all three STP controls
(arXiv:2502.09449v1) within `0.03` of binary chance (`<= 0.5300`):

- **STBP** (time-permuted sequence, trained with cloned `ALIF_FULL_BPTT`): `acc <= 0.5300`.
- **SDBP** (isolated single frame & narrow 2-step sub-window, trained with cloned `ALIF_FULL_BPTT`): `max(acc_single, acc_window) <= 0.5300`.
- **NoTD** (rate-collapsed per-channel mean rates, trained with `InputRateClassifier`): `acc <= 0.5300`.

Any configuration exceeding `0.5300` on STBP, SDBP, or NoTD is rejected as
shortcut-contaminated and blocks freeze-file emission.

## 6. Calibration, Health, and Preregistered BINN Pass/Loss Bars

### Calibration Gate (required before writing freeze file)
1. **Full BPTT ceiling band**: `0.7000 <= acc(ALIF_FULL_BPTT) <= 0.9000`.
2. **Local learning floor**: `acc(ALIF_LOCAL_EPROP) >= 0.5500` on at least two
   of the three tasks.
3. **STP shortcut gate**: `STBP <= 0.5300`, `SDBP <= 0.5300`, `NoTD <= 0.5300`.
4. **Guards**: `ReadoutAudit` reports zero fatal degeneracies on every arm and
   `CeilingHealth::evaluate(full_bptt, local_eprop, 0.50).is_usable()` is true.
5. **GC7 logging**: every arm and seed emits a valid `RunLog` record with
   `activity_sparsity` via `RunLog::with_activity_sparsity`.

If any gate fails, `temporal-benchmark-v149 --calibrate` MUST refuse to write
the freeze file.

### Preregistered BINN Accuracy and Loss Bars (Scientific Benchmark)
- **Local e-prop vs Full BPTT**:
  - Accuracy bar: `acc(ALIF_LOCAL_EPROP) >= 0.5500` and `gap_closed >= 0.50`
    relative to chance and `ALIF_FULL_BPTT` on at least two tasks.
  - Cross-entropy loss bar: `loss(ALIF_LOCAL_EPROP) <= 0.6800` (strictly below
    binary chance entropy `ln(2) ≈ 0.6931`) and `loss(ALIF_LOCAL_EPROP) - loss(ALIF_FULL_BPTT) <= 0.2500`.
- **Local e-prop vs Truncated BPTT**:
  - Against online BPTT (`k = 1`): `acc(ALIF_LOCAL_EPROP) >= acc(ALIF_ONLINE_BPTT_K1)`
    at `t_delay >= 16`.
  - Against truncated BPTT (`k = 16, 32`): report exact accuracy delta, loss
    delta, and `activity_sparsity` across `t_delay ∈ {8, 16, 32}`.

## 7. Global Constraint Compliance

- **GC1**: All full and truncated BPTT code resides exclusively in
  `binn-learn/src/temporal_bptt_baseline.rs`.
- **GC2**: Pure Rust + `binn_core::Rng`, zero external ML dependencies.
- **GC3**: Bit-exact metrics and parameter fingerprints across repeated runs
  with the same seed on a given platform and build profile.
- **GC7**: Mandatory `activity_sparsity` on every emitted `RunLog` record;
  emission aborts if missing.
- **Backward Compatibility**: `CoincidenceTask`, `TemporalOrderSplit`,
  `REFERENCE_SEQUENCE_LEN`, and archived Gate G2 config hashes are untouched.
