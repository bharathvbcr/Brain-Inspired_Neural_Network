# Preregistration — Unified Continuous-Time Event Temporal Suite (v149)

**Date:** 2026-12-14
**Protocol version:** `149` (`c1-evt-v149-*`)
**Status:** Registered prior to scientific runs. Locks discretization `dt`, seeds, cross-substrate parity tolerances, STP shortcut gates, Full BPTT ceiling band, GC7/F5 accounting fields, and BINN loss bars.

---

## 1. Motivation and Scope

Local temporal evaluation in BINN was blocked on two fronts:
1. `CoincidenceTask` (`binn-data/src/datasets.rs:L75-L163`) saturates above `0.93` across every G2-passing arm (`results/MEASUREMENT_2026-09-07_THE_DECOMPOSITION_HAS_NO_TASK.md`), making the 160-cell transfer-gap decomposition non-evaluable.
2. `TemporalOrderSplit` (`binn-data/src/temporal_order.rs:L11-L150`) failed calibration at chance (`results/temporal_calibration_v144.md`, `results/temporal_eligibility_diagnostic_v147.md`) and did not exercise the native event-driven `binn-engine` + `binn-areas` substrate.

This protocol registers a unified continuous-time `SpikeEvent` benchmark suite (`1 Tick = 1 ms`) consumed natively by `binn-engine` + `binn-areas` + `binn-learn::ThreeFactor`, paired with a fixed-`dt` rasterized, parameter- and MAC-matched GC1-exempt Full BPTT and Truncated BPTT(K) baseline (`binn-learn/src/event_bptt_baseline.rs`).

Archived `CoincidenceTask`, `REFERENCE_SEQUENCE_LEN = 8`, and all Gate G2 config hashes remain bit-identically untouched.

---

## 2. Locked Benchmark Suite (`binn-data/src/temporal_stream.rs`)

All three tasks use `n_channels = 16`, binary labels (`n_classes = 2`, exact 50/50 quartet balance), and balanced temporal-doublet symbol encoding with paired distractors drawn via `binn_core::Rng` (ChaCha12):

| Suite Flag | Benchmark | Default Delay | Max Delay | Duration (at default delay) |
|---|---|---:|---:|---:|
| `--temporal-suite dms` | Delayed Match-to-Sample (arXiv:2603.08949) | `700 ms` | `700 ms` | `900 ms` |
| `--temporal-suite cue` | Cue Accumulation + Delay + Ref Recall (arXiv:2603.08949) | `1000 ms` | `1000 ms` | `1500 ms` |
| `--temporal-suite xor` | Delayed-XOR (exact per-channel spike parity) | `400 ms` | `1000 ms` | `600 ms` |

---

## 3. Discretization `dt` and Cross-Substrate Parity

- **Native event substrate (`binn-engine`):** `1 Tick = 1 ms`, canonical `(t, cell)` event ordering, lazy exact integration (`Cell::advance_to`).
- **Rasterized gradient baseline (`EventBpttNet`):**
  - Default calibration bin width: `dt_ms = 20 ms` (`DEFAULT_RASTER_DT_MS = 20`).
  - Rasterizer invariant: total spike count preserved bit-identically (`sum(frames) == trial.events.len()`) and `source_fingerprint == trial.fingerprint`.
- **Cross-substrate firing-rate parity gate (`verify_engine_raster_parity`):**
  - Evaluated at initialization on identical `(t_ms, channel)` input spike trains with `dt_ms = 1 ms`, matched effective membrane time constant `tau_m_ms`, matched threshold `THETA_REST = 1.0`, and identical CSR weights.
  - **Pass bar:** mean absolute firing-rate discrepancy `mean_abs_rate_diff <= 0.05` (`DEFAULT_PARITY_TOLERANCE = 0.05`).

---

## 4. Event-Level Segregated Temporal Probe (STP) Gates

Per arXiv:2502.09449v1, `binn-data/src/temporal_stream_probe.rs` evaluates three shortcut probes before any task configuration is frozen:

| Probe | Operator | Pass Criterion (`chance = 0.50`) |
|---|---|---|
| **STBP** | Bin-level timestamp permutation (`bin_ms = 20 ms`) | `|acc - 0.50| <= 0.03` |
| **SDBP** | Isolated window extraction (`n_windows = 4` disjoint slices) | `max_w |acc_w - 0.50| <= 0.03` |
| **NoTD** | Total per-channel spike-count collapse (`t -> 0`) | `|acc - 0.50| <= 0.03` |

Any task configuration failing any STP probe is rejected as shortcut-contaminated.

---

## 5. Seeds, Splits, and Calibration Bars

- **Quick verification (`--quick`):** seeds `[1, 2, 3]`, `n_train = 80`, `n_test = 60` (`>= MIN_EVAL_SAMPLES = 50`), `n_hidden = 24`, `k_wta = 6`.
- **Scientific campaign:** seeds `[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]`, `n_train = 160`, `n_test = 80`, `n_hidden = 32`, `k_wta = 8`.
- **Full BPTT ceiling calibration band:** target `0.70 <= mean_test_accuracy <= 0.90` (non-saturated, non-trivial).
- **Truncated BPTT(K) reference:** `K = 8` steps (parameter- and MAC-matched to Full BPTT).
- **Production BINN (`binn-engine` + `binn-areas` + `ThreeFactor`) bars:**
  - Finite, non-degenerate readouts (`ReadoutAudit::is_degenerate() == false` and `StimulusProbe::n_distinct_states() > 1` on every seed).
  - `CeilingHealth::evaluate(full_bptt_mean, native_binn_mean, 0.5).is_usable()` required before interpreting gap-closed metrics.
  - Scientific learning bar: `mean_test_accuracy >= 0.55` (above chance) with finite cross-entropy / readout loss and non-zero event-driven plasticity updates.
  - Transfer-gap decomposition bar: `EventTransferModel` in `binn-lab/src/transfer_harness.rs` consumes the frozen `TemporalStreamSplit` without mutating test-time weights (`no_test_update == true`).

---

## 6. Mandatory Guardrails (GC1–GC7 & F5)

- **GC1:** All BPTT gradient code is confined to `binn-learn/src/event_bptt_baseline.rs` (`*_baseline.rs`). Production `binn-engine`, `binn-areas`, `binn-learn::three_factor`, and `binn-lab` contain zero autograd or dense matmul symbols.
- **GC2:** Pure Rust + `binn_core::Rng` (ChaCha12) only; zero external ML dependencies.
- **GC3:** Bit-exact replay determinism per seed across stream generation, STP probes, BPTT baselines, and `binn-engine`.
- **GC7:** Every `RunLog` emitted via `StructuredLogger::emit_results` includes `activity_sparsity` / `activity-sparsity`.
- **F5:** Every `RunLog` includes `source_spikes`, `synaptic_deliveries`, `event_work`, `naive_activity_work`, and `work_vs_activity_ratio` from `Metrics::activity_compute_account`.
