# Result — unifying filtered-input e-prop eligibility across all five rate-readout baseline modules

**Recorded:** 2026-12-14.
**Preregistration:** [`PREREG_2026-12-14_RATE_ELIGIBILITY_REPAIR.md`](PREREG_2026-12-14_RATE_ELIGIBILITY_REPAIR.md).
**Supersedes:** decaying-trace measurements in [`FINDING_2026-08-22_SHD_EPROP_CEILING_IS_A_CONSTANT_PREDICTOR.md`](FINDING_2026-08-22_SHD_EPROP_CEILING_IS_A_CONSTANT_PREDICTOR.md) and pre-repair local-arm numbers from `shd_eprop_baseline`, `matched_local_baseline`, `matched_dfa_baseline`, `matched_rl_baseline`, and `eprop_baseline`.

---

## 1. Verdict against preregistered criteria (`R-1`..`R-8`)

| ID | Criterion | Registered bar | Measured outcome | Status |
|---|---|---|---|---|
| **R-1** | Silent-neuron `t = 0` impulse parity vs `ShdSuperSpikeCeiling` BPTT | Rel error `< 1e-5` at `T = 16` and `T = 100` | Verified `< 1e-5` at both `T = 16` and `T = 100` (`single_impulse_at_t0_matches_superspike_bptt_within_1e_5`) | **MET** |
| **R-2** | Early-spike credit recovery vs decaying-trace reference | Matches BPTT and strictly exceeds decaying trace | `>= 20x` recovery at `T = 16` and `>= 10,000x` recovery at `T = 100` (`filtered_input_kernel_recovers_early_spike_credit_over_decaying_reference`) | **MET** |
| **R-3** | SHD disjoint fixture (`H in {24, 64, 128}`, `T = 16`, 8 seeds) | Mean acc `>= 0.70` and `> 1` distinct class on every seed | `ShdEpropCeiling` (norm & raw): `1.0000 ± 0.0000` at all widths; `ShdDfa`: `0.9937 ± 0.0177` (`H=24`), `1.0000 ± 0.0000` (`H=64, 128`) | **MET** |
| **R-4** | Early-onset long-horizon SHD fixture (`T = 100`, signal in `t = 0..20`, `H = 64`, 8 seeds) | Mean acc `>= 0.60` | `ShdEpropCeiling` (norm & raw): `1.0000 ± 0.0000`; `ShdDfa`: `0.9917 ± 0.0126` | **MET** |
| **R-5** | Strongest-baseline non-regression | `ShdSuperSpikeCeiling >= 0.99`; `MatchedGradient >= 0.90` | `ShdSuperSpikeCeiling = 1.0000 ± 0.0000`; `MatchedGradient = 1.0000 ± 0.0000` (both `FeedForward` and `Recurrent`) | **MET** |
| **R-6** | GC3 bit-identity & pre-update `wout` | Bit-identical dense/sparse & same-seed; pre-update `wout` in `EpropReference` | Verified by `gc3_sparse_dense_and_same_seed_bit_identical`, `sparse_frame_scans_are_bit_identical_to_dense_reference`, and `hidden_update_reads_pre_update_wout` | **MET** |
| **R-7** | Throughput budget (`GC5`) | `eprop_dfa_step_700x128_t100 <= 2.20 ms` | `2.05 ms` (95% CI `[2.01 ms, 2.08 ms]`); direct kernel `rate_eligibility_700x128_t100 = 1.30 ms` (`[1.29 ms, 1.31 ms]`) | **MET** |
| **R-8** | Guardrails (`GC1–GC7`) & CI checks | All pass cleanly | `cargo fmt`, `cargo clippy -D warnings`, `cargo test`, `cargo bench --no-run`, and `./scripts/gc_checks.sh` all pass | **MET** |

All eight preregistered criteria are **MET**.

---

## 2. Multi-seed measurements (`N = 8`, seeds `1..=8`, mean ± sample std)

Reproducible command:

```bash
cargo test --locked --release -p binn-learn --test rate_eligibility_repair_eval -- --ignored --nocapture
```

### 2.1 SHD disjoint fixture (`T = 16`, `N_IN = 24`, 5 classes, chance `0.20`, 60 epochs)

| Hidden `H` | `ShdSuperSpikeCeiling` | `ShdEpropCeiling` (norm) | Mod ratio (DFA / norm) | `ShdEpropCeiling` (raw) | Mod ratio (DFA / raw) | `ShdDfa` | `ShdBroadcastPm1` | `ShdRlReinforceFb` | `ShdRlLearnedFb` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 24 | `1.0000 ± 0.0000` | `1.0000 ± 0.0000` | `1.02` | `1.0000 ± 0.0000` | `2.55` | `0.9937 ± 0.0177` | `0.3500 ± 0.1321` | `0.9729 ± 0.0766` | `0.9437 ± 0.1042` |
| 64 | `1.0000 ± 0.0000` | `1.0000 ± 0.0000` | `1.14` | `1.0000 ± 0.0000` | `3.04` | `1.0000 ± 0.0000` | `0.3229 ± 0.1269` | `0.9750 ± 0.0707` | `0.9729 ± 0.0701` |
| 128 | `1.0000 ± 0.0000` | `1.0000 ± 0.0000` | `1.27` | `1.0000 ± 0.0000` | `3.47` | `1.0000 ± 0.0000` | `0.3500 ± 0.0713` | `1.0000 ± 0.0000` | `1.0000 ± 0.0000` |

### 2.2 Early-onset long-horizon SHD fixture (`T = 100`, signal in `t = 0..20`, `H = 64`, 5 classes, 40 epochs)

| Arm | Test accuracy (8 seeds) | Modulator RMS ratio vs `ShdDfa` |
|---|---:|---:|
| `ShdSuperSpikeCeiling` (BPTT) | `1.0000 ± 0.0000` | — |
| `ShdEpropCeiling` (normalised transport) | `1.0000 ± 0.0000` | `1.33` |
| `ShdEpropCeiling::with_raw_transport` | `1.0000 ± 0.0000` | `3.21` |
| `ShdDfa` | `0.9917 ± 0.0126` | `1.00` |

### 2.3 Tracked SHD fixture split (`data/shd/fixture/`, 24 train / 8 test, `T = 16`, `N_IN = 32`, 20 classes, chance `0.05`, `H = 64`, 30 epochs)

| Arm | Test accuracy (8 seeds) |
|---|---:|
| `ShdSuperSpikeCeiling` (BPTT) | `0.3594 ± 0.1239` |
| `ShdEpropCeiling` (normalised transport) | `0.4531 ± 0.1628` |
| `ShdEpropCeiling::with_raw_transport` | `0.4375 ± 0.1336` |
| `ShdDfa` | `0.2969 ± 0.0930` |

### 2.4 Matched-architecture coincidence suite (`H = 64`, `T = 16`, 80 epochs, 8 seeds)

| Graph | `MatchedGradient` | `MatchedLocal` | `MatchedDfa` | `MatchedBroadcastErr` | `MatchedRlGraded` | `MatchedRlReinforceFb` | `MatchedRlLearnedFb` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `FeedForward` | `1.0000 ± 0.0000` | `0.4785 ± 0.0788` | `1.0000 ± 0.0000` | `1.0000 ± 0.0000` | `0.8574 ± 0.1292` | `0.9727 ± 0.0773` | `1.0000 ± 0.0000` |
| `Recurrent` | `1.0000 ± 0.0000` | `0.4531 ± 0.0442` | `1.0000 ± 0.0000` | `1.0000 ± 0.0000` | `0.8984 ± 0.1142` | `0.9863 ± 0.0328` | `0.9785 ± 0.0400` |

- `EpropReference` (`H = 32`, `T = 16`, 120 epochs, 8 seeds, with pre-update `wout` snapshot): **`1.0000 ± 0.0000`**.

---

## 3. Benchmark latency (`binn-learn/benches/plasticity_update.rs`)

| Benchmark | Pre-repair (decaying trace) | Post-repair (filtered-input e-prop, 4-way blocked) | Budget |
|---|---:|---:|---:|
| `wave4_shd_training/eprop_dfa_step_700x128_t100` | `1.83 ms` (`[1.81, 1.85]`) | `2.05 ms` (`[2.01, 2.08]`) | `<= 2.20 ms` (**MET**) |
| `wave4_shd_training/rate_eligibility_700x128_t100` | — | `1.30 ms` (`[1.29, 1.31]`) | new kernel bench |
