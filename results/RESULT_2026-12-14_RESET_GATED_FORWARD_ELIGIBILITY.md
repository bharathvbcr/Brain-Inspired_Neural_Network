# Result — exact reset-gated forward eligibility across rate-readout modules

**Preregistration:** [`PREREG_2026-12-14_RESET_GATED_FORWARD_ELIGIBILITY.md`](PREREG_2026-12-14_RESET_GATED_FORWARD_ELIGIBILITY.md)
**Supersedes:** [`FINDING_2026-08-22_SHD_EPROP_CEILING_IS_A_CONSTANT_PREDICTOR.md`](FINDING_2026-08-22_SHD_EPROP_CEILING_IS_A_CONSTANT_PREDICTOR.md) (in conjunction with [`RESULT_2026-08-22_SILENT_INITIALISATION_REPAIR.md`](RESULT_2026-08-22_SILENT_INITIALISATION_REPAIR.md)).
**Reproduce:** `cargo test --locked --release -p binn-learn --lib report_8_seed_reset_gated_eligibility_measurements -- --ignored --nocapture`

---

## 1. Kill-criterion verdict

| ID | Criterion | Measured outcome | Verdict |
|---|---|---|---|
| **K-1** | BPTT gradient parity (`< 1e-5` rel L2) | Max across all 48 cells (`8 seeds x 6 (T, H)`): **`5.60e-6`** (means `1.49e-7` to `8.28e-7`) | **PASS** |
| **K-2** | SHD 8-seed accuracy (`>= 0.90`) | `ShdEpropCeiling` (norm & raw): **`1.0000 ± 0.0000`** everywhere; `ShdDfa`: **`0.9896`–`1.0000`** | **PASS** |
| **K-3** | Matched-arch 8-seed accuracy | `MatchedDfa`, `MatchedBroadcastErr`, `EpropReference`: **`1.0000 ± 0.0000`**; `MatchedRlReinforceFb`: **`0.9275 ± 0.1516`** | **PASS** |
| **K-4** | `EpropReference` pre-update `wout` | `eprop_baseline::tests::train_one_uses_pre_update_wout_snapshot` bit-exact | **PASS** |
| **K-5** | Workspace reuse & memory bound | `eps = 358,400 B` (`128 * 700 * 4`), pointer-stable across `reset()`, Criterion step `3.14 ms` (`4.18–4.35 ms` full arm) | **PASS** |
| **K-6** | GC1–GC7 & GC3 determinism | All GC1–GC7 scripts PASS; `#![forbid(unsafe_code)]` in kernel; same-seed bit determinism across all 5 modules | **PASS** |

---

## 2. BPTT gradient parity (`ShdEpropCeiling::with_raw_transport` vs `ShdSuperSpikeCeiling`)

8 seeds `{101..=108}` per `(T, H)` cell on actively spiking hard-reset LIF trajectories (`n_in = 24, n_classes = 5, beta = 5.0`):

| `T` | `H` | `ResetMode::Hard` mean rel L2 | `ResetMode::Hard` max rel L2 | `ResetMode::SubtractiveOrSoft` mean rel L2 | Legacy decaying trace mean rel L2 |
|---:|---:|---:|---:|---:|---:|
| 16 | 24 | **1.49e-7** | **1.15e-6** | 4.37e-2 | 8.13e-1 |
| 16 | 64 | **7.05e-7** | **5.60e-6** | 6.56e-2 | 8.10e-1 |
| 16 | 128 | **2.76e-7** | **1.29e-6** | 6.46e-2 | 8.14e-1 |
| 100 | 24 | **4.21e-7** | **1.05e-6** | 2.58e-1 | 9.80e-1 |
| 100 | 64 | **3.41e-7** | **6.22e-7** | 3.37e-1 | 9.80e-1 |
| 100 | 128 | **8.28e-7** | **1.16e-6** | 3.24e-1 | 9.79e-1 |

Omitting the multiplicative hard-reset cut (`SubtractiveOrSoft`) incurs **25.8%–33.7%** relative L2 gradient error at `T = 100`; the legacy decaying trace (`alpha * e + surr * x`) incurs **97.9%–98.0%** error. `ResetMode::Hard` reduces this to **`<= 5.60e-6`** (floating-point rounding precision) without storing `[H * T]` membrane history.

---

## 3. SHD 8-seed test accuracy (`H in {24, 64, 128}`, `T in {16, 100}`)

8 seeds `{101..=108}`, disjoint fixtures (`120` train / `60` test, `5` classes, `40` epochs, `lr = 0.05`, `beta = 5.0`):

| `T` | `H` | `ShdSuperSpikeCeiling` | `ShdEpropCeiling` (norm) | `ShdEpropCeiling` (raw) | `ShdDfa` |
|---:|---:|---:|---:|---:|---:|
| 16 | 24 | 1.0000 ± 0.0000 [1.0000, 1.0000] | 1.0000 ± 0.0000 [1.0000, 1.0000] | 1.0000 ± 0.0000 [1.0000, 1.0000] | 0.9896 ± 0.0219 [0.9333, 1.0000] |
| 16 | 64 | 1.0000 ± 0.0000 [1.0000, 1.0000] | 1.0000 ± 0.0000 [1.0000, 1.0000] | 1.0000 ± 0.0000 [1.0000, 1.0000] | 0.9896 ± 0.0116 [0.9667, 1.0000] |
| 16 | 128 | 1.0000 ± 0.0000 [1.0000, 1.0000] | 1.0000 ± 0.0000 [1.0000, 1.0000] | 1.0000 ± 0.0000 [1.0000, 1.0000] | 1.0000 ± 0.0000 [1.0000, 1.0000] |
| 100 | 24 | 1.0000 ± 0.0000 [1.0000, 1.0000] | 1.0000 ± 0.0000 [1.0000, 1.0000] | 1.0000 ± 0.0000 [1.0000, 1.0000] | 1.0000 ± 0.0000 [1.0000, 1.0000] |
| 100 | 64 | 1.0000 ± 0.0000 [1.0000, 1.0000] | 1.0000 ± 0.0000 [1.0000, 1.0000] | 1.0000 ± 0.0000 [1.0000, 1.0000] | 1.0000 ± 0.0000 [1.0000, 1.0000] |
| 100 | 128 | 1.0000 ± 0.0000 [1.0000, 1.0000] | 1.0000 ± 0.0000 [1.0000, 1.0000] | 1.0000 ± 0.0000 [1.0000, 1.0000] | 1.0000 ± 0.0000 [1.0000, 1.0000] |

---

## 4. Matched-architecture 8-seed test accuracy (`T = 16, H = 32`, `ResetMode::SubtractiveOrSoft`)

8 seeds `{101..=108}`, coincidence task (`200` train / `100` test, `60` epochs; `80` epochs for `EpropReference`):

| Arm | Mean | Std | Min | Max |
|---|---:|---:|---:|---:|
| `MatchedGradient` (BPTT baseline) | **1.0000** | 0.0000 | 1.0000 | 1.0000 |
| `MatchedDfa` | **1.0000** | 0.0000 | 1.0000 | 1.0000 |
| `MatchedBroadcastErr` | **1.0000** | 0.0000 | 1.0000 | 1.0000 |
| `EpropReference` (pre-update `wout`) | **1.0000** | 0.0000 | 1.0000 | 1.0000 |
| `MatchedRlReinforceFb` | **0.9275** | 0.1516 | 0.5400 | 1.0000 |
| `MatchedRlGraded` | **0.7738** | 0.0760 | 0.6600 | 0.8900 |
| `MatchedLocal` (±1 broadcast) | **0.5875** | 0.0741 | 0.4400 | 0.6600 |

Note: `MatchedLocal` (broadcast `±1` scalar reward) remains near chance even after repairing temporal eligibility credit, confirming that the Gate G2 / C1 lead negative is caused by the broadcast `±1` credit bottleneck rather than the legacy decaying trace.

---

## 5. Criterion benchmark & workspace memory report (`700 x 128`, `T = 100`)

Measured via `cargo bench --locked -p binn-learn --bench plasticity_update -- "wave4_shd_training/(eprop_dfa_step_700x128_t100|eprop_ceiling_step_700x128_t100|eprop_reset_gated_hard_700x128_t100)"`:

| Benchmark | Median step time | 95% CI | Resident `eps` workspace | Per-example `H * N_in` heap allocs |
|---|---:|---|---:|---:|
| `eprop_reset_gated_hard_700x128_t100` | **3.138 ms** | `[3.120 ms, 3.159 ms]` | **358,400 B** (350 KiB) | **0** (reused) |
| `eprop_dfa_step_700x128_t100` | **4.178 ms** | `[4.141 ms, 4.226 ms]` | **358,400 B** (350 KiB) | **0** (reused) |
| `eprop_ceiling_step_700x128_t100` | **4.348 ms** | `[4.316 ms, 4.385 ms]` | **358,400 B** (350 KiB) | **0** (reused) |

Total workspace cost for `ResetMode::Hard` at `H = 128, N_in = 700` is `eps` (`H * N_in * 4 = 358,400` bytes) plus `e_in` (`358,400` bytes), allocated once per arm in `ShdEligWorkspace` and reused across every training example.
