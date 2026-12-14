# Preregistration — exact reset-gated forward eligibility across rate-readout modules

**Registered:** 2026-12-14, governing the migration of all five rate-readout baseline modules in `binn-learn` from the decaying trace `e = alpha * e + surr * x` to the shared GC1-exempt kernel in `binn-learn/src/rate_eligibility_baseline.rs`.

---

## 1. Problem statement & hypothesis

Five rate-readout baseline modules in `binn-learn` previously accumulated a decaying eligibility trace:

```text
e[i, j][t] = alpha * e[i, j][t - 1] + surr[i][t] * x[j][t]
```

Because `e` decays at every timestep after a spike, early-spike credit at `T = 100` decays by `alpha^99` (up to `>18,000x` loss relative to the exact geometric sum), compounding the constant-predictor collapse first diagnosed in [`FINDING_2026-08-22_SHD_EPROP_CEILING_IS_A_CONSTANT_PREDICTOR.md`](FINDING_2026-08-22_SHD_EPROP_CEILING_IS_A_CONSTANT_PREDICTOR.md). Furthermore, standard filtered-input e-prop (`x_bar[j] = alpha * x_bar[j] + x[j]`) omits the multiplicative hard-reset membrane cut used by `ShdArch` and `ShdSuperSpikeCeiling` (`du[i] = ds * surr + alpha * du_next[i] * (1 - s_t)`).

**Hypothesis:** Introducing a shared GC1-exempt eligibility module (`binn-learn/src/rate_eligibility_baseline.rs`) with explicit dispatch between:

- `ResetMode::Hard` (`ShdArch`): `eps[i, j][t] = alpha * (1 - s[i][t - 1]) * eps[i, j][t - 1] + x[j][t]`, `E[i, j] += surr[i][t] * eps[i, j][t]`
- `ResetMode::SubtractiveOrSoft` (`MatchedArch`, `EpropReference`): `x_bar[j][t] = alpha * x_bar[j][t - 1] + x[j][t]` (plus `s_bar[k]` for recurrent `MatchedLocal`), `E[i, j] += surr[i][t] * x_bar[j][t]`

together with pre-update `wout` snapshotting in `EpropReference::train_one` and reusable workspace buffers in SHD training loops, will:
1. Match `ShdSuperSpikeCeiling` reverse-mode BPTT `dwin` gradients within `1e-5` relative L2 error across active spiking regimes without storing `[H * T]` membrane history.
2. Repair temporal credit across all five rate-readout modules while preserving GC1–GC7 compliance and same-seed bit determinism.

## 2. Strongest baselines

- **SHD hard-reset LIF ceiling:** `ShdSuperSpikeCeiling` (exact reverse-mode SuperSpike BPTT on `ShdArch`, `binn-learn/src/shd_eprop_baseline.rs`).
- **Matched-architecture subtractive-reset ceiling:** `MatchedGradient` (exact reverse-mode SuperSpike BPTT on `MatchedArch`, `binn-learn/src/matched_local_baseline.rs`).

## 3. Metrics, scale, and 8-seed noise floor

- **Primary metrics:**
  1. **BPTT gradient parity:** relative L2 error `||dwin_eprop_raw - dwin_bptt||_2 / ||dwin_bptt||_2` on actively spiking SHD examples.
  2. **Test accuracy:** 8-seed mean, standard deviation, min, and max across all migrated SHD and matched-architecture arms.
  3. **Wall-time & memory overhead:** Criterion step time at `N_in = 700, H = 128, T = 100` (`eprop_reset_gated_hard_700x128_t100`, `eprop_ceiling_step_700x128_t100`, `eprop_dfa_step_700x128_t100`) and workspace byte cost `H * N_in * 4` (`358,400` bytes for `eps` at `700x128`, reused across examples).
- **Scale grid:**
  - Hidden widths: `H in {24, 64, 128}`
  - Sequence horizons: `T in {16, 100}`
  - Matched-architecture coincidence benchmark: `H = 32, T = 16`
- **8-seed noise floor:** Fixed 8-seed block `{101, 102, 103, 104, 105, 106, 107, 108}` (`n = 8`). With `n = 8` on 60–100 test examples, single-example granularity is `0.0100`–`0.0167`; standard error of the 8-seed mean is bounded by `std / sqrt(8)`.

## 4. Preregistered kill criteria

| ID | Criterion | Pass bar | Kill action if failed |
|---|---|---|---|
| **K-1** | BPTT gradient parity (`ResetMode::Hard`) | Max relative L2 error `< 1e-5` across all 8 seeds and all 6 `(T, H)` cells on actively spiking examples | Reject `ResetMode::Hard` derivation as inexact |
| **K-2** | SHD local-arm escape & accuracy | `ShdEpropCeiling` (raw & norm) and `ShdDfa` mean test accuracy `>= 0.90` across all 6 `(T, H)` cells (`n = 8`) with `> 1` distinct predicted class | Reject migration; investigate residual collapse |
| **K-3** | Matched-arch integrity | `MatchedDfa`, `MatchedBroadcastErr`, and `EpropReference` mean accuracy `>= 0.95` (`n = 8`); `MatchedRlReinforceFb` `>= 0.85`; `MatchedLocal` (±1 broadcast) does not falsely break GC3/G2 controls | Revert affected matched-arch migration |
| **K-4** | Pre-update `wout` transport in `EpropReference` | Unit test proves bit-exact pre-update `wout` transport (distinct from post-update `wout`) | Fix before merge |
| **K-5** | Workspace reuse & memory bound | `eps` buffer is `H * N_in * 4` (`358,400` B at `700x128`), pointer-stable across `reset()`, Criterion bench compiles and runs | Fix allocation regression |
| **K-6** | Guardrails & determinism | GC1–GC7 pass, zero `unsafe` in kernel, same-seed bit determinism across all 5 migrated modules | Block merge |

## 5. Scope & non-goals

- Production `three_factor` and `eligibility.rs` STDP rules are **not** modified.
- `binn-data` fixed encoders (GC4) are **not** modified.
- Withdrawn reports (`shd-scientific-sweep`, `deep-snn-scaling`) remain withdrawn; this repair updates the live baseline instruments and supersedes pre-repair constant-predictor diagnoses.
