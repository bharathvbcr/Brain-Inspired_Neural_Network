# Preregistration — unifying filtered-input e-prop eligibility across all five rate-readout baseline modules

**Registered:** 2026-12-14, **before any code change and before any post-repair number exists.**

---

## 1. Defect being repaired

Five local rate-readout baseline modules in `binn-learn` (plus `matched_mech_baseline.rs`) duplicate an exponentially decaying eligibility recurrence:

```text
e[i, j] = alpha * e[i, j] + surr[i][t] * x[j][t]
```

For a rate readout `r_i = sum_{t=0}^{T-1} s_i[t]`, the exact local e-prop eligibility (Bellec et al., 2020) filters the **presynaptic** input through the membrane leak and accumulates the inner product over time **without** decaying the sum:

```text
x_bar[j][t] = alpha * x_bar[j][t - 1] + x[j][t]
E[i, j]    += surr[i][t] * x_bar[j][t]        (t = 0..T)
```

and for recurrent weights (`MatchedLocal`):

```text
s_bar[k][0] = 0
s_bar[k][t] = alpha * s_bar[k][t - 1] + s[k][t - 1]   (t >= 1)
E_rec[i, k] += surr[i][t] * s_bar[k][t]               (t = 0..T)
```

The decaying recurrence attenuates early-utterance credit by `~30x` at `T = 16` and `~18,000x` at `T = 100` (with `DEFAULT_TAU_M = 10.0`, `alpha = exp(-0.1) ≈ 0.9048`), starving early frames (`t = 0..20`) of gradient signal. In addition, `EpropReference::train_one` (`binn-learn/src/eprop_baseline.rs:L143-L150`) updates `self.wout` before reading `self.wout[i]` to modulate hidden weights, violating pre-update weight transport.

## 2. Repair specification

1. Add a GC1-exempt shared kernel `binn-learn/src/rate_eligibility_baseline.rs` (zero `unsafe`, zero new crate dependencies) implementing both a dense reference path and a sparse-input fast path that are IEEE-754 bit-identical on clean non-negative finite frames and fall back to dense on signed/negative/non-finite inputs.
2. Migrate all five rate-readout modules (`shd_eprop_baseline.rs`, `matched_local_baseline.rs`, `matched_dfa_baseline.rs`, `matched_rl_baseline.rs`, `eprop_baseline.rs`) and `matched_mech_baseline.rs` to call the shared kernel.
3. Snapshot `self.wout` before the readout update in `EpropReference::train_one` so hidden updates use pre-update readout weights.
4. Preserve `ShdEpropCeiling::with_raw_transport` alongside the default `rescale_rms_to` path, and report both raw-transport and normalised-transport metrics alongside `ShdDfa` and `ShdSuperSpikeCeiling`.
5. Non-goals: do not modify production event-driven STDP (`eligibility.rs`, `three_factor.rs`), `ShdAlifArm` (`shd_alif.rs`), or the retired `MatchedDeepGradient` (`matched_deep_gradient.rs`).

## 3. Strongest baselines, metrics, scale, and multi-seed noise floor

- **Strongest baselines:**
  - SHD rate-readout fixtures: `ShdSuperSpikeCeiling` (exact reverse-mode SuperSpike BPTT on the identical feed-forward hard-reset LIF).
  - Coincidence matched-architecture suite: `MatchedGradient` (SuperSpike BPTT on both `MatchedForward::FeedForward` and `MatchedForward::Recurrent`).
- **Metrics:**
  1. **Single-impulse BPTT relative error** on a silent neuron at `t = 0` for `T in {16, 100}`.
  2. **Early-spike gradient cosine** between the local eligibility gradient and `ShdSuperSpikeCeiling` reverse-mode BPTT on early-frame inputs (`t in 0..20` at `T = 100`, `t in 0..4` at `T = 16`).
  3. **Test accuracy** (mean ± std across `N >= 8` seeds) on SHD disjoint and early-onset fixtures (and tracked SHD fixture split `data/shd/fixture/`) for `ShdEpropCeiling` (both normalised-transport and raw-transport), `ShdDfa`, `ShdBroadcastPm1`, `ShdRlReinforceFb`, `ShdRlLearnedFb`, and `ShdSuperSpikeCeiling`, plus coincidence accuracy for `MatchedLocal`, `MatchedDfa`, `MatchedRl*`, `EpropReference`, and `MatchedGradient`.
  4. **Modulator RMS ratio** (`ModulatorScale::ratio`) between `ShdDfa` and `ShdEpropCeiling` (both normalised-transport and raw-transport).
  5. **Step latency** of `wave4_shd_training/eprop_dfa_step_700x128_t100` in `binn-learn/benches/plasticity_update.rs` (pre-repair baseline measured on this machine: `1.83 ms`, 95% CI `[1.81 ms, 1.85 ms]`).
- **Scale:**
  - Hidden widths: `H in {24, 64, 128}`
  - Sequence lengths: `T in {16, 100}`
  - Matched-architecture graphs: `MatchedForward::FeedForward` and `MatchedForward::Recurrent`
- **Multi-seed noise floor:**
  - `N = 8` distinct seeds (`seed in 1..=8`, or explicit seed list recorded in the result report), reporting sample mean and sample standard deviation (`mean ± std`) for every arm and cell.
  - On a 5-class fixture (chance `0.20`) with 60 test examples, the binomial single-seed noise floor is `sqrt(0.20 * 0.80 / 60) ≈ 0.052`; across 8 seeds, the standard error of the mean is `≈ 0.018`. On a 2-class coincidence task (chance `0.50`) with 64 test examples, single-seed noise is `≈ 0.063` (8-seed SEM `≈ 0.022`).

## 4. Registered acceptance and kill criteria (fixed before the repair)

| ID | Criterion | Pass bar | Kill criterion (abort / revert) |
|---|---|---|---|
| **R-1** | Silent-neuron `t = 0` impulse parity vs `ShdSuperSpikeCeiling` BPTT | Relative error `< 1e-5` at both `T = 16` and `T = 100` | Relative error `>= 1e-5` at either `T` |
| **R-2** | Early-spike gradient cosine vs `ShdSuperSpikeCeiling` BPTT | Mean cosine `>= 0.90` on early-frame silent/low-rate inputs at `T = 16` and `T = 100`, strictly exceeding the decaying-trace cosine | Early-spike cosine `< 0.90` or fails to beat decaying-trace baseline |
| **R-3** | SHD disjoint fixture accuracy (`H in {24, 64, 128}`, `T = 16`, 8 seeds) | `ShdEpropCeiling` (normalised and raw) and `ShdDfa` each achieve mean test accuracy `>= 0.70` (against `0.20` chance) with `> 1` distinct predicted class on every seed | Mean accuracy `< 0.70` or constant-predictor collapse on any seed |
| **R-4** | Early-onset long-horizon SHD fixture (`T = 100`, signal in `t = 0..20`, `H = 64`, 8 seeds) | `ShdEpropCeiling` and `ShdDfa` each achieve mean test accuracy `>= 0.60` (against `0.20` chance) and beat the decaying-trace reference by `>= 0.25` accuracy points | Mean accuracy `< 0.60` or gain over decaying trace `< 0.25` |
| **R-5** | Strongest-baseline non-regression | `ShdSuperSpikeCeiling >= 0.99` on disjoint fixture; `MatchedGradient >= 0.90` on coincidence | Either baseline regresses below bar |
| **R-6** | GC3 bit-identity & pre-update `wout` | Bit-identical dense vs sparse outputs in `rate_eligibility_baseline.rs`, bit-identical same-seed runs across all 5 modules, and numerical test proving `EpropReference` reads pre-update `wout` | Any bit mismatch or post-update `wout` leak |
| **R-7** | Throughput budget (`GC5`) | `eprop_dfa_step_700x128_t100` compiles under `cargo bench --no-run` and runs at `<= 2.20 ms` (within 20% of the `1.83 ms` pre-repair baseline) | Latency `> 2.20 ms` or benchmark compile failure |
| **R-8** | Guardrails (`GC1–GC7`) | `cargo fmt --check`, `cargo clippy -- -D warnings`, `cargo test`, and `./scripts/gc_checks.sh` all pass | Any guardrail or CI gate failure |

## 5. Named outcomes

- **All of R-1..R-8 hold** → repair is accepted; `results/RESULT_2026-12-14_RATE_ELIGIBILITY_REPAIR.md`, `docs/STUDY_NOTES.md`, `results/INDEX.md`, and `results/FINDING_2026-08-22_SHD_EPROP_CEILING_IS_A_CONSTANT_PREDICTOR.md` are updated to record the new numbers and mark prior decaying-trace findings as superseded.
- **R-5 fails** → revert immediately; breaking a working BPTT reference is not a repair.
- **R-1..R-2 hold but R-3 or R-4 fails** → record the exact measurements and diagnose residual failure (e.g., transport scale or reset-gradient gap) without declaring full closure.

## 6. Provenance

Every previously archived local-arm number produced by `shd_eprop_baseline`, `matched_local_baseline`, `matched_dfa_baseline`, `matched_rl_baseline`, or `eprop_baseline` used the decaying-trace recurrence and is **superseded** by this repair. Pre-repair and post-repair numbers are not directly comparable and must be labeled accordingly.
