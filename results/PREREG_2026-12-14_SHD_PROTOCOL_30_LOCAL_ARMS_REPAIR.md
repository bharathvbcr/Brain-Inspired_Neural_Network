# Preregistration: SHD Protocol 30 — Local Arm Centering, Causal Reward Baselines, and Row Homeostasis

**Date:** 2026-12-14  
**Protocol Version:** `C1_SHD_CAL_PROTOCOL_VERSION_V30` (`30`)  
**Scope:** Feed-forward SHD calibration suite (`binn-learn/src/shd_eprop_baseline.rs`, `binn-lab/src/shd_cal_config.rs`, `binn-lab/src/runner_shd_cal.rs`)  
**Governance:** Does **not** mutate frozen protocol-26 (`c1-shd-cal-de44bb52bbd28fbc`), protocol-27 (`c1-shd-cal-eb3cb5d93417a638`), or protocol-29 (`c1-shd-full-2c93117075740ed0`) config hashes. Respects `authorize_campaign` (`Calibration` authorized; `LocalLearning` remains gated until calibration completes).

---

## 1. Diagnosis & Interventions

Prior findings established two coupled pathologies in the feed-forward SHD local arms:

1. **Constant-predictor collapse** (`FINDING_2026-08-22_SHD_EPROP_CEILING_IS_A_CONSTANT_PREDICTOR.md`): Readout bias absorbs class priors when hidden rates are uncentered, and uncentered hidden modulators inject a common-mode drift into `win`.
2. **20-class negative weight drift** (`WEIGHT_SPACE_PROGRAMMING.md` §4.2): On 20-class 700-channel SHD audio, initial 95% negative `±1` rewards drive 98.2% of `win` negative, silencing all hidden LIF units.

Protocol 30 introduces three pure-Rust, GC1–GC7-compliant repairs without altering the feed-forward `ShdArch` topology:

- **Readout rate centering & zero-mean hidden modulator centering** in `ShdDfa::step` and `ShdEpropCeiling::step` (preserving the pre-update `wout` snapshot and `rescale_rms_to` transport scale guard).
- **Causal reward centering** via `RunningMeanBaseline::advantage_and_observe` in `ShdBroadcastPm1::step`, `ShdRlReinforceFb::step`, and `ShdRlLearnedFb::step`.
- **Per-row zero-mean RMS homeostasis** on `ShdArch.win` at the end of each epoch, subtracting each hidden unit's mean input weight and rescaling each row's RMS to `max(SILENCE_FREE_INPUT_SCALE / sqrt(n_in), 0.25)` using conditional `f64` widening on overflow (preserving GC3 bit-determinism).

---

## 2. Formal Retirement of Legacy Characterization Defect Tests

Under this preregistration, the 5 legacy characterization defect tests in `binn-learn/src/shd_eprop_baseline.rs` (originally added with `FINDING_2026-08-22_SHD_EPROP_CEILING_IS_A_CONSTANT_PREDICTOR.md`) are formally retired and replaced with active Protocol 30 regression guards:

- `protocol30_local_arms_never_collapse_to_constant_predictor`
- `protocol30_win_row_homeostasis_enforces_zero_mean_and_target_rms`
- `protocol30_modulator_stays_live_data_dependent_and_within_parity`
- `protocol30_20class_700ch_smoke_no_collapse_and_bounded_negative_weights`
- Expanded `ShdRlLearnedFb` tests for non-collapse, 20-class negative weight resistance, GC3 bit-determinism, and `ShdCalRunner` Protocol 30 reporting.

---

## 3. Matched Grid, Ceiling References, and Automatic Kill Criteria

- **Matched grid:** `hidden = 128`, `n_seeds >= 5`, `20` to `400` epochs, identical learning rate across all local arms (`SHD_BROADCAST_PM1`, `SHD_DFA`, `SHD_RL_REINFORCE_FB`, `SHD_RL_LEARNED_FB`) and ceilings (`SHD_EPROP_CEILING`, `SHD_SUPERSPIKE_CEILING`).
- **External BPTT ceiling references** (`results/PAPER_RESULTS_TABLE.md:L116-L118`):
  - `ff+fixed` rate BPTT ceiling: `0.7062`
  - `ff+fixed+attn` attention BPTT ceiling: `0.8320`
  - **Architectural gap disclosure:** `ShdArch` is feed-forward hard-reset LIF (no `W_rec`, no ALIF, no temporal attention).
- **Automatic kill criteria** (enforced in `ShdCalRunner::run` for every arm):
  1. Constant predictor or degeneracy: `n_distinct_predicted <= 1`, `majority_pred_frac > 0.95`, or `mean_activity` outside `[0.001, 0.500]`.
  2. RL accuracy floor: `SHD_BROADCAST_PM1`, `SHD_RL_REINFORCE_FB`, or `SHD_RL_LEARNED_FB` `< 0.10`.
  3. Graded accuracy floor: `SHD_DFA` or `SHD_EPROP_CEILING` `< 0.30`.
  4. Ceiling inversion: `eprop < dfa` (or `superspike < dfa`).
  5. Modulator parity violation: `modulator_rms_ratio > 3.5` (`MODULATOR_PARITY_TOLERANCE`).
  6. Shuffled-label negative control leakage: `shuffled_control_accuracy > 0.075`.

---

## 4. Reproducible CLI Command

```bash
# Fixture / CI smoke (exercises all 6 arms + GC7 diagnostics + shuffled controls):
cargo run --locked --release -p binn-lab --bin c1 -- --shd-v30 --quick --out results/c1_shd_v30_quick.md

# Full SHD scientific calibration (requires data/shd/{train,test}.bin):
cargo run --locked --release -p binn-lab --bin c1 -- --shd-v30 --out results/c1_shd_v30.md
```
