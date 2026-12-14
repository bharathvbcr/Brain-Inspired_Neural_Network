# Preregistration: Protocol 30 — Factored ALIF E-Prop & Traces Propagation on SHD

**Protocol version:** `30` (`c1-shd-alif-*`)  
**Supersedes on active calibration path:** Feed-forward fixed-threshold `ShdDfa` and `ShdEpropCeiling` (`binn-learn/src/shd_eprop_baseline.rs`)  
**Frozen archival protocols preserved untouched:** Protocol 26 (`c1-shd-cal-de44bb52bbd28fbc`), Protocol 27 (`c1-shd-cal-eb3cb5d93417a638`), Protocol 29 (`c1-shd-full-2c93117075740ed0`)  
**Claim axis:** Standard-benchmark calibration (NOT Gate G2; GC1-exempt reference harness)

---

## 1. Motivation & Root-Cause Summary

1. **Silent initialization & constant-predictor collapse:** Feed-forward arms in `binn-learn/src/shd_eprop_baseline.rs` collapsed to constant predictors on fixtures solved at 1.0000 by `ShdSuperSpikeCeiling` (`FINDING_2026-08-22_SHD_EPROP_CEILING_IS_A_CONSTANT_PREDICTOR.md`). Even after silent-init repair, feed-forward `SHD_DFA` plateaus at **0.3210** on full SHD (`results/c1_shd_full.md`).
2. **Recurrent divergence & last-step eligibility truncation:** In `binn-learn/src/shd_alif.rs`, `0.35 / sqrt(n_in)` initialized the hidden layer silent, unbounded `W_rec` exceeded the `1 / 2.5 = 0.40` surrogate-peak stability boundary (`results/WEIGHT_SPACE_PROGRAMMING.md`), and `e_in`/`e_rec` overwrote eligibility at `t + 1 == t_len`, discarding the first `T - 1` timesteps of credit.
3. **20-class negative weight drift:** Under 95% initial negative rewards on 20-class 700-channel SHD, 98.2% of input weights drifted negative and silenced all hidden LIF units.

---

## 2. Protocol 30 Architecture & Learning Rules (`ShdAlifArm`)

- **Silence-free initialization:** `win ~ U[-a, a]` with `a = SILENCE_FREE_INPUT_SCALE / sqrt(n_in)` (`2.8 / sqrt(n_in)`).
- **Recurrent spectral contraction:** `W_rec` has zero diagonal and is projected at init and after every step so `rho(W_rec) <= ||W_rec||_2 <= 0.35 < 0.40`.
- **Full-sequence factored ALIF eligibility & Traces Propagation:** Presynaptic traces `eps_v_in` (`O(N_in)`) and `eps_v_rec` (`O(H)`) are factored 1-D vectors with zero `O(T * H * N_in)` reverse-mode tape. At every timestep `t in 0..T`, `e_in += sg * (eps_v_in - beta_a * eps_a_in)` and `e_rec += sg * (eps_v_rec - beta_a * eps_a_rec)`.
- **Homeostasis, rate centering & causal baseline:** Per-row zero-mean RMS homeostasis on `win`, per-example hidden rate centering in `wout` updates, and causal `RunningMeanBaseline` for all RL arms (`BroadcastPm1`, `RlReinforceFb`, `RlLearnedFb`).
- **Active arms:** `SHD_ALIF_BROADCAST_PM1`, `SHD_ALIF_DFA`, `SHD_ALIF_RL_REINFORCE_FB`, `SHD_ALIF_RL_LEARNED_FB`, `SHD_ALIF_EPROP_CEILING`, plus `SHD_SUPERSPIKE_CEILING` reference and `shuffle_labels` negative control.
- **Frozen attention axis:** Optional `ShdAlifConfig::attention` (`d_model=32, n_layers=1`) with bitwise immutability (`0` bits of credit into the attention block).

---

## 3. Matched Parameter & Compute Grids

- **Matched parameter count (`scientific_alif`):** `h = 96` recurrent ALIF matched against `h = 128` feed-forward total weights, 5 seeds, full official SHD (`max_train = 0`, `max_test = 0`).
- **Matched width (`scientific_alif_h128`):** `h = 128` recurrent ALIF, 5 seeds, full official SHD.
- **Frozen attention readout (`scientific_alif_attention`):** `h = 96` recurrent ALIF + frozen temporal attention (`d_model = 32, n_layers = 1`), 5 seeds, full official SHD.
- **Reference ceilings (`results/PAPER_RESULTS_TABLE.md`):**
  - Rate BPTT ceiling: **0.7062**
  - Attention BPTT ceiling: **0.8320**

---

## 4. Preregistered Kill Criteria (Enforced Automatically in `ShdCalRunner`)

The recurrent ALIF local line is **KILLED** if any of the following occur on full SHD:

1. Any seed/arm diverges (`diverged_count > 0`).
2. Best local accuracy fails to beat feed-forward `SHD_DFA` (`0.3210`) by `+0.10` (`< 0.4210`).
3. Best local accuracy scores `< 0.50` against the `0.7062` rate BPTT ceiling.
4. Shuffled-label negative control exceeds `0.075`.

---

## 5. Retirement of Legacy Characterization Defect Tests

Under Protocol 30, the 5 legacy feed-forward characterization tests in `binn-learn/src/shd_eprop_baseline.rs` (`L1409-L1595`):
1. `repaired_the_eprop_ceiling_uses_more_than_one_class`
2. `defect_is_localised_superspike_solves_the_same_fixtures`
3. `repaired_the_modulator_stays_live_and_data_dependent`
4. `repaired_both_local_arms_escape_the_constant_predictor`
5. `defect_superspike_escapes_the_same_fixture_by_epoch_twenty`

are formally retired. `binn-learn/src/shd_eprop_baseline.rs` remains archived for frozen Protocol 27 and Protocol 29 provenance, while active non-collapse, spectral-radius stability, full-sequence eligibility, and `RlLearnedFb` tests are pinned in `binn-learn/src/shd_alif.rs`.
