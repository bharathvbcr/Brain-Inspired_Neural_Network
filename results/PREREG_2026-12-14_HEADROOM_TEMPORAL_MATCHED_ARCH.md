# Preregistration — Configurable-Headroom Temporal Matched-Arch Suite (`c1-headroom-*`)

**Date:** 2026-12-14
**Protocol version:** `C1_HEADROOM_PROTOCOL_VERSION = 30`
**Instrument:** `cargo run --release --locked -p binn-lab --bin c1 -- --headroom --headroom-rung <0..3> --matched-forward <feedforward|recurrent>`
**Discharges:** Ceiling saturation finding in [`RESULT_2026-08-25_MATCHED_ARCH_RERUN.md`](RESULT_2026-08-25_MATCHED_ARCH_RERUN.md) and task precondition block in [`MEASUREMENT_2026-09-07_THE_DECOMPOSITION_HAS_NO_TASK.md`](MEASUREMENT_2026-09-07_THE_DECOMPOSITION_HAS_NO_TASK.md).

---

## 1. Motivation and Scope

After the `MATCHED_INPUT_SCALE = 2.0` repair, every SuperSpike BPTT ceiling on the legacy `CoincidenceTask` (`N_IN = 2`, `REFERENCE_SEQUENCE_LEN = 8`) saturates at `1.0000`, collapsing local credit-rule ranking and leaving clause **T-4** of the 160-cell transfer-gap decomposition `NOT EVALUABLE`.

This preregistration defines a runtime-sized, configurable-headroom temporal matched-architecture suite (`c1-headroom-*`) that:

1. Leaves `CoincidenceTask::new`, `REFERENCE_SEQUENCE_LEN = 8`, `c1-118207fbc3eaba53`, and all four archived Gate G2 config hashes (`c1-match-6f6000f148f7d30c`, `c1-dfa-f79c01ea36fe27d7`, `c1-rl-d35e13c758e522f8`, `c1-eventprop-f1e841c29755b1c8`) bit-identical.
2. Evaluates all seven primary local credit rules and the SuperSpike BPTT ceiling on one shared runtime-sized dense-LIF forward graph (`RuntimeMatchedArch`) across both `FeedForward` and `Recurrent` topologies.
3. Splits `trial_isolation` in `binn-lab/src/runner.rs` into independent opt-in F1 (`f1_clear_pairing`) and F2 (`f2_full_membrane_reset`) switches, alongside F3 (`f3_natural_spiking`) and F4 (`f4_all_units_update`), all `false` by default.
4. Keeps `SHD_INSTRUMENT_STATE` untouched (`Uncalibrated`; real-SHD audio calibration is out of scope).

---

## 2. Task Family and Frozen Difficulty Ladder

`HeadroomTemporalTask` (`binn-data/src/headroom_temporal.rs`) generates strictly 50/50 balanced `[sequence_len × n_features]` spike-frame trials:

- Channels `0` and `1` carry a target coincidence pair `(t0, t1)` (`amplitude = 0.95`): positive (`label = 1`) iff `t1 - t0 <= max_lag`, negative (`label = 0`) otherwise.
- Distractor channels `2..n_features` receive `distractor_events` random impulses (`noise_amplitude = 0.95`).
- Signal channels `0..2` receive `signal_clutter_events` random impulses (`clutter_amplitude`), avoiding overwriting `(t0, t1)`.

Frozen four-rung difficulty ladder (`HEADROOM_DIFFICULTIES`):

| Rung | `n_features` | `sequence_len` | `max_lag` | `distractor_events` | `signal_clutter_events` | `clutter_amplitude` |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 6 | 12 | 2 | 8 | 0 | 0.00 |
| **1** | **8** | **14** | **2** | **14** | **1** | **0.55** |
| 2 | 12 | 16 | 2 | 24 | 2 | 0.60 |
| 3 | 16 | 20 | 2 | 36 | 3 | 0.65 |

---

## 3. Shared Architecture, Matched Grid, and Disjoint Seed Blocks

- **Shared forward:** `RuntimeMatchedArch` (`n_hidden = 48`, `in_scale = 2.0`, `beta = 5.0`, `epochs = 30`, `batch_size = 20`, `n_train = 120`, `n_test = 60`), run separately on `FeedForward` (strictly zero `wrec`) and `Recurrent`.
- **Eight arms:**
  1. Broadcast ±1 three-factor (`RuntimeMatchedLocal`)
  2. Graded DFA (`RuntimeMatchedDfa`)
  3. Broadcast-graded (`RuntimeMatchedBroadcastErr`)
  4. REINFORCE × frozen `B_i` (`RuntimeMatchedRlReinforceFb`)
  5. Discrete EventProp (`RuntimeMatchedEventProp`)
  6. E1.1 Graded RPE Critic (`RuntimeMatchedRlRpe`)
  7. E1.3 Online Learned FB (`RuntimeMatchedRlLearnedFb`)
  8. SuperSpike BPTT ceiling (`RuntimeMatchedGradient`)
- **Matched hyperparameter grid:** `lr ∈ {0.005, 0.02, 0.05}` × `lambda ∈ {0.0, 0.0005}` (6 operating points), swept identically for every arm including the BPTT ceiling.
- **Disjoint seed blocks:**
  - Calibration block: `cal_master_seed = 0xc1adca1100000001`, `n_cal_seeds = 5` (selects each arm's operating point by highest mean calibration accuracy).
  - Confirmatory block: `conf_master_seed = 0xc1adc0af00000001`, `n_conf_seeds = 20` (strictly disjoint, asserted at runtime; never used for tuning).

---

## 4. Automated Gates and Kill Criteria

1. **T-4 Ceiling Band Gate (non-negotiable):** The confirmatory SuperSpike BPTT ceiling mean accuracy must satisfy `0.70 < ceiling_mean < 0.90`. If a difficulty rung misses `(0.70, 0.90)`, the band is **never lowered**; the harness reports `NOT EVALUABLE` and refuses `PASS`/`FAIL` verdicts (`INVALID_HARNESS`).
2. **Ceiling Health Guard (`guards::CeilingHealth`):** Zero inversions (`ceiling_mean + 1e-6 < arm_mean`) and non-dead reference (`ceiling_mean > chance + margin`) across all arms. Any violation forces `INVALID_HARNESS`.
3. **Readout Degeneracy Guard (`guards::ReadoutAudit` + `StimulusProbe`):** Any fatal degeneracy (constant prediction, stimulus not delivered, single-class eval set) marks the arm `DEGENERATE` and blocks `PASS`/`FAIL`.
4. **GC7 Activity-Sparsity Gate:** Every `(arm, seed)` record is emitted through `StructuredLogger::emit_results`, which refuses emission if `activity_sparsity` is missing.
5. **Gate G2 Arm Verdict (when T-4 and guards pass):**
   - `PASS` iff `gap_closed_lcb95 > 0.50` (`z = 1.96`) AND `mean_accuracy >= 0.65`.
   - `FAIL` otherwise.
   - Kill criterion for a local credit rule: failing to clear `gap_closed_lcb95 > 0.50` on the unsaturated T-4 rung indicates that its prior `0.90+` score on saturated `N_IN = 2, T = 8` `CoincidenceTask` did not survive channel/temporal clutter.
