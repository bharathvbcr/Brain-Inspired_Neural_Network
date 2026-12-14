# Preregistration — Non-Stationary Drift & Test-Time Corruption Extension

**Date:** 2026-12-14
**Status:** registered before any confirmatory drift seed block is run. The git history is the attestation, not this line.
**Scope:** In-place extension of `SyntheticStream` (`binn-data/src/synth.rs`), `TemporalCondition` (`binn-learn/src/shd_temporal.rs`), `continual-learning` (`binn-lab/experiments/continual_learning.rs`), and `shd-instrument stream-drift` (`binn-lab/experiments/shd_instrument.rs`).
**Supersedes nothing.** Wave 28 (`PREREG_2026-09-05_W28_THE_RATE_AT_WHICH_DROPOUT_BITES.md`) and Wave 29 (`PREREG_2026-09-07_W29_THE_ASYMMETRY_HAS_ITS_OWN_BAR.md`) stand untouched.

---

## 1. Motivation and Research Question

Existing SHD perturbation experiments (`shd_instrument.rs`) apply `apply_temporal` offline to train, test, and validation splits before epoch 1, and `SyntheticStream` (`binn-data/src/synth.rs`) supports only stationary difficulty. This extension tests a falsifiable question without introducing new crates or external ML dependencies:

> Under abrupt concept drift, gradual prototype rotation, and sudden test-time sensor corruption (`test-only-spike-dropout-pN`, `test-only-burst-noise-rR-lL`, `channel-gain-drift-rR`), can production BINN (`ThreeFactor` + `binn-areas` k-WTA assemblies) recover competitively against pure-Rust online backpropagation baselines (`SlidingWindowSgdBaseline` and `ContinualBpttBaseline`) under disclosed parameter and compute budgets?

---

## 2. Paired Seed Blocks (Disjoint from All Prior Waves)

- **Confirmatory synthetic drift block:** `6100001`–`6100012` ($n = 12$ paired seeds per schedule: `abrupt`, `gradual`, `burst`).
- **Confirmatory SHD stream-drift block:** `6200001`–`6200012` ($n = 12$ paired seeds per test-only condition: `test-only-spike-dropout-p90`, `test-only-burst-noise-r25-l4`, `channel-gain-drift-r30`).
- **Disjointness rule:** Seeds from Wave 28 (`5170001`–`5170012`) and Wave 29 (`5290001`–`5290012`) are excluded from confirmatory drift analysis.
- **Determinism (GC3):** Drift schedules, test-time corruption masks, and baseline updates draw from disjoint ChaCha12 substreams derived from the run seed.

---

## 3. Parameter and Compute Parity Checks

Every confirmatory run must emit and compare:

1. **Parameter count (`n_params()`):** Disclosed per arm (`OnlineLocalDriftLearner::n_params`, `SlidingWindowSgdBaseline::n_params`, `ContinualBpttBaseline::n_params`). No arm may claim a win while exceeding $2\times$ the parameter budget of its comparator without an explicit parity flag.
2. **Disjoint event work (`WorkCounters` / `Metrics::total_work`):** `source_spikes`, `synaptic_deliveries`, `cell_updates`, and `plasticity_updates` logged alongside `activity_sparsity` (GC7) via `StructuredLogger::emit_results`.
3. **Readout and stimulus integrity:** Every arm must pass `ReadoutAudit` and `StimulusProbe` (`n_distinct_states > 1`, non-degenerate predictions). Any arm with a fatal `Degeneracy` is marked **VOID**.

---

## 4. Instrument Sensitivity Thresholds

Recovery comparisons are conditional on the drift or corruption actually hurting the pre-adaptation predictor (same discipline as Wave 29 H29-2):

- **Synthetic drift sensitivity bar:** On `abrupt` and `gradual` schedules, the rolling accuracy immediately post-change-point must drop by at least **0.10** below pre-change rolling accuracy in at least **9 of 12** seeds for at least one reference arm. If not, the condition reads **NOT EVALUABLE**, never MET or NOT MET.
- **SHD test-time corruption sensitivity bar:** Under `test-only-spike-dropout-p90`, `test-only-burst-noise-r25-l4`, or `channel-gain-drift-r30`, test accuracy must drop by at least **0.03** relative to the paired `intact` baseline in at least **9 of 12** seeds. Otherwise the condition reads **NOT EVALUABLE**.

---

## 5. Explicit BINN Loss Bars (Preregistered Verdicts)

Let $\Delta_{\text{acc}}(\text{BINN}, B) = \text{acc}_{\text{BINN}} - \text{acc}_{B}$ on post-drift rolling accuracy, and let $R(\text{arm})$ denote post-change-point recovery steps (`RecoveryTimeMetric::recovery_steps`).

### Clause D1 — Synthetic Abrupt & Gradual Drift vs `SlidingWindowSgdBaseline`
- **BINN Win Bar (MET):** Post-drift rolling accuracy satisfies $\Delta_{\text{acc}}(\text{BINN}, \text{SW-SGD}) \ge -0.02$ **and** $R(\text{BINN}) \le R(\text{SW-SGD})$ in at least **9 of 12** paired seeds.
- **BINN Loss Bar (NOT MET):** $\Delta_{\text{acc}}(\text{BINN}, \text{SW-SGD}) < -0.05$ or BINN fails to recover (`recovery_steps == None`) in **4 or more of 12** paired seeds where `SlidingWindowSgdBaseline` recovers.

### Clause D2 — Synthetic & SHD Stream Drift vs `ContinualBpttBaseline`
- **BINN Win Bar (MET):** Post-drift rolling accuracy satisfies $\Delta_{\text{acc}}(\text{BINN}, \text{C-BPTT}) \ge -0.03$ at lower `activity_sparsity` ($\le 0.25$) in at least **9 of 12** paired seeds.
- **BINN Loss Bar (NOT MET):** $\Delta_{\text{acc}}(\text{BINN}, \text{C-BPTT}) < -0.05$ in **4 or more of 12** paired seeds, or `ContinualBpttBaseline` recovers strictly faster than BINN in **9 or more of 12** paired seeds.

### Clause D3 — Backward Compatibility & Provenance (Blocking Gate)
- `SynthConfig` with `drift: None` reproduces legacy FNV-1a fingerprints and sample draws bit-for-bit.
- `TemporalCondition::ALL` remains fixed at 4 elements, and `SpikeDropout` invariants remain frozen per sample.
- Modifying `binn-lab/experiments/shd_instrument.rs` is a **provenance event** (`Cargo.toml:L74-L78`). Before any confirmatory SHD campaign runs, `shd-instrument train-cell` must be discharged via Gate F bit-identity verification against pinned Wave 29 reference cells under `AMENDMENT_2026-08-03_PROVENANCE_DISCHARGE_BY_BIT_IDENTITY`.

---

## 6. Named Outcomes

| Outcome | Reading |
|---|---|
| **D1 MET and D2 MET** | Local `ThreeFactor` + k-WTA adapts competitively under non-stationary drift and test-time corruption against both online backpropagation baselines at lower activity sparsity. |
| **D1 MET, D2 NOT MET** | Local `ThreeFactor` matches sliding-window linear SGD but loses to continual-BPTT spiking adaptation; credit assignment depth remains the bottleneck under drift. |
| **D1 NOT MET and D2 NOT MET** | Online backpropagation baselines strictly outperform local `ThreeFactor` under drift; negative result is recorded as-is without loosening bars. |
| **Sensitivity bar unmet** | **NOT EVALUABLE**; drift/corruption amplitude was insufficient to test recovery. |
