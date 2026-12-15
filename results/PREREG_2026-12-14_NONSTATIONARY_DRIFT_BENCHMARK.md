# Preregistration — Non-Stationary Drift Benchmark (Synthetic & SHD Online Recovery)

**Date:** 2026-12-14  
**Status:** FROZEN BEFORE CONFIRMATORY RUNS  
**Instrument binary:** `drift-stream` (`binn-lab/experiments/drift_stream.rs`, protocol v1)  
**Frozen analyser:** `scripts/analyse_drift_benchmark.py`  
**Analyser tests:** `scripts/test_drift_benchmark_analyser.py`

---

## 1. Scientific Question

Can BINN's production online local plasticity (`ThreeFactor` + `binn-areas` k-WTA) recover faster or maintain higher rolling accuracy than parameter-matched pure-Rust gradient baselines (`SlidingWindowSgdBaseline` and `ContinualBpttBaseline`) under non-stationary streams:

1. **Abrupt concept swap (`abrupt`)** — sudden class-to-prototype / label swaps at scheduled harness-private change points `t_c`.
2. **Gradual feature drift (`gradual`)** — smooth pairwise feature rotation and channel-gain drift across `[t_c, t_c + drift_window]`.
3. **Test-time sensor burst / spike dropout (`burst`, `--test-only` on SHD)** — intact training (or read-only `SHDWGT1` checkpoint) followed by per-step ChaCha12 dropout and burst corruption during online test evaluation, closing the unverified gap in `docs/STUDY_NOTES.md:L223-L227`.

---

## 2. Registered Seed Blocks

Confirmatory seed blocks are disjoint from all Wave 1–29 SHD seeds (`5170001..5290012`) and from `--quick` pilot seeds (`9001..9002`).

| Suite | Confirmatory Seed Block | Count | Pilot / Dev Seeds (Refused by Analyser) |
|---|---|---:|---|
| `synth` | `6010001..6010012` (inclusive) | 12 | `< 6010001` or `9001..9002` |
| `shd` | `6020001..6020012` (inclusive) | 12 | `< 6020001` or `9001..9002` |

Each seed derives disjoint ChaCha12 substreams for:
- stream generation / ordering,
- per-step noise / burst masks, and
- model initialization.

---

## 3. Sensitivity Checks (Instrument Validity Gates)

Every primary clause is **conditional on instrument sensitivity** enforced by `scripts/analyse_drift_benchmark.py`. If a drift regime fails to perturb the reference baselines, the clause reads **NOT EVALUABLE**, never MET or NOT MET:

1. **Drift sensitivity bar:** On the confirmatory seed block, the mean post-drift drop `(pre_drift_accuracy - post_drift_min_accuracy)` of the strongest gradient baseline (`max(sgd, bptt)`) must be **`>= 0.05`** in at least **9 of 12** seeds.
2. **Parameter parity bar:** Every seed must pass `param_parity_ok == true` within the registered relative tolerance (`<= 0.20` for confirmatory runs, `<= 0.25` for quick smoke).
3. **Anti-degeneracy & GC7 bar:** Every arm on every seed must report `degenerate == false` (`ReadoutAudit` + `StimulusProbe`) and a finite `activity_sparsity` in `[0.0, 1.0]`.

---

## 4. Preregistered Clauses & Explicit BINN Loss Bars

### H-DRIFT-1 — Abrupt Concept Swap Recovery Speed (Primary)

- **Metric:** Per-seed recovery-time advantage `ΔR = mean_recovery_steps(best_baseline) - mean_recovery_steps(three-factor-local)`, where `best_baseline` is the faster-recovering of `sliding-window-sgd` and `continual-bptt` on that seed (unrecovered = `∞`).
- **Registered BINN WIN bar:** `three-factor-local` recovers in fewer steps than `best_baseline` by at least **`ΔR >= 3.0` steps** AND achieves recovery rate `>= 0.75` in at least **9 of 12** confirmatory seeds.
- **Explicit BINN LOSS bar:** `three-factor-local` fails to recover (`mean_recovery_steps == null`) or recovers slower than `best_baseline` (`ΔR <= -3.0` steps) in at least **9 of 12** confirmatory seeds, OR its mean rolling accuracy trails `best_baseline` by more than **`0.05`** in at least **9 of 12** seeds.

### H-DRIFT-2 — Gradual Feature Drift Rolling Accuracy (Primary)

- **Metric:** Per-seed rolling-accuracy difference `ΔA = final_rolling_accuracy(three-factor-local) - final_rolling_accuracy(best_baseline)` over window `W = 24`.
- **Registered BINN WIN bar:** `ΔA >= +0.03` in at least **9 of 12** confirmatory seeds.
- **Explicit BINN LOSS bar:** `ΔA <= -0.03` in at least **9 of 12** confirmatory seeds.

### H-DRIFT-3 — Test-Time Sensor Burst / Dropout Resilience on SHD (`--test-only`)

- **Metric:** Accuracy retention under test-only corruption: `ΔA_burst = mean_accuracy(three-factor-local) - mean_accuracy(best_baseline)` on `shd` (`6020001..6020012`, `--regime burst --test-only`).
- **Registered BINN WIN bar:** `ΔA_burst >= +0.03` in at least **9 of 12** confirmatory seeds (conditional on sensitivity drop `>= 0.05`).
- **Explicit BINN LOSS bar:** `ΔA_burst <= -0.03` in at least **9 of 12** confirmatory seeds.

---

## 5. What the Analyser Refuses

`scripts/analyse_drift_benchmark.py` refuses to compute a confirmatory verdict and exits non-zero or prints `NOT EVALUABLE` / `INCOMPLETE` when any of the following hold:

1. **Empty input:** No `summary` records found → exit code `2` with `NOTHING TO ANALYSE` (`This is not a verdict`).
2. **Pilot or out-of-block seeds:** Any seed outside the registered confirmatory block (`6010001..6010012` for `synth`, `6020001..6020012` for `shd`) is refused by seed value.
3. **Missing arms / incomplete triples:** Every seed must contain all three arms (`three-factor-local`, `sliding-window-sgd`, `continual-bptt`). Incomplete seeds are dropped and counted aloud; fewer than 12 complete seeds yields `INCOMPLETE`.
4. **Duplicate `(suite, regime, seed, arm)` keys:** Fatal collision error.
5. **Parameter-parity violation:** Any record with `param_parity_ok != true` is voided and counted aloud.
6. **Missing `activity_sparsity` (GC7) or degenerate `ReadoutAudit`:** Voided and counted aloud.

---

## 6. Named Outcomes, in Every Direction

| Outcome | Reading |
|---|---|
| **BINN WIN (Clause MET)** | `three-factor-local` clears the preregistered win bar in `>= 9/12` confirmatory seeds with sensitivity, parameter parity, and GC7 audits intact. Local plasticity demonstrates a reproducible online adaptation advantage under this drift regime. |
| **BINN LOSS (Loss Bar Triggered)** | `three-factor-local` triggers the explicit BINN loss bar in `>= 9/12` confirmatory seeds. Under parameter-matched online conditions, sliding-window SGD or continual BPTT outperforms local three-factor plasticity on this regime; no post-hoc bar relaxation is permitted. |
| **INCONCLUSIVE (Between Bars)** | Neither the BINN win bar nor the BINN loss bar reaches `9/12` seeds. Effect size is smaller than the registered threshold at `n = 12`. |
| **NOT EVALUABLE (Instrument Insensitive)** | The drift perturbation failed to drop baseline accuracy by `>= 0.05` in `>= 9/12` seeds. No claim is made for or against BINN. |
| **INCOMPLETE / VOIDED** | Fewer than 12 valid paired seed triples survived parity, GC7, and anti-degeneracy checks. Not re-run under loosened validity gates. |
