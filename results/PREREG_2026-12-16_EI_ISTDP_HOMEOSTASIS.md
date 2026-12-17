# Preregistration — Dale's-Law E/I Interneurons with Vogels-Sprekeler iSTDP and Homeostatic Rate Scaling

**Date:** 2026-12-16  
**Branch:** `stitch/dales-law-ei-istdp-homeostasis-jm1-da2c1e5d-581a-4d79-8a64-b01744134456`  
**Status:** Preregistered before running scientific sweeps.

---

## 1. Hypotheses

Replacing external `k_wta` / `soft_k_wta` sorting with biologically grounded Dale's-law E/I separation, Vogels-Sprekeler symmetric inhibitory STDP (iSTDP), and slow homeostatic threshold + afferent synaptic scaling is tested against three falsifiable hypotheses:

1. **H1 (Live C1 / Gate G2):** Plastic Dale's-law E/I + iSTDP + homeostasis improves live event-driven C1 95% gap-closed LCB across $n = 20$ seeds over the prior baseline (`0.3127`) and clears the `0.50` Gate G2 threshold within valid activity bounds.
2. **H2 (Live C2 / Gate G3):** Plastic Dale's-law E/I + iSTDP + homeostasis reduces 10-seed continual-learning mean forgetting below `0.70` (from `0.8948`) while raising mean final accuracy above `0.35` (from `0.2165`).
3. **H3 (Recurrent Stability & Silent-Init Rescue):** Slow homeostatic threshold + synaptic scaling with Dale's-law E/I + iSTDP achieves `12/12` completion on the `rec+alif` grid (beating the Wave 13 `11/12` ceiling), drops `rec+fixed` saturation voids (`saturated_fraction > 0.05`) from `10/24` to `0/24`, and rescues sub-threshold silent initializations without manual retuning.

---

## 2. Shared Hyperparameter Grid & Matched Baselines

Every arm is tuned on the same shared grid prior to locked evaluation:

- `eta`: `{0.20, 0.35}`
- `lambda`: `{0.001, 0.002}`
- `tau_e`: `{40.0, 80.0}`
- `eta_i`: `{0.01, 0.02}` (E/I arms)
- `target_rate`: `{0.025, 0.05}` (E/I arms)
- `tau_homeo`: `{200.0, 400.0}` (E/I arms)

Matched-parameter and work-accounted baselines:

- **C1:** `c1-ei-istdp` (Dale's-law E/I + iSTDP + homeostasis) vs `c1-kwta` (external `k_wta` local assembly) vs `SurrogateLifReference` / `BpttBaseline` / `MatchedGradient::new_feedforward` reference ceilings.
- **C2:** `c2-ei-istdp` (Dale's-law E/I + iSTDP + homeostasis) vs `c2-kwta` (external `k_wta` continual learner) vs `C2ReplayBaseline`.
- **Recurrent stability:** 24 cells (`12 rec+alif` + `12 rec+fixed`) comparing baseline recurrent dynamics against Dale's-law E/I + iSTDP + slow homeostasis, plus a 12-seed sub-threshold silent-initialization rescue stress test.

---

## 3. Preregistered Kill Criteria

All outcomes are computed deterministically from observed per-seed metrics; negative outcomes are reported verbatim without moving thresholds:

- **C1 Kill Gate:** Reject Dale's-law E/I + iSTDP as a Gate G2 fix if 20-seed 95% gap-closed LCB fails to exceed `0.3127` or falls short of `0.50`.
- **C2 Kill Gate:** Reject iSTDP as a standalone continual-learning fix if 10-seed mean forgetting stays above `0.70` or mean final accuracy stays below `0.35`.
- **Recurrent Kill Gate:** Reject the homeostatic regime if `rec+alif` completion fails to beat `11/12` (`< 12/12`) or any cell voids with `saturated_fraction > 0.05`.

---

## 4. Reporting Contract

The resulting report (`results/RESULT_2026-12-16_EI_ISTDP_HOMEOSTASIS.md`) must include:

- Selected shared-grid hyperparameters and deterministic config hashes.
- Per-seed metrics, mean, standard deviation, and 95% LCB across all 20 C1 seeds, 10 C2 seeds, and 24 recurrent cells.
- Parameter counts, event/MAC work counters, and readout degeneracy audits (`ReadoutAudit`).
- Explicit computed pass or kill verdicts against each preregistered threshold.
