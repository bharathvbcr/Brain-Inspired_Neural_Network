# Recurrent ALIF e-prop with dual-timescale eligibility

**Protocol:** v149  
**Hash:** `recurrent-alif-eprop-v149-2cbb3f97ad493ac6`  
**Schedule:** paired Variant A/B contrast; 5 fresh seeds; 200/100; 25 epochs; hidden=64; trainable params=6404 (exact parity across all arms)  
**Verdict:** **PASS — recurrent ALIF e-prop solves Variant B without rate shortcuts**

## Disjoint validation grid selection

All arms tuned on the identical 24-point grid (`lr` in `[0.005, 0.015, 0.03]`, `tau_a` in `[10.0, 20.0]`, `beta_a` in `[0.15, 0.3]`, `tau_f` in `[8.0, 16.0]`) on disjoint seed `11105842911214914561` (80/60, 12 epochs) and frozen before test evaluation.

- **Recurrent ALIF Local e-prop:** `lr=0.030, tau_a=20.0, beta_a=0.15, tau_f=8.0` (val acc = 0.7167)
- **SGD BPTT (optimizer-matched):** `lr=0.015, tau_a=10.0, beta_a=0.15, tau_f=16.0` (val acc = 0.4333)
- **Adam BPTT:** `lr=0.005, tau_a=10.0, beta_a=0.30, tau_f=8.0` (val acc = 1.0000)

## Primary contrast summary (`jitter=0, distractors=4`)

| Variant | Raw-rate | Time-shuffled | ALIF Local mean | ALIF Local min–max | SGD BPTT | Adam BPTT | Local hidden mean | Local active frac | Local saturated frac | End mod RMS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A. rate-accessible | 1.0000 | — | 1.0000 | 1.0000–1.0000 | 1.0000 | 1.0000 | 0.0226 | 0.3589 | 0.0000 | 2.465e-4 |
| B. rate-immune | 0.2500 | 0.2340 | 0.7980 | 0.6800–0.8900 | 0.9460 | 0.9940 | 0.0124 | 0.3948 | 0.0000 | 7.490e-3 |

Hidden activity is evaluated on held-out examples after training (`active frac` >= 0.01, `saturated frac` >= 0.99).

## Per-seed audit

| Seed | Variant | Raw rate | Time-shuf | Local train | Local test | Classes | SGD BPTT | Adam BPTT | Hidden mean | Active frac | Sat frac | End mod RMS | Replay |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 11105842909767794689 | A. rate-accessible | 1.0000 | — | 1.0000 | 1.0000 | 4/4 | 1.0000 | 1.0000 | 0.0204 | 0.3719 | 0.000 | 5.235e-4 | yes |
| 11105842909767794689 | B. rate-immune | 0.2500 | 0.3100 | 0.7450 | 0.7600 | 4/4 | 0.9000 | 1.0000 | 0.0110 | 0.3503 | 0.000 | 8.672e-3 | yes |
| 11105842910036230472 | A. rate-accessible | 1.0000 | — | 1.0000 | 1.0000 | 4/4 | 1.0000 | 1.0000 | 0.0233 | 0.3381 | 0.000 | 1.522e-4 | yes |
| 11105842910036230472 | B. rate-immune | 0.2500 | 0.1600 | 0.6250 | 0.6800 | 4/4 | 0.9700 | 1.0000 | 0.0104 | 0.3314 | 0.000 | 9.506e-3 | yes |
| 11105842910304666259 | A. rate-accessible | 1.0000 | — | 1.0000 | 1.0000 | 4/4 | 1.0000 | 1.0000 | 0.0221 | 0.3420 | 0.000 | 1.734e-4 | yes |
| 11105842910304666259 | B. rate-immune | 0.2500 | 0.2500 | 0.8550 | 0.7800 | 4/4 | 0.9400 | 0.9700 | 0.0129 | 0.4127 | 0.000 | 6.947e-3 | yes |
| 11105842910573102042 | A. rate-accessible | 1.0000 | — | 1.0000 | 1.0000 | 4/4 | 1.0000 | 1.0000 | 0.0260 | 0.3830 | 0.000 | 1.504e-4 | yes |
| 11105842910573102042 | B. rate-immune | 0.2500 | 0.2300 | 0.9300 | 0.8900 | 4/4 | 0.9800 | 1.0000 | 0.0135 | 0.4327 | 0.000 | 5.907e-3 | yes |
| 11105842910841537829 | A. rate-accessible | 1.0000 | — | 1.0000 | 1.0000 | 4/4 | 1.0000 | 1.0000 | 0.0215 | 0.3595 | 0.000 | 2.330e-4 | yes |
| 11105842910841537829 | B. rate-immune | 0.2500 | 0.2200 | 0.8700 | 0.8800 | 4/4 | 0.9400 | 1.0000 | 0.0140 | 0.4469 | 0.000 | 6.419e-3 | yes |

Mechanical health: **yes**. Control validity: **yes**. BPTT reference health: **yes**. Activity health: **yes**. Scientific Variant B gate: **yes**.

## Generalization audit across `TEMPORAL_DIFFICULTIES`

| Jitter | Distractors | Raw-rate | ALIF Local mean | ALIF Local min–max | SGD BPTT | Adam BPTT | Local active frac |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 4 | 0.2500 | 0.7980 | 0.6800–0.8900 | 0.9460 | 0.9940 | 0.3948 |
| 1 | 8 | 0.2500 | 0.8220 | 0.8000–0.8600 | 0.8780 | 0.9900 | 0.3715 |
| 2 | 12 | 0.2500 | 0.7060 | 0.6600–0.7500 | 0.8580 | 0.9400 | 0.3799 |
| 3 | 16 | 0.2500 | 0.6740 | 0.5800–0.7500 | 0.7100 | 0.8860 | 0.3442 |
