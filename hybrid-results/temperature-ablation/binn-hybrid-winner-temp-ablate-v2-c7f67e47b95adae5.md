# BINN-Hybrid T=2.0 winner-temperature ablation suite

- protocol: `binn-hybrid-winner-temp-ablate-v2-c7f67e47b95adae5`
- schedule: **SCIENTIFIC-ISH DEVELOPMENT ABLATION**
- seeds: 8
- budgets: [240, 960]
- learning rates: [0.035, 0.07]
- temperatures: soft, 2.0000, 1.0000, hard
- variants: 5
- all test weights unchanged: **true**
- scientific gate effect: **none**

> Fresh ablation hash family. Canonical H0 remains `HYBRID_NO_GO`; held-out seeds unused; H1–H3 stopped. This suite asks whether the soft→hard transfer collapse near **T=2.0** is stable under depth window, residual width, and connectivity changes. It is **not** a G2 rescue and does not remassage the one-task ladder `binn-hybrid-winner-temp-v1-*`.

## Ablation axes

| variant | n_states | depths | connectivity |
|---|---:|---|---|
| `baseline-dense-d1-8-s4` | 4 | 1–8 | dense |
| `width-s8-dense-d1-8` | 8 | 1–8 | dense |
| `sparse-p0.50-d1-8-s4` | 4 | 1–8 | sparse-bernoulli-0.50 |
| `shallow-dense-d1-3-s4` | 4 | 1–3 | dense |
| `deep-dense-d5-8-s4` | 4 | 5–8 | dense |

## Collapse summary (direct-terminal)

| variant | soft D* | T=2.0 D* | collapse temperature |
|---|---:|---:|---|
| `baseline-dense-d1-8-s4` | 8 | 4 | 2.0000 |
| `width-s8-dense-d1-8` | none | none | none |
| `sparse-p0.50-d1-8-s4` | none | none | none |
| `shallow-dense-d1-3-s4` | 3 | 3 | none |
| `deep-dense-d5-8-s4` | none | none | none |

## Direct-terminal transfer (best depth per temperature × variant)

| variant | temperature | D* | mean@D* | L95@D* | budget | lr | mean nnz |
|---|---|---:|---:|---:|---:|---:|---:|
| `baseline-dense-d1-8-s4` | soft | 8 | 1.0000 | 1.0000 | 960 | 0.0350 | 32 |
| `baseline-dense-d1-8-s4` | 2.0000 | 4 | 0.8778 | 0.7240 | 960 | 0.0350 | 32 |
| `baseline-dense-d1-8-s4` | 1.0000 | 8 | 1.0000 | 1.0000 | 960 | 0.0350 | 32 |
| `baseline-dense-d1-8-s4` | hard | 8 | 1.0000 | 1.0000 | 960 | 0.0350 | 32 |
| `width-s8-dense-d1-8` | soft | none | — | — | — | — | 128 |
| `width-s8-dense-d1-8` | 2.0000 | none | — | — | — | — | 128 |
| `width-s8-dense-d1-8` | 1.0000 | none | — | — | — | — | 128 |
| `width-s8-dense-d1-8` | hard | none | — | — | — | — | 128 |
| `sparse-p0.50-d1-8-s4` | soft | none | — | — | — | — | 16 |
| `sparse-p0.50-d1-8-s4` | 2.0000 | none | — | — | — | — | 16 |
| `sparse-p0.50-d1-8-s4` | 1.0000 | none | — | — | — | — | 16 |
| `sparse-p0.50-d1-8-s4` | hard | none | — | — | — | — | 16 |
| `shallow-dense-d1-3-s4` | soft | 3 | 1.0000 | 1.0000 | 960 | 0.0700 | 32 |
| `shallow-dense-d1-3-s4` | 2.0000 | 3 | 1.0000 | 1.0000 | 960 | 0.0700 | 32 |
| `shallow-dense-d1-3-s4` | 1.0000 | 3 | 1.0000 | 1.0000 | 960 | 0.0700 | 32 |
| `shallow-dense-d1-3-s4` | hard | 3 | 1.0000 | 1.0000 | 960 | 0.0700 | 32 |
| `deep-dense-d5-8-s4` | soft | none | — | — | — | — | 32 |
| `deep-dense-d5-8-s4` | 2.0000 | none | — | — | — | — | 32 |
| `deep-dense-d5-8-s4` | 1.0000 | none | — | — | — | — | 32 |
| `deep-dense-d5-8-s4` | hard | none | — | — | — | — | 32 |

## Control arms (privileged-intermediate & shuffled-label)

| variant / group | temperature | arm | min_depth | D* | mean@min_depth | L95@min_depth | best mean | best L95 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `baseline-dense-d1-8-s4` | soft | privileged-intermediate-target | 1 | 7 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `baseline-dense-d1-8-s4` | soft | shuffled-label | 1 | none | 0.1719 | 0.0806 | 0.2663 | 0.2471 |
| `baseline-dense-d1-8-s4` | 2.0000 | privileged-intermediate-target | 1 | 8 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `baseline-dense-d1-8-s4` | 2.0000 | shuffled-label | 1 | none | 0.1719 | 0.0806 | 0.2681 | 0.2549 |
| `baseline-dense-d1-8-s4` | 1.0000 | privileged-intermediate-target | 1 | 8 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `baseline-dense-d1-8-s4` | 1.0000 | shuffled-label | 1 | none | 0.1719 | 0.0806 | 0.2634 | 0.2440 |
| `baseline-dense-d1-8-s4` | hard | privileged-intermediate-target | 1 | 8 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `baseline-dense-d1-8-s4` | hard | shuffled-label | 1 | none | 0.1719 | 0.0806 | 0.2791 | 0.2455 |
| `width-s8-dense-d1-8` | soft | privileged-intermediate-target | 1 | 4 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `width-s8-dense-d1-8` | soft | shuffled-label | 1 | none | 0.1100 | 0.0416 | 0.1316 | 0.1168 |
| `width-s8-dense-d1-8` | 2.0000 | privileged-intermediate-target | 1 | 5 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `width-s8-dense-d1-8` | 2.0000 | shuffled-label | 1 | none | 0.1100 | 0.0416 | 0.1341 | 0.1188 |
| `width-s8-dense-d1-8` | 1.0000 | privileged-intermediate-target | 1 | 8 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `width-s8-dense-d1-8` | 1.0000 | shuffled-label | 1 | none | 0.1100 | 0.0416 | 0.1341 | 0.1188 |
| `width-s8-dense-d1-8` | hard | privileged-intermediate-target | 1 | 8 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `width-s8-dense-d1-8` | hard | shuffled-label | 1 | none | 0.1100 | 0.0416 | 0.2106 | 0.1901 |
| `sparse-p0.50-d1-8-s4` | soft | privileged-intermediate-target | 1 | none | 0.5569 | 0.4110 | 0.5569 | 0.4110 |
| `sparse-p0.50-d1-8-s4` | soft | shuffled-label | 1 | none | 0.1281 | 0.0220 | 0.2947 | 0.2550 |
| `sparse-p0.50-d1-8-s4` | 2.0000 | privileged-intermediate-target | 1 | none | 0.5569 | 0.4110 | 0.5569 | 0.4110 |
| `sparse-p0.50-d1-8-s4` | 2.0000 | shuffled-label | 1 | none | 0.1281 | 0.0220 | 0.2628 | 0.2545 |
| `sparse-p0.50-d1-8-s4` | 1.0000 | privileged-intermediate-target | 1 | none | 0.5569 | 0.4110 | 0.5569 | 0.4110 |
| `sparse-p0.50-d1-8-s4` | 1.0000 | shuffled-label | 1 | none | 0.1281 | 0.0220 | 0.2644 | 0.2543 |
| `sparse-p0.50-d1-8-s4` | hard | privileged-intermediate-target | 1 | none | 0.5569 | 0.4110 | 0.5569 | 0.4110 |
| `sparse-p0.50-d1-8-s4` | hard | shuffled-label | 1 | none | 0.1281 | 0.0220 | 0.3056 | 0.2714 |
| `shallow-dense-d1-3-s4` | soft | privileged-intermediate-target | 1 | 3 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `shallow-dense-d1-3-s4` | soft | shuffled-label | 1 | none | 0.2019 | 0.0871 | 0.2631 | 0.2386 |
| `shallow-dense-d1-3-s4` | 2.0000 | privileged-intermediate-target | 1 | 3 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `shallow-dense-d1-3-s4` | 2.0000 | shuffled-label | 1 | none | 0.2019 | 0.0871 | 0.2600 | 0.2433 |
| `shallow-dense-d1-3-s4` | 1.0000 | privileged-intermediate-target | 1 | 3 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `shallow-dense-d1-3-s4` | 1.0000 | shuffled-label | 1 | none | 0.2019 | 0.0871 | 0.2572 | 0.2402 |
| `shallow-dense-d1-3-s4` | hard | privileged-intermediate-target | 1 | 3 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `shallow-dense-d1-3-s4` | hard | shuffled-label | 1 | none | 0.2019 | 0.0871 | 0.2856 | 0.2481 |
| `deep-dense-d5-8-s4` | soft | privileged-intermediate-target | 5 | 7 | 0.8466 | 0.8244 | 0.8466 | 0.8244 |
| `deep-dense-d5-8-s4` | soft | shuffled-label | 5 | none | 0.2509 | 0.2049 | 0.2656 | 0.2514 |
| `deep-dense-d5-8-s4` | 2.0000 | privileged-intermediate-target | 5 | 8 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `deep-dense-d5-8-s4` | 2.0000 | shuffled-label | 5 | none | 0.2578 | 0.2369 | 0.2650 | 0.2433 |
| `deep-dense-d5-8-s4` | 1.0000 | privileged-intermediate-target | 5 | 8 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `deep-dense-d5-8-s4` | 1.0000 | shuffled-label | 5 | none | 0.2562 | 0.2349 | 0.2656 | 0.2440 |
| `deep-dense-d5-8-s4` | hard | privileged-intermediate-target | 5 | 8 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `deep-dense-d5-8-s4` | hard | shuffled-label | 5 | none | 0.1788 | 0.1596 | 0.2825 | 0.2654 |

## Limits

- Development seeds only; disjoint from frozen H0 / diagnostic families.
- Soft teacher remains a disclosed residual relaxation.
- Sparse / banded masks are fixed per seed (not learned).
- Cannot reopen H0 or authorize H1–H3 / Gate G2.
