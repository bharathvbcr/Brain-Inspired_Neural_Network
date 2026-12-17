# C3 v2 — production-engine credit assignment versus depth

**Exploratory post-G2 preregistration.** Canonical C1 protocol-v2 hash `c1-118207fbc3eaba53` remains a FAIL. C3 v1 remains preserved as a tabular terminal-reward proxy and is not evidence about the production `ThreeFactor` learner.

- protocol version: 2
- verdict: **MEASURED**
- seeds: 20
- depth: 1..=8
- train/test per depth×seed: 2000/500
- D* accuracy floor: 0.650
- production forward parity: **PASS**

- validation-tuned iPC: `eta_ff=0.05, eta_td=0.05, gamma=0.30, lambda=0.0000`
- validation-tuned matched-backprop: `eta=0.15, lambda=0.0001`

## Arm hashes and D*

| arm | hash | D* |
|---|---|---:|
| `broadcast-three-factor` | `c3v2-broadcast-three-factor-c97b35589d7791c1` | 3 |
| `rpe-three-factor` | `c3v2-rpe-three-factor-c0469d6f35801d37` | 3 |
| `eprop-postsynaptic` | `c3v2-eprop-postsynaptic-d2b46d8fae0b8981` | none |
| `dfa-fixed-feedback` | `c3v2-dfa-fixed-feedback-9ad49817f517bead` | none |
| `incremental-pc` | `c3v2-incremental-pc-da245ef6cfdd8571` | 3 |
| `matched-backprop-baseline` | `c3v2-matched-backprop-baseline-61d997a4dc69e8e4` | 4 |
| `matched-forward-oracle-gradient-reference` | `c3v2-matched-forward-oracle-gradient-reference-5582ce8e7c3d56a9` | 8 |

## Accuracy by depth

| depth | arm | mean | variance | 95% CI | seed min..max |
|---:|---|---:|---:|---|---|
| 1 | `broadcast-three-factor` | 1.0000 | 0.000000 | [1.0000, 1.0000] | 1.0000..1.0000 |
| 1 | `rpe-three-factor` | 0.8500 | 0.134211 | [0.6894, 1.0106] | 0.0000..1.0000 |
| 1 | `eprop-postsynaptic` | 0.1909 | 0.012271 | [0.1424, 0.2394] | 0.0000..0.4820 |
| 1 | `dfa-fixed-feedback` | 0.1909 | 0.012271 | [0.1424, 0.2394] | 0.0000..0.4820 |
| 1 | `incremental-pc` | 1.0000 | 0.000000 | [1.0000, 1.0000] | 1.0000..1.0000 |
| 1 | `matched-backprop-baseline` | 1.0000 | 0.000000 | [1.0000, 1.0000] | 1.0000..1.0000 |
| 1 | `matched-forward-oracle-gradient-reference` | 0.9865 | 0.001732 | [0.9683, 1.0047] | 0.8580..1.0000 |
| 2 | `broadcast-three-factor` | 0.9107 | 0.015671 | [0.8558, 0.9656] | 0.7200..1.0000 |
| 2 | `rpe-three-factor` | 0.9248 | 0.013905 | [0.8731, 0.9765] | 0.7400..1.0000 |
| 2 | `eprop-postsynaptic` | 0.2981 | 0.008549 | [0.2576, 0.3386] | 0.1420..0.4760 |
| 2 | `dfa-fixed-feedback` | 0.2605 | 0.008060 | [0.2212, 0.2998] | 0.1160..0.4760 |
| 2 | `incremental-pc` | 0.9370 | 0.012566 | [0.8879, 0.9861] | 0.7360..1.0000 |
| 2 | `matched-backprop-baseline` | 0.9867 | 0.003538 | [0.9606, 1.0128] | 0.7340..1.0000 |
| 2 | `matched-forward-oracle-gradient-reference` | 1.0000 | 0.000000 | [1.0000, 1.0000] | 1.0000..1.0000 |
| 3 | `broadcast-three-factor` | 0.7371 | 0.052049 | [0.6371, 0.8371] | 0.1920..1.0000 |
| 3 | `rpe-three-factor` | 0.7742 | 0.026428 | [0.7030, 0.8454] | 0.4840..1.0000 |
| 3 | `eprop-postsynaptic` | 0.3342 | 0.010097 | [0.2902, 0.3782] | 0.1920..0.6060 |
| 3 | `dfa-fixed-feedback` | 0.3085 | 0.005104 | [0.2772, 0.3398] | 0.2160..0.5040 |
| 3 | `incremental-pc` | 0.6522 | 0.011109 | [0.6060, 0.6984] | 0.4620..0.7620 |
| 3 | `matched-backprop-baseline` | 0.7613 | 0.016867 | [0.7044, 0.8182] | 0.4900..1.0000 |
| 3 | `matched-forward-oracle-gradient-reference` | 1.0000 | 0.000000 | [1.0000, 1.0000] | 1.0000..1.0000 |
| 4 | `broadcast-three-factor` | 0.2615 | 0.003477 | [0.2357, 0.2873] | 0.1440..0.4020 |
| 4 | `rpe-three-factor` | 0.6048 | 0.029760 | [0.5292, 0.6804] | 0.3760..1.0000 |
| 4 | `eprop-postsynaptic` | 0.2745 | 0.001091 | [0.2600, 0.2890] | 0.2240..0.3400 |
| 4 | `dfa-fixed-feedback` | 0.2915 | 0.006486 | [0.2562, 0.3268] | 0.1800..0.4960 |
| 4 | `incremental-pc` | 0.4295 | 0.008608 | [0.3888, 0.4702] | 0.2180..0.6140 |
| 4 | `matched-backprop-baseline` | 0.6958 | 0.006332 | [0.6609, 0.7307] | 0.5040..0.7860 |
| 4 | `matched-forward-oracle-gradient-reference` | 1.0000 | 0.000000 | [1.0000, 1.0000] | 1.0000..1.0000 |
| 5 | `broadcast-three-factor` | 0.2431 | 0.000897 | [0.2300, 0.2562] | 0.1820..0.2900 |
| 5 | `rpe-three-factor` | 0.5041 | 0.008036 | [0.4648, 0.5434] | 0.2780..0.7000 |
| 5 | `eprop-postsynaptic` | 0.2608 | 0.002544 | [0.2387, 0.2829] | 0.2080..0.4260 |
| 5 | `dfa-fixed-feedback` | 0.2811 | 0.004646 | [0.2512, 0.3110] | 0.2180..0.5060 |
| 5 | `incremental-pc` | 0.3412 | 0.002041 | [0.3214, 0.3610] | 0.2300..0.4260 |
| 5 | `matched-backprop-baseline` | 0.5823 | 0.013637 | [0.5311, 0.6335] | 0.4640..0.7640 |
| 5 | `matched-forward-oracle-gradient-reference` | 1.0000 | 0.000000 | [1.0000, 1.0000] | 1.0000..1.0000 |
| 6 | `broadcast-three-factor` | 0.2520 | 0.000350 | [0.2438, 0.2602] | 0.2260..0.3020 |
| 6 | `rpe-three-factor` | 0.4158 | 0.013363 | [0.3651, 0.4665] | 0.2280..0.5540 |
| 6 | `eprop-postsynaptic` | 0.2572 | 0.000588 | [0.2466, 0.2678] | 0.2160..0.3280 |
| 6 | `dfa-fixed-feedback` | 0.2776 | 0.003064 | [0.2533, 0.3019] | 0.2060..0.4120 |
| 6 | `incremental-pc` | 0.3633 | 0.004993 | [0.3323, 0.3943] | 0.2280..0.5000 |
| 6 | `matched-backprop-baseline` | 0.4393 | 0.007526 | [0.4013, 0.4773] | 0.2480..0.5260 |
| 6 | `matched-forward-oracle-gradient-reference` | 1.0000 | 0.000000 | [1.0000, 1.0000] | 1.0000..1.0000 |
| 7 | `broadcast-three-factor` | 0.2505 | 0.000329 | [0.2425, 0.2585] | 0.2180..0.2860 |
| 7 | `rpe-three-factor` | 0.3202 | 0.010356 | [0.2756, 0.3648] | 0.2240..0.5060 |
| 7 | `eprop-postsynaptic` | 0.2521 | 0.000436 | [0.2429, 0.2613] | 0.2140..0.2960 |
| 7 | `dfa-fixed-feedback` | 0.2787 | 0.004522 | [0.2492, 0.3082] | 0.2380..0.5220 |
| 7 | `incremental-pc` | 0.3796 | 0.004670 | [0.3497, 0.4095] | 0.2660..0.5180 |
| 7 | `matched-backprop-baseline` | 0.4608 | 0.005830 | [0.4273, 0.4943] | 0.2620..0.5520 |
| 7 | `matched-forward-oracle-gradient-reference` | 1.0000 | 0.000000 | [1.0000, 1.0000] | 1.0000..1.0000 |
| 8 | `broadcast-three-factor` | 0.2550 | 0.000430 | [0.2459, 0.2641] | 0.2100..0.2900 |
| 8 | `rpe-three-factor` | 0.2776 | 0.005282 | [0.2457, 0.3095] | 0.2080..0.4960 |
| 8 | `eprop-postsynaptic` | 0.2550 | 0.000499 | [0.2452, 0.2648] | 0.2080..0.3020 |
| 8 | `dfa-fixed-feedback` | 0.2614 | 0.000699 | [0.2498, 0.2730] | 0.2300..0.3380 |
| 8 | `incremental-pc` | 0.3446 | 0.004357 | [0.3157, 0.3735] | 0.2400..0.4580 |
| 8 | `matched-backprop-baseline` | 0.3971 | 0.013895 | [0.3454, 0.4488] | 0.2140..0.5280 |
| 8 | `matched-forward-oracle-gradient-reference` | 1.0000 | 0.000000 | [1.0000, 1.0000] | 1.0000..1.0000 |

## Matched-backprop gap (`incremental-pc` minus `matched-backprop-baseline`)

| depth | iPC mean | backprop mean | gap mean | gap variance | gap 95% CI |
|---:|---:|---:|---:|---:|---|
| 1 | 1.0000 | 1.0000 | +0.0000 | 0.000000 | [+0.0000, +0.0000] |
| 2 | 0.9370 | 0.9867 | -0.0497 | 0.017868 | [-0.1083, +0.0089] |
| 3 | 0.6522 | 0.7613 | -0.1091 | 0.024810 | [-0.1781, -0.0401] |
| 4 | 0.4295 | 0.6958 | -0.2663 | 0.014230 | [-0.3186, -0.2140] |
| 5 | 0.3412 | 0.5823 | -0.2411 | 0.013815 | [-0.2926, -0.1896] |
| 6 | 0.3633 | 0.4393 | -0.0760 | 0.007500 | [-0.1140, -0.0380] |
| 7 | 0.3796 | 0.4608 | -0.0812 | 0.010532 | [-0.1262, -0.0362] |
| 8 | 0.3446 | 0.3971 | -0.0525 | 0.019693 | [-0.1140, +0.0090] |

## Forward and leakage contract

| check | passed |
|---|---|
| topology | true |
| initial weights | true |
| frozen examples | true |
| initial predictions | true |
| initial winners | true |
| initial charges | true |
| forward target independence | true |
| no test updates | true |

## Protocol

Each layer is a real event-engine transition area. A forced `(state, operation)` source spike deposits through CSR synapses; membrane charge selects one hard k-WTA state winner; the winner is force-spiked so production STDP eligibility records the selected transition. Broadcast and RPE arms receive only terminal reward. E-prop transports current downstream-weight signals, DFA uses an immutable random projection, and the matched reference receives oracle per-layer target pulses only after the shared forward rollout.

Every arm shares topology, initialization, frozen examples, forward predictions/winners/charges at initialization, target-independent forward execution, and test non-update checks. Oracle correction pulses are executed after prediction in every training arm; only the matched reference learns from them.
