# C3 v2 — production-engine credit assignment versus depth

**Exploratory post-G2 preregistration.** Canonical C1 protocol-v2 hash `c1-118207fbc3eaba53` remains a FAIL. C3 v1 remains preserved as a tabular terminal-reward proxy and is not evidence about the production `ThreeFactor` learner.

- protocol version: 12
- verdict: **MEASURED**
- seeds: 20
- depth: 1..=8
- train/test per depth×seed: 2000/500
- D* accuracy floor: 0.650
- production forward parity: **PASS**
- trial isolation (pairing reset): true
- counterfactual STDP scale: 1.000

## Arm hashes and D*

| arm | hash | D* |
|---|---|---:|
| `broadcast-three-factor` | `c3v2-isocf-broadcast-three-factor-7738ef47fb6e795a` | 3 |
| `rpe-three-factor` | `c3v2-isocf-rpe-three-factor-7c9255ffcbef8b98` | 3 |
| `eprop-postsynaptic` | `c3v2-isocf-eprop-postsynaptic-3a8b45fb7c4a37ae` | 3 |
| `dfa-fixed-feedback` | `c3v2-isocf-dfa-fixed-feedback-617769b4d84120de` | 2 |
| `matched-forward-oracle-gradient-reference` | `c3v2-isocf-matched-forward-oracle-gradient-reference-4d71322d682eb422` | 8 |

## Preregistered kill criterion

- rule: at least one postsynaptic arm (`eprop-postsynaptic` or `dfa-fixed-feedback`) must exceed `D* = 3` (surpassing broadcast and RPE baselines) while keeping `D = 1` mean accuracy `> 0.900`
- `eprop-postsynaptic`: `D* = 3`, `D = 1` mean = `1.0000`
- `dfa-fixed-feedback`: `D* = 2`, `D = 1` mean = `1.0000`
- outcome: **KILLED (counterfactual extension killed in favor of pure pairing reset)**

## Accuracy by depth

| depth | arm | mean | variance |
|---:|---|---:|---:|
| 1 | `broadcast-three-factor` | 1.0000 | 0.000000 |
| 1 | `rpe-three-factor` | 0.9500 | 0.050000 |
| 1 | `eprop-postsynaptic` | 1.0000 | 0.000000 |
| 1 | `dfa-fixed-feedback` | 1.0000 | 0.000000 |
| 1 | `matched-forward-oracle-gradient-reference` | 1.0000 | 0.000000 |
| 2 | `broadcast-three-factor` | 0.9614 | 0.008936 |
| 2 | `rpe-three-factor` | 0.9140 | 0.053967 |
| 2 | `eprop-postsynaptic` | 0.8884 | 0.016146 |
| 2 | `dfa-fixed-feedback` | 0.8247 | 0.011572 |
| 2 | `matched-forward-oracle-gradient-reference` | 1.0000 | 0.000000 |
| 3 | `broadcast-three-factor` | 0.8874 | 0.016566 |
| 3 | `rpe-three-factor` | 0.7371 | 0.026087 |
| 3 | `eprop-postsynaptic` | 0.7061 | 0.010102 |
| 3 | `dfa-fixed-feedback` | 0.5681 | 0.012932 |
| 3 | `matched-forward-oracle-gradient-reference` | 1.0000 | 0.000000 |
| 4 | `broadcast-three-factor` | 0.3168 | 0.016274 |
| 4 | `rpe-three-factor` | 0.6447 | 0.013959 |
| 4 | `eprop-postsynaptic` | 0.5888 | 0.012657 |
| 4 | `dfa-fixed-feedback` | 0.4783 | 0.003349 |
| 4 | `matched-forward-oracle-gradient-reference` | 1.0000 | 0.000000 |
| 5 | `broadcast-three-factor` | 0.2498 | 0.000737 |
| 5 | `rpe-three-factor` | 0.5292 | 0.017225 |
| 5 | `eprop-postsynaptic` | 0.5108 | 0.001524 |
| 5 | `dfa-fixed-feedback` | 0.5008 | 0.000963 |
| 5 | `matched-forward-oracle-gradient-reference` | 1.0000 | 0.000000 |
| 6 | `broadcast-three-factor` | 0.2466 | 0.000670 |
| 6 | `rpe-three-factor` | 0.4114 | 0.012707 |
| 6 | `eprop-postsynaptic` | 0.4077 | 0.010563 |
| 6 | `dfa-fixed-feedback` | 0.4890 | 0.000737 |
| 6 | `matched-forward-oracle-gradient-reference` | 1.0000 | 0.000000 |
| 7 | `broadcast-three-factor` | 0.2549 | 0.000590 |
| 7 | `rpe-three-factor` | 0.3550 | 0.011807 |
| 7 | `eprop-postsynaptic` | 0.2973 | 0.006630 |
| 7 | `dfa-fixed-feedback` | 0.4777 | 0.003353 |
| 7 | `matched-forward-oracle-gradient-reference` | 1.0000 | 0.000000 |
| 8 | `broadcast-three-factor` | 0.2539 | 0.000236 |
| 8 | `rpe-three-factor` | 0.2868 | 0.005802 |
| 8 | `eprop-postsynaptic` | 0.2775 | 0.005781 |
| 8 | `dfa-fixed-feedback` | 0.4555 | 0.006282 |
| 8 | `matched-forward-oracle-gradient-reference` | 1.0000 | 0.000000 |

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
