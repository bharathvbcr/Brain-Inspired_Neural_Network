# C3 v2 — production-engine credit assignment versus depth

**Exploratory post-G2 preregistration.** Canonical C1 protocol-v2 hash `c1-118207fbc3eaba53` remains a FAIL. C3 v1 remains preserved as a tabular terminal-reward proxy and is not evidence about the production `ThreeFactor` learner.

- protocol version: 12
- verdict: **MEASURED**
- trial isolation: true
- seeds: 20
- depth: 1..=8
- train/test per depth×seed: 2000/500
- D* accuracy floor: 0.650
- production forward parity: **PASS**

## Arm hashes and D*

| arm | hash | D* |
|---|---|---:|
| `broadcast-three-factor` | `c3v2-iso-broadcast-three-factor-4ae78489bc53c3cb` | 3 |
| `rpe-three-factor` | `c3v2-iso-rpe-three-factor-cbb6f015d5c9f9d9` | 4 |
| `eprop-postsynaptic` | `c3v2-iso-eprop-postsynaptic-5b50d8a88899cdff` | 3 |
| `dfa-fixed-feedback` | `c3v2-iso-dfa-fixed-feedback-ec8b2ed6a46343af` | 1 |
| `matched-forward-oracle-gradient-reference` | `c3v2-iso-matched-forward-oracle-gradient-reference-ffa70ffafdcd8953` | 8 |

## Accuracy by depth

| depth | arm | mean | variance |
|---:|---|---:|---:|
| 1 | `broadcast-three-factor` | 1.0000 | 0.000000 |
| 1 | `rpe-three-factor` | 0.9500 | 0.050000 |
| 1 | `eprop-postsynaptic` | 1.0000 | 0.000000 |
| 1 | `dfa-fixed-feedback` | 1.0000 | 0.000000 |
| 1 | `matched-forward-oracle-gradient-reference` | 1.0000 | 0.000000 |
| 2 | `broadcast-three-factor` | 0.9131 | 0.014871 |
| 2 | `rpe-three-factor` | 0.9150 | 0.018078 |
| 2 | `eprop-postsynaptic` | 0.9639 | 0.007787 |
| 2 | `dfa-fixed-feedback` | 0.5732 | 0.017719 |
| 2 | `matched-forward-oracle-gradient-reference` | 1.0000 | 0.000000 |
| 3 | `broadcast-three-factor` | 0.9015 | 0.015654 |
| 3 | `rpe-three-factor` | 0.8272 | 0.024256 |
| 3 | `eprop-postsynaptic` | 0.8285 | 0.017455 |
| 3 | `dfa-fixed-feedback` | 0.4293 | 0.007128 |
| 3 | `matched-forward-oracle-gradient-reference` | 1.0000 | 0.000000 |
| 4 | `broadcast-three-factor` | 0.4087 | 0.077426 |
| 4 | `rpe-three-factor` | 0.6535 | 0.022242 |
| 4 | `eprop-postsynaptic` | 0.4011 | 0.013921 |
| 4 | `dfa-fixed-feedback` | 0.3567 | 0.012612 |
| 4 | `matched-forward-oracle-gradient-reference` | 1.0000 | 0.000000 |
| 5 | `broadcast-three-factor` | 0.2490 | 0.000717 |
| 5 | `rpe-three-factor` | 0.5268 | 0.007202 |
| 5 | `eprop-postsynaptic` | 0.2805 | 0.001376 |
| 5 | `dfa-fixed-feedback` | 0.3098 | 0.007741 |
| 5 | `matched-forward-oracle-gradient-reference` | 1.0000 | 0.000000 |
| 6 | `broadcast-three-factor` | 0.2466 | 0.000496 |
| 6 | `rpe-three-factor` | 0.4682 | 0.005846 |
| 6 | `eprop-postsynaptic` | 0.2636 | 0.000341 |
| 6 | `dfa-fixed-feedback` | 0.3002 | 0.007376 |
| 6 | `matched-forward-oracle-gradient-reference` | 1.0000 | 0.000000 |
| 7 | `broadcast-three-factor` | 0.2491 | 0.000501 |
| 7 | `rpe-three-factor` | 0.3165 | 0.008373 |
| 7 | `eprop-postsynaptic` | 0.2412 | 0.000340 |
| 7 | `dfa-fixed-feedback` | 0.2920 | 0.004205 |
| 7 | `matched-forward-oracle-gradient-reference` | 1.0000 | 0.000000 |
| 8 | `broadcast-three-factor` | 0.2557 | 0.000547 |
| 8 | `rpe-three-factor` | 0.2744 | 0.006221 |
| 8 | `eprop-postsynaptic` | 0.2539 | 0.000489 |
| 8 | `dfa-fixed-feedback` | 0.2684 | 0.002695 |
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
