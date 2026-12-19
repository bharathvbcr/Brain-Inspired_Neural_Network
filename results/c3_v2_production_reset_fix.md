# C3 v2 — production-engine credit assignment versus depth

**Exploratory post-G2 preregistration.** Canonical C1 protocol-v2 hash `c1-118207fbc3eaba53` remains a FAIL. C3 v1 remains preserved as a tabular terminal-reward proxy and is not evidence about the production `ThreeFactor` learner.

- protocol version: 2
- verdict: **MEASURED**
- seeds: 20
- depth: 1..=8
- train/test per depth×seed: 2000/500
- D* accuracy floor: 0.650
- production forward parity: **PASS**

## Arm hashes and D*

| arm | hash | D* |
|---|---|---:|
| `broadcast-three-factor` | `c3v2-broadcast-three-factor-c97b35589d7791c1` | 3 |
| `rpe-three-factor` | `c3v2-rpe-three-factor-c0469d6f35801d37` | 4 |
| `eprop-postsynaptic` | `c3v2-eprop-postsynaptic-d2b46d8fae0b8981` | 3 |
| `dfa-fixed-feedback` | `c3v2-dfa-fixed-feedback-9ad49817f517bead` | 1 |
| `matched-forward-oracle-gradient-reference` | `c3v2-matched-forward-oracle-gradient-reference-5582ce8e7c3d56a9` | 8 |

## Accuracy by depth

| depth | arm | mean | variance |
|---:|---|---:|---:|
| 1 | `broadcast-three-factor` | 1.0000 | 0.000000 |
| 1 | `rpe-three-factor` | 0.8500 | 0.134211 |
| 1 | `eprop-postsynaptic` | 1.0000 | 0.000000 |
| 1 | `dfa-fixed-feedback` | 1.0000 | 0.000000 |
| 1 | `matched-forward-oracle-gradient-reference` | 1.0000 | 0.000000 |
| 2 | `broadcast-three-factor` | 0.9135 | 0.014653 |
| 2 | `rpe-three-factor` | 0.9205 | 0.016055 |
| 2 | `eprop-postsynaptic` | 0.9879 | 0.002928 |
| 2 | `dfa-fixed-feedback` | 0.6468 | 0.021047 |
| 2 | `matched-forward-oracle-gradient-reference` | 1.0000 | 0.000000 |
| 3 | `broadcast-three-factor` | 0.9593 | 0.010069 |
| 3 | `rpe-three-factor` | 0.7894 | 0.032112 |
| 3 | `eprop-postsynaptic` | 0.7765 | 0.022314 |
| 3 | `dfa-fixed-feedback` | 0.4337 | 0.015836 |
| 3 | `matched-forward-oracle-gradient-reference` | 1.0000 | 0.000000 |
| 4 | `broadcast-three-factor` | 0.3615 | 0.040552 |
| 4 | `rpe-three-factor` | 0.6586 | 0.025265 |
| 4 | `eprop-postsynaptic` | 0.3896 | 0.014282 |
| 4 | `dfa-fixed-feedback` | 0.3796 | 0.009165 |
| 4 | `matched-forward-oracle-gradient-reference` | 1.0000 | 0.000000 |
| 5 | `broadcast-three-factor` | 0.2541 | 0.001385 |
| 5 | `rpe-three-factor` | 0.5432 | 0.008422 |
| 5 | `eprop-postsynaptic` | 0.3056 | 0.011986 |
| 5 | `dfa-fixed-feedback` | 0.3297 | 0.007797 |
| 5 | `matched-forward-oracle-gradient-reference` | 1.0000 | 0.000000 |
| 6 | `broadcast-three-factor` | 0.2590 | 0.000532 |
| 6 | `rpe-three-factor` | 0.4387 | 0.008779 |
| 6 | `eprop-postsynaptic` | 0.2573 | 0.001435 |
| 6 | `dfa-fixed-feedback` | 0.3020 | 0.003563 |
| 6 | `matched-forward-oracle-gradient-reference` | 1.0000 | 0.000000 |
| 7 | `broadcast-three-factor` | 0.2523 | 0.000368 |
| 7 | `rpe-three-factor` | 0.3961 | 0.010246 |
| 7 | `eprop-postsynaptic` | 0.2488 | 0.000681 |
| 7 | `dfa-fixed-feedback` | 0.2877 | 0.002772 |
| 7 | `matched-forward-oracle-gradient-reference` | 1.0000 | 0.000000 |
| 8 | `broadcast-three-factor` | 0.2545 | 0.000266 |
| 8 | `rpe-three-factor` | 0.2619 | 0.003247 |
| 8 | `eprop-postsynaptic` | 0.2624 | 0.000270 |
| 8 | `dfa-fixed-feedback` | 0.2577 | 0.000563 |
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
