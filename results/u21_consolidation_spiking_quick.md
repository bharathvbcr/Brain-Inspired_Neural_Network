# U21 — spiking sleep consolidation on `binn_engine::Engine`

**Exploratory post-G2 override.** Gate G2 FAIL (`c1-118207fbc3eaba53`) and Gate G3 FAIL remain unchanged. This benchmark supersedes the non-spiking linear U21 notes (`u21_consolidation.md` and `u21_consolidation_quick.md`).

- config hash: `u21-spike-8f79d0d910597725`
- protocol version: 1
- schedule: PILOT
- seeds: 3
- spiking topology: `Engine` CSR (`n_in=4`, `n_hidden=32`, `k_wta=1`, `n_classes=4`, `p_sparse=0.35`, `init_w=0.15`)
- stream: `ClassIncrementalStream` (`train_per_class=24`, `test_per_class=12`, `sequence_len=4`, `difficulty=0.05`) with fixed `LatencyEncoder`
- matched replay budget: `max_items=24`, `offline_updates=24` (class-balanced reservoir sampling; `ReplaySource::Train` enforced)
- plasticity: `ThreeFactor(eta=0.30, lambda=0.002, tau_e=40.0)` + `SpikingSleepConsolidator(eta_wake=0.25, eta_sleep=0.12)`

## Matched spiking consolidation arms

| arm | mean forgetting ± 95% CI | final accuracy ± 95% CI | mean spikes | mean elig updates | activity ratio |
|---|---:|---:|---:|---:|---:|
| no-sleep | 0.8889 ± 0.2178 | 0.2500 ± 0.0000 | 5296.0 | 42336.0 | 0.0312 |
| exact-replay | 0.2870 ± 0.1485 | 0.2500 ± 0.0000 | 7134.0 | 84672.0 | 0.0312 |
| generative-replay | 0.5648 ± 0.3626 | 0.2153 ± 0.0893 | 7129.7 | 84672.0 | 0.0312 |
| offline-local-consolidation | 0.8333 ± 0.3267 | 0.2500 ± 0.0000 | 7212.0 | 84672.0 | 0.0312 |
| spiking-sleep-provenance | 0.9444 ± 0.1089 | 0.2500 ± 0.0000 | 5304.0 | 410.0 | 0.0312 |

## Control and ablation arms

| arm | mean forgetting ± 95% CI | final accuracy ± 95% CI | mean spikes | mean elig updates | activity ratio |
|---|---:|---:|---:|---:|---:|
| wake-only | 1.0000 ± 0.0000 | 0.2500 ± 0.0000 | 5444.0 | 205.3 | 0.0312 |
| shuffled-label | 0.1667 ± 0.1886 | 0.2500 ± 0.0000 | 4935.3 | 385.0 | 0.0142 |
| gate-disabled | 0.7222 ± 0.2881 | 0.2500 ± 0.0000 | 5224.0 | 371.3 | 0.0270 |
| homeostasis-disabled | 0.9444 ± 0.1089 | 0.2500 ± 0.0000 | 5302.3 | 405.3 | 0.0312 |

## Conflict gate, provenance, and replay buffer diagnostics

| arm | conflict events | erase_gate ≥ 0.5 | mean conflict erase_gate | max erase_gate | provenance records | buffer class count [min, max] |
|---|---:|---:|---:|---:|---:|---:|
| no-sleep | 0.0 | 0.0 | 0.0000 | 0.0000 | 0.0 | — |
| exact-replay | 0.0 | 0.0 | 0.0000 | 0.0000 | 0.0 | [6, 6] |
| generative-replay | 0.0 | 0.0 | 0.0000 | 0.0000 | 0.0 | — |
| offline-local-consolidation | 0.0 | 0.0 | 0.0000 | 0.0000 | 0.0 | — |
| spiking-sleep-provenance | 163.0 | 84.0 | 0.5700 | 1.0000 | 410.0 | [6, 6] |
| wake-only | 80.7 | 47.0 | 0.6307 | 1.0000 | 205.3 | — |
| shuffled-label | 200.0 | 103.3 | 0.5320 | 1.0000 | 385.0 | [6, 6] |
| gate-disabled | 0.0 | 0.0 | 0.0000 | 0.0000 | 371.3 | [6, 6] |
| homeostasis-disabled | 160.7 | 84.0 | 0.5720 | 1.0000 | 405.3 | [6, 6] |

## Readout degeneracy audit

| arm | eval samples/seed | mean distinct predictions | mean distinct states | constant-prediction seeds | observed defects |
|---|---:|---:|---:|---:|---|
| no-sleep | 48 | 1.67 | 48.0 | 2/3 | ConstantPrediction, EqualsMajorityClass, UnderpoweredEvalSet |
| exact-replay | 48 | 3.00 | 48.0 | 0/3 | EqualsMajorityClass, UnderpoweredEvalSet |
| generative-replay | 48 | 2.33 | 48.0 | 0/3 | EqualsMajorityClass, UnderpoweredEvalSet |
| offline-local-consolidation | 48 | 1.00 | 48.0 | 3/3 | ConstantPrediction, EqualsMajorityClass, UnderpoweredEvalSet |
| spiking-sleep-provenance | 48 | 1.00 | 48.0 | 3/3 | ConstantPrediction, EqualsMajorityClass, UnderpoweredEvalSet |
| wake-only | 48 | 1.00 | 48.0 | 3/3 | ConstantPrediction, EqualsMajorityClass, UnderpoweredEvalSet |
| shuffled-label | 48 | 1.00 | 48.0 | 3/3 | ConstantPrediction, EqualsMajorityClass, UnderpoweredEvalSet |
| gate-disabled | 48 | 1.00 | 48.0 | 3/3 | ConstantPrediction, EqualsMajorityClass, UnderpoweredEvalSet |
| homeostasis-disabled | 48 | 1.00 | 48.0 | 3/3 | ConstantPrediction, EqualsMajorityClass, UnderpoweredEvalSet |

## Surgical revocation on `binn_engine::Engine` (`revoke_task_on_engine`)

Target class `0` is revoked from `engine.edge_w` and `engine.syn` after the final phase of `spiking-sleep-provenance`:

| metric | before revocation ± 95% CI | after revocation ± 95% CI |
|---|---:|---:|
| revoked target class 0 accuracy | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| retained classes (1..4) mean accuracy | 0.3333 ± 0.0000 | 0.3333 ± 0.0000 |

- mean episodes revoked: 74.0
- mean synapses modified: 168.0
- mean net weight rolled back: 0.6495

### Per-class spiking accuracy before vs after revocation

| class | role | accuracy before | accuracy after | delta |
|---:|---|---:|---:|---:|
| 0 | revoked | 0.0000 | 0.0000 | +0.0000 |
| 1 | retained | 0.0000 | 0.0000 | +0.0000 |
| 2 | retained | 0.3333 | 0.3333 | +0.0000 |
| 3 | retained | 0.6667 | 0.6667 | +0.0000 |

## Interpretation boundary

- All arms execute spikes through `binn_engine::Engine` on the identical CSR topology per seed.
- `ExactReplayBuffer` and `SpikingTraceBuffer` enforce `ReplaySource::Train` and preserve balanced coverage across all seen classes under the shared capacity budget.
- Signed `PostSynapticCredit` drives nonzero `DecoupledConsolidationGate::erase_gate` conflict activation on opposing synapses.
- These measurements are reported faithfully without post-hoc hyperparameter selection and do not reopen Gate G2 FAIL (`c1-118207fbc3eaba53`) or Gate G3 FAIL.
