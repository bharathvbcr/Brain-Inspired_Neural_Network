# U21 — spiking sleep consolidation on `binn_engine::Engine`

**Exploratory post-G2 override.** Gate G2 FAIL (`c1-118207fbc3eaba53`) and Gate G3 FAIL remain unchanged. This benchmark supersedes the non-spiking linear U21 notes (`u21_consolidation.md` and `u21_consolidation_quick.md`).

- config hash: `u21-spike-0cf428fe08b4359b`
- protocol version: 1
- schedule: scientific
- seeds: 10
- spiking topology: `Engine` CSR (`n_in=5`, `n_hidden=64`, `k_wta=2`, `n_classes=5`, `p_sparse=0.35`, `init_w=0.15`)
- stream: `ClassIncrementalStream` (`train_per_class=80`, `test_per_class=40`, `sequence_len=6`, `difficulty=0.08`) with fixed `LatencyEncoder`
- matched replay budget: `max_items=64`, `offline_updates=64` (class-balanced reservoir sampling; `ReplaySource::Train` enforced)
- plasticity: `ThreeFactor(eta=0.30, lambda=0.002, tau_e=40.0)` + `SpikingSleepConsolidator(eta_wake=0.25, eta_sleep=0.12)`

## Matched spiking consolidation arms

| arm | mean forgetting ± 95% CI | final accuracy ± 95% CI | mean spikes | mean elig updates | activity ratio |
|---|---:|---:|---:|---:|---:|
| no-sleep | 0.9900 ± 0.0196 | 0.2000 ± 0.0000 | 44825.7 | 655040.0 | 0.0312 |
| exact-replay | 0.4973 ± 0.0847 | 0.2150 ± 0.0428 | 56914.1 | 1179072.0 | 0.0312 |
| generative-replay | 0.5714 ± 0.1214 | 0.2535 ± 0.0732 | 56811.9 | 1179072.0 | 0.0312 |
| offline-local-consolidation | 0.7700 ± 0.1206 | 0.2000 ± 0.0000 | 55850.0 | 1179072.0 | 0.0312 |
| spiking-sleep-provenance | 0.4800 ± 0.2103 | 0.1600 ± 0.0523 | 45179.1 | 1785.5 | 0.0312 |

## Control and ablation arms

| arm | mean forgetting ± 95% CI | final accuracy ± 95% CI | mean spikes | mean elig updates | activity ratio |
|---|---:|---:|---:|---:|---:|
| wake-only | 1.0000 ± 0.0000 | 0.2000 ± 0.0000 | 44262.2 | 793.3 | 0.0312 |
| shuffled-label | 0.1200 ± 0.1085 | 0.2000 ± 0.0000 | 41085.9 | 2160.7 | 0.0251 |
| gate-disabled | 0.4400 ± 0.2049 | 0.1800 ± 0.0392 | 45777.5 | 1285.3 | 0.0312 |
| homeostasis-disabled | 0.5900 ± 0.2382 | 0.1800 ± 0.0392 | 45937.0 | 1722.6 | 0.0312 |

## Conflict gate, provenance, and replay buffer diagnostics

| arm | conflict events | erase_gate ≥ 0.5 | mean conflict erase_gate | max erase_gate | provenance records | buffer class count [min, max] |
|---|---:|---:|---:|---:|---:|---:|
| no-sleep | 0.0 | 0.0 | 0.0000 | 0.0000 | 0.0 | — |
| exact-replay | 0.0 | 0.0 | 0.0000 | 0.0000 | 0.0 | [12, 13] |
| generative-replay | 0.0 | 0.0 | 0.0000 | 0.0000 | 0.0 | — |
| offline-local-consolidation | 0.0 | 0.0 | 0.0000 | 0.0000 | 0.0 | — |
| spiking-sleep-provenance | 508.4 | 336.6 | 0.7109 | 1.0000 | 1785.5 | [12, 13] |
| wake-only | 238.0 | 166.0 | 0.7257 | 1.0000 | 793.3 | — |
| shuffled-label | 1084.1 | 527.7 | 0.5277 | 1.0000 | 2160.7 | [12, 13] |
| gate-disabled | 0.0 | 0.0 | 0.0000 | 0.0000 | 1285.3 | [12, 13] |
| homeostasis-disabled | 470.1 | 311.8 | 0.7190 | 1.0000 | 1722.6 | [12, 13] |

## Readout degeneracy audit

| arm | eval samples/seed | mean distinct predictions | mean distinct states | constant-prediction seeds | observed defects |
|---|---:|---:|---:|---:|---|
| no-sleep | 200 | 1.00 | 15.0 | 10/10 | ConstantPrediction, EqualsMajorityClass |
| exact-replay | 200 | 2.40 | 61.5 | 6/10 | ConstantPrediction, EqualsMajorityClass |
| generative-replay | 200 | 2.40 | 61.4 | 6/10 | ConstantPrediction, EqualsMajorityClass |
| offline-local-consolidation | 200 | 1.00 | 16.5 | 10/10 | ConstantPrediction, EqualsMajorityClass |
| spiking-sleep-provenance | 200 | 1.70 | 15.3 | 5/10 | ConstantPrediction, EqualsMajorityClass |
| wake-only | 200 | 1.00 | 15.0 | 10/10 | ConstantPrediction, EqualsMajorityClass |
| shuffled-label | 200 | 1.10 | 15.6 | 9/10 | ConstantPrediction, EqualsMajorityClass |
| gate-disabled | 200 | 1.20 | 15.0 | 8/10 | ConstantPrediction, EqualsMajorityClass |
| homeostasis-disabled | 200 | 1.30 | 19.5 | 7/10 | ConstantPrediction, EqualsMajorityClass |

## Surgical revocation on `binn_engine::Engine` (`revoke_task_on_engine`)

Target class `0` is revoked from `engine.edge_w` and `engine.syn` after the final phase of `spiking-sleep-provenance`:

| metric | before revocation ± 95% CI | after revocation ± 95% CI |
|---|---:|---:|
| revoked target class 0 accuracy | 0.2000 ± 0.2613 | 0.0000 ± 0.0000 |
| retained classes (1..5) mean accuracy | 0.1500 ± 0.0800 | 0.2500 ± 0.0000 |

- mean episodes revoked: 151.9
- mean synapses modified: 674.5
- mean net weight rolled back: 40.6697

### Per-class spiking accuracy before vs after revocation

| class | role | accuracy before | accuracy after | delta |
|---:|---|---:|---:|---:|
| 0 | revoked | 0.2000 | 0.0000 | -0.2000 |
| 1 | retained | 0.0000 | 0.1000 | +0.1000 |
| 2 | retained | 0.1000 | 0.4000 | +0.3000 |
| 3 | retained | 0.0000 | 0.2000 | +0.2000 |
| 4 | retained | 0.5000 | 0.3000 | -0.2000 |

## Interpretation boundary

- All arms execute spikes through `binn_engine::Engine` on the identical CSR topology per seed.
- `ExactReplayBuffer` and `SpikingTraceBuffer` enforce `ReplaySource::Train` and preserve balanced coverage across all seen classes under the shared capacity budget.
- Signed `PostSynapticCredit` drives nonzero `DecoupledConsolidationGate::erase_gate` conflict activation on opposing synapses.
- These measurements are reported faithfully without post-hoc hyperparameter selection and do not reopen Gate G2 FAIL (`c1-118207fbc3eaba53`) or Gate G3 FAIL.
