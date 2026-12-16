# BINN-Hybrid terminal-credit hierarchy on the production event engine

- protocol: `binn-hybrid-production-diagnostic-v4-41097216503be3cf`
- schedule: **FULL DEVELOPMENT DIAGNOSTIC**
- seeds: 20
- depths: 1 through 8
- budgets: [480, 1920]
- learning rates: [0.07, 0.14]
- frozen test examples per cell: 500
- mean activity sparsity (spikes/cell/step): 0.1667
- kill-gate status: **PARTIAL_DIRECT_ONLY_D_GT_1**
- event-forward contract: **PASS**
- all test weights unchanged: **true**
- scientific gate effect: **none**

> Development-only successor diagnostic. Canonical C1 protocol v2 remains a G2 failure and frozen H0 remains `HYBRID_NO_GO`. These seeds are disjoint from H0, the smooth diagnostic, and the unused held-out family. H1-H3 remain stopped.

## Mechanism contract (protocol v4)

The evaluated forward path is the production event engine: forced source spikes, delayed CSR synaptic delivery, membrane charge, and hard k-WTA winners (bit-identical spike dynamics to v3). Non-winning output cells queue counterfactual `CandidateSpike` traces via `ThreeFactor::queue_candidate_spikes` scaled by membrane margin (`max_scale=0.750`, `margin_tau=1.000`). The terminal teacher uses an annealed straight-through estimator (`mode=hard-argmax-ste`, temperature annealed from `2.00` down to `0.25`) with the matched softmax Jacobian verified by central finite differences across depths 1 through 8. It receives only the terminal label. The distilled student arm loads a checksummed `CreditHeadArtifact` via `HybridLearner` with zero teacher dependencies and updates only eligible synapses from causal local features and broadcast reward.

The privileged control receives true per-layer states and therefore has up to `depth` supervised corrections. It is an inadmissible solvability ceiling, not a matched learner.

## Best observed development D*

| arm | D* at lower-95 accuracy ≥ 0.65 |
|---|---:|
| production-existing-post-synaptic | 3 |
| production-least-squares-post-synaptic | 5 |
| production-direct-terminal | 5 |
| production-distilled-student | none |
| production-privileged-intermediate-target | 8 |
| production-shuffled-label | none |

## Best configuration by depth

| depth | arm | budget | learning rate | mean | lower 95% | activity sparsity |
|---:|---|---:|---:|---:|---:|---:|
| 1 | production-existing-post-synaptic | 1920 | 0.1400 | 1.0000 | 1.0000 | 0.1667 |
| 1 | production-least-squares-post-synaptic | 1920 | 0.1400 | 1.0000 | 1.0000 | 0.1667 |
| 1 | production-direct-terminal | 1920 | 0.1400 | 1.0000 | 1.0000 | 0.1667 |
| 1 | production-distilled-student | 1920 | 0.1400 | 0.3667 | 0.2982 | 0.1667 |
| 2 | production-existing-post-synaptic | 480 | 0.1400 | 0.5355 | 0.5216 | 0.1667 |
| 2 | production-least-squares-post-synaptic | 480 | 0.1400 | 0.5357 | 0.5224 | 0.1667 |
| 2 | production-direct-terminal | 480 | 0.1400 | 0.5739 | 0.5503 | 0.1667 |
| 2 | production-distilled-student | 1920 | 0.1400 | 0.5053 | 0.4961 | 0.1667 |
| 3 | production-existing-post-synaptic | 480 | 0.1400 | 0.7912 | 0.6812 | 0.1667 |
| 3 | production-least-squares-post-synaptic | 1920 | 0.1400 | 0.7466 | 0.6163 | 0.1667 |
| 3 | production-direct-terminal | 1920 | 0.1400 | 0.9379 | 0.8533 | 0.1667 |
| 3 | production-distilled-student | 1920 | 0.0700 | 0.3030 | 0.2406 | 0.1667 |
| 4 | production-existing-post-synaptic | 480 | 0.0700 | 0.5065 | 0.4989 | 0.1667 |
| 4 | production-least-squares-post-synaptic | 480 | 0.1400 | 0.5158 | 0.5064 | 0.1667 |
| 4 | production-direct-terminal | 480 | 0.0700 | 0.5114 | 0.5052 | 0.1667 |
| 4 | production-distilled-student | 1920 | 0.1400 | 0.4949 | 0.4849 | 0.1667 |
| 5 | production-existing-post-synaptic | 480 | 0.1400 | 0.5490 | 0.4381 | 0.1667 |
| 5 | production-least-squares-post-synaptic | 1920 | 0.0700 | 0.9081 | 0.8252 | 0.1667 |
| 5 | production-direct-terminal | 1920 | 0.1400 | 0.9759 | 0.9287 | 0.1667 |
| 5 | production-distilled-student | 480 | 0.0700 | 0.2838 | 0.2419 | 0.1667 |
| 6 | production-existing-post-synaptic | 480 | 0.0700 | 0.4989 | 0.4873 | 0.1667 |
| 6 | production-least-squares-post-synaptic | 1920 | 0.0700 | 0.5002 | 0.4901 | 0.1667 |
| 6 | production-direct-terminal | 1920 | 0.1400 | 0.4977 | 0.4878 | 0.1667 |
| 6 | production-distilled-student | 1920 | 0.1400 | 0.4900 | 0.4816 | 0.1667 |
| 7 | production-existing-post-synaptic | 480 | 0.0700 | 0.4152 | 0.3634 | 0.1667 |
| 7 | production-least-squares-post-synaptic | 1920 | 0.0700 | 0.5335 | 0.4575 | 0.1667 |
| 7 | production-direct-terminal | 1920 | 0.1400 | 0.7059 | 0.5978 | 0.1667 |
| 7 | production-distilled-student | 1920 | 0.0700 | 0.2573 | 0.2035 | 0.1667 |
| 8 | production-existing-post-synaptic | 1920 | 0.0700 | 0.5050 | 0.4966 | 0.1667 |
| 8 | production-least-squares-post-synaptic | 480 | 0.1400 | 0.5049 | 0.4959 | 0.1667 |
| 8 | production-direct-terminal | 1920 | 0.1400 | 0.5040 | 0.4949 | 0.1667 |
| 8 | production-distilled-student | 1920 | 0.1400 | 0.5041 | 0.4974 | 0.1667 |

## Paired effects at the direct-terminal optimum

| depth | direct - oracle mean | lower 95% | oracle - existing mean | lower 95% |
|---:|---:|---:|---:|---:|
| 1 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 2 | 0.0382 | 0.0189 | 0.0002 | -0.0143 |
| 3 | 0.1913 | 0.0167 | 0.2343 | 0.0618 |
| 4 | 0.0007 | -0.0085 | 0.0042 | -0.0075 |
| 5 | 0.1950 | 0.0892 | 0.4354 | 0.3258 |
| 6 | 0.0001 | -0.0123 | 0.0119 | -0.0034 |
| 7 | 0.2358 | 0.1222 | 0.1958 | 0.1337 |
| 8 | 0.0019 | -0.0110 | 0.0054 | -0.0056 |

## Controls at maximum budget and best development rate

| depth | control | learning rate | mean | lower 95% |
|---:|---|---:|---:|---:|
| 1 | production-privileged-intermediate-target | 0.1400 | 1.0000 | 1.0000 |
| 1 | production-shuffled-label | 0.1400 | 0.0000 | 0.0000 |
| 2 | production-privileged-intermediate-target | 0.1400 | 1.0000 | 1.0000 |
| 2 | production-shuffled-label | 0.0700 | 0.2802 | 0.2177 |
| 3 | production-privileged-intermediate-target | 0.1400 | 1.0000 | 1.0000 |
| 3 | production-shuffled-label | 0.1400 | 0.0000 | 0.0000 |
| 4 | production-privileged-intermediate-target | 0.1400 | 1.0000 | 1.0000 |
| 4 | production-shuffled-label | 0.1400 | 0.2916 | 0.2494 |
| 5 | production-privileged-intermediate-target | 0.1400 | 1.0000 | 1.0000 |
| 5 | production-shuffled-label | 0.1400 | 0.0000 | 0.0000 |
| 6 | production-privileged-intermediate-target | 0.1400 | 1.0000 | 1.0000 |
| 6 | production-shuffled-label | 0.0700 | 0.2505 | 0.2351 |
| 7 | production-privileged-intermediate-target | 0.1400 | 1.0000 | 1.0000 |
| 7 | production-shuffled-label | 0.1400 | 0.0000 | 0.0000 |
| 8 | production-privileged-intermediate-target | 0.1400 | 1.0000 | 1.0000 |
| 8 | production-shuffled-label | 0.0700 | 0.2468 | 0.2208 |

## Mechanistic diagnostics at initialization

| depth | gradient norm | surrogate direct drop | surrogate rotated drop | event direct drop | event rotated drop | existing cosine | oracle cosine | existing MSE | oracle MSE | existing sign | oracle sign | eligibility support | target energy eligible | activity sparsity |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.983948 | 0.000968 | -0.000423 | 0.000968 | -0.000423 | 0.8236 | 1.0000 | 0.00000001 | 0.00000000 | 0.3438 | 0.3438 | 0.1250 | 1.0000 | 0.1667 |
| 2 | 0.840886 | 0.000695 | -0.000119 | 0.000695 | -0.000119 | 0.6130 | 0.7145 | 0.00000002 | 0.00000001 | 0.3928 | 0.3928 | 0.1904 | 1.0000 | 0.1667 |
| 3 | 1.053079 | 0.001032 | -0.000370 | 0.001032 | -0.000370 | 0.6374 | 0.7327 | 0.00000003 | 0.00000001 | 0.4125 | 0.4125 | 0.2197 | 1.0000 | 0.1667 |
| 4 | 0.855969 | 0.000712 | -0.000106 | 0.000712 | -0.000106 | 0.6142 | 0.6867 | 0.00000003 | 0.00000001 | 0.4194 | 0.4194 | 0.2357 | 1.0000 | 0.1667 |
| 5 | 1.057779 | 0.001036 | -0.000361 | 0.001036 | -0.000361 | 0.6607 | 0.7323 | 0.00000004 | 0.00000002 | 0.4137 | 0.4137 | 0.2422 | 1.0000 | 0.1667 |
| 6 | 0.868358 | 0.000731 | -0.000100 | 0.000731 | -0.000100 | 0.6521 | 0.7065 | 0.00000005 | 0.00000001 | 0.4259 | 0.4259 | 0.2477 | 1.0000 | 0.1667 |
| 7 | 1.057863 | 0.001036 | -0.000347 | 0.001036 | -0.000347 | 0.6902 | 0.7422 | 0.00000006 | 0.00000002 | 0.4157 | 0.4157 | 0.2479 | 1.0000 | 0.1667 |
| 8 | 0.863696 | 0.000725 | -0.000100 | 0.000725 | -0.000100 | 0.6779 | 0.7190 | 0.00000006 | 0.00000001 | 0.4259 | 0.4259 | 0.2496 | 1.0000 | 0.1667 |

## Interpretation limits

- Best configurations are selected on these development seeds; D* values are descriptive, not confirmatory.
- Hard k-WTA is nondifferentiable. The terminal teacher is a disclosed differentiable relaxation, not a derivative of the discontinuous winner operation.
- The production hierarchy reproduces only if ordering and controls agree; exact D* equality with the smooth diagnostic is not required.
- Raw seed-level sweep and mechanism rows are emitted beside this report.
