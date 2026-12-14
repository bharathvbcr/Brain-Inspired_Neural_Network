# Preregistration — Few-Shot Meta-Learning Suite (`few-shot-5w1s`, `few-shot-5w5s`)

Registered 2026-12-14. This is a frozen code-integrity and scientific decision protocol for N-way K-shot neuromorphic meta-learning benchmarks in BINN (`binn-lab/src/runner_online_suite.rs`, `binn-lab/experiments/online_suite.rs`).

## 1. Scope and Episodic Contract

- **Move-only episode consumption:** Every episode is consumed by value via `binn_data::streaming_protocol::EpisodeStream::next_episode` (`FewShotEpisodeStream`).
- **Episode isolation:** Support-set adaptation is strictly local to each episode; production learners (`EpisodicLearner`) restore slow parameters after query evaluation so episode state cannot leak across episodes.
- **Covered protocols:**
  1. `few-shot-5w1s`: 5-way 1-shot classification (`n_way = 5`, `k_shot = 1`, `q_query = 2`, chance = `0.20`).
  2. `few-shot-5w5s`: 5-way 5-shot classification (`n_way = 5`, `k_shot = 5`, `q_query = 2`, chance = `0.20`).

## 2. Frozen Seed Blocks and Meta-Split Class Locks

### Seed Blocks
| Tier | Mode | Seed Block | Episodes per Seed |
|---|---|---|---|
| **Pilot / CI Fixture** | `--quick` | `[101, 202]` | `6` (`60` query items / seed, `>= MIN_EVAL_SAMPLES`) |
| **Calibration (frozen)** | calibration | `3000..=3873` (step `97`, `n = 10`) | `20` (`200` query items / seed) |
| **Scientific (disjoint)** | scientific | `30_000..=31_843` (step `97`, `n = 20`) | `50` (`500` query items / seed) |

### Meta-Split Class Locks (Zero Class Overlap)
- **20-class SHD / synthetic neuromorphic pool:**
  - `meta-train` classes: `{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}` (12 classes)
  - `meta-val` classes: `{12, 13, 14, 15}` (4 classes)
  - `meta-test` classes: `{16, 17, 18, 19}` (4 classes; or 5-way held-out block `{15, 16, 17, 18, 19}` when `n_way = 5` on 20-class pools)
- **CI fixture pool (`10` classes):**
  - Disjoint 5-way episodes drawn deterministically via `binn_core::Rng` (ChaCha12, GC3).
- No sample or class ID from `meta-test` may enter `meta-train` updates.

## 3. Parameter-Count, Compute-Budget, and Memory Parity

Enforced by `binn-lab/src/online_parity.rs`:

- **Parameter parity:** `max_param_ratio_diff = 0.00` (`n_in * n_hidden + n_hidden * n_classes` identical across `binn-three-factor`, `binn-multi-area`, `baseline-protonet`, `baseline-fomaml`, `baseline-ottt`, `baseline-sltt`, and `baseline-online-sgd-bptt`).
- **Compute parity:** `max_ops_ratio_diff = 0.05`.
- **Memory parity:** `binn-three-factor`, `binn-multi-area`, `baseline-ottt`, `baseline-sltt`, `baseline-protonet`, and `baseline-fomaml` are audited for `O(1)` temporal memory (`peak_temporal_bytes <= step_state_bytes`), contrasted against `O(T)` `baseline-online-sgd-bptt`.

## 4. Arms and GC1 Isolation

| Arm | Crate Module | Role | GC1 Status |
|---|---|---|---|
| `binn-three-factor` | `binn-learn/src/online_traits.rs` | Production `EpisodicLearner` (local 3-factor fast weights) | Production (zero reverse-mode) |
| `binn-multi-area` | `binn-learn/src/online_traits.rs` | Production `EpisodicLearner` (inter-area feedback alignment) | Production (zero reverse-mode) |
| `baseline-protonet` | `binn-learn/src/few_shot_proto_baseline.rs` | Metric-based few-shot reference (Prototypical Networks) | GC1-exempt baseline |
| `baseline-fomaml` | `binn-learn/src/fomaml_baseline.rs` | Optimization-based few-shot reference (First-Order MAML) | GC1-exempt baseline |
| `baseline-ottt` | `binn-learn/src/online_ottt_sltt_baseline.rs` | Online constant-memory SNN reference | GC1-exempt baseline |
| `baseline-sltt` | `binn-learn/src/online_ottt_sltt_baseline.rs` | Spatial constant-memory SNN reference | GC1-exempt baseline |
| `baseline-online-sgd-bptt` | `binn-learn/src/online_sgd_bptt_baseline.rs` | Online O(T) BPTT reference | GC1-exempt baseline |

## 5. Explicit BINN Loss Bars and Decision Gates

| Protocol | Chance | Accuracy Floor | Max Query Loss Bar | BINN Bar vs ProtoNet & FOMAML |
|---|---:|---:|---:|---|
| `few-shot-5w1s` | `0.20` | `>= 0.35` | `<= 1.60` | Mean query loss `<= min(ProtoNet, FOMAML) + 0.25` and accuracy `>= 0.35` |
| `few-shot-5w5s` | `0.20` | `>= 0.50` | `<= 1.35` | Mean query loss `<= min(ProtoNet, FOMAML) + 0.20` and accuracy `>= 0.50` |

## 6. Anti-Degeneracy and Stop Rules

- Every arm is audited over all episode query predictions via `ReadoutAudit::new_multiclass` and `StimulusProbe`; any fatal degeneracy forces `Verdict::Degenerate`.
- Every seed emits a `RunLog` containing `activity_sparsity` through `StructuredLogger::emit_results` (GC7).
- Pure Rust + `binn_core::Rng` only (GC2: zero external ML frameworks; GC3: bit-exact determinism).
- Any parity violation aborts before episode execution.
