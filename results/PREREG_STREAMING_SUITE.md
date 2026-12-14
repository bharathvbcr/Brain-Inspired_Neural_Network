# Preregistration — Online Streaming & Continual Suite (`online-suite`)

Registered 2026-12-14. This is a frozen code-integrity and scientific decision protocol for one-pass streaming and class-incremental continual learning benchmarks in BINN (`binn-lab/src/runner_online_suite.rs`, `binn-lab/experiments/online_suite.rs`, and migrated `binn-lab/experiments/continual_learning.rs`).

## 1. Scope and Streaming Contract

- **Move-only single-pass data contract:** Every training example is consumed by value via `binn_data::streaming_protocol::NeuromorphicStream::next_item` (`batch_size = 1`, zero `reset`/`rewind`/index APIs).
- **Zero offline epochs:** Multi-epoch loops over static splits are prohibited on all online arms and on `continual-learning`.
- **Covered protocols:**
  1. `one-pass-shd`: Single-pass streaming SHD (`ShdEventStream` / `ShdSplitStream`, `ShdEventContract`).
  2. `continual-stream`: Single-pass class-incremental streaming (`ClassIncrementalStreamAdapter`, zero raw-example replay buffer, zero task IDs exposed to learners).
  3. Temporal-order streaming (`TemporalOrderStream`): Available via `NeuromorphicStream` for shortcut-resistant order-dependence audits.

## 2. Frozen Seed Blocks

| Tier | Mode | Seed Block | Purpose |
|---|---|---|---|
| **Pilot / CI Fixture** | `--quick` | `[101, 202]` | Smoke verification, anti-degeneracy audit, bit-exact determinism |
| **Calibration (frozen)** | calibration | `1000..=1900` (step `97`, `n = 10`) | Hyperparameter lock prior to scientific evaluation |
| **Scientific (disjoint)** | scientific | `20_000..=21_843` (step `97`, `n = 20`) | Primary publishable comparison; never touched during tuning |

All PRNG streams use `binn_core::Rng` (ChaCha12, GC3 bit-exact determinism per seed).

## 3. Parameter-Count, Compute-Budget, and Memory Parity

Enforced before and after execution by `binn-lab/src/online_parity.rs`:

- **Parameter parity:** `max_param_ratio_diff = 0.00` (exact parameter count match `n_in * n_hidden + n_hidden * n_classes` across all production and baseline arms).
- **Compute parity:** `max_ops_ratio_diff = 0.05` (per-step operation budget within 5% of reference arm).
- **Temporal memory audit (`WorkCounters::peak_temporal_bytes` vs `step_state_bytes`):**
  - Production arms (`binn-three-factor`, `binn-multi-area`) and constant-memory baselines (`baseline-ottt`, `baseline-sltt`) must satisfy `peak_temporal_bytes <= step_state_bytes + constant_memory_slack_bytes` (`slack = 0` bytes) — verified **O(1)** in sequence length `T`.
  - Reference `baseline-online-sgd-bptt` declares `TemporalMemoryOrder::LinearOT` and records full `T`-step trajectory memory for direct O(1) vs O(T) contrast.

## 4. Arms and GC1 Isolation

| Arm | Crate Module | GC1 Status | Temporal Memory |
|---|---|---|---|
| `binn-three-factor` | `binn-learn/src/online_traits.rs` | Production (zero reverse-mode) | O(1) |
| `binn-multi-area` | `binn-learn/src/online_traits.rs` | Production (zero reverse-mode) | O(1) |
| `baseline-ottt` | `binn-learn/src/online_ottt_sltt_baseline.rs` | GC1-exempt baseline | O(1) |
| `baseline-sltt` | `binn-learn/src/online_ottt_sltt_baseline.rs` | GC1-exempt baseline | O(1) |
| `baseline-online-sgd-bptt` | `binn-learn/src/online_sgd_bptt_baseline.rs` | GC1-exempt baseline | O(T) |

## 5. Explicit BINN Loss Bars and Decision Gates

A production BINN arm achieves `PASS` on the scientific seed block only if **all** of the following hold:

| Protocol | Accuracy Floor | Max Cross-Entropy Loss Bar | Relative Bar vs `baseline-ottt` / `baseline-sltt` | Relative Bar vs `baseline-online-sgd-bptt` |
|---|---:|---:|---|---|
| `one-pass-shd` | `>= 0.15` (fixture) / `>= 0.45` (full SHD) | `<= 3.00` (fixture) / `<= 2.10` (full SHD) | Mean loss `<= OTTT + 0.15` and `<= SLTT + 0.15` | Disclose gap closed vs O(T) BPTT ceiling |
| `continual-stream` | `>= 0.40` | `<= 1.40` | Mean forgetting `<= OTTT + 0.05` and `<= SLTT + 0.05` | Disclose forgetting delta vs `baseline-online-sgd-bptt` |

## 6. Anti-Degeneracy and Stop Rules

- Every arm must pass `ReadoutAudit::new_multiclass` with `StimulusProbe` (`ConstantPrediction`, `StimulusNotDelivered`, and `SingleClassEvalSet` are fatal and force `Verdict::Degenerate`).
- Every emitted `RunLog` must include `activity_sparsity` (`StructuredLogger::emit_results` refuses emission otherwise, GC7).
- Any pre-run parity violation or post-run O(1) memory violation aborts execution before report emission.
- `--quick` / CI fixture reports are diagnostic (`PILOT`) and never replace scientific seed-block runs.
