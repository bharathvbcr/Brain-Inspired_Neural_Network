# Preregistration: Unified Online One-Pass Streaming and N-Way K-Shot Few-Shot Benchmarks

Registered prior to scientific execution.

## 1. Scientific Hypothesis

We test whether BINN's local, event-driven three-factor plasticity (`ThreeFactor` / `OnlineThreeFactorLif`) can adapt competitively under:

1. **Single-pass online streaming (`online-one-pass`)**: `epochs = 1`, `batch_size = 1`, zero replay buffering, prequential (predict-before-update) evaluation against parameter-matched OTTT, SLTT, online SGD, and online surrogate-BPTT.
2. **N-way K-shot episodic adaptation (`few-shot-episodes`)**: `N = 5`, `K in {1, 5}` over strictly disjoint meta-train / meta-test class splits against parameter-matched nearest-centroid ProtoNet and K-shot online surrogate-BPTT.

## 2. Locked Disjoint Seed Blocks

All RNG draws use ChaCha12 (`binn_core::Rng`, GC3). Master seeds are strictly disjoint across protocols and schedules:

| Benchmark | Schedule | Master Seed | Replicate Count (`n_seeds`) |
|---|---|---|---:|
| `online-one-pass` | Quick / CI pilot | `0x0E1E_0001_0000_0001` | 2 |
| `online-one-pass` | Scientific | `0x0E1E_5C1E_0000_0001` | 5 |
| `few-shot-episodes` | Quick / CI pilot | `0xFE54_0001_0000_0001` | 2 |
| `few-shot-episodes` | Scientific | `0xFE54_5C1E_0000_0001` | 5 |

Quick pilot runs are automatically classified as `UNDERPOWERED` (pilot-only) by `Verdict::evaluate` and may never be cited as positive scientific evidence.

## 3. Parameter-Count Matching & Memory Complexity Rules

At matched hidden width `H`, input channels `N_IN`, and output classes `C`:

- **Exact trainable parameter parity**: Every arm (`THREE_FACTOR_LOCAL`, `ONLINE_OTTT`, `ONLINE_SLTT`, `ONLINE_SGD`, `ONLINE_SURROGATE_BPTT`, `FEW_SHOT_PROTONET`, `FEW_SHOT_KSHOT_ONLINE_BPTT`) MUST hold exactly `H * N_IN + C * H + C` trainable parameters. The runner asserts equality before execution.
- **Temporal memory invariant**:
  - `THREE_FACTOR_LOCAL`, `ONLINE_OTTT`, `ONLINE_SLTT`, `ONLINE_SGD`, and `FEW_SHOT_PROTONET` MUST maintain **O(1) resident memory in sequence length `T`** (zero `T`-length spike/membrane history buffers).
  - `ONLINE_SURROGATE_BPTT` and `FEW_SHOT_KSHOT_ONLINE_BPTT` explicitly report their **O(T)** temporal cache bytes (`2 * H * T * sizeof(f32)`) alongside peak resident bytes.

## 4. Quick and Scientific Schedules

### `online-one-pass`
- **Quick (`--quick`)**: `H = 32`, `n_seeds = 2`, 80 synthetic spatio-temporal samples (`N_IN = 24`, `T = 16`, `C = 4`), `lr = 0.04`, `lambda = 1e-4`, `beta = 2.0`, `epochs = 1`, `batch_size = 1`.
- **Scientific**: `H = 128`, `n_seeds = 5`, full SHD train split (or 400-sample synthetic stream when run without `--dataset`), `lr = 0.02`, `lambda = 1e-4`, `beta = 2.0`, `epochs = 1`, `batch_size = 1`.

### `few-shot-episodes`
- **Quick (`--quick`)**: `H = 32`, `n_seeds = 2`, `N = 5`, `K in {1, 5}`, `Q = 3`, `4` meta-test episodes per seed over 10 synthetic classes (5 meta-train, 5 meta-test).
- **Scientific**: `H = 128`, `n_seeds = 5`, `N = 5`, `K in {1, 5}`, `Q = 5`, `20` meta-test episodes per seed over disjoint 10/10 SHD classes (or 20 synthetic classes).

## 5. Preregistered BINN Loss Bars & Automated Verdicts

All verdicts are computed exclusively through `binn_lab::guards::Verdict::evaluate` after passing `ReadoutAudit::new_multiclass` and `StimulusProbe`:

| Metric | Quick Pilot Bar | Scientific Bar | Failure Condition |
|---|---:|---:|---|
| One-pass prequential accuracy | `>= 0.4500` | `>= 0.5500` | Below bar or constant predictor |
| One-pass Area Under Learning Curve (AULC) | `>= 0.3500` | `>= 0.4500` | Below bar |
| 5-way 1-shot query accuracy | `>= 0.3500` | `>= 0.4000` | Below bar or degenerate readout |
| 5-way 5-shot query accuracy | `>= 0.5000` | `>= 0.5500` | Below bar or degenerate readout |

Verdict hierarchy:
1. Any fatal `ReadoutAudit` defect (`ConstantPrediction`, `StimulusNotDelivered`, `SingleClassEvalSet`) -> `DEGENERATE`.
2. Harness validity failure -> `INVALID_HARNESS`.
3. `quick == true` or `n_seeds < required_scientific_seeds` or `n < MIN_EVAL_SAMPLES` -> `UNDERPOWERED` (pilot).
4. Meets all preregistered bars -> `PASS`; otherwise -> `FAIL`.

Every replicate MUST emit `activity_sparsity` (GC7) and disjoint `WorkCounters` (`source_spikes`, `synaptic_deliveries`, `cell_updates`, `plasticity_updates`) via `StructuredLogger::emit_results`.

## 6. Reproduction Commands

```bash
# Quick CI smoke runs (synthetic fixtures)
cargo run --locked --release -p binn-lab --bin online-one-pass -- --quick
cargo run --locked --release -p binn-lab --bin few-shot-episodes -- --quick

# Scientific runs on SHD cache
cargo run --locked --release -p binn-lab --bin online-one-pass -- \
  --dataset data/shd --out results/online_one_pass_scientific.md
cargo run --locked --release -p binn-lab --bin few-shot-episodes -- \
  --dataset data/shd --out results/few_shot_episodes_scientific.md
```
