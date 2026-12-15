# DRAFT preregistration: Split-SHD class-incremental continual learning against parameter-matched EWC, SI, reservoir ER, and DER++ baselines

**Status: DRAFT, 2026-12-14. Not attested.** It becomes a registration only when
the owner commits it to BINN `results/`, with the frozen `continual-suite`
binary, before any scientific cell of the series exists. Git history is the
attestation, and an agent session may not attest it. Claims are marked
**verified** (with a source), **inferred**, or **unverified**.

**Kill-gate status:** Gate G2 FAIL under `c1-118207fbc3eaba53` still stands.
This suite is an **exploratory post-G2 continual branch** and refuses to run
without explicit `--enable-c2`, `--override-g2-for c2`, or
`BINN_OVERRIDE_G2_FOR=c2`.

**Depends on:**
- `SplitShdStream` and `ContinualStream` in `binn-data/src/split_shd.rs`
  wrapping the existing `BINNSHD1` cache (`binn-data/src/shd.rs`);
- parameter-matched pure-Rust hidden-layer baselines in GC1-exempt files
  `binn-learn/src/continual_ewc_baseline.rs`,
  `binn-learn/src/continual_si_baseline.rs`, and
  `binn-learn/src/continual_er_baseline.rs` sized via
  `binn-learn/src/continual_capacity.rs`;
- Algorithm R reservoir sampling (`binn_core::Rng`, ChaCha12) in
  `binn-learn/src/c2_replay_baseline.rs`, `binn-learn/src/consolidation.rs`,
  and `binn-learn/src/continual_er_baseline.rs`;
- unified runner `binn-lab/src/runner_continual_suite.rs` and CLI binary
  `binn-lab/experiments/continual_suite.rs`.

---

## 1. The question

Historical C2 (`results/c2_g3.md`) and U21 (`results/u21_consolidation.md`)
evaluations tested 5-class synthetic prototype vectors against a 30-parameter
linear FIFO replay baseline (`C2ReplayBaseline`) or no gradient baseline at all,
and omitted `n_params_local`, `n_params_baseline`, and `activity_sparsity` from
reported tables.

The preregistered question: **on 20-class Split-SHD presented in 5 sequential
4-class phases without task IDs, does the local spiking BINN path (`Engine` +
k-WTA `Area` + `ThreeFactor`, zero raw replay buffer) achieve lower relative
forgetting `F_T` and non-trivial final accuracy `A_T` relative to
parameter-matched pure-Rust EWC, SI, reservoir ER, and DER++ baselines while
satisfying GC1–GC7?**

---

## 2. Operating point and locked design

- **Dataset:** Split-SHD (`BINNSHD1` cache, `N_IN = 700`, `T = 100`, 20 spoken
  digit classes partitioned into 5 sequential phases of 4 classes each:
  `{0..3}`, `{4..7}`, `{8..11}`, `{12..15}`, `{16..19}`).
- **Learner-facing contract:** Learners observe only `(frames, label)` via
  `SplitShdExample` — no task or phase IDs. Phase boundaries and held-out probes
  remain harness-private.
- **CI / PILOT preset (`--quick`):** Uses the repo `BINNSHD1` fixture
  (`data/shd/fixture`, `fixture = true`, 2 seeds, `replay_capacity = 32`).
  Always emits verdict `PILOT` and never counts as a scientific PASS or FAIL.
- **Local spiking topology (scientific):** `n_hidden_local = 128`, `k_wta = 4`,
  `p_sparse = 0.15`, `init_w = 0.12`, `eta = 0.25`, `lambda = 0.002`,
  `tau_e = 40.0`. Disclosed parameter count is `n_params_local = conn.nnz()`.
- **Baseline capacity matching (locked):** Each hidden-layer ReLU MLP baseline
  (`n_in -> n_hidden -> n_classes`, `n_params = n_hidden * (n_in + n_classes + 1) + n_classes`)
  is sized per seed by `match_mlp_hidden_width(n_params_local, n_in, n_classes)`.
  **Maximum allowed relative discrepancy:** `<= 5.0%`
  (`DEFAULT_PARAM_MATCH_TOLERANCE = 0.05`).
- **Baseline hyperparameters (locked):**
  - `baseline_lr = 0.05`
  - EWC (`CONTINUAL_EWC_HIDDEN_MLP_BASELINE`): diagonal Fisher, `lambda_ewc = 15.0`
  - SI (`CONTINUAL_SI_HIDDEN_MLP_BASELINE`): online path-integral importance,
    `c_si = 1.0`, `xi = 0.1`
  - ER (`CONTINUAL_ER_RESERVOIR_MLP_BASELINE`): Algorithm R reservoir
    (`replay_policy = "reservoir-algorithm-r"`), `replay_capacity = 200`
    (10 examples/class across 20 classes), `alpha = 0.0`, `beta = 1.0`
  - DER++ (`CONTINUAL_DERPP_RESERVOIR_MLP_BASELINE`): Algorithm R reservoir
    storing `(x, y, z)` input-logit pairs, `replay_capacity = 200`,
    `alpha = 0.5`, `beta = 0.5`

---

## 3. Locked seed schedule (n = 10 scientific seeds)

Derived deterministically from `master_seed = 0xC25D_2026_1214_0001` with
`GOLDEN = 0x9E37_79B9_7F4A_7C15` (`ContinualSuiteConfig::scientific_split_shd().seeds()`):

| index | hex seed | decimal seed |
|---:|---|---:|
| 0 | `0x5c6a599f6d5e7c14` | `6659233540290280468` |
| 1 | `0xfe33d354ec80f82b` | `18317216471144527915` |
| 2 | `0x18fb4d0a6fcb743e` | `1800117183285261374` |
| 3 | `0xba80c6c3ef3df055` | `13438959832908296277` |
| 4 | `0xd54840b96e606c68` | `15368604893566757992` |
| 5 | `0x7711fa7ee9aae87f` | `8579914188110620799` |
| 6 | `0x91d97434691d6492` | `10509558973896418450` |
| 7 | `0x33e6edede847e0a9` | `3739938146637832361` |
| 8 | `0x4dae67a36b8a5cbc` | `5597525338449665212` |
| 9 | `0xec77e118eafcd8d3` | `17039335212317464787` |

No additional seeds may be appended after observing results to rescue a
marginal verdict.

---

## 4. Preregistered hypotheses and falsifiable pass / fail bars

Evaluated in order; any hard-gate failure halts interpretation of downstream
clauses.

### HC-0: Determinism, GC1–GC7, and parameter parity (hard prerequisites)
1. **Bit-exact replay (GC3):** Re-running `continual-suite --enable-c2` on the
   same platform and `--release` binary with the same seed schedule produces
   bit-identical markdown and metric tables.
2. **GC1 & GC2 compliance:** `./scripts/gc_checks.sh` passes with zero banned
   symbols outside `*_baseline.rs` and zero external ML framework crates in
   `Cargo.toml` / `Cargo.lock`.
3. **Parameter parity:** For every seed `s`,
   `|n_params_baseline(s) - n_params_local(s)| / n_params_local(s) <= 0.05`.
4. **GC7 sparsity:** Mean `activity_sparsity` of `local-binn` lies in
   `(0.0, 0.15]` and is logged in both Summary and Per-seed tables.

### HC-1: Non-trivial final accuracy floor (`A_T`)
- 20-way SHD chance accuracy is `0.0500` (`SHD_CHANCE = 1/20`).
- **PASS bar:** Mean `A_T(local-binn) > 0.1000` (strictly more than `2x`
  chance across all 10 seeds).
- **FAIL bar:** Mean `A_T(local-binn) <= 0.1000` -> scientific **FAIL**
  (local path failed to retain useful multi-phase discrimination).

### HC-2: Forgetting advantage vs replay-free regularization baselines (`F_T`)
- Comparator: `F_reg = min(mean F_T(EWC), mean F_T(SI))`, where both EWC and
  SI use zero raw replay buffer and match `n_params_local` within 5%.
- **PASS bar:** `mean F_T(local-binn) < F_reg` (with tolerance `1e-6`).
- **FAIL bar:** `mean F_T(local-binn) >= F_reg` -> scientific **FAIL**
  (local spiking plasticity does not beat parameter-matched regularization
  baselines without replay).

### HC-3: Reference contrast vs memory-budgeted replay baselines (ER, DER++)
- `ER` and `DER++` retain `replay_capacity = 200` Algorithm R reservoir entries
  (with DER++ storing input-logit pairs) and serve as disclosed upper-bound
  replay references rather than replay-free competitors.
- **Reported, ungated for HC-2 PASS:** delta `A_T(local-binn) - A_T(DER++)` and
  `F_T(local-binn) - F_T(DER++)`, plus `A_T(ER)` and `F_T(ER)`. If
  `local-binn` also matches or beats `DER++` on `F_T` while meeting HC-1, that
  is recorded as a secondary finding.

---

## 5. What may be claimed, and what may NOT

- **May claim (if HC-0, HC-1, and HC-2 all PASS):** "On 20-class Split-SHD
  (5 sequential 4-class phases, no task IDs, 10 seeds), local spiking BINN
  achieved lower mean forgetting than parameter-matched EWC and SI within 5%
  parameter parity at disclosed `activity_sparsity`, while trailing/matching
  200-slot Algorithm R ER and DER++ by the reported margin."
- **May NOT claim:**
  1. That a `--quick` / fixture `PILOT` run constitutes a scientific PASS.
  2. That a PASS here reopens or overturns Gate G2 FAIL under
     `c1-118207fbc3eaba53`.
  3. Any comparison across platforms without same-platform controls.
  4. Unmatched-capacity comparisons (omitting `n_params_local`,
     `n_params_baseline`, `replay_policy`, or `activity_sparsity`).

---

## 6. Pre-attestation checklist

- [ ] Owner reviews and commits this draft before running any scientific
      10-seed cell on the full `BINNSHD1` cache.
- [ ] `cargo fmt --all -- --check`, `cargo clippy --locked --workspace --all-targets -- -D warnings`,
      `cargo test --locked --workspace`, and `./scripts/gc_checks.sh` all pass.
- [ ] `continual-suite --enable-c2 --quick` verified bit-identical across two
      consecutive runs.
- [ ] After scientific execution, record the full 10-seed output table in
      `results/RESULT_2026-12-14_CONTINUAL_LEARNING_SUITE.md` (including any
      refutation / FAIL verdict verbatim).
