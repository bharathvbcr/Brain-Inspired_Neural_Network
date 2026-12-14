# Next-Wave Preregistration Governance Checklist (G2–G5, U21, and Weight-Space Programming)

This document defines the mandatory preregistration template and pre-commit gate for all confirmatory next-wave campaigns covering:

1. **G2–G5 Strengthened Controls** (C1 matched/live credit assignment, C2 continual learning, C3 compositional depth, and C4/C5 scaling controls).
2. **Spiking `U21` Consolidation Controls** (`SleepConsolidationLearner` and `SpikingSleepConsolidator` under label-free sleep replay and surgical revocation).
3. **Weight-Space Programming (WSP) Confirmation Waves** (converting exploratory probes in [`results/WEIGHT_SPACE_PROGRAMMING.md`](../results/WEIGHT_SPACE_PROGRAMMING.md) into preregistered confirmatory experiments).

Enforcement is automated by [`scripts/check_prereg_governance.py`](../scripts/check_prereg_governance.py) (invoked from [`scripts/record_checks.sh`](../scripts/record_checks.sh) and CI).

---

## 1. Attestation Rules

A `results/PREREG_YYYY-MM-DD_<WAVE>.md` file counts as **attested** only when ALL of the following hold before any run or cell of the wave exists:

1. **No `DRAFT` status header** in the first 15 lines (`Status: DRAFT` or `# DRAFT ...` marks the file unattested in `results/INDEX.md` and blocks any `RESULT_*.md` from citing it).
2. **All pre-commit checklist boxes checked (`- [x]`)** — any remaining `- [ ]` checkbox marks the preregistration unattested and fails `scripts/check_prereg_governance.py` if cited by a `RESULT_*.md`.
3. **Committed to git history before data collection starts**, together with the frozen analyser script named in the preregistration.
4. **Exploratory findings remain welcome**, provided they carry an explicit top-of-file exploratory banner (`EXPLORATORY — NOT PREREGISTERED`) and do not present unpreregistered point estimates without confidence intervals as confirmatory claims.

---

## 2. Required Sections for Every Next-Wave `PREREG_*.md`

Copy and complete this template when opening a new confirmatory wave:

```markdown
# Preregistration: <Wave Name>

**Registered:** YYYY-MM-DD, before any cells or logs of this series exist.
**Scope:** <G2–G5 control | Spiking U21 control | WSP confirmation>
**Frozen Analyser:** `scripts/<analyser_name>.py` (committed in the same or earlier commit; SHA-256 recorded below)

## 1. Hypotheses and Primary Endpoints
- Primary endpoint(s): exact metric definition(s), chance baseline, and pass/fail thresholds.
- Negative / falsification outcomes: exact conditions that refute the hypothesis (must be reportable without amendment).
- Claim boundaries: `may_claim` and `must_not_claim` statements.

## 2. Frozen Seeds and Experimental Matrix
- Exact seed list (e.g., `n = 20` scientific seeds or named seed range) and train/test split protocol.
- Exact arm definitions, hyperparameters, budgets, and config hashes.
- Hardware / numerics contract (exact vs BLAS, thread count, determinism/A-A control).

## 3. Confidence Interval Formulas and Statistical Tests
- Exact CI formula (e.g., paired bootstrap 95% CI with `B = 10,000` resamples over matched seed tuples, or 95% LCB `mean - 1.96 * se` where applicable).
- Exact pairing rule (intersection over shared seeds; never pool unpaired arm means).
- Multiple-comparison / family-wise correction rule if more than one primary endpoint is tested.

## 4. Frozen Analyser Contract
- Path: `scripts/<analyser_name>.py`
- Unit test path: `scripts/test_<analyser_name>.py`
- Contract: returns `NOT EVALUABLE` on an empty or incomplete corpus, emits exact markdown summary table, and is never edited after data collection starts without a dated `AMENDMENT_*.md`.

## 5. Pre-Commit Checklist (all boxes must be `[x]` before attestation)
- [ ] `DRAFT` status removed from header block.
- [ ] Frozen seed list and experimental matrix locked.
- [ ] Primary endpoints, falsification criteria, and `must_not_claim` boundaries locked.
- [ ] Confidence interval formulas and seed-pairing rules specified verbatim.
- [ ] Frozen analyser (`scripts/<analyser_name>.py`) and its unit tests committed and passing.
- [ ] No cells or result logs from this wave exist prior to the attestation commit.
```

---

## 3. Wave-Specific Control Requirements

### A. G2–G5 Controls
- **G2 (C1):** Must run on the repaired spiking forward (`MATCHED_INPUT_SCALE = 2.0`) with ceiling-health guards enabled (`gap_closed_clamped` and `gap_exceeded_ceiling == 0`) and report broadcast-graded contrast alongside primary arms.
- **G3 (C2 Continual):** Must report both mean forgetting and final mean accuracy across `n >= 10` frozen seeds with paired confidence intervals against the replay baseline and no-replay local baseline.
- **G4/G5 (C3 Compositional Depth & Scaling):** Must report per-depth accuracy and representation fidelity across all depths `D in {1, 2, 3, 4, 6, 8}` with matched-forward oracles and paired CIs.

### B. Spiking `U21` Consolidation Controls
- Must verify zero label disclosure during offline sleep phases, surgical episode/task revocation accuracy, and paired forgetting / final-accuracy CIs across `n >= 10` frozen seeds for both `SleepConsolidationLearner` and `SpikingSleepConsolidator`.
- Must include negative controls (FIFO `exact-replay`, `offline-local-consolidation`, and shuffled-provenance ablation).

### C. Weight-Space Programming (WSP) Confirmation Waves
- Must commit the Rust harness or probe binary inside the repository workspace (no external/uncommitted `--manifest-path` crates for confirmatory waves).
- Must preregister exact edit budgets (% of CSR edges or parameter norms), physical invariants (e.g., finite threshold `theta = 1.0`, activity sparsity bounds), `n >= 20` frozen seeds (or `n >= 10` for C2/SHD where justified), and paired bootstrap CIs for every claimed rescue over the untweaked baseline.
