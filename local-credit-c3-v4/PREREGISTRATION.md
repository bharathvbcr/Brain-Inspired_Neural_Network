# Protocol v4 (`local-credit-c3-v4`) — Preregistration & Archive Record

## Provenance & Frozen Configuration
- **Protocol**: `local-credit-c3-v4`
- **Original Protocol v4 preregistration SHA-256**: `5727f8354b5ee3b1a47ee76ce6efc5078d26deb9f710780e960c073c7dd4c1e5`
- **Archived `local-credit-c3-v4/config.json` SHA-256**: `4fb261da44351bec30c664c7b993d5a3fe2bf8b6f068c24ee36c24bbaf9b0e9b`
- **Canonical records untouched**: `results/` (including `results/c3_v2_production.md`) and `hybrid-results/` (including `hybrid-results/RESEARCH_FINDINGS.md`) remain unchanged.

## Task & Matched Forward Architecture
- **Generator**: `binn-data/src/credit_depth.rs:L71-L136` (`true_transition`, `compose_target`), non-abelian dihedral group $D_4$ on `n_states = 4`, `n_operations = 2` where both `op0 = (s + 1) % 4` and `op1 = (3 * s + 1) % 4` flip state parity `s mod 2`.
- **Forward architecture**: Hidden width `H = 32`, residual skip `beta = 0.5`, smooth `tanh` activation across depths `D = 1..=8`.
- **Matched trainable forward parameters**: Strictly `P(D) = 2112 * D + 132` across all 7 arms (`2 * (32*32 + 32)` per layer + `4*32 + 4` readout). Any extra feedback parameters are reported separately.

## Arms Under Test
1. `bptt-terminal` — Exact terminal backpropagation through time (verified by central finite differences, `max |Delta| < 1e-5`).
2. `ftp-2026` — Forward Target Propagation (`arXiv:2506.11030v2`), unconditioned per-layer inverse map `G_l`.
3. `dfp-2026` — Direct Feedback Propagation (`arXiv:2612.16729`), unconditioned direct feedback `B_l`.
4. `dkp-pc-2026` — Direct Kolen-Pollack Predictive Coding (`arXiv:2602.15571`), unconditioned feedback `B_l`.
5. `dfa-fixed` — Direct Feedback Alignment, fixed random unconditioned `B_l`.
6. `mono-forward-2026` — Mono-Forward (`arXiv:2501.09238v2`), strictly layer-local forward classifier head `M_l`.
7. `rpe-three-factor` — Scalar terminal reward-prediction-error three-factor Hebbian rule.

## Splits, Tuning, & Statistical Kill Gate
- **Splits**: Strict zero-overlap 75%/25% disjoint train/held-out trajectory splits for `D >= 4` (full space for `D < 4`), reporting both disjoint held-out accuracy and full-space trajectory accuracy.
- **Validation LR grid**: `{0.005, 0.015, 0.05, 0.15}` selected on 3 disjoint validation seeds (`9001..=9003`), maximizing mean disjoint held-out accuracy across `D = 4..=6`.
- **Test evaluation**: Evaluated once on 12 fresh test seeds (`101..=112`), reporting mean, sample SD, conservative 95% LCB (`t_crit = 2.200985` for `n = 12`), `D*` (contiguous depth with 95% LCB >= 0.650), and chance-to-BPTT gap closed at `D = 6`.
- **Kill gate**: `D* >= 6` (95% LCB >= 0.650) OR `>= 80.0%` chance-to-BPTT gap closed at `D = 6`.

## Reproduction Command
```bash
cargo test --release --locked -p binn-lab --lib local_credit_c3
cargo run --release --locked -p binn-lab --bin local-credit-c3-v4
```
