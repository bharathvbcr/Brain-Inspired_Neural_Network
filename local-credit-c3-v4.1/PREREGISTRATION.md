# Protocol v4.1 (`local-credit-c3-v4.1`) — Preregistration (Frozen Before Test Execution)

## Frozen Configuration Hash
- **Protocol**: `local-credit-c3-v4.1`
- **Frozen `local-credit-c3-v4.1/config.json` SHA-256**: `4ba9b86f32543ee6b6d9a9f7a90bae97f37b07843b7ea544df16c661136d2468`
- **Predecessor**: `local-credit-c3-v4` (reference SHA-256 `5727f8354b5ee3b1a47ee76ce6efc5078d26deb9f710780e960c073c7dd4c1e5`)
- **Freeze rule**: `config.json` and this preregistration are committed **before** running any test seed (`101..=112`). The binary `local-credit-c3-v4-1` verifies the SHA-256 at runtime and refuses to run if the hash does not match.

## Falsifiable Hypothesis
Under Protocol v4, all six unconditioned 2024–2026 local credit families stall at `D* <= 3` and hit the 50% $D_4$ parity ceiling at `D >= 5` because single unconditioned feedback matrices `B_l` average over non-commuting $D_4$ transitions `op0 = (s + 1) % 4` and `op1 = (3 * s + 1) % 4`.

**Hypothesis**: Conditioning per-layer local feedback matrices `B_l^{(op)}` or apical dendritic gates on the active operation `op in {0, 1}` stops Jacobian averaging across non-commuting transitions and raises compositional depth from `D* = 3` to at least `D* = 6` (95% LCB >= 0.650) or closes at least 80.0% of the chance-to-BPTT gap at `D = 6`.

## Matched Forward Architecture & Dynamics
- **Task generator**: `binn-data/src/credit_depth.rs:L71-L136` (`n_states = 4`, `n_operations = 2`).
- **Forward network**: `H = 32`, `beta = 0.5`, strictly matched `P(D) = 2112 * D + 132` across all arms at every depth. Extra feedback parameters are reported separately.
- **Dynamics modes**:
  1. `smooth`: `tanh` activation, `D = 1..=8`.
  2. `hard-wta-ste`: Hard top-`k` (`k = 8`) winner-take-all forward with smooth `tanh` straight-through surrogate derivative, `D = 1..=6`.

## Arms Under Test
1. `bptt-terminal` — Tuned exact terminal BPTT reference (`0` extra feedback params).
2. `dfp-2026` — Unconditioned Direct Feedback Propagation control (`128 * D` extra feedback params; verified by regression test to stall `< 0.650` at `D = 6`).
3. `dfa-opcond` — Operation-conditioned Direct Feedback Alignment, fixed random `B_l^{(op)} in R^{32 x 4}` (`256 * D` extra feedback params).
4. `dkp-pc-opcond` — Operation-conditioned Direct Kolen-Pollack Predictive Coding, local `B_l^{(op)} in R^{32 x 32}` + `B_out in R^{32 x 4}` updated purely locally via Kolen-Pollack outer-product + matched weight decay with zero weight copying (`2048 * D + 128` extra feedback params).
5. `dendritic-opcond` — Two-compartment dendritic gating inspired by Dendritic Localized Learning (`arXiv:2501.09976`), with operation-gated apical dendritic compartments `B_l^{(op)} in R^{32 x 32}` nudging somatic voltage and local somatic-basal error driving basal and apical plasticity (`2048 * D + 128` extra feedback params).

## Experimental Protocol & Kill Gate
- **Splits**: Strict 75%/25% zero-overlap disjoint splits for `D >= 4`, reporting both disjoint held-out accuracy and full-space trajectory accuracy.
- **Validation LR selection**: 4-point grid `{0.005, 0.015, 0.05, 0.15}` evaluated on 3 disjoint validation seeds (`9001..=9003`), selecting the LR maximizing mean disjoint held-out accuracy across `D = 4..=6`.
- **Fresh test evaluation**: Evaluated once on 12 fresh test seeds (`101..=112`), reporting mean, sample SD, conservative 95% LCB (`t_crit = 2.200985` for `n = 12`), `D*`, chance-to-BPTT gap closed at `D = 6`, full validation LR grid, and readout audit counts.
- **Kill gate (unmodifiable after inspection)**:
  - **PASS**: `D* >= 6` (95% LCB >= 0.650 through depth 6) OR `>= 80.0%` chance-to-BPTT gap closed at `D = 6`.
  - **KILL**: Otherwise.

## Reproduction Command
```bash
cargo test --release --locked -p binn-lab --lib local_credit_c3
cargo run --release --locked -p binn-lab --bin local-credit-c3-v4-1
```
