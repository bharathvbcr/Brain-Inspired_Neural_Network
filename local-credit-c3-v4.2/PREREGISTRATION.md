# Protocol v4.2 (`local-credit-c3-v4.2`) — Preregistration (Frozen Before Test Execution)

## Frozen Configuration Hash
- **Protocol**: `local-credit-c3-v4.2`
- **Frozen `local-credit-c3-v4.2/config.json` SHA-256**: `6f54cdbd676b8713380902c7494986d6349314e72fcc3179617a7d881c6f05d9`
- **Predecessor**: `local-credit-c3-v4.1` (frozen SHA-256 `4ba9b86f32543ee6b6d9a9f7a90bae97f37b07843b7ea544df16c661136d2468`)
- **Freeze rule**: `config.json` and this preregistration are committed **before** running any test seed (`101..=112`). The binary `local-credit-c3-v4-2` verifies the SHA-256 at runtime and refuses to run if the hash does not match.

## Falsifiable Hypotheses
1. **Strict Synaptic Locality Audit**: PR #102's Protocol v4.1 (`dkp-pc-opcond`) relied on a non-local `grad.global_norm()` clipping reduction across all layers. Replacing `global_norm()` with strictly per-synapse gradient clamping `clamp(-5.0, 5.0)` on every forward and feedback synapse (`dkp-pc-opcond-strict-local`) preserves `D* = 6` (`>= 80.0%` chance-to-BPTT gap closed) across `smooth`, `hard-wta-k8-ste` (25% active), and event-driven `binary-spike-ste` (`{0, 1}` spikes with SuperSpike STE).
2. **Hard k-WTA Sparsity Floor**: Reducing the hard k-WTA active population below 25% (`k = 4` / 12.5%, `k = 2` / 6.25%, `k = 1` / 3.125% of `H = 32` units) induces a shared compositional depth collapse for **both** `bptt-terminal` and `dkp-pc-opcond-strict-local` (dropping from `D* = 6` to `D* = 4`, `3`, and `2`).

## Matched Forward Architecture & Dynamics
- **Task generator**: `binn-data/src/credit_depth.rs:L71-L136` (`n_states = 4`, `n_operations = 2`, non-abelian $D_4$).
- **Forward network**: `H = 32`, `beta = 0.5`, strictly matched `P(D) = 2112 * D + 132` across all arms at every depth. Extra feedback parameters are reported separately.
- **Dynamics modes (`D = 1..=6`)**:
  1. `smooth`: `tanh` activation (100% active).
  2. `hard-wta-k8-ste`: Hard top-8 winner-take-all on `|z|` (25.0% active) with signed `tanh` forward and smooth `tanh` STE derivative.
  3. `hard-wta-k4-ste`: Hard top-4 winner-take-all on `|z|` (12.5% active) with signed `tanh` forward and smooth `tanh` STE derivative.
  4. `hard-wta-k2-ste`: Hard top-2 winner-take-all on `|z|` (6.25% active) with signed `tanh` forward and smooth `tanh` STE derivative.
  5. `hard-wta-k1-ste`: Hard top-1 winner-take-all on `|z|` (3.125% active) with signed `tanh` forward and smooth `tanh` STE derivative.
  6. `binary-spike-ste`: Event-driven binary spikes `u_i = 1` if `z_i > 0` else `0`, paired with SuperSpike fast-sigmoid STE surrogate derivative `1 / (1 + |z_i|)^2`.

## Arms Under Test
1. `bptt-terminal` — Tuned exact terminal BPTT reference (`0` extra feedback params).
2. `dfp-2026` — Unconditioned Direct Feedback Propagation negative control (`128 * D` extra feedback params).
3. `dkp-pc-opcond-strict-local` — Strictly local operation-conditioned Direct Kolen-Pollack Predictive Coding (`2048 * D + 128` extra feedback params), using `apply_sgd_strict_local` and per-synapse `clamp(-5.0, 5.0)` on every forward and feedback weight/bias with zero `global_norm()` coupling and zero weight copying.

## Experimental Protocol & Kill Gate
- **Splits**: Strict 75%/25% zero-overlap disjoint splits for `D >= 4`, reporting both disjoint held-out accuracy and full-space trajectory accuracy.
- **Validation LR selection**: 4-point grid `{0.005, 0.015, 0.05, 0.15}` evaluated on 3 disjoint validation seeds (`9001..=9003`), selecting the LR maximizing mean disjoint held-out accuracy across `D = 4..=6`.
- **Fresh test evaluation**: Evaluated once on 12 fresh test seeds (`101..=112`), reporting mean, sample SD, conservative 95% LCB (`t_crit = 2.200985` for `n = 12`), `D*`, chance-to-BPTT gap closed at `D = 6`, full validation LR grid, and readout audit counts.
- **Kill gate (unmodifiable after inspection)**:
  - **PASS**: `D* >= 6` (95% LCB >= 0.650 through depth 6) OR `>= 80.0%` chance-to-BPTT gap closed at `D = 6`.
  - **KILL**: Otherwise.

## Reproduction Commands
```bash
cargo test --release --locked -p binn-lab --lib local_credit_c3
cargo run --release --locked -p binn-lab --bin local-credit-c3-v4-2
```
