# T=2.0 winner-temperature ablation — summary

**Current v2 scientific-ish hash:** `binn-hybrid-winner-temp-ablate-v2-c7f67e47b95adae5`  
**Current v2 smoke hash:** `binn-hybrid-winner-temp-ablate-v2-0fd7606f1f697495`

Fresh family — does **not** remassage `binn-hybrid-winner-temp-v1-*` or reopen H0 / G2.

## Axes (all three)

1. **Depth schedule:** full 1–8 (multi-depth joint), shallow 1–3 (multi-depth joint), deep 5–8 (multi-depth joint)  
2. **Width / area size:** `n_states ∈ {4, 8}` (canonical non-involution C3 algebra via `experiment_core`)  
3. **Connectivity:** dense vs Bernoulli `p=0.50` (with `[-2.0, 2.0]` weight clamping)

## Collapse at T=2.0 (direct-terminal, v2 scientific-ish, Student's t df=7, contiguous D*)

| variant | soft D* | T=2.0 D* | collapse |
|---|---:|---:|---|
| `baseline-dense-d1-8-s4` | 8 | 4 | **2.0000** |
| `width-s8-dense-d1-8` | none | none | none |
| `sparse-p0.50-d1-8-s4` | none | none | none |
| `shallow-dense-d1-3-s4` | 3 | 3 | none |
| `deep-dense-d5-8-s4` | none | none | none |

## Control-arm summary (v2 scientific-ish)

- `privileged-intermediate-target` clears `D* = 7–8` on `baseline-dense-d1-8-s4` and `deep-dense-d5-8-s4`, `D* = 3` on `shallow-dense-d1-3-s4`, and `D* = 4–8` on `width-s8-dense-d1-8`.
- `shuffled-label` (deterministic seed-keyed Fisher-Yates label permutation) yields `D* = none` across all variants and temperatures, with `mean@min_depth` near chance (`0.1719–0.2578` for `n_states = 4`, `0.1100` for `n_states = 8`) rather than `0.0000`.
- Full control-arm tables are rendered directly in `binn-hybrid-winner-temp-ablate-v2-c7f67e47b95adae5.md`.

**Takeaway:** Under multi-depth joint training with canonical C3 algebra, `[-2.0, 2.0]` weight clamping, Student's `t` (`df = 7`) bounds, and contiguous `D*`, full-window `baseline-dense-d1-8-s4` still exhibits a transfer dip at **T=2.0** (`D* = 4` vs soft `D* = 8`), `shallow-dense-d1-3-s4` preserves `D* = 3` across temperatures, and `sparse-p0.50-d1-8-s4`, `width-s8-dense-d1-8`, and `deep-dense-d5-8-s4` do not clear the contiguous soft floor under this development budget. Not a G2 rescue.

Current v2 artifacts: `*-c7f67e47b95adae5.md` / `-sweep.csv` (scientific), `*-0fd7606f1f697495.*` (smoke).

## Superseded v1 provenance (retained, do not use as scientific evidence)

The earlier v1 artifacts remain in this directory for provenance only and are **superseded by v2**:

- `binn-hybrid-winner-temp-ablate-v1-4bba5113f678ca16.md` / `-sweep.csv` (superseded scientific v1)
- `binn-hybrid-winner-temp-ablate-v1-88ec197d34fd71e4.md` / `-sweep.csv` (superseded smoke v1)

v1 had six methodological defects fixed in v2 via `experiment_core`:

1. `ShuffledLabel` used a deterministic cyclic shift `(label + 1) % n_states` instead of Fisher-Yates label permutation, producing `0.0000` depth-1 accuracy.
2. Each depth was trained independently rather than jointly over `variant.min_depth..=variant.max_depth`, making `shallow-dense-d1-3-s4` and `deep-dense-d5-8-s4` bit-identical to `baseline-dense-d1-8-s4` on overlapping depths.
3. Operation 1 used `(state * 3 + 1) % n_states` (an involution on `n_states = 4`) instead of canonical C3 `[1, 3, 0, 2]`.
4. `ResidualModel::apply_deltas` omitted `[-2.0, 2.0]` weight clamping.
5. `D*` used non-contiguous `.max()` and normal `z = 1.96` on `n = 8` seeds (producing a spurious `soft D* = 2` for `sparse-p0.50-d1-8-s4` with `z`-bound `0.6553` vs Student's `t_{0.975,7}` bound `0.6308`).
6. Control-arm tables (`PrivilegedIntermediate` and `ShuffledLabel`) were omitted from the markdown report.

See `hybrid-results/INVALIDATED_PILOTS.md` for full cross-harness provenance.

```bash
cargo run --locked --release -p binn-hybrid-lab --bin hybrid-temperature-ablation -- \
  --quick --out-dir hybrid-results/temperature-ablation
cargo run --locked --release -p binn-hybrid-lab --bin hybrid-temperature-ablation -- \
  --out-dir hybrid-results/temperature-ablation
```
