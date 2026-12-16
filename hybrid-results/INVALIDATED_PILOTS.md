# Invalidated BINN-Hybrid development artifacts

The following protocol-v1 development outputs are retained for provenance but
must not be used as scientific evidence:

- `h0_h1_feasibility_quick.md`
- `artifacts_quick/`

Protocol v1 had two sequencing defects:

1. it trained student artifacts before the H0 direct-teacher gate was decided;
2. its pilot evaluation used seeds from the then-proposed held-out family.

Protocol v2 fixes both defects, uses separate pilot and fresh held-out seed
families, increments the semantic protocol version, and emits no student
artifact when H0 returns `HYBRID_NO_GO`.

Protocol v3 additionally guarantees that a surrogate-only H1 result can never
emit a scientific `PROCEED` decision. The H0 measurements and `HYBRID_NO_GO`
outcome are unchanged from v2.

The authoritative current development result is:

- `binn-hybrid-h0-v3-caedeec1a47475a5.md` (frozen H0 `HYBRID_NO_GO`; remains closed)

## Superseded cyclic-shift control and v1 ablation runs (retained as provenance)

All historical CSV and markdown files below are retained in place for provenance
and must not be deleted, but their negative-control (`ShuffledLabel`) and/or
small-sample `lower_95` / non-contiguous `D*` summaries are superseded by the
shared `experiment_core` protocol versions (deterministic seed-keyed
Fisher-Yates label permutation, Student's `t` `df = n - 1` bounds, contiguous
`D*` from `min_depth`, canonical C3 transitions, and `[-2.0, 2.0]` clamping):

- **Temperature ablation v1 (superseded by v2):**
  - `temperature-ablation/binn-hybrid-winner-temp-ablate-v1-4bba5113f678ca16.md` and `-sweep.csv`
  - `temperature-ablation/binn-hybrid-winner-temp-ablate-v1-88ec197d34fd71e4.md` and `-sweep.csv`
  - Defects: cyclic-shift `ShuffledLabel` (`0.0000` depth-1 accuracy), isolated per-depth training (no-op depth schedules), altered C3 op-1 involution `(state * 3 + 1) % n_states`, missing `[-2.0, 2.0]` weight clamping, non-contiguous `.max()` `D*` with normal `z = 1.96` on 8 seeds, and omitted control-arm tables. Superseded by `binn-hybrid-winner-temp-ablate-v2-c7f67e47b95adae5` (scientific) and `binn-hybrid-winner-temp-ablate-v2-0fd7606f1f697495` (smoke).
- **Smooth diagnostic v3 (superseded by protocol v4):**
  - `diagnostics/binn-hybrid-diagnostic-v3-fe72201b01e57cfe.*` and `diagnostics/binn-hybrid-diagnostic-v3-54b751e38e8212f6.*`
  - Defects: cyclic-shift `ShuffledLabel` (`(label + 1) % 4`), normal `z = 1.96` instead of Student's `t_{0.975, df}`, and non-contiguous `.max()` `D*`.
- **Production diagnostic v3 (superseded by protocol v4):**
  - `production-diagnostics/binn-hybrid-production-diagnostic-v3-f72033fbf6906b99.*` and `production-diagnostics/binn-hybrid-production-diagnostic-v3-2998fa4d999aa39d.*`
  - Defects: cyclic-shift `ShuffledLabel` (`(target + 1) % 4`), normal `z = 1.96` instead of Student's `t_{0.975, df}`, non-contiguous `.max()` `D*`, and `binn-data` op-1 involution instead of canonical C3 `[1, 3, 0, 2]`.
- **Winner-temperature ladder v1 (superseded by protocol v2):**
  - `temperature-ladder/binn-hybrid-winner-temp-v1-fa7710de68ad7bfe.*` and `temperature-ladder/binn-hybrid-winner-temp-v1-a403740b49361591.*`
  - Defects: cyclic-shift `ShuffledLabel` (`(label + 1) % 4`), normal `z = 1.96` instead of Student's `t_{0.975, df}`, and non-contiguous `.max()` `D*`.

