# Result — Configurable-Headroom Temporal Matched-Arch Suite (Rung 1, n = 20)

**Date:** 2026-12-14
**Preregistration:** [`PREREG_2026-12-14_HEADROOM_TEMPORAL_MATCHED_ARCH.md`](PREREG_2026-12-14_HEADROOM_TEMPORAL_MATCHED_ARCH.md)
**Reports & GC7 Logs:**
- Feed-forward (`c1-headroom-577607446268ec1a`): [`headroom_2026-12-14/c1_headroom_rung1_feedforward.md`](headroom_2026-12-14/c1_headroom_rung1_feedforward.md) · [`c1_headroom_rung1_feedforward_gc7.jsonl`](headroom_2026-12-14/c1_headroom_rung1_feedforward_gc7.jsonl)
- Recurrent (`c1-headroom-572d2bca0a51a237`): [`headroom_2026-12-14/c1_headroom_rung1_recurrent.md`](headroom_2026-12-14/c1_headroom_rung1_recurrent.md) · [`c1_headroom_rung1_recurrent_gc7.jsonl`](headroom_2026-12-14/c1_headroom_rung1_recurrent_gc7.jsonl)

---

## 1. T-4 Calibration Summary

Rung 1 (`n_features = 8, sequence_len = 14, max_lag = 2, distractors = 14, signal_clutter = 1, clutter_amp = 0.55`) places the tuned SuperSpike BPTT ceiling strictly inside the T-4 band `(0.70, 0.90)` on **both** forward graphs across `n = 20` confirmatory seeds, with **zero `CeilingHealth` inversions** and **zero `ReadoutAudit` defects**:

| Forward Graph | Config Hash | SuperSpike BPTT Ceiling (mean ± SE) | T-4 Band `(0.70, 0.90)` | Inversions | Readout Defects |
|---|---|---:|---|---:|---:|
| **Feed-forward** | `c1-headroom-577607446268ec1a` | **0.7117 ± 0.0158** | **MET** | 0 | 0 |
| **Recurrent** | `c1-headroom-572d2bca0a51a237` | **0.7350 ± 0.0192** | **MET** | 0 | 0 |

By contrast, Rung 0 on `recurrent` (`ceiling = 0.9483 ± 0.0091`) exceeds `0.90` and is automatically refused as `NOT EVALUABLE` by the T-4 gate, and Rung 2 (`ceiling ≈ 0.51`) falls below `0.70` and is likewise refused as `NOT EVALUABLE`.

---

## 2. Confirmatory Credit-Rule Ranking (n = 20 Disjoint Seeds)

Every arm and the SuperSpike BPTT ceiling were tuned on the identical 6-point `(lr, λ)` grid over the disjoint 5-seed calibration block (`0xc1adca1100000001`), then evaluated once on the disjoint 20-seed confirmatory block (`0xc1adc0af00000001`).

### Feed-Forward (`c1-headroom-577607446268ec1a`)

| Arm | Selected `(lr, λ)` | Mean Acc ± SE | 95% Acc LCB | Gap Closed | 95% Gap LCB | GC7 Sparsity | Verdict |
|---|---|---:|---:|---:|---:|---:|---|
| **SuperSpike BPTT (ceiling)** | `(0.0500, 0.0005)` | **0.7117 ± 0.0158** | 0.6808 | 1.0000 | 1.0000 | 0.0066 | CEILING |
| **Discrete EventProp** | `(0.0500, 0.0005)` | **0.6575 ± 0.0141** | 0.6299 | 0.5500 | 0.3947 | 0.0124 | FAIL |
| **Graded DFA** | `(0.0050, 0.0005)` | **0.5392 ± 0.0142** | 0.5114 | 0.1673 | 0.0988 | 0.1664 | FAIL |
| **Broadcast-graded** | `(0.0050, 0.0000)` | **0.5183 ± 0.0138** | 0.4912 | 0.0955 | 0.0220 | 0.1812 | FAIL |
| **E1.1 Graded RPE Critic** | `(0.0050, 0.0000)` | **0.5133 ± 0.0100** | 0.4937 | 0.0724 | -0.0288 | 0.0004 | FAIL |
| **REINFORCE × frozen B_i** | `(0.0200, 0.0005)` | **0.5033 ± 0.0113** | 0.4813 | 0.0398 | 0.0033 | 0.1664 | FAIL |
| **E1.3 Online Learned FB** | `(0.0200, 0.0000)` | **0.5025 ± 0.0094** | 0.4841 | 0.0621 | 0.0072 | 0.1810 | FAIL |
| **Broadcast ±1 three-factor** | `(0.0050, 0.0005)` | **0.4900 ± 0.0122** | 0.4661 | 0.0425 | 0.0019 | 0.0401 | FAIL |

### Recurrent (`c1-headroom-572d2bca0a51a237`)

| Arm | Selected `(lr, λ)` | Mean Acc ± SE | 95% Acc LCB | Gap Closed | 95% Gap LCB | GC7 Sparsity | Verdict |
|---|---|---:|---:|---:|---:|---:|---|
| **SuperSpike BPTT (ceiling)** | `(0.0500, 0.0005)` | **0.7350 ± 0.0192** | 0.6973 | 1.0000 | 1.0000 | 0.0192 | CEILING |
| **Discrete EventProp** | `(0.0200, 0.0005)` | **0.6142 ± 0.0246** | 0.5660 | 0.3254 | 0.1534 | 0.0906 | FAIL |
| **Graded DFA** | `(0.0050, 0.0000)` | **0.5492 ± 0.0178** | 0.5142 | 0.1816 | 0.0659 | 0.1822 | FAIL |
| **Broadcast-graded** | `(0.0050, 0.0000)` | **0.5417 ± 0.0156** | 0.5110 | 0.1528 | 0.0565 | 0.1821 | FAIL |
| **E1.1 Graded RPE Critic** | `(0.0050, 0.0000)` | **0.5183 ± 0.0103** | 0.4981 | 0.0447 | -0.0156 | 0.0005 | FAIL |
| **REINFORCE × frozen B_i** | `(0.0500, 0.0005)` | **0.5067 ± 0.0096** | 0.4878 | 0.0480 | -0.0057 | 0.1674 | FAIL |
| **E1.3 Online Learned FB** | `(0.0200, 0.0000)` | **0.5058 ± 0.0098** | 0.4867 | 0.0634 | 0.0081 | 0.1820 | FAIL |
| **Broadcast ±1 three-factor** | `(0.0200, 0.0005)` | **0.4933 ± 0.0041** | 0.4853 | 0.0000 | 0.0000 | 0.1748 | FAIL |

---

## 3. Scientific Reading and Supersession of Saturated Findings

1. **Supersedes saturated matched-arch rankings (`RESULT_2026-08-25_MATCHED_ARCH_RERUN.md`):** On the legacy `N_IN = 2, T = 8` coincidence task, five of seven local rules clustered between `0.89` and `0.9975` against a `1.0000` ceiling. Once distractor channels and minimal signal clutter restore headroom (`ceiling = 0.71–0.74`), those saturated scores separate sharply:
   - **Discrete EventProp** (spike-time adjoint) is the clear leader among non-BPTT rules (`0.6575` FF / `0.6142` Rec), though its 95% gap-closed LCB (`0.3947` FF / `0.1534` Rec) still falls short of the preregistered `0.50` Gate G2 bar.
   - **Graded DFA** (`0.5392` FF / `0.5492` Rec) and **Broadcast-graded** (`0.5183` FF / `0.5417` Rec) lose most of their saturated-task accuracy under multi-channel distractor load.
   - **REINFORCE × frozen `B_i`**, **E1.1 Graded RPE Critic**, **E1.3 Online Learned FB**, and **Broadcast ±1 three-factor** all remain near chance (`0.49–0.52`).
2. **Transfer-gap decomposition unblocked:** Both the T-4 task precondition (`0.70 < ceiling < 0.90`) and the §3 instrument preconditions (independent F1/F2/F3/F4 switches in `binn-lab/src/config.rs` and `binn-lab/src/runner.rs` with zero perturbation to `c1-118207fbc3eaba53`) are now satisfied.
3. **Archived reproducibility preserved:** `c1-118207fbc3eaba53`, `c1-match-6f6000f148f7d30c`, `c1-dfa-f79c01ea36fe27d7`, `c1-rl-d35e13c758e522f8`, and `c1-eventprop-f1e841c29755b1c8` remain bit-identical.
