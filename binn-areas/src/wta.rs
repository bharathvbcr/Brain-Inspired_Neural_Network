//! k-winners-take-all via partial select (U06).

use binn_core::Rng;
use binn_engine::CellId;

#[inline]
fn cmp_score_desc_id_asc(a: &(CellId, f32), b: &(CellId, f32)) -> std::cmp::Ordering {
    match b.1.partial_cmp(&a.1) {
        Some(ord) => ord.then_with(|| a.0.cmp(&b.0)),
        None => a.0.cmp(&b.0),
    }
}

#[inline]
fn cmp_key_desc_id_asc(a: &(CellId, f64), b: &(CellId, f64)) -> std::cmp::Ordering {
    match b.1.partial_cmp(&a.1) {
        Some(ord) => ord.then_with(|| a.0.cmp(&b.0)),
        None => a.0.cmp(&b.0),
    }
}

#[inline]
fn contains_winner(winners: &[CellId], sorted: bool, id: CellId) -> bool {
    if sorted {
        winners.binary_search(&id).is_ok()
    } else {
        winners.contains(&id)
    }
}

fn k_wta_in_place_finite(items: &mut Vec<(CellId, f32)>, k: usize) -> Vec<CellId> {
    if k == 0 || items.is_empty() {
        items.clear();
        return Vec::new();
    }

    let take = k.min(items.len());
    if take < items.len() {
        items.select_nth_unstable_by(take, cmp_score_desc_id_asc);
        items.truncate(take);
    }
    // Deterministic emission order.
    items.sort_unstable_by_key(|(id, _)| *id);
    items.iter().map(|&(id, _)| id).collect()
}

/// Select up to `k` winners in-place from a mutable `(cell, score)` scratch
/// buffer, avoiding an intermediate `Vec<(CellId, f32)>` allocation.
pub fn k_wta_in_place(items: &mut Vec<(CellId, f32)>, k: usize) -> Vec<CellId> {
    if k == 0 || items.is_empty() {
        items.clear();
        return Vec::new();
    }
    items.retain(|&(_, s)| s.is_finite());
    k_wta_in_place_finite(items, k)
}

/// Select up to `k` winners from `(cell, score)` pairs.
///
/// Uses `select_nth_unstable_by` (average O(n)) then sorts winners by cell id
/// for a deterministic emission order. Ties break toward the higher score,
/// then the lower `CellId`.
///
/// Returns at most `k` cell ids (fewer when `scores` is shorter than `k`).
pub fn k_wta(scores: &[(CellId, f32)], k: usize) -> Vec<CellId> {
    if k == 0 || scores.is_empty() {
        return Vec::new();
    }

    let mut items = Vec::with_capacity(scores.len());
    for &(id, s) in scores {
        if s.is_finite() {
            items.push((id, s));
        }
    }
    k_wta_in_place_finite(&mut items, k)
}

/// Score every cell in `[start, end)` with `score_fn`, then run [`k_wta`].
pub fn k_wta_range(
    start: CellId,
    end: CellId,
    k: usize,
    mut score_fn: impl FnMut(CellId) -> f32,
) -> Vec<CellId> {
    if k == 0 || start >= end {
        return Vec::new();
    }
    let mut scores = Vec::with_capacity((end - start) as usize);
    let mut id = start;
    while id < end {
        let s = score_fn(id);
        if s.is_finite() {
            scores.push((id, s));
        }
        id += 1;
    }
    k_wta_in_place_finite(&mut scores, k)
}

/// Soft/relaxed k-WTA using Gumbel-top-k log-space perturbation and partial
/// selection, reusing `keys_scratch` to avoid per-call allocations.
///
/// Samples up to `k` distinct winners from the exact Plackett-Luce distribution
/// proportional to `softmax(score / temperature)` without replacement in
/// average O(N) time by perturbing each finite score with an i.i.d. standard
/// Gumbel variate (`key = s / T - ln(-ln(u))`) and partitioning via
/// `select_nth_unstable_by`.
///
/// When `temperature <= 0`, non-finite, or small enough that `(s as f64) / (T as f64)`
/// overflows to a non-finite value, falls back to hard [`k_wta`].
/// Deterministic given `seed` (GC3) and 100% safe Rust (GC6).
pub fn soft_k_wta_in_place(
    scores: &[(CellId, f32)],
    k: usize,
    temperature: f32,
    seed: u64,
    keys_scratch: &mut Vec<(CellId, f64)>,
) -> Vec<CellId> {
    keys_scratch.clear();
    if k == 0 || scores.is_empty() {
        return Vec::new();
    }
    if !temperature.is_finite() || temperature <= 0.0 {
        return k_wta(scores, k);
    }

    let temp_f64 = temperature as f64;
    let mut rng = Rng::new(seed ^ 0x50F7_A7A0_0001);
    keys_scratch.reserve(scores.len());

    for &(id, s) in scores {
        if !s.is_finite() {
            continue;
        }
        let scaled = (s as f64) / temp_f64;
        if !scaled.is_finite() {
            keys_scratch.clear();
            return k_wta(scores, k);
        }
        let u = rng.next_f64().clamp(f64::MIN_POSITIVE, 1.0 - f64::EPSILON);
        let key = scaled - (-u.ln()).ln();
        if !key.is_finite() {
            keys_scratch.clear();
            return k_wta(scores, k);
        }
        keys_scratch.push((id, key));
    }

    if keys_scratch.is_empty() {
        return Vec::new();
    }

    let take = k.min(keys_scratch.len());
    if take < keys_scratch.len() {
        keys_scratch.select_nth_unstable_by(take, cmp_key_desc_id_asc);
        keys_scratch.truncate(take);
    }

    let mut winners: Vec<CellId> = keys_scratch.iter().map(|&(id, _)| id).collect();
    winners.sort_unstable();
    winners.dedup();
    winners
}

/// Soft/relaxed k-WTA: sample up to `k` distinct winners with probability
/// proportional to `softmax(score / temperature)`.
///
/// When `temperature <= 0` or non-finite, falls back to hard [`k_wta`].
/// Deterministic given `seed`. Used by live C1 protocol 21 (one disclosed T).
pub fn soft_k_wta(scores: &[(CellId, f32)], k: usize, temperature: f32, seed: u64) -> Vec<CellId> {
    let mut keys_scratch = Vec::new();
    soft_k_wta_in_place(scores, k, temperature, seed, &mut keys_scratch)
}

/// Straight-through k-WTA: hard winners for forward dynamics,
/// soft credit weights for backward credit assignment.
///
/// Returns `(hard_winners, soft_weights)` where:
/// - `hard_winners` is the deterministic hard k-WTA output (GC3-compliant)
/// - `soft_weights` is a `(CellId, f32)` vec with softmax-tempered weights
///   for ALL neurons in `scores`, used to scale credit signals
///
/// The straight-through trick: forward pass uses hard selection,
/// credit assignment uses the soft relaxation gradient. This preserves
/// spiking dynamics while allowing credit to flow through the
/// winner selection boundary.
pub fn k_wta_straight_through(
    scores: &[(CellId, f32)],
    k: usize,
    temperature: f32,
) -> (Vec<CellId>, Vec<(CellId, f32)>) {
    let hard_winners = k_wta(scores, k);
    let mut soft_weights = Vec::with_capacity(scores.len());

    if !temperature.is_finite() || temperature <= 0.0 {
        for &(id, _) in scores {
            let w = if hard_winners.binary_search(&id).is_ok() {
                1.0
            } else {
                0.0
            };
            soft_weights.push((id, w));
        }
        return (hard_winners, soft_weights);
    }

    let max_s = scores
        .iter()
        .map(|&(_, s)| s)
        .fold(f32::NEG_INFINITY, f32::max);

    let mut total = 0.0;
    for &(id, s) in scores {
        let w = ((s - max_s) / temperature).exp().max(0.0);
        soft_weights.push((id, w));
        total += w;
    }

    if total > 0.0 && total.is_finite() {
        for (_, w) in &mut soft_weights {
            *w /= total;
        }
        // Normalize so max weight is 1.0
        let max_w = soft_weights.iter().map(|&(_, w)| w).fold(0.0f32, f32::max);
        if max_w > 0.0 {
            for (_, w) in &mut soft_weights {
                *w /= max_w;
            }
        }
    } else {
        // Degenerate case fallback
        soft_weights.clear();
        for &(id, _) in scores {
            let w = if hard_winners.binary_search(&id).is_ok() {
                1.0
            } else {
                0.0
            };
            soft_weights.push((id, w));
        }
    }

    (hard_winners, soft_weights)
}

/// Highest score among the cells that did **not** win.
///
/// This is the competition's decision boundary: every winner sits at or above
/// it and every loser at or below it, so `score - boundary` is a cell's signed
/// distance from changing the outcome. Returns `f32::NEG_INFINITY` when nothing
/// lost (every finite-scored cell is a winner) — there is no boundary to be
/// near, which callers must treat as "no near-miss exists" rather than as a
/// distance of zero.
///
/// Takes the winner set rather than recomputing it, so it is equally valid for
/// hard [`k_wta`] and for [`soft_k_wta`], whose winners are not the top `k`.
pub fn boundary_below(scores: &[(CellId, f32)], winners: &[CellId]) -> f32 {
    if scores.is_empty() {
        return f32::NEG_INFINITY;
    }
    let sorted = winners.is_sorted();
    let mut best = f32::NEG_INFINITY;
    for &(id, s) in scores {
        if s.is_finite()
            && (s > best || (s == 0.0 && best == 0.0 && !s.is_sign_negative()))
            && !contains_winner(winners, sorted, id)
        {
            best = s;
        }
    }
    best
}

/// k-WTA that also returns the margin boundary potential.
///
/// Returns `(winners, v_boundary)` matching `(k_wta(scores, k), boundary_below(scores, &winners))`
/// in a single partition pass, where `v_boundary` is the highest finite score
/// among cells not in `winners` (`f32::NEG_INFINITY` when nothing lost).
/// Call [`boundary_below`] directly when winners are already known (such as in
/// the live C1 counterfactual arm or after [`soft_k_wta`]).
pub fn k_wta_with_margin(scores: &[(CellId, f32)], k: usize) -> (Vec<CellId>, f32) {
    if k == 0 || scores.is_empty() {
        return (Vec::new(), boundary_below(scores, &[]));
    }

    let mut items: Vec<(CellId, f32)> = scores
        .iter()
        .copied()
        .filter(|(_, s)| s.is_finite())
        .collect();
    if items.is_empty() {
        return (Vec::new(), f32::NEG_INFINITY);
    }

    let take = k.min(items.len());
    if take == items.len() {
        items.sort_unstable_by_key(|(id, _)| *id);
        let winners = items.into_iter().map(|(id, _)| id).collect();
        return (winners, f32::NEG_INFINITY);
    }

    items.select_nth_unstable_by(take, cmp_score_desc_id_asc);
    let (win_slice, lose_slice) = items.split_at_mut(take);
    win_slice.sort_unstable_by_key(|(id, _)| *id);
    let winners: Vec<CellId> = win_slice.iter().map(|&(id, _)| id).collect();

    let mut best = f32::NEG_INFINITY;
    for &(id, s) in lose_slice.iter() {
        if (s > best || (s == 0.0 && best == 0.0 && !s.is_sign_negative()))
            && winners.binary_search(&id).is_err()
        {
            best = s;
        }
    }
    (winners, best)
}

/// Temperature annealer for Soft-to-Hard WTA schedule.
#[derive(Clone, Copy, Debug)]
pub struct WtaAnnealer {
    pub t_start: f32,
    pub t_end: f32,
    pub max_epochs: usize,
}

impl WtaAnnealer {
    pub fn new(t_start: f32, t_end: f32, max_epochs: usize) -> Self {
        Self {
            t_start,
            t_end,
            max_epochs,
        }
    }

    /// Calculate temperature at epoch index `epoch` (0-indexed).
    pub fn temperature_at(&self, epoch: usize) -> f32 {
        if self.max_epochs <= 1 {
            return self.t_end;
        }
        let progress = (epoch as f32 / (self.max_epochs - 1) as f32).clamp(0.0, 1.0);
        if self.t_start <= 0.0 || self.t_end <= 0.0 {
            return self.t_end;
        }
        self.t_start * (self.t_end / self.t_start).powf(progress)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn k_wta_selects_top_k() {
        let scores = [(0, 1.0), (1, 5.0), (2, 3.0), (3, 4.0), (4, 0.5)];
        let winners = k_wta(&scores, 3);
        assert_eq!(winners.len(), 3);
        assert_eq!(winners, vec![1, 2, 3]);
    }

    #[test]
    fn k_wta_at_most_k() {
        let scores: Vec<_> = (0..20u32).map(|i| (i, i as f32)).collect();
        let winners = k_wta(&scores, 5);
        assert!(winners.len() <= 5);
        assert_eq!(winners.len(), 5);
        // Which cells win, not just how many. `k_wta` returns `min(k, finite)`
        // structurally, so the two length assertions above hold for any
        // selection at all -- including the k *lowest* scores. Scores here are
        // `i as f32`, so the winners are cells 15..19; the emission order is
        // ascending cell id, not descending score, because the final
        // `sort_unstable_by_key` above pins a deterministic order rather than a
        // ranking.
        assert_eq!(
            winners,
            [15, 16, 17, 18, 19],
            "k-WTA did not select the highest-scoring cells"
        );
    }

    #[test]
    fn k_wta_tie_breaks_by_cell_id() {
        let scores = [(3, 1.0), (1, 1.0), (2, 1.0)];
        let winners = k_wta(&scores, 2);
        assert_eq!(winners, vec![1, 2]);
    }

    #[test]
    fn soft_k_wta_is_seeded_and_bounded() {
        let scores = [(0, 1.0), (1, 5.0), (2, 3.0), (3, 4.0), (4, 0.5)];
        let a = soft_k_wta(&scores, 2, 1.0, 7);
        let b = soft_k_wta(&scores, 2, 1.0, 7);
        let c = soft_k_wta(&scores, 2, 1.0, 8);
        assert_eq!(a, b);
        assert!(a.len() <= 2);
        assert_ne!(a, c);
        let hardish = soft_k_wta(&scores, 2, 0.0, 1);
        assert_eq!(hardish, k_wta(&scores, 2));
    }

    #[test]
    fn soft_k_wta_gc3_same_seed_bit_identical_and_matches_in_place() {
        let scores: Vec<(CellId, f32)> = (0..256u32)
            .map(|i| (i, ((i.wrapping_mul(37) % 100) as f32) * 0.05 - 2.5))
            .collect();
        let mut scratch = vec![(999, f64::NAN), (888, f64::INFINITY)];

        for &temp in &[0.05f32, 0.5, 1.0, 4.0] {
            for seed in [0u64, 1, 42, 0xDEAD_BEEF_CAFE_BABE] {
                let w1 = soft_k_wta(&scores, 16, temp, seed);
                let w2 = soft_k_wta(&scores, 16, temp, seed);
                let w3 = soft_k_wta_in_place(&scores, 16, temp, seed, &mut scratch);
                assert_eq!(w1, w2, "GC3 violated for temp={temp} seed={seed}");
                assert_eq!(w1, w3, "in-place mismatch for temp={temp} seed={seed}");
                assert_eq!(w1.len(), 16);
                assert!(w1.windows(2).all(|p| p[0] < p[1]));
            }
        }
    }

    #[test]
    fn soft_k_wta_plackett_luce_distribution_parity() {
        // Reference sequential softmax-without-replacement Plackett-Luce sampler.
        fn reference_plackett_luce(
            scores: &[(CellId, f32)],
            k: usize,
            temperature: f32,
            seed: u64,
        ) -> Vec<CellId> {
            let mut pool: Vec<(CellId, f64)> = scores
                .iter()
                .filter(|(_, s)| s.is_finite())
                .map(|&(id, s)| (id, s as f64))
                .collect();
            let take = k.min(pool.len());
            let mut rng = Rng::new(seed ^ 0x1234_5678_9ABC_DEF0);
            let mut winners = Vec::with_capacity(take);
            for _ in 0..take {
                let max_s = pool
                    .iter()
                    .map(|(_, s)| *s)
                    .fold(f64::NEG_INFINITY, f64::max);
                let weights: Vec<f64> = pool
                    .iter()
                    .map(|(_, s)| ((s - max_s) / (temperature as f64)).exp())
                    .collect();
                let total: f64 = weights.iter().sum();
                let mut draw = rng.next_f64() * total;
                let mut picked = weights.len() - 1;
                for (i, &w) in weights.iter().enumerate() {
                    draw -= w;
                    if draw <= 0.0 {
                        picked = i;
                        break;
                    }
                }
                winners.push(pool[picked].0);
                pool.swap_remove(picked);
            }
            winners.sort_unstable();
            winners
        }

        let scores = [
            (0u32, 0.2f32),
            (1, 1.5),
            (2, 0.8),
            (3, 2.1),
            (4, -0.4),
            (5, 1.1),
        ];
        let k = 3usize;
        let temp = 1.0f32;
        let trials = 20_000usize;

        let mut gumbel_counts = [0usize; 6];
        let mut ref_counts = [0usize; 6];
        let mut scratch = Vec::with_capacity(scores.len());

        for t in 0..trials {
            let seed = 0xA000_0000 + t as u64;
            for id in soft_k_wta_in_place(&scores, k, temp, seed, &mut scratch) {
                gumbel_counts[id as usize] += 1;
            }
            for id in reference_plackett_luce(&scores, k, temp, seed) {
                ref_counts[id as usize] += 1;
            }
        }

        for i in 0..scores.len() {
            let p_gumbel = gumbel_counts[i] as f64 / trials as f64;
            let p_ref = ref_counts[i] as f64 / trials as f64;
            assert!(
                (p_gumbel - p_ref).abs() < 0.02,
                "Plackett-Luce marginal mismatch for cell {i}: gumbel={p_gumbel:.4}, ref={p_ref:.4}"
            );
        }
    }

    #[test]
    fn soft_k_wta_extreme_low_temperature_and_edge_cases() {
        let scores = [
            (0u32, 1.0f32),
            (1, 5.0),
            (2, 3.0),
            (3, 4.0),
            (4, 0.5),
            (5, f32::NAN),
            (6, f32::INFINITY),
            (7, f32::NEG_INFINITY),
        ];

        // At T = 1e-4, scalar exp((s - max_s) / T) underflows in f32, whereas
        // Gumbel-top-k in log-space stays finite and selects the top-k reliably.
        for seed in 0..32u64 {
            let winners = soft_k_wta(&scores, 2, 1e-4, seed);
            assert_eq!(
                winners,
                vec![1, 3],
                "unexpected winners at T=1e-4 seed={seed}"
            );
        }

        // Subnormal / non-positive / non-finite temperatures fall back cleanly.
        assert_eq!(soft_k_wta(&scores, 2, 0.0, 99), vec![1, 3]);
        assert_eq!(soft_k_wta(&scores, 2, -1.0, 99), vec![1, 3]);
        assert_eq!(soft_k_wta(&scores, 2, f32::NAN, 99), vec![1, 3]);
        assert_eq!(soft_k_wta(&scores, 2, f32::INFINITY, 99), vec![1, 3]);
        assert_eq!(soft_k_wta(&scores, 2, f32::from_bits(1), 99), vec![1, 3]);

        // Empty, k=0, all-non-finite, and k > N edge cases.
        assert!(soft_k_wta(&[], 2, 1.0, 1).is_empty());
        assert!(soft_k_wta(&scores, 0, 1.0, 1).is_empty());
        assert!(soft_k_wta(&[(0, f32::NAN), (1, f32::INFINITY)], 2, 1.0, 1).is_empty());
        assert_eq!(soft_k_wta(&scores, 10, 1.0, 1), vec![0, 1, 2, 3, 4]);
    }

    #[test]
    fn straight_through_k_wta_matches_hard_and_soft() {
        let scores = [(0, 1.0), (1, 5.0), (2, 3.0), (3, 4.0), (4, 0.5)];
        let (hard, soft) = k_wta_straight_through(&scores, 2, 1.0);
        assert_eq!(hard, vec![1, 3]);
        assert_eq!(soft.len(), 5);
        // max score is 5.0 at id 1, so its soft weight should be 1.0
        let w_1 = soft.iter().find(|&&(id, _)| id == 1).unwrap().1;
        assert!((w_1 - 1.0).abs() < 1e-6);
        let w_4 = soft.iter().find(|&&(id, _)| id == 4).unwrap().1;
        assert!(w_4 < 1.0 && w_4 > 0.0);
    }

    #[test]
    fn boundary_below_is_the_best_loser_not_the_kth_winner() {
        let scores = [(0, 1.0), (1, 5.0), (2, 3.0), (3, 4.0), (4, 0.5)];
        // Winners [1, 3] hold 5.0 and 4.0; the best loser is id 2 at 3.0. The
        // distinction is the whole point: the k-th *winner* is 4.0, and a rule
        // that measured distance from 4.0 would call the actual boundary cell a
        // full 1.0 away from the decision it lost by nothing.
        let boundary = boundary_below(&scores, &[1, 3]);
        assert_eq!(boundary.to_bits(), 3.0_f32.to_bits());
    }

    #[test]
    fn boundary_below_accepts_winners_that_are_not_the_top_k() {
        // `soft_k_wta` can return a low-scoring winner. The boundary must then
        // be the best cell *it* left behind, which is higher than any winner —
        // recomputing `k_wta` internally, as this function deliberately does
        // not, would silently answer for a different competition.
        let scores = [(0, 1.0), (1, 5.0), (2, 3.0), (3, 4.0), (4, 0.5)];
        let boundary = boundary_below(&scores, &[0, 4]);
        assert_eq!(boundary.to_bits(), 5.0_f32.to_bits());
    }

    #[test]
    fn boundary_below_reports_no_boundary_when_nothing_lost() {
        let scores = [(0, 1.0), (1, 5.0)];
        assert_eq!(boundary_below(&scores, &[0, 1]), f32::NEG_INFINITY);
        // Non-finite scores never won and must not be reported as the boundary:
        // they were filtered out of the competition, not beaten by it.
        let with_nan = [(0, 1.0), (1, f32::NAN)];
        assert_eq!(boundary_below(&with_nan, &[0]), f32::NEG_INFINITY);
    }

    #[test]
    fn k_wta_with_margin_finds_boundary() {
        let scores = [(0, 1.0), (1, 5.0), (2, 3.0), (3, 4.0), (4, 0.5)];
        // k=2: winners are [1, 3] (scores 5, 4). The next highest is id 2 (score 3).
        let (winners, v_b) = k_wta_with_margin(&scores, 2);
        assert_eq!(winners, vec![1, 3]);
        assert!((v_b - 3.0).abs() < 1e-6);

        // k >= len: boundary is -inf
        let (_, v_inf) = k_wta_with_margin(&scores, 5);
        assert_eq!(v_inf, f32::NEG_INFINITY);
    }

    #[test]
    fn wta_margin_and_boundary_match_naive_across_edge_cases() {
        let naive_boundary = |scores: &[(CellId, f32)], winners: &[CellId]| -> f32 {
            scores
                .iter()
                .filter(|(id, s)| s.is_finite() && !winners.contains(id))
                .map(|(_, s)| *s)
                .fold(f32::NEG_INFINITY, f32::max)
        };

        let cases: &[&[(CellId, f32)]] = &[
            &[],
            &[(0, f32::NAN), (1, f32::INFINITY), (2, f32::NEG_INFINITY)],
            &[(0, -0.0), (1, 0.0), (2, 1.0)],
            &[(0, 0.0), (1, -0.0), (2, 1.0)],
            // Duplicate CellIds and ties.
            &[(0, 5.0), (0, 3.5), (1, 2.0), (2, 2.0), (3, -1.0)],
            &[(4, 1.0), (1, 5.0), (2, 3.0), (1, 4.5), (3, f32::NAN)],
        ];

        let mut soft_entries_checked = 0usize;
        for scores in cases {
            for k in 0..=scores.len() + 1 {
                let expected_w = k_wta(scores, k);
                let mut scratch = scores.to_vec();
                assert_eq!(
                    k_wta_in_place(&mut scratch, k),
                    expected_w,
                    "k_wta_in_place mismatch for k={k}"
                );
                let expected_b = naive_boundary(scores, &expected_w);
                let (got_w, got_b) = k_wta_with_margin(scores, k);
                assert_eq!(got_w, expected_w, "winners mismatch for k={k}");
                assert_eq!(
                    got_b.to_bits(),
                    expected_b.to_bits(),
                    "boundary bits mismatch for k={k}: got={got_b:?} expected={expected_b:?}"
                );

                // Also verify unsorted custom winner lists in `boundary_below`.
                let mut rev_w = expected_w.clone();
                rev_w.reverse();
                assert_eq!(
                    boundary_below(scores, &rev_w).to_bits(),
                    naive_boundary(scores, &rev_w).to_bits()
                );

                // Verify zero/degenerate temperature straight-through matches `.contains()`.
                let (st_w, st_soft) = k_wta_straight_through(scores, k, 0.0);
                assert_eq!(st_w, expected_w);
                assert_eq!(st_soft.len(), scores.len());
                for i in 0..scores.len() {
                    let id = scores[i].0;
                    let (sid, sw) = st_soft[i];
                    assert_eq!(id, sid);
                    let exp_sw = if expected_w.contains(&id) {
                        1.0f32
                    } else {
                        0.0f32
                    };
                    assert_eq!(sw.to_bits(), exp_sw.to_bits());
                    soft_entries_checked += 1;
                }
            }
        }
        assert!(soft_entries_checked > 0);
    }
}
