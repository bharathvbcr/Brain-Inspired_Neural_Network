//! Shared filtered-input e-prop eligibility kernel for rate-readout baselines.
//!
//! **GC1-exempt** (this is a `*_baseline.rs` file). Do not call from production
//! learning paths. Production code must use the online three-factor rule in
//! `three_factor` and event-driven STDP in `eligibility`.
//!
//! **MUST NEVER BE THE PRODUCTION LEARNER.**
//!
//! ## Filtered-input e-prop math
//!
//! For a leaky integrate-and-fire hidden layer with membrane leak `alpha` and
//! rate readout `r_i = sum_{t=0}^{T-1} s_i[t]`, the local e-prop eligibility
//! (Bellec et al., 2020) filters the **presynaptic** input through the membrane
//! leak and accumulates the inner product over time without decaying the sum:
//!
//! ```text
//! x_bar[j][t] = alpha * x_bar[j][t - 1] + x[t, j]
//! E_in[i, j] += surr[t, i] * x_bar[j][t]            for t = 0..T
//! ```
//!
//! For recurrent connections driven by previous-step hidden spikes `s[t - 1, k]`:
//!
//! ```text
//! s_bar[k][0] = 0
//! s_bar[k][t] = alpha * s_bar[k][t - 1] + s[t - 1, k]   for t >= 1
//! E_rec[i, k] += surr[t, i] * s_bar[k][t]               for t = 0..T
//! ```
//!
//! Both [`accumulate_input_eligibility`] and [`accumulate_recurrent_eligibility`]
//! provide a sparse fast path that is IEEE-754 bit-identical to the dense
//! reference path for clean non-negative finite inputs and falls back to the
//! dense reference otherwise.

#![allow(clippy::needless_range_loop)]

#[inline]
fn is_clean_non_negative_finite(alpha: f32, pre: &[f32], surr_log: &[f32]) -> bool {
    alpha.is_finite()
        && !alpha.is_sign_negative()
        && pre.iter().all(|v| v.is_finite() && !v.is_sign_negative())
        && surr_log
            .iter()
            .all(|v| v.is_finite() && !v.is_sign_negative())
}

/// Dense reference path for filtered-input e-prop eligibility.
///
/// Computes:
/// ```text
/// x_bar[j][t] = alpha * x_bar[j][t - 1] + frames[t * n_in + j]
/// E_in[i * n_in + j] += surr_log[t * hidden + i] * x_bar[j][t]
/// ```
/// over `t = 0..t_len`.
pub fn accumulate_input_eligibility_dense(
    frames: &[f32],
    surr_log: &[f32],
    t_len: usize,
    n_in: usize,
    hidden: usize,
    alpha: f32,
) -> Vec<f32> {
    assert!(
        frames.len() >= t_len * n_in,
        "frames slice too short: {} < {}",
        frames.len(),
        t_len * n_in
    );
    assert!(
        surr_log.len() >= t_len * hidden,
        "surr_log slice too short: {} < {}",
        surr_log.len(),
        t_len * hidden
    );
    let mut e_in = vec![0.0f32; hidden * n_in];
    if t_len == 0 || n_in == 0 || hidden == 0 {
        return e_in;
    }
    let mut x_bar = vec![0.0f32; n_in];
    for t in 0..t_len {
        let frame = &frames[t * n_in..(t + 1) * n_in];
        for j in 0..n_in {
            x_bar[j] = alpha * x_bar[j] + frame[j];
        }
        let st = &surr_log[t * hidden..(t + 1) * hidden];
        for i in 0..hidden {
            let sg = st[i];
            let row = &mut e_in[i * n_in..(i + 1) * n_in];
            for j in 0..n_in {
                row[j] += sg * x_bar[j];
            }
        }
    }
    e_in
}

/// Filtered-input e-prop eligibility with sparse-input fast path.
///
/// Bit-identical to [`accumulate_input_eligibility_dense`] on all inputs:
/// uses the sparse fast path when `alpha`, `frames`, and `surr_log` are finite
/// and non-negative, and falls back to the dense reference otherwise.
pub fn accumulate_input_eligibility(
    frames: &[f32],
    surr_log: &[f32],
    t_len: usize,
    n_in: usize,
    hidden: usize,
    alpha: f32,
) -> Vec<f32> {
    assert!(
        frames.len() >= t_len * n_in,
        "frames slice too short: {} < {}",
        frames.len(),
        t_len * n_in
    );
    assert!(
        surr_log.len() >= t_len * hidden,
        "surr_log slice too short: {} < {}",
        surr_log.len(),
        t_len * hidden
    );
    if t_len == 0 || n_in == 0 || hidden == 0 {
        return vec![0.0f32; hidden * n_in];
    }
    let frame_slice = &frames[..t_len * n_in];
    let surr_slice = &surr_log[..t_len * hidden];
    if !is_clean_non_negative_finite(alpha, frame_slice, surr_slice) {
        return accumulate_input_eligibility_dense(
            frame_slice,
            surr_slice,
            t_len,
            n_in,
            hidden,
            alpha,
        );
    }

    // Single row-major pass to find first active timestep per channel.
    let mut first_active = vec![usize::MAX; n_in];
    for t in 0..t_len {
        let frame = &frame_slice[t * n_in..(t + 1) * n_in];
        for j in 0..n_in {
            if frame[j] != 0.0 && first_active[j] == usize::MAX {
                first_active[j] = t;
            }
        }
    }
    let active_cols: Vec<usize> = (0..n_in)
        .filter(|&j| first_active[j] != usize::MAX)
        .collect();
    if active_cols.is_empty() {
        return vec![0.0f32; hidden * n_in];
    }

    // Build contiguous filtered presynaptic traces for active columns only,
    // preserving exact per-step `x_bar = alpha * x_bar + frame[j]` arithmetic.
    let n_act = active_cols.len();
    let mut x_bar_cols = vec![0.0f32; n_act * t_len];
    for (ci, &j) in active_cols.iter().enumerate() {
        let t0 = first_active[j];
        let col = &mut x_bar_cols[ci * t_len..(ci + 1) * t_len];
        let mut x_bar = 0.0f32;
        for t in t0..t_len {
            let f = frame_slice[t * n_in + j];
            x_bar = if f == 0.0 {
                alpha * x_bar
            } else {
                alpha * x_bar + f
            };
            col[t] = x_bar;
        }
    }

    // 4-way column-blocked accumulation over contiguous `surr_slice[t * hidden..]`.
    let mut e_in = vec![0.0f32; hidden * n_in];
    let mut acc0 = vec![0.0f32; hidden];
    let mut acc1 = vec![0.0f32; hidden];
    let mut acc2 = vec![0.0f32; hidden];
    let mut acc3 = vec![0.0f32; hidden];
    let mut ci = 0usize;
    while ci + 4 <= n_act {
        let j0 = active_cols[ci];
        let j1 = active_cols[ci + 1];
        let j2 = active_cols[ci + 2];
        let j3 = active_cols[ci + 3];
        let t_start = first_active[j0]
            .min(first_active[j1])
            .min(first_active[j2])
            .min(first_active[j3]);
        let xb0 = &x_bar_cols[ci * t_len..(ci + 1) * t_len];
        let xb1 = &x_bar_cols[(ci + 1) * t_len..(ci + 2) * t_len];
        let xb2 = &x_bar_cols[(ci + 2) * t_len..(ci + 3) * t_len];
        let xb3 = &x_bar_cols[(ci + 3) * t_len..(ci + 4) * t_len];
        acc0.fill(0.0);
        acc1.fill(0.0);
        acc2.fill(0.0);
        acc3.fill(0.0);
        for t in t_start..t_len {
            let x0 = xb0[t];
            let x1 = xb1[t];
            let x2 = xb2[t];
            let x3 = xb3[t];
            let st = &surr_slice[t * hidden..(t + 1) * hidden];
            for i in 0..hidden {
                let sg = st[i];
                acc0[i] += sg * x0;
                acc1[i] += sg * x1;
                acc2[i] += sg * x2;
                acc3[i] += sg * x3;
            }
        }
        for i in 0..hidden {
            let row = i * n_in;
            e_in[row + j0] = acc0[i];
            e_in[row + j1] = acc1[i];
            e_in[row + j2] = acc2[i];
            e_in[row + j3] = acc3[i];
        }
        ci += 4;
    }
    while ci < n_act {
        let j = active_cols[ci];
        let t0 = first_active[j];
        let xb = &x_bar_cols[ci * t_len..(ci + 1) * t_len];
        acc0.fill(0.0);
        for t in t0..t_len {
            let x = xb[t];
            if x != 0.0 {
                let st = &surr_slice[t * hidden..(t + 1) * hidden];
                for (a, &sg) in acc0.iter_mut().zip(st) {
                    *a += sg * x;
                }
            }
        }
        for (i, &a) in acc0.iter().enumerate() {
            e_in[i * n_in + j] = a;
        }
        ci += 1;
    }
    e_in
}

/// Dense reference path for filtered-spike recurrent e-prop eligibility.
///
/// Computes:
/// ```text
/// s_bar[k][0] = 0
/// s_bar[k][t] = alpha * s_bar[k][t - 1] + spikes[(t - 1) * hidden + k]  (t >= 1)
/// E_rec[i * hidden + k] += surr_log[t * hidden + i] * s_bar[k][t]       (t = 0..t_len)
/// ```
pub fn accumulate_recurrent_eligibility_dense(
    spikes: &[f32],
    surr_log: &[f32],
    t_len: usize,
    hidden: usize,
    alpha: f32,
) -> Vec<f32> {
    assert!(
        spikes.len() >= t_len * hidden,
        "spikes slice too short: {} < {}",
        spikes.len(),
        t_len * hidden
    );
    assert!(
        surr_log.len() >= t_len * hidden,
        "surr_log slice too short: {} < {}",
        surr_log.len(),
        t_len * hidden
    );
    let mut e_rec = vec![0.0f32; hidden * hidden];
    if t_len == 0 || hidden == 0 {
        return e_rec;
    }
    let mut s_bar = vec![0.0f32; hidden];
    for t in 0..t_len {
        if t > 0 {
            let prev_s = &spikes[(t - 1) * hidden..t * hidden];
            for k in 0..hidden {
                s_bar[k] = alpha * s_bar[k] + prev_s[k];
            }
        }
        let st = &surr_log[t * hidden..(t + 1) * hidden];
        for i in 0..hidden {
            let sg = st[i];
            let row = &mut e_rec[i * hidden..(i + 1) * hidden];
            for k in 0..hidden {
                row[k] += sg * s_bar[k];
            }
        }
    }
    e_rec
}

/// Filtered-spike recurrent e-prop eligibility with sparse-spike fast path.
///
/// Bit-identical to [`accumulate_recurrent_eligibility_dense`] on all inputs.
pub fn accumulate_recurrent_eligibility(
    spikes: &[f32],
    surr_log: &[f32],
    t_len: usize,
    hidden: usize,
    alpha: f32,
) -> Vec<f32> {
    assert!(
        spikes.len() >= t_len * hidden,
        "spikes slice too short: {} < {}",
        spikes.len(),
        t_len * hidden
    );
    assert!(
        surr_log.len() >= t_len * hidden,
        "surr_log slice too short: {} < {}",
        surr_log.len(),
        t_len * hidden
    );
    if t_len == 0 || hidden == 0 {
        return vec![0.0f32; hidden * hidden];
    }
    let spike_slice = &spikes[..t_len * hidden];
    let surr_slice = &surr_log[..t_len * hidden];
    let used_spikes = &spike_slice[..t_len.saturating_sub(1) * hidden];
    if !is_clean_non_negative_finite(alpha, used_spikes, surr_slice) {
        return accumulate_recurrent_eligibility_dense(
            spike_slice,
            surr_slice,
            t_len,
            hidden,
            alpha,
        );
    }

    let mut e_rec = vec![0.0f32; hidden * hidden];
    if t_len <= 1 {
        return e_rec;
    }
    let mut acc = vec![0.0f32; hidden];
    for k in 0..hidden {
        let mut first_spike = None;
        for u in 0..(t_len - 1) {
            if spike_slice[u * hidden + k] != 0.0 {
                first_spike = Some(u);
                break;
            }
        }
        let Some(u0) = first_spike else {
            continue;
        };
        acc.fill(0.0);
        let mut s_bar = 0.0f32;
        for t in (u0 + 1)..t_len {
            let f = spike_slice[(t - 1) * hidden + k];
            s_bar = if f == 0.0 {
                alpha * s_bar
            } else {
                alpha * s_bar + f
            };
            if s_bar != 0.0 {
                let st = &surr_slice[t * hidden..(t + 1) * hidden];
                for (a, &sg) in acc.iter_mut().zip(st) {
                    *a += sg * s_bar;
                }
            }
        }
        for (i, &a) in acc.iter().enumerate() {
            e_rec[i * hidden + k] = a;
        }
    }
    e_rec
}

#[cfg(test)]
mod tests {
    use super::*;
    use binn_core::Rng;
    use binn_engine::DEFAULT_TAU_M;

    #[test]
    fn header_forbids_production_use() {
        let src = include_str!("rate_eligibility_baseline.rs");
        assert!(src.contains("MUST NEVER BE THE PRODUCTION LEARNER"));
        assert!(src.contains("GC1-exempt") || src.contains("GC1 exempt"));
    }

    #[test]
    fn gc3_sparse_dense_and_same_seed_bit_identical() {
        let alpha = (-1.0f32 / DEFAULT_TAU_M).exp();
        let (t_len, n_in, hidden) = (32usize, 40usize, 24usize);
        let mut rng = Rng::new(0xE940_0000_0001);

        // Case 1: clean sparse frames
        let mut frames = vec![0.0f32; t_len * n_in];
        for t in 0..t_len {
            for _ in 0..3 {
                let j = rng.gen_index(n_in);
                frames[t * n_in + j] = 1.0 + rng.next_f32();
            }
        }
        let surr_log: Vec<f32> = (0..t_len * hidden).map(|_| rng.next_f32() * 0.5).collect();

        // Case 2: all-zero frames
        let zeros = vec![0.0f32; t_len * n_in];

        // Case 3: signed zero & negative values (must fall back cleanly and match dense)
        let mut signed = frames.clone();
        signed[0] = -0.0;
        signed[7] = -1.5;

        // Case 4: NaN value (must fall back cleanly and match dense)
        let mut with_nan = frames.clone();
        with_nan[13] = f32::NAN;

        for (name, case) in [
            ("sparse", &frames),
            ("zeros", &zeros),
            ("signed", &signed),
            ("nan", &with_nan),
        ] {
            let dense =
                accumulate_input_eligibility_dense(case, &surr_log, t_len, n_in, hidden, alpha);
            let fast_a = accumulate_input_eligibility(case, &surr_log, t_len, n_in, hidden, alpha);
            let fast_b = accumulate_input_eligibility(case, &surr_log, t_len, n_in, hidden, alpha);
            assert_eq!(
                fast_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                dense.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "input sparse vs dense bit mismatch on case {name}"
            );
            assert_eq!(
                fast_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                fast_b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "input determinism bit mismatch on case {name}"
            );
        }

        // Recurrent eligibility: sparse vs dense & edge cases
        let mut spikes = vec![0.0f32; t_len * hidden];
        for t in 0..t_len {
            for _ in 0..3 {
                let k = rng.gen_index(hidden);
                spikes[t * hidden + k] = 1.0;
            }
        }
        let mut signed_spikes = spikes.clone();
        signed_spikes[0] = -0.0;
        signed_spikes[hidden + 2] = -1.0;

        for (name, case) in [("sparse_rec", &spikes), ("signed_rec", &signed_spikes)] {
            let dense =
                accumulate_recurrent_eligibility_dense(case, &surr_log, t_len, hidden, alpha);
            let fast = accumulate_recurrent_eligibility(case, &surr_log, t_len, hidden, alpha);
            assert_eq!(
                fast.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                dense.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "recurrent sparse vs dense bit mismatch on case {name}"
            );
        }
    }

    #[test]
    fn single_impulse_at_t0_matches_analytic_geometric_sum() {
        let alpha = (-1.0f32 / DEFAULT_TAU_M).exp();
        for &t_len in &[16usize, 100usize] {
            let (n_in, hidden) = (4usize, 3usize);
            let mut frames = vec![0.0f32; t_len * n_in];
            frames[1] = 1.0; // single impulse at t=0 on channel 1
            let surr_log: Vec<f32> = (0..t_len * hidden)
                .map(|idx| 0.1 + 0.01 * ((idx % 7) as f32))
                .collect();

            let e_in = accumulate_input_eligibility(&frames, &surr_log, t_len, n_in, hidden, alpha);
            for i in 0..hidden {
                let mut expected = 0.0f32;
                let mut pow = 1.0f32;
                for t in 0..t_len {
                    expected += surr_log[t * hidden + i] * pow;
                    pow *= alpha;
                }
                let got = e_in[i * n_in + 1];
                let rel = (got - expected).abs() / expected.abs().max(1e-12);
                assert!(
                    rel < 1e-5,
                    "T={t_len} hidden={i}: got={got}, expected={expected}, rel={rel}"
                );
                // Inactive channels remain exact zero.
                assert_eq!(e_in[i * n_in].to_bits(), 0.0f32.to_bits());
            }
        }
    }
}
