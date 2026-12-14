//! Segregated Temporal Probe (STP) suite (arXiv:2502.09449v1).
//!
//! Provides three deterministic shortcut-audit transforms for
//! [`crate::temporal_suite::TemporalSuiteExample`] splits:
//!
//! - **STBP** (Shuffled Time-Bin Probe): deterministically permutes timesteps
//!   of each trial to verify temporal-order sensitivity.
//! - **SDBP** (Single-Frame / Short-Duration Bin Probe): isolates a single
//!   frame or narrow sub-window to verify that no local frame solves the task.
//! - **NoTD** (No Temporal Dynamics): collapses each trial into per-channel
//!   mean rates (`timesteps = 1`) for direct evaluation with
//!   `InputRateClassifier`.
//!
//! All randomness uses [`binn_core::Rng`] (ChaCha12) for GC2/GC3 compliance.

use binn_core::Rng;

use crate::temporal_suite::TemporalSuiteExample;

/// STBP: generate deterministic time-permuted copies of `examples`.
///
/// Preserves `(timesteps, n_in, label)` and exact per-channel event totals
/// while destroying temporal ordering via Fisher-Yates permutation.
pub fn stbp_transform(examples: &[TemporalSuiteExample], seed: u64) -> Vec<TemporalSuiteExample> {
    let mut rng = Rng::new(seed ^ 0x57B9_0149_0000_0001);
    let mut out = Vec::with_capacity(examples.len());

    for ex in examples {
        let t_len = ex.timesteps;
        let n_in = ex.n_in;
        let mut perm: Vec<usize> = (0..t_len).collect();
        for i in (1..t_len).rev() {
            let j = rng.gen_index(i + 1);
            perm.swap(i, j);
        }
        let mut frames = vec![0.0f32; t_len * n_in];
        for (dst_t, &src_t) in perm.iter().enumerate() {
            let dst = dst_t * n_in;
            let src = src_t * n_in;
            frames[dst..dst + n_in].copy_from_slice(&ex.frames[src..src + n_in]);
        }
        out.push(TemporalSuiteExample {
            frames,
            timesteps: t_len,
            n_in,
            label: ex.label,
        });
    }
    out
}

/// SDBP (single frame): slice one isolated timestep `frame_index` from every
/// example, producing `timesteps = 1` with `n_in` preserved.
///
/// # Panics
///
/// Panics if `frame_index >= ex.timesteps` for any example.
pub fn sdbp_single_frame(
    examples: &[TemporalSuiteExample],
    frame_index: usize,
) -> Vec<TemporalSuiteExample> {
    sdbp_sub_window(examples, frame_index, 1)
}

/// SDBP (narrow sub-window): slice `[start .. start + window_len)` from every
/// example, preserving `n_in` and `label`.
///
/// # Panics
///
/// Panics if `window_len == 0` or `start + window_len > ex.timesteps`.
pub fn sdbp_sub_window(
    examples: &[TemporalSuiteExample],
    start: usize,
    window_len: usize,
) -> Vec<TemporalSuiteExample> {
    assert!(window_len > 0, "SDBP window_len must be >= 1");
    let mut out = Vec::with_capacity(examples.len());
    for ex in examples {
        assert!(
            start + window_len <= ex.timesteps,
            "SDBP window [{start}..{}) out of bounds for timesteps={}",
            start + window_len,
            ex.timesteps
        );
        let byte_start = start * ex.n_in;
        let byte_end = (start + window_len) * ex.n_in;
        out.push(TemporalSuiteExample {
            frames: ex.frames[byte_start..byte_end].to_vec(),
            timesteps: window_len,
            n_in: ex.n_in,
            label: ex.label,
        });
    }
    out
}

/// SDBP (deterministic random narrow sub-window): choose one deterministic
/// sub-window of length `window_len` per example using `binn_core::Rng`.
///
/// # Panics
///
/// Panics if `window_len == 0` or `window_len > ex.timesteps`.
pub fn sdbp_random_window(
    examples: &[TemporalSuiteExample],
    window_len: usize,
    seed: u64,
) -> Vec<TemporalSuiteExample> {
    assert!(window_len > 0, "SDBP window_len must be >= 1");
    let mut rng = Rng::new(seed ^ 0x5DB9_0149_0000_0001);
    let mut out = Vec::with_capacity(examples.len());
    for ex in examples {
        assert!(
            window_len <= ex.timesteps,
            "SDBP window_len={window_len} exceeds timesteps={}",
            ex.timesteps
        );
        let max_start = ex.timesteps - window_len + 1;
        let start = rng.gen_index(max_start);
        let offset = start * ex.n_in;
        let end = (start + window_len) * ex.n_in;
        out.push(TemporalSuiteExample {
            frames: ex.frames[offset..end].to_vec(),
            timesteps: window_len,
            n_in: ex.n_in,
            label: ex.label,
        });
    }
    out
}

/// NoTD: collapse each trial into a single frame (`timesteps = 1`) holding
/// per-channel mean rates (`sum_t x[t, c] / T`), preserving `n_in` and `label`.
pub fn notd_transform(examples: &[TemporalSuiteExample]) -> Vec<TemporalSuiteExample> {
    examples
        .iter()
        .map(|ex| TemporalSuiteExample {
            frames: notd_rate_features(ex),
            timesteps: 1,
            n_in: ex.n_in,
            label: ex.label,
        })
        .collect()
}

/// Per-channel mean rates for one [`TemporalSuiteExample`].
pub fn notd_rate_features(example: &TemporalSuiteExample) -> Vec<f32> {
    example.rate_features()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::temporal_suite::{DmsConfig, TemporalSuiteSplit, TemporalTaskConfig};

    fn sample_split() -> TemporalSuiteSplit {
        let cfg = TemporalTaskConfig::Dms(DmsConfig::new(8, 2, 12, 0.25, 4));
        TemporalSuiteSplit::generate(cfg, 16, 16, 0xABCD_0149).unwrap()
    }

    #[test]
    fn stbp_preserves_shape_totals_and_is_deterministic() {
        let split = sample_split();
        let a = stbp_transform(&split.train, 42);
        let b = stbp_transform(&split.train, 42);
        let c = stbp_transform(&split.train, 43);

        assert_eq!(a, b);
        assert_ne!(a, c);
        assert_eq!(a.len(), split.train.len());

        for (orig, perm) in split.train.iter().zip(&a) {
            assert_eq!(perm.timesteps, orig.timesteps);
            assert_eq!(perm.n_in, orig.n_in);
            assert_eq!(perm.label, orig.label);
            assert_eq!(perm.channel_totals(), orig.channel_totals());
        }
    }

    #[test]
    fn sdbp_slices_single_frames_and_sub_windows_deterministically() {
        let split = sample_split();
        let single = sdbp_single_frame(&split.test, 0);
        assert_eq!(single.len(), split.test.len());
        for (orig, sliced) in split.test.iter().zip(&single) {
            assert_eq!(sliced.timesteps, 1);
            assert_eq!(sliced.n_in, orig.n_in);
            assert_eq!(sliced.label, orig.label);
            assert_eq!(sliced.frames, orig.frames[0..orig.n_in]);
        }

        let win = sdbp_sub_window(&split.test, 2, 3);
        for (orig, sliced) in split.test.iter().zip(&win) {
            assert_eq!(sliced.timesteps, 3);
            assert_eq!(sliced.n_in, orig.n_in);
            assert_eq!(sliced.frames, orig.frames[2 * orig.n_in..5 * orig.n_in]);
        }

        let r1 = sdbp_random_window(&split.test, 2, 99);
        let r2 = sdbp_random_window(&split.test, 2, 99);
        let r3 = sdbp_random_window(&split.test, 2, 100);
        assert_eq!(r1, r2);
        assert_ne!(r1, r3);
        for sliced in &r1 {
            assert_eq!(sliced.timesteps, 2);
            assert_eq!(sliced.n_in, split.n_in);
        }
    }

    #[test]
    fn notd_collapses_trials_into_per_channel_mean_rates() {
        let split = sample_split();
        let collapsed = notd_transform(&split.train);
        assert_eq!(collapsed.len(), split.train.len());
        for (orig, c) in split.train.iter().zip(&collapsed) {
            assert_eq!(c.timesteps, 1);
            assert_eq!(c.n_in, orig.n_in);
            assert_eq!(c.label, orig.label);
            assert_eq!(c.frames, orig.rate_features());
        }
    }
}
