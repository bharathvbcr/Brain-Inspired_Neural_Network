//! Event-level Segregated Temporal Probe (STP) validator per arXiv:2502.09449v1.
//!
//! Implements three event-level temporal shortcut probes on native `SpikeEvent`
//! streams:
//! - **STBP** (Shuffled Time-Bin Probe): permutes spike timestamps across
//!   disjoint time bins of width `bin_ms`, destroying temporal order while
//!   preserving per-channel spike counts.
//! - **SDBP** (Single-Duration / Isolated Window Probe): extracts spikes from
//!   a single isolated time window `[start_ms, end_ms)` and checks whether any
//!   single window leaks class identity.
//! - **NoTD** (No Temporal Dimension): collapses all spike timestamps to `t = 0`
//!   (total per-channel spike counts), testing whether a rate-only readout can
//!   exceed chance.
//!
//! Pure Rust + [`binn_core::Rng`] (GC2/GC3 compliant).

use binn_core::Rng;

use crate::encoder::SpikeEvent;
use crate::temporal_stream::{canonical_sort_events, TemporalSpikeTrial, TemporalStreamSplit};

/// Default STP shortcut tolerance around chance (preregistered protocol v149).
pub const DEFAULT_STP_TOLERANCE: f32 = 0.03;

/// Permute spike timestamps across bins of width `bin_ms` (STBP).
///
/// Every spike in bin `b` with intra-bin offset `off = t % bin_ms` is mapped to
/// `perm[b] * bin_ms + off` (clamped to `duration_ms - 1`). Per-channel spike
/// counts are preserved bit-identically while temporal order is destroyed.
pub fn stbp_permute_trial(
    trial: &TemporalSpikeTrial,
    bin_ms: u64,
    seed: u64,
) -> TemporalSpikeTrial {
    assert!(bin_ms > 0, "STBP bin_ms must be > 0");
    let n_bins = trial.duration_ms.div_ceil(bin_ms) as usize;
    let perm = random_permutation(n_bins, seed);
    let events: Vec<SpikeEvent> = trial
        .events
        .iter()
        .map(|ev| {
            let bin = ((ev.t / bin_ms) as usize).min(n_bins - 1);
            let offset = ev.t % bin_ms;
            let new_t = (perm[bin] as u64 * bin_ms + offset).min(trial.duration_ms - 1);
            SpikeEvent {
                t: new_t,
                cell: ev.cell,
            }
        })
        .collect();
    TemporalSpikeTrial::new(events, trial.label, trial.duration_ms, trial.n_channels)
}

/// Apply STBP across a slice of trials using a shared permutation per quartet
/// (preserving paired nuisance structure) or per trial.
pub fn stbp_permute_trials(
    trials: &[TemporalSpikeTrial],
    bin_ms: u64,
    seed: u64,
) -> Vec<TemporalSpikeTrial> {
    assert!(bin_ms > 0, "STBP bin_ms must be > 0");
    let mut out = Vec::with_capacity(trials.len());
    for (idx, tr) in trials.iter().enumerate() {
        let group_seed = seed ^ ((idx / 4) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        out.push(stbp_permute_trial(tr, bin_ms, group_seed));
    }
    out
}

/// Extract only spikes within `[start_ms, end_ms)` and shift timestamps to 0-origin (SDBP).
pub fn sdbp_extract_window(
    trial: &TemporalSpikeTrial,
    start_ms: u64,
    end_ms: u64,
) -> TemporalSpikeTrial {
    assert!(
        start_ms < end_ms,
        "SDBP window requires start_ms < end_ms ({start_ms}..{end_ms})"
    );
    let win_len = end_ms - start_ms;
    let events: Vec<SpikeEvent> = trial
        .events
        .iter()
        .filter(|ev| ev.t >= start_ms && ev.t < end_ms)
        .map(|ev| SpikeEvent {
            t: ev.t - start_ms,
            cell: ev.cell,
        })
        .collect();
    TemporalSpikeTrial::new(events, trial.label, win_len, trial.n_channels)
}

/// Collapse all timestamps to `t = 0` while preserving exact per-channel spike counts (NoTD).
pub fn notd_collapse_trial(trial: &TemporalSpikeTrial) -> TemporalSpikeTrial {
    let mut events: Vec<SpikeEvent> = trial
        .events
        .iter()
        .map(|ev| SpikeEvent {
            t: 0,
            cell: ev.cell,
        })
        .collect();
    canonical_sort_events(&mut events);
    TemporalSpikeTrial::new(events, trial.label, 1, trial.n_channels)
}

/// Extract normalized per-channel total spike-count feature vector for NoTD readout.
pub fn notd_features(trial: &TemporalSpikeTrial) -> Vec<f32> {
    let mut feats = vec![0.0f32; trial.n_channels];
    let norm = (trial.duration_ms as f32 / 1000.0).max(1e-3);
    for ev in &trial.events {
        feats[ev.cell as usize] += 1.0 / norm;
    }
    feats
}

/// Extract binned spike-count features `[n_bins * n_channels]` for linear probe evaluation.
fn binned_features(trial: &TemporalSpikeTrial, n_bins: usize) -> Vec<f32> {
    let bins = n_bins.max(1);
    let mut feats = vec![0.0f32; bins * trial.n_channels];
    let bin_w = trial.duration_ms.div_ceil(bins as u64).max(1);
    for ev in &trial.events {
        let b = ((ev.t / bin_w) as usize).min(bins - 1);
        feats[b * trial.n_channels + ev.cell as usize] += 1.0;
    }
    feats
}

/// Summary of event-level STP shortcut validation on a [`TemporalStreamSplit`].
#[derive(Clone, Debug, PartialEq)]
pub struct StpValidationReport {
    pub chance: f32,
    pub tolerance: f32,
    pub stbp_accuracy: f32,
    pub sdbp_window_accuracies: Vec<f32>,
    pub sdbp_max_accuracy: f32,
    pub notd_accuracy: f32,
    pub stbp_passed: bool,
    pub sdbp_passed: bool,
    pub notd_passed: bool,
    pub all_passed: bool,
}

/// Run STBP, SDBP (over `n_windows` disjoint windows), and NoTD shortcut probes.
pub fn validate_temporal_stream_stp(
    split: &TemporalStreamSplit,
    bin_ms: u64,
    n_windows: usize,
    tolerance: f32,
    seed: u64,
) -> StpValidationReport {
    assert!(n_windows >= 2, "SDBP requires at least 2 windows");
    let chance = 1.0 / split.n_classes as f32;

    // 1. NoTD: rate-only linear probe on collapsed total spike counts.
    let notd_train_x: Vec<Vec<f32>> = split
        .train
        .iter()
        .map(|tr| notd_features(&notd_collapse_trial(tr)))
        .collect();
    let notd_test_x: Vec<Vec<f32>> = split
        .test
        .iter()
        .map(|tr| notd_features(&notd_collapse_trial(tr)))
        .collect();
    let train_y: Vec<u32> = split.train.iter().map(|t| t.label).collect();
    let test_y: Vec<u32> = split.test.iter().map(|t| t.label).collect();
    let notd_accuracy =
        fit_eval_logistic_probe(&notd_train_x, &train_y, &notd_test_x, &test_y, seed ^ 0x11);

    // 2. STBP: bin-level timestamp permutation evaluated with binned linear probe.
    // Average across 9 independent deterministic bin permutations to keep Monte Carlo
    // variance well below the ±0.03 gate while still flagging any temporal-order-free shortcut.
    let probe_bins = (split.duration_ms.div_ceil(bin_ms) as usize).clamp(2, 16);
    let n_stbp_draws = 9usize;
    let mut stbp_sum = 0.0f32;
    for draw in 0..n_stbp_draws {
        let draw_salt = (draw as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let stbp_train = stbp_permute_trials(&split.train, bin_ms, seed ^ 0x22 ^ draw_salt);
        let stbp_test = stbp_permute_trials(&split.test, bin_ms, seed ^ 0x33 ^ draw_salt);
        let stbp_train_x: Vec<Vec<f32>> = stbp_train
            .iter()
            .map(|tr| binned_features(tr, probe_bins))
            .collect();
        let stbp_test_x: Vec<Vec<f32>> = stbp_test
            .iter()
            .map(|tr| binned_features(tr, probe_bins))
            .collect();
        stbp_sum += fit_eval_logistic_probe(
            &stbp_train_x,
            &train_y,
            &stbp_test_x,
            &test_y,
            seed ^ 0x44 ^ draw_salt,
        );
    }
    let stbp_accuracy = stbp_sum / n_stbp_draws as f32;

    // 3. SDBP: isolated single-window extraction across `n_windows` disjoint slices.
    let win_len = split.duration_ms.div_ceil(n_windows as u64).max(1);
    let mut sdbp_window_accuracies = Vec::with_capacity(n_windows);
    for w in 0..n_windows {
        let start = w as u64 * win_len;
        let end = ((w as u64 + 1) * win_len).min(split.duration_ms);
        if start >= end {
            sdbp_window_accuracies.push(chance);
            continue;
        }
        let w_train_x: Vec<Vec<f32>> = split
            .train
            .iter()
            .map(|tr| binned_features(&sdbp_extract_window(tr, start, end), 4))
            .collect();
        let w_test_x: Vec<Vec<f32>> = split
            .test
            .iter()
            .map(|tr| binned_features(&sdbp_extract_window(tr, start, end), 4))
            .collect();
        let acc = fit_eval_logistic_probe(
            &w_train_x,
            &train_y,
            &w_test_x,
            &test_y,
            seed ^ (0x55 + w as u64),
        );
        sdbp_window_accuracies.push(acc);
    }
    let sdbp_max_accuracy = sdbp_window_accuracies
        .iter()
        .copied()
        .fold(0.0f32, f32::max);

    let stbp_passed = (stbp_accuracy - chance).abs() <= tolerance;
    let sdbp_passed = sdbp_window_accuracies
        .iter()
        .all(|&a| (a - chance).abs() <= tolerance);
    let notd_passed = (notd_accuracy - chance).abs() <= tolerance;
    let all_passed = stbp_passed && sdbp_passed && notd_passed;

    StpValidationReport {
        chance,
        tolerance,
        stbp_accuracy,
        sdbp_window_accuracies,
        sdbp_max_accuracy,
        notd_accuracy,
        stbp_passed,
        sdbp_passed,
        notd_passed,
        all_passed,
    }
}

/// Pure-Rust L2-regularized logistic regression probe for binary shortcut testing.
fn fit_eval_logistic_probe(
    train_x: &[Vec<f32>],
    train_y: &[u32],
    test_x: &[Vec<f32>],
    test_y: &[u32],
    seed: u64,
) -> f32 {
    assert!(!train_x.is_empty() && !test_x.is_empty());
    let dim = train_x[0].len();
    let mut w = vec![0.0f32; dim];
    let mut b = 0.0f32;
    let lr = 0.03f32;
    let l2 = 0.25f32;
    let epochs = 30usize;
    let mut rng = Rng::new(seed);
    let mut order: Vec<usize> = (0..train_x.len()).collect();

    for _ in 0..epochs {
        // Deterministic Fisher-Yates shuffle
        for i in (1..order.len()).rev() {
            let j = rng.gen_index(i + 1);
            order.swap(i, j);
        }
        for &idx in &order {
            let x = &train_x[idx];
            let y = train_y[idx] as f32;
            let mut z = b;
            for (wi, &xi) in w.iter().zip(x.iter()) {
                z += wi * xi;
            }
            let p = sigmoid(z);
            let err = p - y;
            for (wi, &xi) in w.iter_mut().zip(x.iter()) {
                *wi -= lr * (err * xi + l2 * *wi);
            }
            b -= lr * err;
        }
    }

    let mut correct = 0usize;
    for (x, &y) in test_x.iter().zip(test_y.iter()) {
        let mut z = b;
        for (wi, &xi) in w.iter().zip(x.iter()) {
            z += wi * xi;
        }
        let pred = u32::from(z >= 0.0);
        if pred == y {
            correct += 1;
        }
    }
    correct as f32 / test_y.len() as f32
}

fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

fn random_permutation(n: usize, seed: u64) -> Vec<usize> {
    let mut perm: Vec<usize> = (0..n).collect();
    let mut rng = Rng::new(seed);
    for i in (1..perm.len()).rev() {
        let j = rng.gen_index(i + 1);
        perm.swap(i, j);
    }
    perm
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::temporal_stream::{
        CueAccumulationStream, DelayedXorStream, DmsStream, TemporalBenchmarkStream,
    };

    #[test]
    fn stbp_preserves_channel_counts_and_changes_timestamps() {
        let stream = DmsStream::new(400);
        let split = stream.generate_split(16, 8, 11);
        let orig = &split.train[0];
        let perm = stbp_permute_trial(orig, 20, 77);
        assert_eq!(orig.channel_spike_counts(), perm.channel_spike_counts());
        assert_eq!(orig.events.len(), perm.events.len());
        assert_ne!(orig.events, perm.events);
    }

    #[test]
    fn sdbp_extracts_strict_subwindow_shifted_to_zero() {
        let stream = DelayedXorStream::new(300);
        let split = stream.generate_split(16, 8, 5);
        let tr = &split.train[0];
        let win = sdbp_extract_window(tr, 20, 120);
        assert_eq!(win.duration_ms, 100);
        assert!(win.events.iter().all(|e| e.t < 100));
        let expected_count = tr.events.iter().filter(|e| e.t >= 20 && e.t < 120).count();
        assert_eq!(win.events.len(), expected_count);
    }

    #[test]
    fn notd_collapses_all_timestamps_to_zero_preserving_counts() {
        let stream = CueAccumulationStream::new(500);
        let split = stream.generate_split(16, 8, 3);
        let tr = &split.train[0];
        let collapsed = notd_collapse_trial(tr);
        assert!(collapsed.events.iter().all(|e| e.t == 0));
        assert_eq!(tr.channel_spike_counts(), collapsed.channel_spike_counts());
    }

    #[test]
    fn all_three_benchmarks_pass_stp_at_chance() {
        let dms = DmsStream::new(700).generate_split(120, 80, 101);
        let rep_dms = validate_temporal_stream_stp(&dms, 20, 4, DEFAULT_STP_TOLERANCE, 201);
        assert!(
            rep_dms.all_passed,
            "DMS failed STP: stbp={} sdbp_max={} notd={}",
            rep_dms.stbp_accuracy, rep_dms.sdbp_max_accuracy, rep_dms.notd_accuracy
        );

        let cue = CueAccumulationStream::new(1000).generate_split(120, 80, 102);
        let rep_cue = validate_temporal_stream_stp(&cue, 20, 4, DEFAULT_STP_TOLERANCE, 202);
        assert!(
            rep_cue.all_passed,
            "Cue Accumulation failed STP: stbp={} sdbp_max={} notd={}",
            rep_cue.stbp_accuracy, rep_cue.sdbp_max_accuracy, rep_cue.notd_accuracy
        );

        let xor = DelayedXorStream::new(400).generate_split(120, 80, 103);
        let rep_xor = validate_temporal_stream_stp(&xor, 20, 4, DEFAULT_STP_TOLERANCE, 203);
        assert!(
            rep_xor.all_passed,
            "Delayed-XOR failed STP: stbp={} sdbp_max={} notd={}",
            rep_xor.stbp_accuracy, rep_xor.sdbp_max_accuracy, rep_xor.notd_accuracy
        );
    }
}
