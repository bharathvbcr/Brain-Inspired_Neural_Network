//! Dataset-agnostic neuromorphic calibration and local-vs-BPTT benchmark arms
//! (GC1-exempt `*_baseline.rs`).
//!
//! Wires production local learning rules (`ThreeFactor`, `ShdRlLearnedFb`,
//! `ShdDfa`, `ShdBroadcastPm1`, `ShdRlReinforceFb`) alongside parameter-matched
//! BPTT (`BpttCeiling`) and online-BPTT/e-prop (`OnlineBpttEpropCeiling`)
//! reference ceilings plus the linear raw-input-rate control
//! (`InputRateClassifier`) on any [`DenseTemporalExample`] stream (SHD, N-MNIST,
//! DVS128 Gesture).

#![allow(clippy::needless_range_loop)]

use std::collections::BTreeSet;

use binn_core::{Csr, Rng};
use binn_engine::Engine;

use crate::input_rate_control::{InputRateClassifier, InputRateConfig, INPUT_RATE_CONTROL_LABEL};
use crate::modulators::Modulators;
use crate::shared_bptt::{DenseTemporalExample, SharedTemporalNet};
use crate::shd_eprop_baseline::{
    ShdBroadcastPm1, ShdDfa, ShdEpropCeiling, ShdExample, ShdRlLearnedFb, ShdRlReinforceFb,
    ShdSuperSpikeCeiling, ShdTrainConfig, SHD_BROADCAST_PM1_LABEL, SHD_DFA_LABEL,
    SHD_EPROP_CEILING_LABEL, SHD_RL_LEARNED_FB_LABEL, SHD_RL_REINFORCE_FB_LABEL,
    SHD_SUPERSPIKE_CEILING_LABEL,
};
use crate::three_factor::{Learner, ThreeFactor};

/// Stable label for the event-driven `binn-engine` + `ThreeFactor` local arm.
pub const THREE_FACTOR_SPIKING_LABEL: &str = "THREE_FACTOR_LOCAL";

/// Parameter-matched reverse-mode BPTT ceiling alias for multi-dataset harnesses.
pub type BpttCeiling = ShdSuperSpikeCeiling;

/// Parameter-matched online-BPTT / true surrogate e-prop ceiling alias.
pub type OnlineBpttEpropCeiling = ShdEpropCeiling;

/// All arms evaluated by the unified neuromorphic calibration & benchmark harness.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NeuromorphicArmKind {
    BroadcastPm1,
    Dfa,
    RlReinforceFb,
    RlLearnedFb,
    ThreeFactorSpiking,
    OnlineBpttEpropCeiling,
    BpttCeiling,
    InputRateControl,
}

impl NeuromorphicArmKind {
    pub const ALL: [Self; 8] = [
        Self::BroadcastPm1,
        Self::Dfa,
        Self::RlReinforceFb,
        Self::RlLearnedFb,
        Self::ThreeFactorSpiking,
        Self::OnlineBpttEpropCeiling,
        Self::BpttCeiling,
        Self::InputRateControl,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::BroadcastPm1 => SHD_BROADCAST_PM1_LABEL,
            Self::Dfa => SHD_DFA_LABEL,
            Self::RlReinforceFb => SHD_RL_REINFORCE_FB_LABEL,
            Self::RlLearnedFb => SHD_RL_LEARNED_FB_LABEL,
            Self::ThreeFactorSpiking => THREE_FACTOR_SPIKING_LABEL,
            Self::OnlineBpttEpropCeiling => SHD_EPROP_CEILING_LABEL,
            Self::BpttCeiling => SHD_SUPERSPIKE_CEILING_LABEL,
            Self::InputRateControl => INPUT_RATE_CONTROL_LABEL,
        }
    }

    pub const fn is_ceiling(self) -> bool {
        matches!(self, Self::OnlineBpttEpropCeiling | Self::BpttCeiling)
    }

    pub const fn is_control(self) -> bool {
        matches!(self, Self::InputRateControl)
    }
}

/// Per-seed, per-arm outcome with GC7 `activity_sparsity` and readout diagnostics.
#[derive(Clone, Debug, PartialEq)]
pub struct NeuromorphicArmOutcome {
    pub kind: NeuromorphicArmKind,
    pub label: &'static str,
    pub accuracy: f32,
    pub loss: f32,
    /// Mean hidden spiking activity ratio in `[0, 1]` (mandatory GC7 field).
    pub activity_sparsity: f32,
    /// Per-test-example class predictions for paired bootstrap & `ReadoutAudit`.
    pub predictions: Vec<u32>,
    /// Realised hidden-layer modulator RMS when tracked by the arm.
    pub modulator_rms: Option<f32>,
    /// Count of distinct pre-readout hidden rate states observed on the test split.
    pub distinct_states: usize,
}

/// Convert a [`DenseTemporalExample`] to [`ShdExample`] (identical dense `[T × N_IN]` layout).
pub fn dense_temporal_to_shd_example(ex: &DenseTemporalExample) -> ShdExample {
    ShdExample {
        frames: ex.frames.clone(),
        t: ex.timesteps,
        n_in: ex.n_in,
        label: ex.label,
    }
}

/// Run one arm on any dataset's [`DenseTemporalExample`] train/test splits.
pub fn run_neuromorphic_arm(
    kind: NeuromorphicArmKind,
    cfg: ShdTrainConfig,
    train: &[DenseTemporalExample],
    test: &[DenseTemporalExample],
    seed: u64,
) -> Result<NeuromorphicArmOutcome, String> {
    if train.is_empty() || test.is_empty() {
        return Err("train and test splits must be non-empty".into());
    }
    let train_shd: Vec<ShdExample> = train.iter().map(dense_temporal_to_shd_example).collect();
    let test_shd: Vec<ShdExample> = test.iter().map(dense_temporal_to_shd_example).collect();
    let proto = &train_shd[0];

    match kind {
        NeuromorphicArmKind::BroadcastPm1 => {
            let mut arm = ShdBroadcastPm1::new(proto, cfg, seed);
            let rep = arm.train_and_evaluate(cfg.epochs, &train_shd, &test_shd);
            let predictions = arm.predictions(&test_shd);
            let activity_sparsity = arm.mean_activity(&test_shd);
            let distinct_states = count_distinct_states(&arm.pre_readout_rates(&test_shd));
            Ok(NeuromorphicArmOutcome {
                kind,
                label: rep.label,
                accuracy: rep.accuracy,
                loss: rep.loss,
                activity_sparsity,
                predictions,
                modulator_rms: None,
                distinct_states,
            })
        }
        NeuromorphicArmKind::Dfa => {
            let mut arm = ShdDfa::new(proto, cfg, seed);
            let rep = arm.train_and_evaluate(cfg.epochs, &train_shd, &test_shd);
            let predictions = arm.predictions(&test_shd);
            let activity_sparsity = arm.mean_activity(&test_shd);
            let distinct_states = count_distinct_states(&arm.pre_readout_rates(&test_shd));
            Ok(NeuromorphicArmOutcome {
                kind,
                label: rep.label,
                accuracy: rep.accuracy,
                loss: rep.loss,
                activity_sparsity,
                predictions,
                modulator_rms: Some(arm.modulator_scale().rms()),
                distinct_states,
            })
        }
        NeuromorphicArmKind::RlReinforceFb => {
            let mut arm = ShdRlReinforceFb::new(proto, cfg, seed);
            let rep = arm.train_and_evaluate(cfg.epochs, &train_shd, &test_shd);
            let predictions = arm.predictions(&test_shd);
            let activity_sparsity = arm.mean_activity(&test_shd);
            let distinct_states = count_distinct_states(&arm.pre_readout_rates(&test_shd));
            Ok(NeuromorphicArmOutcome {
                kind,
                label: rep.label,
                accuracy: rep.accuracy,
                loss: rep.loss,
                activity_sparsity,
                predictions,
                modulator_rms: None,
                distinct_states,
            })
        }
        NeuromorphicArmKind::RlLearnedFb => {
            let mut arm = ShdRlLearnedFb::new(proto, cfg, seed);
            let rep = arm.train_and_evaluate(cfg.epochs, &train_shd, &test_shd);
            let predictions = arm.predictions(&test_shd);
            let activity_sparsity = arm.mean_activity(&test_shd);
            let distinct_states = count_distinct_states(&arm.pre_readout_rates(&test_shd));
            Ok(NeuromorphicArmOutcome {
                kind,
                label: rep.label,
                accuracy: rep.accuracy,
                loss: rep.loss,
                activity_sparsity,
                predictions,
                modulator_rms: None,
                distinct_states,
            })
        }
        NeuromorphicArmKind::ThreeFactorSpiking => Ok(run_three_factor_spiking_arm(
            cfg, &train_shd, &test_shd, seed,
        )),
        NeuromorphicArmKind::OnlineBpttEpropCeiling => {
            let mut arm = OnlineBpttEpropCeiling::new(proto, cfg, seed);
            let rep = arm.train_and_evaluate(cfg.epochs, &train_shd, &test_shd);
            let predictions = arm.predictions(&test_shd);
            let activity_sparsity = arm.mean_activity(&test_shd);
            let distinct_states = count_distinct_states(&arm.pre_readout_rates(&test_shd));
            Ok(NeuromorphicArmOutcome {
                kind,
                label: rep.label,
                accuracy: rep.accuracy,
                loss: rep.loss,
                activity_sparsity,
                predictions,
                modulator_rms: Some(arm.modulator_scale().rms()),
                distinct_states,
            })
        }
        NeuromorphicArmKind::BpttCeiling => {
            let mut arm = BpttCeiling::new(proto, cfg, seed);
            let rep = arm.train_and_evaluate(cfg.epochs, &train_shd, &test_shd);
            let predictions = arm.predictions(&test_shd);
            let activity_sparsity = arm.mean_activity(&test_shd);
            let distinct_states = count_distinct_states(&arm.pre_readout_rates(&test_shd));
            Ok(NeuromorphicArmOutcome {
                kind,
                label: rep.label,
                accuracy: rep.accuracy,
                loss: rep.loss,
                activity_sparsity,
                predictions,
                modulator_rms: None,
                distinct_states,
            })
        }
        NeuromorphicArmKind::InputRateControl => {
            let ir_cfg = InputRateConfig {
                n_in: proto.n_in,
                n_classes: cfg.n_classes,
                lr: cfg.lr,
                epochs: cfg.epochs,
            };
            let mut clf = InputRateClassifier::new(ir_cfg, seed);
            let rep = clf.train_and_evaluate(&train_shd, &test_shd);
            // Input-rate control has no hidden layer; report mean input occupancy as activity.
            let activity_sparsity = mean_input_activity(&test_shd);
            let states: Vec<Vec<f32>> = test_shd
                .iter()
                .map(|ex| {
                    let mut rates = vec![0.0f32; ex.n_in];
                    for t in 0..ex.t {
                        for c in 0..ex.n_in {
                            rates[c] += ex.frames[t * ex.n_in + c];
                        }
                    }
                    rates
                })
                .collect();
            let distinct_states = count_distinct_states(&states);
            Ok(NeuromorphicArmOutcome {
                kind,
                label: rep.label,
                accuracy: rep.accuracy,
                loss: rep.loss,
                activity_sparsity,
                predictions: rep.predictions,
                modulator_rms: None,
                distinct_states,
            })
        }
    }
}

/// Pure local event-driven `binn-engine::Engine` + `binn-learn::ThreeFactor` arm.
///
/// Injects sparse passthrough input spikes into an event-driven LIF network,
/// applies online three-factor STDP (`ThreeFactor::update`) with scalar reward
/// modulation on training trials, and trains a local rate readout over hidden
/// spikes.
fn run_three_factor_spiking_arm(
    cfg: ShdTrainConfig,
    train: &[ShdExample],
    test: &[ShdExample],
    seed: u64,
) -> NeuromorphicArmOutcome {
    let n_in = train[0].n_in;
    let hidden = cfg.hidden.clamp(8, 64);
    let n_classes = cfg.n_classes;
    let t_len = train[0].t.max(1);
    let total_cells = n_in + hidden;

    let mut rng = Rng::new(seed ^ 0x3FAC_7000_0000_0001);
    let fan_out = (hidden / 2).clamp(2, 16);
    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); total_cells];
    let mut weights = Vec::new();
    for src in 0..n_in {
        for _ in 0..fan_out {
            let dst = (n_in + rng.gen_index(hidden)) as u32;
            adj[src].push(dst);
        }
        adj[src].sort_unstable();
        adj[src].dedup();
        for _ in 0..adj[src].len() {
            weights.push(0.45 + 0.55 * rng.next_f32());
        }
    }
    let csr = Csr::from_adjacency(&adj);
    let mut engine = Engine::with_cells(total_cells);
    engine.set_connectivity(csr, weights);

    let mut learner = ThreeFactor::new(cfg.lr * 0.25, 1e-4, 20.0);
    let mut wout = vec![0.0f32; n_classes * hidden];
    let mut bout = vec![0.0f32; n_classes];
    let ro_scale = 0.1 / (hidden as f32).sqrt();
    for w in &mut wout {
        *w = (rng.next_f32() * 2.0 - 1.0) * ro_scale;
    }

    let run_trial = |engine: &mut Engine, ex: &ShdExample| -> Vec<f32> {
        engine.reset_state();
        for t in 0..ex.t {
            let base = t * ex.n_in;
            for c in 0..ex.n_in {
                if ex.frames[base + c] > 0.0 {
                    engine.force_spike(c as u32, t as u64);
                }
            }
        }
        let log = engine.step_until((ex.t as u64) + 2);
        let mut rates = vec![0.0f32; hidden];
        for spike in log.iter() {
            let idx = spike.cell as usize;
            if idx >= n_in && idx < total_cells {
                rates[idx - n_in] += 1.0;
            }
        }
        rates
    };

    for _ in 0..cfg.epochs.clamp(1, 4) {
        for ex in train {
            let rates = run_trial(&mut engine, ex);
            let logits = linear_logits(&wout, &bout, &rates, n_classes, hidden);
            let probs = softmax_vec(&logits);
            let pred = argmax_vec(&probs);
            let y = ex.label as usize;
            let reward = if pred == y { 1.0f32 } else { -1.0f32 };
            learner.update(&mut engine, Modulators::reward(reward));
            // Local delta readout update.
            for k in 0..n_classes {
                let err = probs[k] - if k == y { 1.0 } else { 0.0 };
                for i in 0..hidden {
                    wout[k * hidden + i] -= cfg.lr * err * rates[i];
                }
                bout[k] -= cfg.lr * err;
            }
        }
    }

    let mut predictions = Vec::with_capacity(test.len());
    let mut states = Vec::with_capacity(test.len());
    let mut correct = 0usize;
    let mut loss_sum = 0.0f32;
    let mut total_spikes = 0.0f32;
    for ex in test {
        let rates = run_trial(&mut engine, ex);
        total_spikes += rates.iter().sum::<f32>();
        let logits = linear_logits(&wout, &bout, &rates, n_classes, hidden);
        let probs = softmax_vec(&logits);
        let pred = argmax_vec(&probs);
        predictions.push(pred as u32);
        if pred == ex.label as usize {
            correct += 1;
        }
        loss_sum += -probs[ex.label as usize].max(1e-12).ln();
        states.push(rates);
    }

    let activity_sparsity = (total_spikes / (test.len() * hidden * t_len) as f32).clamp(0.0, 1.0);
    NeuromorphicArmOutcome {
        kind: NeuromorphicArmKind::ThreeFactorSpiking,
        label: THREE_FACTOR_SPIKING_LABEL,
        accuracy: correct as f32 / test.len() as f32,
        loss: loss_sum / test.len() as f32,
        activity_sparsity,
        predictions,
        modulator_rms: None,
        distinct_states: count_distinct_states(&states),
    }
}

/// Forward and finite-difference gradient parity check for calibration checklist item #2.
#[derive(Clone, Debug, PartialEq)]
pub struct ForwardGradientParityReport {
    pub forward_bit_identical: bool,
    pub max_abs_grad_diff: f32,
    pub checked_params: usize,
    pub passed: bool,
}

/// Verify deterministic forward replay and finite-difference gradient parity on
/// [`SharedTemporalNet`] for a sample from any dataset.
pub fn verify_forward_and_gradient_parity(
    example: &DenseTemporalExample,
    n_classes: usize,
    hidden: usize,
    seed: u64,
) -> ForwardGradientParityReport {
    let mut net = SharedTemporalNet::new(
        example.n_in,
        example.timesteps,
        n_classes,
        &[hidden.max(4)],
        0.85,
        1.0,
        4.0,
        seed,
    );
    let f1 = net.forward(example);
    let f2 = net.forward(example);
    let forward_bit_identical = f1.logits == f2.logits && f1.prediction == f2.prediction;

    let (_loss, grads) = net.loss_and_gradients(example);
    let analytic = grads.flat();
    let params = net.parameter_values();
    let n_params = params.len();
    let step = (n_params / 16).max(1);
    let eps = 1e-3f32;

    let mut max_diff = 0.0f32;
    let mut checked = 0usize;
    let mut idx = 0usize;
    while idx < n_params && checked < 16 {
        let orig = params[idx];
        net.set_parameter(idx, orig + eps);
        let lp = net.loss(example);
        net.set_parameter(idx, orig - eps);
        let lm = net.loss(example);
        net.set_parameter(idx, orig);
        let numeric = (lp - lm) / (2.0 * eps);
        let diff = (analytic[idx] - numeric).abs();
        if diff.is_finite() {
            max_diff = max_diff.max(diff);
        } else {
            max_diff = f32::INFINITY;
        }
        checked += 1;
        idx += step;
    }

    let passed = forward_bit_identical && max_diff.is_finite() && max_diff < 5e-2;
    ForwardGradientParityReport {
        forward_bit_identical,
        max_abs_grad_diff: max_diff,
        checked_params: checked,
        passed,
    }
}

fn count_distinct_states(states: &[Vec<f32>]) -> usize {
    let mut set = BTreeSet::new();
    for state in states {
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for &v in state {
            let bits = if v.is_nan() { 0 } else { v.to_bits() } as u64;
            hash ^= bits;
            hash = hash.wrapping_mul(0x100_0000_01b3);
        }
        set.insert(hash);
    }
    set.len()
}

fn mean_input_activity(examples: &[ShdExample]) -> f32 {
    if examples.is_empty() {
        return 0.0;
    }
    let total_cells: usize = examples.iter().map(|e| e.t * e.n_in).sum();
    if total_cells == 0 {
        return 0.0;
    }
    let active: usize = examples
        .iter()
        .map(|e| e.frames.iter().filter(|&&v| v > 0.0).count())
        .sum();
    (active as f32 / total_cells as f32).clamp(0.0, 1.0)
}

fn linear_logits(
    wout: &[f32],
    bout: &[f32],
    rates: &[f32],
    n_classes: usize,
    hidden: usize,
) -> Vec<f32> {
    let mut out = bout.to_vec();
    for k in 0..n_classes {
        let mut s = out[k];
        for i in 0..hidden {
            s += wout[k * hidden + i] * rates[i];
        }
        out[k] = s;
    }
    out
}

fn softmax_vec(logits: &[f32]) -> Vec<f32> {
    let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut exps: Vec<f32> = logits.iter().map(|&z| (z - m).exp()).collect();
    let sum: f32 = exps.iter().sum::<f32>().max(1e-12);
    for e in &mut exps {
        *e /= sum;
    }
    exps
}

fn argmax_vec(xs: &[f32]) -> usize {
    let mut best = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (i, &v) in xs.iter().enumerate() {
        if v > bv {
            bv = v;
            best = i;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth_dense_split(
        n_in: usize,
        timesteps: usize,
        n_classes: usize,
    ) -> Vec<DenseTemporalExample> {
        let mut out = Vec::new();
        for idx in 0..(n_classes * 3) {
            let label = (idx % n_classes) as u32;
            let mut frames = vec![0.0f32; timesteps * n_in];
            for t in 0..timesteps {
                let ch = (label as usize * 2 + (t % 2)) % n_in;
                frames[t * n_in + ch] = 1.0;
            }
            out.push(DenseTemporalExample {
                frames,
                timesteps,
                n_in,
                label,
            });
        }
        out
    }

    #[test]
    fn neuromorphic_arms_are_bit_deterministic_same_seed() {
        let split = synth_dense_split(12, 6, 4);
        let cfg = ShdTrainConfig {
            hidden: 12,
            n_classes: 4,
            lr: 0.02,
            beta: 5.0,
            epochs: 2,
        };
        for kind in NeuromorphicArmKind::ALL {
            let a = run_neuromorphic_arm(kind, cfg, &split, &split, 0x5EED_0001).unwrap();
            let b = run_neuromorphic_arm(kind, cfg, &split, &split, 0x5EED_0001).unwrap();
            assert_eq!(
                a, b,
                "arm {:?} must be bit-deterministic for same seed",
                kind
            );
            assert!(a.activity_sparsity.is_finite());
        }
    }

    #[test]
    fn forward_and_gradient_parity_passes_on_dense_example() {
        let split = synth_dense_split(8, 5, 3);
        let report = verify_forward_and_gradient_parity(&split[0], 3, 6, 42);
        assert!(report.passed, "parity failed: {report:?}");
    }
}
