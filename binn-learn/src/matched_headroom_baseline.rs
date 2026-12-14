//! Runtime-sized matched-architecture credit rules and SuperSpike BPTT ceiling
//! for the configurable-headroom temporal benchmark suite (`c1-headroom-*`).
//!
//! **GC1 exempt** (this is a `*_baseline.rs` file). Do not call from production
//! learning paths. Production code must use [`crate::three_factor::ThreeFactor`].
//!
//! ## Purpose
//!
//! Decouples the matched-architecture suite from the compile-time
//! `REFERENCE_SEQUENCE_LEN = 8` and `N_IN = 2` constants in
//! [`crate::matched_local_baseline`] and [`crate::matched_dfa_baseline`] without
//! mutating any frozen G2 baseline or config hash.
//!
//! Every arm shares the identical runtime-sized dense-LIF forward graph
//! ([`RuntimeMatchedArch`]) on either [`MatchedForward::FeedForward`] or
//! [`MatchedForward::Recurrent`]:
//! 1. [`RuntimeMatchedLocal`] — broadcast ±1 three-factor
//! 2. [`RuntimeMatchedDfa`] — graded DFA (supervised error × frozen `B_i`)
//! 3. [`RuntimeMatchedBroadcastErr`] — broadcast-graded supervised error
//! 4. [`RuntimeMatchedRlReinforceFb`] — REINFORCE `(r·(a−p))` × frozen `B_i`
//! 5. [`RuntimeMatchedEventProp`] — discrete EventProp spike-adjoint
//! 6. [`RuntimeMatchedRlRpe`] — E1.1 Graded RPE Critic
//! 7. [`RuntimeMatchedRlLearnedFb`] — E1.3 Online Learned FB
//! 8. [`RuntimeMatchedGradient`] — SuperSpike BPTT ceiling

#![allow(clippy::needless_range_loop)]

use binn_core::Rng;
use binn_engine::{DEFAULT_TAU_M, THETA_REST, V_RESET};

use crate::credit::{CreditSignal, LearnedReinforceFeedback, LearnedRpeCritic, ReinforceFeedback};
use crate::matched_local_baseline::{MatchedForward, DEFAULT_MATCHED_BETA, MATCHED_INPUT_SCALE};

/// Default minibatch size for minibatch arms.
pub const DEFAULT_HEADROOM_BATCH: usize = 20;
/// Floor under discrete `|I_eff|` inverse-velocity proxy for EventProp.
const EVENTPROP_UDOT_EPS: f32 = 1e-3;
/// Cap on `1 / |I_eff|` jump for EventProp.
const EVENTPROP_JUMP_MAX: f32 = 10.0;
/// Default critic learning rate for E1.1 Graded RPE Critic.
pub const DEFAULT_RPE_CRITIC_ETA: f32 = 0.05;
/// Default online feedback alignment learning rate for E1.3 Learned FB.
pub const DEFAULT_LEARNED_FB_ETA: f32 = 0.02;

/// Stable arm labels for reporting and structured logging.
pub const HEADROOM_LOCAL_LABEL: &str = "HEADROOM_BROADCAST_PM1";
pub const HEADROOM_DFA_LABEL: &str = "HEADROOM_GRADED_DFA";
pub const HEADROOM_BROADCAST_ERR_LABEL: &str = "HEADROOM_BROADCAST_GRADED";
pub const HEADROOM_RL_FB_LABEL: &str = "HEADROOM_REINFORCE_FROZEN_B";
pub const HEADROOM_EVENTPROP_LABEL: &str = "HEADROOM_DISCRETE_EVENTPROP";
pub const HEADROOM_RPE_CRITIC_LABEL: &str = "HEADROOM_E1_1_GRADED_RPE_CRITIC";
pub const HEADROOM_LEARNED_FB_LABEL: &str = "HEADROOM_E1_3_ONLINE_LEARNED_FB";
pub const HEADROOM_GRADIENT_LABEL: &str = "HEADROOM_SUPERSPIKE_BPTT_CEILING";

/// Runtime-sized dense temporal example (`row-major [timesteps × n_in]`).
#[derive(Clone, Debug, PartialEq)]
pub struct RuntimeTemporalExample {
    pub frames: Vec<f32>,
    pub timesteps: usize,
    pub n_in: usize,
    pub label: f32,
}

impl RuntimeTemporalExample {
    /// Construct and validate a runtime-sized example.
    pub fn new(frames: Vec<f32>, timesteps: usize, n_in: usize, label: f32) -> Self {
        assert_eq!(
            frames.len(),
            timesteps * n_in,
            "frames length must equal timesteps * n_in"
        );
        Self {
            frames,
            timesteps,
            n_in,
            label,
        }
    }
}

/// Evaluation output for one arm on one seed, including audit and GC7 fields.
#[derive(Clone, Debug, PartialEq)]
pub struct RuntimeArmEval {
    pub label: &'static str,
    pub accuracy: f32,
    pub loss: f32,
    /// Mean fraction of hidden units spiking per timestep over the eval set (GC7).
    pub activity_sparsity: f32,
    /// Binary predictions on the eval split (for `ReadoutAudit`).
    pub predictions: Vec<bool>,
    /// Ground-truth binary labels on the eval split (for `ReadoutAudit`).
    pub truths: Vec<bool>,
    /// Pre-readout hidden rate vectors per eval sample (for `StimulusProbe`).
    pub rate_vectors: Vec<Vec<f32>>,
}

/// Enumeration of all eight arms in the headroom matched-architecture suite.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HeadroomArm {
    BroadcastPm1,
    GradedDfa,
    BroadcastGraded,
    ReinforceFrozenB,
    DiscreteEventProp,
    GradedRpeCritic,
    OnlineLearnedFb,
    SuperSpikeBptt,
}

impl HeadroomArm {
    /// All seven local credit arms (in canonical reporting order).
    pub const LOCAL_ARMS: [HeadroomArm; 7] = [
        HeadroomArm::BroadcastPm1,
        HeadroomArm::GradedDfa,
        HeadroomArm::BroadcastGraded,
        HeadroomArm::ReinforceFrozenB,
        HeadroomArm::DiscreteEventProp,
        HeadroomArm::GradedRpeCritic,
        HeadroomArm::OnlineLearnedFb,
    ];

    /// All eight arms (seven local + SuperSpike BPTT ceiling).
    pub const ALL_ARMS: [HeadroomArm; 8] = [
        HeadroomArm::BroadcastPm1,
        HeadroomArm::GradedDfa,
        HeadroomArm::BroadcastGraded,
        HeadroomArm::ReinforceFrozenB,
        HeadroomArm::DiscreteEventProp,
        HeadroomArm::GradedRpeCritic,
        HeadroomArm::OnlineLearnedFb,
        HeadroomArm::SuperSpikeBptt,
    ];

    /// Stable machine-readable label.
    pub const fn label(self) -> &'static str {
        match self {
            HeadroomArm::BroadcastPm1 => HEADROOM_LOCAL_LABEL,
            HeadroomArm::GradedDfa => HEADROOM_DFA_LABEL,
            HeadroomArm::BroadcastGraded => HEADROOM_BROADCAST_ERR_LABEL,
            HeadroomArm::ReinforceFrozenB => HEADROOM_RL_FB_LABEL,
            HeadroomArm::DiscreteEventProp => HEADROOM_EVENTPROP_LABEL,
            HeadroomArm::GradedRpeCritic => HEADROOM_RPE_CRITIC_LABEL,
            HeadroomArm::OnlineLearnedFb => HEADROOM_LEARNED_FB_LABEL,
            HeadroomArm::SuperSpikeBptt => HEADROOM_GRADIENT_LABEL,
        }
    }

    /// Human-readable display name for markdown tables.
    pub const fn display_name(self) -> &'static str {
        match self {
            HeadroomArm::BroadcastPm1 => "Broadcast ±1 three-factor",
            HeadroomArm::GradedDfa => "Graded DFA",
            HeadroomArm::BroadcastGraded => "Broadcast-graded",
            HeadroomArm::ReinforceFrozenB => "REINFORCE × frozen B_i",
            HeadroomArm::DiscreteEventProp => "Discrete EventProp",
            HeadroomArm::GradedRpeCritic => "E1.1 Graded RPE Critic",
            HeadroomArm::OnlineLearnedFb => "E1.3 Online Learned FB",
            HeadroomArm::SuperSpikeBptt => "SuperSpike BPTT (ceiling)",
        }
    }

    /// Whether this arm is the gradient ceiling reference.
    pub const fn is_ceiling(self) -> bool {
        matches!(self, HeadroomArm::SuperSpikeBptt)
    }
}

/// Shared hyperparameters for one training run of any headroom arm.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeadroomTrainSpec {
    pub n_in: usize,
    pub timesteps: usize,
    pub hidden: usize,
    pub forward: MatchedForward,
    pub lr: f32,
    pub lambda: f32,
    pub epochs: usize,
    pub batch_size: usize,
    pub beta: f32,
    pub in_scale: f32,
}

impl HeadroomTrainSpec {
    /// Default input-weight scale. Because headroom inputs are sparse impulses
    /// (O(1) active channels per timestep regardless of `n_in`), retaining
    /// `MATCHED_INPUT_SCALE` keeps initial firing rates in the active regime
    /// without silent-layer collapse.
    pub fn default_in_scale(_n_in: usize) -> f32 {
        MATCHED_INPUT_SCALE
    }
}

/// Dispatch any [`HeadroomArm`] on the shared [`HeadroomTrainSpec`].
pub fn run_headroom_arm(
    arm: HeadroomArm,
    spec: &HeadroomTrainSpec,
    seed: u64,
    train: &[RuntimeTemporalExample],
    test: &[RuntimeTemporalExample],
) -> RuntimeArmEval {
    match arm {
        HeadroomArm::BroadcastPm1 => {
            let mut m = RuntimeMatchedLocal::new(spec, seed);
            m.train_and_evaluate(spec.epochs, train, test)
        }
        HeadroomArm::GradedDfa => {
            let mut m = RuntimeMatchedDfa::new(spec, seed);
            m.train_and_evaluate(spec.epochs, train, test)
        }
        HeadroomArm::BroadcastGraded => {
            let mut m = RuntimeMatchedBroadcastErr::new(spec, seed);
            m.train_and_evaluate(spec.epochs, train, test)
        }
        HeadroomArm::ReinforceFrozenB => {
            let mut m = RuntimeMatchedRlReinforceFb::new(spec, seed);
            m.train_and_evaluate(spec.epochs, train, test)
        }
        HeadroomArm::DiscreteEventProp => {
            let mut m = RuntimeMatchedEventProp::new(spec, seed);
            m.train_and_evaluate(spec.epochs, train, test)
        }
        HeadroomArm::GradedRpeCritic => {
            let mut m = RuntimeMatchedRlRpe::new(spec, DEFAULT_RPE_CRITIC_ETA, seed);
            m.train_and_evaluate(spec.epochs, train, test)
        }
        HeadroomArm::OnlineLearnedFb => {
            let mut m = RuntimeMatchedRlLearnedFb::new(spec, DEFAULT_LEARNED_FB_ETA, seed);
            m.train_and_evaluate(spec.epochs, train, test)
        }
        HeadroomArm::SuperSpikeBptt => {
            let mut m = RuntimeMatchedGradient::new(spec, seed);
            m.train_and_evaluate(spec.epochs, train, test)
        }
    }
}

/// Runtime-sized dense-LIF forward graph shared across all headroom arms.
#[derive(Clone, Debug)]
pub struct RuntimeMatchedArch {
    pub n_in: usize,
    pub timesteps: usize,
    pub hidden: usize,
    pub forward: MatchedForward,
    pub beta: f32,
    pub alpha: f32,
    pub in_scale: f32,
    pub win: Vec<f32>,
    pub wrec: Vec<f32>,
    pub wout: Vec<f32>,
    pub by: f32,
}

/// Runtime-sized forward cache (`u` and `s` laid out as `[i * timesteps + t]`).
#[derive(Clone, Debug)]
pub struct RuntimeForwardCache {
    pub timesteps: usize,
    pub n_in: usize,
    pub hidden: usize,
    pub u: Vec<f32>,
    pub s: Vec<f32>,
    pub rates: Vec<f32>,
    pub logit: f32,
    /// Fraction of `(hidden × timesteps)` bins that emitted a spike.
    pub activity_sparsity: f32,
}

impl RuntimeMatchedArch {
    /// Construct a fresh runtime-sized dense-LIF graph with deterministic weights.
    ///
    /// When `n_in == 2`, `timesteps == 8`, and `in_scale == MATCHED_INPUT_SCALE`,
    /// this produces the exact same initial weights as legacy [`crate::MatchedArch`].
    pub fn new(
        n_in: usize,
        timesteps: usize,
        hidden: usize,
        forward: MatchedForward,
        beta: f32,
        in_scale: f32,
        seed: u64,
    ) -> Self {
        assert!(n_in >= 1, "RuntimeMatchedArch requires n_in >= 1");
        assert!(timesteps >= 1, "RuntimeMatchedArch requires timesteps >= 1");
        assert!(hidden >= 1, "RuntimeMatchedArch requires hidden >= 1");
        let beta = if beta > 0.0 {
            beta
        } else {
            DEFAULT_MATCHED_BETA
        };
        let mut rng = Rng::new(seed ^ 0x5171_0000_00F1);
        let rec_scale = 0.3f32 / (hidden as f32).sqrt();
        let out_scale = 0.2f32;
        let win: Vec<f32> = (0..hidden * n_in)
            .map(|_| (rng.next_f32() * 2.0 - 1.0) * in_scale)
            .collect();
        let mut wrec: Vec<f32> = (0..hidden * hidden)
            .map(|_| (rng.next_f32() * 2.0 - 1.0) * rec_scale)
            .collect();
        if !forward.is_recurrent() {
            wrec.fill(0.0);
        }
        let wout: Vec<f32> = (0..hidden)
            .map(|_| (rng.next_f32() * 2.0 - 1.0) * out_scale)
            .collect();
        Self {
            n_in,
            timesteps,
            hidden,
            forward,
            beta,
            alpha: (-1.0f32 / DEFAULT_TAU_M).exp(),
            in_scale,
            win,
            wrec,
            wout,
            by: 0.0,
        }
    }

    /// Run the shared dense-LIF forward pass on one runtime-sized example.
    pub fn forward(&self, ex: &RuntimeTemporalExample) -> RuntimeForwardCache {
        assert_eq!(ex.n_in, self.n_in, "example n_in mismatch");
        assert_eq!(ex.timesteps, self.timesteps, "example timesteps mismatch");
        let h = self.hidden;
        let t_len = self.timesteps;
        let n_in = self.n_in;
        let theta = THETA_REST;
        let recurrent = self.forward.is_recurrent();

        let mut u = vec![0.0f32; h * t_len];
        let mut s = vec![0.0f32; h * t_len];
        for t in 0..t_len {
            let x_row = &ex.frames[t * n_in..(t + 1) * n_in];
            for i in 0..h {
                let w_row = &self.win[i * n_in..(i + 1) * n_in];
                let mut cur = 0.0f32;
                for j in 0..n_in {
                    cur += w_row[j] * x_row[j];
                }
                if recurrent && t > 0 {
                    let wr_row = &self.wrec[i * h..(i + 1) * h];
                    for k in 0..h {
                        cur += wr_row[k] * s[k * t_len + (t - 1)];
                    }
                }
                let u_prev = if t > 0 {
                    u[i * t_len + (t - 1)]
                } else {
                    V_RESET
                };
                let s_prev = if t > 0 { s[i * t_len + (t - 1)] } else { 0.0 };
                let ui = self.alpha * u_prev + cur - theta * s_prev;
                u[i * t_len + t] = ui;
                s[i * t_len + t] = if ui >= theta { 1.0 } else { 0.0 };
            }
        }

        let mut rates = vec![0.0f32; h];
        let mut logit = self.by;
        let mut total_spikes = 0.0f32;
        for i in 0..h {
            let mut r = 0.0f32;
            let row = &s[i * t_len..(i + 1) * t_len];
            for &sp in row {
                r += sp;
            }
            rates[i] = r;
            total_spikes += r;
            logit += self.wout[i] * r;
        }
        let activity_sparsity = total_spikes / (h * t_len) as f32;

        RuntimeForwardCache {
            timesteps: t_len,
            n_in,
            hidden: h,
            u,
            s,
            rates,
            logit,
            activity_sparsity,
        }
    }

    /// Evaluate on a held-out test set, returning full audit and GC7 sparsity data.
    pub fn evaluate(&self, label: &'static str, test: &[RuntimeTemporalExample]) -> RuntimeArmEval {
        let mut correct = 0usize;
        let mut loss_sum = 0.0f32;
        let mut sparsity_sum = 0.0f32;
        let mut predictions = Vec::with_capacity(test.len());
        let mut truths = Vec::with_capacity(test.len());
        let mut rate_vectors = Vec::with_capacity(test.len());

        for ex in test {
            let cache = self.forward(ex);
            let p = sigmoid(cache.logit);
            loss_sum += bce(p, ex.label);
            let pred_bool = p >= 0.5;
            let truth_bool = ex.label >= 0.5;
            if pred_bool == truth_bool {
                correct += 1;
            }
            sparsity_sum += cache.activity_sparsity;
            predictions.push(pred_bool);
            truths.push(truth_bool);
            rate_vectors.push(cache.rates);
        }
        let n = test.len().max(1) as f32;
        RuntimeArmEval {
            label,
            accuracy: correct as f32 / n,
            loss: loss_sum / n,
            activity_sparsity: sparsity_sum / n,
            predictions,
            truths,
            rate_vectors,
        }
    }
}

/// 1. SuperSpike BPTT ceiling on [`RuntimeMatchedArch`].
#[derive(Clone, Debug)]
pub struct RuntimeMatchedGradient {
    pub arch: RuntimeMatchedArch,
    lr: f32,
    lambda: f32,
}

impl RuntimeMatchedGradient {
    pub fn new(spec: &HeadroomTrainSpec, seed: u64) -> Self {
        Self {
            arch: RuntimeMatchedArch::new(
                spec.n_in,
                spec.timesteps,
                spec.hidden,
                spec.forward,
                spec.beta,
                spec.in_scale,
                seed,
            ),
            lr: spec.lr,
            lambda: spec.lambda,
        }
    }

    pub fn train_and_evaluate(
        &mut self,
        epochs: usize,
        train: &[RuntimeTemporalExample],
        test: &[RuntimeTemporalExample],
    ) -> RuntimeArmEval {
        assert!(!train.is_empty(), "RuntimeMatchedGradient needs train data");
        assert!(!test.is_empty(), "RuntimeMatchedGradient needs test data");
        for _ in 0..epochs {
            for ex in train {
                let cache = self.arch.forward(ex);
                let dlogit = sigmoid(cache.logit) - ex.label;
                self.backward_step(ex, &cache, dlogit);
            }
        }
        self.arch.evaluate(HEADROOM_GRADIENT_LABEL, test)
    }

    fn backward_step(
        &mut self,
        ex: &RuntimeTemporalExample,
        cache: &RuntimeForwardCache,
        dlogit: f32,
    ) {
        let h = self.arch.hidden;
        let t_len = self.arch.timesteps;
        let n_in = self.arch.n_in;
        let theta = THETA_REST;
        let alpha = self.arch.alpha;
        let beta = self.arch.beta;
        let recurrent = self.arch.forward.is_recurrent();

        let mut dwin = vec![0.0f32; h * n_in];
        let mut dwrec = vec![0.0f32; h * h];
        let mut dwout = vec![0.0f32; h];
        let dby = dlogit;
        let mut g_r = vec![0.0f32; h];
        for i in 0..h {
            dwout[i] = dlogit * cache.rates[i];
            g_r[i] = dlogit * self.arch.wout[i];
        }
        let mut du_next = vec![0.0f32; h];
        for t in (0..t_len).rev() {
            let mut du = vec![0.0f32; h];
            for i in 0..h {
                let mut ds = g_r[i] - du_next[i];
                if recurrent {
                    for m in 0..h {
                        ds += du_next[m] * self.arch.wrec[m * h + i];
                    }
                }
                let surr = surrogate(cache.u[i * t_len + t] - theta, beta);
                du[i] = ds * surr + alpha * du_next[i];
            }
            let x_row = &ex.frames[t * n_in..(t + 1) * n_in];
            for i in 0..h {
                let dui = du[i];
                let dwin_row = &mut dwin[i * n_in..(i + 1) * n_in];
                for j in 0..n_in {
                    dwin_row[j] += dui * x_row[j];
                }
                if recurrent && t > 0 {
                    let dwrec_row = &mut dwrec[i * h..(i + 1) * h];
                    for k in 0..h {
                        dwrec_row[k] += dui * cache.s[k * t_len + (t - 1)];
                    }
                }
            }
            du_next = du;
        }
        for (w, dw) in self.arch.win.iter_mut().zip(dwin.iter()) {
            *w -= self.lr * *dw + self.lambda * *w;
        }
        if recurrent {
            for (w, dw) in self.arch.wrec.iter_mut().zip(dwrec.iter()) {
                *w -= self.lr * *dw + self.lambda * *w;
            }
        }
        for (w, dw) in self.arch.wout.iter_mut().zip(dwout.iter()) {
            *w -= self.lr * *dw + self.lambda * *w;
        }
        self.arch.by -= self.lr * dby;
    }
}

/// 2. Broadcast ±1 three-factor local arm on [`RuntimeMatchedArch`].
#[derive(Clone, Debug)]
pub struct RuntimeMatchedLocal {
    pub arch: RuntimeMatchedArch,
    eta: f32,
    lambda: f32,
    rng: Rng,
}

impl RuntimeMatchedLocal {
    pub fn new(spec: &HeadroomTrainSpec, seed: u64) -> Self {
        Self {
            arch: RuntimeMatchedArch::new(
                spec.n_in,
                spec.timesteps,
                spec.hidden,
                spec.forward,
                spec.beta,
                spec.in_scale,
                seed,
            ),
            eta: spec.lr,
            lambda: spec.lambda,
            rng: Rng::new(seed ^ 0x3FAC_7012_0000_00F1),
        }
    }

    pub fn train_and_evaluate(
        &mut self,
        epochs: usize,
        train: &[RuntimeTemporalExample],
        test: &[RuntimeTemporalExample],
    ) -> RuntimeArmEval {
        assert!(!train.is_empty(), "RuntimeMatchedLocal needs train data");
        assert!(!test.is_empty(), "RuntimeMatchedLocal needs test data");
        for _ in 0..epochs {
            for ex in train {
                self.local_step(ex);
            }
        }
        self.arch.evaluate(HEADROOM_LOCAL_LABEL, test)
    }

    fn local_step(&mut self, ex: &RuntimeTemporalExample) {
        let h = self.arch.hidden;
        let t_len = self.arch.timesteps;
        let n_in = self.arch.n_in;
        let alpha = self.arch.alpha;
        let beta = self.arch.beta;
        let theta = THETA_REST;
        let recurrent = self.arch.forward.is_recurrent();
        let cache = self.arch.forward(ex);

        let p = sigmoid(cache.logit);
        let a = if self.rng.next_f32() < p { 1.0f32 } else { 0.0 };
        let reward = if (a - ex.label).abs() < 0.5 {
            1.0f32
        } else {
            -1.0
        };
        let m = reward;

        let mut e_in = vec![0.0f32; h * n_in];
        let mut e_rec = vec![0.0f32; if recurrent { h * h } else { 0 }];
        for i in 0..h {
            let e_row = &mut e_in[i * n_in..(i + 1) * n_in];
            let mut erow = if recurrent {
                vec![0.0f32; h]
            } else {
                Vec::new()
            };
            for t in 0..t_len {
                let surr = surrogate(cache.u[i * t_len + t] - theta, beta);
                let x_row = &ex.frames[t * n_in..(t + 1) * n_in];
                for j in 0..n_in {
                    e_row[j] = alpha * e_row[j] + surr * x_row[j];
                }
                if recurrent {
                    for k in 0..h {
                        let pre = if t > 0 {
                            cache.s[k * t_len + (t - 1)]
                        } else {
                            0.0
                        };
                        erow[k] = alpha * erow[k] + surr * pre;
                    }
                }
            }
            if recurrent {
                e_rec[i * h..(i + 1) * h].copy_from_slice(&erow);
            }
        }

        let eta = self.eta;
        let lam = self.lambda;
        let e_out_scale = a - p;
        for i in 0..h {
            let e_out = e_out_scale * cache.rates[i];
            let w = &mut self.arch.wout[i];
            *w += eta * m * e_out - lam * *w;
        }
        self.arch.by += eta * m * e_out_scale;

        for (w, e) in self.arch.win.iter_mut().zip(e_in.iter()) {
            *w += eta * m * *e - lam * *w;
        }
        if recurrent {
            for (w, e) in self.arch.wrec.iter_mut().zip(e_rec.iter()) {
                *w += eta * m * *e - lam * *w;
            }
        }
    }
}

/// 3. Broadcast-graded supervised error arm on [`RuntimeMatchedArch`].
#[derive(Clone, Debug)]
pub struct RuntimeMatchedBroadcastErr {
    pub arch: RuntimeMatchedArch,
    eta: f32,
    lambda: f32,
    batch_size: usize,
    rng: Rng,
}

impl RuntimeMatchedBroadcastErr {
    pub fn new(spec: &HeadroomTrainSpec, seed: u64) -> Self {
        Self {
            arch: RuntimeMatchedArch::new(
                spec.n_in,
                spec.timesteps,
                spec.hidden,
                spec.forward,
                spec.beta,
                spec.in_scale,
                seed,
            ),
            eta: spec.lr,
            lambda: spec.lambda,
            batch_size: spec.batch_size.max(1),
            rng: Rng::new(seed ^ 0xBC05_7012_0000_00F1),
        }
    }

    pub fn train_and_evaluate(
        &mut self,
        epochs: usize,
        train: &[RuntimeTemporalExample],
        test: &[RuntimeTemporalExample],
    ) -> RuntimeArmEval {
        assert!(!train.is_empty(), "RuntimeMatchedBroadcastErr needs train");
        assert!(!test.is_empty(), "RuntimeMatchedBroadcastErr needs test");
        train_graded_minibatches(
            &mut self.arch,
            &mut self.rng,
            epochs,
            train,
            self.eta,
            self.lambda,
            self.batch_size,
            None,
        );
        self.arch.evaluate(HEADROOM_BROADCAST_ERR_LABEL, test)
    }
}

/// 4. Graded DFA arm (supervised error × frozen random `B_i`) on [`RuntimeMatchedArch`].
#[derive(Clone, Debug)]
pub struct RuntimeMatchedDfa {
    pub arch: RuntimeMatchedArch,
    feedback: Vec<f32>,
    eta: f32,
    lambda: f32,
    batch_size: usize,
    rng: Rng,
}

impl RuntimeMatchedDfa {
    pub fn new(spec: &HeadroomTrainSpec, seed: u64) -> Self {
        let mut frng = Rng::new(seed ^ 0x00DF_A0C1_ED17);
        let feedback: Vec<f32> = (0..spec.hidden)
            .map(|_| frng.next_f32() * 2.0 - 1.0)
            .collect();
        Self {
            arch: RuntimeMatchedArch::new(
                spec.n_in,
                spec.timesteps,
                spec.hidden,
                spec.forward,
                spec.beta,
                spec.in_scale,
                seed,
            ),
            feedback,
            eta: spec.lr,
            lambda: spec.lambda,
            batch_size: spec.batch_size.max(1),
            rng: Rng::new(seed ^ 0xDFA0_7012_0000_00F1),
        }
    }

    pub fn train_and_evaluate(
        &mut self,
        epochs: usize,
        train: &[RuntimeTemporalExample],
        test: &[RuntimeTemporalExample],
    ) -> RuntimeArmEval {
        assert!(!train.is_empty(), "RuntimeMatchedDfa needs train");
        assert!(!test.is_empty(), "RuntimeMatchedDfa needs test");
        let fb = self.feedback.clone();
        train_graded_minibatches(
            &mut self.arch,
            &mut self.rng,
            epochs,
            train,
            self.eta,
            self.lambda,
            self.batch_size,
            Some(fb.as_slice()),
        );
        self.arch.evaluate(HEADROOM_DFA_LABEL, test)
    }
}

/// 5. REINFORCE × frozen `B_i` arm on [`RuntimeMatchedArch`].
#[derive(Clone, Debug)]
pub struct RuntimeMatchedRlReinforceFb {
    pub arch: RuntimeMatchedArch,
    feedback: Vec<f32>,
    eta: f32,
    lambda: f32,
    batch_size: usize,
    rng: Rng,
}

impl RuntimeMatchedRlReinforceFb {
    pub fn new(spec: &HeadroomTrainSpec, seed: u64) -> Self {
        let fb = ReinforceFeedback::new(spec.hidden, seed);
        Self {
            arch: RuntimeMatchedArch::new(
                spec.n_in,
                spec.timesteps,
                spec.hidden,
                spec.forward,
                spec.beta,
                spec.in_scale,
                seed,
            ),
            feedback: fb.weights().to_vec(),
            eta: spec.lr,
            lambda: spec.lambda,
            batch_size: spec.batch_size.max(1),
            rng: Rng::new(seed ^ 0x00FB_A0C1_ED17_u64),
        }
    }

    pub fn train_and_evaluate(
        &mut self,
        epochs: usize,
        train: &[RuntimeTemporalExample],
        test: &[RuntimeTemporalExample],
    ) -> RuntimeArmEval {
        assert!(!train.is_empty(), "RuntimeMatchedRlReinforceFb needs train");
        assert!(!test.is_empty(), "RuntimeMatchedRlReinforceFb needs test");
        let n = train.len();
        let mut order: Vec<usize> = (0..n).collect();
        let fb = self.feedback.clone();
        for _ in 0..epochs {
            shuffle_indices(&mut self.rng, &mut order);
            let mut start = 0;
            while start < n {
                let end = (start + self.batch_size).min(n);
                apply_rl_fb_batch(
                    &mut self.arch,
                    &mut self.rng,
                    train,
                    &order[start..end],
                    self.eta,
                    self.lambda,
                    &fb,
                );
                start = end;
            }
        }
        self.arch.evaluate(HEADROOM_RL_FB_LABEL, test)
    }
}

/// 6. Discrete EventProp spike-adjoint arm on [`RuntimeMatchedArch`].
#[derive(Clone, Debug)]
pub struct RuntimeMatchedEventProp {
    pub arch: RuntimeMatchedArch,
    lr: f32,
    lambda: f32,
}

impl RuntimeMatchedEventProp {
    pub fn new(spec: &HeadroomTrainSpec, seed: u64) -> Self {
        Self {
            arch: RuntimeMatchedArch::new(
                spec.n_in,
                spec.timesteps,
                spec.hidden,
                spec.forward,
                spec.beta,
                spec.in_scale,
                seed,
            ),
            lr: spec.lr,
            lambda: spec.lambda,
        }
    }

    pub fn train_and_evaluate(
        &mut self,
        epochs: usize,
        train: &[RuntimeTemporalExample],
        test: &[RuntimeTemporalExample],
    ) -> RuntimeArmEval {
        assert!(!train.is_empty(), "RuntimeMatchedEventProp needs train");
        assert!(!test.is_empty(), "RuntimeMatchedEventProp needs test");
        for _ in 0..epochs {
            for ex in train {
                let cache = self.arch.forward(ex);
                let dlogit = sigmoid(cache.logit) - ex.label;
                self.eventprop_step(ex, &cache, dlogit);
            }
        }
        self.arch.evaluate(HEADROOM_EVENTPROP_LABEL, test)
    }

    fn eventprop_step(
        &mut self,
        ex: &RuntimeTemporalExample,
        cache: &RuntimeForwardCache,
        dlogit: f32,
    ) {
        let h = self.arch.hidden;
        let t_len = self.arch.timesteps;
        let n_in = self.arch.n_in;
        let theta = THETA_REST;
        let alpha = self.arch.alpha;
        let recurrent = self.arch.forward.is_recurrent();

        let mut dwin = vec![0.0f32; h * n_in];
        let mut dwrec = vec![0.0f32; h * h];
        let mut dwout = vec![0.0f32; h];
        let dby = dlogit;
        let mut g_r = vec![0.0f32; h];
        for i in 0..h {
            dwout[i] = dlogit * cache.rates[i];
            g_r[i] = dlogit * self.arch.wout[i];
        }
        let mut du_next = vec![0.0f32; h];
        for t in (0..t_len).rev() {
            let mut du = vec![0.0f32; h];
            for i in 0..h {
                let mut ds = g_r[i] - du_next[i];
                if recurrent {
                    for m in 0..h {
                        ds += du_next[m] * self.arch.wrec[m * h + i];
                    }
                }
                let spiked = cache.s[i * t_len + t] > 0.5;
                if spiked {
                    let u_prev = if t > 0 {
                        cache.u[i * t_len + (t - 1)]
                    } else {
                        V_RESET
                    };
                    let s_prev = if t > 0 {
                        cache.s[i * t_len + (t - 1)]
                    } else {
                        0.0
                    };
                    let i_eff = cache.u[i * t_len + t] - alpha * u_prev + theta * s_prev;
                    let jump = (1.0 / i_eff.abs().max(EVENTPROP_UDOT_EPS)).min(EVENTPROP_JUMP_MAX);
                    du[i] = ds * jump + alpha * du_next[i];
                } else {
                    du[i] = alpha * du_next[i];
                }
            }
            let x_row = &ex.frames[t * n_in..(t + 1) * n_in];
            for i in 0..h {
                let dui = du[i];
                let dwin_row = &mut dwin[i * n_in..(i + 1) * n_in];
                for j in 0..n_in {
                    dwin_row[j] += dui * x_row[j];
                }
                if recurrent && t > 0 {
                    let dwrec_row = &mut dwrec[i * h..(i + 1) * h];
                    for k in 0..h {
                        dwrec_row[k] += dui * cache.s[k * t_len + (t - 1)];
                    }
                }
            }
            du_next = du;
        }
        for (w, dw) in self.arch.win.iter_mut().zip(dwin.iter()) {
            *w -= self.lr * *dw + self.lambda * *w;
        }
        if recurrent {
            for (w, dw) in self.arch.wrec.iter_mut().zip(dwrec.iter()) {
                *w -= self.lr * *dw + self.lambda * *w;
            }
        }
        for (w, dw) in self.arch.wout.iter_mut().zip(dwout.iter()) {
            *w -= self.lr * *dw + self.lambda * *w;
        }
        self.arch.by -= self.lr * dby;
    }
}

/// 7. E1.1 Graded RPE Critic arm on [`RuntimeMatchedArch`].
#[derive(Clone, Debug)]
pub struct RuntimeMatchedRlRpe {
    pub arch: RuntimeMatchedArch,
    critic: LearnedRpeCritic,
    eta: f32,
    lambda: f32,
    batch_size: usize,
    rng: Rng,
}

impl RuntimeMatchedRlRpe {
    pub fn new(spec: &HeadroomTrainSpec, eta_v: f32, seed: u64) -> Self {
        Self {
            arch: RuntimeMatchedArch::new(
                spec.n_in,
                spec.timesteps,
                spec.hidden,
                spec.forward,
                spec.beta,
                spec.in_scale,
                seed,
            ),
            critic: LearnedRpeCritic::new(spec.hidden, eta_v),
            eta: spec.lr,
            lambda: spec.lambda,
            batch_size: spec.batch_size.max(1),
            rng: Rng::new(seed ^ 0x0012_E0C1_ED17_u64),
        }
    }

    pub fn train_and_evaluate(
        &mut self,
        epochs: usize,
        train: &[RuntimeTemporalExample],
        test: &[RuntimeTemporalExample],
    ) -> RuntimeArmEval {
        assert!(!train.is_empty(), "RuntimeMatchedRlRpe needs train");
        assert!(!test.is_empty(), "RuntimeMatchedRlRpe needs test");
        let n = train.len();
        let mut order: Vec<usize> = (0..n).collect();
        for _ in 0..epochs {
            shuffle_indices(&mut self.rng, &mut order);
            let mut start = 0;
            while start < n {
                let end = (start + self.batch_size).min(n);
                apply_rpe_batch(
                    &mut self.arch,
                    &mut self.critic,
                    &mut self.rng,
                    train,
                    &order[start..end],
                    self.eta,
                    self.lambda,
                );
                start = end;
            }
        }
        self.arch.evaluate(HEADROOM_RPE_CRITIC_LABEL, test)
    }
}

/// 8. E1.3 Online Learned Feedback Alignment arm on [`RuntimeMatchedArch`].
#[derive(Clone, Debug)]
pub struct RuntimeMatchedRlLearnedFb {
    pub arch: RuntimeMatchedArch,
    feedback: LearnedReinforceFeedback,
    eta: f32,
    lambda: f32,
    batch_size: usize,
    rng: Rng,
}

impl RuntimeMatchedRlLearnedFb {
    pub fn new(spec: &HeadroomTrainSpec, eta_b: f32, seed: u64) -> Self {
        Self {
            arch: RuntimeMatchedArch::new(
                spec.n_in,
                spec.timesteps,
                spec.hidden,
                spec.forward,
                spec.beta,
                spec.in_scale,
                seed,
            ),
            feedback: LearnedReinforceFeedback::new(spec.hidden, seed, eta_b),
            eta: spec.lr,
            lambda: spec.lambda,
            batch_size: spec.batch_size.max(1),
            rng: Rng::new(seed ^ 0x0034_B0C1_ED17_u64),
        }
    }

    pub fn train_and_evaluate(
        &mut self,
        epochs: usize,
        train: &[RuntimeTemporalExample],
        test: &[RuntimeTemporalExample],
    ) -> RuntimeArmEval {
        assert!(!train.is_empty(), "RuntimeMatchedRlLearnedFb needs train");
        assert!(!test.is_empty(), "RuntimeMatchedRlLearnedFb needs test");
        let n = train.len();
        let mut order: Vec<usize> = (0..n).collect();
        for _ in 0..epochs {
            shuffle_indices(&mut self.rng, &mut order);
            let mut start = 0;
            while start < n {
                let end = (start + self.batch_size).min(n);
                apply_learned_fb_batch(
                    &mut self.arch,
                    &mut self.feedback,
                    &mut self.rng,
                    train,
                    &order[start..end],
                    self.eta,
                    self.lambda,
                );
                start = end;
            }
        }
        self.arch.evaluate(HEADROOM_LEARNED_FB_LABEL, test)
    }
}

#[allow(clippy::too_many_arguments)]
fn train_graded_minibatches(
    arch: &mut RuntimeMatchedArch,
    rng: &mut Rng,
    epochs: usize,
    train: &[RuntimeTemporalExample],
    eta: f32,
    lambda: f32,
    batch_size: usize,
    feedback: Option<&[f32]>,
) {
    let n = train.len();
    let mut order: Vec<usize> = (0..n).collect();
    for _ in 0..epochs {
        shuffle_indices(rng, &mut order);
        let mut start = 0;
        while start < n {
            let end = (start + batch_size).min(n);
            apply_graded_batch(arch, train, &order[start..end], eta, lambda, feedback);
            start = end;
        }
    }
}

fn apply_graded_batch(
    arch: &mut RuntimeMatchedArch,
    train: &[RuntimeTemporalExample],
    indices: &[usize],
    eta: f32,
    lambda: f32,
    feedback: Option<&[f32]>,
) {
    let h = arch.hidden;
    let n_in = arch.n_in;
    let nb = indices.len().max(1) as f32;

    let mut dwin = vec![0.0f32; h * n_in];
    let mut dwout = vec![0.0f32; h];
    let mut dby = 0.0f32;

    for &idx in indices {
        let ex = &train[idx];
        let cache = arch.forward(ex);
        let p = sigmoid(cache.logit);
        let d = p - ex.label;
        let teach = -d;

        for i in 0..h {
            dwout[i] += d * cache.rates[i];
        }
        dby += d;

        let e_in = eligibility_in(arch, ex, &cache);
        for i in 0..h {
            let m = if let Some(fb) = feedback {
                fb[i] * teach
            } else {
                teach
            };
            let dwin_row = &mut dwin[i * n_in..(i + 1) * n_in];
            let e_row = &e_in[i * n_in..(i + 1) * n_in];
            for j in 0..n_in {
                dwin_row[j] += m * e_row[j];
            }
        }
    }

    for i in 0..h {
        let w = &mut arch.wout[i];
        *w -= eta * (dwout[i] / nb) + lambda * *w;
    }
    arch.by -= eta * (dby / nb);
    for i in 0..h * n_in {
        let w = &mut arch.win[i];
        *w += eta * (dwin[i] / nb) - lambda * *w;
    }
}

fn apply_rl_fb_batch(
    arch: &mut RuntimeMatchedArch,
    rng: &mut Rng,
    train: &[RuntimeTemporalExample],
    indices: &[usize],
    eta: f32,
    lambda: f32,
    feedback: &[f32],
) {
    let h = arch.hidden;
    let n_in = arch.n_in;
    let nb = indices.len().max(1) as f32;

    let mut dwin = vec![0.0f32; h * n_in];
    let mut dwout = vec![0.0f32; h];
    let mut dby = 0.0f32;

    for &idx in indices {
        let ex = &train[idx];
        let cache = arch.forward(ex);
        let p = sigmoid(cache.logit);
        let a = if rng.next_f32() < p { 1.0f32 } else { 0.0 };
        let r = if (a - ex.label).abs() < 0.5 {
            1.0f32
        } else {
            -1.0
        };
        let reinforce = r * (a - p);

        for i in 0..h {
            dwout[i] += reinforce * cache.rates[i];
        }
        dby += reinforce;

        let e_in = eligibility_in(arch, ex, &cache);
        for i in 0..h {
            let m = feedback[i] * reinforce;
            let dwin_row = &mut dwin[i * n_in..(i + 1) * n_in];
            let e_row = &e_in[i * n_in..(i + 1) * n_in];
            for j in 0..n_in {
                dwin_row[j] += m * e_row[j];
            }
        }
    }

    for i in 0..h {
        let w = &mut arch.wout[i];
        *w += eta * (dwout[i] / nb) - lambda * *w;
    }
    arch.by += eta * (dby / nb);
    for i in 0..h * n_in {
        let w = &mut arch.win[i];
        *w += eta * (dwin[i] / nb) - lambda * *w;
    }
}

fn apply_rpe_batch(
    arch: &mut RuntimeMatchedArch,
    critic: &mut LearnedRpeCritic,
    rng: &mut Rng,
    train: &[RuntimeTemporalExample],
    indices: &[usize],
    eta: f32,
    lambda: f32,
) {
    let h = arch.hidden;
    let n_in = arch.n_in;
    let nb = indices.len().max(1) as f32;

    let mut dwin = vec![0.0f32; h * n_in];
    let mut dwout = vec![0.0f32; h];
    let mut dby = 0.0f32;

    for &idx in indices {
        let ex = &train[idx];
        let cache = arch.forward(ex);
        let p = sigmoid(cache.logit);
        let a = if rng.next_f32() < p { 1.0f32 } else { 0.0 };
        let r = if (a - ex.label).abs() < 0.5 {
            1.0f32
        } else {
            -1.0
        };
        let reinforce = r * (a - p);

        for i in 0..h {
            dwout[i] += reinforce * cache.rates[i];
        }
        dby += reinforce;

        let rpe = critic.rpe_and_update(r, &cache.rates);
        let e_in = eligibility_in(arch, ex, &cache);
        for i in 0..h {
            let dwin_row = &mut dwin[i * n_in..(i + 1) * n_in];
            let e_row = &e_in[i * n_in..(i + 1) * n_in];
            for j in 0..n_in {
                dwin_row[j] += rpe * e_row[j];
            }
        }
    }

    for i in 0..h {
        let w = &mut arch.wout[i];
        *w += eta * (dwout[i] / nb) - lambda * *w;
    }
    arch.by += eta * (dby / nb);
    for i in 0..h * n_in {
        let w = &mut arch.win[i];
        *w += eta * (dwin[i] / nb) - lambda * *w;
    }
}

fn apply_learned_fb_batch(
    arch: &mut RuntimeMatchedArch,
    feedback: &mut LearnedReinforceFeedback,
    rng: &mut Rng,
    train: &[RuntimeTemporalExample],
    indices: &[usize],
    eta: f32,
    lambda: f32,
) {
    let h = arch.hidden;
    let n_in = arch.n_in;
    let nb = indices.len().max(1) as f32;

    let mut dwin = vec![0.0f32; h * n_in];
    let mut dwout = vec![0.0f32; h];
    let mut dby = 0.0f32;

    for &idx in indices {
        let ex = &train[idx];
        let cache = arch.forward(ex);
        let p = sigmoid(cache.logit);
        let a = if rng.next_f32() < p { 1.0f32 } else { 0.0 };
        let r = if (a - ex.label).abs() < 0.5 {
            1.0f32
        } else {
            -1.0
        };
        let reinforce = r * (a - p);

        for i in 0..h {
            dwout[i] += reinforce * cache.rates[i];
        }
        dby += reinforce;

        let credit = feedback.credit(reinforce);
        feedback.update(reinforce, &cache.rates);
        let e_in = eligibility_in(arch, ex, &cache);
        for i in 0..h {
            let m = credit.for_post(i as u32);
            let dwin_row = &mut dwin[i * n_in..(i + 1) * n_in];
            let e_row = &e_in[i * n_in..(i + 1) * n_in];
            for j in 0..n_in {
                dwin_row[j] += m * e_row[j];
            }
        }
    }

    for i in 0..h {
        let w = &mut arch.wout[i];
        *w += eta * (dwout[i] / nb) - lambda * *w;
    }
    arch.by += eta * (dby / nb);
    for i in 0..h * n_in {
        let w = &mut arch.win[i];
        *w += eta * (dwin[i] / nb) - lambda * *w;
    }
}

fn eligibility_in(
    arch: &RuntimeMatchedArch,
    ex: &RuntimeTemporalExample,
    cache: &RuntimeForwardCache,
) -> Vec<f32> {
    let h = arch.hidden;
    let t_len = arch.timesteps;
    let n_in = arch.n_in;
    let alpha = arch.alpha;
    let beta = arch.beta;
    let theta = THETA_REST;
    let mut e_in = vec![0.0f32; h * n_in];
    for i in 0..h {
        let e_row = &mut e_in[i * n_in..(i + 1) * n_in];
        for t in 0..t_len {
            let surr = surrogate(cache.u[i * t_len + t] - theta, beta);
            let x_row = &ex.frames[t * n_in..(t + 1) * n_in];
            for j in 0..n_in {
                e_row[j] = alpha * e_row[j] + surr * x_row[j];
            }
        }
    }
    e_in
}

#[inline]
fn shuffle_indices(rng: &mut Rng, order: &mut [usize]) {
    let n = order.len();
    for i in (1..n).rev() {
        let j = rng.gen_index(i + 1);
        order.swap(i, j);
    }
}

#[inline]
fn surrogate(u_minus_theta: f32, beta: f32) -> f32 {
    let d = 1.0 + beta * u_minus_theta.abs();
    1.0 / (d * d)
}

#[inline]
fn sigmoid(z: f32) -> f32 {
    1.0 / (1.0 + (-z).exp())
}

#[inline]
fn bce(p: f32, y: f32) -> f32 {
    let pc = p.clamp(1e-6, 1.0 - 1e-6);
    -(y * pc.ln() + (1.0 - y) * (1.0 - pc).ln())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bptt_baseline::{GradientExample, REFERENCE_SEQUENCE_LEN};
    use crate::matched_dfa_baseline::{MatchedBroadcastErr, MatchedDfa};
    use crate::matched_eventprop_baseline::MatchedEventProp;
    use crate::matched_local_baseline::{MatchedGradient, MatchedLocal};
    use crate::matched_rl_baseline::MatchedRlReinforceFb;

    fn make_legacy_and_runtime(
        n: usize,
        seed: u64,
    ) -> (Vec<GradientExample>, Vec<RuntimeTemporalExample>) {
        let mut rng = Rng::new(seed);
        let mut legacy = Vec::with_capacity(n);
        let mut runtime = Vec::with_capacity(n);
        for i in 0..n {
            let mut x1 = [0.0f32; REFERENCE_SEQUENCE_LEN];
            let mut x2 = [0.0f32; REFERENCE_SEQUENCE_LEN];
            let positive = (i & 1) == 0;
            let (t0, t1) = if positive {
                let lag = rng.gen_index(2);
                let a = rng.gen_index(REFERENCE_SEQUENCE_LEN - lag);
                (a, a + lag)
            } else {
                let lag = 2 + rng.gen_index(REFERENCE_SEQUENCE_LEN - 2);
                let a = rng.gen_index(REFERENCE_SEQUENCE_LEN - lag);
                (a, a + lag)
            };
            x1[t0] = 0.95;
            x2[t1] = 0.95;
            let y = if positive { 1.0 } else { 0.0 };
            legacy.push((x1, x2, y));
            let mut frames = vec![0.0f32; REFERENCE_SEQUENCE_LEN * 2];
            for t in 0..REFERENCE_SEQUENCE_LEN {
                frames[t * 2] = x1[t];
                frames[t * 2 + 1] = x2[t];
            }
            runtime.push(RuntimeTemporalExample::new(
                frames,
                REFERENCE_SEQUENCE_LEN,
                2,
                y,
            ));
        }
        (legacy, runtime)
    }

    #[test]
    fn runtime_arms_match_legacy_n2_t8_reference() {
        let (leg_train, rt_train) = make_legacy_and_runtime(40, 101);
        let (leg_test, rt_test) = make_legacy_and_runtime(20, 202);
        let hidden = 16;
        let epochs = 10;
        let seed = 777;
        let tol = 1e-5;

        for forward in [MatchedForward::FeedForward, MatchedForward::Recurrent] {
            let spec = HeadroomTrainSpec {
                n_in: 2,
                timesteps: REFERENCE_SEQUENCE_LEN,
                hidden,
                forward,
                lr: 0.05,
                lambda: 0.0,
                epochs,
                batch_size: DEFAULT_HEADROOM_BATCH,
                beta: DEFAULT_MATCHED_BETA,
                in_scale: MATCHED_INPUT_SCALE,
            };

            // Initial forward pass is identical on both graphs.
            let leg_arch = crate::MatchedArch::on(forward, hidden, DEFAULT_MATCHED_BETA, seed);
            let rt_arch = RuntimeMatchedArch::new(
                2,
                REFERENCE_SEQUENCE_LEN,
                hidden,
                forward,
                DEFAULT_MATCHED_BETA,
                MATCHED_INPUT_SCALE,
                seed,
            );
            for ((x1, x2, _), rt_ex) in leg_test.iter().zip(rt_test.iter()) {
                let c_leg = leg_arch.forward(x1, x2);
                let c_rt = rt_arch.forward(rt_ex);
                assert!(
                    (c_leg.logit - c_rt.logit).abs() <= tol,
                    "init forward logit mismatch on {:?}: leg={} rt={}",
                    forward,
                    c_leg.logit,
                    c_rt.logit
                );
            }

            // On FeedForward, legacy MatchedGradient/MatchedLocal/MatchedEventProp
            // do not freeze wrec during training (they only zero-init it), whereas
            // RuntimeMatchedArch keeps FeedForward strictly feed-forward.
            if forward == MatchedForward::Recurrent {
                let leg_g = MatchedGradient::on(forward, hidden, 0.05, DEFAULT_MATCHED_BETA, seed)
                    .train_and_evaluate(epochs, &leg_train, &leg_test);
                let rt_g = run_headroom_arm(
                    HeadroomArm::SuperSpikeBptt,
                    &spec,
                    seed,
                    &rt_train,
                    &rt_test,
                );
                assert!(
                    (leg_g.accuracy - rt_g.accuracy).abs() <= tol
                        && (leg_g.loss - rt_g.loss).abs() <= tol,
                    "BPTT parity mismatch on {:?}: leg=({}, {}) rt=({}, {})",
                    forward,
                    leg_g.accuracy,
                    leg_g.loss,
                    rt_g.accuracy,
                    rt_g.loss
                );

                let leg_l =
                    MatchedLocal::on(forward, hidden, 0.05, 0.0, DEFAULT_MATCHED_BETA, seed)
                        .train_and_evaluate(epochs, &leg_train, &leg_test);
                let rt_l =
                    run_headroom_arm(HeadroomArm::BroadcastPm1, &spec, seed, &rt_train, &rt_test);
                assert!(
                    (leg_l.accuracy - rt_l.accuracy).abs() <= tol
                        && (leg_l.loss - rt_l.loss).abs() <= tol,
                    "Local parity mismatch on {:?}: leg=({}, {}) rt=({}, {})",
                    forward,
                    leg_l.accuracy,
                    leg_l.loss,
                    rt_l.accuracy,
                    rt_l.loss
                );

                let leg_ep =
                    MatchedEventProp::on(forward, hidden, 0.05, DEFAULT_MATCHED_BETA, seed)
                        .train_and_evaluate(epochs, &leg_train, &leg_test);
                let rt_ep = run_headroom_arm(
                    HeadroomArm::DiscreteEventProp,
                    &spec,
                    seed,
                    &rt_train,
                    &rt_test,
                );
                assert!(
                    (leg_ep.accuracy - rt_ep.accuracy).abs() <= tol
                        && (leg_ep.loss - rt_ep.loss).abs() <= tol,
                    "EventProp parity mismatch on {:?}: leg=({}, {}) rt=({}, {})",
                    forward,
                    leg_ep.accuracy,
                    leg_ep.loss,
                    rt_ep.accuracy,
                    rt_ep.loss
                );
            }

            let leg_d = MatchedDfa::on(forward, hidden, 0.05, 0.0, DEFAULT_MATCHED_BETA, seed)
                .train_and_evaluate(epochs, &leg_train, &leg_test);
            let rt_d = run_headroom_arm(HeadroomArm::GradedDfa, &spec, seed, &rt_train, &rt_test);
            assert!(
                (leg_d.accuracy - rt_d.accuracy).abs() <= tol
                    && (leg_d.loss - rt_d.loss).abs() <= tol,
                "DFA parity mismatch on {:?}: leg=({}, {}) rt=({}, {})",
                forward,
                leg_d.accuracy,
                leg_d.loss,
                rt_d.accuracy,
                rt_d.loss
            );

            let leg_b =
                MatchedBroadcastErr::on(forward, hidden, 0.05, 0.0, DEFAULT_MATCHED_BETA, seed)
                    .train_and_evaluate(epochs, &leg_train, &leg_test);
            let rt_b = run_headroom_arm(
                HeadroomArm::BroadcastGraded,
                &spec,
                seed,
                &rt_train,
                &rt_test,
            );
            assert!(
                (leg_b.accuracy - rt_b.accuracy).abs() <= tol
                    && (leg_b.loss - rt_b.loss).abs() <= tol,
                "BroadcastGraded parity mismatch on {:?}: leg=({}, {}) rt=({}, {})",
                forward,
                leg_b.accuracy,
                leg_b.loss,
                rt_b.accuracy,
                rt_b.loss
            );

            let leg_rl =
                MatchedRlReinforceFb::on(forward, hidden, 0.05, 0.0, DEFAULT_MATCHED_BETA, seed)
                    .train_and_evaluate(epochs, &leg_train, &leg_test);
            let rt_rl = run_headroom_arm(
                HeadroomArm::ReinforceFrozenB,
                &spec,
                seed,
                &rt_train,
                &rt_test,
            );
            assert!(
                (leg_rl.accuracy - rt_rl.accuracy).abs() <= tol
                    && (leg_rl.loss - rt_rl.loss).abs() <= tol,
                "RL-FB parity mismatch on {:?}: leg=({}, {}) rt=({}, {})",
                forward,
                leg_rl.accuracy,
                leg_rl.loss,
                rt_rl.accuracy,
                rt_rl.loss
            );
        }
    }

    #[test]
    fn all_eight_runtime_arms_are_deterministic_gc3() {
        let mut rng = Rng::new(55);
        let n_in = 12;
        let timesteps = 16;
        let make_split = |rng: &mut Rng, n: usize| -> Vec<RuntimeTemporalExample> {
            (0..n)
                .map(|i| {
                    let mut frames = vec![0.0f32; timesteps * n_in];
                    let pos = (i & 1) == 0;
                    let t0 = rng.gen_index(timesteps - 4);
                    let t1 = if pos { t0 + 1 } else { t0 + 4 };
                    frames[t0 * n_in] = 0.95;
                    frames[t1 * n_in + 1] = 0.95;
                    for _ in 0..8 {
                        let t = rng.gen_index(timesteps);
                        let c = 2 + rng.gen_index(n_in - 2);
                        frames[t * n_in + c] = 0.95;
                    }
                    RuntimeTemporalExample::new(
                        frames,
                        timesteps,
                        n_in,
                        if pos { 1.0 } else { 0.0 },
                    )
                })
                .collect()
        };
        let train = make_split(&mut rng, 40);
        let test = make_split(&mut rng, 20);
        let spec = HeadroomTrainSpec {
            n_in,
            timesteps,
            hidden: 16,
            forward: MatchedForward::Recurrent,
            lr: 0.03,
            lambda: 0.0005,
            epochs: 4,
            batch_size: 10,
            beta: DEFAULT_MATCHED_BETA,
            in_scale: HeadroomTrainSpec::default_in_scale(n_in),
        };
        for arm in HeadroomArm::ALL_ARMS {
            let a = run_headroom_arm(arm, &spec, 1234, &train, &test);
            let b = run_headroom_arm(arm, &spec, 1234, &train, &test);
            assert_eq!(a, b, "non-deterministic arm {:?}", arm);
            assert!(a.activity_sparsity.is_finite() && a.activity_sparsity >= 0.0);
        }
    }
}
