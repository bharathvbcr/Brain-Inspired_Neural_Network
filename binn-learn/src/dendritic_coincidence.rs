//! Multi-compartment dendritic coincidence with local contrastive eligibility.
//!
//! Uses BINN's native `K = 4` multi-compartment [`Cell`] dynamics with
//! heterogeneous compartment time constants `tau_d`, local dendritic plateau
//! gating (`PLATEAU_THRESHOLD`), plateau-gated asymmetric STDP eligibility
//! ([`PlateauGatedEligibility`]), and local contrastive trace alignment routed
//! through [`PostSynapticCredit`] and [`MarginScaledCredit`].
//!
//! Strictly local and event-driven (GC1/GC2/GC3/GC6 compliant): zero autograd,
//! zero global error transport, zero hidden-to-hidden recurrence, zero `unsafe`.

use binn_core::Rng;
use binn_engine::{Cell, CellId, Synapse, DEFAULT_TAU_D, DEFAULT_TAU_M, K, PLATEAU_THRESHOLD};

use crate::credit::{CreditSignal, MarginScaledCredit, PostSynapticCredit};
use crate::eligibility::PlateauGatedEligibility;
use crate::shared_bptt::DenseTemporalExample;

/// Default hidden neuron count chosen so total trainable parameters
/// (`37 * (4 * 32 + 4) + 4 = 4_888`) match a 1-hidden-layer
/// [`crate::SharedTemporalNet`] of width `132` (`132 * (32 + 1 + 4) + 4 = 4_888`)
/// with exact parameter parity.
pub const DENDRITIC_DEFAULT_HIDDEN: usize = 37;

/// Matching [`crate::SharedTemporalNet`] hidden width for exact parameter parity
/// with [`DENDRITIC_DEFAULT_HIDDEN`] at `n_in = 32, n_classes = 4`.
pub const DENDRITIC_MATCHED_BPTT_WIDTH: usize = 132;

/// Base heterogeneous dendritic compartment decay constants `[slow, med, fast, vfast]`.
pub const BASE_TAU_D: [f32; K] = [8.0, 5.0, 2.5, 1.5];

/// Base distal-to-proximal dendritic propagation delays (ticks) for the 4 compartments.
///
/// Distal priming branches (0, 1) carry dendritic cable delays so early motifs
/// arrive at the coincidence zone during late-motif arrival without self-coinciding
/// within a single motif. Proximal fast branches (2, 3) arrive immediately.
pub const BASE_BRANCH_DELAYS: [u64; K] = [12, 5, 1, 1];

/// Configuration for [`DendriticCoincidenceNet`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DendriticCoincidenceConfig {
    /// Input feature dimension (`32` for TemporalOrder).
    pub n_in: usize,
    /// Number of hidden multi-compartment neurons (`37` for exact BPTT parity).
    pub n_hidden: usize,
    /// Number of output classes (`4` for TemporalOrder).
    pub n_classes: usize,
    /// Learning rate for local dendritic and readout updates.
    pub lr: f32,
    /// Dendritic plateau voltage threshold (default [`PLATEAU_THRESHOLD`]).
    pub plateau_threshold: f32,
    /// Spread multiplier applied to slow/medium priming compartment `tau_d`.
    pub tau_d_spread: f32,
    /// Margin width `sigma` for [`MarginScaledCredit`].
    pub sigma: f32,
    /// Nonlinear coupling gain between priming and fast coincidence branches.
    pub priming_gain: f32,
    /// Somatic depolarization injected by a local dendritic plateau.
    pub plateau_drive: f32,
    /// Eligibility trace decay time constant (ticks).
    pub tau_e: f32,
    /// Selective weight decay on active synapses.
    pub weight_decay: f32,
    /// When `false`, disables dendritic plateau gating (causal ablation).
    pub plateau_gating: bool,
    /// When `true`, equalizes all 4 compartment `tau_d` and delays (causal ablation).
    pub uniform_tau_d: bool,
    /// When `true`, deterministically shuffles compartment arrival delays across
    /// ticks per example (causal ablation of compartment delay alignment).
    pub shuffle_compartment_delays: bool,
}

impl Default for DendriticCoincidenceConfig {
    fn default() -> Self {
        Self {
            n_in: 32,
            n_hidden: DENDRITIC_DEFAULT_HIDDEN,
            n_classes: 4,
            lr: 0.03,
            plateau_threshold: PLATEAU_THRESHOLD,
            tau_d_spread: 1.0,
            sigma: 1.0,
            priming_gain: 3.0,
            plateau_drive: 1.15,
            tau_e: 30.0,
            weight_decay: 1e-4,
            plateau_gating: true,
            uniform_tau_d: false,
            shuffle_compartment_delays: false,
        }
    }
}

impl DendriticCoincidenceConfig {
    /// Effective per-branch dendritic decay constants `tau_d_branches`.
    pub fn tau_d_branches(&self) -> [f32; K] {
        if self.uniform_tau_d {
            [DEFAULT_TAU_D; K]
        } else {
            [
                BASE_TAU_D[0] * self.tau_d_spread,
                BASE_TAU_D[1] * self.tau_d_spread,
                BASE_TAU_D[2],
                BASE_TAU_D[3],
            ]
        }
    }

    /// Effective per-branch dendritic propagation delays (ticks).
    ///
    /// Under the `uniform_tau_d` (shuffled/equalized compartment delay) ablation,
    /// all compartment delays collapse to 0 so order/lag asymmetry is removed.
    pub fn branch_delays(&self) -> [u64; K] {
        if self.uniform_tau_d {
            [1; K]
        } else {
            BASE_BRANCH_DELAYS
        }
    }
}

/// Evaluation metrics including mandatory GC7 somatic and plateau sparsity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DendriticEvalSummary {
    /// Classification accuracy in `[0, 1]`.
    pub accuracy: f32,
    /// Number of distinct classes predicted across the evaluated split.
    pub distinct_classes: usize,
    /// Majority predicted class fraction.
    pub majority_fraction: f32,
    /// Mean somatic active fraction (fraction of hidden neurons emitting >= 1 spike).
    pub somatic_active_fraction: f32,
    /// Mean dendritic plateau fraction (fraction of hidden neurons emitting >= 1 plateau).
    pub plateau_fraction: f32,
    /// Mean somatic spike rate per hidden neuron per example.
    pub mean_somatic_rate: f32,
    /// Mean plateau rate per hidden neuron per example.
    pub mean_plateau_rate: f32,
    /// Whether all trainable parameters are finite.
    pub all_finite: bool,
}

/// Forward pass outputs for a single temporal example.
#[derive(Clone, Debug)]
struct ForwardState {
    logits: Vec<f32>,
    prediction: u32,
    somatic_activity: Vec<f32>,
    plateau_activity: Vec<f32>,
    somatic_fired_count: usize,
    plateau_fired_count: usize,
}

/// Multi-compartment dendritic coincidence network with local contrastive eligibility.
#[derive(Clone, Debug)]
pub struct DendriticCoincidenceNet {
    config: DendriticCoincidenceConfig,
    /// Hidden multi-compartment cells (`n_hidden`).
    cells: Vec<Cell>,
    /// Dendritic input synapses laid out as `[h * K * n_in + b * n_in + i]`.
    dend_synapses: Vec<Synapse>,
    /// Readout weights laid out as `[c * n_hidden + h]`.
    readout: Vec<f32>,
    /// Readout biases (`n_classes`).
    readout_bias: Vec<f32>,
    /// Causal EMA of per-class postsynaptic plateau traces `[c * n_hidden + h]`.
    class_plateau_ema: Vec<f32>,
}

impl DendriticCoincidenceNet {
    /// Deterministically construct a new network from `binn_core::Rng`.
    pub fn new(config: DendriticCoincidenceConfig, seed: u64) -> Self {
        assert!(config.n_in > 0 && config.n_hidden > 0 && config.n_classes > 1);
        assert!(config.lr > 0.0 && config.lr.is_finite());
        assert!(config.plateau_threshold > 0.0 && config.plateau_threshold.is_finite());
        assert!(config.tau_d_spread > 0.0 && config.tau_d_spread.is_finite());
        assert!(config.sigma > 0.0 && config.sigma.is_finite());

        let mut rng = Rng::new(seed ^ 0xDE1D_C01C_0000_0001);
        let cells = (0..config.n_hidden)
            .map(|_| {
                let mut cell = Cell::new(DEFAULT_TAU_M);
                cell.g_c = if config.plateau_gating { 0.0 } else { 0.35 };
                cell
            })
            .collect();

        let branch_delays = config.branch_delays();
        let n_dend_syn = config.n_hidden * K * config.n_in;
        let mut dend_synapses = Vec::with_capacity(n_dend_syn);
        for _h in 0..config.n_hidden {
            for (b, &delay) in branch_delays.iter().enumerate() {
                for _i in 0..config.n_in {
                    // Initial weights in a sparse coincidence-ready regime derived strictly from Rng.
                    let u = rng.next_f32();
                    let w = if b < 2 {
                        // Priming branches: slight excitatory bias with inhibitory diversity.
                        -0.06 + 0.34 * u
                    } else {
                        // Fast coincidence branches: small positive-centered weights.
                        -0.04 + 0.30 * u
                    };
                    let syn = Synapse::new(w, delay);
                    dend_synapses.push(syn);
                }
            }
        }

        let mut readout = vec![0.0f32; config.n_classes * config.n_hidden];
        for c in 0..config.n_classes {
            for h in 0..config.n_hidden {
                let jitter = (rng.next_f32() - 0.5) * 0.05;
                let base = if h % config.n_classes == c {
                    0.25
                } else {
                    -0.05
                };
                readout[c * config.n_hidden + h] = base + jitter;
            }
        }
        let readout_bias = vec![0.0f32; config.n_classes];
        let class_plateau_ema = vec![0.0f32; config.n_classes * config.n_hidden];

        Self {
            config,
            cells,
            dend_synapses,
            readout,
            readout_bias,
            class_plateau_ema,
        }
    }

    /// Borrow network configuration.
    pub fn config(&self) -> DendriticCoincidenceConfig {
        self.config
    }

    /// Total trainable parameter count (dendritic synapses + readout weights + readout biases).
    pub fn param_count(&self) -> usize {
        self.dend_synapses.len() + self.readout.len() + self.readout_bias.len()
    }

    /// True iff every trainable parameter is finite.
    pub fn all_parameters_finite(&self) -> bool {
        self.dend_synapses.iter().all(|s| s.weight.is_finite())
            && self.readout.iter().all(|w| w.is_finite())
            && self.readout_bias.iter().all(|b| b.is_finite())
    }

    /// Deterministic FNV-1a fingerprint over all trainable parameters for GC3 replay verification.
    pub fn parameter_fingerprint(&self) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for syn in &self.dend_synapses {
            mix(&mut hash, syn.weight.to_bits() as u64);
        }
        for &w in &self.readout {
            mix(&mut hash, w.to_bits() as u64);
        }
        for &b in &self.readout_bias {
            mix(&mut hash, b.to_bits() as u64);
        }
        hash
    }

    /// Run one example through the multi-compartment dendritic cells.
    ///
    /// When `record_eligibility` is `true`, accumulates plateau-gated asymmetric
    /// STDP eligibility on dendritic synapses via [`PlateauGatedEligibility`].
    fn forward_example(
        &mut self,
        example: &DenseTemporalExample,
        record_eligibility: bool,
    ) -> ForwardState {
        let n_in = self.config.n_in;
        let n_hidden = self.config.n_hidden;
        let timesteps = example.timesteps;
        assert_eq!(example.n_in, n_in);
        assert_eq!(example.frames.len(), timesteps * n_in);

        let tau_d_branches = self.config.tau_d_branches();
        let branch_delays = self.config.branch_delays();
        let plateau_elig =
            PlateauGatedEligibility::new(self.config.tau_e, self.config.plateau_threshold);

        // Pre-index active input events by (branch, arrival_tick) using each compartment's
        // synaptic propagation delay (event-driven, zero dense matrix multiplication).
        let mut active_by_branch_tick: [Vec<Vec<(usize, f32)>>; K] =
            std::array::from_fn(|_| vec![Vec::new(); timesteps]);
        let mut pre_ticks_by_channel: Vec<Vec<u64>> = vec![Vec::new(); n_in];
        let mut shuffle_rng = if self.config.shuffle_compartment_delays {
            let mut h = 0x5A11_D31A_0000_0001u64;
            for (idx, &v) in example.frames.iter().enumerate() {
                if v > 0.0 {
                    mix(&mut h, idx as u64);
                    mix(&mut h, v.to_bits() as u64);
                }
            }
            Some(Rng::new(h))
        } else {
            None
        };
        for t in 0..timesteps {
            let row = &example.frames[t * n_in..(t + 1) * n_in];
            for (ch, &val) in row.iter().enumerate() {
                if val > 0.0 {
                    for (b, &delay) in branch_delays.iter().enumerate() {
                        let t_arr = if let Some(rng) = shuffle_rng.as_mut() {
                            rng.gen_index(timesteps)
                        } else {
                            t + delay as usize
                        };
                        if t_arr < timesteps {
                            active_by_branch_tick[b][t_arr].push((ch, val));
                        }
                    }
                    if record_eligibility {
                        pre_ticks_by_channel[ch].push(t as u64);
                    }
                }
            }
        }

        let mut somatic_activity = vec![0.0f32; n_hidden];
        let mut plateau_activity = vec![0.0f32; n_hidden];
        let mut somatic_fired_count = 0usize;
        let mut plateau_fired_count = 0usize;

        let stride_h = K * n_in;

        for h in 0..n_hidden {
            let cell = &mut self.cells[h];
            cell.reset();
            cell.g_c = if self.config.plateau_gating {
                0.0
            } else {
                0.35
            };

            let syn_base = h * stride_h;
            if record_eligibility {
                for syn in &mut self.dend_synapses[syn_base..syn_base + stride_h] {
                    syn.eligibility = 0.0;
                    syn.last_elig_update = 0;
                }
            }

            let mut somatic_spikes = 0u32;
            let mut plateau_events = 0u32;
            // Record (t_post, max_coupled, v_c2, v_c3) for plateau-gated STDP.
            let mut post_events: Vec<(u64, f32, f32, f32)> = Vec::new();

            for t in 0..timesteps {
                let tick = t as u64;
                cell.advance_to_heterogeneous(tick, &tau_d_branches);

                if self.config.plateau_gating {
                    for b in 0..K {
                        for &(ch, val) in &active_by_branch_tick[b][t] {
                            let w = self.dend_synapses[syn_base + b * n_in + ch].weight;
                            cell.deposit_compartment(b as u8, w * val);
                        }
                    }
                    let v_c2 = cell.coupled_compartment_voltage(2, self.config.priming_gain);
                    let v_c3 = cell.coupled_compartment_voltage(3, self.config.priming_gain);
                    let max_coupled = v_c2.max(v_c3);
                    let plateau_now = max_coupled >= self.config.plateau_threshold;
                    if plateau_now {
                        plateau_events += 1;
                        let fired = cell.plateau_gated_fire(true, self.config.plateau_drive);
                        if fired {
                            somatic_spikes += 1;
                        }
                        if record_eligibility {
                            // Postsynaptic plateau/spike occurs 1 integration tick after arrival
                            // so coincident pre spikes get dt = +1 (LTP) and later spikes get dt < 0 (LTD).
                            post_events.push((tick + 1, max_coupled, v_c2, v_c3));
                        }
                    }
                } else {
                    // Ablation mode: no dendritic plateau gating; passive linear compartment summation.
                    let mut fired = false;
                    for b in 0..K {
                        for &(ch, val) in &active_by_branch_tick[b][t] {
                            let w = self.dend_synapses[syn_base + b * n_in + ch].weight;
                            if cell.deposit(b as u8, w * val) {
                                fired = true;
                            }
                        }
                    }
                    if fired {
                        somatic_spikes += 1;
                        if record_eligibility {
                            // Ungated STDP fallback (passes threshold so eligibility updates without plateau gate).
                            let pass_v = self.config.plateau_threshold;
                            post_events.push((tick + 1, pass_v, pass_v, pass_v));
                        }
                    }
                }
            }

            if record_eligibility && !post_events.is_empty() {
                for &(t_post, _max_coupled, v_c2, v_c3) in &post_events {
                    for b in 0..K {
                        let branch_v = match b {
                            0 | 2 => v_c2,
                            _ => v_c3,
                        };
                        if branch_v < self.config.plateau_threshold {
                            continue;
                        }
                        let branch_tau = tau_d_branches[b];
                        let delay_u64 = branch_delays[b];
                        let b_offset = syn_base + b * n_in;
                        for (ch, pre_ticks) in pre_ticks_by_channel.iter().enumerate() {
                            if pre_ticks.is_empty() {
                                continue;
                            }
                            let syn = &mut self.dend_synapses[b_offset + ch];
                            plateau_elig.decay_to(syn, t_post);
                            for &t_pre in pre_ticks {
                                // Effective arrival tick at the compartment after dendritic cable delay.
                                let t_arr = t_pre + delay_u64;
                                plateau_elig.add_stdp_gated_with_tau(
                                    syn, t_arr, t_post, branch_v, branch_tau,
                                );
                            }
                        }
                    }
                }
            }

            if somatic_spikes > 0 {
                somatic_fired_count += 1;
            }
            if plateau_events > 0 {
                plateau_fired_count += 1;
            }
            // Normalized bounded activity in [0, 1].
            somatic_activity[h] = (somatic_spikes as f32 / 4.0).min(1.0);
            plateau_activity[h] = (plateau_events as f32 / 4.0).min(1.0);
        }

        // Local readout projection.
        let mut logits = self.readout_bias.clone();
        for (c, logit) in logits.iter_mut().enumerate() {
            let row = c * n_hidden;
            let mut sum = *logit;
            for (h, &act) in somatic_activity.iter().enumerate() {
                sum += self.readout[row + h] * act;
            }
            *logit = sum;
        }
        let prediction = argmax(&logits) as u32;

        ForwardState {
            logits,
            prediction,
            somatic_activity,
            plateau_activity,
            somatic_fired_count,
            plateau_fired_count,
        }
    }

    /// Perform one local contrastive learning step on a single training example.
    pub fn train_step(&mut self, example: &DenseTemporalExample) {
        let state = self.forward_example(example, true);
        let y_true = example.label as usize;
        let n_classes = self.config.n_classes;
        let n_hidden = self.config.n_hidden;
        let n_in = self.config.n_in;
        assert!(y_true < n_classes);

        // Identify near-miss competitor class (highest logit among c != y_true).
        let mut y_comp = if y_true == 0 { 1 } else { 0 };
        for c in 0..n_classes {
            if c != y_true && state.logits[c] > state.logits[y_comp] {
                y_comp = c;
            }
        }
        let v_boundary = state.logits[y_comp];

        // Build local contrastive postsynaptic credit routed through PostSynapticCredit
        // and MarginScaledCredit.
        let mut post_credit = PostSynapticCredit::zeros(n_hidden);
        let mut margin_scores: Vec<(CellId, f32)> = Vec::with_capacity(n_hidden);
        for h in 0..n_hidden {
            let group = h % n_classes;
            let ema_true = self.class_plateau_ema[y_true * n_hidden + h];
            let ema_comp = self.class_plateau_ema[y_comp * n_hidden + h];
            let p_h = state.plateau_activity[h];

            let credit_val = if group == y_true {
                // Contrast target-class plateau trace against near-miss competitor EMA trace.
                let contrast = (1.0 - (p_h - ema_comp).clamp(-1.0, 1.0)) * 0.5;
                1.0 + contrast
            } else if group == y_comp {
                // Suppress near-miss competitor synapses that plateaued on target input.
                let overlap = (p_h - ema_true).clamp(0.0, 1.0) * 0.5;
                -(1.0 + overlap)
            } else {
                // Mild suppression for other non-target pools if active.
                -0.35 * p_h
            };
            post_credit.set(h as CellId, credit_val);
            margin_scores.push((h as CellId, state.logits[group]));
        }

        let mut margin_credit = MarginScaledCredit::new(post_credit, n_hidden);
        margin_credit.update_margins_for(&margin_scores, v_boundary, self.config.sigma);

        // Apply local three-factor dendritic synapse updates.
        let lr = self.config.lr;
        let wd = self.config.weight_decay;
        let stride_h = K * n_in;
        for h in 0..n_hidden {
            let m = margin_credit.for_post(h as CellId);
            if m == 0.0 {
                continue;
            }
            let base = h * stride_h;
            for syn in &mut self.dend_synapses[base..base + stride_h] {
                let e = syn.eligibility;
                if e.abs() > 1e-8 {
                    let dw = lr * e * m - wd * syn.weight;
                    syn.weight = (syn.weight + dw).clamp(-1.5, 1.5);
                }
                syn.eligibility = 0.0;
            }
        }

        // Local readout update (softmax delta rule, strictly local to readout synapses).
        let probs = softmax(&state.logits);
        let lr_out = self.config.lr;
        for c in 0..n_classes {
            let target = if c == y_true { 1.0 } else { 0.0 };
            let err = target - probs[c];
            let row = c * n_hidden;
            for h in 0..n_hidden {
                let act = state.somatic_activity[h];
                if act > 0.0 {
                    self.readout[row + h] = (self.readout[row + h] + lr_out * err * act
                        - wd * self.readout[row + h])
                        .clamp(-4.0, 4.0);
                }
            }
            self.readout_bias[c] = (self.readout_bias[c] + lr_out * err).clamp(-4.0, 4.0);
        }

        // Causal EMA update of target class postsynaptic plateau traces (after credit step).
        let ema_row = y_true * n_hidden;
        for h in 0..n_hidden {
            self.class_plateau_ema[ema_row + h] =
                0.9 * self.class_plateau_ema[ema_row + h] + 0.1 * state.plateau_activity[h];
        }
    }

    /// Train for a fixed number of epochs over `train`.
    pub fn train(&mut self, train: &[DenseTemporalExample], epochs: usize) {
        assert!(!train.is_empty(), "train split must not be empty");
        for _ in 0..epochs {
            for example in train {
                self.train_step(example);
            }
        }
    }

    /// Evaluate on a frozen split without modifying any trainable parameters.
    ///
    /// Returns accuracy, class diversity, and GC7 somatic & plateau sparsity.
    pub fn evaluate(&mut self, examples: &[DenseTemporalExample]) -> DendriticEvalSummary {
        assert!(!examples.is_empty(), "eval split must not be empty");
        let n_classes = self.config.n_classes;
        let n_hidden = self.config.n_hidden;
        let mut correct = 0usize;
        let mut pred_counts = vec![0usize; n_classes];
        let mut sum_somatic_active = 0.0f64;
        let mut sum_plateau_active = 0.0f64;
        let mut sum_somatic_rate = 0.0f64;
        let mut sum_plateau_rate = 0.0f64;

        for example in examples {
            let state = self.forward_example(example, false);
            if state.prediction == example.label {
                correct += 1;
            }
            if (state.prediction as usize) < n_classes {
                pred_counts[state.prediction as usize] += 1;
            }
            sum_somatic_active += state.somatic_fired_count as f64 / n_hidden as f64;
            sum_plateau_active += state.plateau_fired_count as f64 / n_hidden as f64;
            sum_somatic_rate += state
                .somatic_activity
                .iter()
                .map(|&v| f64::from(v))
                .sum::<f64>()
                / n_hidden as f64;
            sum_plateau_rate += state
                .plateau_activity
                .iter()
                .map(|&v| f64::from(v))
                .sum::<f64>()
                / n_hidden as f64;
        }

        let n = examples.len() as f64;
        let distinct_classes = pred_counts.iter().filter(|&&c| c > 0).count();
        let majority = pred_counts.into_iter().max().unwrap_or(0) as f32 / examples.len() as f32;

        DendriticEvalSummary {
            accuracy: (correct as f64 / n) as f32,
            distinct_classes,
            majority_fraction: majority,
            somatic_active_fraction: (sum_somatic_active / n) as f32,
            plateau_fraction: (sum_plateau_active / n) as f32,
            mean_somatic_rate: (sum_somatic_rate / n) as f32,
            mean_plateau_rate: (sum_plateau_rate / n) as f32,
            all_finite: self.all_parameters_finite(),
        }
    }
}

fn softmax(logits: &[f32]) -> Vec<f32> {
    let max_val = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut exps: Vec<f32> = logits.iter().map(|&x| (x - max_val).exp()).collect();
    let sum: f32 = exps.iter().sum();
    if sum > 0.0 && sum.is_finite() {
        for e in &mut exps {
            *e /= sum;
        }
    } else {
        let uniform = 1.0 / logits.len() as f32;
        exps.fill(uniform);
    }
    exps
}

fn argmax(values: &[f32]) -> usize {
    let mut best_i = 0usize;
    let mut best_v = values[0];
    for (i, &v) in values.iter().enumerate().skip(1) {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i
}

fn mix(hash: &mut u64, word: u64) {
    *hash ^= word;
    *hash = hash.wrapping_mul(0x100_0000_01b3);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared_bptt::SharedTemporalNet;

    fn make_variant_b_examples(n: usize, seed: u64) -> Vec<DenseTemporalExample> {
        // Construct exact Variant B (jitter=0, distractors=4) examples without depending on binn-data.
        let mut rng = Rng::new(seed);
        let motif_a = [0usize, 1, 2, 3];
        let motif_b = [4usize, 5, 6, 7];
        let mut out = Vec::with_capacity(n);
        for _ in 0..(n / 4) {
            let distractors: Vec<(usize, usize)> = (0..4)
                .map(|_| (rng.gen_index(32), 8 + rng.gen_index(24)))
                .collect();
            for label in 0..4u32 {
                let reverse = label >= 2;
                let lag = if label % 2 == 0 { 6usize } else { 14usize };
                let first = 7usize;
                let second = first + lag;
                let (a_time, b_time) = if reverse {
                    (second, first)
                } else {
                    (first, second)
                };
                let mut frames = vec![0.0f32; 32 * 32];
                for (off, &ch) in motif_a.iter().enumerate() {
                    frames[(a_time + off) * 32 + ch] += 1.0;
                }
                for (off, &ch) in motif_b.iter().enumerate() {
                    frames[(b_time + off) * 32 + ch] += 1.0;
                }
                for &(t, ch) in &distractors {
                    frames[t * 32 + ch] += 1.0;
                }
                out.push(DenseTemporalExample {
                    frames,
                    timesteps: 32,
                    n_in: 32,
                    label,
                });
            }
        }
        out
    }

    #[test]
    fn parameter_count_matches_shared_bptt_exactly() {
        let dend = DendriticCoincidenceNet::new(DendriticCoincidenceConfig::default(), 42);
        let bptt = SharedTemporalNet::new(
            32,
            32,
            4,
            &[DENDRITIC_MATCHED_BPTT_WIDTH],
            0.8,
            1.0,
            5.0,
            42,
        );
        let sample = DenseTemporalExample {
            frames: vec![0.0; 32 * 32],
            timesteps: 32,
            n_in: 32,
            label: 0,
        };
        let (_, grads) = bptt.loss_and_gradients(&sample);
        assert_eq!(dend.param_count(), 4_888);
        assert_eq!(dend.param_count(), grads.flat().len());
    }

    #[test]
    fn dendritic_replay_is_bit_identical() {
        let train = make_variant_b_examples(40, 101);
        let test = make_variant_b_examples(20, 202);
        let cfg = DendriticCoincidenceConfig::default();

        let mut a = DendriticCoincidenceNet::new(cfg, 77);
        let mut b = DendriticCoincidenceNet::new(cfg, 77);
        a.train(&train, 5);
        b.train(&train, 5);
        assert_eq!(a.parameter_fingerprint(), b.parameter_fingerprint());
        assert_eq!(a.evaluate(&test), b.evaluate(&test));
    }

    #[test]
    fn dendritic_solves_variant_b_and_ablations_drop_toward_chance() {
        let train = make_variant_b_examples(120, 303);
        let test = make_variant_b_examples(80, 404);

        let intact_cfg = DendriticCoincidenceConfig::default();
        let mut intact = DendriticCoincidenceNet::new(intact_cfg, 505);
        intact.train(&train, 15);
        let intact_eval = intact.evaluate(&test);

        let no_plateau_cfg = DendriticCoincidenceConfig {
            plateau_gating: false,
            ..intact_cfg
        };
        let mut no_plateau = DendriticCoincidenceNet::new(no_plateau_cfg, 505);
        no_plateau.train(&train, 15);
        let no_plateau_eval = no_plateau.evaluate(&test);

        let shuffle_delay_cfg = DendriticCoincidenceConfig {
            shuffle_compartment_delays: true,
            ..intact_cfg
        };
        let mut shuffle_delay = DendriticCoincidenceNet::new(shuffle_delay_cfg, 505);
        shuffle_delay.train(&train, 15);
        let shuffle_delay_eval = shuffle_delay.evaluate(&test);

        eprintln!("intact: {intact_eval:?}");
        eprintln!("no_plateau: {no_plateau_eval:?}");
        eprintln!("shuffle_delay: {shuffle_delay_eval:?}");

        assert!(
            intact_eval.accuracy >= 0.75,
            "intact dendritic accuracy must be >= 0.75, got {:?}",
            intact_eval
        );
        assert_eq!(intact_eval.distinct_classes, 4);
        assert!(
            (0.05..=0.50).contains(&intact_eval.somatic_active_fraction),
            "somatic sparsity out of bounds: {:?}",
            intact_eval
        );
        assert!(
            intact_eval.plateau_fraction > 0.0 && intact_eval.plateau_fraction <= 0.50,
            "plateau sparsity out of bounds: {:?}",
            intact_eval
        );
        assert!(intact_eval.all_finite);

        // Both causal ablations must drop back toward 0.25 chance.
        assert!(
            no_plateau_eval.accuracy <= 0.40,
            "no-plateau ablation should collapse toward chance, got {:.4}",
            no_plateau_eval.accuracy
        );
        assert!(
            shuffle_delay_eval.accuracy <= 0.40,
            "shuffled-compartment-delay ablation should collapse toward chance, got {:.4}",
            shuffle_delay_eval.accuracy
        );
    }
}
