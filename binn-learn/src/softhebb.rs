//! SoftHebb competitive Hebbian assembly learning with homeostatic normalization.
//!
//! Implements local unsupervised competitive feature formation without
//! backpropagation or dense matrix multiplies (GC1-compliant):
//!
//! 1. **Homeostatic excitability offset**:
//!    Each hidden unit tracks an exponential moving average firing rate `r_i`
//!    and a bias `b_i` adjusted toward `target_rate`, coupled with
//!    [`HomeostaticRenewal`] dormancy threshold renewal. Units firing below
//!    `target_rate` receive a positive excitability offset; over-active units
//!    are damped.
//! 2. **Softmax competition**:
//!    `y_i = softmax((u_i + offset_i) / temperature)` produces continuous
//!    responsibilities so losing units retain non-zero plasticity signals.
//! 3. **Local Oja-style Hebbian / anti-Hebbian update**:
//!    - Winning unit (`i == i*`):
//!      `Δw_ij = η_h · y_i · (x_j − u_i · w_ij)`
//!    - Non-winning competitors (`i != i*`):
//!      `Δw_ij = η_h · y_i · (−α_anti · x_j − |u_i| · w_ij)`
//!
//!    The Oja decay term guarantees bounded weight norms while anti-Hebbian
//!    suppression decorrelates competing assemblies.

use binn_engine::{CellId, Engine};

use crate::consolidation::HomeostaticRenewal;

/// Configuration for [`SoftHebbLearner`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoftHebbConfig {
    /// Hebbian plasticity learning rate `η_h`.
    pub eta_h: f32,
    /// Softmax competition temperature `T` (`> 0`).
    pub temperature: f32,
    /// Target per-unit firing rate for homeostatic normalization.
    pub target_rate: f32,
    /// Homeostatic bias learning rate.
    pub homeo_eta: f32,
    /// Exponential moving average smoothing factor for firing rates in `(0, 1]`.
    pub rate_alpha: f32,
    /// Anti-Hebbian suppression scale for non-winning competitors (`>= 0`).
    pub anti_hebb_scale: f32,
    /// Coupling gain for [`HomeostaticRenewal`] threshold deviation.
    pub renewal_gain: f32,
    /// Symmetric clamp `[-bias_limit, bias_limit]` on homeostatic excitability bias.
    pub bias_limit: f32,
    /// Maximum absolute synaptic weight clamp for numerical safety.
    pub weight_clamp: f32,
}

impl Default for SoftHebbConfig {
    fn default() -> Self {
        Self {
            eta_h: 0.05,
            temperature: 0.5,
            target_rate: 0.05,
            homeo_eta: 0.10,
            rate_alpha: 0.05,
            anti_hebb_scale: 0.5,
            renewal_gain: 0.15,
            bias_limit: 0.25,
            weight_clamp: 4.0,
        }
    }
}

/// Output of one SoftHebb competitive step.
#[derive(Clone, Debug, PartialEq)]
pub struct SoftHebbStepResult {
    /// Continuous softmax responsibilities `y_i` for every unit in `[0, n_units)`.
    pub responsibilities: Vec<f32>,
    /// Index of the winning unit in `[0, n_units)`.
    pub winner: usize,
    /// Number of synaptic weights updated in this step.
    pub plasticity_updates: u64,
}

/// Unsupervised SoftHebb competitive learner with per-unit homeostatic rate
/// normalization and [`HomeostaticRenewal`] dormancy control.
#[derive(Clone, Debug, PartialEq)]
pub struct SoftHebbLearner {
    pub config: SoftHebbConfig,
    /// Per-unit exponential moving average firing rate.
    pub rates: Vec<f32>,
    /// Per-unit homeostatic excitability bias.
    pub biases: Vec<f32>,
    /// Per-unit win / firing counts since initialization or last reset.
    pub win_counts: Vec<u64>,
    /// Total competitive steps executed.
    pub total_steps: u64,
    /// Dormancy threshold controller (`binn-learn::consolidation::HomeostaticRenewal`).
    pub renewal: HomeostaticRenewal,
}

impl SoftHebbLearner {
    /// Construct a new `SoftHebbLearner` for `n_units` competing hidden units.
    pub fn new(n_units: usize, config: SoftHebbConfig) -> Self {
        assert!(
            config.eta_h.is_finite() && config.eta_h >= 0.0,
            "eta_h must be finite and non-negative"
        );
        assert!(
            config.temperature.is_finite() && config.temperature > 0.0,
            "temperature must be finite and positive"
        );
        assert!(
            config.target_rate.is_finite() && config.target_rate >= 0.0,
            "target_rate must be finite and non-negative"
        );
        let init_rate = config.target_rate.clamp(0.0, 1.0);
        Self {
            config,
            rates: vec![init_rate; n_units],
            biases: vec![0.0; n_units],
            win_counts: vec![0; n_units],
            total_steps: 0,
            renewal: HomeostaticRenewal::new(n_units),
        }
    }

    /// Number of competing units tracked by this learner.
    #[inline]
    pub fn len(&self) -> usize {
        self.rates.len()
    }

    /// True when tracking zero units.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.rates.is_empty()
    }

    /// Combined homeostatic excitability offset for unit `i`:
    /// `bias_i + renewal_gain * (theta_rest - theta_i)`.
    ///
    /// Positive for under-active / dormant units; negative for over-active units.
    #[inline]
    pub fn excitability_offset(&self, unit: usize) -> f32 {
        let bias = self.biases[unit];
        let renewal_offset =
            self.config.renewal_gain * (self.renewal.theta_rest - self.renewal.thresholds[unit]);
        bias + renewal_offset
    }

    /// Compute biased pre-activations `u_i + excitability_offset(i)` and softmax
    /// responsibilities `y_i = softmax((u_i + offset_i) / T)`, plus the
    /// deterministic winning unit index (highest biased score, lowest index).
    pub fn compete(&self, pre_activations: &[f32]) -> (Vec<f32>, usize) {
        assert_eq!(
            pre_activations.len(),
            self.len(),
            "pre_activations length must match SoftHebbLearner unit count"
        );
        if pre_activations.is_empty() {
            return (Vec::new(), 0);
        }

        let mut biased = Vec::with_capacity(pre_activations.len());
        let mut winner = 0usize;
        let mut best_score = f32::NEG_INFINITY;
        for (i, &u) in pre_activations.iter().enumerate() {
            let u_clean = if u.is_finite() { u } else { 0.0 };
            let s = u_clean + self.excitability_offset(i);
            biased.push(s);
            if s > best_score {
                best_score = s;
                winner = i;
            }
        }

        let temp = self.config.temperature;
        let mut responsibilities = vec![0.0f32; pre_activations.len()];
        let mut total = 0.0f32;
        for (i, &s) in biased.iter().enumerate() {
            let e = ((s - best_score) / temp).exp().max(0.0);
            responsibilities[i] = e;
            total += e;
        }
        if total > 0.0 && total.is_finite() {
            for y in &mut responsibilities {
                *y /= total;
            }
        } else {
            responsibilities.fill(0.0);
            responsibilities[winner] = 1.0;
        }
        (responsibilities, winner)
    }

    /// Update per-unit homeostatic firing-rate estimates, biases, win counts,
    /// and [`HomeostaticRenewal`] thresholds for a step where `active_units`
    /// won competition (and `primary_winner` is the top unit).
    pub fn update_homeostasis(&mut self, active_units: &[usize], primary_winner: usize, tick: u64) {
        if self.is_empty() {
            return;
        }
        let alpha = self.config.rate_alpha.clamp(1e-4, 1.0);
        let target = self.config.target_rate;
        let homeo_eta = self.config.homeo_eta;
        let limit = self.config.bias_limit.max(0.0);

        for i in 0..self.len() {
            let fired = active_units.contains(&i);
            let act = if fired { 1.0f32 } else { 0.0f32 };
            if fired {
                self.win_counts[i] = self.win_counts[i].saturating_add(1);
            }
            self.rates[i] = (1.0 - alpha) * self.rates[i] + alpha * act;
            let next_bias = self.biases[i] + homeo_eta * (target - self.rates[i]);
            self.biases[i] = next_bias.clamp(-limit, limit);
        }

        self.renewal.step(primary_winner.min(self.len() - 1), tick);
        self.total_steps = self.total_steps.saturating_add(1);
    }

    /// Apply one local SoftHebb update to a standalone row-per-unit weight
    /// table (`weights[i]` is unit `i`'s incoming weight slice over `inputs`).
    ///
    /// Used for synthetic decorrelation, norm-boundedness, and silent-unit
    /// recovery unit tests as well as standalone diagnostics.
    pub fn step_rows(
        &mut self,
        weights: &mut [Vec<f32>],
        inputs: &[f32],
        tick: u64,
    ) -> SoftHebbStepResult {
        assert_eq!(
            weights.len(),
            self.len(),
            "weights row count must match SoftHebbLearner unit count"
        );
        let n_units = weights.len();
        let mut pre_activations = vec![0.0f32; n_units];
        for (i, w_row) in weights.iter().enumerate() {
            let mut u = 0.0f32;
            for (&w, &x) in w_row.iter().zip(inputs.iter()) {
                u += w * x;
            }
            pre_activations[i] = u;
        }

        let (responsibilities, winner) = self.compete(&pre_activations);
        let eta_h = self.config.eta_h;
        let anti = self.config.anti_hebb_scale;
        let clamp = self.config.weight_clamp;
        let mut updates = 0u64;

        for (i, w_row) in weights.iter_mut().enumerate() {
            let y_i = responsibilities[i];
            if y_i <= 0.0 || !y_i.is_finite() {
                continue;
            }
            let u_i = pre_activations[i];
            let is_winner = i == winner;
            for (w_ij, &x_j) in w_row.iter_mut().zip(inputs.iter()) {
                let delta = if is_winner {
                    // Local Oja-style Hebbian update: Δw_ij = η_h * y_i * (x_j - u_i * w_ij)
                    eta_h * y_i * (x_j - u_i * *w_ij)
                } else {
                    // Anti-Hebbian suppression with norm-stabilizing Oja decay:
                    // Δw_ij = η_h * y_i * (-α_anti * x_j - |u_i| * w_ij)
                    eta_h * y_i * (-anti * x_j - u_i.abs() * *w_ij)
                };
                if delta.is_finite() {
                    *w_ij = (*w_ij + delta).clamp(-clamp, clamp);
                    updates += 1;
                }
            }
        }

        self.update_homeostasis(&[winner], winner, tick);
        SoftHebbStepResult {
            responsibilities,
            winner,
            plasticity_updates: updates,
        }
    }

    /// Apply one local SoftHebb update directly to sparse afferent edges in
    /// [`Engine`] using the reverse CSC adjacency `eng.conn_rev` (O(fan-in),
    /// zero dense matmul, GC1-compliant).
    ///
    /// - `hidden_start`: first `CellId` of the hidden area.
    /// - `pre_activities`: per-cell presynaptic activity indexed by `CellId as usize`
    ///   (e.g. input cell spike activity in `[0, 1]`). Only incoming edges whose
    ///   presynaptic cell is `< n_in` (or has `pre_activities[pre] > 0` / is in the
    ///   input range `0..input_end`) are updated.
    /// - `input_end`: exclusive upper bound on presynaptic `CellId` for afferent
    ///   edges to update (typically `n_in as CellId`).
    /// - `pre_activations`: hidden unit membrane potentials `u_i` before competition.
    /// - `active_winners`: optional slice of winning hidden indices (relative to
    ///   `hidden_start`) for homeostatic rate tracking; if empty, uses the
    ///   argmax winner from softmax competition.
    #[allow(clippy::too_many_arguments)]
    pub fn update_engine(
        &mut self,
        eng: &mut Engine,
        hidden_start: CellId,
        input_end: CellId,
        pre_activities: &[f32],
        pre_activations: &[f32],
        active_winners: &[usize],
        tick: u64,
    ) -> SoftHebbStepResult {
        assert_eq!(
            pre_activations.len(),
            self.len(),
            "pre_activations length must match SoftHebbLearner unit count"
        );
        let (responsibilities, winner) = self.compete(pre_activations);
        let eta_h = self.config.eta_h;
        let anti = self.config.anti_hebb_scale;
        let clamp = self.config.weight_clamp;
        let mut updates = 0u64;

        for (i, &y_i) in responsibilities.iter().enumerate() {
            if y_i <= 0.0 || !y_i.is_finite() {
                continue;
            }
            let cell = (hidden_start as usize) + i;
            if cell >= eng.conn_rev.ncols() {
                continue;
            }
            let u_i = if pre_activations[i].is_finite() {
                pre_activations[i]
            } else {
                0.0
            };
            let is_winner =
                i == winner || (!active_winners.is_empty() && active_winners.contains(&i));

            // Collect incoming afferent edges from `conn_rev` so we can mutate
            // `eng.edge_w` and `eng.syn` cleanly.
            let col_start = eng.conn_rev.col_ptr[cell] as usize;
            let col_end = eng.conn_rev.col_ptr[cell + 1] as usize;
            for pos in col_start..col_end {
                let pre = eng.conn_rev.row[pos];
                if pre >= input_end {
                    continue;
                }
                let edge_idx = eng.conn_rev.edge_idx[pos] as usize;
                let x_j = pre_activities.get(pre as usize).copied().unwrap_or(0.0);
                let w_ij = eng.edge_w[edge_idx];
                let delta = if is_winner {
                    eta_h * y_i * (x_j - u_i * w_ij)
                } else {
                    eta_h * y_i * (-anti * x_j - u_i.abs() * w_ij)
                };
                if delta.is_finite() {
                    let next_w = (w_ij + delta).clamp(-clamp, clamp);
                    eng.edge_w[edge_idx] = next_w;
                    eng.syn.set_weight_keeping_delay(edge_idx, next_w);
                    updates += 1;
                }
            }
        }

        if active_winners.is_empty() {
            self.update_homeostasis(&[winner], winner, tick);
        } else {
            self.update_homeostasis(active_winners, winner, tick);
        }

        SoftHebbStepResult {
            responsibilities,
            winner,
            plasticity_updates: updates,
        }
    }

    /// Fraction of hidden units that have never won / fired since initialization
    /// or the last [`Self::reset_win_counts`] call.
    pub fn silent_unit_fraction(&self) -> f32 {
        if self.win_counts.is_empty() {
            return 0.0;
        }
        let silent = self.win_counts.iter().filter(|&&c| c == 0).count();
        silent as f32 / self.win_counts.len() as f32
    }

    /// Reset per-unit win counts (e.g. between warmup and evaluation windows)
    /// while preserving learned homeostatic biases, rates, and renewal state.
    pub fn reset_win_counts(&mut self) {
        self.win_counts.fill(0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use binn_core::Rng;

    fn l2_norm(v: &[f32]) -> f32 {
        v.iter().map(|&x| x * x).sum::<f32>().sqrt()
    }

    fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
        let dot: f32 = a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum();
        let denom = l2_norm(a) * l2_norm(b);
        if denom <= 1e-8 {
            0.0
        } else {
            dot / denom
        }
    }

    #[test]
    fn weight_norms_stay_bounded_under_long_softhebb_training() {
        let n_units = 8;
        let n_in = 6;
        let mut rng = Rng::new(0x50F7_0001);
        let mut weights: Vec<Vec<f32>> = (0..n_units)
            .map(|_| (0..n_in).map(|_| (rng.next_f32() - 0.5) * 4.0).collect())
            .collect();

        let cfg = SoftHebbConfig {
            eta_h: 0.05,
            temperature: 0.5,
            target_rate: 1.0 / n_units as f32,
            homeo_eta: 0.3,
            rate_alpha: 0.05,
            anti_hebb_scale: 0.5,
            renewal_gain: 1.0,
            bias_limit: 2.0,
            weight_clamp: 10.0,
        };
        let mut learner = SoftHebbLearner::new(n_units, cfg);

        for step in 0..2000u64 {
            let mut x = vec![0.0f32; n_in];
            let cluster = (step as usize) % 4;
            x[cluster] = 1.0;
            x[(cluster + 1) % n_in] = 0.5;
            let res = learner.step_rows(&mut weights, &x, step + 1);
            assert!(res.responsibilities.iter().all(|y| y.is_finite()));
        }

        for (i, w) in weights.iter().enumerate() {
            let norm = l2_norm(w);
            assert!(
                norm.is_finite() && norm <= 2.0,
                "unit {i} weight norm diverged: {norm}"
            );
        }
    }

    #[test]
    fn anti_hebbian_decorrelates_synthetic_correlated_inputs() {
        // Two units start with nearly identical weights (cosine sim ~ 0.999)
        // and receive two distinct correlated input prototypes.
        let mut weights = vec![vec![0.80, 0.20, 0.10, 0.10], vec![0.79, 0.21, 0.10, 0.10]];
        let initial_sim = cosine_sim(&weights[0], &weights[1]);
        assert!(initial_sim > 0.99, "expected high initial similarity");

        let cfg = SoftHebbConfig {
            eta_h: 0.08,
            temperature: 0.4,
            target_rate: 0.5,
            homeo_eta: 0.4,
            rate_alpha: 0.1,
            anti_hebb_scale: 0.8,
            renewal_gain: 1.0,
            bias_limit: 2.0,
            weight_clamp: 4.0,
        };
        let mut learner = SoftHebbLearner::new(2, cfg);

        let proto_a = [1.0, 0.2, 0.0, 0.0];
        let proto_b = [0.2, 1.0, 0.0, 0.0];
        for step in 0..400u64 {
            let x = if step % 2 == 0 { &proto_a } else { &proto_b };
            learner.step_rows(&mut weights, x, step + 1);
        }

        let final_sim = cosine_sim(&weights[0], &weights[1]);
        assert!(
            final_sim < initial_sim - 0.15,
            "expected anti-Hebbian decorrelation: initial={initial_sim:.4}, final={final_sim:.4}"
        );
    }

    #[test]
    fn homeostatic_normalization_rescues_silent_units() {
        let n_units = 10;
        let n_in = 4;
        // Unit 0 starts with huge weights so it dominates initially;
        // units 1..10 start nearly silent (tiny weights).
        let mut weights: Vec<Vec<f32>> = (0..n_units)
            .map(|i| {
                if i == 0 {
                    vec![1.2, 1.2, 1.2, 1.2]
                } else {
                    vec![0.01, 0.01, 0.01, 0.01]
                }
            })
            .collect();

        let cfg = SoftHebbConfig {
            eta_h: 0.05,
            temperature: 0.5,
            target_rate: 1.0 / n_units as f32,
            homeo_eta: 0.6,
            rate_alpha: 0.1,
            anti_hebb_scale: 0.3,
            renewal_gain: 1.5,
            bias_limit: 3.0,
            weight_clamp: 4.0,
        };
        let mut learner = SoftHebbLearner::new(n_units, cfg);

        for step in 0..300u64 {
            let mut x = [0.0f32; 4];
            x[(step as usize) % n_in] = 1.0;
            learner.step_rows(&mut weights, &x, step + 1);
        }

        let silent_frac = learner.silent_unit_fraction();
        assert!(
            silent_frac <= 0.10,
            "expected homeostatic recovery to rescue silent units (<= 0.10), got {silent_frac:.4}"
        );
    }

    #[test]
    fn softhebb_is_bit_exact_deterministic() {
        let run_once = |seed: u64| -> (Vec<Vec<f32>>, Vec<f32>, Vec<u64>) {
            let mut rng = Rng::new(seed);
            let mut weights: Vec<Vec<f32>> = (0..6)
                .map(|_| (0..4).map(|_| rng.next_f32() * 0.5).collect())
                .collect();
            let mut learner = SoftHebbLearner::new(6, SoftHebbConfig::default());
            for step in 0..100u64 {
                let x: Vec<f32> = (0..4).map(|_| rng.next_f32()).collect();
                learner.step_rows(&mut weights, &x, step + 1);
            }
            (weights, learner.biases, learner.win_counts)
        };

        let (w1, b1, c1) = run_once(0xDEAD_BEEF);
        let (w2, b2, c2) = run_once(0xDEAD_BEEF);
        assert_eq!(c1, c2);
        for (row1, row2) in w1.iter().zip(w2.iter()) {
            for (a, b) in row1.iter().zip(row2.iter()) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
        for (a, b) in b1.iter().zip(b2.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
}
