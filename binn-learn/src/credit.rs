//! Credit-signal primitives for three-factor learning.
//!
//! The production rule remains synapse-local: every update is eligibility
//! multiplied by a signal selected from the postsynaptic cell.  The canonical
//! [`crate::Modulators`] path implements [`CreditSignal`] as a broadcast scalar,
//! while preregistered experiments can supply a deterministic per-neuron
//! vector without changing eligibility construction.
//!
//! The matched-arch protocol-v12 primary (`rl_reinforce_fb`) maps onto production
//! via [`ReinforceFeedback`] + [`reinforce_term`]: directional REINFORCE × frozen
//! per-neuron `B_i ∈ [-1,1]`, applied through
//! [`crate::ThreeFactor::update_with_credit_counted`]. Default C1 still uses
//! broadcast [`Modulators::reward`]; this module does not flip that path.

#![allow(clippy::needless_range_loop)]

use binn_core::Rng;
use binn_engine::CellId;

use crate::Modulators;

/// Directional REINFORCE term `r · (a − p)` (v12 / NumPy `rl_reinforce_fb`).
#[inline]
pub fn reinforce_term(reward: f32, action: f32, policy: f32) -> f32 {
    reward * (action - policy)
}

/// Learning signal consumed by a synapse according to its postsynaptic cell.
pub trait CreditSignal {
    /// Credit assigned to synapses whose postsynaptic endpoint is `post`.
    fn for_post(&self, post: CellId) -> f32;

    /// Whether every `for_post` return value is guaranteed finite (never `NaN`/`±Inf`).
    ///
    /// Conservative default is `false` so custom implementations preserve exact
    /// IEEE-754 `0.0 * NaN`/`0.0 * Inf` semantics unless they prove finiteness.
    #[inline]
    fn is_guaranteed_finite(&self) -> bool {
        false
    }
}

impl CreditSignal for Modulators {
    #[inline]
    fn for_post(&self, _post: CellId) -> f32 {
        self.scalar()
    }

    #[inline]
    fn is_guaranteed_finite(&self) -> bool {
        self.scalar().is_finite()
    }
}

/// Explicit per-postsynaptic-cell learning signal.
#[derive(Clone, Debug, PartialEq)]
pub struct PostSynapticCredit {
    values: Vec<f32>,
}

impl PostSynapticCredit {
    /// Zero-initialized signal for `n_cells` postsynaptic cells.
    pub fn zeros(n_cells: usize) -> Self {
        Self {
            values: vec![0.0; n_cells],
        }
    }

    /// Construct from finite per-cell values.
    pub fn from_values(values: Vec<f32>) -> Self {
        assert!(
            values.iter().all(|x| x.is_finite()),
            "credit values must be finite"
        );
        Self { values }
    }

    /// Number of addressable postsynaptic cells.
    #[inline]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Whether the signal addresses no cells.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Set one cell's credit.
    pub fn set(&mut self, post: CellId, value: f32) {
        assert!(value.is_finite(), "credit value must be finite");
        let slot = self
            .values
            .get_mut(post as usize)
            .expect("postsynaptic credit cell out of range");
        *slot = value;
    }

    /// Borrow the underlying vector for reporting and deterministic tests.
    #[inline]
    pub fn values(&self) -> &[f32] {
        &self.values
    }

    /// Reset all entries to `0.0` for `n_cells`, reusing existing heap capacity.
    pub fn reset_zeros(&mut self, n_cells: usize) {
        if self.values.len() == n_cells {
            self.values.fill(0.0);
        } else {
            self.values.clear();
            self.values.resize(n_cells, 0.0);
        }
    }
}

/// Zero-allocation borrowed view of `weights[post] * scale` implementing [`CreditSignal`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScaledFeedbackCredit<'a> {
    weights: &'a [f32],
    scale: f32,
    guaranteed_finite: bool,
}

impl ScaledFeedbackCredit<'_> {
    /// Number of addressable postsynaptic cells.
    #[inline]
    pub fn len(&self) -> usize {
        self.weights.len()
    }

    /// Whether no postsynaptic cells are addressed.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.weights.is_empty()
    }
}

impl CreditSignal for ScaledFeedbackCredit<'_> {
    #[inline]
    fn for_post(&self, post: CellId) -> f32 {
        self.weights
            .get(post as usize)
            .map_or(0.0, |&b| b * self.scale)
    }

    #[inline]
    fn is_guaranteed_finite(&self) -> bool {
        self.guaranteed_finite
    }
}

#[inline]
fn max_abs(values: &[f32]) -> f32 {
    values.iter().fold(0.0f32, |acc, &x| acc.max(x.abs()))
}

impl CreditSignal for PostSynapticCredit {
    #[inline]
    fn for_post(&self, post: CellId) -> f32 {
        self.values.get(post as usize).copied().unwrap_or(0.0)
    }

    #[inline]
    fn is_guaranteed_finite(&self) -> bool {
        true
    }
}

/// Causal running-mean reward baseline.
///
/// The advantage is computed against the mean of *previous* rewards.  Only
/// after returning the advantage is the current reward incorporated, which
/// prevents target/test leakage and fixes the update ordering in the protocol.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RunningMeanBaseline {
    count: u64,
    mean: f32,
}

impl RunningMeanBaseline {
    /// Empty baseline (`count=0`, prediction `0`).
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Current prediction from past rewards only.
    #[inline]
    pub fn prediction(self) -> f32 {
        self.mean
    }

    /// Number of rewards incorporated so far.
    #[inline]
    pub fn count(self) -> u64 {
        self.count
    }

    /// Return `reward - previous_mean`, then incorporate `reward`.
    pub fn advantage_and_observe(&mut self, reward: f32) -> f32 {
        assert!(reward.is_finite(), "reward must be finite");
        let advantage = reward - self.mean;
        self.count = self.count.saturating_add(1);
        self.mean += (reward - self.mean) / self.count as f32;
        advantage
    }
}

/// Fixed random direct-feedback projection used by the DFA arm.
///
/// Rows address postsynaptic cells; columns address output-error components.
/// The matrix is sampled once from deterministic ±1 entries scaled by
/// `1/sqrt(n_outputs)` and is never mutated afterward.
#[derive(Clone, Debug, PartialEq)]
pub struct FixedRandomFeedback {
    n_posts: usize,
    n_outputs: usize,
    weights: Vec<f32>,
}

impl FixedRandomFeedback {
    /// Deterministic fixed feedback matrix.
    pub fn new(n_posts: usize, n_outputs: usize, seed: u64) -> Self {
        assert!(n_posts > 0, "DFA requires at least one postsynaptic cell");
        assert!(n_outputs > 0, "DFA requires at least one output");
        let mut rng = Rng::new(seed ^ 0x00DF_A0C1_ED17_u64);
        let scale = 1.0 / (n_outputs as f32).sqrt();
        let weights = (0..n_posts * n_outputs)
            .map(|_| if rng.next_f32() < 0.5 { -scale } else { scale })
            .collect();
        Self {
            n_posts,
            n_outputs,
            weights,
        }
    }

    /// Project one output-error vector into an existing [`PostSynapticCredit`] buffer,
    /// reusing its heap allocation.
    pub fn project_into(&self, output_error: &[f32], out: &mut PostSynapticCredit) {
        assert_eq!(
            output_error.len(),
            self.n_outputs,
            "DFA output-error width mismatch"
        );
        assert!(
            output_error.iter().all(|x| x.is_finite()),
            "DFA output errors must be finite"
        );
        out.values.resize(self.n_posts, 0.0);
        for (post, value) in out.values.iter_mut().enumerate() {
            let row = &self.weights[post * self.n_outputs..(post + 1) * self.n_outputs];
            let sum: f32 = row
                .iter()
                .zip(output_error.iter())
                .map(|(w, e)| w * e)
                .sum();
            assert!(sum.is_finite(), "credit values must be finite");
            *value = sum;
        }
    }

    /// Project one output-error vector into per-postsynaptic credit.
    pub fn project(&self, output_error: &[f32]) -> PostSynapticCredit {
        let mut out = PostSynapticCredit {
            values: Vec::with_capacity(self.n_posts),
        };
        self.project_into(output_error, &mut out);
        out
    }

    /// Immutable feedback weights; exposed for preregistration verification.
    #[inline]
    pub fn weights(&self) -> &[f32] {
        &self.weights
    }
}

/// Frozen per-neuron feedback for the production directional RL neuromodulator.
///
/// Matches matched-arch protocol v12 `rl_reinforce_fb`: each postsynaptic cell
/// gets a fixed `B_i ∼ Uniform[-1, 1]` drawn once at construction. Distinct from
/// supervised DFA [`FixedRandomFeedback`] (matrix with ±1/√n_out entries).
///
/// Production path: `ThreeFactor::update_with_credit_counted(engine, &fb.credit(reinforce_term(...)))`.
#[derive(Clone, Debug, PartialEq)]
pub struct ReinforceFeedback {
    weights: Vec<f32>,
    max_abs_weight: f32,
}

impl ReinforceFeedback {
    /// Seed mix shared with [`crate::MatchedRlReinforceFb`] (stable lineage).
    pub const SEED_MIX: u64 = 0x00FB_A0C1_ED17;

    /// Draw frozen `B_i ∈ [-1, 1]` for `n_posts` postsynaptic cells.
    pub fn new(n_posts: usize, seed: u64) -> Self {
        assert!(
            n_posts > 0,
            "reinforce feedback requires at least one postsynaptic cell"
        );
        let mut rng = Rng::new(seed ^ Self::SEED_MIX);
        let weights: Vec<f32> = (0..n_posts).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
        let max_abs_weight = max_abs(&weights);
        Self {
            weights,
            max_abs_weight,
        }
    }

    /// Wrap already-drawn finite feedback weights (tests / replay).
    pub fn from_weights(weights: Vec<f32>) -> Self {
        assert!(
            !weights.is_empty(),
            "reinforce feedback weights must be non-empty"
        );
        assert!(
            weights.iter().all(|x| x.is_finite()),
            "reinforce feedback weights must be finite"
        );
        let max_abs_weight = max_abs(&weights);
        Self {
            weights,
            max_abs_weight,
        }
    }

    /// Zero-allocation borrowed credit view `B_i · directional`.
    #[inline]
    pub fn credit_view(&self, directional: f32) -> ScaledFeedbackCredit<'_> {
        assert!(directional.is_finite(), "directional term must be finite");
        let guaranteed_finite = (self.max_abs_weight * directional.abs()).is_finite();
        ScaledFeedbackCredit {
            weights: &self.weights,
            scale: directional,
            guaranteed_finite,
        }
    }

    /// Fill `out` with per-postsynaptic credit `B_i · directional`, reusing its allocation.
    pub fn credit_into(&self, directional: f32, out: &mut PostSynapticCredit) {
        assert!(directional.is_finite(), "directional term must be finite");
        out.values.resize(self.weights.len(), 0.0);
        for (dst, &b) in out.values.iter_mut().zip(self.weights.iter()) {
            let v = b * directional;
            assert!(v.is_finite(), "credit values must be finite");
            *dst = v;
        }
    }

    /// Per-postsynaptic credit `B_i · directional` (typically [`reinforce_term`]).
    pub fn credit(&self, directional: f32) -> PostSynapticCredit {
        let mut out = PostSynapticCredit {
            values: Vec::with_capacity(self.weights.len()),
        };
        self.credit_into(directional, &mut out);
        out
    }

    /// Immutable feedback weights (preregistration / determinism).
    #[inline]
    pub fn weights(&self) -> &[f32] {
        &self.weights
    }

    /// Number of addressable postsynaptic cells.
    #[inline]
    pub fn len(&self) -> usize {
        self.weights.len()
    }

    /// Whether no posts are addressed.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.weights.is_empty()
    }
}

/// Online learned linear reward prediction critic $V(s) = \mathbf{w}_v^\top \mathbf{a} + b_v$.
///
/// Computes continuous reward prediction error $\delta = r - V(s)$ for broadcast modulation
/// and updates weights via delta rule: $\Delta \mathbf{w}_v = \eta_v \cdot \delta \cdot \mathbf{a}$.
#[derive(Clone, Debug, PartialEq)]
pub struct LearnedRpeCritic {
    pub weights: Vec<f32>,
    pub bias: f32,
    pub lr: f32,
}

impl LearnedRpeCritic {
    pub fn new(n_features: usize, lr: f32) -> Self {
        assert!(lr > 0.0, "critic learning rate must be positive");
        Self {
            weights: vec![0.0; n_features],
            bias: 0.0,
            lr,
        }
    }

    pub fn predict(&self, features: &[f32]) -> f32 {
        assert_eq!(
            features.len(),
            self.weights.len(),
            "critic feature dimension mismatch"
        );
        let dot: f32 = self
            .weights
            .iter()
            .zip(features.iter())
            .map(|(w, x)| w * x)
            .sum();
        dot + self.bias
    }

    pub fn rpe_and_update(&mut self, reward: f32, features: &[f32]) -> f32 {
        assert!(reward.is_finite(), "reward must be finite");
        let pred = self.predict(features);
        let delta = reward - pred;
        for (w, &x) in self.weights.iter_mut().zip(features.iter()) {
            *w += self.lr * delta * x;
        }
        self.bias += self.lr * delta;
        delta
    }
}

/// Mutable per-neuron feedback vector $B_i \in [-1, 1]$ with online alignment learning.
///
/// $B_i \leftarrow \text{clamp}(B_i + \eta_B \cdot r \cdot (a_i - p_i) \cdot x_i, -1, 1)$.
#[derive(Clone, Debug, PartialEq)]
pub struct LearnedReinforceFeedback {
    weights: Vec<f32>,
    max_abs_weight: f32,
    pub lr_b: f32,
}

impl LearnedReinforceFeedback {
    pub fn new(n_posts: usize, seed: u64, lr_b: f32) -> Self {
        let base = ReinforceFeedback::new(n_posts, seed);
        Self {
            max_abs_weight: base.max_abs_weight,
            weights: base.weights,
            lr_b,
        }
    }

    /// Zero-allocation borrowed credit view `B_i · directional`.
    #[inline]
    pub fn credit_view(&self, directional: f32) -> ScaledFeedbackCredit<'_> {
        assert!(directional.is_finite(), "directional term must be finite");
        let guaranteed_finite = (self.max_abs_weight * directional.abs()).is_finite();
        ScaledFeedbackCredit {
            weights: &self.weights,
            scale: directional,
            guaranteed_finite,
        }
    }

    /// Fill `out` with per-postsynaptic credit `B_i · directional`, reusing its allocation.
    pub fn credit_into(&self, directional: f32, out: &mut PostSynapticCredit) {
        assert!(directional.is_finite(), "directional term must be finite");
        out.values.resize(self.weights.len(), 0.0);
        for (dst, &b) in out.values.iter_mut().zip(self.weights.iter()) {
            let v = b * directional;
            assert!(v.is_finite(), "credit values must be finite");
            *dst = v;
        }
    }

    pub fn credit(&self, directional: f32) -> PostSynapticCredit {
        let mut out = PostSynapticCredit {
            values: Vec::with_capacity(self.weights.len()),
        };
        self.credit_into(directional, &mut out);
        out
    }

    pub fn update(&mut self, directional: f32, post_activities: &[f32]) {
        assert_eq!(post_activities.len(), self.weights.len());
        let mut max_w = 0.0f32;
        for (b, &act) in self.weights.iter_mut().zip(post_activities.iter()) {
            let db = self.lr_b * directional * act;
            *b = (*b + db).clamp(-1.0, 1.0);
            max_w = max_w.max(b.abs());
        }
        self.max_abs_weight = max_w;
    }

    pub fn weights(&self) -> &[f32] {
        &self.weights
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn broadcast_modulators_preserve_legacy_scalar() {
        let m = Modulators::new(0.5, 0.25, 2.0);
        assert!((m.for_post(0) - 1.5).abs() < 1e-6);
        assert_eq!(m.for_post(999), m.for_post(0));

        // Post-independence is only a *constraint* if some implementation of
        // the same trait can violate it. `PostSynapticCredit` does, which is
        // what makes the line above a check rather than a restatement of
        // `fn for_post(&self, _post: CellId)`.
        let mut per_cell = PostSynapticCredit::zeros(2);
        per_cell.set(0, 1.5);
        per_cell.set(1, -0.5);
        assert_ne!(
            per_cell.for_post(999),
            per_cell.for_post(0),
            "the contrast case must vary by post, or the broadcast assertion \
             above is vacuous"
        );

        // Each channel has to reach the scalar. A stub returning a constant, or
        // an implementation that dropped a channel, satisfies the single point
        // above and fails here.
        let base = Modulators::new(0.5, 0.25, 2.0).for_post(0);
        for (label, moved) in [
            ("reward", Modulators::new(0.9, 0.25, 2.0)),
            ("novelty", Modulators::new(0.5, 0.60, 2.0)),
            ("attention", Modulators::new(0.5, 0.25, 3.0)),
        ] {
            assert_ne!(
                moved.for_post(0),
                base,
                "the {label} channel does not reach the broadcast scalar"
            );
        }
    }

    #[test]
    fn postsynaptic_credit_routes_by_cell() {
        let mut signal = PostSynapticCredit::zeros(4);
        signal.set(1, -0.25);
        signal.set(3, 0.75);
        assert_eq!(signal.for_post(0), 0.0);
        assert_eq!(signal.for_post(1), -0.25);
        assert_eq!(signal.for_post(3), 0.75);
    }

    #[test]
    fn reward_baseline_is_causal_and_updates_after_advantage() {
        let mut b = RunningMeanBaseline::new();
        assert_eq!(b.advantage_and_observe(1.0), 1.0);
        assert_eq!(b.prediction(), 1.0);
        assert_eq!(b.advantage_and_observe(-1.0), -2.0);
        assert_eq!(b.prediction(), 0.0);
        assert_eq!(b.count(), 2);
    }

    #[test]
    fn fixed_feedback_is_deterministic_and_seeded() {
        let a = FixedRandomFeedback::new(8, 2, 7);
        let b = FixedRandomFeedback::new(8, 2, 7);
        let c = FixedRandomFeedback::new(8, 2, 8);
        assert_eq!(a, b);
        assert_ne!(a.weights(), c.weights());
        assert_eq!(a.project(&[-0.5, 0.5]), b.project(&[-0.5, 0.5]));
    }

    #[test]
    fn reinforce_term_is_reward_times_advantage() {
        assert!((reinforce_term(1.0, 1.0, 0.25) - 0.75).abs() < 1e-6);
        assert!((reinforce_term(-1.0, 0.0, 0.8) - 0.8).abs() < 1e-6);
    }

    #[test]
    fn reinforce_feedback_is_frozen_uniform_and_seeded() {
        let a = ReinforceFeedback::new(16, 77);
        let b = ReinforceFeedback::new(16, 77);
        let c = ReinforceFeedback::new(16, 78);
        assert_eq!(a, b);
        assert_ne!(a.weights(), c.weights());
        assert!(a.weights().iter().all(|&w| (-1.0..=1.0).contains(&w)));
        let directional = reinforce_term(1.0, 1.0, 0.3);
        let credit = a.credit(directional);
        assert_eq!(credit.len(), 16);
        for (i, &b_i) in a.weights().iter().enumerate() {
            assert!((credit.for_post(i as CellId) - b_i * directional).abs() < 1e-6);
        }
    }

    #[test]
    fn learned_reinforce_feedback_updates_weights() {
        let mut fb = LearnedReinforceFeedback::new(4, 42, 0.1);
        let w0 = fb.weights().to_vec();
        let post_act = vec![1.0, 0.0, 1.0, 0.5];
        fb.update(0.5, &post_act);
        let w1 = fb.weights().to_vec();
        assert_ne!(w0[0], w1[0]);
        assert_eq!(w0[1], w1[1]); // zero activity cell unaffected
    }

    #[test]
    fn learned_reinforce_feedback_is_clamped_to_the_unit_interval() {
        // `update` promises `B ∈ [-1, 1]`, and every caller relies on it: the
        // credit it hands out is `B * directional`, so an unbounded `B` turns a
        // learned-feedback arm into an unbounded gain on the hidden update.
        //
        // The arm-level test in `shd_eprop_baseline.rs` cannot see this. At
        // `lr_b = 0.01` on a toy task `B` never reaches the bound, so the
        // assertion passes with the clamp deleted. Driven here instead.
        let mut fb = LearnedReinforceFeedback::new(4, 42, 0.5);
        let post_act = vec![1.0, 1.0, 1.0, 1.0];
        for _ in 0..40 {
            fb.update(1.0, &post_act);
        }
        for (i, &b) in fb.weights().iter().enumerate() {
            assert!(b <= 1.0, "weight {i} ran past the upper clamp: {b}");
        }
        assert!(
            fb.weights().iter().any(|&b| (b - 1.0).abs() < 1e-6),
            "no weight reached the bound, so this test did not exercise the \
             clamp: {:?}",
            fb.weights()
        );

        for _ in 0..120 {
            fb.update(-1.0, &post_act);
        }
        for (i, &b) in fb.weights().iter().enumerate() {
            assert!(b >= -1.0, "weight {i} ran past the lower clamp: {b}");
        }
        assert!(
            fb.weights().iter().any(|&b| (b + 1.0).abs() < 1e-6),
            "no weight reached the lower bound: {:?}",
            fb.weights()
        );
    }

    #[test]
    fn learned_rpe_critic_reduces_error() {
        let mut critic = LearnedRpeCritic::new(2, 0.1);
        let features = vec![1.0, 0.5];
        let rpe1 = critic.rpe_and_update(1.0, &features);
        let rpe2 = critic.rpe_and_update(1.0, &features);
        assert!(
            rpe2.abs() < rpe1.abs(),
            "RPE should decrease as critic learns target"
        );
    }
}

/// Multi-Channel Neuromodulator (Suite 2).
///
/// Combines 3 biologically distinct neuromodulatory pathways:
/// - **Dopamine (DA)**: Global RPE / reward prediction error `r - V(s)`.
/// - **Acetylcholine (ACh)**: Somatic membrane proximity / salience `1 / (1 + β|v - θ|)^2`.
/// - **Noradrenaline (NE)**: Novelty / surprise multiplier `|r - V(s)|`.
///
/// All three channels preserve the sign of the directional dopamine term.
/// ACh gates that term by membrane proximity and NE amplifies it by surprise;
/// neither channel injects an unsigned positive update.
#[derive(Clone, Debug)]
pub struct MultiChannelNeuromodulator {
    pub da_weight: f32,
    pub ach_weight: f32,
    pub ne_weight: f32,
    pub feedback: LearnedReinforceFeedback,
}

/// Individually observable channel contributions before their configured
/// weights are applied.
///
/// Keeping the channels inspectable makes mechanism tests exact: callers do
/// not need to estimate an ACh term by subtracting two mixed total signals.
#[derive(Clone, Debug, PartialEq)]
pub struct MultiChannelComponents {
    /// Directional per-cell dopamine term `B_i · rpe`.
    pub dopamine: PostSynapticCredit,
    /// Dopamine gated by somatic threshold proximity.
    pub acetylcholine: PostSynapticCredit,
    /// Dopamine amplified by unsigned surprise `|rpe|`.
    pub noradrenaline: PostSynapticCredit,
}

impl MultiChannelNeuromodulator {
    pub fn new(n_cells: usize, seed: u64, eta_b: f32) -> Self {
        Self {
            da_weight: 1.0,
            ach_weight: 0.5,
            ne_weight: 0.3,
            feedback: LearnedReinforceFeedback::new(n_cells, seed, eta_b),
        }
    }

    /// Compute the three sign-preserving channel components.
    pub fn components(
        &self,
        rpe: f32,
        v_soma: &[f32],
        theta: f32,
        beta: f32,
    ) -> MultiChannelComponents {
        assert!(rpe.is_finite(), "RPE must be finite");
        assert!(theta.is_finite(), "threshold must be finite");
        assert!(
            beta.is_finite() && beta > 0.0,
            "surrogate beta must be finite and positive"
        );
        assert_eq!(
            v_soma.len(),
            self.feedback.weights().len(),
            "somatic-voltage width must match feedback width"
        );

        let n = v_soma.len();
        let dopamine = self.feedback.credit(rpe);
        let mut acetylcholine = PostSynapticCredit::zeros(n);
        let mut noradrenaline = PostSynapticCredit::zeros(n);

        for i in 0..n {
            let ach = 1.0 / (1.0 + beta * (v_soma[i] - theta).abs()).powi(2);
            let da_i = dopamine.for_post(i as u32);
            acetylcholine.set(i as u32, ach * da_i);
            noradrenaline.set(i as u32, rpe.abs() * da_i);
        }

        MultiChannelComponents {
            dopamine,
            acetylcholine,
            noradrenaline,
        }
    }

    /// Compute the combined multi-channel credit signal into `out` in a single pass,
    /// reusing `out`'s heap allocation.
    pub fn compute_signal_into(
        &self,
        _reward: f32,
        rpe: f32,
        v_soma: &[f32],
        theta: f32,
        beta: f32,
        out: &mut PostSynapticCredit,
    ) {
        assert!(rpe.is_finite(), "RPE must be finite");
        assert!(theta.is_finite(), "threshold must be finite");
        assert!(
            beta.is_finite() && beta > 0.0,
            "surrogate beta must be finite and positive"
        );
        let weights = self.feedback.weights();
        assert_eq!(
            v_soma.len(),
            weights.len(),
            "somatic-voltage width must match feedback width"
        );

        let rpe_abs = rpe.abs();
        out.values.resize(v_soma.len(), 0.0);
        for i in 0..v_soma.len() {
            let da_i = weights[i] * rpe;
            assert!(da_i.is_finite(), "credit values must be finite");
            let ach = 1.0 / (1.0 + beta * (v_soma[i] - theta).abs()).powi(2);
            let ach_i = ach * da_i;
            let ne_i = rpe_abs * da_i;
            let total_signal =
                self.da_weight * da_i + self.ach_weight * ach_i + self.ne_weight * ne_i;
            assert!(total_signal.is_finite(), "credit value must be finite");
            out.values[i] = total_signal;
        }
    }

    pub fn compute_signal(
        &self,
        reward: f32,
        rpe: f32,
        v_soma: &[f32],
        theta: f32,
        beta: f32,
    ) -> PostSynapticCredit {
        let mut credit = PostSynapticCredit {
            values: Vec::with_capacity(v_soma.len()),
        };
        self.compute_signal_into(reward, rpe, v_soma, theta, beta, &mut credit);
        credit
    }
}

/// Gaussian proximity of a score to the k-WTA decision boundary.
///
/// `φ(v) = exp(−(v − v_boundary)² / (2σ²))`: `1.0` exactly at the boundary,
/// falling away in both directions, so a deep winner and a hopeless loser are
/// weighted alike and only the cells that nearly changed the outcome are not.
///
/// Returns `0.0` when the boundary or `σ` is degenerate — no boundary means
/// nothing was near-missed. Callers that want a *neutral* weight in that case
/// (credit scaling, where 1.0 leaves the signal alone) must apply it themselves
/// rather than reading it into this function; the two conventions are opposite
/// and silently picking one for both is how a disabled mechanism starts looking
/// like a measured null.
///
/// Canonical owner of the margin-weight definition. The boundary itself is owned
/// by `binn_areas::boundary_below`.
#[inline]
pub fn margin_weight(v: f32, v_boundary: f32, sigma: f32) -> f32 {
    if !v.is_finite() || !v_boundary.is_finite() || !sigma.is_finite() || sigma <= 0.0 {
        return 0.0;
    }
    let diff = v - v_boundary;
    (-(diff * diff) / (2.0 * sigma * sigma)).exp()
}

/// Scales per-neuron credit by proximity to the k-WTA decision boundary.
///
/// Neurons near the boundary (where v ≈ v_{k+1}) get full credit strength;
/// neurons far from the boundary get attenuated credit.
///
/// Margin weight: `φ(v_i) = exp(−(v_i − v_boundary)² / (2σ²))`, from
/// [`margin_weight`].
///
/// # This scales credit, and credit alone
///
/// Under hard k-WTA a losing cell never spikes, so its afferent eligibility is
/// zero and `Δw = η · e · M` stays zero however `M` is scaled. Applied to the
/// live C1 substrate this therefore reweights the *winners* and cannot move a
/// near-miss at all. The counterfactual arm (`c1-sfb-cf`, protocol 29) does not
/// use it for that reason: it weights the eligibility instead, and leaves every
/// winner's credit exactly as v15 left it.
#[derive(Clone, Debug)]
pub struct MarginScaledCredit<S> {
    inner: S,
    margin_weights: Vec<f32>,
}

impl<S> MarginScaledCredit<S> {
    pub fn new(inner: S, n_cells: usize) -> Self {
        Self {
            inner,
            margin_weights: vec![1.0; n_cells],
        }
    }

    /// Weight the competing cells by margin; leave every other cell neutral.
    ///
    /// `scores` holds only the cells that took part in the competition, keyed by
    /// `CellId`. Everything else — inputs, read-outs, cells in other areas — is
    /// reset to `1.0`.
    ///
    /// The previous signature took a dense `&[f32]` over *all* cells and wrote a
    /// computed weight into every slot, so a read-out post, whose membrane is not
    /// in the competition and is typically `0.0`, was scaled by `φ(0 − v_b)` and
    /// silently attenuated. Passing only the competitors makes that unstateable.
    pub fn update_margins_for(&mut self, scores: &[(CellId, f32)], v_boundary: f32, sigma: f32) {
        self.margin_weights.fill(1.0);
        if !v_boundary.is_finite() || !sigma.is_finite() || sigma <= 0.0 {
            return;
        }
        for &(cell, v) in scores {
            if let Some(w) = self.margin_weights.get_mut(cell as usize) {
                *w = margin_weight(v, v_boundary, sigma);
            }
        }
    }

    pub fn inner(&self) -> &S {
        &self.inner
    }

    pub fn inner_mut(&mut self) -> &mut S {
        &mut self.inner
    }
}

impl<S: CreditSignal> CreditSignal for MarginScaledCredit<S> {
    fn for_post(&self, post: CellId) -> f32 {
        let base_credit = self.inner.for_post(post);
        let weight = self
            .margin_weights
            .get(post as usize)
            .copied()
            .unwrap_or(1.0);
        base_credit * weight
    }
}

#[cfg(test)]
mod tests_extra {
    use super::*;

    #[test]
    fn multi_channel_neuromodulator_computes_combined_signal() {
        let mod_system = MultiChannelNeuromodulator::new(4, 123, 0.01);
        // `theta` is 1.0 and `v_soma[2]` sits exactly on it, so the ACh gate at
        // cell 2 is exactly 1 and its channel must equal the dopamine term
        // outright. That is the sharpest point available on the gate.
        let (rpe, theta, beta) = (0.5_f32, 1.0_f32, 5.0_f32);
        let v_soma = vec![0.0, 0.5, 1.0, -0.5];
        let sig = mod_system.compute_signal(1.0, rpe, &v_soma, theta, beta);
        assert_eq!(sig.len(), 4);

        // Length alone is satisfied by a block returning zeros. The identity
        // below is what "combined" means, and it is exact: the same three terms
        // in the same order the implementation adds them.
        let parts = mod_system.components(rpe, &v_soma, theta, beta);
        assert!(
            (0..4).any(|i| parts.dopamine.for_post(i) != 0.0),
            "fixture produced an all-zero dopamine term; every assertion below \
             would hold trivially"
        );
        for i in 0..4u32 {
            let expected = mod_system.da_weight * parts.dopamine.for_post(i)
                + mod_system.ach_weight * parts.acetylcholine.for_post(i)
                + mod_system.ne_weight * parts.noradrenaline.for_post(i);
            assert_eq!(
                sig.for_post(i).to_bits(),
                expected.to_bits(),
                "cell {i}: the combined signal is not the weighted sum of its \
                 own channels"
            );
        }

        // The documented channel semantics, each checkable exactly.
        for i in 0..4u32 {
            let da = parts.dopamine.for_post(i);
            assert_eq!(
                parts.noradrenaline.for_post(i).to_bits(),
                (rpe.abs() * da).to_bits(),
                "cell {i}: noradrenaline is not dopamine amplified by |rpe|"
            );
            if da != 0.0 {
                // "All three channels preserve the sign of the directional
                // dopamine term" - the module's own doc comment.
                assert_eq!(
                    parts.acetylcholine.for_post(i).signum(),
                    da.signum(),
                    "cell {i}: acetylcholine inverted the dopamine sign"
                );
                assert_eq!(
                    parts.noradrenaline.for_post(i).signum(),
                    da.signum(),
                    "cell {i}: noradrenaline inverted the dopamine sign"
                );
                // ACh gates by proximity, so it can only attenuate.
                assert!(
                    parts.acetylcholine.for_post(i).abs() <= da.abs(),
                    "cell {i}: the ACh gate amplified rather than gated"
                );
            }
        }

        // Cell 2 sits on the threshold: gate exactly 1, so ACh is dopamine.
        assert_eq!(
            parts.acetylcholine.for_post(2).to_bits(),
            parts.dopamine.for_post(2).to_bits(),
            "a cell exactly at threshold must pass the ACh gate unattenuated"
        );
        // And a cell far from it must be attenuated, or the gate is not gating.
        let far = parts.acetylcholine.for_post(3).abs();
        let far_da = parts.dopamine.for_post(3).abs();
        if far_da != 0.0 {
            assert!(
                far < far_da,
                "a cell 1.5 from threshold was not attenuated by the ACh gate"
            );
        }
    }

    #[test]
    fn multi_channel_signal_reverses_with_rpe_sign() {
        let mod_system = MultiChannelNeuromodulator::new(8, 123, 0.01);
        let v_soma = vec![0.0, 0.5, 1.0, -0.5, 0.8, 1.2, 1.5, 2.0];
        let positive = mod_system.compute_signal(1.0, 0.8, &v_soma, 1.0, 5.0);
        let negative = mod_system.compute_signal(1.0, -0.8, &v_soma, 1.0, 5.0);
        for (&pos, &neg) in positive.values().iter().zip(negative.values()) {
            assert!(
                (pos + neg).abs() < 1e-6,
                "RPE sign must reverse credit exactly: {pos} vs {neg}"
            );
        }
    }

    #[test]
    fn acetylcholine_component_is_stronger_near_threshold() {
        let mod_system = MultiChannelNeuromodulator::new(4, 123, 0.01);
        let near = mod_system.components(0.8, &[1.0; 4], 1.0, 5.0);
        let far = mod_system.components(0.8, &[2.0; 4], 1.0, 5.0);
        for (&near_i, &far_i) in near
            .acetylcholine
            .values()
            .iter()
            .zip(far.acetylcholine.values())
        {
            assert!(
                near_i.abs() > far_i.abs(),
                "ACh gate must concentrate directional credit near threshold"
            );
        }
    }

    #[test]
    fn margin_scaled_credit_modulates_near_boundary() {
        let base = PostSynapticCredit::from_values(vec![1.0, 1.0, 1.0]);
        let mut scaled = MarginScaledCredit::new(base, 3);
        // boundary = 2.0, sigma = 1.0
        scaled.update_margins_for(&[(0, 1.0), (1, 2.0), (2, 5.0)], 2.0, 1.0);

        let c1 = scaled.for_post(1);
        let c0 = scaled.for_post(0);
        let c2 = scaled.for_post(2);

        assert!((c1 - 1.0).abs() < 1e-6); // diff=0 -> exp(0)=1
        assert!((c0 - (-0.5f32).exp()).abs() < 1e-6); // diff=1 -> exp(-1/2)
        assert!(c2 < c0); // diff=3 -> exp(-9/2)
    }

    #[test]
    fn margin_scaling_leaves_cells_outside_the_competition_alone() {
        // Cell 2 is a read-out: it does not compete for a hidden k-WTA slot and
        // its membrane is not in `scores`. The dense-slice API this replaced
        // wrote a weight into every slot, so cell 2 was scaled by phi(0 - 2.0)
        // = exp(-2) and its credit quietly shrank by 86% for no stated reason.
        let base = PostSynapticCredit::from_values(vec![1.0, 1.0, 1.0]);
        let mut scaled = MarginScaledCredit::new(base, 3);
        scaled.update_margins_for(&[(0, 1.0), (1, 2.0)], 2.0, 1.0);
        assert_eq!(
            scaled.for_post(2).to_bits(),
            1.0_f32.to_bits(),
            "a non-competing post was rescaled by the competition's margin"
        );
    }

    #[test]
    fn a_degenerate_margin_disables_scaling_rather_than_zeroing_credit() {
        let base = PostSynapticCredit::from_values(vec![1.0, 1.0]);
        let mut scaled = MarginScaledCredit::new(base, 2);
        scaled.update_margins_for(&[(0, 1.0), (1, 2.0)], f32::NEG_INFINITY, 1.0);
        // Nothing lost, so there is no boundary. Credit scaling must fall back
        // to neutral; `margin_weight` itself answers 0.0 for the same inputs,
        // and the two conventions are deliberately not the same function.
        assert_eq!(scaled.for_post(0).to_bits(), 1.0_f32.to_bits());
        assert_eq!(scaled.for_post(1).to_bits(), 1.0_f32.to_bits());
        assert_eq!(margin_weight(1.0, f32::NEG_INFINITY, 1.0), 0.0);
    }

    #[test]
    fn margin_weight_peaks_at_the_boundary_and_is_symmetric() {
        let sigma = 2.0;
        assert!((margin_weight(5.0, 5.0, sigma) - 1.0).abs() < 1e-6);
        let above = margin_weight(6.5, 5.0, sigma);
        let below = margin_weight(3.5, 5.0, sigma);
        assert_eq!(
            above.to_bits(),
            below.to_bits(),
            "a winner and a loser equally far from the boundary must weigh the same"
        );
        assert!(above < 1.0 && above > 0.0);
        // Degenerate widths are refusals, not silent full credit.
        assert_eq!(margin_weight(5.0, 5.0, 0.0), 0.0);
        assert_eq!(margin_weight(5.0, 5.0, f32::NAN), 0.0);
        assert_eq!(margin_weight(f32::NAN, 5.0, sigma), 0.0);
    }

    #[test]
    fn credit_view_and_reuse_apis_match_allocating_paths_bit_for_bit() {
        // ReinforceFeedback: credit_view and credit_into vs credit.
        let rfb = ReinforceFeedback::new(32, 999);
        let directional = reinforce_term(1.0, 1.0, 0.37);
        let owned = rfb.credit(directional);
        let view = rfb.credit_view(directional);
        assert!(view.is_guaranteed_finite());
        assert_eq!(view.len(), 32);
        assert!(!view.is_empty());
        let mut reused = PostSynapticCredit::zeros(4);
        rfb.credit_into(directional, &mut reused);
        for post in 0..35u32 {
            assert_eq!(
                view.for_post(post).to_bits(),
                owned.for_post(post).to_bits()
            );
            assert_eq!(
                reused.for_post(post).to_bits(),
                owned.for_post(post).to_bits()
            );
        }

        // Overflow guard: max_abs_weight * scale.abs() overflowing to Inf must report !is_guaranteed_finite.
        let huge_fb = ReinforceFeedback::from_weights(vec![2.0, -0.5]);
        let overflow_view = huge_fb.credit_view(f32::MAX);
        assert!(!overflow_view.is_guaranteed_finite());
        assert!(overflow_view.for_post(0).is_infinite());

        // LearnedReinforceFeedback: credit_view and credit_into after update.
        let mut lfb = LearnedReinforceFeedback::new(16, 42, 0.15);
        let acts: Vec<f32> = (0..16).map(|i| (i as f32) * 0.1).collect();
        lfb.update(-0.6, &acts);
        let l_owned = lfb.credit(-0.45);
        let l_view = lfb.credit_view(-0.45);
        assert!(l_view.is_guaranteed_finite());
        lfb.credit_into(-0.45, &mut reused);
        for post in 0..18u32 {
            assert_eq!(
                l_view.for_post(post).to_bits(),
                l_owned.for_post(post).to_bits()
            );
            assert_eq!(
                reused.for_post(post).to_bits(),
                l_owned.for_post(post).to_bits()
            );
        }

        // FixedRandomFeedback: project_into vs project, plus reset_zeros capacity reuse.
        let dfa = FixedRandomFeedback::new(24, 3, 77);
        let err = [-0.25f32, 0.5, -0.75];
        let proj_owned = dfa.project(&err);
        let mut proj_buf = PostSynapticCredit::zeros(24);
        let ptr_before = proj_buf.values().as_ptr();
        dfa.project_into(&err, &mut proj_buf);
        assert_eq!(proj_buf.values().as_ptr(), ptr_before);
        for (a, b) in proj_buf.values().iter().zip(proj_owned.values().iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        proj_buf.reset_zeros(24);
        assert_eq!(proj_buf.values().as_ptr(), ptr_before);
        assert!(proj_buf.values().iter().all(|&x| x.to_bits() == 0));

        // MultiChannelNeuromodulator: compute_signal_into matches components-based sum bit-for-bit.
        let mc = MultiChannelNeuromodulator::new(16, 123, 0.05);
        let v_soma: Vec<f32> = (0..16).map(|i| (i as f32) * 0.12 - 0.5).collect();
        let comps = mc.components(0.65, &v_soma, 1.0, 4.0);
        let sig_owned = mc.compute_signal(1.0, 0.65, &v_soma, 1.0, 4.0);
        let mut sig_buf = PostSynapticCredit::zeros(16);
        let sig_ptr = sig_buf.values().as_ptr();
        mc.compute_signal_into(1.0, 0.65, &v_soma, 1.0, 4.0, &mut sig_buf);
        assert_eq!(sig_buf.values().as_ptr(), sig_ptr);
        for i in 0..16 {
            let expected = mc.da_weight * comps.dopamine.for_post(i as u32)
                + mc.ach_weight * comps.acetylcholine.for_post(i as u32)
                + mc.ne_weight * comps.noradrenaline.for_post(i as u32);
            assert_eq!(sig_owned.for_post(i as u32).to_bits(), expected.to_bits());
            assert_eq!(sig_buf.for_post(i as u32).to_bits(), expected.to_bits());
        }
    }
}
