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

    /// Project one output-error vector into per-postsynaptic credit.
    pub fn project(&self, output_error: &[f32]) -> PostSynapticCredit {
        assert_eq!(
            output_error.len(),
            self.n_outputs,
            "DFA output-error width mismatch"
        );
        assert!(
            output_error.iter().all(|x| x.is_finite()),
            "DFA output errors must be finite"
        );
        let mut values = vec![0.0f32; self.n_posts];
        for (post, value) in values.iter_mut().enumerate() {
            let row = &self.weights[post * self.n_outputs..(post + 1) * self.n_outputs];
            *value = row
                .iter()
                .zip(output_error.iter())
                .map(|(w, e)| w * e)
                .sum();
        }
        PostSynapticCredit::from_values(values)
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
        let weights = (0..n_posts).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
        Self { weights }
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
        Self { weights }
    }

    /// Per-postsynaptic credit `B_i · directional` (typically [`reinforce_term`]).
    pub fn credit(&self, directional: f32) -> PostSynapticCredit {
        assert!(directional.is_finite(), "directional term must be finite");
        PostSynapticCredit::from_values(self.weights.iter().map(|b| b * directional).collect())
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
    pub lr_b: f32,
}

impl LearnedReinforceFeedback {
    pub fn new(n_posts: usize, seed: u64, lr_b: f32) -> Self {
        let base = ReinforceFeedback::new(n_posts, seed);
        Self {
            weights: base.weights().to_vec(),
            lr_b,
        }
    }

    pub fn credit(&self, directional: f32) -> PostSynapticCredit {
        assert!(directional.is_finite(), "directional term must be finite");
        PostSynapticCredit::from_values(self.weights.iter().map(|b| b * directional).collect())
    }

    pub fn update(&mut self, directional: f32, post_activities: &[f32]) {
        assert_eq!(post_activities.len(), self.weights.len());
        for (b, &act) in self.weights.iter_mut().zip(post_activities.iter()) {
            let db = self.lr_b * directional * act;
            *b = (*b + db).clamp(-1.0, 1.0);
        }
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

    pub fn compute_signal(
        &self,
        _reward: f32,
        rpe: f32,
        v_soma: &[f32],
        theta: f32,
        beta: f32,
    ) -> PostSynapticCredit {
        let components = self.components(rpe, v_soma, theta, beta);
        let mut credit = PostSynapticCredit::zeros(v_soma.len());
        for i in 0..v_soma.len() {
            let total_signal = self.da_weight * components.dopamine.for_post(i as u32)
                + self.ach_weight * components.acetylcholine.for_post(i as u32)
                + self.ne_weight * components.noradrenaline.for_post(i as u32);
            credit.set(i as u32, total_signal);
        }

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
}

/// Elementwise per-synapse clamp bound for Kolen-Pollack local feedback.
///
/// Strictly per-synapse: never computes an L2 or cross-layer norm.
pub const KP_SYNAPSE_CLAMP: f32 = 5.0;

/// Operation-conditioned Kolen-Pollack (1994) feedback alignment implementing
/// [`CreditSignal`] with strictly per-synapse clamping (`clamp(-5.0, 5.0)`)
/// and zero global norm coupling.
///
/// Each inter-layer transition `(layer -> layer + 1)` maintains a separate
/// feedback weight table per discrete operation `op`. On each example:
/// 1. [`Self::compute_credit`] routes terminal error down through the active
///    operation's feedback weights, modulated by the STE soft weights of the
///    next layer, clamping every postsynaptic credit elementwise to
///    `[-KP_SYNAPSE_CLAMP, KP_SYNAPSE_CLAMP]`.
/// 2. [`Self::update_feedback`] applies a strictly per-synapse Kolen-Pollack
///    update (`lr_b * (pre * post_signal).clamp(-5.0, 5.0) - decay_b * b`)
///    so feedback weights align with forward weights over training without
///    weight transport and without any cross-synapse or cross-layer norm.
///
/// Memory is strictly `O(cells + synapses)`.
#[derive(Clone, Debug, PartialEq)]
pub struct OperationConditionedKolenPollackFeedback {
    depth: usize,
    n_cells: usize,
    n_operations: usize,
    n_outputs: usize,
    pub lr_b: f32,
    pub decay_b: f32,
    layer_cell_offsets: Vec<CellId>,
    readout_cell_offset: CellId,
    /// Hidden feedback weights indexed by `[layer][op][pre_i][post_j]`
    /// for `layer in 0..(depth - 1)`.
    b_hidden: Vec<f32>,
    /// Readout feedback weights indexed by `[hidden_i][out_c]`.
    b_readout: Vec<f32>,
    /// Per-cell credit buffer addressed by `CellId` for [`CreditSignal`].
    credit_buffer: Vec<f32>,
    /// Per-layer credit scratch (`depth × n_cells`).
    layer_deltas: Vec<Vec<f32>>,
}

impl OperationConditionedKolenPollackFeedback {
    /// Seed mix for deterministic feedback initialization.
    pub const SEED_MIX: u64 = 0x00C3_F3A1_4B9D_7125;

    /// Construct a seeded operation-conditioned Kolen-Pollack feedback module.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        depth: usize,
        n_cells: usize,
        n_operations: usize,
        n_outputs: usize,
        lr_b: f32,
        decay_b: f32,
        layer_cell_offsets: Vec<CellId>,
        readout_cell_offset: CellId,
        total_cells: usize,
        seed: u64,
    ) -> Self {
        assert!(depth >= 1, "Kolen-Pollack feedback requires depth >= 1");
        assert!(n_cells >= 1, "Kolen-Pollack feedback requires n_cells >= 1");
        assert!(
            n_operations >= 1,
            "Kolen-Pollack feedback requires n_operations >= 1"
        );
        assert!(
            n_outputs >= 1,
            "Kolen-Pollack feedback requires n_outputs >= 1"
        );
        assert!(
            lr_b.is_finite() && lr_b >= 0.0,
            "lr_b must be finite and non-negative"
        );
        assert!(
            decay_b.is_finite() && decay_b >= 0.0,
            "decay_b must be finite and non-negative"
        );
        assert_eq!(
            layer_cell_offsets.len(),
            depth,
            "layer_cell_offsets length must equal depth"
        );
        for &offset in &layer_cell_offsets {
            assert!(
                (offset as usize) + n_cells <= total_cells,
                "layer cell range exceeds total_cells"
            );
        }
        assert!(
            (readout_cell_offset as usize) + n_outputs <= total_cells,
            "readout cell range exceeds total_cells"
        );

        let mut rng = Rng::new(seed ^ Self::SEED_MIX);
        let hidden_transitions = depth.saturating_sub(1);
        let hidden_scale = 1.0 / (n_cells as f32).sqrt();
        let b_hidden = (0..hidden_transitions * n_operations * n_cells * n_cells)
            .map(|_| (rng.next_f32() * 2.0 - 1.0) * hidden_scale)
            .collect();
        let readout_scale = 1.0 / (n_outputs as f32).sqrt();
        let b_readout = (0..n_cells * n_outputs)
            .map(|_| (rng.next_f32() * 2.0 - 1.0) * readout_scale)
            .collect();

        Self {
            depth,
            n_cells,
            n_operations,
            n_outputs,
            lr_b,
            decay_b,
            layer_cell_offsets,
            readout_cell_offset,
            b_hidden,
            b_readout,
            credit_buffer: vec![0.0; total_cells],
            layer_deltas: vec![vec![0.0; n_cells]; depth],
        }
    }

    #[inline]
    fn hidden_index(&self, layer: usize, op: usize, pre_i: usize, post_j: usize) -> usize {
        ((layer * self.n_operations + op) * self.n_cells + pre_i) * self.n_cells + post_j
    }

    #[inline]
    fn readout_index(&self, hidden_i: usize, out_c: usize) -> usize {
        hidden_i * self.n_outputs + out_c
    }

    /// Borrow hidden feedback weights for inspection and determinism tests.
    #[inline]
    pub fn hidden_weights(&self) -> &[f32] {
        &self.b_hidden
    }

    /// Borrow readout feedback weights for inspection and determinism tests.
    #[inline]
    pub fn readout_weights(&self) -> &[f32] {
        &self.b_readout
    }

    /// Borrow the latest per-layer delta vector for `layer`.
    #[inline]
    pub fn layer_delta(&self, layer: usize) -> &[f32] {
        &self.layer_deltas[layer]
    }

    /// True if every stored feedback weight and credit value is finite.
    pub fn all_finite(&self) -> bool {
        self.b_hidden.iter().all(|w| w.is_finite())
            && self.b_readout.iter().all(|w| w.is_finite())
            && self.credit_buffer.iter().all(|c| c.is_finite())
    }

    /// Compute operation-conditioned per-cell credit from `terminal_error` and
    /// each layer's soft STE weights, populating `self` as a [`CreditSignal`].
    ///
    /// Every credit entry is clamped elementwise to
    /// `[-KP_SYNAPSE_CLAMP, KP_SYNAPSE_CLAMP]` with zero global norm calls.
    pub fn compute_credit(
        &mut self,
        operations: &[usize],
        layer_ste_weights: &[&[f32]],
        terminal_error: &[f32],
    ) {
        assert_eq!(operations.len(), self.depth, "operations length mismatch");
        assert_eq!(
            layer_ste_weights.len(),
            self.depth,
            "layer_ste_weights length mismatch"
        );
        assert_eq!(
            terminal_error.len(),
            self.n_outputs,
            "terminal_error width mismatch"
        );
        assert!(
            terminal_error.iter().all(|e| e.is_finite()),
            "terminal_error must be finite"
        );
        for (layer, weights) in layer_ste_weights.iter().enumerate() {
            assert_eq!(
                weights.len(),
                self.n_cells,
                "layer {layer} STE weight width mismatch"
            );
            assert!(
                weights.iter().all(|w| w.is_finite()),
                "layer {layer} STE weights must be finite"
            );
        }

        self.credit_buffer.fill(0.0);

        // Readout cells receive clamped terminal error directly.
        let ro_base = self.readout_cell_offset as usize;
        for c in 0..self.n_outputs {
            self.credit_buffer[ro_base + c] =
                terminal_error[c].clamp(-KP_SYNAPSE_CLAMP, KP_SYNAPSE_CLAMP);
        }

        // Top hidden layer receives readout feedback projection.
        let top = self.depth - 1;
        let top_base = self.layer_cell_offsets[top] as usize;
        for i in 0..self.n_cells {
            let mut acc = 0.0f32;
            for c in 0..self.n_outputs {
                acc += self.b_readout[self.readout_index(i, c)] * terminal_error[c];
            }
            let delta = acc.clamp(-KP_SYNAPSE_CLAMP, KP_SYNAPSE_CLAMP);
            self.layer_deltas[top][i] = delta;
            self.credit_buffer[top_base + i] = delta;
        }

        // Lower hidden layers receive operation-conditioned feedback modulated
        // by the downstream layer's STE soft weights.
        for layer in (0..top).rev() {
            let op = operations[layer + 1];
            assert!(
                op < self.n_operations,
                "operation {op} out of range (n_operations={})",
                self.n_operations
            );
            let layer_base = self.layer_cell_offsets[layer] as usize;
            let next_ste = layer_ste_weights[layer + 1];
            for i in 0..self.n_cells {
                let mut acc = 0.0f32;
                let row_start = self.hidden_index(layer, op, i, 0);
                for j in 0..self.n_cells {
                    let post_mod = (self.layer_deltas[layer + 1][j] * next_ste[j])
                        .clamp(-KP_SYNAPSE_CLAMP, KP_SYNAPSE_CLAMP);
                    acc += self.b_hidden[row_start + j] * post_mod;
                }
                let delta = acc.clamp(-KP_SYNAPSE_CLAMP, KP_SYNAPSE_CLAMP);
                self.layer_deltas[layer][i] = delta;
                self.credit_buffer[layer_base + i] = delta;
            }
        }
    }

    /// Update feedback weights via strictly per-synapse Kolen-Pollack
    /// plasticity with elementwise `clamp(-5.0, 5.0)` and weight decay.
    ///
    /// Each synapse `(i, j)` updates purely from its own presynaptic activity,
    /// its own postsynaptic credit signal, and its own current weight — zero
    /// global norm reductions or cross-synapse coupling.
    pub fn update_feedback(
        &mut self,
        operations: &[usize],
        layer_activities: &[&[f32]],
        layer_ste_weights: &[&[f32]],
        terminal_error: &[f32],
    ) {
        assert_eq!(operations.len(), self.depth, "operations length mismatch");
        assert_eq!(
            layer_activities.len(),
            self.depth,
            "layer_activities length mismatch"
        );
        assert_eq!(
            layer_ste_weights.len(),
            self.depth,
            "layer_ste_weights length mismatch"
        );
        assert_eq!(
            terminal_error.len(),
            self.n_outputs,
            "terminal_error width mismatch"
        );

        // Readout feedback weights: each (hidden_i, out_c) updates independently.
        let top = self.depth - 1;
        let top_act = layer_activities[top];
        assert_eq!(top_act.len(), self.n_cells);
        for i in 0..self.n_cells {
            let pre_i = top_act[i];
            for c in 0..self.n_outputs {
                let grad = (pre_i * terminal_error[c]).clamp(-KP_SYNAPSE_CLAMP, KP_SYNAPSE_CLAMP);
                let idx = self.readout_index(i, c);
                let w = self.b_readout[idx];
                self.b_readout[idx] = w + self.lr_b * grad - self.decay_b * w;
            }
        }

        // Hidden feedback weights: only the active operation `operations[layer + 1]`
        // updates, strictly per-synapse (pre_i, post_j).
        for layer in 0..top {
            let op = operations[layer + 1];
            assert!(op < self.n_operations, "operation {op} out of range");
            let pre_act = layer_activities[layer];
            let next_ste = layer_ste_weights[layer + 1];
            assert_eq!(pre_act.len(), self.n_cells);
            assert_eq!(next_ste.len(), self.n_cells);
            for i in 0..self.n_cells {
                let pre_i = pre_act[i];
                let row_start = self.hidden_index(layer, op, i, 0);
                for j in 0..self.n_cells {
                    let post_signal = self.layer_deltas[layer + 1][j] * next_ste[j];
                    let grad = (pre_i * post_signal).clamp(-KP_SYNAPSE_CLAMP, KP_SYNAPSE_CLAMP);
                    let w = self.b_hidden[row_start + j];
                    self.b_hidden[row_start + j] = w + self.lr_b * grad - self.decay_b * w;
                }
            }
        }
    }
}

impl CreditSignal for OperationConditionedKolenPollackFeedback {
    #[inline]
    fn for_post(&self, post: CellId) -> f32 {
        self.credit_buffer
            .get(post as usize)
            .copied()
            .unwrap_or(0.0)
    }

    #[inline]
    fn is_guaranteed_finite(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod kolen_pollack_tests {
    use super::*;

    fn make_kp(seed: u64) -> OperationConditionedKolenPollackFeedback {
        // depth=3, n_cells=4, n_operations=2, n_outputs=4
        // layer offsets: 0, 4, 8; readout offset: 12; total_cells: 16
        OperationConditionedKolenPollackFeedback::new(
            3,
            4,
            2,
            4,
            0.05,
            0.01,
            vec![0, 4, 8],
            12,
            16,
            seed,
        )
    }

    #[test]
    fn kp_feedback_updates_each_synapse_independently_without_global_norm() {
        let mut base = make_kp(42);
        let mut perturbed = make_kp(42);

        let ops = [0, 1, 0];
        let ste0 = [1.0, 0.5, 0.2, 0.1];
        let ste1 = [0.8, 1.0, 0.3, 0.2];
        let ste2 = [1.0, 0.6, 0.4, 0.1];
        let ste: [&[f32]; 3] = [&ste0, &ste1, &ste2];
        let err = [0.7, -0.2, -0.3, -0.2];

        base.compute_credit(&ops, &ste, &err);
        perturbed.compute_credit(&ops, &ste, &err);

        let act0_base = [1.0, 0.0, 0.5, 0.25];
        let act1_base = [0.5, 1.0, 0.0, 0.25];
        let act2_base = [0.25, 0.5, 1.0, 0.0];

        // Perturb ONLY cell 0 of layer 0 to a massive value (1e6) that hits
        // the per-synapse clamp(-5.0, 5.0). If any global norm reduction
        // existed across synapses or layers, other synapses would change.
        let act0_pert = [1.0e6, 0.0, 0.5, 0.25];

        base.update_feedback(&ops, &[&act0_base, &act1_base, &act2_base], &ste, &err);
        perturbed.update_feedback(&ops, &[&act0_pert, &act1_base, &act2_base], &ste, &err);

        // Readout weights must be bit-identical (zero cross-layer coupling).
        assert_eq!(
            base.readout_weights()
                .iter()
                .map(|w| w.to_bits())
                .collect::<Vec<_>>(),
            perturbed
                .readout_weights()
                .iter()
                .map(|w| w.to_bits())
                .collect::<Vec<_>>(),
            "perturbing layer 0 activity altered readout feedback weights (global coupling)"
        );

        // In layer 0, op 1: synapses with pre_i != 0 must be bit-identical.
        for pre_i in 1..4 {
            for post_j in 0..4 {
                let idx = base.hidden_index(0, 1, pre_i, post_j);
                assert_eq!(
                    base.hidden_weights()[idx].to_bits(),
                    perturbed.hidden_weights()[idx].to_bits(),
                    "synapse (pre={pre_i}, post={post_j}) was perturbed by pre=0 (global norm coupling)"
                );
            }
        }

        // Layer 1, op 0 must be bit-identical.
        for pre_i in 0..4 {
            for post_j in 0..4 {
                let idx = base.hidden_index(1, 0, pre_i, post_j);
                assert_eq!(
                    base.hidden_weights()[idx].to_bits(),
                    perturbed.hidden_weights()[idx].to_bits(),
                    "layer 1 synapse (pre={pre_i}, post={post_j}) was perturbed by layer 0"
                );
            }
        }

        // Verify the perturbed synapse (pre=0) actually clamped at +-5.0 rather than exploding.
        let mut init = make_kp(42);
        init.compute_credit(&ops, &ste, &err);
        for post_j in 0..4 {
            let idx = base.hidden_index(0, 1, 0, post_j);
            let w0 = init.hidden_weights()[idx];
            let expected_sign = (init.layer_delta(1)[post_j] * ste1[post_j]).signum();
            let expected = w0 + 0.05 * (expected_sign * KP_SYNAPSE_CLAMP) - 0.01 * w0;
            if init.layer_delta(1)[post_j] != 0.0 {
                assert!(
                    (perturbed.hidden_weights()[idx] - expected).abs() < 1e-6,
                    "per-synapse clamp(-5.0, 5.0) did not cap gradient cleanly"
                );
            }
        }
        assert!(perturbed.all_finite());
    }

    #[test]
    fn kp_feedback_is_operation_conditioned() {
        let mut kp_op0 = make_kp(99);
        let mut kp_op1 = make_kp(99);
        let ste_unit = [1.0; 4];
        let ste: [&[f32]; 3] = [&ste_unit, &ste_unit, &ste_unit];
        let err = [1.0, -0.5, 0.25, -0.75];

        kp_op0.compute_credit(&[0, 0, 0], &ste, &err);
        kp_op1.compute_credit(&[0, 1, 0], &ste, &err);

        // Layer 0 credits must differ because layer 1 used op=0 vs op=1.
        let c0: Vec<f32> = (0..4).map(|id| kp_op0.for_post(id)).collect();
        let c1: Vec<f32> = (0..4).map(|id| kp_op1.for_post(id)).collect();
        assert_ne!(c0, c1, "layer 0 credit must depend on operation at layer 1");

        // Updating with op=0 at layer 1 must leave op=1 weights bit-identical.
        let before_op1: Vec<u32> = (0..4)
            .flat_map(|i| (0..4).map(move |j| (i, j)))
            .map(|(i, j)| kp_op0.hidden_weights()[kp_op0.hidden_index(0, 1, i, j)].to_bits())
            .collect();
        let act = [1.0; 4];
        kp_op0.update_feedback(&[0, 0, 0], &[&act, &act, &act], &ste, &err);
        let after_op1: Vec<u32> = (0..4)
            .flat_map(|i| (0..4).map(move |j| (i, j)))
            .map(|(i, j)| kp_op0.hidden_weights()[kp_op0.hidden_index(0, 1, i, j)].to_bits())
            .collect();
        assert_eq!(
            before_op1, after_op1,
            "inactive operation feedback weights must not mutate"
        );
    }

    #[test]
    fn kp_feedback_is_deterministic_and_bounded() {
        let mut a = make_kp(777);
        let mut b = make_kp(777);
        let ste_unit = [1.0; 4];
        let ste: [&[f32]; 3] = [&ste_unit, &ste_unit, &ste_unit];
        let err = [100.0, -100.0, 50.0, -50.0];

        a.compute_credit(&[1, 0, 1], &ste, &err);
        b.compute_credit(&[1, 0, 1], &ste, &err);
        assert_eq!(a, b);
        assert!(a.is_guaranteed_finite());
        for id in 0..16u32 {
            let c = a.for_post(id);
            assert!(c.is_finite());
            assert!(
                (-KP_SYNAPSE_CLAMP..=KP_SYNAPSE_CLAMP).contains(&c),
                "credit {c} for cell {id} exceeded clamp bound"
            );
        }
    }
}
