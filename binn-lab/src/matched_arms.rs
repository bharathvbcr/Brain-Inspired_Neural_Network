//! Shared type-safe constructor for matched-architecture arms.
//!
//! Constructing every arm in a matched-architecture runner from a single
//! [`MatchedArmBuilder`] guarantees that every arm and its ceiling share the
//! exact same [`MatchedForward`] topology (eliminating silent cross-arm graph
//! mismatches such as forgetting `config.forward` on a contrast arm).

use binn_learn::{
    MatchedBroadcastErr, MatchedDfa, MatchedEventProp, MatchedForward, MatchedGradient,
    MatchedLocal, MatchedRlFlat, MatchedRlGraded, MatchedRlReinforceFb,
};

/// Single-source-of-truth builder for paired matched-architecture arms.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MatchedArmBuilder {
    forward: MatchedForward,
    hidden: usize,
    beta: f32,
    seed: u64,
}

impl MatchedArmBuilder {
    /// Creates a builder bound to one [`MatchedForward`] topology, hidden
    /// width, surrogate steepness `beta`, and initialization `seed`.
    pub const fn new(forward: MatchedForward, hidden: usize, beta: f32, seed: u64) -> Self {
        Self {
            forward,
            hidden,
            beta,
            seed,
        }
    }

    /// Returns the shared forward topology used by every arm built here.
    pub const fn forward(&self) -> MatchedForward {
        self.forward
    }

    /// Builds the SuperSpike BPTT ceiling arm on `self.forward`.
    pub fn gradient(&self, lr: f32) -> MatchedGradient {
        MatchedGradient::on(self.forward, self.hidden, lr, self.beta, self.seed)
    }

    /// Builds the local broadcast three-factor arm on `self.forward`.
    pub fn local(&self, eta: f32, lambda: f32) -> MatchedLocal {
        MatchedLocal::on(self.forward, self.hidden, eta, lambda, self.beta, self.seed)
    }

    /// Builds the EventProp-style adjoint arm on `self.forward`.
    pub fn eventprop(&self, lr: f32) -> MatchedEventProp {
        MatchedEventProp::on(self.forward, self.hidden, lr, self.beta, self.seed)
    }

    /// Builds the graded-error DFA arm on `self.forward`.
    pub fn dfa(&self, eta: f32, lambda: f32) -> MatchedDfa {
        MatchedDfa::on(self.forward, self.hidden, eta, lambda, self.beta, self.seed)
    }

    /// Builds the graded-error broadcast contrast arm on `self.forward`.
    pub fn broadcast_err(&self, eta: f32, lambda: f32) -> MatchedBroadcastErr {
        MatchedBroadcastErr::on(self.forward, self.hidden, eta, lambda, self.beta, self.seed)
    }

    /// Builds the graded-reward RL arm on `self.forward`.
    pub fn rl_graded(&self, eta: f32, lambda: f32) -> MatchedRlGraded {
        MatchedRlGraded::on(self.forward, self.hidden, eta, lambda, self.beta, self.seed)
    }

    /// Builds the REINFORCE × frozen feedback RL arm on `self.forward`.
    pub fn rl_reinforce_fb(&self, eta: f32, lambda: f32) -> MatchedRlReinforceFb {
        MatchedRlReinforceFb::on(self.forward, self.hidden, eta, lambda, self.beta, self.seed)
    }

    /// Builds the flat ±1 broadcast RL contrast arm on `self.forward`.
    pub fn rl_flat(&self, eta: f32, lambda: f32) -> MatchedRlFlat {
        MatchedRlFlat::on(self.forward, self.hidden, eta, lambda, self.beta, self.seed)
    }
}
