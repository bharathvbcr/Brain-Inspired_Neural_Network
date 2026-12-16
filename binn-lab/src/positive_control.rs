//! Protocol-level Gate-G2 positive control contract.
//!
//! Every C1 spiking protocol runner must implement [`PositiveControlRunner`]
//! with [`PositiveControlScope::ActiveRule`], verifying that its own active
//! plasticity rule and graph clear the positive-control sanity check instead of
//! delegating to default C1 broadcast ±1.

/// Declares which plasticity rule executes during Gate-G2 positive controls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PositiveControlScope {
    /// Positive control runs the runner's active plasticity rule on its own graph.
    ActiveRule,
}

/// Outcome of a single-seed Gate-G2 positive control evaluation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PositiveControlOutcome {
    pub accuracy: f32,
    pub scope: PositiveControlScope,
}

impl PositiveControlOutcome {
    /// Constructs an outcome tagged with [`PositiveControlScope::ActiveRule`].
    pub const fn active_rule(accuracy: f32) -> Self {
        Self {
            accuracy,
            scope: PositiveControlScope::ActiveRule,
        }
    }
}

/// Trait implemented by every C1 spiking runner to execute Gate-G2 positive
/// controls through its own active plasticity rule.
pub trait PositiveControlRunner {
    type Config;

    /// Returns the positive-control scope enforced by this runner.
    fn positive_control_scope(&self) -> PositiveControlScope {
        PositiveControlScope::ActiveRule
    }

    /// Runs the Gate-G2 positive control for `seed` under the runner's active
    /// plasticity rule and graph.
    fn run_active_positive_control(
        &self,
        config: &Self::Config,
        seed: u64,
    ) -> PositiveControlOutcome;
}
