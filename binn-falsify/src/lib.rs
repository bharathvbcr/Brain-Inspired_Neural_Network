//! Dedicated BINN falsification runner (`binn-falsify`).
//!
//! Isolates negative-control execution, mechanistic ablations, paired-seed
//! bootstrap confidence intervals, and automated gate verdict downgrades
//! behind the [`GateAdapter`] trait and [`FalsificationEvaluator`].

pub mod adapter;
pub mod evaluator;
pub mod manifest;
pub mod report;

pub use adapter::{
    build_adapter, G2Adapter, G3Adapter, G4Adapter, G5Adapter, GateAdapter, RawGateVerdict,
    SeedObservation,
};
pub use evaluator::{
    chance_upper_bound_95, paired_bootstrap_ci, AuditStatus, ControlAuditResult,
    FalsificationEvaluator, GateAuditReport, PairedInterval, PairedSeedOutcome,
};
pub use manifest::{ControlFamily, ControlId, ControlManifest, GateId, DEFAULT_CONTROLS_TOML};
pub use report::{render_json, render_markdown, AuditBundle};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn falsification_all_seven_controls_are_deterministic_on_paired_seeds() {
        let eval = FalsificationEvaluator::new(200, 0.05);
        let adapter = G2Adapter::new(true);
        let run_a = eval.evaluate_gate(&adapter, &ControlId::ALL);
        let run_b = eval.evaluate_gate(&adapter, &ControlId::ALL);
        assert_eq!(run_a, run_b);
        assert_eq!(run_a.controls.len(), ControlId::ALL.len());
    }
}
