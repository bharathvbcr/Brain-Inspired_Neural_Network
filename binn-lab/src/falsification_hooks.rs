//! Falsification and mechanistic ablation control switches for gate runners.
//!
//! Kept deliberately separate from [`crate::Config`], [`crate::C2Config`], and
//! [`crate::R2Config`] so default config hashes (`c1-118207fbc3eaba53`,
//! `r2-afafa0fa6f43e3fc`, etc.) and standalone binary behaviors remain
//! bit-identical.

use binn_engine::DendriteMode;

/// Declarative control/ablation overrides applied to a single gate runner arm.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FalsificationControls {
    /// Negative control: shuffle training labels while preserving features and test labels.
    pub shuffled_labels: bool,
    /// Negative control: freeze all synaptic weights (bypass plasticity updates).
    pub frozen_weights: bool,
    /// Mechanistic control: restrict plasticity updates to postsynaptic readout cells only.
    pub readout_only: bool,
    /// Mechanistic ablation: bypass k-WTA lateral inhibition so all positive-drive hidden cells fire.
    pub bypass_kwta: bool,
    /// Dendritic compartment mode (`Linear`, `NonlinearPlateau`, or `SingleCompartment`).
    pub dendrite_mode: DendriteMode,
    /// Mechanistic ablation: disable eligibility traces (`e ≡ 0`).
    pub disable_eligibility: bool,
    /// Mechanistic ablation: disable neuromodulators (`M ≡ 0`).
    pub disable_modulator: bool,
    /// Mechanistic ablation: replace neuromodulator with a constant scalar (e.g. `Some(1.0)`).
    pub constant_modulator: Option<f32>,
}

impl FalsificationControls {
    /// Default full model (no ablations, linear dendrites).
    #[inline]
    pub fn baseline() -> Self {
        Self::default()
    }
}
