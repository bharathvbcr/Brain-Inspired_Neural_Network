//! Matched-architecture DFA recipe (protocol v5) — config and hashing.
//!
//! Ports the directional graded-error + DFA feedback recipe from
//! `MATCHED_ARCH_DEEP_FINDINGS.md` onto the dense-LIF matched forward.
//! Isolated from protocol-v4 `c1-match-*` and from trial-isolation `c1-iso*`
//! (also numbered "5" in that family — distinct experiment / hash prefix).
//! Does **not** reopen `c1-118207fbc3eaba53`. G2 thresholds unchanged.

use crate::match_config::FORWARD_HASH_TAG;
use crate::matched_grid_tuner::HyperparamGrid;
use crate::Config;
use binn_learn::MatchedForward;

/// Protocol version for the matched-architecture DFA recipe.
pub const C1_DFA_PROTOCOL_VERSION: u64 = 5;

/// Protocol version for the opt-in matched-grid C1-DFA suite.
pub const C1_DFA_GRID_PROTOCOL_VERSION: u64 = 32;

/// Experiment name for the opt-in matched-grid C1-DFA preset.
pub const C1_DFA_GRID_EXPERIMENT: &str = "c1-dfa-grid";

/// Experiment name hashed into the scientific preset.
pub const C1_DFA_EXPERIMENT: &str = "c1-dfa";

/// Prefix for all C1-DFA config hashes.
pub const C1_DFA_HASH_PREFIX: &str = "c1-dfa-";

/// Chance baseline used in `gap_closed_dfa` (binary coincidence task).
pub const C1_DFA_CHANCE_BASELINE: f32 = 0.5;

/// The forward graph this suite has always run on, preserved as its default.
pub const DFAMATCHCONFIG_DEFAULT_FORWARD: MatchedForward = MatchedForward::FeedForward;

/// Public config for the matched-architecture DFA control.
#[derive(Clone, Debug, PartialEq)]
pub struct DfaMatchConfig {
    /// Substrate / schedule knobs shared with C1 where sensible.
    pub base: Config,
    /// Explicit protocol version (always 5 for this suite).
    pub protocol_version: u64,
    /// Chance accuracy used as the dense/chance floor in the gap metric.
    pub chance_baseline: f32,
    /// Minimum scientific seed count.
    pub scientific_n_seeds: usize,
    /// Development-only schedule marker.
    pub quick: bool,
    /// The forward graph the arm and its ceiling are both built on.
    ///
    /// Historically this suite's graph was `FeedForward`, chosen by which
    /// constructor the runner happened to call and recorded nowhere. It is now
    /// named so that a number can be read without consulting the source, and
    /// so that the same arm can be run on the other graph.
    pub forward: MatchedForward,
    /// Optional preregistered hyperparameter grid for opt-in matched-grid tuning.
    /// `None` preserves legacy fixed-schedule presets and hashes verbatim.
    pub grid: Option<HyperparamGrid>,
}

impl DfaMatchConfig {
    /// Full n=20 scientific schedule. Distinct seed lineage from v2/v3/v4.
    pub fn scientific() -> Self {
        let mut base = Config::c1_default();
        base.experiment = C1_DFA_EXPERIMENT.into();
        base.master_seed = 0xC1D5_A400_0001;
        base.n_seeds = 20;
        base.quick = false;
        // Graded supervised error is denser than ±1 reward; use the NumPy
        // preview η=0.05 (production three-factor η=0.35 destabilizes this rule).
        base.eta = 0.05;
        // NumPy preview used lam=0; small λ can erase weak DFA updates.
        base.lambda = 0.0;
        Self {
            protocol_version: C1_DFA_PROTOCOL_VERSION,
            chance_baseline: C1_DFA_CHANCE_BASELINE,
            scientific_n_seeds: 20,
            quick: false,
            forward: DFAMATCHCONFIG_DEFAULT_FORWARD,
            grid: None,
            base,
        }
    }

    /// Development/PILOT schedule (not a scientific verdict).
    pub fn quick() -> Self {
        let mut c = Self::scientific();
        c.base.experiment = format!("{C1_DFA_EXPERIMENT}-quick");
        c.base.master_seed = 0xC1D5_D3ED_0001;
        c.base.n_seeds = 5;
        c.base.n_train = 48;
        c.base.n_test = 24;
        c.base.n_hidden = 128;
        c.base.bptt_epochs = 60;
        c.base.quick = true;
        c.quick = true;
        c
    }

    /// Opt-in protocol 32: scientific matched-grid DFA tuning with nested validation.
    pub fn matched_grid() -> Self {
        let mut c = Self::scientific();
        c.base.experiment = C1_DFA_GRID_EXPERIMENT.into();
        c.base.master_seed = 0xC1D5_6A1D_0032;
        c.protocol_version = C1_DFA_GRID_PROTOCOL_VERSION;
        c.grid = Some(HyperparamGrid::c1_matched_default());
        c
    }

    /// Opt-in protocol 32 quick/PILOT matched-grid DFA schedule.
    pub fn matched_grid_quick() -> Self {
        let mut c = Self::quick();
        c.base.experiment = format!("{C1_DFA_GRID_EXPERIMENT}-quick");
        c.base.master_seed = 0xC1D5_6A1D_D332;
        c.protocol_version = C1_DFA_GRID_PROTOCOL_VERSION;
        c.base.n_seeds = 3;
        c.base.n_train = 32;
        c.base.n_test = 16;
        c.base.n_hidden = 64;
        c.grid = Some(HyperparamGrid::c1_matched_quick());
        c
    }

    /// True when this config enables opt-in matched-grid tuning.
    #[inline]
    pub fn is_matched_grid(&self) -> bool {
        self.grid.is_some()
    }

    pub fn known_presets() -> Vec<Self> {
        vec![
            Self::scientific(),
            Self::quick(),
            Self::matched_grid(),
            Self::matched_grid_quick(),
        ]
    }

    /// Stable hash over protocol 5 + all public scientific fields.
    pub fn hash(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325_u64;
        fn mix(h: &mut u64, word: u64) {
            *h ^= word;
            *h = (*h).wrapping_mul(0x0100_0000_01b3);
        }
        mix(&mut h, self.protocol_version);
        for b in self.base.experiment.as_bytes() {
            mix(&mut h, *b as u64);
        }
        mix(&mut h, self.base.master_seed);
        mix(&mut h, self.base.n_seeds as u64);
        mix(&mut h, self.base.sequence_len as u64);
        mix(&mut h, self.base.max_lag as u64);
        mix(&mut h, self.base.n_hidden as u64);
        mix(&mut h, self.base.n_train as u64);
        mix(&mut h, self.base.n_test as u64);
        mix(&mut h, self.base.bptt_epochs as u64);
        mix(&mut h, self.base.bptt_lr.to_bits() as u64);
        mix(&mut h, self.base.eta.to_bits() as u64);
        mix(&mut h, self.base.lambda.to_bits() as u64);
        mix(&mut h, self.base.surrogate_beta.to_bits() as u64);
        mix(&mut h, self.base.g2_min_gap_closed.to_bits() as u64);
        mix(&mut h, self.base.g2_min_accuracy.to_bits() as u64);
        mix(&mut h, self.base.g2_confidence_z.to_bits() as u64);
        mix(&mut h, self.base.g2_min_reference_gap.to_bits() as u64);
        mix(&mut h, self.chance_baseline.to_bits() as u64);
        mix(&mut h, self.scientific_n_seeds as u64);
        mix(&mut h, u64::from(self.quick));
        // The forward graph, and the input scale the whole matched family is
        // built at. Both are mixed unconditionally.
        //
        // `MATCHED_INPUT_SCALE` was NOT in this hash, and on 2026-08-25 that
        // stopped being survivable. The constant went 0.5 -> 2.0 in the silent-
        // initialisation repair, and re-running the archived config afterwards
        // produced `c1-eventprop-5bb083d5e88d0ad2` reporting **0.8900** where
        // the July record has the same hash at **0.5000**. A hash that
        // identifies an experiment must cover everything that changes its
        // result, or it silently names two.
        //
        // This does mean the archived hashes no longer resolve through
        // `from_hash`. That is the correct outcome and not a regression: this
        // binary genuinely cannot reproduce those numbers, and being told
        // "unknown hash" is strictly better than being handed different ones
        // under the name you asked for.
        mix(&mut h, FORWARD_HASH_TAG);
        mix(&mut h, u64::from(self.forward.is_recurrent()));
        mix(&mut h, binn_learn::MATCHED_INPUT_SCALE.to_bits() as u64);
        if let Some(grid) = &self.grid {
            grid.hash_into(&mut h);
        }
        h
    }

    pub fn hash_string(&self) -> String {
        format!("{C1_DFA_HASH_PREFIX}{:016x}", self.hash())
    }

    pub fn from_hash(hash: &str) -> Option<Self> {
        let trimmed = hash.trim();
        Self::known_presets()
            .into_iter()
            .find(|preset| trimmed.eq_ignore_ascii_case(&preset.hash_string()))
    }

    #[inline]
    pub fn seeds(&self) -> Vec<u64> {
        self.base.seeds()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Config, CreditArm, CreditConfig, MatchConfig, C1_ISOLATION_PROTOCOL_VERSION,
        C1_MATCH_PROTOCOL_VERSION, C1_PROTOCOL_VERSION, C1_SENSITIVITY_PROTOCOL_VERSION,
        CREDIT_HASH_PREFIX,
    };

    #[test]
    fn gate_thresholds_match_canonical_g2() {
        let canonical = Config::c1_default();
        let dfa = DfaMatchConfig::scientific();
        assert_eq!(C1_PROTOCOL_VERSION, 2);
        assert_eq!(dfa.protocol_version, C1_DFA_PROTOCOL_VERSION);
        assert_eq!(dfa.protocol_version, 5);
        assert_eq!(dfa.chance_baseline, 0.5);
        assert_eq!(dfa.base.g2_min_gap_closed, canonical.g2_min_gap_closed);
        assert_eq!(dfa.base.g2_min_accuracy, canonical.g2_min_accuracy);
        assert_eq!(dfa.base.g2_confidence_z, canonical.g2_confidence_z);
        assert_eq!(
            dfa.base.g2_min_reference_gap,
            canonical.g2_min_reference_gap
        );
        assert_eq!(canonical.hash_string(), "c1-118207fbc3eaba53");
    }

    #[test]
    fn hash_is_stable_and_distinct_from_v2_v3_v4_iso_and_credit() {
        let sci = DfaMatchConfig::scientific();
        let hash = sci.hash_string();
        assert!(hash.starts_with(C1_DFA_HASH_PREFIX));
        assert_ne!(hash, "c1-118207fbc3eaba53");
        assert_ne!(hash, Config::c1_default().hash_string());
        assert_ne!(hash, Config::c1_capacity_sensitivity().hash_string());
        assert_ne!(hash, Config::c1_temporal_pc_sensitivity().hash_string());
        assert_ne!(hash, MatchConfig::scientific().hash_string());
        assert_eq!(C1_SENSITIVITY_PROTOCOL_VERSION, 3);
        assert_eq!(C1_MATCH_PROTOCOL_VERSION, 4);
        assert_eq!(C1_ISOLATION_PROTOCOL_VERSION, 5); // same integer, different family
        assert_ne!(hash, Config::c1_isolation().hash_string());
        let credit = CreditConfig::scientific();
        for arm in CreditArm::ALL {
            let ch = credit.hash_string_for_arm(arm);
            assert!(ch.starts_with(CREDIT_HASH_PREFIX));
            assert_ne!(hash, ch);
        }
        assert_eq!(DfaMatchConfig::from_hash(&hash).as_ref(), Some(&sci));
        // The frozen scientific hash. It MOVED on 2026-08-25, deliberately, and
        // the retired value is recorded so the break is visible rather than
        // inferred:
        //
        //     retired: c1-dfa-c8c4fe0899908b84   (MATCHED_INPUT_SCALE = 0.5, and the scale absent
        //                       from the hash entirely)
        //     current: c1-dfa-f79c01ea36fe27d7   (MATCHED_INPUT_SCALE = 2.0, mixed in)
        //
        // The move retired the quick preset too -- one hash function, every
        // preset. It is recorded here for the same reason the scientific one
        // is, and is the `config hash:` header of the report beside it:
        //
        //     retired: c1-dfa-c887a1117d28d518   (quick -- results/c1_dfa_quick.md)
        //
        // The silent-initialisation repair moved the input scale 0.5 -> 2.0
        // while the constant was not part of the hash, so the retired value
        // named two different experiments -- `c1-dfa-c8c4fe0899908b84` appears in the
        // July record and, re-run afterwards, produced materially different
        // numbers under the same name. Mixing the scale in is what stops that;
        // this freeze is what stops the hash drifting again by accident.
        assert_eq!(hash, "c1-dfa-f79c01ea36fe27d7");
    }

    #[test]
    fn quick_hash_differs_and_seeds_are_disjoint() {
        let full = DfaMatchConfig::scientific();
        let quick = DfaMatchConfig::quick();
        assert_ne!(full.hash_string(), quick.hash_string());
        assert!(full
            .seeds()
            .iter()
            .all(|seed| !quick.seeds().contains(seed)));
        for preset in DfaMatchConfig::known_presets() {
            let hash = preset.hash_string();
            assert_eq!(DfaMatchConfig::from_hash(&hash).as_ref(), Some(&preset));
        }
    }

    #[test]
    fn matched_grid_preset_has_fresh_hash_and_resolves() {
        let grid_sci = DfaMatchConfig::matched_grid();
        let grid_quick = DfaMatchConfig::matched_grid_quick();
        assert_eq!(grid_sci.protocol_version, C1_DFA_GRID_PROTOCOL_VERSION);
        assert!(grid_sci.is_matched_grid());
        assert!(grid_quick.is_matched_grid());
        assert_ne!(
            grid_sci.hash_string(),
            DfaMatchConfig::scientific().hash_string()
        );
        assert_ne!(grid_sci.hash_string(), grid_quick.hash_string());
        assert_eq!(
            DfaMatchConfig::from_hash(&grid_sci.hash_string()).as_ref(),
            Some(&grid_sci)
        );
        assert_eq!(
            DfaMatchConfig::from_hash(&grid_quick.hash_string()).as_ref(),
            Some(&grid_quick)
        );
    }
}
