//! Protocol v4 C3 top-k margin routing with `CandidateSpike` preregistration.
//!
//! Canonical `binn-lab/src/runner_c3_v2.rs` and all frozen artifacts under
//! `results/` and `hybrid-results/` remain untouched. This versioned Protocol v4
//! configuration evaluates hard `k = 1` routing against configurable `k >= 2`
//! margin routing with `CandidateSpike` counterfactual eligibility and
//! trial-isolated `ThreeFactor::reset_pairing_state`, alongside a matched smooth
//! `bptt-terminal` reference.

pub const C3_V4_PROTOCOL_VERSION: u64 = 4;
pub const C3_V4_HASH_PREFIX: &str = "c3v4-topk-";
pub const C3_V4_LR_GRID: [f32; 4] = [0.005, 0.015, 0.050, 0.150];
pub const C3_V4_ACCURACY_FLOOR: f32 = 0.650;
pub const C3_V4_D_STAR_GATE: usize = 4;
pub const C3_V4_DEPTH6_GAP_GATE: f32 = 0.80;
pub const C3_V4_MIN_SEEDS: usize = 12;

/// Learning arms evaluated under Protocol v4 C3.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum C3V4Arm {
    /// Disclosed smooth terminal-loss BPTT reference with matched forward parameter count.
    BpttTerminal,
    /// Forward-Time Plasticity: forward-only local activity/weight-aligned credit via ThreeFactor.
    Ftp2026,
    /// Direct Feedback Plasticity: locally adapted direct terminal feedback via ThreeFactor.
    Dfp2026,
    /// Direct Kolen-Pollack Predictive Coding: local layer-wise feedback alignment via ThreeFactor.
    DkpPc2026,
    /// Direct Feedback Alignment with immutable random feedback matrix via ThreeFactor.
    DfaFixed,
}

impl C3V4Arm {
    pub const ALL: [Self; 5] = [
        Self::BpttTerminal,
        Self::Ftp2026,
        Self::Dfp2026,
        Self::DkpPc2026,
        Self::DfaFixed,
    ];

    pub const LOCAL_ARMS: [Self; 4] = [
        Self::Ftp2026,
        Self::Dfp2026,
        Self::DkpPc2026,
        Self::DfaFixed,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BpttTerminal => "bptt-terminal",
            Self::Ftp2026 => "ftp-2026",
            Self::Dfp2026 => "dfp-2026",
            Self::DkpPc2026 => "dkp-pc-2026",
            Self::DfaFixed => "dfa-fixed",
        }
    }

    pub const fn is_local(self) -> bool {
        !matches!(self, Self::BpttTerminal)
    }
}

/// Spiking competition routing regime under comparison.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum C3V4RoutingMode {
    /// Hard single-winner `k_wta(&scores, 1)` with no `CandidateSpike` deposits.
    HardK1,
    /// Configurable top-k routing (`k >= 2`) via `k_wta_with_margin` and `CandidateSpike`.
    TopKMargin,
}

impl C3V4RoutingMode {
    pub const ALL: [Self; 2] = [Self::HardK1, Self::TopKMargin];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HardK1 => "hard-k1-baseline",
            Self::TopKMargin => "topk-margin-candidate-spike",
        }
    }
}

/// Versioned configuration for Protocol v4 C3 top-k margin routing.
#[derive(Clone, Debug, PartialEq)]
pub struct C3V4Config {
    /// Master seed for fresh held-out test seeds (`n >= 12` in scientific mode).
    pub master_seed: u64,
    /// Disjoint master seed for validation LR selection seeds.
    pub val_master_seed: u64,
    /// Number of fresh held-out test seeds per `(routing_mode, arm, depth)` cell.
    pub n_seeds: usize,
    /// Number of disjoint validation seeds used to pick learning rate from `lr_grid`.
    pub n_val_seeds: usize,
    /// Minimum compositional depth evaluated.
    pub min_depth: usize,
    /// Maximum compositional depth evaluated.
    pub max_depth: usize,
    /// Number of discrete states per layer.
    pub n_states: usize,
    /// Number of operations per layer (2 in the C3 oracle).
    pub n_operations: usize,
    /// Matched training step budget per seed.
    pub n_train: usize,
    /// Initial synaptic weight mean.
    pub init_w: f32,
    /// Weight decay `λ`.
    pub lambda: f32,
    /// STDP eligibility decay constant `τ_e`.
    pub tau_e: f32,
    /// Top-k winner count for `C3V4RoutingMode::TopKMargin` (must be `>= 2`).
    pub routing_k: usize,
    /// Non-negative finite scale for near-miss `CandidateSpike` eligibility.
    /// Zero reproduces baseline behavior bit-for-bit.
    pub candidate_scale: f32,
    /// Margin Gaussian width fraction `σ = margin_sigma_frac * (v_top - v_boundary)`.
    pub margin_sigma_frac: f32,
    /// Shared learning-rate grid tuned on disjoint validation seeds.
    pub lr_grid: Vec<f32>,
    /// Accuracy floor for `D*` (mean >= floor and 95% LCB >= floor).
    pub accuracy_floor: f32,
    /// Preregistered `D*` kill gate threshold.
    pub d_star_gate: usize,
    /// Preregistered depth-6 gap closure gate against smooth `bptt-terminal`.
    pub depth6_gap_gate: f32,
    /// Required fresh test seeds for a non-pilot scientific verdict.
    pub scientific_n_seeds: usize,
    /// Whether this config is a quick/pilot run.
    pub quick: bool,
}

impl C3V4Config {
    /// Full scientific Protocol v4 configuration (`n = 12` fresh test seeds, depths 1..=6).
    pub fn scientific() -> Self {
        Self {
            master_seed: 0xC3F4_5C1E_0001,
            val_master_seed: 0xC3F4_FA10_0001,
            n_seeds: C3_V4_MIN_SEEDS,
            n_val_seeds: 3,
            min_depth: 1,
            max_depth: 6,
            n_states: 4,
            n_operations: 2,
            n_train: 1_200,
            init_w: 0.15,
            lambda: 0.0,
            tau_e: 40.0,
            routing_k: 2,
            candidate_scale: 0.5,
            margin_sigma_frac: 0.5,
            lr_grid: C3_V4_LR_GRID.to_vec(),
            accuracy_floor: C3_V4_ACCURACY_FLOOR,
            d_star_gate: C3_V4_D_STAR_GATE,
            depth6_gap_gate: C3_V4_DEPTH6_GAP_GATE,
            scientific_n_seeds: C3_V4_MIN_SEEDS,
            quick: false,
        }
    }

    /// Fast smoke/pilot configuration for development checks.
    pub fn quick() -> Self {
        let mut c = Self::scientific();
        c.master_seed = 0xC3F4_D200_0001;
        c.val_master_seed = 0xC3F4_D2FA_0001;
        c.n_seeds = 3;
        c.n_val_seeds = 1;
        c.n_train = 240;
        c.quick = true;
        c
    }

    pub fn known_presets() -> Vec<Self> {
        vec![Self::scientific(), Self::quick()]
    }

    /// Fresh held-out test seeds.
    pub fn test_seeds(&self) -> Vec<u64> {
        const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;
        (0..self.n_seeds)
            .map(|idx| self.master_seed ^ GOLDEN.wrapping_mul(idx as u64 + 1))
            .collect()
    }

    /// Disjoint validation seeds used exclusively for learning-rate grid selection.
    pub fn val_seeds(&self) -> Vec<u64> {
        const SILVER: u64 = 0x6A09_E667_F3BC_C909;
        (0..self.n_val_seeds)
            .map(|idx| self.val_master_seed ^ SILVER.wrapping_mul(idx as u64 + 1))
            .collect()
    }

    /// Matched forward parameter count for a given compositional depth.
    pub fn matched_param_count(&self, depth: usize) -> usize {
        depth * self.n_states * self.n_operations * self.n_states
    }

    /// Deterministic FNV-1a configuration hash for a `(routing_mode, arm)` pair.
    pub fn hash_for(&self, routing: C3V4RoutingMode, arm: C3V4Arm) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        fn mix(h: &mut u64, word: u64) {
            *h ^= word;
            *h = (*h).wrapping_mul(0x100_0000_01b3);
        }
        mix(&mut h, C3_V4_PROTOCOL_VERSION);
        for byte in routing.as_str().as_bytes() {
            mix(&mut h, u64::from(*byte));
        }
        for byte in arm.as_str().as_bytes() {
            mix(&mut h, u64::from(*byte));
        }
        for word in [
            self.master_seed,
            self.val_master_seed,
            self.n_seeds as u64,
            self.n_val_seeds as u64,
            self.min_depth as u64,
            self.max_depth as u64,
            self.n_states as u64,
            self.n_operations as u64,
            self.n_train as u64,
            u64::from(self.init_w.to_bits()),
            u64::from(self.lambda.to_bits()),
            u64::from(self.tau_e.to_bits()),
            self.routing_k as u64,
            u64::from(self.candidate_scale.to_bits()),
            u64::from(self.margin_sigma_frac.to_bits()),
            u64::from(self.accuracy_floor.to_bits()),
            self.d_star_gate as u64,
            u64::from(self.depth6_gap_gate.to_bits()),
            self.scientific_n_seeds as u64,
            u64::from(self.quick),
        ] {
            mix(&mut h, word);
        }
        for &lr in &self.lr_grid {
            mix(&mut h, u64::from(lr.to_bits()));
        }
        h
    }

    pub fn hash_string_for(&self, routing: C3V4RoutingMode, arm: C3V4Arm) -> String {
        format!(
            "{C3_V4_HASH_PREFIX}{}-{}-{:016x}",
            routing.as_str(),
            arm.as_str(),
            self.hash_for(routing, arm)
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::C3V2Config;

    #[test]
    fn v4_seeds_are_disjoint_between_val_test_and_quick() {
        let sci = C3V4Config::scientific();
        let quick = C3V4Config::quick();
        assert!(sci.n_seeds >= 12);
        let test_seeds = sci.test_seeds();
        let val_seeds = sci.val_seeds();
        assert!(test_seeds.iter().all(|s| !val_seeds.contains(s)));
        assert!(test_seeds.iter().all(|s| !quick.test_seeds().contains(s)));
    }

    #[test]
    fn v4_hashes_are_distinct_from_v2_and_across_modes() {
        let sci = C3V4Config::scientific();
        let v2 = C3V2Config::scientific();
        let v2_hash = v2.hash_string_for_arm(crate::C3V2Arm::Dfa);
        let h_k1 = sci.hash_string_for(C3V4RoutingMode::HardK1, C3V4Arm::DfaFixed);
        let h_topk = sci.hash_string_for(C3V4RoutingMode::TopKMargin, C3V4Arm::DfaFixed);
        assert!(h_k1.starts_with(C3_V4_HASH_PREFIX));
        assert_ne!(h_k1, h_topk);
        assert_ne!(h_k1, v2_hash);
    }
}
