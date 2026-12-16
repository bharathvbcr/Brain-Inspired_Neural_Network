use binn_hybrid_learn::fnv1a64;

pub const HYBRID_PROTOCOL_VERSION: u32 = 3;
pub const HYBRID_PROTOCOL_V4_VERSION: u32 = 4;

/// Forward transition operator used by the annealed STE terminal teacher.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SteForwardMode {
    /// Forward pass propagates `softmax(scores / T)` on intermediate steps.
    SoftSoftmax,
    /// Forward pass propagates one-hot hard argmax on intermediate steps while
    /// the gradient uses the matched softmax Jacobian at temperature `T`.
    HardArgmax,
}

impl SteForwardMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::SoftSoftmax => "soft-softmax",
            Self::HardArgmax => "hard-argmax-ste",
        }
    }

    pub fn tag(self) -> u8 {
        match self {
            Self::SoftSoftmax => 1,
            Self::HardArgmax => 2,
        }
    }
}

/// Temperature annealing schedule from `t_start` (default 2.0) down to `t_end`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TemperatureSchedule {
    pub t_start: f32,
    pub t_end: f32,
}

impl TemperatureSchedule {
    pub fn preregistered_v4() -> Self {
        Self {
            t_start: 2.0,
            t_end: 0.25,
        }
    }

    /// Exponentially annealed temperature at training `step` out of `total_steps`.
    pub fn temperature_at(self, step: usize, total_steps: usize) -> f32 {
        assert!(self.t_start > 0.0 && self.t_end > 0.0);
        if total_steps <= 1 {
            return self.t_end;
        }
        let progress = (step.min(total_steps - 1) as f32) / ((total_steps - 1) as f32);
        let ratio = self.t_end / self.t_start;
        (self.t_start * ratio.powf(progress))
            .clamp(self.t_end.min(self.t_start), self.t_start.max(self.t_end))
    }
}

/// Counterfactual candidate-spike configuration for k-WTA losers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CounterfactualConfig {
    /// Maximum candidate spike scale when margin == 0. `0.0` disables the mechanism bit-identically.
    pub max_scale: f32,
    /// Exponential decay scale for membrane margin `(winner_score - loser_score) / margin_tau`.
    pub margin_tau: f32,
}

impl CounterfactualConfig {
    pub fn disabled() -> Self {
        Self {
            max_scale: 0.0,
            margin_tau: 1.0,
        }
    }

    pub fn preregistered_v4() -> Self {
        Self {
            max_scale: 0.75,
            margin_tau: 1.0,
        }
    }

    /// Compute candidate spike scale from winner and loser membrane scores.
    /// Returns `0.0` when disabled (`max_scale <= 0.0`), guaranteeing bit-identical baseline behavior.
    pub fn scale_for_margin(self, winner_score: f32, loser_score: f32) -> f32 {
        if !self.max_scale.is_finite() || self.max_scale <= 0.0 {
            return 0.0;
        }
        let margin = (winner_score - loser_score).max(0.0);
        self.max_scale * (-margin / self.margin_tau.max(1e-6)).exp()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct HybridProtocol {
    pub protocol_version: u32,
    pub quick: bool,
    pub development_seeds: usize,
    pub held_out_seeds: usize,
    pub train_examples: usize,
    pub test_examples: usize,
    pub c1_accuracy_floor: f32,
    pub c3_accuracy_floor: f32,
    pub c3_min_teacher_depth: usize,
    pub c3_min_student_depth: usize,
    pub min_gap_closed: f32,
    pub confidence_z: f32,
    pub learning_rate: f32,
    pub ste_forward: Option<SteForwardMode>,
    pub temperature_schedule: Option<TemperatureSchedule>,
    pub counterfactual: Option<CounterfactualConfig>,
}

impl HybridProtocol {
    pub fn quick() -> Self {
        Self {
            protocol_version: HYBRID_PROTOCOL_VERSION,
            quick: true,
            development_seeds: 3,
            held_out_seeds: 3,
            train_examples: 240,
            test_examples: 160,
            c1_accuracy_floor: 0.65,
            c3_accuracy_floor: 0.65,
            c3_min_teacher_depth: 6,
            c3_min_student_depth: 6,
            min_gap_closed: 0.50,
            confidence_z: 1.96,
            learning_rate: 0.035,
            ste_forward: None,
            temperature_schedule: None,
            counterfactual: None,
        }
    }

    pub fn scientific() -> Self {
        Self {
            quick: false,
            development_seeds: 5,
            held_out_seeds: 20,
            train_examples: 2_000,
            test_examples: 500,
            ..Self::quick()
        }
    }

    pub fn v4_quick() -> Self {
        Self {
            protocol_version: HYBRID_PROTOCOL_V4_VERSION,
            ste_forward: Some(SteForwardMode::SoftSoftmax),
            temperature_schedule: Some(TemperatureSchedule::preregistered_v4()),
            counterfactual: Some(CounterfactualConfig::preregistered_v4()),
            ..Self::quick()
        }
    }

    pub fn v4_scientific() -> Self {
        Self {
            protocol_version: HYBRID_PROTOCOL_V4_VERSION,
            ste_forward: Some(SteForwardMode::SoftSoftmax),
            temperature_schedule: Some(TemperatureSchedule::preregistered_v4()),
            counterfactual: Some(CounterfactualConfig::preregistered_v4()),
            ..Self::scientific()
        }
    }

    pub fn hash(&self) -> u64 {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&self.protocol_version.to_le_bytes());
        bytes.push(u8::from(self.quick));
        for value in [
            self.development_seeds,
            self.held_out_seeds,
            self.train_examples,
            self.test_examples,
            self.c3_min_teacher_depth,
            self.c3_min_student_depth,
        ] {
            bytes.extend_from_slice(&(value as u64).to_le_bytes());
        }
        for value in [
            self.c1_accuracy_floor,
            self.c3_accuracy_floor,
            self.min_gap_closed,
            self.confidence_z,
            self.learning_rate,
        ] {
            bytes.extend_from_slice(&value.to_bits().to_le_bytes());
        }
        if self.protocol_version >= HYBRID_PROTOCOL_V4_VERSION {
            bytes.push(self.ste_forward.map(SteForwardMode::tag).unwrap_or(0));
            if let Some(schedule) = self.temperature_schedule {
                bytes.extend_from_slice(&schedule.t_start.to_bits().to_le_bytes());
                bytes.extend_from_slice(&schedule.t_end.to_bits().to_le_bytes());
            }
            if let Some(cf) = self.counterfactual {
                bytes.extend_from_slice(&cf.max_scale.to_bits().to_le_bytes());
                bytes.extend_from_slice(&cf.margin_tau.to_bits().to_le_bytes());
            }
        }
        fnv1a64(&bytes)
    }

    pub fn hash_string(&self) -> String {
        format!(
            "binn-hybrid-h0-v{}-{:016x}",
            self.protocol_version,
            self.hash()
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn protocol_hash_changes_with_semantics() {
        let a = HybridProtocol::quick();
        let mut b = a.clone();
        b.train_examples += 1;
        assert_ne!(a.hash(), b.hash());
    }

    #[test]
    fn v3_hash_is_preserved_and_v4_is_distinct() {
        let v3_quick = HybridProtocol::quick();
        assert_eq!(v3_quick.hash_string(), "binn-hybrid-h0-v3-caedeec1a47475a5");
        let v4 = HybridProtocol::v4_scientific();
        assert!(v4.hash_string().starts_with("binn-hybrid-h0-v4-"));
        assert_ne!(v3_quick.hash(), v4.hash());
        let mut v4_hard = v4.clone();
        v4_hard.ste_forward = Some(SteForwardMode::HardArgmax);
        assert_ne!(v4.hash(), v4_hard.hash());
    }
}
