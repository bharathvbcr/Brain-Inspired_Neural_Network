//! Configuration, seed-range parsing, and stable hashing for the composable
//! non-stationary drift benchmark (`drift-stream`).

use std::path::PathBuf;

use binn_data::{DriftConfig, DriftRegime};

/// Prefix for drift-benchmark config hashes.
pub const DRIFT_HASH_PREFIX: &str = "drift-";

/// Scientific protocol version mixed into every drift config hash.
pub const DRIFT_PROTOCOL_VERSION: u64 = 1;

/// Experiment name for the unified drift runner.
pub const DRIFT_EXPERIMENT: &str = "drift-stream";

/// Benchmark suite selector.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DriftSuite {
    /// Composable synthetic prototype drift stream (`DriftStream`).
    Synth,
    /// Online SHD stream wrapper (`ShdDriftStream`).
    Shd,
}

impl DriftSuite {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Synth => "synth",
            Self::Shd => "shd",
        }
    }

    pub fn from_str_label(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "synth" | "synthetic" => Some(Self::Synth),
            "shd" => Some(Self::Shd),
            _ => None,
        }
    }

    #[inline]
    pub const fn code(self) -> u64 {
        match self {
            Self::Synth => 1,
            Self::Shd => 2,
        }
    }
}

/// Public, hashable configuration for `drift-stream`.
#[derive(Clone, Debug, PartialEq)]
pub struct DriftRunConfig {
    pub experiment: String,
    pub suite: DriftSuite,
    pub regime: DriftRegime,
    /// Explicit seed list (e.g. `6010001..=6010012`).
    pub seeds: Vec<u64>,
    /// Production ThreeFactor hidden population size.
    pub n_hidden: usize,
    /// Production k-WTA cap.
    pub k_wta: usize,
    /// Sparse input->hidden connection probability.
    pub p_sparse: f32,
    /// Initial synaptic weight for the production engine.
    pub init_w: f32,
    /// ThreeFactor learning rate `η`.
    pub eta: f32,
    /// ThreeFactor weight decay `λ`.
    pub lambda: f32,
    /// ThreeFactor eligibility decay `τ_e`.
    pub tau_e: f32,
    /// Rolling accuracy window `W`.
    pub rolling_window: usize,
    /// Pre-drift baseline window for `RecoveryTimeMetric`.
    pub baseline_window: usize,
    /// Recovery tolerance `ε`.
    pub recovery_epsilon: f64,
    /// SlidingWindowSgdBaseline learning rate.
    pub sgd_lr: f32,
    /// SlidingWindowSgdBaseline FIFO window `W_buf`.
    pub sgd_window: usize,
    /// Optional explicit hidden width (`0` = auto-match production `n_params()`).
    pub sgd_hidden: usize,
    /// ContinualBpttBaseline learning rate.
    pub bptt_lr: f32,
    /// ContinualBpttBaseline surrogate steepness `β`.
    pub bptt_beta: f32,
    /// ContinualBpttBaseline truncation horizon.
    pub bptt_truncation: usize,
    /// ContinualBpttBaseline bounded rehearsal capacity.
    pub bptt_rehearsal: usize,
    /// ContinualBpttBaseline utility reinit probability per step (`0.0` = off).
    pub bptt_reinit_rate: f32,
    /// Optional explicit hidden width (`0` = auto-match production `n_params()`).
    pub bptt_hidden: usize,
    /// Maximum allowed relative parameter mismatch (`|p_arm - p_local| / p_local`).
    pub param_match_tolerance: f64,
    /// Maximum allowed relative compute ratio disclosure bound.
    pub compute_match_tolerance: f64,
    /// Corrupt SHD inputs only during online test evaluation (`--test-only`).
    pub test_only: bool,
    /// Optional read-only `SHDWGT1` checkpoint path (never mutated).
    pub checkpoint_path: Option<PathBuf>,
    /// Optional SHD dataset directory (defaults to fixture in `--quick` mode).
    pub shd_dir: Option<PathBuf>,
    /// Underlying stream configuration (seed is replaced per replicate).
    pub stream: DriftConfig,
    /// Short PILOT / CI schedule.
    pub quick: bool,
}

impl DriftRunConfig {
    /// Quick/PILOT preset for CI smoke and integration tests.
    pub fn quick(suite: DriftSuite, regime: DriftRegime) -> Self {
        let mut stream = DriftConfig::quick(0x6010_0001, regime);
        if suite == DriftSuite::Shd {
            stream.total_steps = 64;
            stream.change_points = vec![24, 48];
            stream.drift_window = 12;
            stream.burst_duration = 12;
        }
        Self {
            experiment: DRIFT_EXPERIMENT.into(),
            suite,
            regime,
            seeds: vec![9001, 9002],
            n_hidden: 32,
            k_wta: 4,
            p_sparse: 0.45,
            init_w: 0.20,
            eta: 0.25,
            lambda: 0.002,
            tau_e: 30.0,
            rolling_window: 12,
            baseline_window: 8,
            recovery_epsilon: 0.08,
            sgd_lr: 0.12,
            sgd_window: 16,
            sgd_hidden: 0,
            bptt_lr: 0.06,
            bptt_beta: 5.0,
            bptt_truncation: 6,
            bptt_rehearsal: 12,
            bptt_reinit_rate: 0.10,
            bptt_hidden: 0,
            param_match_tolerance: 0.25,
            compute_match_tolerance: 10.0,
            test_only: false,
            checkpoint_path: None,
            shd_dir: None,
            stream,
            quick: true,
        }
    }

    /// Confirmatory scientific preset matching the preregistered seed blocks.
    pub fn scientific(suite: DriftSuite, regime: DriftRegime) -> Self {
        let seeds: Vec<u64> = match suite {
            DriftSuite::Synth => (6_010_001..=6_010_012).collect(),
            DriftSuite::Shd => (6_020_001..=6_020_012).collect(),
        };
        let mut stream = DriftConfig::scientific(seeds[0], regime);
        if suite == DriftSuite::Shd {
            stream.total_steps = 240;
            stream.change_points = vec![80, 160];
            stream.drift_window = 30;
            stream.burst_duration = 30;
        }
        Self {
            experiment: DRIFT_EXPERIMENT.into(),
            suite,
            regime,
            seeds,
            n_hidden: 64,
            k_wta: 6,
            p_sparse: 0.35,
            init_w: 0.18,
            eta: 0.25,
            lambda: 0.002,
            tau_e: 40.0,
            rolling_window: 24,
            baseline_window: 16,
            recovery_epsilon: 0.05,
            sgd_lr: 0.10,
            sgd_window: 32,
            sgd_hidden: 0,
            bptt_lr: 0.05,
            bptt_beta: 5.0,
            bptt_truncation: 8,
            bptt_rehearsal: 24,
            bptt_reinit_rate: 0.08,
            bptt_hidden: 0,
            param_match_tolerance: 0.20,
            compute_match_tolerance: 10.0,
            test_only: false,
            checkpoint_path: None,
            shd_dir: None,
            stream,
            quick: false,
        }
    }

    /// Stable FNV-1a 64-bit fingerprint of the configuration.
    pub fn hash(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        fn mix(h: &mut u64, word: u64) {
            *h ^= word;
            *h = (*h).wrapping_mul(0x100_0000_01b3);
        }
        mix(&mut h, DRIFT_PROTOCOL_VERSION);
        for b in self.experiment.as_bytes() {
            mix(&mut h, *b as u64);
        }
        mix(&mut h, self.suite.code());
        mix(&mut h, self.regime.code());
        mix(&mut h, self.seeds.len() as u64);
        for &s in &self.seeds {
            mix(&mut h, s);
        }
        mix(&mut h, self.n_hidden as u64);
        mix(&mut h, self.k_wta as u64);
        mix(&mut h, self.p_sparse.to_bits() as u64);
        mix(&mut h, self.init_w.to_bits() as u64);
        mix(&mut h, self.eta.to_bits() as u64);
        mix(&mut h, self.lambda.to_bits() as u64);
        mix(&mut h, self.tau_e.to_bits() as u64);
        mix(&mut h, self.rolling_window as u64);
        mix(&mut h, self.baseline_window as u64);
        mix(&mut h, self.recovery_epsilon.to_bits());
        mix(&mut h, self.sgd_lr.to_bits() as u64);
        mix(&mut h, self.sgd_window as u64);
        mix(&mut h, self.sgd_hidden as u64);
        mix(&mut h, self.bptt_lr.to_bits() as u64);
        mix(&mut h, self.bptt_beta.to_bits() as u64);
        mix(&mut h, self.bptt_truncation as u64);
        mix(&mut h, self.bptt_rehearsal as u64);
        mix(&mut h, self.bptt_reinit_rate.to_bits() as u64);
        mix(&mut h, self.bptt_hidden as u64);
        mix(&mut h, self.param_match_tolerance.to_bits());
        mix(&mut h, self.compute_match_tolerance.to_bits());
        mix(&mut h, u64::from(self.test_only));
        mix(&mut h, self.stream.fingerprint());
        mix(&mut h, u64::from(self.quick));
        h
    }

    /// Hex string form (`drift-<16hex>`).
    #[inline]
    pub fn hash_string(&self) -> String {
        format!("{}{:016x}", DRIFT_HASH_PREFIX, self.hash())
    }
}

/// Parse a CLI seed specification:
/// - Inclusive range: `6010001..6010012` or `6010001..=6010012`
/// - Comma-separated list: `6010001,6010002,6010003`
/// - Single seed: `6010001`
pub fn parse_seed_spec(spec: &str) -> Result<Vec<u64>, String> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err("empty seed specification".into());
    }
    if let Some((a, b)) = trimmed.split_once("..=") {
        let start: u64 = a
            .trim()
            .parse()
            .map_err(|_| format!("invalid range start `{a}`"))?;
        let end: u64 = b
            .trim()
            .parse()
            .map_err(|_| format!("invalid range end `{b}`"))?;
        if end < start {
            return Err(format!("seed range end {end} < start {start}"));
        }
        return Ok((start..=end).collect());
    }
    if let Some((a, b)) = trimmed.split_once("..") {
        let start: u64 = a
            .trim()
            .parse()
            .map_err(|_| format!("invalid range start `{a}`"))?;
        let end: u64 = b
            .trim()
            .parse()
            .map_err(|_| format!("invalid range end `{b}`"))?;
        if end < start {
            return Err(format!("seed range end {end} < start {start}"));
        }
        return Ok((start..=end).collect());
    }
    let mut out = Vec::new();
    for part in trimmed.split(',') {
        let v: u64 = part
            .trim()
            .parse()
            .map_err(|_| format!("invalid seed `{part}`"))?;
        out.push(v);
    }
    if out.is_empty() {
        return Err("no seeds parsed".into());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_seed_spec_supports_ranges_and_lists() {
        let range = parse_seed_spec("6010001..6010012").unwrap();
        assert_eq!(range.len(), 12);
        assert_eq!(range[0], 6010001);
        assert_eq!(range[11], 6010012);

        let list = parse_seed_spec("10, 20, 30").unwrap();
        assert_eq!(list, vec![10, 20, 30]);
    }

    #[test]
    fn drift_config_hash_is_stable_and_sensitive() {
        let a = DriftRunConfig::quick(DriftSuite::Synth, DriftRegime::AbruptConceptSwap);
        let b = DriftRunConfig::quick(DriftSuite::Synth, DriftRegime::AbruptConceptSwap);
        let c = DriftRunConfig::quick(DriftSuite::Synth, DriftRegime::GradualFeatureDrift);
        assert_eq!(a.hash_string(), b.hash_string());
        assert_ne!(a.hash_string(), c.hash_string());
        assert!(a.hash_string().starts_with(DRIFT_HASH_PREFIX));
    }
}
