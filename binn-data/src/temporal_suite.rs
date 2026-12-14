//! Modular long-horizon temporal benchmark suite (Protocol v149).
//!
//! Provides three deterministic, shortcut-resistant binary temporal tasks
//! driven exclusively by [`binn_core::Rng`] (ChaCha12):
//!
//! - **Delayed Match-to-Sample (DMS)**: configurable input width `n_in`, cue
//!   duration, adjustable delay horizon `t_delay`, distractor density, and
//!   binary match label (`1` = match, `0` = non-match), following
//!   arXiv:2603.08949. Balanced delay distractors equalize per-channel event
//!   counts and frame multisets across classes.
//! - **Cue Accumulation**: configurable left and right evidence pulses,
//!   adjustable delay horizon `t_delay`, and binary majority label (`0` = left
//!   majority, `1` = right majority), following arXiv:2603.08949. A balanced
//!   post-delay mask window equalizes whole-trial channel counts and frame
//!   multisets while spreading evidence pulses across the evidence window
//!   keeps single-frame accuracy near chance.
//! - **Delayed-XOR**: two temporally separated binary cues separated by
//!   `t_delay`, with binary XOR label (`c1 ^ c2`) and byte-identical
//!   per-channel event counts across balanced 4-trial quartets.
//!
//! Dependency contract: `binn-data` depends only on `binn-core`.

use binn_core::Rng;

/// Number of classes for all v149 temporal suite tasks (binary).
pub const TEMPORAL_SUITE_N_CLASSES: usize = 2;
/// Chance accuracy for all v149 temporal suite tasks.
pub const TEMPORAL_SUITE_CHANCE: f32 = 0.5;

/// Task identifier within the v149 temporal suite.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TemporalTaskKind {
    DelayedMatchToSample,
    CueAccumulation,
    DelayedXor,
}

impl TemporalTaskKind {
    pub const fn slug(self) -> &'static str {
        match self {
            TemporalTaskKind::DelayedMatchToSample => "dms",
            TemporalTaskKind::CueAccumulation => "cue_accumulation",
            TemporalTaskKind::DelayedXor => "delayed_xor",
        }
    }

    pub const fn display_name(self) -> &'static str {
        match self {
            TemporalTaskKind::DelayedMatchToSample => "Delayed Match-to-Sample",
            TemporalTaskKind::CueAccumulation => "Cue Accumulation",
            TemporalTaskKind::DelayedXor => "Delayed-XOR",
        }
    }
}

/// One dense temporal spike-frame example.
#[derive(Clone, Debug, PartialEq)]
pub struct TemporalSuiteExample {
    /// Row-major `[timesteps × n_in]` input frames.
    pub frames: Vec<f32>,
    pub timesteps: usize,
    pub n_in: usize,
    /// Binary label (`0` or `1`).
    pub label: u32,
}

impl TemporalSuiteExample {
    /// Per-channel event totals across all timesteps.
    pub fn channel_totals(&self) -> Vec<f32> {
        let mut totals = vec![0.0f32; self.n_in];
        for t in 0..self.timesteps {
            let row = &self.frames[t * self.n_in..(t + 1) * self.n_in];
            for (dst, &val) in totals.iter_mut().zip(row) {
                *dst += val;
            }
        }
        totals
    }

    /// Per-channel mean rates (`channel_totals / timesteps`).
    pub fn rate_features(&self) -> Vec<f32> {
        let inv_t = if self.timesteps == 0 {
            0.0
        } else {
            1.0 / self.timesteps as f32
        };
        let mut rates = self.channel_totals();
        for v in &mut rates {
            *v *= inv_t;
        }
        rates
    }
}

/// Configuration for Delayed Match-to-Sample (DMS).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DmsConfig {
    /// Input channel width (must be even and >= 4).
    pub n_in: usize,
    /// Duration (in timesteps) of each cue presentation.
    pub cue_duration: usize,
    /// Adjustable delay horizon between sample and probe (must be >= 2).
    pub t_delay: usize,
    /// Density of additional balanced distractor pulse pairs during delay in `[0.0, 1.0]`.
    pub distractor_density: f32,
    /// Decision readout window duration after the probe cue.
    pub decision_duration: usize,
}

impl DmsConfig {
    pub const fn new(
        n_in: usize,
        cue_duration: usize,
        t_delay: usize,
        distractor_density: f32,
        decision_duration: usize,
    ) -> Self {
        Self {
            n_in,
            cue_duration,
            t_delay,
            distractor_density,
            decision_duration,
        }
    }

    /// Total sequence length `2 * cue_duration + t_delay + decision_duration`.
    pub const fn total_timesteps(&self) -> usize {
        2 * self.cue_duration + self.t_delay + self.decision_duration
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.n_in < 4 || !self.n_in.is_multiple_of(2) {
            return Err("DMS n_in must be an even integer >= 4".into());
        }
        if self.cue_duration == 0 {
            return Err("DMS cue_duration must be >= 1".into());
        }
        if self.t_delay < 2 * self.cue_duration {
            return Err("DMS t_delay must be >= 2 * cue_duration to hold balancing pulses".into());
        }
        if !self.distractor_density.is_finite()
            || self.distractor_density < 0.0
            || self.distractor_density > 1.0
        {
            return Err("DMS distractor_density must be in [0.0, 1.0]".into());
        }
        if self.decision_duration == 0 {
            return Err("DMS decision_duration must be >= 1".into());
        }
        Ok(())
    }
}

/// Configuration for Cue Accumulation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CueAccumulationConfig {
    /// Input channel width (must be even and >= 4).
    pub n_in: usize,
    /// Total number of evidence pulses in the evidence window (must be odd >= 3).
    pub n_pulses: usize,
    /// Length of the evidence window (must be >= `n_pulses`).
    pub evidence_duration: usize,
    /// Adjustable delay horizon between evidence and balancing/decision windows.
    pub t_delay: usize,
    /// Decision readout window duration at the end of the trial.
    pub decision_duration: usize,
}

impl CueAccumulationConfig {
    pub const fn new(
        n_in: usize,
        n_pulses: usize,
        evidence_duration: usize,
        t_delay: usize,
        decision_duration: usize,
    ) -> Self {
        Self {
            n_in,
            n_pulses,
            evidence_duration,
            t_delay,
            decision_duration,
        }
    }

    /// Total sequence length: evidence + delay + balanced mask + decision.
    pub const fn total_timesteps(&self) -> usize {
        self.evidence_duration + self.t_delay + self.evidence_duration + self.decision_duration
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.n_in < 4 || !self.n_in.is_multiple_of(2) {
            return Err("CueAccumulation n_in must be an even integer >= 4".into());
        }
        if self.n_pulses < 3 || self.n_pulses.is_multiple_of(2) {
            return Err("CueAccumulation n_pulses must be an odd integer >= 3".into());
        }
        if self.evidence_duration < self.n_pulses {
            return Err("CueAccumulation evidence_duration must be >= n_pulses".into());
        }
        if self.t_delay == 0 {
            return Err("CueAccumulation t_delay must be >= 1".into());
        }
        if self.decision_duration == 0 {
            return Err("CueAccumulation decision_duration must be >= 1".into());
        }
        Ok(())
    }
}

/// Configuration for Delayed-XOR.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DelayedXorConfig {
    /// Input channel width (must be even and >= 4).
    pub n_in: usize,
    /// Duration (in timesteps) of each binary cue pulse.
    pub cue_duration: usize,
    /// Adjustable delay horizon between cue 1 and cue 2 (must be >= `2 * cue_duration`).
    pub t_delay: usize,
    /// Decision readout window duration after cue 2.
    pub decision_duration: usize,
}

impl DelayedXorConfig {
    pub const fn new(
        n_in: usize,
        cue_duration: usize,
        t_delay: usize,
        decision_duration: usize,
    ) -> Self {
        Self {
            n_in,
            cue_duration,
            t_delay,
            decision_duration,
        }
    }

    /// Total sequence length `2 * cue_duration + t_delay + decision_duration`.
    pub const fn total_timesteps(&self) -> usize {
        2 * self.cue_duration + self.t_delay + self.decision_duration
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.n_in < 4 || !self.n_in.is_multiple_of(2) {
            return Err("DelayedXor n_in must be an even integer >= 4".into());
        }
        if self.cue_duration == 0 {
            return Err("DelayedXor cue_duration must be >= 1".into());
        }
        if self.t_delay < 2 * self.cue_duration {
            return Err(
                "DelayedXor t_delay must be >= 2 * cue_duration to hold balancing pulses".into(),
            );
        }
        if self.decision_duration == 0 {
            return Err("DelayedXor decision_duration must be >= 1".into());
        }
        Ok(())
    }
}

/// Unified task configuration enum for the v149 suite.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TemporalTaskConfig {
    Dms(DmsConfig),
    CueAccumulation(CueAccumulationConfig),
    DelayedXor(DelayedXorConfig),
}

impl TemporalTaskConfig {
    pub const fn kind(&self) -> TemporalTaskKind {
        match self {
            TemporalTaskConfig::Dms(_) => TemporalTaskKind::DelayedMatchToSample,
            TemporalTaskConfig::CueAccumulation(_) => TemporalTaskKind::CueAccumulation,
            TemporalTaskConfig::DelayedXor(_) => TemporalTaskKind::DelayedXor,
        }
    }

    pub const fn n_in(&self) -> usize {
        match self {
            TemporalTaskConfig::Dms(c) => c.n_in,
            TemporalTaskConfig::CueAccumulation(c) => c.n_in,
            TemporalTaskConfig::DelayedXor(c) => c.n_in,
        }
    }

    pub const fn t_delay(&self) -> usize {
        match self {
            TemporalTaskConfig::Dms(c) => c.t_delay,
            TemporalTaskConfig::CueAccumulation(c) => c.t_delay,
            TemporalTaskConfig::DelayedXor(c) => c.t_delay,
        }
    }

    pub const fn decision_duration(&self) -> usize {
        match self {
            TemporalTaskConfig::Dms(c) => c.decision_duration,
            TemporalTaskConfig::CueAccumulation(c) => c.decision_duration,
            TemporalTaskConfig::DelayedXor(c) => c.decision_duration,
        }
    }

    pub const fn total_timesteps(&self) -> usize {
        match self {
            TemporalTaskConfig::Dms(c) => c.total_timesteps(),
            TemporalTaskConfig::CueAccumulation(c) => c.total_timesteps(),
            TemporalTaskConfig::DelayedXor(c) => c.total_timesteps(),
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        match self {
            TemporalTaskConfig::Dms(c) => c.validate(),
            TemporalTaskConfig::CueAccumulation(c) => c.validate(),
            TemporalTaskConfig::DelayedXor(c) => c.validate(),
        }
    }
}

/// A deterministic balanced train/test split generated from one seed.
#[derive(Clone, Debug, PartialEq)]
pub struct TemporalSuiteSplit {
    pub config: TemporalTaskConfig,
    pub train: Vec<TemporalSuiteExample>,
    pub test: Vec<TemporalSuiteExample>,
    pub timesteps: usize,
    pub n_in: usize,
    pub t_delay: usize,
    pub seed: u64,
}

impl TemporalSuiteSplit {
    /// Generate balanced train and test splits for any v149 temporal task.
    ///
    /// Both `n_train` and `n_test` must be positive multiples of 4 so every
    /// quartet contains balanced `(c1, c2)` or `(left, right)` pairs.
    pub fn generate(
        config: TemporalTaskConfig,
        n_train: usize,
        n_test: usize,
        seed: u64,
    ) -> Result<Self, String> {
        config.validate()?;
        validate_split_size(n_train, "n_train")?;
        validate_split_size(n_test, "n_test")?;
        let train = generate_examples(config, n_train, seed ^ 0x7A11_0149_0000_0001);
        let test = generate_examples(config, n_test, seed ^ 0x7E57_0149_0000_0001);
        Ok(Self {
            config,
            train,
            test,
            timesteps: config.total_timesteps(),
            n_in: config.n_in(),
            t_delay: config.t_delay(),
            seed,
        })
    }

    /// Stable FNV-1a fingerprint of config, seed, and all generated examples.
    pub fn fingerprint(&self) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        mix(&mut hash, self.seed);
        mix(&mut hash, self.timesteps as u64);
        mix(&mut hash, self.n_in as u64);
        mix(&mut hash, self.t_delay as u64);
        mix(&mut hash, self.config.kind() as u64);
        for ex in self.train.iter().chain(&self.test) {
            mix(&mut hash, ex.label as u64);
            for &v in &ex.frames {
                mix(&mut hash, v.to_bits() as u64);
            }
        }
        hash
    }
}

fn validate_split_size(n: usize, name: &str) -> Result<(), String> {
    if n == 0 || !n.is_multiple_of(4) {
        return Err(format!("{name} must be a positive multiple of 4 (got {n})"));
    }
    Ok(())
}

fn generate_examples(
    config: TemporalTaskConfig,
    count: usize,
    seed: u64,
) -> Vec<TemporalSuiteExample> {
    let mut rng = Rng::new(seed);
    match config {
        TemporalTaskConfig::Dms(cfg) => generate_dms(cfg, count, &mut rng),
        TemporalTaskConfig::CueAccumulation(cfg) => generate_cue_accum(cfg, count, &mut rng),
        TemporalTaskConfig::DelayedXor(cfg) => generate_delayed_xor(cfg, count, &mut rng),
    }
}

/// Write a pattern-0 (channels `0..half`) or pattern-1 (channels `half..n_in`)
/// pulse of unit amplitude at timestep `t`.
#[inline]
fn write_pattern(frames: &mut [f32], t: usize, n_in: usize, pattern: usize) {
    let half = n_in / 2;
    let start = if pattern == 0 { 0 } else { half };
    let base = t * n_in;
    for ch in start..start + half {
        frames[base + ch] += 1.0;
    }
}

/// Sample `k` distinct sorted/shuffled indices from `0..n` using Fisher-Yates.
fn sample_distinct(rng: &mut Rng, n: usize, k: usize) -> Vec<usize> {
    let mut pool: Vec<usize> = (0..n).collect();
    for i in 0..k {
        let j = i + rng.gen_index(n - i);
        pool.swap(i, j);
    }
    pool.truncate(k);
    pool
}

/// Delayed Match-to-Sample generator.
///
/// Each balanced quartet covers `(0,0), (1,1), (0,1), (1,0)` with match labels
/// `1, 1, 0, 0`. To eliminate NoTD and STBP shortcuts, every trial in the
/// quartet receives balancing pulses during the delay so that every trial has
/// the exact same count of pattern-0 frames and pattern-1 frames.
fn generate_dms(cfg: DmsConfig, count: usize, rng: &mut Rng) -> Vec<TemporalSuiteExample> {
    let total_t = cfg.total_timesteps();
    let n_in = cfg.n_in;
    let cue = cfg.cue_duration;
    let delay_start = cue;
    let probe_start = cue + cfg.t_delay;

    // Available delay slots beyond the 2 * cue balancing slots.
    let extra_slots = cfg.t_delay.saturating_sub(2 * cue);
    let max_extra_pairs = extra_slots / 2;
    let extra_pairs = ((max_extra_pairs as f32) * cfg.distractor_density).round() as usize;
    let total_delay_pulses = 2 * cue + 2 * extra_pairs;

    let mut out = Vec::with_capacity(count);
    let n_quartets = count / 4;
    let pairs = [(0usize, 0usize, 1u32), (1, 1, 1), (0, 1, 0), (1, 0, 0)];

    for _ in 0..n_quartets {
        for &(c1, c2, label) in &pairs {
            let mut frames = vec![0.0f32; total_t * n_in];
            // Sample cue: [0 .. cue)
            for dt in 0..cue {
                write_pattern(&mut frames, dt, n_in, c1);
            }
            // Probe cue: [probe_start .. probe_start + cue)
            for dt in 0..cue {
                write_pattern(&mut frames, probe_start + dt, n_in, c2);
            }
            // Delay balancing + extra balanced distractor pairs:
            // Total pattern-0 and pattern-1 frames across the entire trial are
            // identically `2 * cue + extra_pairs` for every class.
            let slots = sample_distinct(rng, cfg.t_delay, total_delay_pulses);
            let mut delay_patterns = Vec::with_capacity(total_delay_pulses);
            if c1 == c2 {
                // Sample + probe contributed 2*cue of c1; balance with 2*cue of (1 - c1).
                let opp = 1 - c1;
                for _ in 0..2 * cue {
                    delay_patterns.push(opp);
                }
            } else {
                // Sample + probe contributed cue of 0 and cue of 1; balance with cue of each.
                for _ in 0..cue {
                    delay_patterns.push(0);
                    delay_patterns.push(1);
                }
            }
            for _ in 0..extra_pairs {
                delay_patterns.push(0);
                delay_patterns.push(1);
            }
            // Shuffle pattern assignment across the chosen delay slots.
            for i in (1..delay_patterns.len()).rev() {
                let j = rng.gen_index(i + 1);
                delay_patterns.swap(i, j);
            }
            for (&slot, &pat) in slots.iter().zip(&delay_patterns) {
                write_pattern(&mut frames, delay_start + slot, n_in, pat);
            }

            out.push(TemporalSuiteExample {
                frames,
                timesteps: total_t,
                n_in,
                label,
            });
        }
    }

    // Deterministically shuffle example order.
    for i in (1..out.len()).rev() {
        let j = rng.gen_index(i + 1);
        out.swap(i, j);
    }
    out
}

/// Cue Accumulation generator.
///
/// During `[0 .. evidence_duration)`, `n_pulses` pulses are placed at random
/// disjoint slots with minimal majority margin `1` (`(n_pulses + 1)/2` vs
/// `(n_pulses - 1)/2`), keeping single-frame Bayes accuracy within
/// `0.5 + 1 / (2 * evidence_duration)`. After `t_delay`, a balancing mask
/// window `[evidence_duration + t_delay .. 2*evidence_duration + t_delay)`
/// presents the complementary pulse counts so every trial has exactly
/// `n_pulses` left frames and `n_pulses` right frames (eliminating NoTD and
/// STBP shortcuts).
fn generate_cue_accum(
    cfg: CueAccumulationConfig,
    count: usize,
    rng: &mut Rng,
) -> Vec<TemporalSuiteExample> {
    let total_t = cfg.total_timesteps();
    let n_in = cfg.n_in;
    let maj = cfg.n_pulses.div_ceil(2);
    let min = cfg.n_pulses - maj;
    let mask_start = cfg.evidence_duration + cfg.t_delay;

    let mut out = Vec::with_capacity(count);
    let n_quartets = count / 4;

    for _ in 0..n_quartets {
        for &label in &[0u32, 1u32, 0u32, 1u32] {
            let mut frames = vec![0.0f32; total_t * n_in];
            let (ev_left, ev_right) = if label == 0 { (maj, min) } else { (min, maj) };

            // Evidence window: [0 .. evidence_duration)
            let ev_slots = sample_distinct(rng, cfg.evidence_duration, cfg.n_pulses);
            for (idx, &slot) in ev_slots.iter().enumerate() {
                let pat = if idx < ev_left { 0 } else { 1 };
                write_pattern(&mut frames, slot, n_in, pat);
            }

            // Balancing mask window after delay: [mask_start .. mask_start + evidence_duration)
            // Complementary counts `(ev_right, ev_left)` equalize whole-trial totals.
            let mask_slots = sample_distinct(rng, cfg.evidence_duration, cfg.n_pulses);
            for (idx, &slot) in mask_slots.iter().enumerate() {
                let pat = if idx < ev_right { 0 } else { 1 };
                write_pattern(&mut frames, mask_start + slot, n_in, pat);
            }

            out.push(TemporalSuiteExample {
                frames,
                timesteps: total_t,
                n_in,
                label,
            });
        }
    }

    for i in (1..out.len()).rev() {
        let j = rng.gen_index(i + 1);
        out.swap(i, j);
    }
    out
}

/// Delayed-XOR generator.
///
/// Each balanced quartet covers `(0,0)->0, (1,1)->0, (0,1)->1, (1,0)->1` with
/// identical per-channel event counts and identical frame multisets across all
/// four members.
fn generate_delayed_xor(
    cfg: DelayedXorConfig,
    count: usize,
    rng: &mut Rng,
) -> Vec<TemporalSuiteExample> {
    let total_t = cfg.total_timesteps();
    let n_in = cfg.n_in;
    let cue = cfg.cue_duration;
    let delay_start = cue;
    let cue2_start = cue + cfg.t_delay;

    let mut out = Vec::with_capacity(count);
    let n_quartets = count / 4;
    let pairs = [(0usize, 0usize, 0u32), (1, 1, 0), (0, 1, 1), (1, 0, 1)];

    for _ in 0..n_quartets {
        for &(c1, c2, label) in &pairs {
            let mut frames = vec![0.0f32; total_t * n_in];
            // Cue 1: [0 .. cue)
            for dt in 0..cue {
                write_pattern(&mut frames, dt, n_in, c1);
            }
            // Cue 2: [cue2_start .. cue2_start + cue)
            for dt in 0..cue {
                write_pattern(&mut frames, cue2_start + dt, n_in, c2);
            }
            // Balancing pulses during delay so every quartet member has
            // identically `2 * cue` frames of pattern 0 and `2 * cue` of pattern 1.
            let slots = sample_distinct(rng, cfg.t_delay, 2 * cue);
            let mut bal_patterns = Vec::with_capacity(2 * cue);
            if c1 == c2 {
                let opp = 1 - c1;
                for _ in 0..2 * cue {
                    bal_patterns.push(opp);
                }
            } else {
                for _ in 0..cue {
                    bal_patterns.push(0);
                    bal_patterns.push(1);
                }
            }
            for i in (1..bal_patterns.len()).rev() {
                let j = rng.gen_index(i + 1);
                bal_patterns.swap(i, j);
            }
            for (&slot, &pat) in slots.iter().zip(&bal_patterns) {
                write_pattern(&mut frames, delay_start + slot, n_in, pat);
            }

            out.push(TemporalSuiteExample {
                frames,
                timesteps: total_t,
                n_in,
                label,
            });
        }
    }

    for i in (1..out.len()).rev() {
        let j = rng.gen_index(i + 1);
        out.swap(i, j);
    }
    out
}

#[inline]
fn mix(hash: &mut u64, value: u64) {
    *hash ^= value;
    *hash = hash.wrapping_mul(0x100_0000_01b3);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_three_tasks_are_balanced_and_seed_deterministic() {
        let configs = [
            TemporalTaskConfig::Dms(DmsConfig::new(8, 2, 12, 0.25, 4)),
            TemporalTaskConfig::CueAccumulation(CueAccumulationConfig::new(8, 5, 20, 12, 4)),
            TemporalTaskConfig::DelayedXor(DelayedXorConfig::new(8, 1, 12, 4)),
        ];

        for cfg in configs {
            let a = TemporalSuiteSplit::generate(cfg, 40, 20, 0x149_0001).unwrap();
            let b = TemporalSuiteSplit::generate(cfg, 40, 20, 0x149_0001).unwrap();
            let c = TemporalSuiteSplit::generate(cfg, 40, 20, 0x149_0002).unwrap();

            assert_eq!(a, b, "same seed must replay bit-identically");
            assert_eq!(a.fingerprint(), b.fingerprint());
            assert_ne!(a.fingerprint(), c.fingerprint());

            for split in [&a.train, &a.test] {
                let n1 = split.iter().filter(|e| e.label == 1).count();
                let n0 = split.iter().filter(|e| e.label == 0).count();
                assert_eq!(
                    n0,
                    n1,
                    "classes must be exactly balanced for {:?}",
                    cfg.kind()
                );
                for ex in split {
                    assert_eq!(ex.timesteps, cfg.total_timesteps());
                    assert_eq!(ex.n_in, cfg.n_in());
                    assert_eq!(ex.frames.len(), ex.timesteps * ex.n_in);
                }
            }
        }
    }

    #[test]
    fn per_channel_counts_are_matched_across_classes() {
        let configs = [
            TemporalTaskConfig::Dms(DmsConfig::new(12, 2, 16, 0.5, 4)),
            TemporalTaskConfig::CueAccumulation(CueAccumulationConfig::new(12, 5, 20, 16, 4)),
            TemporalTaskConfig::DelayedXor(DelayedXorConfig::new(12, 2, 16, 4)),
        ];

        for cfg in configs {
            let split = TemporalSuiteSplit::generate(cfg, 40, 20, 0x149_0099).unwrap();
            let reference = split.train[0].channel_totals();
            for ex in split.train.iter().chain(&split.test) {
                assert_eq!(
                    ex.channel_totals(),
                    reference,
                    "per-channel totals must be identical across all trials for {:?}",
                    cfg.kind()
                );
            }
        }
    }

    #[test]
    fn configurable_delay_horizon_scales_sequence_length() {
        for t_delay in [8usize, 16, 32, 64] {
            let dms = DmsConfig::new(8, 2, t_delay, 0.0, 4);
            let split =
                TemporalSuiteSplit::generate(TemporalTaskConfig::Dms(dms), 16, 16, 7).unwrap();
            assert_eq!(split.t_delay, t_delay);
            assert_eq!(split.timesteps, 2 * 2 + t_delay + 4);

            let xor = DelayedXorConfig::new(8, 1, t_delay, 4);
            let split_x =
                TemporalSuiteSplit::generate(TemporalTaskConfig::DelayedXor(xor), 16, 16, 7)
                    .unwrap();
            assert_eq!(split_x.t_delay, t_delay);
            assert_eq!(split_x.timesteps, 2 + t_delay + 4);
        }
    }

    #[test]
    fn invalid_configs_and_sizes_are_rejected() {
        let dms_bad_in = TemporalTaskConfig::Dms(DmsConfig::new(3, 1, 8, 0.0, 4));
        assert!(TemporalSuiteSplit::generate(dms_bad_in, 16, 16, 1).is_err());

        let cue_even =
            TemporalTaskConfig::CueAccumulation(CueAccumulationConfig::new(8, 4, 20, 8, 4));
        assert!(TemporalSuiteSplit::generate(cue_even, 16, 16, 1).is_err());

        let xor_ok = TemporalTaskConfig::DelayedXor(DelayedXorConfig::new(8, 1, 8, 4));
        assert!(TemporalSuiteSplit::generate(xor_ok, 10, 16, 1).is_err());
        assert!(TemporalSuiteSplit::generate(xor_ok, 16, 0, 1).is_err());
    }
}
