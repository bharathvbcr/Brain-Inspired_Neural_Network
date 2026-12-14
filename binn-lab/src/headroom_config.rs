//! Configuration and deterministic config hashing for the configurable-headroom
//! temporal matched-architecture suite (`c1-headroom-*`).
//!
//! Every task, scale, forward-graph, seed-block, and hyperparameter-grid
//! parameter is mixed into the config hash. Archived G2 configs (`c1-match-*`,
//! `c1-dfa-*`, `c1-rl-*`, `c1-eventprop-*`, `c1-118207fbc3eaba53`) are untouched.

use std::collections::BTreeSet;

use binn_data::{HeadroomTemporalConfig, HEADROOM_CHANCE, HEADROOM_DIFFICULTIES};
use binn_learn::{HeadroomTrainSpec, MatchedForward, DEFAULT_HEADROOM_BATCH, DEFAULT_MATCHED_BETA};

/// Protocol version mixed into every `c1-headroom-*` hash.
pub const C1_HEADROOM_PROTOCOL_VERSION: u64 = 30;
/// Hash prefix for the configurable-headroom temporal matched-arch suite.
pub const C1_HEADROOM_HASH_PREFIX: &str = "c1-headroom-";
/// Experiment name.
pub const C1_HEADROOM_EXPERIMENT: &str = "c1-headroom";
/// Strict lower bound of the T-4 dense-pole ceiling band.
pub const T4_CEILING_MIN: f32 = 0.70;
/// Strict upper bound of the T-4 dense-pole ceiling band.
pub const T4_CEILING_MAX: f32 = 0.90;

/// Disjoint master seed for calibration operating-point selection.
pub const HEADROOM_CAL_MASTER_SEED: u64 = 0xC1AD_CA11_0000_0001;
/// Disjoint master seed for confirmatory ranking (`n >= 20`).
pub const HEADROOM_CONF_MASTER_SEED: u64 = 0xC1AD_C0AF_0000_0001;

/// Full configuration for one `c1-headroom-*` run.
#[derive(Clone, Debug, PartialEq)]
pub struct HeadroomConfig {
    pub experiment: String,
    pub protocol_version: u64,
    /// Index into `HEADROOM_DIFFICULTIES` (or `usize::MAX` for custom task).
    pub difficulty_rung: usize,
    pub task: HeadroomTemporalConfig,
    pub forward: MatchedForward,
    pub n_hidden: usize,
    pub in_scale: f32,
    pub beta: f32,
    pub epochs: usize,
    pub batch_size: usize,
    pub n_train: usize,
    pub n_test: usize,
    pub cal_master_seed: u64,
    pub n_cal_seeds: usize,
    pub conf_master_seed: u64,
    pub n_conf_seeds: usize,
    /// Shared learning-rate grid swept identically by every arm and the ceiling.
    pub lr_grid: Vec<f32>,
    /// Shared weight-decay grid swept identically by every arm and the ceiling.
    pub lambda_grid: Vec<f32>,
    pub chance_baseline: f32,
    pub g2_min_gap_closed: f32,
    pub g2_min_accuracy: f32,
    pub g2_confidence_z: f32,
    pub g2_min_reference_gap: f32,
    pub scientific_n_seeds: usize,
    pub quick: bool,
}

impl HeadroomConfig {
    /// Scientific preset for a difficulty rung (`0..HEADROOM_DIFFICULTIES.len()`)
    /// and forward graph (`FeedForward` or `Recurrent`).
    pub fn scientific(difficulty_rung: usize, forward: MatchedForward) -> Self {
        let task = HEADROOM_DIFFICULTIES
            .get(difficulty_rung)
            .copied()
            .expect("difficulty_rung out of bounds for HEADROOM_DIFFICULTIES");
        let in_scale = HeadroomTrainSpec::default_in_scale(task.n_features);
        Self {
            experiment: C1_HEADROOM_EXPERIMENT.into(),
            protocol_version: C1_HEADROOM_PROTOCOL_VERSION,
            difficulty_rung,
            task,
            forward,
            n_hidden: 48,
            in_scale,
            beta: DEFAULT_MATCHED_BETA,
            epochs: 30,
            batch_size: DEFAULT_HEADROOM_BATCH,
            n_train: 120,
            n_test: 60,
            cal_master_seed: HEADROOM_CAL_MASTER_SEED,
            n_cal_seeds: 5,
            conf_master_seed: HEADROOM_CONF_MASTER_SEED,
            n_conf_seeds: 20,
            lr_grid: vec![0.005, 0.02, 0.05],
            lambda_grid: vec![0.0, 0.0005],
            chance_baseline: HEADROOM_CHANCE,
            g2_min_gap_closed: 0.50,
            g2_min_accuracy: 0.65,
            g2_confidence_z: 1.96,
            g2_min_reference_gap: 0.15,
            scientific_n_seeds: 20,
            quick: false,
        }
    }

    /// Fast smoke/CI preset (pilot only — never emits a scientific PASS/FAIL).
    pub fn quick(difficulty_rung: usize, forward: MatchedForward) -> Self {
        let mut c = Self::scientific(difficulty_rung, forward);
        c.quick = true;
        c.n_hidden = 24;
        c.epochs = 6;
        c.n_train = 40;
        c.n_test = 24;
        c.n_cal_seeds = 2;
        c.n_conf_seeds = 4;
        c.lr_grid = vec![0.01, 0.04];
        c.lambda_grid = vec![0.0];
        c
    }

    /// Calibration seed list derived from `cal_master_seed`.
    pub fn cal_seeds(&self) -> Vec<u64> {
        derive_seeds(self.cal_master_seed, self.n_cal_seeds)
    }

    /// Confirmatory seed list derived from `conf_master_seed`.
    pub fn conf_seeds(&self) -> Vec<u64> {
        derive_seeds(self.conf_master_seed, self.n_conf_seeds)
    }

    /// Verify that calibration and confirmatory seed blocks have zero overlap.
    pub fn assert_disjoint_seed_blocks(&self) {
        let cal: BTreeSet<u64> = self.cal_seeds().into_iter().collect();
        let conf: BTreeSet<u64> = self.conf_seeds().into_iter().collect();
        assert_eq!(
            cal.len(),
            self.n_cal_seeds,
            "calibration seeds must be unique"
        );
        assert_eq!(
            conf.len(),
            self.n_conf_seeds,
            "confirmatory seeds must be unique"
        );
        assert!(
            cal.is_disjoint(&conf),
            "calibration and confirmatory seed blocks must be strictly disjoint"
        );
    }

    /// Cartesian product `(lr, lambda)` grid shared by every arm and ceiling.
    pub fn grid_points(&self) -> Vec<(f32, f32)> {
        let mut pts = Vec::with_capacity(self.lr_grid.len() * self.lambda_grid.len());
        for &lr in &self.lr_grid {
            for &lambda in &self.lambda_grid {
                pts.push((lr, lambda));
            }
        }
        pts
    }

    /// Stable FNV-1a 64-bit hash mixing every task, scale, graph, seed, and grid parameter.
    pub fn hash(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        mix(&mut h, self.protocol_version);
        for &b in self.experiment.as_bytes() {
            mix(&mut h, b as u64);
        }
        mix(&mut h, self.difficulty_rung as u64);
        self.task.mix_into_hash(&mut h);
        mix(&mut h, u64::from(self.forward.is_recurrent()));
        mix(&mut h, self.n_hidden as u64);
        mix(&mut h, self.in_scale.to_bits() as u64);
        mix(&mut h, self.beta.to_bits() as u64);
        mix(&mut h, self.epochs as u64);
        mix(&mut h, self.batch_size as u64);
        mix(&mut h, self.n_train as u64);
        mix(&mut h, self.n_test as u64);
        mix(&mut h, self.cal_master_seed);
        mix(&mut h, self.n_cal_seeds as u64);
        mix(&mut h, self.conf_master_seed);
        mix(&mut h, self.n_conf_seeds as u64);
        mix(&mut h, self.lr_grid.len() as u64);
        for &lr in &self.lr_grid {
            mix(&mut h, lr.to_bits() as u64);
        }
        mix(&mut h, self.lambda_grid.len() as u64);
        for &lam in &self.lambda_grid {
            mix(&mut h, lam.to_bits() as u64);
        }
        mix(&mut h, self.chance_baseline.to_bits() as u64);
        mix(&mut h, self.g2_min_gap_closed.to_bits() as u64);
        mix(&mut h, self.g2_min_accuracy.to_bits() as u64);
        mix(&mut h, self.g2_confidence_z.to_bits() as u64);
        mix(&mut h, self.g2_min_reference_gap.to_bits() as u64);
        mix(&mut h, self.scientific_n_seeds as u64);
        mix(&mut h, u64::from(self.quick));
        h
    }

    /// Prefixed hex hash string (`c1-headroom-<16hex>`).
    pub fn hash_string(&self) -> String {
        format!("{}{:016x}", C1_HEADROOM_HASH_PREFIX, self.hash())
    }
}

fn derive_seeds(master: u64, n: usize) -> Vec<u64> {
    const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;
    (0..n)
        .map(|i| master ^ GOLDEN.wrapping_mul(i as u64 + 1))
        .collect()
}

#[inline]
fn mix(h: &mut u64, word: u64) {
    *h ^= word;
    *h = (*h).wrapping_mul(0x100_0000_01b3);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn headroom_config_hashes_every_axis_and_keeps_seeds_disjoint() {
        let ff = HeadroomConfig::scientific(2, MatchedForward::FeedForward);
        let rec = HeadroomConfig::scientific(2, MatchedForward::Recurrent);
        ff.assert_disjoint_seed_blocks();
        rec.assert_disjoint_seed_blocks();
        assert!(ff.hash_string().starts_with(C1_HEADROOM_HASH_PREFIX));
        assert_ne!(ff.hash_string(), rec.hash_string());

        let mut alt_grid = ff.clone();
        alt_grid.lr_grid.push(0.12);
        assert_ne!(ff.hash_string(), alt_grid.hash_string());

        let mut alt_scale = ff.clone();
        alt_scale.in_scale *= 0.9;
        assert_ne!(ff.hash_string(), alt_scale.hash_string());

        let r1 = HeadroomConfig::scientific(1, MatchedForward::FeedForward);
        assert_ne!(ff.hash_string(), r1.hash_string());
    }
}
