//! Configuration and deterministic hashing for the unified online one-pass
//! streaming and N-way K-shot few-shot benchmark suite.
//!
//! Disjoint seed blocks and preregistered BINN loss bars are locked in
//! `results/PREREG_ONLINE_ONE_PASS_AND_FEW_SHOT.md`.

use std::path::PathBuf;

use binn_core::Rng;

pub const ONLINE_ONE_PASS_PROTOCOL_VERSION: u64 = 1;
pub const FEW_SHOT_PROTOCOL_VERSION: u64 = 1;

pub const ONLINE_ONE_PASS_EXPERIMENT: &str = "online-one-pass";
pub const FEW_SHOT_EXPERIMENT: &str = "few-shot-episodes";

/// Locked disjoint master seeds (never reused across quick/scientific or suites).
pub const ONLINE_ONE_PASS_QUICK_MASTER_SEED: u64 = 0x0E1E_0001_0000_0001;
pub const ONLINE_ONE_PASS_SCIENTIFIC_MASTER_SEED: u64 = 0x0E1E_5C1E_0000_0001;
pub const FEW_SHOT_QUICK_MASTER_SEED: u64 = 0xFE54_0001_0000_0001;
pub const FEW_SHOT_SCIENTIFIC_MASTER_SEED: u64 = 0xFE54_5C1E_0000_0001;

/// Dataset source for online one-pass and few-shot benchmarks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OnlineDatasetSource {
    /// Deterministic synthetic spatio-temporal spike fixture (CI / `--quick`).
    SyntheticFixture,
    /// Shortcut-resistant 4-class temporal-order stream (rate-accessible).
    TemporalOrderAccessible,
    /// On-disk SHD bin cache (`train.bin` / `test.bin` directory).
    ShdDir(PathBuf),
}

impl OnlineDatasetSource {
    pub fn id(&self) -> String {
        match self {
            Self::SyntheticFixture => "synthetic-fixture".into(),
            Self::TemporalOrderAccessible => "temporal-order-accessible".into(),
            Self::ShdDir(p) => format!("shd-dir:{}", p.display()),
        }
    }
}

/// Configuration for the `online-one-pass` single-pass streaming benchmark.
#[derive(Clone, Debug, PartialEq)]
pub struct OnlineOnePassConfig {
    pub protocol_version: u64,
    pub experiment: String,
    pub master_seed: u64,
    pub n_seeds: usize,
    pub required_scientific_seeds: usize,
    pub quick: bool,
    pub hidden: usize,
    pub lr: f32,
    pub lambda: f32,
    pub beta: f32,
    /// Number of stream samples for synthetic fixtures (ignored for SHD dir).
    pub synthetic_samples: usize,
    pub synthetic_n_in: usize,
    pub synthetic_t: usize,
    pub synthetic_n_classes: usize,
    pub dataset: OnlineDatasetSource,
    /// Preregistered BINN loss bar for final prequential accuracy.
    pub min_prequential_accuracy: f32,
    /// Preregistered BINN loss bar for Area Under the Learning Curve (AULC).
    pub min_aulc: f32,
}

impl OnlineOnePassConfig {
    /// Fast CI / pilot schedule over deterministic synthetic fixture.
    pub fn quick() -> Self {
        Self {
            protocol_version: ONLINE_ONE_PASS_PROTOCOL_VERSION,
            experiment: ONLINE_ONE_PASS_EXPERIMENT.into(),
            master_seed: ONLINE_ONE_PASS_QUICK_MASTER_SEED,
            n_seeds: 2,
            required_scientific_seeds: 5,
            quick: true,
            hidden: 32,
            lr: 0.04,
            lambda: 1e-4,
            beta: 2.0,
            synthetic_samples: 80,
            synthetic_n_in: 24,
            synthetic_t: 16,
            synthetic_n_classes: 4,
            dataset: OnlineDatasetSource::SyntheticFixture,
            min_prequential_accuracy: 0.45,
            min_aulc: 0.35,
        }
    }

    /// Preregistered scientific schedule.
    pub fn scientific() -> Self {
        Self {
            protocol_version: ONLINE_ONE_PASS_PROTOCOL_VERSION,
            experiment: ONLINE_ONE_PASS_EXPERIMENT.into(),
            master_seed: ONLINE_ONE_PASS_SCIENTIFIC_MASTER_SEED,
            n_seeds: 5,
            required_scientific_seeds: 5,
            quick: false,
            hidden: 128,
            lr: 0.02,
            lambda: 1e-4,
            beta: 2.0,
            synthetic_samples: 400,
            synthetic_n_in: 32,
            synthetic_t: 32,
            synthetic_n_classes: 4,
            dataset: OnlineDatasetSource::SyntheticFixture,
            min_prequential_accuracy: 0.55,
            min_aulc: 0.45,
        }
    }

    /// Derive deterministic per-replicate seeds via ChaCha12.
    pub fn seeds(&self) -> Vec<u64> {
        let mut rng = Rng::new(self.master_seed);
        (0..self.n_seeds).map(|_| rng.next_u64()).collect()
    }

    /// Deterministic FNV-1a configuration hash.
    pub fn config_hash(&self) -> String {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        fn mix(h: &mut u64, bytes: &[u8]) {
            for &b in bytes {
                *h ^= b as u64;
                *h = h.wrapping_mul(0x100_0000_01b3);
            }
        }
        mix(&mut h, self.experiment.as_bytes());
        mix(&mut h, &self.protocol_version.to_le_bytes());
        mix(&mut h, &self.master_seed.to_le_bytes());
        mix(&mut h, &(self.n_seeds as u64).to_le_bytes());
        mix(&mut h, &(self.hidden as u64).to_le_bytes());
        mix(&mut h, &self.lr.to_bits().to_le_bytes());
        mix(&mut h, &self.lambda.to_bits().to_le_bytes());
        mix(&mut h, &self.beta.to_bits().to_le_bytes());
        mix(&mut h, &(self.synthetic_samples as u64).to_le_bytes());
        mix(&mut h, self.dataset.id().as_bytes());
        format!("{}-{h:016x}", self.experiment)
    }
}

/// Configuration for the `few-shot-episodes` N-way K-shot benchmark.
#[derive(Clone, Debug, PartialEq)]
pub struct FewShotBenchConfig {
    pub protocol_version: u64,
    pub experiment: String,
    pub master_seed: u64,
    pub n_seeds: usize,
    pub required_scientific_seeds: usize,
    pub quick: bool,
    pub hidden: usize,
    pub lr: f32,
    pub lambda: f32,
    pub beta: f32,
    pub n_way: usize,
    pub k_shots: Vec<usize>,
    pub q_query: usize,
    pub n_episodes: usize,
    pub synthetic_n_classes: usize,
    pub synthetic_samples_per_class: usize,
    pub synthetic_n_in: usize,
    pub synthetic_t: usize,
    pub dataset: OnlineDatasetSource,
    /// Preregistered BINN loss bar for 5-way 1-shot query accuracy.
    pub min_query_acc_1shot: f32,
    /// Preregistered BINN loss bar for 5-way 5-shot query accuracy.
    pub min_query_acc_5shot: f32,
}

impl FewShotBenchConfig {
    /// Fast CI / pilot schedule with `N = 5`, `K in {1, 5}`.
    pub fn quick() -> Self {
        Self {
            protocol_version: FEW_SHOT_PROTOCOL_VERSION,
            experiment: FEW_SHOT_EXPERIMENT.into(),
            master_seed: FEW_SHOT_QUICK_MASTER_SEED,
            n_seeds: 2,
            required_scientific_seeds: 5,
            quick: true,
            hidden: 32,
            lr: 0.05,
            lambda: 1e-4,
            beta: 2.0,
            n_way: 5,
            k_shots: vec![1, 5],
            q_query: 3,
            n_episodes: 4,
            synthetic_n_classes: 10,
            synthetic_samples_per_class: 10,
            synthetic_n_in: 32,
            synthetic_t: 12,
            dataset: OnlineDatasetSource::SyntheticFixture,
            min_query_acc_1shot: 0.35,
            min_query_acc_5shot: 0.50,
        }
    }

    /// Preregistered scientific schedule with `N = 5`, `K in {1, 5}`.
    pub fn scientific() -> Self {
        Self {
            protocol_version: FEW_SHOT_PROTOCOL_VERSION,
            experiment: FEW_SHOT_EXPERIMENT.into(),
            master_seed: FEW_SHOT_SCIENTIFIC_MASTER_SEED,
            n_seeds: 5,
            required_scientific_seeds: 5,
            quick: false,
            hidden: 128,
            lr: 0.03,
            lambda: 1e-4,
            beta: 2.0,
            n_way: 5,
            k_shots: vec![1, 5],
            q_query: 5,
            n_episodes: 20,
            synthetic_n_classes: 20,
            synthetic_samples_per_class: 16,
            synthetic_n_in: 64,
            synthetic_t: 16,
            dataset: OnlineDatasetSource::SyntheticFixture,
            min_query_acc_1shot: 0.40,
            min_query_acc_5shot: 0.55,
        }
    }

    /// Floor for a given `k_shot`.
    pub fn floor_for_k(&self, k_shot: usize) -> f32 {
        if k_shot <= 1 {
            self.min_query_acc_1shot
        } else {
            self.min_query_acc_5shot
        }
    }

    /// Derive deterministic per-replicate seeds via ChaCha12.
    pub fn seeds(&self) -> Vec<u64> {
        let mut rng = Rng::new(self.master_seed);
        (0..self.n_seeds).map(|_| rng.next_u64()).collect()
    }

    /// Deterministic FNV-1a configuration hash.
    pub fn config_hash(&self) -> String {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        fn mix(h: &mut u64, bytes: &[u8]) {
            for &b in bytes {
                *h ^= b as u64;
                *h = h.wrapping_mul(0x100_0000_01b3);
            }
        }
        mix(&mut h, self.experiment.as_bytes());
        mix(&mut h, &self.protocol_version.to_le_bytes());
        mix(&mut h, &self.master_seed.to_le_bytes());
        mix(&mut h, &(self.n_seeds as u64).to_le_bytes());
        mix(&mut h, &(self.hidden as u64).to_le_bytes());
        mix(&mut h, &(self.n_way as u64).to_le_bytes());
        for &k in &self.k_shots {
            mix(&mut h, &(k as u64).to_le_bytes());
        }
        mix(&mut h, &(self.q_query as u64).to_le_bytes());
        mix(&mut h, &(self.n_episodes as u64).to_le_bytes());
        mix(&mut h, self.dataset.id().as_bytes());
        format!("{}-{h:016x}", self.experiment)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    #[test]
    fn seed_blocks_are_disjoint_and_hashes_are_stable() {
        let o_q = OnlineOnePassConfig::quick();
        let o_s = OnlineOnePassConfig::scientific();
        let f_q = FewShotBenchConfig::quick();
        let f_s = FewShotBenchConfig::scientific();

        assert_eq!(
            o_q.config_hash(),
            OnlineOnePassConfig::quick().config_hash()
        );
        assert_ne!(o_q.config_hash(), o_s.config_hash());
        assert_ne!(f_q.config_hash(), f_s.config_hash());

        let mut all_seeds = BTreeSet::new();
        for s in o_q
            .seeds()
            .into_iter()
            .chain(o_s.seeds())
            .chain(f_q.seeds())
            .chain(f_s.seeds())
        {
            assert!(all_seeds.insert(s), "seed collision across disjoint blocks");
        }
    }
}
