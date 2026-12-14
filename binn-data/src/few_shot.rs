//! N-way K-shot episodic loader with disjoint meta-train / meta-test class splits.
//!
//! Provides [`FewShotConfig`], [`FewShotEpisode`], [`FewShotEpisodeGenerator`],
//! and a deterministic synthetic multi-class temporal fixture builder for CI.
//!
//! All episode draws use [`binn_core::Rng`] (ChaCha12, GC3) and guarantee:
//! - Strictly disjoint meta-train and meta-test class sets.
//! - Strictly disjoint support and query sample indices within every episode.
//! - Balanced `N * K` support examples and `N * Q` query examples per episode
//!   with contiguous episodic labels in `0..N`.

use std::collections::{BTreeMap, BTreeSet};

use binn_core::Rng;

use crate::online_stream::OnlineSample;
use crate::shd::ShdSplit;

/// Which disjoint class split to sample an episode from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FewShotSplit {
    MetaTrain,
    MetaTest,
}

/// Configuration for N-way K-shot Q-query episode generation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FewShotConfig {
    /// Number of classes per episode (`N`, e.g. 5).
    pub n_way: usize,
    /// Labeled support examples per class (`K`, e.g. 1 or 5).
    pub k_shot: usize,
    /// Evaluation query examples per class (`Q`, e.g. 5 or 10).
    pub q_query: usize,
    /// Class IDs reserved for meta-training (disjoint from `meta_test_classes`).
    pub meta_train_classes: Vec<u32>,
    /// Class IDs reserved for meta-testing (disjoint from `meta_train_classes`).
    pub meta_test_classes: Vec<u32>,
}

impl FewShotConfig {
    /// Validate configuration invariants.
    pub fn validate(&self) -> Result<(), String> {
        if self.n_way < 2 {
            return Err("FewShotConfig: n_way must be >= 2".into());
        }
        if self.k_shot == 0 {
            return Err("FewShotConfig: k_shot must be >= 1".into());
        }
        if self.q_query == 0 {
            return Err("FewShotConfig: q_query must be >= 1".into());
        }
        let train_set: BTreeSet<u32> = self.meta_train_classes.iter().copied().collect();
        let test_set: BTreeSet<u32> = self.meta_test_classes.iter().copied().collect();
        if train_set.len() != self.meta_train_classes.len() {
            return Err("FewShotConfig: duplicate classes in meta_train_classes".into());
        }
        if test_set.len() != self.meta_test_classes.len() {
            return Err("FewShotConfig: duplicate classes in meta_test_classes".into());
        }
        if !train_set.is_disjoint(&test_set) {
            return Err(
                "FewShotConfig: meta_train_classes and meta_test_classes must be disjoint".into(),
            );
        }
        if train_set.len() < self.n_way {
            return Err(format!(
                "FewShotConfig: meta_train_classes ({}) < n_way ({})",
                train_set.len(),
                self.n_way
            ));
        }
        if test_set.len() < self.n_way {
            return Err(format!(
                "FewShotConfig: meta_test_classes ({}) < n_way ({})",
                test_set.len(),
                self.n_way
            ));
        }
        Ok(())
    }

    /// Default 20-class SHD split: classes `0..10` meta-train, `10..20` meta-test.
    pub fn shd_default(n_way: usize, k_shot: usize, q_query: usize) -> Self {
        Self {
            n_way,
            k_shot,
            q_query,
            meta_train_classes: (0..10).collect(),
            meta_test_classes: (10..20).collect(),
        }
    }
}

/// One example inside a [`FewShotEpisode`].
#[derive(Clone, Debug, PartialEq)]
pub struct FewShotSample {
    /// Row-major `[t × n_in]` spike frames.
    pub frames: Vec<f32>,
    pub t: usize,
    pub n_in: usize,
    /// Episodic class index in `0..n_way`.
    pub episode_label: u32,
    /// Original dataset class ID.
    pub original_class: u32,
    /// Original sample index in the source pool.
    pub source_index: usize,
}

/// One sampled N-way K-shot support + Q-query episode.
#[derive(Clone, Debug, PartialEq)]
pub struct FewShotEpisode {
    pub episode_id: usize,
    pub split: FewShotSplit,
    pub n_way: usize,
    pub k_shot: usize,
    pub q_query: usize,
    /// Original class IDs selected for this episode (length `n_way`).
    pub selected_classes: Vec<u32>,
    /// Support set (`n_way * k_shot` examples).
    pub support: Vec<FewShotSample>,
    /// Query set (`n_way * q_query` examples), disjoint from `support`.
    pub query: Vec<FewShotSample>,
}

/// Deterministic N-way K-shot episode generator backed by [`binn_core::Rng`].
#[derive(Clone, Debug)]
pub struct FewShotEpisodeGenerator {
    config: FewShotConfig,
    by_class: BTreeMap<u32, Vec<OnlineSample>>,
    n_in: usize,
    t: usize,
    rng: Rng,
    episode_counter: usize,
}

impl FewShotEpisodeGenerator {
    /// Construct from a validated [`FewShotConfig`], a pool of [`OnlineSample`]s,
    /// and a ChaCha12 seed.
    pub fn new(config: FewShotConfig, pool: Vec<OnlineSample>, seed: u64) -> Result<Self, String> {
        config.validate()?;
        if pool.is_empty() {
            return Err("FewShotEpisodeGenerator: sample pool is empty".into());
        }
        let n_in = pool[0].n_in;
        let t = pool[0].t;
        let mut by_class: BTreeMap<u32, Vec<OnlineSample>> = BTreeMap::new();
        for sample in pool {
            if sample.n_in != n_in || sample.t != t {
                return Err("FewShotEpisodeGenerator: inconsistent sample geometry".into());
            }
            by_class.entry(sample.label).or_default().push(sample);
        }

        let min_per_class = config.k_shot + config.q_query;
        for &c in config
            .meta_train_classes
            .iter()
            .chain(config.meta_test_classes.iter())
        {
            let count = by_class.get(&c).map_or(0, Vec::len);
            if count < min_per_class {
                return Err(format!(
                    "FewShotEpisodeGenerator: class {c} has {count} samples, need at least k_shot + q_query = {min_per_class}"
                ));
            }
        }

        Ok(Self {
            config,
            by_class,
            n_in,
            t,
            rng: Rng::new(seed ^ 0xFE54_07E5_0000_0001),
            episode_counter: 0,
        })
    }

    /// Construct directly from an [`ShdSplit`] (combining train + test pools,
    /// partitioned strictly by class ID via `config`).
    pub fn from_shd_split(
        config: FewShotConfig,
        split: &ShdSplit,
        seed: u64,
    ) -> Result<Self, String> {
        let mut pool = Vec::with_capacity(split.train.len() + split.test.len());
        for (idx, s) in split.train.iter().chain(split.test.iter()).enumerate() {
            pool.push(OnlineSample {
                frames: s.frames.clone(),
                t: s.t,
                n_in: s.n_in,
                label: s.label,
                source_index: idx,
            });
        }
        Self::new(config, pool, seed)
    }

    #[inline]
    pub fn config(&self) -> &FewShotConfig {
        &self.config
    }

    #[inline]
    pub const fn n_in(&self) -> usize {
        self.n_in
    }

    #[inline]
    pub const fn timesteps(&self) -> usize {
        self.t
    }

    /// Sample the next deterministic episode from `split`.
    pub fn next_episode(&mut self, split: FewShotSplit) -> FewShotEpisode {
        let class_pool = match split {
            FewShotSplit::MetaTrain => &self.config.meta_train_classes,
            FewShotSplit::MetaTest => &self.config.meta_test_classes,
        };

        let mut classes = class_pool.clone();
        shuffle_with_rng(&mut classes, &mut self.rng);
        classes.truncate(self.config.n_way);

        let mut support = Vec::with_capacity(self.config.n_way * self.config.k_shot);
        let mut query = Vec::with_capacity(self.config.n_way * self.config.q_query);

        for (ep_label, &orig_class) in classes.iter().enumerate() {
            let candidates = &self.by_class[&orig_class];
            let mut indices: Vec<usize> = (0..candidates.len()).collect();
            shuffle_with_rng(&mut indices, &mut self.rng);

            for &idx in &indices[..self.config.k_shot] {
                let s = &candidates[idx];
                support.push(FewShotSample {
                    frames: s.frames.clone(),
                    t: s.t,
                    n_in: s.n_in,
                    episode_label: ep_label as u32,
                    original_class: orig_class,
                    source_index: s.source_index,
                });
            }
            for &idx in &indices[self.config.k_shot..self.config.k_shot + self.config.q_query] {
                let s = &candidates[idx];
                query.push(FewShotSample {
                    frames: s.frames.clone(),
                    t: s.t,
                    n_in: s.n_in,
                    episode_label: ep_label as u32,
                    original_class: orig_class,
                    source_index: s.source_index,
                });
            }
        }

        // Deterministically shuffle presentation order within support and query.
        shuffle_with_rng(&mut support, &mut self.rng);
        shuffle_with_rng(&mut query, &mut self.rng);

        let episode_id = self.episode_counter;
        self.episode_counter += 1;

        FewShotEpisode {
            episode_id,
            split,
            n_way: self.config.n_way,
            k_shot: self.config.k_shot,
            q_query: self.config.q_query,
            selected_classes: classes,
            support,
            query,
        }
    }

    /// Convenience wrapper for meta-train episodes.
    pub fn next_meta_train_episode(&mut self) -> FewShotEpisode {
        self.next_episode(FewShotSplit::MetaTrain)
    }

    /// Convenience wrapper for meta-test episodes.
    pub fn next_meta_test_episode(&mut self) -> FewShotEpisode {
        self.next_episode(FewShotSplit::MetaTest)
    }
}

/// Deterministic synthetic multi-class temporal spike-pattern pool for CI and
/// unit tests.
///
/// Each class `c` owns a distinct spatio-temporal motif across channels and
/// timesteps plus seeded background Poisson-like spike noise, so fast
/// adaptation on unseen meta-test classes is genuinely learnable.
pub fn synthesize_few_shot_pool(
    n_classes: usize,
    samples_per_class: usize,
    t: usize,
    n_in: usize,
    seed: u64,
) -> Vec<OnlineSample> {
    assert!(n_classes >= 2 && samples_per_class >= 1 && t >= 4 && n_in >= n_classes);
    let mut rng = Rng::new(seed ^ 0x5717_F354_0000_0001);
    let mut pool = Vec::with_capacity(n_classes * samples_per_class);
    let mut source_index = 0usize;

    for c in 0..n_classes {
        // Class-specific preferred channels (3 distinct channels per class).
        let ch0 = (c * 3) % n_in;
        let ch1 = (c * 3 + 1) % n_in;
        let ch2 = (c * 3 + 2) % n_in;
        // Class-specific temporal phase window.
        let phase = (c * t) / n_classes;

        for _ in 0..samples_per_class {
            let mut frames = vec![0.0f32; t * n_in];
            // Signal burst across the class's preferred channels and temporal window.
            for dt in 0..(t / 3).max(2) {
                let step = (phase + dt) % t;
                if rng.next_f32() < 0.85 {
                    frames[step * n_in + ch0] += 1.0;
                }
                if rng.next_f32() < 0.80 {
                    frames[step * n_in + ch1] += 1.0;
                }
                if rng.next_f32() < 0.75 {
                    frames[((step + 1) % t) * n_in + ch2] += 1.0;
                }
            }
            // Sparse background distractor spikes.
            for step in 0..t {
                for ch in 0..n_in {
                    if rng.next_f32() < 0.04 {
                        frames[step * n_in + ch] += 1.0;
                    }
                }
            }
            pool.push(OnlineSample {
                frames,
                t,
                n_in,
                label: c as u32,
                source_index,
            });
            source_index += 1;
        }
    }
    pool
}

fn shuffle_with_rng<T>(slice: &mut [T], rng: &mut Rng) {
    if slice.len() <= 1 {
        return;
    }
    for i in (1..slice.len()).rev() {
        let j = rng.gen_index(i + 1);
        slice.swap(i, j);
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    #[test]
    fn few_shot_config_rejects_overlapping_splits() {
        let bad = FewShotConfig {
            n_way: 3,
            k_shot: 1,
            q_query: 2,
            meta_train_classes: vec![0, 1, 2],
            meta_test_classes: vec![2, 3, 4],
        };
        assert!(bad.validate().is_err());
    }

    #[test]
    fn few_shot_episodes_are_disjoint_and_deterministic() {
        let pool = synthesize_few_shot_pool(10, 12, 16, 32, 101);
        let cfg = FewShotConfig {
            n_way: 5,
            k_shot: 1,
            q_query: 5,
            meta_train_classes: vec![0, 1, 2, 3, 4],
            meta_test_classes: vec![5, 6, 7, 8, 9],
        };
        let mut gen_a = FewShotEpisodeGenerator::new(cfg.clone(), pool.clone(), 2026).unwrap();
        let mut gen_b = FewShotEpisodeGenerator::new(cfg.clone(), pool, 2026).unwrap();

        let ep_train_a = gen_a.next_meta_train_episode();
        let ep_train_b = gen_b.next_meta_train_episode();
        assert_eq!(ep_train_a, ep_train_b);

        let ep_test_a = gen_a.next_meta_test_episode();
        let ep_test_b = gen_b.next_meta_test_episode();
        assert_eq!(ep_test_a, ep_test_b);

        // Disjoint class sets between meta-train and meta-test episodes.
        let train_classes: BTreeSet<u32> = ep_train_a.selected_classes.iter().copied().collect();
        let test_classes: BTreeSet<u32> = ep_test_a.selected_classes.iter().copied().collect();
        assert!(train_classes.is_disjoint(&test_classes));

        // Exact N*K support and N*Q query sizes, and disjoint sample indices.
        assert_eq!(ep_test_a.support.len(), 5);
        assert_eq!(ep_test_a.query.len(), 25);
        let sup_ids: BTreeSet<usize> = ep_test_a.support.iter().map(|s| s.source_index).collect();
        let qry_ids: BTreeSet<usize> = ep_test_a.query.iter().map(|s| s.source_index).collect();
        assert!(sup_ids.is_disjoint(&qry_ids));
    }
}
