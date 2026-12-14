//! Unified neuromorphic continual learning benchmark registry.
//!
//! Unifies:
//! - [`ClassIncrementalStream`] (synthetic class-incremental stream)
//! - [`SplitShdStream`] (auditory 5-task Split-SHD wrapping [`ShdSplit`])
//! - [`SplitNmnistStream`] (visual 5-task Split-N-MNIST wrapping [`NmnistSplit`])
//!
//! All three streams expose a single **task-free** learner-facing example type
//! ([`ContinualExample`], carrying only spatiotemporal frames + class label,
//! with zero task-ID fields) and a harness-private held-out probe API.

use std::path::Path;

use binn_core::Rng;

use crate::class_incremental::{ClassIncConfig, ClassIncrementalStream};
use crate::encoder::Sample;
use crate::nmnist::Sha256;
use crate::nmnist::{
    cache_dir_sha256, default_nmnist_dir, load_nmnist_fixture, load_nmnist_split,
    nmnist_split_sha256, NmnistSample, NmnistSplit,
};
use crate::shd::{
    default_shd_dir, load_fixture as load_shd_fixture, load_shd_split, ShdSample, ShdSplit,
};

/// Modality of a continual learning benchmark track.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContinualModality {
    Synthetic,
    Auditory,
    Visual,
}

impl ContinualModality {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Synthetic => "synthetic",
            Self::Auditory => "auditory",
            Self::Visual => "visual",
        }
    }
}

/// Registered continual benchmark track.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContinualTrack {
    Synthetic,
    SplitShd,
    SplitNmnist,
}

impl ContinualTrack {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Synthetic => "synthetic",
            Self::SplitShd => "split-shd",
            Self::SplitNmnist => "split-nmnist",
        }
    }

    pub const fn modality(self) -> ContinualModality {
        match self {
            Self::Synthetic => ContinualModality::Synthetic,
            Self::SplitShd => ContinualModality::Auditory,
            Self::SplitNmnist => ContinualModality::Visual,
        }
    }
}

/// Learner-facing continual learning example: spatiotemporal frames + class label only.
///
/// **Invariant:** contains no task-ID field (task-free learner interface).
#[derive(Clone, Debug, PartialEq)]
pub struct ContinualExample {
    /// Row-major `[t * n_in + c]` input frames.
    pub frames: Vec<f32>,
    /// Number of time bins `T`.
    pub t: usize,
    /// Input channel dimensionality `N_IN`.
    pub n_in: usize,
    /// Ground-truth class label in `0..n_classes`.
    pub label: u32,
}

impl ContinualExample {
    /// Mean-pooled feature vector across time bins (length `n_in`) for flat learners.
    pub fn flat_features(&self) -> Vec<f32> {
        if self.t == 0 || self.n_in == 0 {
            return Vec::new();
        }
        let mut out = vec![0.0f32; self.n_in];
        for tt in 0..self.t {
            let row = &self.frames[tt * self.n_in..(tt + 1) * self.n_in];
            for (dst, &v) in out.iter_mut().zip(row) {
                *dst += v;
            }
        }
        let inv_t = 1.0 / self.t as f32;
        for v in &mut out {
            *v *= inv_t;
        }
        out
    }

    /// Convert frames to a sequence of [`Sample`]s for [`crate::LatencyEncoder`].
    pub fn to_samples(&self) -> Vec<Sample> {
        (0..self.t)
            .map(|tt| {
                let row = self.frames[tt * self.n_in..(tt + 1) * self.n_in].to_vec();
                Sample::with_label(row, self.label)
            })
            .collect()
    }
}

/// Deterministic 5-task auditory Split-SHD stream wrapping [`ShdSplit`].
#[derive(Clone, Debug)]
pub struct SplitShdStream {
    split: ShdSplit,
    tasks: Vec<Vec<u32>>,
    phase: usize,
    phase_order: Vec<usize>,
    cursor: usize,
    seed: u64,
    cache_hash: String,
}

impl SplitShdStream {
    /// Load Split-SHD from `dir` if present, otherwise fall back to the CI fixture.
    pub fn load_or_fixture(dir: Option<&Path>, seed: u64) -> Self {
        let resolved = dir.map(Path::to_path_buf).unwrap_or_else(default_shd_dir);
        if let Ok(split) = load_shd_split(&resolved) {
            let hash = cache_dir_sha256(&resolved).unwrap_or_else(|_| shd_split_sha256(&split));
            return Self::from_split_with_hash(split, 5, seed, hash);
        }
        let split = load_shd_fixture().expect("in-memory SHD fixture always succeeds");
        let hash = shd_split_sha256(&split);
        Self::from_split_with_hash(split, 5, seed, hash)
    }

    /// Build a Split-SHD stream directly from an [`ShdSplit`].
    pub fn from_split(split: ShdSplit, n_tasks: usize, seed: u64) -> Self {
        let hash = shd_split_sha256(&split);
        Self::from_split_with_hash(split, n_tasks, seed, hash)
    }

    fn from_split_with_hash(
        split: ShdSplit,
        n_tasks: usize,
        seed: u64,
        cache_hash: String,
    ) -> Self {
        let tasks = partition_classes(split.n_classes, n_tasks);
        let mut s = Self {
            split,
            tasks,
            phase: 0,
            phase_order: Vec::new(),
            cursor: 0,
            seed,
            cache_hash,
        };
        s.rebuild_phase_order();
        s
    }

    fn rebuild_phase_order(&mut self) {
        self.cursor = 0;
        self.phase_order.clear();
        if self.phase >= self.tasks.len() {
            return;
        }
        let allowed = &self.tasks[self.phase];
        for (idx, sample) in self.split.train.iter().enumerate() {
            if allowed.contains(&sample.label) {
                self.phase_order.push(idx);
            }
        }
        let mut rng = Rng::new(
            self.seed ^ 0x51D0_57EA ^ (self.phase as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
        );
        shuffle_indices(&mut self.phase_order, &mut rng);
    }

    pub fn next_train(&mut self) -> Option<ContinualExample> {
        if self.exhausted() || self.cursor >= self.phase_order.len() {
            return None;
        }
        let idx = self.phase_order[self.cursor];
        self.cursor += 1;
        Some(shd_to_example(&self.split.train[idx]))
    }

    pub fn drain_phase_train(&mut self) -> Vec<ContinualExample> {
        let mut out = Vec::new();
        while let Some(ex) = self.next_train() {
            out.push(ex);
        }
        out
    }

    pub fn advance_phase(&mut self) -> bool {
        if self.phase + 1 >= self.tasks.len() {
            self.phase = self.tasks.len();
            self.phase_order.clear();
            self.cursor = 0;
            return false;
        }
        self.phase += 1;
        self.rebuild_phase_order();
        true
    }

    pub fn phase(&self) -> usize {
        self.phase
    }

    pub fn n_phases(&self) -> usize {
        self.tasks.len()
    }

    pub fn exhausted(&self) -> bool {
        self.phase >= self.tasks.len()
    }

    pub fn task_classes(&self, phase: usize) -> &[u32] {
        &self.tasks[phase]
    }

    pub fn seen_classes(&self) -> Vec<u32> {
        let limit = (self.phase + 1).min(self.tasks.len());
        self.tasks[..limit]
            .iter()
            .flat_map(|c| c.iter().copied())
            .collect()
    }

    pub fn probe_class(&self, class: u32) -> Vec<ContinualExample> {
        let test_matches: Vec<ContinualExample> = self
            .split
            .test
            .iter()
            .filter(|s| s.label == class)
            .map(shd_to_example)
            .collect();
        if !test_matches.is_empty() {
            return test_matches;
        }
        // Fixture safety: if tiny fixture has a class absent in test, synthesize a deterministic probe.
        self.split
            .train
            .iter()
            .filter(|s| s.label == class)
            .take(2)
            .map(shd_to_example)
            .collect()
    }

    pub fn probe_phase(&self, phase: usize) -> Vec<ContinualExample> {
        self.tasks[phase]
            .iter()
            .flat_map(|&c| self.probe_class(c))
            .collect()
    }

    pub fn n_in(&self) -> usize {
        self.split.n_in
    }

    pub fn t(&self) -> usize {
        self.split.t
    }

    pub fn n_classes(&self) -> usize {
        self.split.n_classes
    }

    pub fn is_fixture(&self) -> bool {
        self.split.fixture
    }

    pub fn dataset_cache_hash(&self) -> &str {
        &self.cache_hash
    }
}

/// Deterministic 5-task visual Split-N-MNIST stream (2 digit classes per task).
#[derive(Clone, Debug)]
pub struct SplitNmnistStream {
    split: NmnistSplit,
    tasks: Vec<Vec<u32>>,
    phase: usize,
    phase_order: Vec<usize>,
    cursor: usize,
    seed: u64,
    cache_hash: String,
}

impl SplitNmnistStream {
    /// Load Split-N-MNIST from `dir` if present, otherwise fall back to the CI fixture.
    pub fn load_or_fixture(dir: Option<&Path>, seed: u64) -> Self {
        let resolved = dir
            .map(Path::to_path_buf)
            .unwrap_or_else(default_nmnist_dir);
        if let Ok(split) = load_nmnist_split(&resolved) {
            let hash = cache_dir_sha256(&resolved).unwrap_or_else(|_| nmnist_split_sha256(&split));
            return Self::from_split_with_hash(split, 5, seed, hash);
        }
        let split = load_nmnist_fixture().expect("in-memory N-MNIST fixture always succeeds");
        let hash = nmnist_split_sha256(&split);
        Self::from_split_with_hash(split, 5, seed, hash)
    }

    /// Build a 5-task Split-N-MNIST stream directly from an [`NmnistSplit`].
    pub fn from_split(split: NmnistSplit, n_tasks: usize, seed: u64) -> Self {
        let hash = nmnist_split_sha256(&split);
        Self::from_split_with_hash(split, n_tasks, seed, hash)
    }

    fn from_split_with_hash(
        split: NmnistSplit,
        n_tasks: usize,
        seed: u64,
        cache_hash: String,
    ) -> Self {
        let tasks = partition_classes(split.n_classes, n_tasks);
        let mut s = Self {
            split,
            tasks,
            phase: 0,
            phase_order: Vec::new(),
            cursor: 0,
            seed,
            cache_hash,
        };
        s.rebuild_phase_order();
        s
    }

    fn rebuild_phase_order(&mut self) {
        self.cursor = 0;
        self.phase_order.clear();
        if self.phase >= self.tasks.len() {
            return;
        }
        let allowed = &self.tasks[self.phase];
        for (idx, sample) in self.split.train.iter().enumerate() {
            if allowed.contains(&sample.label) {
                self.phase_order.push(idx);
            }
        }
        let mut rng = Rng::new(
            self.seed ^ 0x4E4D_57EA ^ (self.phase as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
        );
        shuffle_indices(&mut self.phase_order, &mut rng);
    }

    pub fn next_train(&mut self) -> Option<ContinualExample> {
        if self.exhausted() || self.cursor >= self.phase_order.len() {
            return None;
        }
        let idx = self.phase_order[self.cursor];
        self.cursor += 1;
        Some(nmnist_to_example(&self.split.train[idx]))
    }

    pub fn drain_phase_train(&mut self) -> Vec<ContinualExample> {
        let mut out = Vec::new();
        while let Some(ex) = self.next_train() {
            out.push(ex);
        }
        out
    }

    pub fn advance_phase(&mut self) -> bool {
        if self.phase + 1 >= self.tasks.len() {
            self.phase = self.tasks.len();
            self.phase_order.clear();
            self.cursor = 0;
            return false;
        }
        self.phase += 1;
        self.rebuild_phase_order();
        true
    }

    pub fn phase(&self) -> usize {
        self.phase
    }

    pub fn n_phases(&self) -> usize {
        self.tasks.len()
    }

    pub fn exhausted(&self) -> bool {
        self.phase >= self.tasks.len()
    }

    pub fn task_classes(&self, phase: usize) -> &[u32] {
        &self.tasks[phase]
    }

    pub fn seen_classes(&self) -> Vec<u32> {
        let limit = (self.phase + 1).min(self.tasks.len());
        self.tasks[..limit]
            .iter()
            .flat_map(|c| c.iter().copied())
            .collect()
    }

    pub fn probe_class(&self, class: u32) -> Vec<ContinualExample> {
        let test_matches: Vec<ContinualExample> = self
            .split
            .test
            .iter()
            .filter(|s| s.label == class)
            .map(nmnist_to_example)
            .collect();
        if !test_matches.is_empty() {
            return test_matches;
        }
        self.split
            .train
            .iter()
            .filter(|s| s.label == class)
            .take(2)
            .map(nmnist_to_example)
            .collect()
    }

    pub fn probe_phase(&self, phase: usize) -> Vec<ContinualExample> {
        self.tasks[phase]
            .iter()
            .flat_map(|&c| self.probe_class(c))
            .collect()
    }

    pub fn n_in(&self) -> usize {
        self.split.n_in
    }

    pub fn t(&self) -> usize {
        self.split.t
    }

    pub fn n_classes(&self) -> usize {
        self.split.n_classes
    }

    pub fn is_fixture(&self) -> bool {
        self.split.fixture
    }

    pub fn dataset_cache_hash(&self) -> &str {
        &self.cache_hash
    }
}

/// Unified benchmark registry over synthetic, Split-SHD, and Split-N-MNIST streams.
#[derive(Clone, Debug)]
pub enum NeuromorphicContinualBenchmark {
    Synthetic {
        stream: Box<ClassIncrementalStream>,
        cache_hash: String,
    },
    SplitShd(SplitShdStream),
    SplitNmnist(SplitNmnistStream),
}

impl NeuromorphicContinualBenchmark {
    /// Open a synthetic class-incremental benchmark stream.
    pub fn synthetic(config: ClassIncConfig) -> Self {
        let mut h = Sha256::new();
        h.update(b"BINNSYNTH1");
        h.update(&config.fingerprint().to_le_bytes());
        let cache_hash = h.finalize_hex();
        Self::Synthetic {
            stream: Box::new(ClassIncrementalStream::new(config)),
            cache_hash,
        }
    }

    /// Open a 5-task auditory Split-SHD stream (cache dir or deterministic fixture fallback).
    pub fn split_shd(dir: Option<&Path>, seed: u64) -> Self {
        Self::SplitShd(SplitShdStream::load_or_fixture(dir, seed))
    }

    /// Open a 5-task visual Split-N-MNIST stream (cache dir or deterministic fixture fallback).
    pub fn split_nmnist(dir: Option<&Path>, seed: u64) -> Self {
        Self::SplitNmnist(SplitNmnistStream::load_or_fixture(dir, seed))
    }

    /// Open any registered track via the unified registry.
    pub fn open(
        track: ContinualTrack,
        synthetic_cfg: Option<ClassIncConfig>,
        cache_dir: Option<&Path>,
        seed: u64,
    ) -> Self {
        match track {
            ContinualTrack::Synthetic => {
                Self::synthetic(synthetic_cfg.unwrap_or_else(|| ClassIncConfig::quick(seed)))
            }
            ContinualTrack::SplitShd => Self::split_shd(cache_dir, seed),
            ContinualTrack::SplitNmnist => Self::split_nmnist(cache_dir, seed),
        }
    }

    pub fn track(&self) -> ContinualTrack {
        match self {
            Self::Synthetic { .. } => ContinualTrack::Synthetic,
            Self::SplitShd(_) => ContinualTrack::SplitShd,
            Self::SplitNmnist(_) => ContinualTrack::SplitNmnist,
        }
    }

    pub fn modality(&self) -> ContinualModality {
        self.track().modality()
    }

    pub fn n_in(&self) -> usize {
        match self {
            Self::Synthetic { stream, .. } => stream.config().n_features,
            Self::SplitShd(s) => s.n_in(),
            Self::SplitNmnist(s) => s.n_in(),
        }
    }

    pub fn t(&self) -> usize {
        match self {
            Self::Synthetic { stream, .. } => stream.config().sequence_len,
            Self::SplitShd(s) => s.t(),
            Self::SplitNmnist(s) => s.t(),
        }
    }

    pub fn n_classes(&self) -> usize {
        match self {
            Self::Synthetic { stream, .. } => stream.config().n_classes,
            Self::SplitShd(s) => s.n_classes(),
            Self::SplitNmnist(s) => s.n_classes(),
        }
    }

    pub fn n_phases(&self) -> usize {
        match self {
            Self::Synthetic { stream, .. } => stream.config().n_classes,
            Self::SplitShd(s) => s.n_phases(),
            Self::SplitNmnist(s) => s.n_phases(),
        }
    }

    pub fn phase(&self) -> usize {
        match self {
            Self::Synthetic { stream, .. } => stream.phase(),
            Self::SplitShd(s) => s.phase(),
            Self::SplitNmnist(s) => s.phase(),
        }
    }

    pub fn exhausted(&self) -> bool {
        match self {
            Self::Synthetic { stream, .. } => stream.exhausted(),
            Self::SplitShd(s) => s.exhausted(),
            Self::SplitNmnist(s) => s.exhausted(),
        }
    }

    pub fn is_fixture(&self) -> bool {
        match self {
            Self::Synthetic { .. } => true,
            Self::SplitShd(s) => s.is_fixture(),
            Self::SplitNmnist(s) => s.is_fixture(),
        }
    }

    pub fn dataset_cache_hash(&self) -> &str {
        match self {
            Self::Synthetic { cache_hash, .. } => cache_hash,
            Self::SplitShd(s) => s.dataset_cache_hash(),
            Self::SplitNmnist(s) => s.dataset_cache_hash(),
        }
    }

    /// Next task-free training example in the current phase.
    pub fn next_train(&mut self) -> Option<ContinualExample> {
        match self {
            Self::Synthetic { stream, .. } => stream.next_train().map(|ex| {
                let t = ex.sequence.len();
                let n_in = ex.sequence.first().map(|s| s.values.len()).unwrap_or(0);
                let mut frames = Vec::with_capacity(t * n_in);
                for s in &ex.sequence {
                    frames.extend_from_slice(&s.values);
                }
                ContinualExample {
                    frames,
                    t,
                    n_in,
                    label: ex.label,
                }
            }),
            Self::SplitShd(s) => s.next_train(),
            Self::SplitNmnist(s) => s.next_train(),
        }
    }

    /// Drain all remaining training examples for the current phase.
    pub fn drain_phase_train(&mut self) -> Vec<ContinualExample> {
        let mut out = Vec::new();
        while let Some(ex) = self.next_train() {
            out.push(ex);
        }
        out
    }

    /// Advance to the next task/phase.
    pub fn advance_phase(&mut self) -> bool {
        match self {
            Self::Synthetic { stream, .. } => stream.advance_phase(),
            Self::SplitShd(s) => s.advance_phase(),
            Self::SplitNmnist(s) => s.advance_phase(),
        }
    }

    /// Harness-private held-out probe examples for class `class`.
    pub fn probe_class(&self, class: u32) -> Vec<ContinualExample> {
        match self {
            Self::Synthetic { stream, .. } => stream
                .probe_class(class)
                .into_iter()
                .map(|ex| {
                    let t = ex.sequence.len();
                    let n_in = ex.sequence.first().map(|s| s.values.len()).unwrap_or(0);
                    let mut frames = Vec::with_capacity(t * n_in);
                    for s in &ex.sequence {
                        frames.extend_from_slice(&s.values);
                    }
                    ContinualExample {
                        frames,
                        t,
                        n_in,
                        label: ex.label,
                    }
                })
                .collect(),
            Self::SplitShd(s) => s.probe_class(class),
            Self::SplitNmnist(s) => s.probe_class(class),
        }
    }

    /// Harness-private held-out probe examples for task/phase `phase`.
    pub fn probe_phase(&self, phase: usize) -> Vec<ContinualExample> {
        match self {
            Self::Synthetic { .. } => self.probe_class(phase as u32),
            Self::SplitShd(s) => s.probe_phase(phase),
            Self::SplitNmnist(s) => s.probe_phase(phase),
        }
    }
}

fn shd_to_example(s: &ShdSample) -> ContinualExample {
    ContinualExample {
        frames: s.frames.clone(),
        t: s.t,
        n_in: s.n_in,
        label: s.label,
    }
}

fn nmnist_to_example(s: &NmnistSample) -> ContinualExample {
    ContinualExample {
        frames: s.frames.clone(),
        t: s.t,
        n_in: s.n_in,
        label: s.label,
    }
}

fn shd_split_sha256(split: &ShdSplit) -> String {
    let mut h = Sha256::new();
    h.update(b"BINNSHD1");
    h.update(&(split.n_in as u64).to_le_bytes());
    h.update(&(split.t as u64).to_le_bytes());
    h.update(&(split.n_classes as u64).to_le_bytes());
    h.update(&[u8::from(split.fixture)]);
    h.update(&(split.train.len() as u64).to_le_bytes());
    for s in &split.train {
        h.update(&s.label.to_le_bytes());
        for &v in &s.frames {
            h.update(&v.to_le_bytes());
        }
    }
    h.update(&(split.test.len() as u64).to_le_bytes());
    for s in &split.test {
        h.update(&s.label.to_le_bytes());
        for &v in &s.frames {
            h.update(&v.to_le_bytes());
        }
    }
    h.finalize_hex()
}

fn partition_classes(n_classes: usize, n_tasks: usize) -> Vec<Vec<u32>> {
    assert!(n_classes >= 2 && n_tasks >= 1);
    let tasks = n_tasks.min(n_classes);
    let base = n_classes / tasks;
    let rem = n_classes % tasks;
    let mut out = Vec::with_capacity(tasks);
    let mut c = 0usize;
    for t in 0..tasks {
        let count = base + usize::from(t < rem);
        let mut group = Vec::with_capacity(count);
        for _ in 0..count {
            group.push(c as u32);
            c += 1;
        }
        out.push(group);
    }
    out
}

fn shuffle_indices(indices: &mut [usize], rng: &mut Rng) {
    if indices.len() <= 1 {
        return;
    }
    for i in (1..indices.len()).rev() {
        let j = rng.gen_index(i + 1);
        indices.swap(i, j);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_shd_stream_fixture_has_five_tasks_and_is_deterministic() {
        let mut a = SplitShdStream::load_or_fixture(None, 77);
        let mut b = SplitShdStream::load_or_fixture(None, 77);
        assert_eq!(a.n_phases(), 5);
        assert_eq!(a.dataset_cache_hash(), b.dataset_cache_hash());
        assert_eq!(a.dataset_cache_hash().len(), 64);

        let mut seen_phases = 0usize;
        while !a.exhausted() {
            let phase = a.phase();
            let ba = a.drain_phase_train();
            let bb = b.drain_phase_train();
            assert_eq!(ba, bb);
            let allowed = a.task_classes(phase);
            assert!(ba.iter().all(|ex| allowed.contains(&ex.label)));
            seen_phases += 1;
            if !a.advance_phase() {
                break;
            }
            b.advance_phase();
        }
        assert_eq!(seen_phases, 5);
    }

    #[test]
    fn split_nmnist_stream_fixture_has_five_tasks_of_two_classes() {
        let mut stream = SplitNmnistStream::load_or_fixture(None, 123);
        assert_eq!(stream.n_phases(), 5);
        assert_eq!(stream.n_classes(), 10);
        for p in 0..5 {
            assert_eq!(
                stream.task_classes(p),
                &[(p * 2) as u32, (p * 2 + 1) as u32]
            );
        }
        let mut total_examples = 0usize;
        while !stream.exhausted() {
            let phase = stream.phase();
            let batch = stream.drain_phase_train();
            assert!(!batch.is_empty());
            let allowed = stream.task_classes(phase);
            assert!(batch.iter().all(|ex| allowed.contains(&ex.label)));
            total_examples += batch.len();
            assert!(!stream.probe_phase(phase).is_empty());
            if !stream.advance_phase() {
                break;
            }
        }
        assert!(total_examples > 0);
    }

    #[test]
    fn registry_unifies_all_three_tracks() {
        for track in [
            ContinualTrack::Synthetic,
            ContinualTrack::SplitShd,
            ContinualTrack::SplitNmnist,
        ] {
            let mut bm = NeuromorphicContinualBenchmark::open(track, None, None, 9);
            assert_eq!(bm.track(), track);
            assert_eq!(bm.dataset_cache_hash().len(), 64);
            let batch = bm.drain_phase_train();
            assert!(!batch.is_empty());
            assert_eq!(batch[0].frames.len(), bm.t() * bm.n_in());
            assert!(!bm.probe_phase(0).is_empty());
        }
    }
}
