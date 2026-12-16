//! Shortcut-resistant four-class temporal-order task.
//!
//! Each balanced group contains all four labels and shares the exact same
//! per-channel event counts. Labels change only the order of two motifs and
//! whether their lag is short or long. Consequently a classifier that sees
//! only channel totals receives byte-identical features for all four members
//! of every group.

use binn_core::Rng;

/// Fixed task input width.
pub const TEMPORAL_ORDER_N_IN: usize = 32;
/// Fixed number of timesteps.
pub const TEMPORAL_ORDER_T: usize = 32;
/// Fixed number of classes.
pub const TEMPORAL_ORDER_N_CLASSES: usize = 4;
/// Chance accuracy.
pub const TEMPORAL_ORDER_CHANCE: f32 = 0.25;
/// Number of fixed-total marker events added to rate-accessible examples.
pub const RATE_ACCESSIBLE_MARKER_EVENTS: usize = 16;

const MOTIF_A: [usize; 4] = [0, 1, 2, 3];
const MOTIF_B: [usize; 4] = [4, 5, 6, 7];

/// Whether class identity is available from per-channel event counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RateAccessibility {
    /// Add a fixed-total, class-specific channel-count marker.
    Accessible,
    /// Preserve the v144 byte-identical channel-count construction.
    Immune,
}

/// One dense temporal spike-count example.
#[derive(Clone, Debug, PartialEq)]
pub struct TemporalOrderExample {
    /// Row-major `[T × N_IN]` frames.
    pub frames: Vec<f32>,
    pub label: u32,
}

impl TemporalOrderExample {
    /// Per-channel rates. These are deliberately label-insufficient.
    pub fn rate_features(&self) -> [f32; TEMPORAL_ORDER_N_IN] {
        let mut out = [0.0f32; TEMPORAL_ORDER_N_IN];
        let (frames, _remainder) = self.frames.as_chunks::<TEMPORAL_ORDER_N_IN>();
        for frame in frames {
            for (dst, &value) in out.iter_mut().zip(frame) {
                *dst += value / TEMPORAL_ORDER_T as f32;
            }
        }
        out
    }
}

/// Frozen difficulty candidate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TemporalDifficulty {
    pub jitter_radius: usize,
    pub distractor_events: usize,
}

impl TemporalDifficulty {
    pub const fn new(jitter_radius: usize, distractor_events: usize) -> Self {
        Self {
            jitter_radius,
            distractor_events,
        }
    }
}

/// The only calibration candidates allowed by protocol.
pub const TEMPORAL_DIFFICULTIES: [TemporalDifficulty; 4] = [
    TemporalDifficulty::new(0, 4),
    TemporalDifficulty::new(1, 8),
    TemporalDifficulty::new(2, 12),
    TemporalDifficulty::new(3, 16),
];

/// A deterministic split generated from one seed family.
#[derive(Clone, Debug, PartialEq)]
pub struct TemporalOrderSplit {
    pub train: Vec<TemporalOrderExample>,
    pub test: Vec<TemporalOrderExample>,
    pub difficulty: TemporalDifficulty,
    pub seed: u64,
}

impl TemporalOrderSplit {
    /// Generate balanced train/test splits. Sizes must be multiples of four so
    /// each quartet supplies one example of every class.
    pub fn generate(
        n_train: usize,
        n_test: usize,
        difficulty: TemporalDifficulty,
        seed: u64,
    ) -> Result<Self, String> {
        validate_size(n_train)?;
        validate_size(n_test)?;
        if difficulty.jitter_radius > 3 {
            return Err("temporal-order jitter radius must be <= 3".into());
        }
        if difficulty.distractor_events > 16 {
            return Err("temporal-order distractors must be <= 16".into());
        }
        Ok(Self {
            train: generate_examples(n_train, difficulty, seed ^ 0x7A11_0000_0000_0001),
            test: generate_examples(n_test, difficulty, seed ^ 0x7E57_0000_0000_0001),
            difficulty,
            seed,
        })
    }

    /// Generate one side of the paired shortcut-accessibility contrast.
    ///
    /// Both variants begin from the exact v144 task. The accessible variant
    /// adds the same total number of events to every example, on the channel
    /// indexed by its class. Event times are identical across classes, so the
    /// intended intervention is the per-channel count vector.
    pub fn generate_with_rate_accessibility(
        n_train: usize,
        n_test: usize,
        difficulty: TemporalDifficulty,
        seed: u64,
        accessibility: RateAccessibility,
    ) -> Result<Self, String> {
        let mut split = Self::generate(n_train, n_test, difficulty, seed)?;
        if accessibility == RateAccessibility::Accessible {
            for example in split.train.iter_mut().chain(&mut split.test) {
                add_rate_marker(example);
            }
        }
        Ok(split)
    }

    /// Stable FNV-1a fingerprint of public config plus all examples.
    pub fn fingerprint(&self) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        mix(&mut hash, self.seed);
        mix(&mut hash, self.difficulty.jitter_radius as u64);
        mix(&mut hash, self.difficulty.distractor_events as u64);
        for ex in self.train.iter().chain(&self.test) {
            mix(&mut hash, ex.label as u64);
            for &value in &ex.frames {
                mix(&mut hash, value.to_bits() as u64);
            }
        }
        hash
    }
}

/// Deterministic train / validation / test split with disjoint ChaCha12 seed streams.
///
/// Legacy [`TemporalOrderSplit::generate`] is untouched; `train` and `test` here
/// use the exact same domain seeds as [`TemporalOrderSplit::generate`] while
/// `validation` draws from an independent third seed stream so tuning never
/// reads test data.
#[derive(Clone, Debug, PartialEq)]
pub struct TemporalOrderThreeWaySplit {
    pub train: Vec<TemporalOrderExample>,
    pub validation: Vec<TemporalOrderExample>,
    pub test: Vec<TemporalOrderExample>,
    pub difficulty: TemporalDifficulty,
    pub seed: u64,
}

impl TemporalOrderThreeWaySplit {
    /// Generate balanced train/validation/test splits. All sizes must be
    /// non-zero multiples of four.
    pub fn generate(
        n_train: usize,
        n_val: usize,
        n_test: usize,
        difficulty: TemporalDifficulty,
        seed: u64,
    ) -> Result<Self, String> {
        validate_size(n_train)?;
        validate_size(n_val)?;
        validate_size(n_test)?;
        if difficulty.jitter_radius > 3 {
            return Err("temporal-order jitter radius must be <= 3".into());
        }
        if difficulty.distractor_events > 16 {
            return Err("temporal-order distractors must be <= 16".into());
        }
        Ok(Self {
            train: generate_examples(n_train, difficulty, seed ^ 0x7A11_0000_0000_0001),
            validation: generate_examples(n_val, difficulty, seed ^ 0x5A1D_0000_0000_0001),
            test: generate_examples(n_test, difficulty, seed ^ 0x7E57_0000_0000_0001),
            difficulty,
            seed,
        })
    }

    /// Generate a three-way split with optional rate-accessibility markers.
    pub fn generate_with_rate_accessibility(
        n_train: usize,
        n_val: usize,
        n_test: usize,
        difficulty: TemporalDifficulty,
        seed: u64,
        accessibility: RateAccessibility,
    ) -> Result<Self, String> {
        let mut split = Self::generate(n_train, n_val, n_test, difficulty, seed)?;
        if accessibility == RateAccessibility::Accessible {
            for example in split
                .train
                .iter_mut()
                .chain(&mut split.validation)
                .chain(&mut split.test)
            {
                add_rate_marker(example);
            }
        }
        Ok(split)
    }

    /// Stable FNV-1a fingerprint covering train, validation, and test splits.
    pub fn fingerprint(&self) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        mix(&mut hash, self.seed);
        mix(&mut hash, self.difficulty.jitter_radius as u64);
        mix(&mut hash, self.difficulty.distractor_events as u64);
        for ex in self.train.iter().chain(&self.validation).chain(&self.test) {
            mix(&mut hash, ex.label as u64);
            for &value in &ex.frames {
                mix(&mut hash, value.to_bits() as u64);
            }
        }
        hash
    }
}

/// Return a deterministic time-shuffled copy. The same permutation is applied
/// to every quartet member, preserving paired nuisance structure while
/// destroying absolute motif order.
pub fn time_shuffle(examples: &[TemporalOrderExample], seed: u64) -> Vec<TemporalOrderExample> {
    assert_eq!(examples.len() % TEMPORAL_ORDER_N_CLASSES, 0);
    let mut out = examples.to_vec();
    let mut rng = Rng::new(seed ^ 0x71AE_5A11_0000_0001);
    let (quartets, _remainder) = out.as_chunks_mut::<TEMPORAL_ORDER_N_CLASSES>();
    for quartet in quartets {
        let mut permutation: Vec<usize> = (0..TEMPORAL_ORDER_T).collect();
        for i in (1..permutation.len()).rev() {
            let j = rng.gen_index(i + 1);
            permutation.swap(i, j);
        }
        for ex in quartet {
            let original = ex.frames.clone();
            for (dst_t, &src_t) in permutation.iter().enumerate() {
                let dst = dst_t * TEMPORAL_ORDER_N_IN;
                let src = src_t * TEMPORAL_ORDER_N_IN;
                ex.frames[dst..dst + TEMPORAL_ORDER_N_IN]
                    .copy_from_slice(&original[src..src + TEMPORAL_ORDER_N_IN]);
            }
        }
    }
    out
}

fn validate_size(n: usize) -> Result<(), String> {
    if n == 0 || !n.is_multiple_of(TEMPORAL_ORDER_N_CLASSES) {
        return Err(format!(
            "temporal-order split size must be a positive multiple of {TEMPORAL_ORDER_N_CLASSES}"
        ));
    }
    Ok(())
}

fn generate_examples(
    n: usize,
    difficulty: TemporalDifficulty,
    seed: u64,
) -> Vec<TemporalOrderExample> {
    let mut rng = Rng::new(seed);
    let mut out = Vec::with_capacity(n);
    for _group in 0..n / TEMPORAL_ORDER_N_CLASSES {
        // Nuisance variables are drawn once per quartet, so every label gets
        // identical channel counts and a matched noise realization.
        let common_shift = signed_jitter(&mut rng, difficulty.jitter_radius);
        let motif_a_jitter = signed_jitter(&mut rng, difficulty.jitter_radius);
        let motif_b_jitter = signed_jitter(&mut rng, difficulty.jitter_radius);
        let distractors: Vec<(usize, usize)> = (0..difficulty.distractor_events)
            .map(|_| {
                let time = rng.gen_index(TEMPORAL_ORDER_T);
                let channel = 8 + rng.gen_index(TEMPORAL_ORDER_N_IN - 8);
                (time, channel)
            })
            .collect();

        for label in 0..TEMPORAL_ORDER_N_CLASSES {
            let reverse = label >= 2;
            let lag = if label % 2 == 0 { 6isize } else { 14isize };
            let first = clamp_time(7 + common_shift);
            let second = clamp_time(first as isize + lag);
            let (a_time, b_time) = if reverse {
                (
                    clamp_time(second as isize + motif_a_jitter),
                    clamp_time(first as isize + motif_b_jitter),
                )
            } else {
                (
                    clamp_time(first as isize + motif_a_jitter),
                    clamp_time(second as isize + motif_b_jitter),
                )
            };
            let mut frames = vec![0.0f32; TEMPORAL_ORDER_T * TEMPORAL_ORDER_N_IN];
            add_motif(&mut frames, a_time, &MOTIF_A);
            add_motif(&mut frames, b_time, &MOTIF_B);
            for &(time, channel) in &distractors {
                frames[time * TEMPORAL_ORDER_N_IN + channel] += 1.0;
            }
            out.push(TemporalOrderExample {
                frames,
                label: label as u32,
            });
        }
    }
    out
}

fn add_motif(frames: &mut [f32], center: usize, channels: &[usize]) {
    for (offset, &channel) in channels.iter().enumerate() {
        let time = (center + offset).min(TEMPORAL_ORDER_T - 1);
        frames[time * TEMPORAL_ORDER_N_IN + channel] += 1.0;
    }
}

fn add_rate_marker(example: &mut TemporalOrderExample) {
    let channel = example.label as usize;
    assert!(channel < TEMPORAL_ORDER_N_CLASSES);
    for event in 0..RATE_ACCESSIBLE_MARKER_EVENTS {
        let time = event * TEMPORAL_ORDER_T / RATE_ACCESSIBLE_MARKER_EVENTS;
        example.frames[time * TEMPORAL_ORDER_N_IN + channel] += 1.0;
    }
}

fn signed_jitter(rng: &mut Rng, radius: usize) -> isize {
    if radius == 0 {
        0
    } else {
        rng.gen_index(radius * 2 + 1) as isize - radius as isize
    }
}

fn clamp_time(time: isize) -> usize {
    time.clamp(0, (TEMPORAL_ORDER_T - 4) as isize) as usize
}

fn mix(hash: &mut u64, word: u64) {
    *hash ^= word;
    *hash = hash.wrapping_mul(0x100_0000_01b3);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_quartet_has_byte_identical_rate_features() {
        for difficulty in TEMPORAL_DIFFICULTIES {
            let split = TemporalOrderSplit::generate(40, 20, difficulty, 7).unwrap();
            let (quartets, _remainder) = split.train.as_chunks::<4>();
            for quartet in quartets {
                let expected = quartet[0].rate_features();
                for ex in &quartet[1..] {
                    assert_eq!(ex.rate_features(), expected);
                }
                assert_eq!(
                    quartet.iter().map(|ex| ex.label).collect::<Vec<_>>(),
                    vec![0, 1, 2, 3]
                );
            }
        }
    }

    #[test]
    fn splits_and_shuffle_replay_byte_identically() {
        let difficulty = TEMPORAL_DIFFICULTIES[2];
        let a = TemporalOrderSplit::generate(40, 20, difficulty, 91).unwrap();
        let b = TemporalOrderSplit::generate(40, 20, difficulty, 91).unwrap();
        assert_eq!(a, b);
        assert_eq!(a.fingerprint(), b.fingerprint());
        // Determinism only. This line is satisfied by any implementation that
        // ignores its seed, including one that returns its input unchanged --
        // `find_weak_checks.py` says so and is right. The four tests below are
        // what make it a check: that the operator permutes, that the
        // permutation is a permutation, that it is shared across the quartet,
        // and that it moves with the seed.
        assert_eq!(time_shuffle(&a.test, 12), time_shuffle(&a.test, 12));
    }

    /// One quartet whose every time slice is uniquely identifiable, so a
    /// permutation can be read straight back off the output.
    ///
    /// Channel 0 of example `e` at time `t` holds `e * 1000 + t`, which is
    /// distinct across the whole quartet. Everything else is zero.
    fn labelled_quartet() -> Vec<TemporalOrderExample> {
        (0..TEMPORAL_ORDER_N_CLASSES)
            .map(|e| {
                let mut frames = vec![0.0f32; TEMPORAL_ORDER_T * TEMPORAL_ORDER_N_IN];
                for t in 0..TEMPORAL_ORDER_T {
                    frames[t * TEMPORAL_ORDER_N_IN] = (e * 1000 + t) as f32;
                }
                TemporalOrderExample {
                    frames,
                    label: e as u32,
                }
            })
            .collect()
    }

    /// `[output time -> source time]`, recovered from the marker above.
    fn recovered_permutation(example: &TemporalOrderExample, e: usize) -> Vec<usize> {
        (0..TEMPORAL_ORDER_T)
            .map(|t| example.frames[t * TEMPORAL_ORDER_N_IN] as usize - e * 1000)
            .collect()
    }

    #[test]
    fn time_shuffle_actually_permutes() {
        // The determinism assertion above is satisfied by `|x, _| x.to_vec()`
        // and by any function returning a constant. This is the assertion that
        // is not: the operator exists to destroy absolute motif order, and a
        // shuffle that returns its input destroys nothing.
        let quartet = labelled_quartet();
        let moved = (0..32u64)
            .filter(|&seed| time_shuffle(&quartet, seed) != quartet)
            .count();
        assert_eq!(
            moved, 32,
            "time_shuffle left its input unchanged at some seed"
        );
    }

    #[test]
    fn time_shuffle_is_a_permutation_of_time_slices() {
        // It must MOVE slices, not rewrite them: every source time appears
        // exactly once in the output.
        for seed in 0..8u64 {
            let shuffled = time_shuffle(&labelled_quartet(), seed);
            assert_eq!(shuffled.len(), TEMPORAL_ORDER_N_CLASSES, "nothing to check");
            for (e, example) in shuffled.iter().enumerate() {
                let mut seen = recovered_permutation(example, e);
                seen.sort_unstable();
                assert_eq!(
                    seen,
                    (0..TEMPORAL_ORDER_T).collect::<Vec<_>>(),
                    "seed {seed}, example {e} is not a permutation of its time axis"
                );
            }
        }
    }

    #[test]
    fn one_permutation_is_shared_by_every_quartet_member() {
        // The documented contract, and the reason this operator exists in this
        // form: "the same permutation is applied to every quartet member,
        // preserving paired nuisance structure". A per-example permutation
        // would also pass every other test here and would silently break the
        // pairing that makes the four classes comparable.
        for seed in 0..8u64 {
            let shuffled = time_shuffle(&labelled_quartet(), seed);
            let first = recovered_permutation(&shuffled[0], 0);
            for (e, item) in shuffled
                .iter()
                .enumerate()
                .take(TEMPORAL_ORDER_N_CLASSES)
                .skip(1)
            {
                assert_eq!(
                    recovered_permutation(item, e),
                    first,
                    "seed {seed}: example {e} was permuted differently from example 0"
                );
            }
        }
    }

    #[test]
    fn time_shuffle_depends_on_its_seed() {
        // A shuffle that ignores its seed satisfies the determinism assertion
        // perfectly, and would make every seed of a shuffled arm the same run.
        let quartet = labelled_quartet();
        let baseline = recovered_permutation(&time_shuffle(&quartet, 0)[0], 0);
        let differing = (1..32u64)
            .filter(|&seed| recovered_permutation(&time_shuffle(&quartet, seed)[0], 0) != baseline)
            .count();
        assert!(
            differing >= 30,
            "only {differing} of 31 seeds gave a different permutation"
        );
    }

    #[test]
    fn time_shuffle_leaves_labels_and_per_channel_rates_alone() {
        // Permuting the time axis cannot change a per-channel mean, and the
        // task's whole design rests on rates being label-insufficient. If this
        // ever fails, the shuffled arm has become an easier or a different task
        // rather than the same one with its order destroyed.
        let split = TemporalOrderSplit::generate(40, 20, TEMPORAL_DIFFICULTIES[2], 91).unwrap();
        let shuffled = time_shuffle(&split.test, 5);
        // A `zip` of two empty vectors compares nothing and passes.
        assert_eq!(shuffled.len(), 20, "nothing to check");
        for (before, after) in split.test.iter().zip(&shuffled) {
            assert_eq!(before.label, after.label);
            for (b, a) in before.rate_features().iter().zip(&after.rate_features()) {
                assert!((b - a).abs() < 1e-5, "per-channel rate moved: {b} -> {a}");
            }
        }
    }

    #[test]
    fn labels_are_balanced() {
        let split = TemporalOrderSplit::generate(100, 20, TEMPORAL_DIFFICULTIES[3], 42).unwrap();
        let mut counts = [0usize; 4];
        for ex in split.train {
            counts[ex.label as usize] += 1;
        }
        assert_eq!(counts, [25, 25, 25, 25]);
    }

    #[test]
    fn immune_variant_is_exactly_the_v144_task() {
        let difficulty = TEMPORAL_DIFFICULTIES[0];
        let original = TemporalOrderSplit::generate(40, 20, difficulty, 17).unwrap();
        let immune = TemporalOrderSplit::generate_with_rate_accessibility(
            40,
            20,
            difficulty,
            17,
            RateAccessibility::Immune,
        )
        .unwrap();
        assert_eq!(original, immune);
        assert_eq!(original.fingerprint(), immune.fingerprint());
    }

    #[test]
    fn accessible_variant_changes_only_the_fixed_total_class_marker() {
        let difficulty = TEMPORAL_DIFFICULTIES[0];
        let immune = TemporalOrderSplit::generate_with_rate_accessibility(
            40,
            20,
            difficulty,
            19,
            RateAccessibility::Immune,
        )
        .unwrap();
        let accessible = TemporalOrderSplit::generate_with_rate_accessibility(
            40,
            20,
            difficulty,
            19,
            RateAccessibility::Accessible,
        )
        .unwrap();
        for (base, marked) in immune.train.iter().zip(&accessible.train) {
            assert_eq!(base.label, marked.label);
            let mut recovered = marked.clone();
            for event in 0..RATE_ACCESSIBLE_MARKER_EVENTS {
                let time = event * TEMPORAL_ORDER_T / RATE_ACCESSIBLE_MARKER_EVENTS;
                recovered.frames[time * TEMPORAL_ORDER_N_IN + base.label as usize] -= 1.0;
            }
            assert_eq!(&recovered, base);
            let base_total: f32 = base.frames.iter().sum();
            let marked_total: f32 = marked.frames.iter().sum();
            assert_eq!(
                marked_total - base_total,
                RATE_ACCESSIBLE_MARKER_EVENTS as f32
            );
        }
        let (quartets, _remainder) = accessible.train.as_chunks::<TEMPORAL_ORDER_N_CLASSES>();
        for quartet in quartets {
            let features: Vec<_> = quartet
                .iter()
                .map(TemporalOrderExample::rate_features)
                .collect();
            for left in 0..features.len() {
                for right in left + 1..features.len() {
                    assert_ne!(features[left], features[right]);
                }
            }
        }
    }

    #[test]
    fn three_way_split_preserves_legacy_train_and_test_and_is_deterministic() {
        let difficulty = TEMPORAL_DIFFICULTIES[1];
        let legacy = TemporalOrderSplit::generate(40, 20, difficulty, 42).unwrap();
        let three_a = TemporalOrderThreeWaySplit::generate(40, 16, 20, difficulty, 42).unwrap();
        let three_b = TemporalOrderThreeWaySplit::generate(40, 16, 20, difficulty, 42).unwrap();
        assert_eq!(three_a, three_b);
        assert_eq!(three_a.fingerprint(), three_b.fingerprint());
        assert_eq!(three_a.train, legacy.train);
        assert_eq!(three_a.test, legacy.test);
        assert_eq!(three_a.validation.len(), 16);
        assert_ne!(three_a.validation, three_a.test[..16]);
    }
}
