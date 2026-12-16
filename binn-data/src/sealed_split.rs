//! Type-enforced single-use evaluation splits and validation-tuning certificates.
//!
//! # Why this module exists
//!
//! Hyperparameter sweeps evaluated directly on a test split introduce optimistic
//! selection bias (e.g., the 2.02-point SHD bias documented in
//! `binn-lab/src/paper_figures.rs`). This module prevents that bug at compile
//! time:
//!
//! 1. [`SealedEvaluationSplit<T>`] exposes [`train()`](SealedEvaluationSplit::train)
//!    and [`val()`](SealedEvaluationSplit::val), while keeping `test` private.
//! 2. [`SealedEvaluationSplit::evaluate_once`] consumes `self` by value and
//!    requires a [`TuningCertificate`] whose `split_id` matches the split.
//! 3. [`TuningCertificate`] has private fields and no public constructor:
//!    [`ValidationTuner::select`] is the sole producer, guaranteeing that at
//!    least one candidate was scored on `split.val()` with deterministic
//!    ChaCha12 seeds before the test split can ever be accessed.
//!
//! # Compile-time enforcement examples
//!
//! Evaluating a sealed split twice is rejected by Rust's borrow checker because
//! `evaluate_once` consumes `self` by value:
//!
//! ```compile_fail
//! use binn_data::{SealedEvaluationSplit, ValidationTuner};
//!
//! let split = SealedEvaluationSplit::new(vec![1u32, 2], vec![3u32], vec![4u32], 7);
//! let tuner = ValidationTuner::new(11);
//! let (_best, cert) = tuner.select(&split, &[0.1f32, 0.2], |lr| format!("lr={lr}"), |_tr, _va, &lr, _seed| lr);
//! let _first = split.evaluate_once(&cert, |test| test.len());
//! let _second = split.evaluate_once(&cert, |test| test.len());
//! ```
//!
//! Constructing a [`TuningCertificate`] outside [`ValidationTuner::select`] is
//! rejected at compile time:
//!
//! ```compile_fail
//! use binn_data::TuningCertificate;
//!
//! let _forged = TuningCertificate {
//!     split_id: 0,
//!     selected_index: 0,
//!     selected_label: String::new(),
//!     selected_val_score: 1.0,
//!     candidates_scored: 1,
//!     val_len: 1,
//!     seed: 0,
//!     ledger: Vec::new(),
//!     _sealed: (),
//! };
//! ```
//!
//! Reading the private `test` field directly is rejected at compile time:
//!
//! ```compile_fail
//! use binn_data::SealedEvaluationSplit;
//!
//! let split = SealedEvaluationSplit::new(vec![1u32], vec![2u32], vec![3u32], 9);
//! let _leaked = &split.test;
//! ```

use binn_core::Rng;

/// One validation candidate recorded during [`ValidationTuner::select`].
#[derive(Clone, Debug, PartialEq)]
pub struct TuningTrialRecord {
    pub candidate_index: usize,
    pub label: String,
    pub val_score: f32,
    pub candidate_seed: u64,
}

/// Proof that hyperparameters were selected on `split.val()` via [`ValidationTuner::select`].
///
/// Fields are private and there is no public constructor, so only
/// [`ValidationTuner::select`] can mint a certificate.
#[derive(Clone, Debug, PartialEq)]
pub struct TuningCertificate {
    split_id: u64,
    selected_index: usize,
    selected_label: String,
    selected_val_score: f32,
    candidates_scored: usize,
    val_len: usize,
    seed: u64,
    ledger: Vec<TuningTrialRecord>,
    _sealed: (),
}

impl TuningCertificate {
    /// Deterministic split identifier this certificate is bound to.
    #[inline]
    pub fn split_id(&self) -> u64 {
        self.split_id
    }

    /// Index of the winning candidate in the candidate slice.
    #[inline]
    pub fn selected_index(&self) -> usize {
        self.selected_index
    }

    /// Human-readable label of the winning candidate.
    #[inline]
    pub fn selected_label(&self) -> &str {
        &self.selected_label
    }

    /// Validation score achieved by the winning candidate.
    #[inline]
    pub fn selected_val_score(&self) -> f32 {
        self.selected_val_score
    }

    /// Number of candidates scored on `split.val()`. Always `>= 1`.
    #[inline]
    pub fn candidates_scored(&self) -> usize {
        self.candidates_scored
    }

    /// Number of validation examples that were scored.
    #[inline]
    pub fn val_len(&self) -> usize {
        self.val_len
    }

    /// Deterministic ChaCha12 master seed used by the tuner.
    #[inline]
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Complete validation tuning ledger for all evaluated candidates.
    #[inline]
    pub fn ledger(&self) -> &[TuningTrialRecord] {
        &self.ledger
    }

    /// Render the validation tuning ledger as a Markdown table.
    pub fn render_markdown_ledger(&self) -> String {
        let mut out = String::from(
            "| Candidate | Val score | Seed | Selected |\n\
             |---|---:|---:|---|\n",
        );
        for rec in &self.ledger {
            let mark = if rec.candidate_index == self.selected_index {
                "yes"
            } else {
                ""
            };
            out.push_str(&format!(
                "| `{}` | {:.4} | `0x{:016x}` | {} |\n",
                rec.label, rec.val_score, rec.candidate_seed, mark
            ));
        }
        out
    }
}

/// Train/validation/test split whose test partition is sealed against repeated
/// or untuned access.
#[derive(Debug, PartialEq)]
pub struct SealedEvaluationSplit<T> {
    train: Vec<T>,
    val: Vec<T>,
    test: Vec<T>,
    split_id: u64,
    seed: u64,
}

impl<T> SealedEvaluationSplit<T> {
    /// Construct a sealed split from disjoint train, validation, and test sets.
    ///
    /// # Panics
    ///
    /// Panics if any of `train`, `val`, or `test` is empty.
    pub fn new(train: Vec<T>, val: Vec<T>, test: Vec<T>, seed: u64) -> Self {
        assert!(
            !train.is_empty(),
            "SealedEvaluationSplit requires non-empty train"
        );
        assert!(
            !val.is_empty(),
            "SealedEvaluationSplit requires non-empty val"
        );
        assert!(
            !test.is_empty(),
            "SealedEvaluationSplit requires non-empty test"
        );
        let split_id = compute_split_id(seed, train.len(), val.len(), test.len());
        Self {
            train,
            val,
            test,
            split_id,
            seed,
        }
    }

    /// Training partition (freely readable during training and validation tuning).
    #[inline]
    pub fn train(&self) -> &[T] {
        &self.train
    }

    /// Validation partition (freely readable during hyperparameter selection).
    #[inline]
    pub fn val(&self) -> &[T] {
        &self.val
    }

    /// Number of held-out test examples (metadata only; never reveals test data).
    #[inline]
    pub fn test_len(&self) -> usize {
        self.test.len()
    }

    /// Seed used to construct this split.
    #[inline]
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Deterministic identifier binding a [`TuningCertificate`] to this split.
    #[inline]
    pub fn split_id(&self) -> u64 {
        self.split_id
    }

    /// Transform all three partitions with `f` while preserving the seal and `split_id`.
    pub fn map<U>(self, mut f: impl FnMut(T) -> U) -> SealedEvaluationSplit<U> {
        let train = self.train.into_iter().map(&mut f).collect();
        let val = self.val.into_iter().map(&mut f).collect();
        let test = self.test.into_iter().map(f).collect();
        SealedEvaluationSplit {
            train,
            val,
            test,
            split_id: self.split_id,
            seed: self.seed,
        }
    }

    /// Consume the split and evaluate `eval_fn` exactly once on the private test partition.
    ///
    /// # Panics
    ///
    /// Panics if `cert` was not minted for this split or scored zero candidates.
    pub fn evaluate_once<R>(self, cert: &TuningCertificate, eval_fn: impl FnOnce(&[T]) -> R) -> R {
        assert_eq!(
            cert.split_id, self.split_id,
            "TuningCertificate split_id (0x{:016x}) does not match SealedEvaluationSplit (0x{:016x})",
            cert.split_id, self.split_id
        );
        assert!(
            cert.candidates_scored >= 1,
            "TuningCertificate must record at least one scored validation candidate"
        );
        assert_eq!(
            cert.val_len,
            self.val.len(),
            "TuningCertificate val_len ({}) does not match split val length ({})",
            cert.val_len,
            self.val.len()
        );
        eval_fn(&self.test)
    }
}

/// Sole producer of [`TuningCertificate`].
///
/// Evaluates hyperparameter candidates on `split.val()` with deterministic
/// ChaCha12 per-candidate seeds and selects the highest-scoring candidate
/// (deterministic lowest-index tie-break).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ValidationTuner {
    master_seed: u64,
}

impl ValidationTuner {
    /// Create a deterministic validation tuner seeded with `master_seed`.
    pub const fn new(master_seed: u64) -> Self {
        Self { master_seed }
    }

    /// Score every candidate on `(split.train(), split.val())` and mint a
    /// [`TuningCertificate`] bound to `split`.
    ///
    /// # Panics
    ///
    /// Panics if `candidates` is empty or `split.val()` is empty.
    pub fn select<T, H, F>(
        &self,
        split: &SealedEvaluationSplit<T>,
        candidates: &[H],
        label_fn: impl Fn(&H) -> String,
        mut score_on_val: F,
    ) -> (H, TuningCertificate)
    where
        H: Clone,
        F: FnMut(&[T], &[T], &H, u64) -> f32,
    {
        assert!(
            !candidates.is_empty(),
            "ValidationTuner::select requires at least one candidate"
        );
        assert!(
            !split.val().is_empty(),
            "ValidationTuner::select requires a non-empty validation split"
        );

        // ChaCha12 deterministic seed stream (GC3).
        let mut rng = Rng::new(self.master_seed ^ split.split_id() ^ 0x70A1_7E57_C0DE_0001);
        let mut ledger = Vec::with_capacity(candidates.len());
        let mut best_index = 0usize;
        let mut best_score = f32::NEG_INFINITY;
        let mut found_finite = false;

        for (index, candidate) in candidates.iter().enumerate() {
            let candidate_seed = rng.next_u64();
            let val_score = score_on_val(split.train(), split.val(), candidate, candidate_seed);
            let label = label_fn(candidate);
            if val_score.is_finite() && (!found_finite || val_score > best_score) {
                found_finite = true;
                best_score = val_score;
                best_index = index;
            }
            ledger.push(TuningTrialRecord {
                candidate_index: index,
                label,
                val_score,
                candidate_seed,
            });
        }

        let selected = &ledger[best_index];
        let cert = TuningCertificate {
            split_id: split.split_id(),
            selected_index: best_index,
            selected_label: selected.label.clone(),
            selected_val_score: selected.val_score,
            candidates_scored: ledger.len(),
            val_len: split.val().len(),
            seed: self.master_seed,
            ledger,
            _sealed: (),
        };
        (candidates[best_index].clone(), cert)
    }
}

/// Partition a training vector by speaker IDs into a [`SealedEvaluationSplit`]
/// paired with a held-out test set.
///
/// Mirrors the speaker-disjoint validation discipline of `shd_instrument.rs`:
/// every example whose speaker appears in `val_speakers` is placed in `val`,
/// and all remaining examples remain in `train`.
pub fn partition_sealed_by_speaker<T>(
    train_all: Vec<T>,
    speakers: &[u16],
    val_speakers: &[u16],
    test: Vec<T>,
    seed: u64,
) -> Result<SealedEvaluationSplit<T>, String> {
    if train_all.len() > speakers.len() {
        return Err(format!(
            "loaded {} training samples against {} speaker labels",
            train_all.len(),
            speakers.len()
        ));
    }
    if val_speakers.is_empty() {
        return Err("val_speakers must be non-empty to build a SealedEvaluationSplit".into());
    }
    if test.is_empty() {
        return Err("test split must be non-empty to build a SealedEvaluationSplit".into());
    }

    let mut train = Vec::with_capacity(train_all.len());
    let mut val = Vec::new();
    for (idx, sample) in train_all.into_iter().enumerate() {
        let spk = speakers[idx];
        if val_speakers.contains(&spk) {
            val.push(sample);
        } else {
            train.push(sample);
        }
    }
    if train.is_empty() {
        return Err("speaker partition left an empty training split".into());
    }
    if val.is_empty() {
        return Err(format!(
            "val_speakers {val_speakers:?} matched zero samples in training split"
        ));
    }
    Ok(SealedEvaluationSplit::new(train, val, test, seed))
}

fn compute_split_id(seed: u64, n_train: usize, n_val: usize, n_test: usize) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for word in [
        0x5EA1_ED57_1700_0001u64,
        seed,
        n_train as u64,
        n_val as u64,
        n_test as u64,
    ] {
        hash ^= word;
        hash = hash.wrapping_mul(0x100_0000_01b3);
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tuner_selects_best_candidate_deterministically_and_unlocks_evaluate_once() {
        let split_a = SealedEvaluationSplit::new(vec![1, 2, 3], vec![10, 20], vec![100, 200], 42);
        let split_b = SealedEvaluationSplit::new(vec![1, 2, 3], vec![10, 20], vec![100, 200], 42);
        let tuner = ValidationTuner::new(0xBEEF);
        let grid = [0.01f32, 0.05, 0.10, 0.25];

        let (best_a, cert_a) = tuner.select(
            &split_a,
            &grid,
            |lr| format!("lr={lr}"),
            |_tr, val, &lr, _seed| {
                // Peak at 0.10.
                1.0 - (lr - 0.10).abs() + (val.len() as f32 * 0.0)
            },
        );
        let (best_b, cert_b) = tuner.select(
            &split_b,
            &grid,
            |lr| format!("lr={lr}"),
            |_tr, val, &lr, _seed| 1.0 - (lr - 0.10).abs() + (val.len() as f32 * 0.0),
        );

        assert_eq!(best_a, 0.10);
        assert_eq!(best_a, best_b);
        assert_eq!(cert_a, cert_b);
        assert_eq!(cert_a.candidates_scored(), 4);
        assert_eq!(cert_a.selected_index(), 2);
        assert_eq!(cert_a.ledger().len(), 4);

        let sum_a = split_a.evaluate_once(&cert_a, |test| test.iter().sum::<i32>());
        let sum_b = split_b.evaluate_once(&cert_b, |test| test.iter().sum::<i32>());
        assert_eq!(sum_a, 300);
        assert_eq!(sum_b, 300);
    }

    #[test]
    #[should_panic(expected = "does not match SealedEvaluationSplit")]
    fn mismatched_certificate_split_id_is_rejected() {
        let split_a = SealedEvaluationSplit::new(vec![1], vec![2], vec![3], 100);
        let split_b = SealedEvaluationSplit::new(vec![1], vec![2], vec![3], 200);
        let tuner = ValidationTuner::new(1);
        let (_best, cert_a) = tuner.select(&split_a, &[1u32], |x| format!("{x}"), |_, _, _, _| 0.5);
        let _ = split_b.evaluate_once(&cert_a, |test| test.len());
    }

    #[test]
    #[should_panic(expected = "at least one candidate")]
    fn empty_candidates_is_rejected() {
        let split = SealedEvaluationSplit::new(vec![1], vec![2], vec![3], 100);
        let tuner = ValidationTuner::new(1);
        let empty: [f32; 0] = [];
        let _ = tuner.select(&split, &empty, |x| format!("{x}"), |_, _, _, _| 0.5);
    }

    #[test]
    fn speaker_partition_builds_disjoint_sealed_split() {
        let samples = vec![10, 20, 30, 40, 50];
        let speakers = [0u16, 1, 6, 7, 2];
        let test = vec![99, 100];
        let split = partition_sealed_by_speaker(samples, &speakers, &[6, 7], test, 55).unwrap();
        assert_eq!(split.train(), &[10, 20, 50]);
        assert_eq!(split.val(), &[30, 40]);
        assert_eq!(split.test_len(), 2);
        let tuner = ValidationTuner::new(77);
        let (_best, cert) =
            tuner.select(&split, &[0.1f32], |lr| format!("lr={lr}"), |_, _, _, _| 0.8);
        let test_vals = split.evaluate_once(&cert, |t| t.to_vec());
        assert_eq!(test_vals, vec![99, 100]);
    }
}
