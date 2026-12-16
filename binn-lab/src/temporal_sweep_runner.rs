//! Split-aware temporal sweep runner with persistent `Adam` state and
//! validation-only model selection.
//!
//! # Invariants enforced structurally
//!
//! 1. **Disjoint three-way splits**: [`TemporalThreeWaySplit`] requires
//!    non-empty `train`, `validation`, and `test` partitions with no shared
//!    examples across partitions.
//! 2. **Persistent `Adam` across checkpoints**: `BpttAdam` creates one
//!    [`CheckpointedBpttTrainer`] per seed and advances it across checkpoints
//!    without resetting moments or step counters.
//! 3. **Validation-only model selection**: [`TemporalSweepCell`] keeps
//!    `test_accs` private. Callers can rank cells only by validation accuracy;
//!    held-out test accuracy and its seed-level 95% confidence interval are
//!    exposed solely through [`SelectedTemporalCell`] returned by
//!    [`select_best_by_validation`].

use std::collections::HashSet;
use std::time::Instant;

use binn_data::{
    RateAccessibility, TemporalDifficulty, TemporalOrderSplit, TEMPORAL_ORDER_N_CLASSES,
    TEMPORAL_ORDER_N_IN, TEMPORAL_ORDER_T,
};
use binn_learn::{
    mean_step_rms, random_feedback, train_bptt_sgd, train_feedback, CheckpointedBpttTrainer,
    DenseTemporalExample, SharedTemporalNet,
};

use crate::{mean, std_error, temporal_order_to_dense_examples};

/// Training arm in a temporal optimizer / budget sweep.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TemporalSweepArm {
    FeedbackSgd,
    BpttSgd,
    BpttAdam,
}

impl TemporalSweepArm {
    pub const fn label(self) -> &'static str {
        match self {
            Self::FeedbackSgd => "feedback-sgd",
            Self::BpttSgd => "bptt-sgd (matched)",
            Self::BpttAdam => "bptt-adam (reference)",
        }
    }

    /// Adam uses its fixed default learning rate and ignores the swept grid.
    pub const fn uses_lr(self) -> bool {
        !matches!(self, Self::BpttAdam)
    }
}

/// Training budget `(n_train, epochs)` for one sweep cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TemporalBudget {
    pub n_train: usize,
    pub epochs: usize,
}

/// Configuration for running one temporal sweep cell across seeds.
#[derive(Clone, Copy, Debug)]
pub struct TemporalSweepCellConfig {
    pub accessibility: RateAccessibility,
    pub arm: TemporalSweepArm,
    pub budget: TemporalBudget,
    pub lr: f32,
    pub n_seeds: usize,
    pub n_val: usize,
    pub n_test: usize,
    pub hidden: usize,
    pub checkpoints: usize,
    pub difficulty: TemporalDifficulty,
    pub master_seed: u64,
}

/// Disjoint three-way split (`train`, `validation`, `test`).
#[derive(Clone, Debug)]
pub struct TemporalThreeWaySplit {
    pub train: Vec<DenseTemporalExample>,
    pub validation: Vec<DenseTemporalExample>,
    pub test: Vec<DenseTemporalExample>,
}

fn example_key(ex: &DenseTemporalExample) -> (u32, usize, usize, Vec<u32>) {
    (
        ex.label,
        ex.timesteps,
        ex.n_in,
        ex.frames.iter().map(|v| v.to_bits()).collect(),
    )
}

impl TemporalThreeWaySplit {
    /// Construct a three-way split after verifying all partitions are non-empty
    /// and pairwise disjoint.
    pub fn new(
        train: Vec<DenseTemporalExample>,
        validation: Vec<DenseTemporalExample>,
        test: Vec<DenseTemporalExample>,
    ) -> Result<Self, String> {
        if train.is_empty() || validation.is_empty() || test.is_empty() {
            return Err("train, validation, and test splits must all be non-empty".into());
        }
        let train_keys: HashSet<_> = train.iter().map(example_key).collect();
        if validation
            .iter()
            .any(|ex| train_keys.contains(&example_key(ex)))
        {
            return Err("validation split overlaps with training split".into());
        }
        if test.iter().any(|ex| train_keys.contains(&example_key(ex))) {
            return Err("test split overlaps with training split".into());
        }
        let val_keys: HashSet<_> = validation.iter().map(example_key).collect();
        if test.iter().any(|ex| val_keys.contains(&example_key(ex))) {
            return Err("test split overlaps with validation split".into());
        }
        Ok(Self {
            train,
            validation,
            test,
        })
    }

    /// Generate a deterministic, disjoint three-way temporal-order split.
    pub fn generate_temporal_order(
        n_train: usize,
        n_val: usize,
        n_test: usize,
        difficulty: TemporalDifficulty,
        seed: u64,
        accessibility: RateAccessibility,
    ) -> Result<Self, String> {
        let train_test = TemporalOrderSplit::generate_with_rate_accessibility(
            n_train,
            n_test,
            difficulty,
            seed,
            accessibility,
        )?;
        let val_split = TemporalOrderSplit::generate_with_rate_accessibility(
            n_val,
            4,
            difficulty,
            seed ^ 0x5A11_DA7E_0000_0001,
            accessibility,
        )?;
        let train = temporal_order_to_dense_examples(&train_test.train);
        let validation = temporal_order_to_dense_examples(&val_split.train);
        let test = temporal_order_to_dense_examples(&train_test.test);
        Self::new(train, validation, test)
    }
}

/// Measured sweep cell.
///
/// Only validation metrics are public; `test_accs` is private so cell selection
/// cannot read held-out test accuracies.
#[derive(Clone, Debug)]
pub struct TemporalSweepCell {
    pub accessibility: RateAccessibility,
    pub arm: TemporalSweepArm,
    pub budget: TemporalBudget,
    pub lr: f32,
    pub val_accs: Vec<f32>,
    pub val_curve: Vec<f32>,
    test_accs: Vec<f32>,
    pub step_rms: f32,
    pub modulator_rms: f32,
    pub wall_secs: f64,
}

impl TemporalSweepCell {
    pub fn mean_val_acc(&self) -> f32 {
        mean(&self.val_accs)
    }

    pub fn val_se(&self) -> f32 {
        std_error(&self.val_accs)
    }
}

/// Validation-selected cell handle — the only view that exposes held-out test
/// accuracy and its seed-level 95% confidence interval.
#[derive(Clone, Copy, Debug)]
pub struct SelectedTemporalCell<'a> {
    cell: &'a TemporalSweepCell,
}

impl<'a> SelectedTemporalCell<'a> {
    pub fn cell(&self) -> &'a TemporalSweepCell {
        self.cell
    }

    pub fn test_accs(&self) -> &'a [f32] {
        &self.cell.test_accs
    }

    pub fn mean_test_acc(&self) -> f32 {
        mean(&self.cell.test_accs)
    }

    pub fn test_se(&self) -> f32 {
        std_error(&self.cell.test_accs)
    }

    /// Two-sided 95% seed-level confidence interval for held-out test accuracy,
    /// using the Student-t critical value for `df = n_seeds - 1`, clamped to
    /// `[0.0, 1.0]`. Returns `(NaN, NaN)` when fewer than 2 seeds were run.
    pub fn test_ci_95(&self) -> (f32, f32) {
        seed_ci_95(&self.cell.test_accs)
    }
}

/// Two-sided 95% Student-t confidence interval over per-seed measurements.
pub fn seed_ci_95(values: &[f32]) -> (f32, f32) {
    let n = values.len();
    if n < 2 {
        return (f32::NAN, f32::NAN);
    }
    let m = mean(values);
    let se = std_error(values);
    let t = t_crit_95(n - 1);
    let half = t * se;
    ((m - half).clamp(0.0, 1.0), (m + half).clamp(0.0, 1.0))
}

/// Two-sided 95% Student-t critical values by degrees of freedom (`df >= 1`).
fn t_crit_95(df: usize) -> f32 {
    match df {
        1 => 12.706,
        2 => 4.303,
        3 => 3.182,
        4 => 2.776,
        5 => 2.571,
        6 => 2.447,
        7 => 2.365,
        8 => 2.306,
        9 => 2.262,
        10 => 2.228,
        11 => 2.201,
        12 => 2.179,
        13..=15 => 2.145,
        16..=20 => 2.093,
        21..=30 => 2.045,
        _ => 1.960,
    }
}

/// Distribute `total_epochs` across `checkpoints` chunks so the sum equals
/// `total_epochs` when `total_epochs >= checkpoints`.
pub fn checkpoint_epoch_schedule(total_epochs: usize, checkpoints: usize) -> Vec<usize> {
    assert!(checkpoints > 0, "checkpoints must be > 0");
    if total_epochs == 0 {
        return Vec::new();
    }
    if total_epochs < checkpoints {
        return vec![1; total_epochs];
    }
    let base = total_epochs / checkpoints;
    let rem = total_epochs % checkpoints;
    (0..checkpoints)
        .map(|i| base + usize::from(i < rem))
        .collect()
}

/// Run one sweep cell across `cfg.n_seeds` seeds using disjoint three-way
/// splits and persistent `Adam` state per seed.
pub fn run_temporal_sweep_cell(cfg: &TemporalSweepCellConfig) -> Result<TemporalSweepCell, String> {
    if cfg.n_seeds == 0 {
        return Err("n_seeds must be >= 1".into());
    }
    if cfg.checkpoints == 0 {
        return Err("checkpoints must be >= 1".into());
    }
    let schedule = checkpoint_epoch_schedule(cfg.budget.epochs, cfg.checkpoints);
    if schedule.is_empty() {
        return Err("epochs must be >= 1".into());
    }

    let t0 = Instant::now();
    let mut val_accs = Vec::with_capacity(cfg.n_seeds);
    let mut test_accs = Vec::with_capacity(cfg.n_seeds);
    let mut val_curve_acc = vec![0.0f32; schedule.len()];
    let mut step_total = 0.0f32;
    let mut mod_total = 0.0f32;

    for s in 0..cfg.n_seeds {
        let seed = cfg.master_seed ^ (s as u64).wrapping_mul(0x1000_009D);
        let split = TemporalThreeWaySplit::generate_temporal_order(
            cfg.budget.n_train,
            cfg.n_val,
            cfg.n_test,
            cfg.difficulty,
            seed,
            cfg.accessibility,
        )?;
        let mut model = SharedTemporalNet::new(
            TEMPORAL_ORDER_N_IN,
            TEMPORAL_ORDER_T,
            TEMPORAL_ORDER_N_CLASSES,
            &[cfg.hidden],
            0.9,
            1.0,
            5.0,
            seed,
        );
        let feedback = random_feedback(&model, seed);
        let mut bptt_adam = matches!(cfg.arm, TemporalSweepArm::BpttAdam)
            .then(|| CheckpointedBpttTrainer::new(&model));

        let mut diagnostics = Vec::new();
        for (c, &chunk_epochs) in schedule.iter().enumerate() {
            let mut d = match cfg.arm {
                TemporalSweepArm::FeedbackSgd => {
                    train_feedback(&mut model, &feedback, &split.train, chunk_epochs, cfg.lr)
                }
                TemporalSweepArm::BpttSgd => {
                    train_bptt_sgd(&mut model, &split.train, chunk_epochs, cfg.lr)
                }
                TemporalSweepArm::BpttAdam => bptt_adam
                    .as_mut()
                    .expect("BpttAdam trainer initialized")
                    .train_epochs(&mut model, &split.train, chunk_epochs),
            };
            diagnostics.append(&mut d);
            val_curve_acc[c] += model.accuracy(&split.validation);
        }

        val_accs.push(model.accuracy(&split.validation));
        test_accs.push(model.accuracy(&split.test));
        step_total += mean_step_rms(&diagnostics);
        mod_total += mean(&model.feedback_modulator_rms(&split.validation, &feedback));
    }

    let n = cfg.n_seeds as f32;
    Ok(TemporalSweepCell {
        accessibility: cfg.accessibility,
        arm: cfg.arm,
        budget: cfg.budget,
        lr: cfg.lr,
        val_accs,
        val_curve: val_curve_acc.into_iter().map(|v| v / n).collect(),
        test_accs,
        step_rms: step_total / n,
        modulator_rms: mod_total / n,
        wall_secs: t0.elapsed().as_secs_f64(),
    })
}

/// Select the best cell among those matching `predicate` strictly by mean
/// validation accuracy, returning a [`SelectedTemporalCell`] that unlocks
/// held-out test metrics for that cell alone.
pub fn select_best_by_validation<'a, F>(
    cells: &'a [TemporalSweepCell],
    predicate: F,
) -> Option<SelectedTemporalCell<'a>>
where
    F: Fn(&TemporalSweepCell) -> bool,
{
    cells
        .iter()
        .filter(|c| predicate(c))
        .max_by(|a, b| {
            a.mean_val_acc()
                .partial_cmp(&b.mean_val_acc())
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .map(|cell| SelectedTemporalCell { cell })
}

#[cfg(test)]
mod tests {
    use super::*;
    use binn_learn::{train_bptt, ADAM_LR};

    #[test]
    fn three_way_split_rejects_overlap_between_partitions() {
        let ex_a = DenseTemporalExample {
            frames: vec![1.0, 0.0, 0.0, 1.0],
            timesteps: 2,
            n_in: 2,
            label: 0,
        };
        let ex_b = DenseTemporalExample {
            frames: vec![0.0, 1.0, 1.0, 0.0],
            timesteps: 2,
            n_in: 2,
            label: 1,
        };
        let ex_c = DenseTemporalExample {
            frames: vec![1.0, 1.0, 0.0, 0.0],
            timesteps: 2,
            n_in: 2,
            label: 2,
        };
        assert!(TemporalThreeWaySplit::new(
            vec![ex_a.clone()],
            vec![ex_a.clone()],
            vec![ex_c.clone()]
        )
        .is_err());
        assert!(TemporalThreeWaySplit::new(
            vec![ex_a.clone()],
            vec![ex_b.clone()],
            vec![ex_a.clone()]
        )
        .is_err());
        assert!(TemporalThreeWaySplit::new(
            vec![ex_a.clone()],
            vec![ex_b.clone()],
            vec![ex_b.clone()]
        )
        .is_err());
        let ok = TemporalThreeWaySplit::new(vec![ex_a], vec![ex_b], vec![ex_c]);
        assert!(ok.is_ok());
    }

    #[test]
    fn validation_only_selection_ignores_higher_test_accuracy() {
        let low_val_high_test = TemporalSweepCell {
            accessibility: RateAccessibility::Accessible,
            arm: TemporalSweepArm::BpttSgd,
            budget: TemporalBudget {
                n_train: 100,
                epochs: 5,
            },
            lr: 0.01,
            val_accs: vec![0.40, 0.42, 0.44],
            val_curve: vec![0.30, 0.42],
            test_accs: vec![0.95, 0.96, 0.97],
            step_rms: 0.01,
            modulator_rms: 0.01,
            wall_secs: 0.1,
        };
        let high_val_modest_test = TemporalSweepCell {
            accessibility: RateAccessibility::Accessible,
            arm: TemporalSweepArm::BpttSgd,
            budget: TemporalBudget {
                n_train: 100,
                epochs: 5,
            },
            lr: 0.02,
            val_accs: vec![0.75, 0.77, 0.79],
            val_curve: vec![0.50, 0.77],
            test_accs: vec![0.70, 0.74, 0.78],
            step_rms: 0.02,
            modulator_rms: 0.02,
            wall_secs: 0.1,
        };
        let cells = [low_val_high_test, high_val_modest_test];
        let selected = select_best_by_validation(&cells, |c| c.arm == TemporalSweepArm::BpttSgd)
            .expect("must select a cell");
        assert_eq!(selected.cell().lr.to_bits(), 0.02f32.to_bits());
        assert!((selected.mean_test_acc() - 0.74).abs() < 1e-6);

        let (lo, hi) = selected.test_ci_95();
        assert!(lo < selected.mean_test_acc() && selected.mean_test_acc() < hi);
        assert!((0.0..=1.0).contains(&lo) && (0.0..=1.0).contains(&hi));
        // For [0.70, 0.74, 0.78], mean=0.74, sd=0.04, se=0.04/sqrt(3)≈0.023094, t(df=2)=4.303
        let expected_half = 4.303 * (0.04 / 3.0f32.sqrt());
        assert!(((hi - lo) / 2.0 - expected_half).abs() < 1e-4);
    }

    #[test]
    fn sweep_runner_keeps_persistent_adam_bit_identical_across_checkpoints() {
        let difficulty = TemporalDifficulty::new(0, 4);
        let seed = 0x7E4A_5147_0000_0001u64;
        let split = TemporalThreeWaySplit::generate_temporal_order(
            16,
            8,
            8,
            difficulty,
            seed,
            RateAccessibility::Accessible,
        )
        .expect("three-way split");
        let mut ref_model = SharedTemporalNet::new(
            TEMPORAL_ORDER_N_IN,
            TEMPORAL_ORDER_T,
            TEMPORAL_ORDER_N_CLASSES,
            &[8],
            0.9,
            1.0,
            5.0,
            seed,
        );
        let _ = train_bptt(&mut ref_model, &split.train, 4);
        let expected_val = ref_model.accuracy(&split.validation);
        let expected_test = ref_model.accuracy(&split.test);

        let cfg = TemporalSweepCellConfig {
            accessibility: RateAccessibility::Accessible,
            arm: TemporalSweepArm::BpttAdam,
            budget: TemporalBudget {
                n_train: 16,
                epochs: 4,
            },
            lr: ADAM_LR,
            n_seeds: 1,
            n_val: 8,
            n_test: 8,
            hidden: 8,
            checkpoints: 4,
            difficulty,
            master_seed: seed,
        };
        let cell = run_temporal_sweep_cell(&cfg).expect("sweep cell");
        assert_eq!(cell.val_curve.len(), 4);
        assert_eq!(cell.mean_val_acc().to_bits(), expected_val.to_bits());
        let cells = [cell];
        let selected = select_best_by_validation(&cells, |_| true).expect("selected cell");
        assert_eq!(selected.mean_test_acc().to_bits(), expected_test.to_bits());
    }
}
