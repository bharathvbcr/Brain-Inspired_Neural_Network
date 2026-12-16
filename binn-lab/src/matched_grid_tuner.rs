//! Shared deterministic matched-grid hyperparameter tuner for local and backprop arms.
//!
//! # Scientific contract
//!
//! Comparing a local learning rule against a backprop ceiling at a single fixed
//! hyperparameter schedule confounds learning-rule capability with schedule fit.
//! This module provides one reusable, deterministic tuner that enforces:
//!
//! 1. **Identical preregistered grid** (`HyperparamGrid`) of learning rates,
//!    weight/trace decays, and epoch budgets across all arms under comparison.
//! 2. **Nested train/val/test partitions** (`NestedSplit`): hyperparameter
//!    selection reads *only* `(inner_train, val)` and has no access to the
//!    held-out `test` split. The winning configuration is evaluated once on
//!    `test`.
//! 3. **Matched compute and capacity contract** (`ArmBudgetContract`): unequal
//!    grid cardinalities, mismatched parameter counts, or mismatched modeled
//!    work/FLOP ceilings between arms fail fast before any verdict is issued.
//! 4. **Mandatory readout auditing and ceiling health**: every arm constructs a
//!    [`ReadoutAudit`] on its held-out test predictions and routes verdicts
//!    through [`CeilingHealth`], [`Verdict`], and [`decide_matched_verdict`].
//! 5. **Honest work disclosure**: [`WorkCounters`] from `binn-data` are always
//!    disclosed as a **software work proxy** alongside measured wall-clock
//!    seconds, peak RSS bytes, and `activity_sparsity` (GC7) — never as
//!    hardware energy.

use std::collections::BTreeMap;
use std::time::Instant;

use binn_core::Rng;
use binn_data::{Metrics, WorkCosts, WorkCounters};

use crate::guards::{
    decide_matched_verdict, CeilingHealth, ReadoutAudit, StimulusProbe, Verdict, Z_95,
};
use crate::runner::{mean_var, peak_rss_bytes, GateG2Verdict};
use crate::runner_match::gap_closed_matched;

/// One point in a preregistered hyperparameter grid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GridPoint {
    /// Learning rate (`eta` for local rules, `lr` for gradient rules).
    pub lr: f32,
    /// Weight or eligibility-trace decay (`lambda`).
    pub decay: f32,
    /// Training epoch budget.
    pub epochs: usize,
}

impl GridPoint {
    /// Canonical human-readable formatting for markdown reports.
    pub fn format_short(&self) -> String {
        format!(
            "lr={:.4}, decay={:.4}, ep={}",
            self.lr, self.decay, self.epochs
        )
    }

    fn mix_into(&self, h: &mut u64) {
        mix_word(h, self.lr.to_bits() as u64);
        mix_word(h, self.decay.to_bits() as u64);
        mix_word(h, self.epochs as u64);
    }
}

/// Preregistered Cartesian hyperparameter grid shared across compared arms.
#[derive(Clone, Debug, PartialEq)]
pub struct HyperparamGrid {
    pub learning_rates: Vec<f32>,
    pub decays: Vec<f32>,
    pub epochs: Vec<usize>,
    /// Fraction of the training pool held out for validation (`0.0 < val_fraction < 1.0`).
    pub val_fraction: f32,
}

impl HyperparamGrid {
    /// Construct and validate a preregistered hyperparameter grid.
    pub fn new(
        learning_rates: Vec<f32>,
        decays: Vec<f32>,
        epochs: Vec<usize>,
        val_fraction: f32,
    ) -> Result<Self, String> {
        let grid = Self {
            learning_rates,
            decays,
            epochs,
            val_fraction,
        };
        grid.validate()?;
        Ok(grid)
    }

    /// Validate that every axis is non-empty and all values are finite/in-range.
    pub fn validate(&self) -> Result<(), String> {
        if self.learning_rates.is_empty() {
            return Err("HyperparamGrid.learning_rates must not be empty".into());
        }
        if self.decays.is_empty() {
            return Err("HyperparamGrid.decays must not be empty".into());
        }
        if self.epochs.is_empty() {
            return Err("HyperparamGrid.epochs must not be empty".into());
        }
        if !self.val_fraction.is_finite() || self.val_fraction <= 0.0 || self.val_fraction >= 1.0 {
            return Err(format!(
                "HyperparamGrid.val_fraction must be in (0, 1), got {}",
                self.val_fraction
            ));
        }
        for &lr in &self.learning_rates {
            if !lr.is_finite() || lr <= 0.0 {
                return Err(format!(
                    "HyperparamGrid learning_rate must be finite and > 0, got {lr}"
                ));
            }
        }
        for &decay in &self.decays {
            if !decay.is_finite() || decay < 0.0 {
                return Err(format!(
                    "HyperparamGrid decay must be finite and >= 0, got {decay}"
                ));
            }
        }
        for &ep in &self.epochs {
            if ep == 0 {
                return Err("HyperparamGrid epochs must be >= 1".into());
            }
        }
        Ok(())
    }

    /// Total number of grid configurations evaluated per seed per arm.
    pub fn cardinality(&self) -> usize {
        self.learning_rates
            .len()
            .saturating_mul(self.decays.len())
            .saturating_mul(self.epochs.len())
    }

    /// Maximum epoch budget in the grid (used for matched work-ceiling checks).
    pub fn max_epochs(&self) -> usize {
        self.epochs.iter().copied().max().unwrap_or(0)
    }

    /// Sum of epochs across all grid configurations (total tuning exposure).
    pub fn total_tuning_epochs(&self) -> usize {
        let lr_decay = self.learning_rates.len().saturating_mul(self.decays.len());
        let ep_sum: usize = self.epochs.iter().sum();
        lr_decay.saturating_mul(ep_sum)
    }

    /// Deterministic Cartesian expansion of the grid in canonical order.
    pub fn points(&self) -> Vec<GridPoint> {
        let mut out = Vec::with_capacity(self.cardinality());
        for &lr in &self.learning_rates {
            for &decay in &self.decays {
                for &epochs in &self.epochs {
                    out.push(GridPoint { lr, decay, epochs });
                }
            }
        }
        out
    }

    /// Mix the grid specification into an FNV-1a config hash.
    pub fn hash_into(&self, h: &mut u64) {
        mix_word(h, 0x6A1D_7000_0000_0001);
        mix_word(h, self.learning_rates.len() as u64);
        for &lr in &self.learning_rates {
            mix_word(h, lr.to_bits() as u64);
        }
        mix_word(h, self.decays.len() as u64);
        for &decay in &self.decays {
            mix_word(h, decay.to_bits() as u64);
        }
        mix_word(h, self.epochs.len() as u64);
        for &ep in &self.epochs {
            mix_word(h, ep as u64);
        }
        mix_word(h, self.val_fraction.to_bits() as u64);
    }

    /// Standalone deterministic fingerprint of this grid.
    pub fn fingerprint(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325_u64;
        self.hash_into(&mut h);
        h
    }

    /// Preregistered scientific grid for C1 matched-architecture suites.
    pub fn c1_matched_default() -> Self {
        Self {
            learning_rates: vec![0.02, 0.05, 0.10],
            decays: vec![0.0, 0.001],
            epochs: vec![40, 80],
            val_fraction: 0.25,
        }
    }

    /// Fast pilot grid for C1 matched-architecture `--quick` runs.
    pub fn c1_matched_quick() -> Self {
        Self {
            learning_rates: vec![0.02, 0.05],
            decays: vec![0.0, 0.001],
            epochs: vec![10, 20],
            val_fraction: 0.25,
        }
    }

    /// Preregistered grid for temporal-order shortcut-accessibility contrast.
    pub fn temporal_order_default() -> Self {
        Self {
            learning_rates: vec![0.001, 0.005, 0.02],
            decays: vec![0.0, 0.0005],
            epochs: vec![20, 40],
            val_fraction: 0.25,
        }
    }

    /// Fast pilot grid for temporal-order contrast `--quick` runs.
    pub fn temporal_order_quick() -> Self {
        Self {
            learning_rates: vec![0.001, 0.005],
            decays: vec![0.0, 0.0005],
            epochs: vec![8, 16],
            val_fraction: 0.25,
        }
    }
}

/// Deterministic nested train / validation / held-out test partition for one seed.
#[derive(Clone, Debug, PartialEq)]
pub struct NestedSplit<T> {
    pub train: Vec<T>,
    pub val: Vec<T>,
    pub test: Vec<T>,
}

/// Partition `train_pool` into stratified deterministic `(train, val)` while
/// keeping `test` untouched.
///
/// The `label_of` callback extracts the integer class label for stratification
/// so every class is represented in both `train` and `val` whenever possible.
/// `test` is cloned verbatim and never inspected during partitioning.
pub fn partition_nested_split<T: Clone, F: Fn(&T) -> u32>(
    train_pool: &[T],
    test: &[T],
    val_fraction: f32,
    seed: u64,
    label_of: F,
) -> Result<NestedSplit<T>, String> {
    if train_pool.len() < 2 {
        return Err(format!(
            "nested split requires at least 2 training examples, got {}",
            train_pool.len()
        ));
    }
    if test.is_empty() {
        return Err("nested split requires a non-empty held-out test set".into());
    }
    if !val_fraction.is_finite() || val_fraction <= 0.0 || val_fraction >= 1.0 {
        return Err(format!(
            "val_fraction must be in (0, 1), got {val_fraction}"
        ));
    }

    let mut by_class: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (idx, item) in train_pool.iter().enumerate() {
        by_class.entry(label_of(item)).or_default().push(idx);
    }

    let mut rng = Rng::new(seed ^ 0x5E57_ED50_1170_0001);
    let mut inner_train_indices = Vec::new();
    let mut val_indices = Vec::new();

    for indices in by_class.values_mut() {
        // Deterministic Fisher-Yates shuffle within each class.
        for i in (1..indices.len()).rev() {
            let j = rng.gen_index(i + 1);
            indices.swap(i, j);
        }
        let n_class = indices.len();
        let n_val = if n_class <= 1 {
            0
        } else {
            ((n_class as f32 * val_fraction).round() as usize).clamp(1, n_class - 1)
        };
        val_indices.extend_from_slice(&indices[..n_val]);
        inner_train_indices.extend_from_slice(&indices[n_val..]);
    }

    if val_indices.is_empty() || inner_train_indices.is_empty() {
        return Err(format!(
            "nested split produced empty partition (train={}, val={})",
            inner_train_indices.len(),
            val_indices.len()
        ));
    }

    // Preserve deterministic canonical ordering of indices.
    inner_train_indices.sort_unstable();
    val_indices.sort_unstable();

    let train = inner_train_indices
        .into_iter()
        .map(|i| train_pool[i].clone())
        .collect();
    let val = val_indices
        .into_iter()
        .map(|i| train_pool[i].clone())
        .collect();

    Ok(NestedSplit {
        train,
        val,
        test: test.to_vec(),
    })
}

/// Matched compute and capacity contract for one arm in a comparison.
#[derive(Clone, Debug, PartialEq)]
pub struct ArmBudgetContract {
    pub arm_name: String,
    pub grid_cardinality: usize,
    pub parameter_count: usize,
    pub modeled_work_ceiling: f64,
}

/// Fail-fast check enforcing identical grid cardinality, matched parameter count,
/// and matched modeled work/FLOP ceiling across all compared arms.
pub fn verify_matched_contracts(contracts: &[ArmBudgetContract]) -> Result<(), String> {
    if contracts.len() < 2 {
        return Err("verify_matched_contracts requires at least 2 arms".into());
    }
    let first = &contracts[0];
    if first.grid_cardinality == 0 {
        return Err(format!(
            "arm `{}` has zero grid cardinality",
            first.arm_name
        ));
    }
    if first.parameter_count == 0 {
        return Err(format!("arm `{}` has zero parameter count", first.arm_name));
    }
    if !first.modeled_work_ceiling.is_finite() || first.modeled_work_ceiling <= 0.0 {
        return Err(format!(
            "arm `{}` has invalid modeled work ceiling {}",
            first.arm_name, first.modeled_work_ceiling
        ));
    }
    for other in &contracts[1..] {
        if other.grid_cardinality != first.grid_cardinality {
            return Err(format!(
                "unequal grid cardinality: `{}` has {} configs vs `{}` with {}",
                first.arm_name, first.grid_cardinality, other.arm_name, other.grid_cardinality
            ));
        }
        if other.parameter_count != first.parameter_count {
            return Err(format!(
                "mismatched parameter count: `{}` has {} params vs `{}` with {}",
                first.arm_name, first.parameter_count, other.arm_name, other.parameter_count
            ));
        }
        let work_diff = (other.modeled_work_ceiling - first.modeled_work_ceiling).abs();
        let tol = 1e-6 * first.modeled_work_ceiling.max(1.0);
        if !other.modeled_work_ceiling.is_finite() || work_diff > tol {
            return Err(format!(
                "mismatched modeled work ceiling: `{}` has {:.2} vs `{}` with {:.2}",
                first.arm_name,
                first.modeled_work_ceiling,
                other.arm_name,
                other.modeled_work_ceiling
            ));
        }
    }
    Ok(())
}

/// Output of evaluating one grid candidate on the validation split.
#[derive(Clone, Debug, PartialEq)]
pub struct CandidateEval {
    pub val_accuracy: f32,
    pub work: WorkCounters,
}

/// Output of evaluating the selected winning configuration once on held-out test.
#[derive(Clone, Debug)]
pub struct TestEval {
    pub test_accuracy: f32,
    pub parameter_fingerprint: u64,
    pub readout_audit: ReadoutAudit,
    pub work: WorkCounters,
    pub activity_sparsity: f32,
}

/// Per-seed result produced by [`MatchedGridTuner::tune_arm`].
#[derive(Clone, Debug)]
pub struct SeedSelectionOutcome {
    pub seed: u64,
    pub selected: GridPoint,
    pub val_accuracy: f32,
    pub test_accuracy: f32,
    pub parameter_fingerprint: u64,
    pub readout_audit: ReadoutAudit,
    pub work: WorkCounters,
    pub wall_secs: f64,
    pub peak_rss_bytes: u64,
    pub activity_sparsity: f32,
}

/// Multi-seed summary for one tuned arm.
#[derive(Clone, Debug)]
pub struct TunedArmSummary {
    pub arm_name: String,
    pub parameter_count: usize,
    pub grid_cardinality: usize,
    pub modeled_work_ceiling: f64,
    pub seeds: Vec<SeedSelectionOutcome>,
    pub mean_val_accuracy: f32,
    pub var_val_accuracy: f32,
    pub mean_test_accuracy: f32,
    pub var_test_accuracy: f32,
    pub test_accuracy_lcb95: f32,
    pub test_accuracy_ucb95: f32,
    pub mean_activity_sparsity: f32,
    pub total_work: WorkCounters,
    pub modeled_total_work: f64,
    pub total_wall_secs: f64,
    pub peak_rss_bytes: u64,
    pub any_degenerate_audit: bool,
    pub combined_fingerprint: u64,
}

impl TunedArmSummary {
    /// Summarize per-seed outcomes into multi-seed statistics and work totals.
    pub fn from_outcomes(contract: ArmBudgetContract, seeds: Vec<SeedSelectionOutcome>) -> Self {
        let vals: Vec<f32> = seeds.iter().map(|s| s.val_accuracy).collect();
        let tests: Vec<f32> = seeds.iter().map(|s| s.test_accuracy).collect();
        let sparsities: Vec<f32> = seeds.iter().map(|s| s.activity_sparsity).collect();
        let (mean_val_accuracy, var_val_accuracy) = mean_var(&vals);
        let (mean_test_accuracy, var_test_accuracy) = mean_var(&tests);
        let (mean_activity_sparsity, _) = mean_var(&sparsities);

        let n = tests.len();
        let half_width = if n > 1 {
            Z_95 * (var_test_accuracy / n as f32).sqrt()
        } else {
            0.0
        };
        let test_accuracy_lcb95 = (mean_test_accuracy - half_width).clamp(0.0, 1.0);
        let test_accuracy_ucb95 = (mean_test_accuracy + half_width).clamp(0.0, 1.0);

        let mut total_work = WorkCounters::default();
        let mut total_wall_secs = 0.0f64;
        let mut peak_rss_bytes = 0u64;
        let mut any_degenerate_audit = false;
        let mut combined_fingerprint = 0xcbf2_9ce4_8422_2325_u64;

        for s in &seeds {
            total_work.source_spikes = total_work
                .source_spikes
                .saturating_add(s.work.source_spikes);
            total_work.synaptic_deliveries = total_work
                .synaptic_deliveries
                .saturating_add(s.work.synaptic_deliveries);
            total_work.cell_updates = total_work.cell_updates.saturating_add(s.work.cell_updates);
            total_work.plasticity_updates = total_work
                .plasticity_updates
                .saturating_add(s.work.plasticity_updates);
            total_wall_secs += s.wall_secs;
            peak_rss_bytes = peak_rss_bytes.max(s.peak_rss_bytes);
            any_degenerate_audit |= s.readout_audit.is_degenerate();
            mix_word(&mut combined_fingerprint, s.seed);
            s.selected.mix_into(&mut combined_fingerprint);
            mix_word(&mut combined_fingerprint, s.parameter_fingerprint);
        }

        let modeled_total_work = Metrics::total_work(total_work, WorkCosts::unit());

        Self {
            arm_name: contract.arm_name,
            parameter_count: contract.parameter_count,
            grid_cardinality: contract.grid_cardinality,
            modeled_work_ceiling: contract.modeled_work_ceiling,
            seeds,
            mean_val_accuracy,
            var_val_accuracy,
            mean_test_accuracy,
            var_test_accuracy,
            test_accuracy_lcb95,
            test_accuracy_ucb95,
            mean_activity_sparsity,
            total_work,
            modeled_total_work,
            total_wall_secs,
            peak_rss_bytes,
            any_degenerate_audit,
            combined_fingerprint,
        }
    }
}

/// Complete comparison report for a tuned treatment arm against a tuned reference ceiling.
#[derive(Clone, Debug)]
pub struct MatchedGridComparisonReport {
    pub title: String,
    pub config_hash: String,
    pub protocol_version: u64,
    pub forward_label: String,
    pub grid: HyperparamGrid,
    pub chance_baseline: f32,
    pub min_accuracy: f32,
    pub min_gap_closed: f32,
    pub min_reference_gap: f32,
    pub confidence_z: f32,
    pub pilot: bool,
    pub treatment: TunedArmSummary,
    pub reference: TunedArmSummary,
    pub per_seed_gap_closed: Vec<f32>,
    pub mean_gap_closed: f32,
    pub var_gap_closed: f32,
    pub gap_closed_lower_95: f32,
    pub ceiling_health: CeilingHealth,
    pub gate_verdict: GateG2Verdict,
    pub guard_verdict: Verdict,
}

impl MatchedGridComparisonReport {
    /// Build a verified comparison report, enforcing matched arm contracts and
    /// routing all verdicts through `guards::CeilingHealth`, `guards::Verdict`,
    /// and `guards::decide_matched_verdict`.
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        title: impl Into<String>,
        config_hash: impl Into<String>,
        protocol_version: u64,
        forward_label: impl Into<String>,
        grid: HyperparamGrid,
        chance_baseline: f32,
        min_accuracy: f32,
        min_gap_closed: f32,
        min_reference_gap: f32,
        confidence_z: f32,
        pilot: bool,
        treatment: TunedArmSummary,
        reference: TunedArmSummary,
    ) -> Result<Self, String> {
        verify_matched_contracts(&[
            ArmBudgetContract {
                arm_name: treatment.arm_name.clone(),
                grid_cardinality: treatment.grid_cardinality,
                parameter_count: treatment.parameter_count,
                modeled_work_ceiling: treatment.modeled_work_ceiling,
            },
            ArmBudgetContract {
                arm_name: reference.arm_name.clone(),
                grid_cardinality: reference.grid_cardinality,
                parameter_count: reference.parameter_count,
                modeled_work_ceiling: reference.modeled_work_ceiling,
            },
        ])?;
        if treatment.seeds.len() != reference.seeds.len() || treatment.seeds.is_empty() {
            return Err(format!(
                "seed count mismatch: treatment has {} seeds, reference has {}",
                treatment.seeds.len(),
                reference.seeds.len()
            ));
        }

        let per_seed_gap_closed: Vec<f32> = treatment
            .seeds
            .iter()
            .zip(&reference.seeds)
            .map(|(t, r)| {
                gap_closed_matched(
                    t.test_accuracy,
                    r.test_accuracy,
                    chance_baseline,
                    min_reference_gap,
                )
            })
            .collect();

        let (mean_gap_closed, var_gap_closed) = mean_var(&per_seed_gap_closed);
        let n = per_seed_gap_closed.len();
        let gap_closed_lower_95 = if n > 1 {
            mean_gap_closed - confidence_z * (var_gap_closed / n as f32).sqrt()
        } else {
            mean_gap_closed
        };

        let ceiling_health = CeilingHealth::evaluate(
            reference.mean_test_accuracy,
            treatment.mean_test_accuracy,
            chance_baseline,
        );

        let harness_valid = ceiling_health.is_usable()
            && !treatment.any_degenerate_audit
            && !reference.any_degenerate_audit
            && reference.mean_test_accuracy >= min_accuracy;

        let gate_verdict = if !harness_valid {
            GateG2Verdict::InvalidHarness
        } else {
            decide_matched_verdict(
                reference.mean_test_accuracy,
                treatment.mean_test_accuracy,
                gap_closed_lower_95,
                chance_baseline,
                min_accuracy,
                min_gap_closed,
                pilot,
            )
        };

        let guard_verdict = if treatment.any_degenerate_audit || reference.any_degenerate_audit {
            Verdict::Degenerate
        } else if !harness_valid {
            Verdict::InvalidHarness
        } else if pilot {
            Verdict::Underpowered
        } else if gate_verdict == GateG2Verdict::Pass {
            Verdict::Pass
        } else {
            Verdict::Fail
        };

        Ok(Self {
            title: title.into(),
            config_hash: config_hash.into(),
            protocol_version,
            forward_label: forward_label.into(),
            grid,
            chance_baseline,
            min_accuracy,
            min_gap_closed,
            min_reference_gap,
            confidence_z,
            pilot,
            treatment,
            reference,
            per_seed_gap_closed,
            mean_gap_closed,
            var_gap_closed,
            gap_closed_lower_95,
            ceiling_health,
            gate_verdict,
            guard_verdict,
        })
    }

    /// Render a self-contained Markdown report disclosing grid selections,
    /// multi-seed statistics, `ReadoutAudit`, `CeilingHealth`, `WorkCounters`
    /// (software work proxy), wall time, peak RSS, and `activity_sparsity`.
    pub fn render_markdown(&self) -> String {
        let mut md = String::new();
        md.push_str(&format!("# {}\n\n", self.title));
        md.push_str(&format!(
            "- schedule: **{}**\n\
             - config hash: `{}`\n\
             - protocol version: {}\n\
             - forward graph: **{}**\n\
             - seeds: {}\n\
             - grid cardinality: {} (lr={:?}, decay={:?}, epochs={:?}, val_fraction={:.2})\n\
             - matched parameter count: {}\n\
             - modeled work ceiling (software work proxy): {:.1}\n\
             - chance baseline: {:.2}\n\
             - ceiling health: **{}**\n\
             - gate verdict: **{}** (guard: **{}**)\n\n",
            if self.pilot {
                "PILOT (development only — not a scientific verdict)"
            } else {
                "SCIENTIFIC"
            },
            self.config_hash,
            self.protocol_version,
            self.forward_label,
            self.treatment.seeds.len(),
            self.grid.cardinality(),
            self.grid.learning_rates,
            self.grid.decays,
            self.grid.epochs,
            self.grid.val_fraction,
            self.treatment.parameter_count,
            self.treatment.modeled_work_ceiling,
            self.chance_baseline,
            self.ceiling_health.label(),
            self.gate_verdict.as_str(),
            self.guard_verdict.label(),
        ));

        md.push_str("## Multi-seed summary\n\n");
        md.push_str(
            "| arm | mean val acc | mean test acc | var test acc | test 95% CI | activity_sparsity | modeled work (proxy) | wall secs | peak RSS bytes | fingerprint |\n\
             |---|---:|---:|---:|---|---:|---:|---:|---:|---|\n",
        );
        for arm in [&self.treatment, &self.reference] {
            md.push_str(&format!(
                "| `{}` | {:.4} | {:.4} | {:.6} | [{:.4}, {:.4}] | {:.4} | {:.1} | {:.6} | {} | `{:016x}` |\n",
                arm.arm_name,
                arm.mean_val_accuracy,
                arm.mean_test_accuracy,
                arm.var_test_accuracy,
                arm.test_accuracy_lcb95,
                arm.test_accuracy_ucb95,
                arm.mean_activity_sparsity,
                arm.modeled_total_work,
                arm.total_wall_secs,
                arm.peak_rss_bytes,
                arm.combined_fingerprint,
            ));
        }

        md.push_str(&format!(
            "\n- `gap_closed_matched` mean: **{:.4}** (var {:.6})\n\
             - lower 95% CB (z={:.2}): **{:.4}** (needs > {:.2})\n\
             - ceiling health: **{}**\n\
             - **verdict: {}**\n\n",
            self.mean_gap_closed,
            self.var_gap_closed,
            self.confidence_z,
            self.gap_closed_lower_95,
            self.min_gap_closed,
            self.ceiling_health.label(),
            self.gate_verdict.as_str(),
        ));

        md.push_str("## Per-seed selections and held-out test results\n\n");
        md.push_str(
            "| seed | treatment hyperparams | treat val | treat test | reference hyperparams | ref val | ref test | gap_closed |\n\
             |---:|---|---:|---:|---|---:|---:|---:|\n",
        );
        for ((t, r), &gap) in self
            .treatment
            .seeds
            .iter()
            .zip(&self.reference.seeds)
            .zip(&self.per_seed_gap_closed)
        {
            md.push_str(&format!(
                "| {} | {} | {:.4} | {:.4} | {} | {:.4} | {:.4} | {:.4} |\n",
                t.seed,
                t.selected.format_short(),
                t.val_accuracy,
                t.test_accuracy,
                r.selected.format_short(),
                r.val_accuracy,
                r.test_accuracy,
                gap,
            ));
        }

        md.push_str("\n## ReadoutAudit diagnostics (first seed)\n\n");
        md.push_str(ReadoutAudit::markdown_header());
        md.push('\n');
        if let Some(t0) = self.treatment.seeds.first() {
            md.push_str(&t0.readout_audit.markdown_row(&self.treatment.arm_name));
            md.push('\n');
        }
        if let Some(r0) = self.reference.seeds.first() {
            md.push_str(&r0.readout_audit.markdown_row(&self.reference.arm_name));
            md.push('\n');
        }

        md.push_str(
            "\n## Work accounting disclosure\n\n\
             Modeled work (`WorkCounters`: source spikes, synaptic deliveries, cell updates, \
             plasticity updates) is a **software work proxy** reported alongside measured \
             wall-clock seconds and peak RSS bytes — never hardware energy.\n",
        );
        md
    }
}

/// Shared deterministic nested-validation grid tuner.
#[derive(Clone, Debug)]
pub struct MatchedGridTuner {
    grid: HyperparamGrid,
}

impl MatchedGridTuner {
    /// Create a new tuner for a validated preregistered grid.
    pub fn new(grid: HyperparamGrid) -> Result<Self, String> {
        grid.validate()?;
        Ok(Self { grid })
    }

    pub fn grid(&self) -> &HyperparamGrid {
        &self.grid
    }

    /// Deterministically tune one arm on a nested `(train, val, test)` split.
    ///
    /// Structural test-set isolation:
    /// - `eval_candidate` receives **only** `(point, &split.train, &split.val)`.
    ///   It cannot observe `split.test`.
    /// - `eval_winner_on_test` is called **once** with the winning [`GridPoint`]
    ///   and `(winner, &split.train, &split.test)`.
    pub fn tune_seed<T, FCand, FTest>(
        &self,
        seed: u64,
        split: &NestedSplit<T>,
        mut eval_candidate: FCand,
        eval_winner_on_test: FTest,
    ) -> Result<SeedSelectionOutcome, String>
    where
        FCand: FnMut(GridPoint, &[T], &[T]) -> CandidateEval,
        FTest: FnOnce(GridPoint, &[T], &[T]) -> TestEval,
    {
        if split.train.is_empty() || split.val.is_empty() || split.test.is_empty() {
            return Err("NestedSplit must have non-empty train, val, and test partitions".into());
        }

        let start = Instant::now();
        let rss0 = peak_rss_bytes();
        let points = self.grid.points();

        let mut best_point = points[0];
        let mut best_val = f32::NEG_INFINITY;
        let mut total_work = WorkCounters::default();

        for point in points {
            let cand = eval_candidate(point, &split.train, &split.val);
            total_work.source_spikes = total_work
                .source_spikes
                .saturating_add(cand.work.source_spikes);
            total_work.synaptic_deliveries = total_work
                .synaptic_deliveries
                .saturating_add(cand.work.synaptic_deliveries);
            total_work.cell_updates = total_work
                .cell_updates
                .saturating_add(cand.work.cell_updates);
            total_work.plasticity_updates = total_work
                .plasticity_updates
                .saturating_add(cand.work.plasticity_updates);

            // Deterministic tie-breaking: strict `>` keeps the earliest canonical grid point.
            if cand.val_accuracy.is_finite() && cand.val_accuracy > best_val {
                best_val = cand.val_accuracy;
                best_point = point;
            }
        }

        if !best_val.is_finite() {
            return Err(format!(
                "no finite validation accuracy produced across {} grid configs at seed {seed}",
                self.grid.cardinality()
            ));
        }

        let test_eval = eval_winner_on_test(best_point, &split.train, &split.test);
        total_work.source_spikes = total_work
            .source_spikes
            .saturating_add(test_eval.work.source_spikes);
        total_work.synaptic_deliveries = total_work
            .synaptic_deliveries
            .saturating_add(test_eval.work.synaptic_deliveries);
        total_work.cell_updates = total_work
            .cell_updates
            .saturating_add(test_eval.work.cell_updates);
        total_work.plasticity_updates = total_work
            .plasticity_updates
            .saturating_add(test_eval.work.plasticity_updates);

        let wall_secs = start.elapsed().as_secs_f64();
        let peak_rss = peak_rss_bytes().max(rss0);

        Ok(SeedSelectionOutcome {
            seed,
            selected: best_point,
            val_accuracy: best_val,
            test_accuracy: test_eval.test_accuracy,
            parameter_fingerprint: test_eval.parameter_fingerprint,
            readout_audit: test_eval.readout_audit,
            work: total_work,
            wall_secs,
            peak_rss_bytes: peak_rss,
            activity_sparsity: test_eval.activity_sparsity,
        })
    }
}

/// Helper to build a [`ReadoutAudit`] from binary predictions, truths, and
/// pre-readout hidden rate vectors.
pub fn build_binary_readout_audit(
    predictions: &[bool],
    truths: &[bool],
    hidden_rates: &[Vec<f32>],
) -> ReadoutAudit {
    let mut probe = StimulusProbe::new();
    for rates in hidden_rates {
        probe.observe_f32(rates);
    }
    ReadoutAudit::new(predictions, truths, Some(&probe))
}

/// Deterministic software work proxy counters for dense-LIF / temporal models.
pub fn dense_model_work(
    epochs: usize,
    n_examples: usize,
    timesteps: usize,
    n_hidden: usize,
    n_params: usize,
) -> WorkCounters {
    WorkCounters {
        source_spikes: 0,
        synaptic_deliveries: (epochs * n_examples * timesteps) as u64,
        cell_updates: (epochs * n_examples * n_hidden * timesteps) as u64,
        plasticity_updates: (epochs * n_examples * n_params) as u64,
    }
}

/// Total modeled work ceiling for tuning an arm across an entire grid plus one
/// final test evaluation.
pub fn dense_grid_work_ceiling(
    grid: &HyperparamGrid,
    n_inner_train: usize,
    timesteps: usize,
    n_hidden: usize,
    n_params: usize,
) -> f64 {
    let total_epochs = grid.total_tuning_epochs() + grid.max_epochs();
    let counts = dense_model_work(total_epochs, n_inner_train, timesteps, n_hidden, n_params);
    Metrics::total_work(counts, WorkCosts::unit())
}

#[inline]
fn mix_word(h: &mut u64, word: u64) {
    *h ^= word;
    *h = (*h).wrapping_mul(0x0100_0000_01b3);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Debug)]
    struct ToyExample {
        x: f32,
        label: u32,
    }

    fn toy_dataset(seed: u64, n_train: usize, n_test: usize) -> (Vec<ToyExample>, Vec<ToyExample>) {
        let mut rng = Rng::new(seed ^ 0x7010_DA7A);
        let mut make = |n: usize| {
            (0..n)
                .map(|i| {
                    let label = (i % 2) as u32;
                    let noise = (rng.next_f32() - 0.5) * 0.4;
                    let x = if label == 1 {
                        1.0 + noise
                    } else {
                        -1.0 + noise
                    };
                    ToyExample { x, label }
                })
                .collect::<Vec<_>>()
        };
        (make(n_train), make(n_test))
    }

    fn train_toy_weight(point: GridPoint, train: &[ToyExample], seed: u64) -> f32 {
        let mut w = ((seed % 7) as f32 - 3.0) * 0.05;
        for _ in 0..point.epochs {
            for ex in train {
                let target = if ex.label == 1 { 1.0 } else { -1.0 };
                let grad = (w * ex.x - target) * ex.x;
                w -= point.lr * grad + point.decay * w;
            }
        }
        w
    }

    fn eval_toy(w: f32, data: &[ToyExample]) -> (f32, ReadoutAudit, u64) {
        let mut preds = Vec::with_capacity(data.len());
        let mut truths = Vec::with_capacity(data.len());
        let mut rates = Vec::with_capacity(data.len());
        let mut correct = 0usize;
        for ex in data {
            let score = w * ex.x;
            let pred = score >= 0.0;
            let truth = ex.label == 1;
            if pred == truth {
                correct += 1;
            }
            preds.push(pred);
            truths.push(truth);
            rates.push(vec![score, ex.x]);
        }
        let acc = correct as f32 / data.len() as f32;
        let audit = build_binary_readout_audit(&preds, &truths, &rates);
        let mut fp = 0xcbf2_9ce4_8422_2325_u64;
        mix_word(&mut fp, w.to_bits() as u64);
        (acc, audit, fp)
    }

    #[test]
    fn tuner_is_bit_deterministic_across_three_seeds() {
        let grid = HyperparamGrid::new(vec![0.01, 0.05], vec![0.0, 0.01], vec![5, 10], 0.25)
            .expect("valid grid");
        let tuner = MatchedGridTuner::new(grid.clone()).unwrap();
        let seeds = [101u64, 202, 303];

        let run_once = || {
            let mut outcomes = Vec::new();
            for &seed in &seeds {
                let (train_pool, test) = toy_dataset(seed, 80, 60);
                let split =
                    partition_nested_split(&train_pool, &test, grid.val_fraction, seed, |e| {
                        e.label
                    })
                    .unwrap();
                let outcome = tuner
                    .tune_seed(
                        seed,
                        &split,
                        |pt, tr, val| {
                            let w = train_toy_weight(pt, tr, seed);
                            let (val_acc, _, _) = eval_toy(w, val);
                            CandidateEval {
                                val_accuracy: val_acc,
                                work: dense_model_work(pt.epochs, tr.len(), 1, 1, 1),
                            }
                        },
                        |pt, tr, te| {
                            let w = train_toy_weight(pt, tr, seed);
                            let (test_acc, audit, fp) = eval_toy(w, te);
                            TestEval {
                                test_accuracy: test_acc,
                                parameter_fingerprint: fp,
                                readout_audit: audit,
                                work: dense_model_work(pt.epochs, tr.len(), 1, 1, 1),
                                activity_sparsity: 0.5,
                            }
                        },
                    )
                    .unwrap();
                outcomes.push(outcome);
            }
            outcomes
        };

        let a = run_once();
        let b = run_once();
        assert_eq!(a.len(), 3);
        for (oa, ob) in a.iter().zip(&b) {
            assert_eq!(oa.seed, ob.seed);
            assert_eq!(oa.selected, ob.selected);
            assert_eq!(oa.val_accuracy.to_bits(), ob.val_accuracy.to_bits());
            assert_eq!(oa.test_accuracy.to_bits(), ob.test_accuracy.to_bits());
            assert_eq!(oa.parameter_fingerprint, ob.parameter_fingerprint);
            assert_eq!(oa.work, ob.work);
        }
    }

    #[test]
    fn test_split_labels_never_influence_grid_selection() {
        let grid =
            HyperparamGrid::new(vec![0.005, 0.05, 0.2], vec![0.0, 0.05], vec![4, 8], 0.25).unwrap();
        let tuner = MatchedGridTuner::new(grid.clone()).unwrap();
        let seed = 42u64;
        let (train_pool, test_orig) = toy_dataset(seed, 80, 60);
        let test_flipped: Vec<ToyExample> = test_orig
            .iter()
            .map(|e| ToyExample {
                x: e.x,
                label: 1 - e.label,
            })
            .collect();

        let split_orig =
            partition_nested_split(&train_pool, &test_orig, grid.val_fraction, seed, |e| {
                e.label
            })
            .unwrap();
        let split_flipped =
            partition_nested_split(&train_pool, &test_flipped, grid.val_fraction, seed, |e| {
                e.label
            })
            .unwrap();

        let run_split = |split: &NestedSplit<ToyExample>| {
            tuner
                .tune_seed(
                    seed,
                    split,
                    |pt, tr, val| {
                        let w = train_toy_weight(pt, tr, seed);
                        let (val_acc, _, _) = eval_toy(w, val);
                        CandidateEval {
                            val_accuracy: val_acc,
                            work: dense_model_work(pt.epochs, tr.len(), 1, 1, 1),
                        }
                    },
                    |pt, tr, te| {
                        let w = train_toy_weight(pt, tr, seed);
                        let (test_acc, audit, fp) = eval_toy(w, te);
                        TestEval {
                            test_accuracy: test_acc,
                            parameter_fingerprint: fp,
                            readout_audit: audit,
                            work: dense_model_work(pt.epochs, tr.len(), 1, 1, 1),
                            activity_sparsity: 0.5,
                        }
                    },
                )
                .unwrap()
        };

        let out_orig = run_split(&split_orig);
        let out_flipped = run_split(&split_flipped);

        // Selection, validation accuracy, and trained model weights are bit-identical
        // even when every held-out test label is inverted.
        assert_eq!(out_orig.selected, out_flipped.selected);
        assert_eq!(
            out_orig.val_accuracy.to_bits(),
            out_flipped.val_accuracy.to_bits()
        );
        assert_eq!(
            out_orig.parameter_fingerprint,
            out_flipped.parameter_fingerprint
        );
        // Meanwhile, test accuracy actually flipped (proving the test labels changed).
        assert!(
            (out_orig.test_accuracy + out_flipped.test_accuracy - 1.0).abs() < 1e-6,
            "expected complementary test accuracies, got {} and {}",
            out_orig.test_accuracy,
            out_flipped.test_accuracy
        );
    }

    #[test]
    fn mismatched_contracts_fail_fast() {
        let base = ArmBudgetContract {
            arm_name: "local".into(),
            grid_cardinality: 12,
            parameter_count: 513,
            modeled_work_ceiling: 100_000.0,
        };

        // Identical passes.
        let matching = ArmBudgetContract {
            arm_name: "backprop".into(),
            ..base.clone()
        };
        assert!(verify_matched_contracts(&[base.clone(), matching]).is_ok());

        // Unequal grid size fails fast.
        let bad_grid = ArmBudgetContract {
            arm_name: "backprop".into(),
            grid_cardinality: 6,
            ..base.clone()
        };
        let err = verify_matched_contracts(&[base.clone(), bad_grid]).unwrap_err();
        assert!(err.contains("grid cardinality"), "unexpected err: {err}");

        // Mismatched parameter count fails fast.
        let bad_params = ArmBudgetContract {
            arm_name: "backprop".into(),
            parameter_count: 1025,
            ..base.clone()
        };
        let err = verify_matched_contracts(&[base.clone(), bad_params]).unwrap_err();
        assert!(err.contains("parameter count"), "unexpected err: {err}");

        // Mismatched modeled work ceiling fails fast.
        let bad_work = ArmBudgetContract {
            arm_name: "backprop".into(),
            modeled_work_ceiling: 200_000.0,
            ..base.clone()
        };
        let err = verify_matched_contracts(&[base, bad_work]).unwrap_err();
        assert!(
            err.contains("modeled work ceiling"),
            "unexpected err: {err}"
        );
    }

    #[test]
    fn undertrained_or_inverted_ceiling_triggers_invalid_harness() {
        let grid = HyperparamGrid::c1_matched_quick();
        let make_outcome = |seed: u64, acc: f32| {
            let n = 60;
            let n_correct = (acc * n as f32).round() as usize;
            let truths: Vec<bool> = (0..n).map(|i| i % 2 == 0).collect();
            let preds: Vec<bool> = truths
                .iter()
                .enumerate()
                .map(|(i, &t)| if i < n_correct { t } else { !t })
                .collect();
            let rates: Vec<Vec<f32>> = (0..n).map(|i| vec![i as f32 * 0.1, 1.0]).collect();
            let audit = build_binary_readout_audit(&preds, &truths, &rates);
            SeedSelectionOutcome {
                seed,
                selected: grid.points()[0],
                val_accuracy: acc,
                test_accuracy: acc,
                parameter_fingerprint: seed,
                readout_audit: audit,
                work: dense_model_work(10, 40, 8, 16, 49),
                wall_secs: 0.01,
                peak_rss_bytes: 1024,
                activity_sparsity: 0.05,
            }
        };

        let contract = |name: &str| ArmBudgetContract {
            arm_name: name.into(),
            grid_cardinality: grid.cardinality(),
            parameter_count: 49,
            modeled_work_ceiling: 50_000.0,
        };

        // Case 1: Undertrained ceiling at chance (0.50).
        let treat_ok = TunedArmSummary::from_outcomes(
            contract("local"),
            vec![make_outcome(1, 0.50), make_outcome(2, 0.50)],
        );
        let ref_dead = TunedArmSummary::from_outcomes(
            contract("bptt"),
            vec![make_outcome(1, 0.50), make_outcome(2, 0.50)],
        );
        let rep_dead = MatchedGridComparisonReport::build(
            "dead",
            "hash-dead",
            31,
            "feedforward",
            grid.clone(),
            0.5,
            0.65,
            0.5,
            0.15,
            1.96,
            false,
            treat_ok,
            ref_dead,
        )
        .unwrap();
        assert_eq!(rep_dead.ceiling_health, CeilingHealth::DeadReference);
        assert_eq!(rep_dead.gate_verdict, GateG2Verdict::InvalidHarness);
        assert_eq!(rep_dead.guard_verdict, Verdict::InvalidHarness);

        // Case 2: Inverted ceiling (treatment 0.90 > reference 0.80).
        let treat_high = TunedArmSummary::from_outcomes(
            contract("local"),
            vec![make_outcome(1, 0.90), make_outcome(2, 0.90)],
        );
        let ref_lower = TunedArmSummary::from_outcomes(
            contract("bptt"),
            vec![make_outcome(1, 0.80), make_outcome(2, 0.80)],
        );
        let rep_inv = MatchedGridComparisonReport::build(
            "inverted",
            "hash-inv",
            31,
            "feedforward",
            grid,
            0.5,
            0.65,
            0.5,
            0.15,
            1.96,
            false,
            treat_high,
            ref_lower,
        )
        .unwrap();
        assert_eq!(rep_inv.ceiling_health, CeilingHealth::Inverted);
        assert_eq!(rep_inv.gate_verdict, GateG2Verdict::InvalidHarness);
        assert_eq!(rep_inv.guard_verdict, Verdict::InvalidHarness);
    }
}
